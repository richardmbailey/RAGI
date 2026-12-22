"""A session-bound HTTP client for the same local API used by the RAGI page."""

from __future__ import annotations

import ipaddress
import json
import math
import os
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from http.client import HTTPConnection, HTTPException, HTTPResponse
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import quote, urlencode, urlsplit


class GuiApiError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, payload: Any = None):
        super().__init__(message)
        self.status = status
        self.payload = payload
        self.context: dict[str, Any] = {}


def _disposition(value: str) -> str:
    # Use the browser's multipart escaping for CR, LF and quotation marks.
    return value.replace("\r", "%0D").replace("\n", "%0A").replace('"', "%22")


def _multipart(files: dict[str, Path], fields: dict, opened: ExitStack):
    boundary = uuid.uuid4().hex
    parts: list[bytes | tuple[BinaryIO, int]] = []
    for name, value in fields.items():
        if not isinstance(value, str):
            raise ValueError("Multipart form values must be strings.")
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{_disposition(name)}"\r\n\r\n'
            f"{value}\r\n".encode()
        )
    for name, path in files.items():
        if not Path(path).is_file():
            raise ValueError(f"The upload file is unavailable: {path}")
        stream = opened.enter_context(Path(path).open("rb"))
        parts.extend(
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="{_disposition(name)}"; '
                f'filename="{_disposition(Path(path).name)}"\r\nContent-Type: application/pdf\r\n\r\n'.encode(),
                (stream, os.fstat(stream.fileno()).st_size),
                b"\r\n",
            )
        )
    parts.append(f"--{boundary}--\r\n".encode())
    length = sum(len(part) if isinstance(part, bytes) else part[1] for part in parts)

    def chunks() -> Iterator[bytes]:
        for part in parts:
            if isinstance(part, bytes):
                yield part
            else:
                stream, remaining = part
                while remaining:
                    chunk = stream.read(min(65536, remaining))
                    if not chunk:
                        raise OSError("The upload file changed size during transfer.")
                    remaining -= len(chunk)
                    yield chunk

    return chunks(), {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Content-Length": str(length),
    }


class GuiApiClient:
    def __init__(self, url: str = "http://127.0.0.1:8765", timeout: float = 120):
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        if not (
            parsed.scheme == "http"
            and parsed.username is None
            and parsed.password is None
            and host
            and parsed.path in ("", "/")
            and not parsed.query
            and not parsed.fragment
            and (host == "localhost" or ipaddress.ip_address(host).is_loopback)
        ):
            raise ValueError("Use a loopback RAGI HTTP origin such as http://127.0.0.1:8765.")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("The HTTP timeout must be a positive finite number.")
        self.origin = f"http://{parsed.netloc}"
        self.host = host
        self.port = parsed.port
        self.timeout = timeout
        self._cookie = ""
        self._token = ""

    @contextmanager
    def _response(self, method, path, *, query=None, body=None, files=None, headers=None, timeout=None):
        if not path.startswith("/api/v1/") or "#" in path or any(ord(c) < 32 for c in path):
            raise ValueError("Provide a local path beginning with /api/v1/.")
        if query:
            path += ("&" if "?" in path else "?") + urlencode(query, doseq=True)
        path = quote(path, safe="/:?&=%+,;@!$'()*~-._")
        outgoing = {"Accept": "application/json", **(headers or {})}
        if self._cookie:
            outgoing["Cookie"] = self._cookie
        if method != "GET":
            outgoing.update({"Origin": self.origin, "X-CSRF-Token": self._token})
        with ExitStack() as opened:
            data = None
            if files:
                if body is not None and not isinstance(body, dict):
                    raise ValueError("File uploads accept an object of form fields.")
                data, content = _multipart(files, body or {}, opened)
                outgoing.update(content)
            elif body is not None:
                data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
                outgoing["Content-Type"] = "application/json"
            socket_timeout = self.timeout if timeout is None else min(timeout, self.timeout)
            connection = HTTPConnection(self.host, self.port, timeout=socket_timeout)
            opened.callback(connection.close)
            try:
                connection.request(method, path, body=data, headers=outgoing)
                response = connection.getresponse()
                if not 200 <= response.status < 300:
                    raw = response.read()
                    try:
                        payload = json.loads(raw)
                    except (ValueError, UnicodeError):
                        payload = raw.decode(errors="replace")
                    message = payload.get("message") if isinstance(payload, dict) else None
                    raise GuiApiError(
                        message or f"RAGI returned HTTP {response.status}.",
                        response.status,
                        payload,
                    )
                yield response
            except (HTTPException, OSError) as exc:
                raise GuiApiError(
                    f"Could not complete the request to {self.origin}: {exc}"
                ) from exc

    @staticmethod
    def _read(response: HTTPResponse):
        data = response.read()
        if not data:
            return None
        if response.headers.get_content_type() != "application/json":
            return data
        try:
            return json.loads(data)
        except (ValueError, UnicodeError) as exc:
            raise GuiApiError("RAGI returned invalid JSON.", response.status) from exc

    def _session(self):
        with self._response("GET", "/api/v1/browser-session") as response:
            cookie = SimpleCookie()
            cookie.load(response.getheader("Set-Cookie") or "")
            payload = self._read(response)
            if (
                not isinstance(payload, dict)
                or not payload.get("csrf_token")
                or "ragi_session" not in cookie
            ):
                raise GuiApiError("RAGI did not return a usable local session.")
            self._cookie = "ragi_session=" + cookie["ragi_session"].coded_value
            self._token = payload["csrf_token"]

    def request(self, method, path, *, query=None, body=None, files=None, headers=None, timeout=None):
        method = method.upper()
        if method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
            raise ValueError(f"Unsupported HTTP method: {method}")
        mutation = method != "GET"
        if mutation and not self._token:
            self._session()

        def send():
            with self._response(
                method, path, query=query, body=body, files=files, headers=headers, timeout=timeout
            ) as response:
                return self._read(response)

        try:
            return send()
        except GuiApiError as exc:
            if not (
                mutation
                and exc.status == 403
                and isinstance(exc.payload, dict)
                and exc.payload.get("code") == "csrf_invalid"
            ):
                raise
        # This response is issued before the mutation handler. Never replay an ambiguous submission.
        self._session()
        return send()

    def follow_events(self, after: int) -> Iterator[bytes]:
        with self._response(
            "GET", "/api/v1/events", query={"after": after}, headers={"Accept": "text/event-stream"}
        ) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise GuiApiError("RAGI did not return an event stream.")
            yield from response
