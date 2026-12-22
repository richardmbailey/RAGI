"""Store the verified parser observations for one paper together, without reserialising them."""

from __future__ import annotations

import hashlib
from pathlib import Path

from super_rag.retrieval.artifact_io import _safe_read

GROUP = "parse-observations-v1.jsonl"
MAX_BYTES = 128 * 1024 * 1024
MAX_RECORDS = 100_000


def _name(i: int) -> str:
    return f"observation-{i:08d}.json"


def _header(count: int, body: bytes) -> bytes:
    return f'{{"count":{count},"sha256":"{hashlib.sha256(body).hexdigest()}"}}'.encode()


def _single_line(value: bytes) -> bool:
    return value.startswith(b"{") and value.endswith(b"}") and b"\n" not in value and b"\r" not in value


def group_observations(originals: dict[str, bytes]) -> dict[str, bytes]:
    """Group only contiguous, zero-based, single-line observation files at publication."""
    keys = {k for k in originals if k.startswith("observation-") and k.endswith(".json")}
    count = len(keys)
    if GROUP in originals or not 2 <= count <= MAX_RECORDS:
        return originals
    if any(_name(i) not in keys for i in range(count)):
        return originals
    if sum(len(originals[k]) for k in keys) > MAX_BYTES:
        return originals
    # The reconstructor normally terminates every record with LF. Older records
    # may have no terminator. The last byte of the authenticated body distinguishes
    # those two cases. Never change the line endings of a mixed collection.
    terminated = originals[_name(0)].endswith(b"\n")
    if not all(
        originals[k].endswith(b"\n") == terminated
        and _single_line(originals[k].removesuffix(b"\n"))
        for k in keys
    ):
        return originals
    separator = b"" if terminated else b"\n"
    body = separator.join(originals[_name(i)] for i in range(count))
    header = _header(count, body)
    if len(header) + 1 + len(body) > MAX_BYTES:
        return originals
    result = {k: v for k, v in originals.items() if k not in keys}
    result[GROUP] = header + b"\n" + body
    return result


def read_group(directory: Path) -> dict[str, bytes] | None:
    """Restore exact filenames and bytes before the existing scientific and identity checks."""
    path = directory / GROUP
    if path.is_symlink():
        raise ValueError("the observation file cannot be a symbolic link")
    if not path.exists():
        return None
    if not path.is_file() or any(directory.glob("observation-*.json")):
        raise ValueError("expected one regular observation file")
    header, _, body = _safe_read(path, MAX_BYTES).partition(b"\n")
    ending = b"\n" if body.endswith(b"\n") else b""
    count = body.count(b"\n") + int(not ending)
    if not 2 <= count <= MAX_RECORDS or header != _header(count, body):
        raise ValueError("observation count or content changed")
    rows = body.removesuffix(b"\n").split(b"\n")
    if not all(_single_line(row) for row in rows):
        raise ValueError("invalid observation record")
    return {_name(i): row + ending for i, row in enumerate(rows)}
