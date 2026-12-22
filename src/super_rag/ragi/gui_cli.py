"""Scriptable commands for the running RAGI application."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import quote

from super_rag.ragi.gui_api_client import GuiApiClient, GuiApiError
from super_rag.ragi.gui_cli_exports import add_exports, run_export
from super_rag.ragi.gui_cli_workflows import add_workflows, run_workflow

_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}


def add_gui_parser(commands):
    gui = commands.add_parser("gui", help="use the running GUI's local API from a script")
    gui.add_argument(
        "--url",
        default=os.getenv("RAGI_URL", "http://127.0.0.1:8765"),
        help="running RAGI origin (default: RAGI_URL or http://127.0.0.1:8765)",
    )
    gui.add_argument("--http-timeout", type=float, default=120, help="socket timeout in seconds")
    actions = gui.add_subparsers(dest="gui_action", required=True)
    operations = actions.add_parser("operations", help="list callable actions from the running app")
    operations.add_argument(
        "--group", help="restrict to a resource, e.g. topics or knowledge-bodies"
    )
    describe = actions.add_parser("describe", help="show an action's inputs, outputs and schemas")
    describe.add_argument("action", help="name from operations")
    call = actions.add_parser("call", help="invoke a named action or a local METHOD /api/v1/path")
    call.add_argument("action", help="name from operations, or an HTTP method")
    call.add_argument("path", nargs="?", help="API path when using an HTTP method")
    call.add_argument(
        "--param", action="append", default=[], metavar="NAME=VALUE", help="fill a path parameter"
    )
    call.add_argument(
        "--query", action="append", default=[], metavar="NAME=VALUE", help="repeat for lists"
    )
    body = call.add_mutually_exclusive_group()
    body.add_argument(
        "--json", metavar="JSON|@FILE|-", help="request JSON, a JSON file, or standard input"
    )
    body.add_argument(
        "--form",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="multipart field for a file upload",
    )
    call.add_argument(
        "--file",
        action="append",
        default=[],
        metavar="FIELD=PATH",
        help="upload a file as multipart data",
    )
    call.add_argument("--key", help="Idempotency-Key for a repeatable submission")
    events = actions.add_parser(
        "events", help="read job events as JSON or follow the browser's event stream"
    )
    events.add_argument("--after", type=int, default=0, help="last event ID already consumed")
    events.add_argument(
        "--follow", action="store_true", help="stream server-sent events until interrupted"
    )
    add_workflows(actions)
    add_exports(actions)


def _catalog(client):
    schema = client.request("GET", "/api/v1/openapi.json")
    result = {}
    for path, routes in schema["paths"].items():
        for verb, spec in routes.items():
            method = verb.upper()
            if method not in _METHODS:
                continue
            name = spec["operationId"].split("_api_v1_", 1)[0].replace("_", "-")
            if name in result:
                raise ValueError(
                    f"The server published two actions named {name}. Use the method and path."
                )
            result[name] = (method, path, spec)
    return result, schema


def _description(name, record, schema):
    method, path, spec = record
    # Include only referenced schemas, keeping the original local JSON pointers valid.
    definitions: dict = {}

    def collect(node):
        if isinstance(node, list):
            for child in node:
                collect(child)
        elif isinstance(node, dict):
            ref = node.get("$ref", "")
            if ref.startswith("#/components/schemas/"):
                key = ref.removeprefix("#/components/schemas/")
                if key not in definitions:
                    definitions[key] = schema["components"]["schemas"][key]
                    collect(definitions[key])
            for value in node.values():
                collect(value)

    collect(spec)
    return {
        "name": name,
        "method": method,
        "path": path,
        "operation": spec,
        "components": {"schemas": definitions},
    }


def _pairs(entries):
    pairs = []
    for entry in entries:
        key, separator, value = entry.partition("=")
        if not key or not separator:
            raise ValueError(f"Expected NAME=VALUE, got {entry!r}.")
        pairs.append((key, value))
    return pairs


def _fields(entries):
    pairs = _pairs(entries)
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("A path, form or file parameter was supplied more than once.")
    return values


def _path(template, args):
    params = _fields(args)
    required = set(re.findall(r"{([^{}]+)}", template))
    if required != set(params):
        raise ValueError(f"Expected path parameters {sorted(required)}, received {sorted(params)}.")
    return re.sub(r"{([^{}]+)}", lambda m: quote(params[m[1]], safe=""), template)


def _json_input(value):
    if value is None:
        return None
    if value == "-":
        return json.load(sys.stdin)
    if value.startswith("@"):
        return json.loads(Path(value[1:]).read_bytes())
    return json.loads(value)


def _lookup(catalog, name):
    if name not in catalog:
        raise ValueError(
            f"Unknown action {name!r}. Use 'gui operations' to list available actions."
        )
    return catalog[name]


def _execute(args, client):
    if getattr(args, "_gui_workflow", False):
        return run_workflow(args, client)
    if getattr(args, "_gui_export", False):
        return run_export(args, client)
    if args.gui_action == "events":
        if args.after < 0:
            raise ValueError("--after must be a non-negative event ID.")
        return client.request("GET", "/api/v1/events", query={"after": args.after})
    if args.gui_action != "call" or args.action.upper() not in _METHODS:
        catalog, schema = _catalog(client)
        if args.gui_action == "operations":
            return [
                {"name": name, "method": method, "path": path, "summary": spec.get("summary", "")}
                for name, (method, path, spec) in sorted(catalog.items())
                if not args.group or path.split("/")[3] == args.group
            ]
        record = _lookup(catalog, args.action)
        if args.gui_action == "describe":
            return _description(args.action, record, schema)
        if args.path:
            raise ValueError("Provide either a named action or a method and path.")
        method, path, _ = record
    else:
        method, path = args.action.upper(), args.path
        if not path:
            raise ValueError("An HTTP method must be followed by an API path.")
    files = {name: Path(value) for name, value in _fields(args.file).items()}
    if args.form and not files:
        raise ValueError("Use --form with --file for multipart requests.")
    if files and args.json is not None:
        raise ValueError("Use --form for fields accompanying a file.")
    body = _fields(args.form) if files else _json_input(args.json)
    return client.request(
        method,
        _path(path, args.param),
        query=_pairs(args.query),
        headers={"Idempotency-Key": args.key} if args.key else {},
        body=body,
        files=files,
    )


def run_gui(args: argparse.Namespace) -> int:
    try:
        client = GuiApiClient(args.url, args.http_timeout)
        if args.gui_action == "events" and args.follow:
            if args.after < 0:
                raise ValueError("--after must be a non-negative event ID.")
            for line in client.follow_events(args.after):
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
            return 0
        result = _execute(args, client)
        if isinstance(result, bytes):
            sys.stdout.buffer.write(result)
        else:
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        if args.gui_action in {"ask", "expand", "resume"} and not args.no_wait:
            if result["job"]["state"] == "terminal_failure":
                return 1
        return 0
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        return 130
    except (GuiApiError, ValueError, OSError, TimeoutError) as exc:
        error: dict[str, object] = {"error": str(exc)}
        if isinstance(exc, GuiApiError):
            error.update(status=exc.status, response=exc.payload, context=exc.context)
        print(json.dumps(error, ensure_ascii=False), file=sys.stderr)
        return 1
