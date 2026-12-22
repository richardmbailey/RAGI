"""Return the graph data visible in the browser's Wiki views."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

if TYPE_CHECKING:
    from .gui_api_client import GuiApiClient


_VISIBLE_TYPES = ("revision", "claim", "source_leaf")


def add_exports(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "wiki-graph", help="Read the graph shown in the active or selected-topic Wiki."
    )
    parser.set_defaults(_gui_export=True)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--query", help="Search the active Wiki for matching entries.")
    scope.add_argument("--entry-id", help="Focus the active Wiki on one entry.")
    scope.add_argument(
        "--project-id", action="append", help="Show a saved topic. Repeat to group topics."
    )
    scope.add_argument("--answer-id", help="Show the reviewed claims and sources of a saved answer.")
    parser.add_argument("--node-id", help="Show an active Wiki node and its immediate neighbours.")
    parser.add_argument(
        "--node-type", choices=_VISIBLE_TYPES, action="append",
        help="Show this type in the active Wiki. Repeat to include multiple types.",
    )
    parser.add_argument("--limit", type=int, help="Set the server's graph node limit.")
    parser.add_argument("--semantic", action="store_true", help="Include semantic positions when available.")


def _visible_graph(graph: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    node_id = args.node_id
    neighbours = set()
    if node_id is not None:
        if not any(node["node_id"] == node_id for node in graph["nodes"]):
            raise ValueError("The requested node is absent from the returned Wiki graph.")
        for edge in graph["edges"]:
            if edge["source_id"] == node_id:
                neighbours.add(edge["target_id"])
            if edge["target_id"] == node_id:
                neighbours.add(edge["source_id"])

    types = set(args.node_type or _VISIBLE_TYPES)
    nodes = [
        node for node in graph["nodes"]
        if node["node_id"] == node_id or (
            node["node_type"] in types and (node_id is None or node["node_id"] in neighbours)
        )
    ]
    visible = {node["node_id"] for node in nodes}
    edges = [
        edge for edge in graph["edges"]
        if edge["source_id"] in visible and edge["target_id"] in visible
    ]
    return {**graph, "nodes": nodes, "edges": edges}


def run_export(args: argparse.Namespace, client: GuiApiClient) -> dict[str, Any]:
    query = {}
    if args.semantic:
        query["semantic"] = "true"
    if args.limit is not None:
        query["limit"] = str(args.limit)
    if args.project_id or args.answer_id is not None:
        if args.node_id is not None or args.node_type:
            raise ValueError("--node-id and --node-type apply only to the active Wiki.")
        if args.answer_id is not None:
            if args.limit is not None:
                raise ValueError("--limit is unavailable for a reviewed answer.")
            path = "/api/v1/wiki/selected-answers/" + quote(args.answer_id, safe="")
            payload = client.request("GET", path, query=query)
        else:
            params = [*query.items(), *(("project_ids", value) for value in args.project_id)]
            payload = client.request("GET", "/api/v1/wiki/selected-graph", query=params)
        graph = payload["graph"]
        # The browser groups members by topic_node_id rather than drawing these edges.
        edges = [edge for edge in graph["edges"] if edge["edge_type"] != "contains_entry"]
        return {**payload, "graph": {**graph, "edges": edges}}

    if args.query is not None:
        query["query"] = args.query
    if args.entry_id is not None:
        query["entry_id"] = args.entry_id
    graph = client.request("GET", "/api/v1/wiki/graph", query=query)
    return _visible_graph(graph, args)
