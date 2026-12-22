"""Workflows over the same local application API used by the browser."""

from __future__ import annotations

import argparse
import math
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from super_rag.ragi.chat_time_budgets import FULL_TEXT_CHAT_MINUTES
from super_rag.ragi.gui_api_client import GuiApiError

if TYPE_CHECKING:
    from super_rag.ragi.gui_api_client import GuiApiClient


_SESSIONS = "/api/v1/chat/sessions"
_MESSAGES = "/api/v1/chat/messages"
_TERMINAL_STATES = {"completed", "terminal_failure"}
_ANSWER_OUTCOMES = {"completed", "partial_answer"}
_EXTRACTORS = ("original", "marker")
_ANSWER_DETAILS = ("brief", "standard", "expanded")
# Leave time for admission and publication outside the server's reasoning budget.
_DEFAULT_WAIT_SECONDS = (FULL_TEXT_CHAT_MINUTES + 5) * 60


def add_workflows(subparsers: Any) -> None:
    ask = subparsers.add_parser("ask", help="ask a question and return the answer with citations")
    ask.set_defaults(_gui_workflow=_ask)
    ask.add_argument(
        "--without-guidance", action="store_true",
        help="skip enabled Topic guidance for this question. Full-text Chat normally sends it to Codex.",
    )
    ask.add_argument("question", help="question to submit")
    ask.add_argument("--session-id", help="existing chat ID (otherwise create a chat)")
    ask.add_argument(
        "--topic", action="append", default=[], metavar="ID_OR_TITLE",
        help=(
            "select one Topic by ID or exact title for full-text Chat. "
            "Use --include-edits to include unsaved work on a server supporting versioned selection."
        ),
    )
    edition = ask.add_mutually_exclusive_group()
    edition.add_argument("--include-edits", action="store_true",
                         help="replace the selected active saved topic with its current unsaved edits")
    edition.add_argument("--saved", action="store_true", help="use saved versions of the selected topics")
    ask.add_argument(
        "--answer-detail", choices=_ANSWER_DETAILS,
        help="override the saved chat answer-detail preference for this question",
    )
    _add_evidence_options(ask)
    _add_idempotency_key(ask, "reuse a submission key (requires --session-id)")
    _add_wait_options(ask)

    expand = subparsers.add_parser("expand", help="run a new expansion of an existing answer")
    expand.set_defaults(_gui_workflow=_expand)
    expand.add_argument("message_id", help="message ID of the answer to expand")
    _add_evidence_options(expand)
    _add_idempotency_key(expand, "reuse the same key when retrying this expansion")
    _add_wait_options(expand)

    resume = subparsers.add_parser("resume", help="retrieve or wait for an existing question")
    resume.set_defaults(_gui_workflow=_resume)
    selection = resume.add_mutually_exclusive_group(required=True)
    selection.add_argument("message_id", nargs="?", help="existing question's message ID")
    selection.add_argument("--session-id", help="resume the latest question in this chat")
    _add_wait_options(resume)

    upload = subparsers.add_parser("upload", help="upload a PDF and queue document preparation")
    upload.set_defaults(_gui_workflow=_upload)
    upload.add_argument("file", type=Path, help="local PDF file")
    upload.add_argument("--extractor", choices=_EXTRACTORS, help="override the application's PDF extractor")
    upload.add_argument("--declared-language", help="language of the PDF, if known")
    _add_idempotency_key(upload, "reuse the same key when retrying this upload")

    replacement = subparsers.add_parser("replace-upload", help="upload a replacement for an unprocessed PDF")
    replacement.set_defaults(_gui_workflow=_replace_upload)
    replacement.add_argument("upload_id", help="original upload ID from the unprocessed document list")
    replacement.add_argument("file", type=Path, help="local replacement PDF file")
    _add_idempotency_key(replacement, "reuse the same key when retrying this replacement")


def _add_wait_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--no-wait", action="store_true", help="return the current message immediately")
    parser.add_argument(
        "--timeout", type=_positive_seconds, default=_DEFAULT_WAIT_SECONDS, metavar="SECONDS",
        help="limit time spent waiting for an admitted question (default: %(default)s seconds)",
    )


def _positive_seconds(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("timeout must be a finite positive number of seconds")
    return seconds


def _add_idempotency_key(parser: argparse.ArgumentParser, help_text: str) -> None:
    parser.add_argument("--idempotency-key", help=help_text)


def _add_evidence_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--effort", choices=("standard", "thorough"),
        help="override the saved chat effort preference for this question",
    )
    parser.add_argument("--evidence-lane-profile-id", help="override the application's evidence profile")


def run_workflow(args: argparse.Namespace, client: GuiApiClient) -> dict[str, Any]:
    return args._gui_workflow(args, client)


def _identifier(value: str) -> str:
    if not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError("invalid RAGI identifier")
    return quote(value, safe="")


def _key_header(key: str | None) -> dict[str, str]:
    if key is None:
        key = str(uuid.uuid4())
    if not key or any(not 33 <= ord(character) <= 126 for character in key):
        raise ValueError("idempotency key must contain visible ASCII characters")
    return {"Idempotency-Key": key}


def _topic_scope(
    topics: dict[str, Any], session: dict[str, Any], *, selected_topics: tuple[str, ...] = (),
    use_saved: bool = False, include_edits: bool = False,
) -> dict[str, Any]:
    saved_ids = session.get("selected_project_ids")
    versioned = topics.get("single_chat_enabled")
    if include_edits and not versioned:
        raise ValueError("This server does not support an explicit edit choice.")
    if not topics.get("project_selection_enabled"):
        if selected_topics or use_saved or saved_ids:
            raise ValueError("Topic selection is paused. Start a new chat about the open topic.")
        if topics.get("active_topic_paused"):
            raise ValueError("Resume topic modifications before asking about the working copy.")
        if topics.get("editing_closed"):
            raise ValueError("Open a topic for editing before asking about the working copy.")
        return {}

    cards = topics["cards"]
    active_id = next((card["body_id"] for card in cards if card["is_active"]), None)
    if selected_topics:
        topic_ids = list(dict.fromkeys(_topic_id(topic, cards) for topic in selected_topics))
    elif saved_ids and versioned:
        topic_ids = list(saved_ids)
    elif saved_ids:
        # The server reuses the session selection and resolves the latest saved versions.
        return {}
    elif active_id is not None and (versioned or use_saved or not topics.get("active_topic_paused")):
        topic_ids = [active_id]
    elif topics.get("unsaved_work"):
        guidance = (
            "The working topic is unsaved. Add any PDFs it still needs and use "
            "`gui call save-knowledge-body` to name and save it before asking."
        )
        if cards:
            guidance += " You can use --topic to ask about an existing saved topic."
        raise ValueError(guidance)
    else:
        raise ValueError("Choose at least one saved topic with --topic before asking a question.")

    if topics.get("full_text_chat") and len(topic_ids) != 1:
        raise ValueError("Select one Topic for full-text Chat. Its papers will be read together.")
    if versioned:
        by_id = {item["body_id"]:item for item in cards}
        if any(key not in by_id for key in topic_ids):
            raise ValueError("The selection changed. Choose the topics again.")
        choices = [{"project_id":key,"version_id":by_id[key]["selected_version_id"]} for key in topic_ids]
        if include_edits:
            if (not active_id or active_id not in topic_ids or topics.get("active_topic_paused")
                    or topics.get("editing_closed") or not by_id[active_id].get("is_modified")
                    or not by_id[active_id].get("working_pointer_digest")):
                raise ValueError("Select the open, modified topic and resume editing to include edits.")
            choices[topic_ids.index(active_id)]["working_pointer_digest"] = by_id[active_id]["working_pointer_digest"]
        return {"selection": {"version":2,"topics":choices}}

    if (
        active_id is not None and topic_ids == [active_id] and not use_saved
        and not saved_ids and not topics.get("active_topic_paused")
    ):
        return {"working_topic_id": active_id}
    return {"project_ids": topic_ids}


def _require_initial_setup(client: GuiApiClient, topics: dict[str, Any]) -> None:
    if topics["cards"] or topics.get("unsaved_work"):
        return
    if topics.get("editing_closed"):
        raise ValueError(
            "No topics are saved or open. Start a topic with `gui call new-knowledge-body`, "
            "upload PDFs and save the topic before asking."
        )
    startup = client.request("GET", "/api/v1/knowledge-bodies")["startup"]
    if startup["state"] == "empty_uninitialized":
        raise ValueError(
            "Initialize the empty library with `gui call initialize-knowledge-body`. "
            "Use `gui describe initialize-knowledge-body` for its request fields. "
            "Then upload PDFs and save the topic before asking."
        )
    if not startup["workers_admitted"]:
        raise ValueError(
            f"The library needs attention before it can answer questions ({startup['reason_code']}). "
            "Check the body of knowledge in Status & Settings."
        )


def _topic_id(value: str, cards: list[dict[str, Any]]) -> str:
    for card in cards:
        if card["body_id"] == value:
            return card["body_id"]
    for card in cards:
        if card["title"].casefold() == value.casefold():
            return card["body_id"]
    raise ValueError(f"Unknown saved topic {value!r}. Use a topic ID or exact title from the topic list.")


def _supported_answer_details(health: dict[str, Any]) -> list[str]:
    advertised = health.get("answer_detail_modes", ()) if health.get("answer_detail_supported") else ()
    return [mode for mode in _ANSWER_DETAILS if mode in advertised] or ["standard"]


def _default_effort(preferences: dict[str, Any], health: dict[str, Any]) -> str:
    return "standard" if health.get("chat_execution_rollback") else preferences["effort"]


def _answer_options(args: argparse.Namespace, client: GuiApiClient) -> tuple[str, str]:
    if args.answer_detail is not None and args.effort is not None:
        return args.answer_detail, args.effort
    preferences = client.request("GET", "/api/v1/chat/preferences")
    health = client.request("GET", "/api/v1/health")
    supported = _supported_answer_details(health)
    answer_detail = preferences["answer_detail"]
    if answer_detail not in supported:
        answer_detail = "standard" if "standard" in supported else supported[0]
    return args.answer_detail or answer_detail, args.effort or _default_effort(preferences, health)


def _evidence_profile_id(args: argparse.Namespace, client: GuiApiClient) -> str:
    if args.evidence_lane_profile_id is not None:
        return args.evidence_lane_profile_id
    return client.request("GET", "/api/v1/evidence-lane-profiles")["default_profile_id"]


def _open_session(client: GuiApiClient, session_id: str) -> dict[str, Any]:
    session = client.request("GET", f"{_SESSIONS}/{_identifier(session_id)}", query={"limit": 1})
    if session["read_only"]:
        raise ValueError("This chat is read-only. Start a new chat to ask about the current topic.")
    return session


def _ask(args: argparse.Namespace, client: GuiApiClient) -> dict[str, Any]:
    question = args.question.strip()
    if not question or len(question) > 20_000:
        raise ValueError("Provide a question between 1 and 20000 characters.")
    if args.idempotency_key is not None and args.session_id is None:
        raise ValueError("--idempotency-key requires --session-id because question keys belong to a chat.")
    headers = _key_header(args.idempotency_key)
    session = {}
    if args.session_id is not None:
        session = _open_session(client, args.session_id)
    topics = client.request("GET", "/api/v1/topics")
    _require_initial_setup(client, topics)
    scope = _topic_scope(topics, session, selected_topics=tuple(args.topic), use_saved=args.saved, include_edits=args.include_edits)
    ids = (scope.get("project_ids") or [p["project_id"] for p in scope.get("selection", {}).get("topics", [])]
           or ([scope["working_topic_id"]] if scope.get("working_topic_id") else session.get("selected_project_ids") or []))
    if any(c["body_id"] in ids and c.get("guidance_damaged") for c in topics["cards"]):
        raise ValueError("Guidance could not be verified. Deselect the affected Topic and check its library backup.")
    revisions = {c["body_id"]: c["guidance_revision"] for c in topics["cards"]
                 if c["body_id"] in ids and c.get("guidance_revision") is not None}
    if revisions:
        scope.update(guidance_revisions=revisions, disable_guidance=args.without_guidance)
    answer_detail, effort = _answer_options(args, client)
    body = {
        "question": question,
        "answer_detail": answer_detail,
        "effort": effort,
        "evidence_lane_profile_id": _evidence_profile_id(args, client),
        **scope,
    }
    if not session:
        session = client.request("POST", _SESSIONS)
    return _submit_message(args, client, session["session_id"], body, headers)


def _expand(args: argparse.Namespace, client: GuiApiClient) -> dict[str, Any]:
    headers = _key_header(args.idempotency_key)
    predecessor = client.request("GET", f"{_MESSAGES}/{_identifier(args.message_id)}")
    job = predecessor["job"]
    if (
        job["state"] != "completed" or job.get("chat_outcome") not in _ANSWER_OUTCOMES
        or not predecessor.get("answer_text")
    ):
        raise ValueError("Expansion requires a completed or partial answer.")
    session = _open_session(client, predecessor["session_id"])
    topics = client.request("GET", "/api/v1/topics")
    project_scope = predecessor.get("project_scope")
    if predecessor.get("guidance_working_topic"):
        scope = _topic_scope(topics, session)
        if scope.get("working_topic_id") != predecessor["guidance_working_topic"]:
            raise ValueError("Restore the original working Topic before expanding this answer.")
    elif project_scope is not None:
        if not topics.get("project_selection_enabled"):
            raise ValueError("Topic selection is paused. Resume it before expanding a saved-topic answer.")
        ids = tuple(project["project_id"] for project in project_scope["projects"])
        scope = (_topic_scope(topics, session, selected_topics=ids, use_saved=True)
                 if topics.get("single_chat_enabled") else {"project_ids":list(ids)})
        if topics.get("single_chat_enabled") and [item["version_id"] for item in scope["selection"]["topics"]] != [
            project["version_id"] for project in project_scope["projects"]
        ]:
            raise ValueError("This answer used a different version. Ask again with an explicit selection.")
    else:
        if session.get("selected_project_ids"):
            raise ValueError("This chat now uses saved topics. It cannot expand this working-copy answer.")
        scope = _topic_scope(topics, session)

    health = client.request("GET", "/api/v1/health")
    answer_detail = _expansion_detail(predecessor, health)
    effort = args.effort
    if effort is None:
        preferences = client.request("GET", "/api/v1/chat/preferences")
        effort = _default_effort(preferences, health)
    body = {
        "question": predecessor["question"],
        "expand_from_message_id": predecessor["message_id"],
        "answer_detail": answer_detail,
        "effort": effort,
        "evidence_lane_profile_id": _evidence_profile_id(args, client),
        **scope,
    }
    return _submit_message(args, client, session["session_id"], body, headers)


def _expansion_detail(predecessor: dict[str, Any], health: dict[str, Any]) -> str:
    if not health.get("answer_detail_supported"):
        raise ValueError("This application profile does not support expanding answers.")
    current = predecessor.get("effective_answer_detail")
    if current not in _ANSWER_DETAILS:
        current = "standard"
    supported = _supported_answer_details(health)
    for mode in _ANSWER_DETAILS[_ANSWER_DETAILS.index(current) + 1:]:
        if mode in supported:
            return mode
    if current != "expanded" and current in supported and predecessor.get("evidence_limitations"):
        return current
    raise ValueError("There is no available expansion for this answer in the current application profile.")


def _submit_message(
    args: argparse.Namespace, client: GuiApiClient, session_id: str,
    body: dict[str, Any], headers: dict[str, str],
) -> dict[str, Any]:
    context = {
        "session_id": session_id,
        "idempotency_key": headers["Idempotency-Key"],
        **{key: value for key, value in body.items() if key != "question"},
    }
    try:
        message = client.request(
            "POST", f"{_SESSIONS}/{_identifier(session_id)}/messages", body=body, headers=headers,
        )
    except GuiApiError as error:
        error.context = context
        raise
    if args.no_wait:
        return message
    return _wait_for_message(client, message["message_id"], args.timeout, context=context)


def _resume(args: argparse.Namespace, client: GuiApiClient) -> dict[str, Any]:
    if args.session_id is not None:
        session = client.request("GET", f"{_SESSIONS}/{_identifier(args.session_id)}", query={"limit": 1})
        if not session["messages"]:
            raise ValueError("This chat has no submitted questions.")
        message_id = session["messages"][-1]["message_id"]
    else:
        message_id = args.message_id
    return _wait_for_message(client, message_id, args.timeout, wait=not args.no_wait)


def _wait_for_message(
    client: GuiApiClient, message_id: str, timeout: float, *, wait: bool = True,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = f"{_MESSAGES}/{_identifier(message_id)}"
    deadline = time.monotonic() + timeout
    try:
        if not wait:
            return client.request("GET", path)
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                message = client.request("GET", path, timeout=remaining)
            except GuiApiError:
                if time.monotonic() < deadline:
                    raise
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if message["job"]["state"] in _TERMINAL_STATES:
                return message
            time.sleep(min(1.0, remaining))
        raise GuiApiError(
            f"Timed out waiting for message {message_id}. Use `gui resume` with this message ID."
        )
    except GuiApiError as error:
        error.context = {**(context or {}), "message_id": message_id}
        raise


def _upload(args: argparse.Namespace, client: GuiApiClient) -> dict[str, Any]:
    file = _upload_file(args.file)
    headers = _key_header(args.idempotency_key)
    extractor = args.extractor
    if extractor is None:
        settings = client.request("GET", "/api/v1/ingestion-settings")
        extractor = settings.get("default_extractor")
        if extractor not in _EXTRACTORS:
            raise ValueError("The application did not report a PDF extractor. Supply --extractor.")
    body = {"extractor": extractor}
    if args.declared_language is not None:
        body["declared_language"] = args.declared_language
    try:
        return client.request("POST", "/api/v1/uploads", files={"file": file}, body=body, headers=headers)
    except GuiApiError as error:
        error.context = {"idempotency_key": headers["Idempotency-Key"], "extractor": extractor}
        raise


def _replace_upload(args: argparse.Namespace, client: GuiApiClient) -> dict[str, Any]:
    file = _upload_file(args.file)
    flow_key = args.idempotency_key
    if flow_key is None:
        flow_key = f"document-recovery:{uuid.uuid4()}"
    headers = _key_header(flow_key)
    path = f"/api/v1/documents/unprocessed/{_identifier(args.upload_id)}/replacement"
    try:
        return client.request("POST", path, files={"file": file}, headers=headers)
    except GuiApiError as error:
        error.context = {"idempotency_key": flow_key, "upload_id": args.upload_id}
        raise


def _upload_file(file: Path) -> Path:
    file = file.expanduser()
    if not file.is_file():
        raise ValueError(f"The upload file is unavailable: {file}")
    return file
