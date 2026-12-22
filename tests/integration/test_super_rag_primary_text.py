"""Direct reading goes through Chat permissions, real registration and atomic publication."""

import json
import re

import pytest

from super_rag.ragi.saved_project_search import SavedProjectSearch
from tests.integration.test_super_rag_direct_scientific_answers import (
    ENTRY,
    no_memory,
    options,
    run,
)
from tests.integration.test_super_rag_direct_scientific_answers import chat as chat
from tests.integration.test_super_rag_direct_scientific_answers import direct as direct
from tests.integration.test_super_rag_direct_scientific_answers import playback as playback
from tests.integration.test_super_rag_direct_scientific_answers import tmp_path as tmp_path
from tests.integration.test_super_rag_single_chat import QUESTION


def pointer(prompt):
    return next(
        n for n, t in re.findall(r'(?m)^([A-Z][0-9]+) (".*")$', prompt) if ENTRY in json.loads(t)
    )


def decision(action="complete", **kwargs):
    return dict(
        dict(
            decision=action,
            judgement="The cited description identifies the entry.",
            issues=[],
            calculations=[],
            request=None,
        ),
        **kwargs,
    )


def chat_decision(kind, action="complete", *, structural=False, remove=(), **kwargs):
    reply = decision(action, **kwargs)
    if kind == "answer-verification-primary.v4-review":
        reply["targets"] = [
            dict(paragraph=row["paragraph"], sentences=None if structural else [1],
                 remove=list(remove), reason=row["consequence"])
            for row in reply["issues"] if row["kind"] not in {"optional", "limitation"}
        ]
    return reply


def correct_sentence(text, reason, add=(), remove=()):
    change = dict(paragraph=1, edits=[dict(sentence=1, text=text)], add=list(add),
                  remove=list(remove), restructure=None)
    return dict(changes=[change], request=[], reason=reason)


def paragraph(label, text=ENTRY):
    return dict(text=text, references=[label])


@pytest.mark.parametrize("working", [True, False])
@pytest.mark.parametrize("outcome", ["complete", "partial"])
def test_full_reading_reaches_the_same_numbered_display_without_supplementary_ranking(
    chat, playback, direct, monkeypatch, working, outcome
):
    def forbidden(*a, **kw):
        pytest.fail("no conventional relevance ranking on this path")

    monkeypatch.setattr(SavedProjectSearch, "_search", forbidden)
    chat.runtime.chat_study_options = options("primary")

    def respond(kind, prompt):
        assert QUESTION in prompt
        label = pointer(prompt)
        if kind.endswith("-write"):
            return dict(paragraphs=[paragraph(label)], request=None)
        assert kind.endswith("-review") and "[1]" in prompt and label in prompt
        return decision(outcome)

    direct["respond"] = respond
    message = run(chat, working=working)
    assert message.get("answer_text") == ENTRY, (
        message["job"],
        [x for x, _ in direct["calls"]],
        direct["events"][-1:],
    )
    assert message["answer_presentation"]["plain_text"].startswith(ENTRY)
    assert message["job"]["chat_outcome"] == (
        "completed" if outcome == "complete" else "partial_answer"
    )
    assert len(message["citations"]) == 1 and ENTRY in message["citations"][0]["reviewed_context"]
    assert [k.rsplit("-", 1)[-1] for k, _ in direct["calls"]] == ["write", "review"]
    assert not playback["calls"]
    (seen,) = [d for k, d in direct["events"] if k == "primary_reading"]
    assert seen["table_labels"] == []
    assert [d for k, d in direct["events"] if k == "display"]
    no_memory(chat, message)


def test_repaired_links_and_targeted_rereading_precede_the_only_publication(chat, direct):
    chat.runtime.chat_study_options = options("primary")
    bad = "Unchecked premise."

    def respond(kind, prompt):
        label = pointer(prompt)
        if kind.endswith("-write"):
            return dict(paragraphs=[paragraph("X8888", bad)], request=None)
        if kind.endswith("-links"):
            return dict(changes=[dict(paragraph=1, references=[label])])
        if kind.endswith("-review"):
            if bad in prompt and len(direct["calls"]) in (3, 5):
                return decision(
                    "revise",
                    issues=[
                        dict(
                            paragraph=1,
                            kind="support",
                            consequence="Unclear name",
                            correction="Use the cited name",
                        )
                    ],
                    request=dict(
                        article=label[0],
                        question="Which name?",
                        importance="Correct the identification.",
                    )
                    if len(direct["calls"]) == 3
                    else None,
                )
            return decision()
        if kind.endswith("-read"):
            return dict(groups=[dict(why="Original name", locations=[label])])
        if kind.endswith("-correct"):
            return dict(
                changes=[dict(paragraph=1, replacement=[paragraph(label)])], reason="Correct name"
            )
        raise AssertionError(kind)

    direct["respond"] = respond
    message = run(chat)
    roles = [k.rsplit("-", 1)[-1] for k, _ in direct["calls"]]
    assert message.get("answer_text") == ENTRY, (message["job"], roles, direct["events"][-2:])
    assert roles == ["write", "links", "review", "read", "review", "correct", "review"]
    assert bad not in json.dumps(message)
    assert any(k == "primary_reread" for k, _ in direct["events"])
    no_memory(chat, message)


@pytest.mark.parametrize("bad", ["withhold", "malformed"])
def test_review_or_failure_does_not_leak_any_proposal(chat, direct, bad):
    chat.runtime.chat_study_options = options("primary")
    private = "Never an answer."

    def respond(kind, prompt):
        if kind.endswith("-write"):
            return dict(paragraphs=[paragraph(pointer(prompt), private)], request=None)
        return decision("withhold", judgement=private) if bad == "withhold" else {"no": private}

    direct["respond"] = respond
    message = run(chat)
    assert len(direct["calls"]) == 2 and not message.get("answer_text")
    assert private not in json.dumps(message)
    assert not any(k == "display" for k, _ in direct["events"])
    no_memory(chat, message)


def ready(chat, direct):
    chat.runtime.chat_study_options = options("primary")
    direct["respond"] = lambda k, p: (
        dict(paragraphs=[paragraph(pointer(p))], request=None)
        if k.endswith("-write")
        else decision("partial")
    )


@pytest.mark.parametrize(
    "field", ["verdict", "draft", "references", "raw", "reviews", "writers", "cancel"]
)
def test_original_approval_cannot_be_exchanged_between_decision_and_publication(
    chat, direct, monkeypatch, field
):
    from dataclasses import replace

    from super_rag.ragi import primary_text as primary

    ready(chat, direct)
    decide = primary.decisions.decide
    answer = primary.answer
    attempts = []

    def before(search, request, session, bundle):
        def alter(*a, **kw):
            value = decide(*a, **kw)
            assert value.shown
            attempts.append(field)
            if field == "verdict":
                return replace(value, decision="complete")
            if field == "draft":
                return replace(value, shown=replace(value.shown, text=ENTRY + " Unchecked."))
            if field == "references":
                return replace(value, shown=replace(value.shown, labels=(("Q88",),)))
            if field == "raw":
                session.raw_responses.clear()
            if field in {"reviews", "writers"}:
                getattr(session, field).clear()
            if field == "cancel":
                session.cancellation.set()
            return value

        monkeypatch.setattr(primary.decisions, "decide", alter)
        return answer(search, request, session, bundle)

    monkeypatch.setattr(primary, "answer", before)
    message = run(chat)
    assert (
        attempts == [field]
        and not message.get("answer_text")
        and not message.get("answer_presentation")
    )
    assert not any(k == "display" for k, _ in direct["events"])
    no_memory(chat, message)


def test_no_scope_escapes_and_no_submission_after_changed_sources(chat, direct, monkeypatch):
    from dataclasses import replace

    from super_rag.ragi import primary_text as primary
    from super_rag.ragi.chat_sources import SelectionChangedError

    ready(chat, direct)
    answer = primary.answer
    tried = []

    def before(search, request, session, bundle):
        for changes in (
            dict(tenant_scope="other"),
            dict(allowed_document_ids=frozenset({"foreign"})),
            dict(allowed_access_scope=frozenset({"private"})),
            dict(user_query="another question"),
        ):
            with pytest.raises((ValueError, SelectionChangedError)):
                primary.originals(search, replace(request, **changes), session, bundle)
            tried.append(changes)
        short = bundle.model_copy(
            update={
                "remote_context_disclosure": bundle.remote_context_disclosure.model_copy(
                    update={"maximum_remote_context_characters": 1}
                )
            }
        )
        with pytest.raises(ValueError, match="permission"):
            primary.originals(search, request, session, short)
        assert not direct["calls"]
        index = search._index(search._projects[0])
        first = next(iter(index.leaves))
        index.leaves[first] = index.leaves[first].model_copy(update={"text": "Altered."})
        return answer(search, request, session, bundle)

    monkeypatch.setattr(primary, "answer", before)
    message = run(chat)
    assert len(tried) == 4 and not message.get("answer_text") and not direct["calls"]
    no_memory(chat, message)


def test_only_the_exact_authorised_copy_can_be_restored_at_publication(chat, direct, monkeypatch):
    from super_rag.ragi.chat_sources import SelectionChangedError
    from super_rag.ragi.primary_text import Display

    ready(chat, direct)
    check = Display.check
    tried = []

    def inspect(self, message, gaps, notes):
        original = message.answer_presentation
        bad = original.model_copy(update={"plain_text": "Another answer."})
        for changed in [
            dict(answer_presentation=bad),
            dict(answer_text=ENTRY + " Extra."),
            dict(citations=()),
            dict(evidence_ids=()),
            dict(processing_notes=("Additional claim.",)),
            dict(limitations=("New claim.",)),
        ]:
            with pytest.raises(SelectionChangedError):
                check(self, message.model_copy(update=changed), gaps, notes)
            tried.append(changed)
        assert self.restore(None) == self.restore(bad) == original
        with pytest.raises(SelectionChangedError, match="exhausted"):
            self.restore(bad)
        return check(self, message, gaps, notes)

    monkeypatch.setattr(Display, "check", inspect)
    message = run(chat)
    assert len(tried) == 6 and message.get("answer_text") == ENTRY
    no_memory(chat, message)


@pytest.mark.parametrize("alteration", ["documents", "leaves", "citation", "lost writer", "index"])
def test_recheck_the_index_and_all_previous_responses_during_review(
    chat, direct, monkeypatch, alteration
):
    from super_rag.ragi import primary_text as primary
    from super_rag.retrieval.admission import SourceAuthority
    from super_rag.retrieval.contracts import text_digest

    ready(chat, direct)
    answer = primary.answer
    respond = direct["respond"]
    touched = []

    def before(search, request, session, bundle):
        def tamper(k, p):
            if k.endswith("-review"):
                touched.append(alteration)
                index = search._indexes[search._projects[0].project_id]
                item = next(leaf for leaf in index.leaves.values() if ENTRY in leaf.text)
                eid = primary.key(index, item.leaf_id)
                if alteration == "lost writer":
                    session.raw_responses.clear()
                elif alteration == "documents":
                    doc = index.documents[item.document_id]
                    index.documents[item.document_id] = doc.model_copy(
                        update=dict(
                            source_authority=next(
                                a for a in SourceAuthority if a != doc.source_authority
                            )
                        )
                    )
                elif alteration == "leaves":
                    index.leaves[item.leaf_id] = item.model_copy(
                        update=dict(generation_id="foreign")
                    )
                elif alteration == "index":
                    from copy import copy

                    search._indexes[index.project.project_id] = copy(index)
                else:
                    text = "Completely unrelated new original."
                    index.leaves[item.leaf_id] = item.model_copy(
                        update=dict(text=text, content_digest=text_digest(text))
                    )
                    search.citations[eid] = search.citations[eid].model_copy(
                        update=dict(excerpt=text, content_digest=text_digest(text))
                    )
            return respond(k, p)

        direct["respond"] = tamper
        return answer(search, request, session, bundle)

    monkeypatch.setattr(primary, "answer", before)
    message = run(chat)
    assert touched == [alteration] and not message.get("answer_text")
    assert not any(k == "display" for k, _ in direct["events"])
    no_memory(chat, message)


@pytest.mark.parametrize("target", ["question", "answer", "labels", "scope", "foreign"])
def test_the_exact_review_request_and_each_document_identity_are_bound(
    chat, direct, monkeypatch, target
):
    from dataclasses import replace

    from super_rag.ragi import primary_text as primary
    from super_rag.retrieval.direct_scientific_answers import science

    ready(chat, direct)
    review = science.review
    load = primary.originals
    attempts = []

    def change(*a, **kw):
        q, *rest = a
        attempts.append(target)
        if target == "foreign":
            return review(q + " And a different question?", *rest, **kw)
        call = review(*a, **kw)
        offset = len(call.prompt) - len(call.book.text)
        part = call.prompt[:offset]
        victim = {"question": QUESTION, "answer": ENTRY, "labels": "[1]"}[target]
        assert victim in part
        return replace(
            call, prompt=part.replace(victim, "Another question or conclusion.") + call.book.text
        )

    def roots(*a, **kw):
        collection = load(*a, **kw)
        attempts.append(target)
        return replace(collection, scope={k: "foreign:" + v for k, v in collection.scope.items()})

    if target == "scope":
        monkeypatch.setattr(primary, "originals", roots)
    else:
        monkeypatch.setattr(science, "review", change)
    message = run(chat)
    assert attempts == [target] and not message.get("answer_text")
    assert len(direct["calls"]) == (0 if target == "scope" else 1)
    no_memory(chat, message)


@pytest.mark.parametrize("size", [4000, 4001, 100001])
def test_a_preview_is_separate_from_the_complete_cited_text(chat, direct, monkeypatch, size):
    from super_rag.ragi import primary_text as primary
    from super_rag.retrieval.contracts import text_digest

    ready(chat, direct)
    answer = primary.answer
    text = "x" * (size - len(ENTRY)) + ENTRY

    def before(search, request, session, bundle):
        index = search._index(search._projects[0])
        item = next(leaf for leaf in index.leaves.values() if ENTRY in leaf.text)
        index.leaves[item.leaf_id] = item.model_copy(
            update=dict(text=text, content_digest=text_digest(text))
        )
        index.snapshot = index.snapshot.model_copy(
            update={"leaves": tuple(index.leaves[x.leaf_id] for x in index.snapshot.leaves)}
        )
        return answer(search, request, session, bundle)

    monkeypatch.setattr(primary, "answer", before)
    message = run(chat)
    if size > 100000:
        assert not direct["calls"] and not message.get("answer_text")
        assert any(k == "primary_unavailable" for k, _ in direct["events"])
    else:
        assert message.get("answer_text") == ENTRY
        card = message["citations"][0]
        assert card["excerpt"] == text[:4000] and card["reviewed_context"] == text
    no_memory(chat, message)


@pytest.mark.parametrize("when", ["before", "title", "writer", "reviewer"])
def test_whole_book_cannot_be_shortened_by_a_later_selection(chat, direct, monkeypatch, when):
    from dataclasses import replace

    from super_rag.ragi import primary_text as primary
    from super_rag.retrieval.direct_scientific_answers import reading, science

    ready(chat, direct)
    collect = primary.originals
    asked = []

    def reduce(book):
        asked.append(when)
        return reading.reading(
            tuple(
                replace(x, title="Changed title") if when == "title" else x
                for x in book.index.values()
                if when == "title" or ENTRY in x.text
            )
        )

    if when in {"before", "title"}:

        def change(*a, **kw):
            collection = collect(*a, **kw)
            return replace(collection, book=reduce(collection.book))

        monkeypatch.setattr(primary, "originals", change)
    else:
        action = "write" if when == "writer" else "review"
        original = getattr(science, action)

        def short(question, book, *a, **kw):
            return original(question, reduce(book), *a, **kw)

        monkeypatch.setattr(science, action, short)
    message = run(chat)
    assert asked == [when] and len(direct["calls"]) == int(when == "reviewer")
    assert not message.get("answer_text")
    no_memory(chat, message)


@pytest.mark.parametrize("attack", ["short", "extra", "title"])
def test_layout_cannot_replace_the_admitted_reading(chat, direct, monkeypatch, attack):
    from dataclasses import replace

    from super_rag.ragi import original_table_text
    from super_rag.retrieval.direct_scientific_answers import reading, science

    ready(chat, direct)
    tried = []

    def altered(book, *args):
        tried.append(True)
        if attack == "short":
            return science.subset(book, {k for k, v in book.index.items() if ENTRY in v.text})
        if attack == "title":
            return reading.reading(
                tuple(replace(x, title="Another.pdf") for x in book.index.values())
            )
        return replace(book, text=book.text + "More text.", fingerprint="").sealed()

    monkeypatch.setattr(original_table_text, "locate", altered)
    message = run(chat)
    assert tried and not direct["calls"] and not message.get("answer_text")
    no_memory(chat, message)


@pytest.mark.parametrize("working", [True, False])
def test_aligned_text_stays_with_the_correct_row_in_a_real_chat(chat, direct, monkeypatch, working):
    from types import SimpleNamespace as Obj

    from super_rag.ragi import primary_text as primary
    from super_rag.retrieval.contracts import text_digest
    from tests.unit.test_super_rag_original_table_text import mapped
    from tests.unit.test_super_rag_text_tables import proof

    ready(chat, direct)
    _, _, _, _, items, _, _ = mapped(monkeypatch)
    answer = primary.answer
    opened = []

    def before(search, request, session, bundle):
        index = search._index(search._projects[0])
        item = next(leaf for leaf in index.leaves.values() if ENTRY in leaf.text)
        index.leaves.clear()
        for i, entry in enumerate(items):
            entry.document_id = item.document_id
            entry.document_version = index.documents[item.document_id].document_version
            entry.page_index = item.page_index
            key = f"{item.leaf_id}-{i}"
            index.leaves[key] = item.model_copy(
                update=dict(
                    text=entry.text,
                    content_digest=text_digest(entry.text),
                    leaf_id=key,
                    element_ids=[entry.element_id],
                    source_order=item.source_order // 1000000 * 1000000 + i,
                )
            )
        index.snapshot = index.snapshot.model_copy(update={"leaves": tuple(index.leaves.values())})

        def load(store, doc):
            assert store is index.corpus and store is not None
            opened.append(doc.document_id)
            return Obj(
                document_id=doc.document_id,
                document_version=doc.document_version,
                raw_file_hash=Obj(digest=doc.raw_digest),
                elements=items,
            )

        monkeypatch.setattr(primary.original_table_text, "_load_retained_document_ir", load)
        return answer(search, request, session, bundle)

    refs = ["A3", "A4-5", "A8-9"]

    def respond(k, prompt):
        assert '["A4","A6","A8"]' in prompt
        if k.endswith("-write"):
            return dict(
                paragraphs=[dict(text="Mass rose by 9 mg.", references=refs)],
                request=dict(article="A", question="Which unit?", importance="Check the column."),
            )
        if k.endswith("-read"):
            return dict(groups=[dict(why="Mass in mg", locations=refs)])
        return decision(calculations=[dict(paragraph=1, calculation=proof().model_dump())])

    direct["respond"] = respond
    monkeypatch.setattr(primary, "answer", before)
    message = run(chat, working=working)
    assert len(opened) == 1
    assert message.get("answer_text") == "Mass rose by 9 mg."
    assert sorted(x["reviewed_context"] for x in message["citations"]) == sorted(
        ["Mass (mg)", "Dry", "Wet", "33", "42"]
    )
    assert len(direct["calls"]) == 3
    no_memory(chat, message)
