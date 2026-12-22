"""Drive Chat and its source checks with invented answers from recording transports."""

import json
import re

import pytest

from super_rag.library.services import DocumentLibraryServices
from super_rag.library.workflow import DocumentLibraryApplication
from super_rag.retrieval.answer_pipeline import ReaderVariant
from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.semantic_capabilities import SemanticQuestionPlanProposal
from super_rag.semantic import profiles
from super_rag.semantic.providers import (
    SemanticProviderReadiness,
    SemanticProviderResponse,
    SemanticProviderUsage,
)
from tests.integration.test_super_rag_single_chat import FRESH, QUESTION
from tests.integration.test_super_rag_single_chat import chat as chat

PATH = "/api/v1/chat/passage-search"
ENTRY = "Synthetic source entry"
PURPOSE = "Look for a subsequent correction to the entry."
SEARCH = "Synthetic source entry correction erratum"
UPDATE = "Erratum replaces former wording with Zephyr."


def recorded_reader(
    monkeypatch, runtime, profile, *, no_lead=False, withhold=False, adjacent=False, writer=None
):
    original = runtime.services.application
    application = DocumentLibraryApplication(
        runtime.store,
        retrieval_profile=original.retrieval_profile,
        request_budget=original.request_budget,
        now=original.now,
        reader_variant=ReaderVariant.claim_plan,
        semantic_pipeline_profile=profile,
        writer_input_policy=writer,
    )
    runtime.services = DocumentLibraryServices(application)
    calls = []
    proposal = SemanticQuestionPlanProposal.model_validate(
        dict(
            question_digest=text_digest(QUESTION),
            answer_shape="Identify the source reference.",
            clarification_required=False,
            requirements=[
                dict(
                    alias="R1",
                    requested_value="the synthetic source entry",
                    expected_contribution="Identify the reference.",
                    completion_criterion="Name the entry.",
                    task_role="direct",
                    query_expansions=["synthetic source entry", "reference entry"],
                )
            ],
        )
    )

    if writer:
        from super_rag.retrieval.semantic_capabilities import (
            AdaptiveSemanticObligationQuestionPlanProposal,
        )

        proposal = AdaptiveSemanticObligationQuestionPlanProposal.model_validate(
            dict(
                proposal.model_dump(mode="json"),
                effective_answer_detail="standard",
                adaptive_context_modes=["focused_passages"],
                retrieval_obligations=[
                    dict(
                        alias="O1",
                        parent_requirement_aliases=["R1"],
                        evidence_need="Find the original entry.",
                        completion_criterion="The entry is named.",
                        query_expansions=["synthetic source entry"],
                        materiality="material",
                        explicit_question_subject=False,
                    )
                ],
            )
        )
    revised = False

    def reply(kind, prompt, schema):
        nonlocal revised
        if kind == "question-plan":
            return proposal.model_dump(mode="json")
        if kind == "answer-contract-review":
            return dict(
                question_digest=proposal.question_digest,
                proposed_contract_digest=canonical_digest(proposal),
                action="accept",
                missing_or_under_specified_aliases=[],
                unnecessary_or_overreaching_aliases=[],
                inconsistencies=[],
                reasons=["The user requested the name of the reference."],
                revision_instructions=[],
            )
        if kind == "evidence-assessment":
            texts = re.findall(r'<source alias="(\w+)">\n(.*?)\n</source>', prompt, flags=re.S)
            alias = next(alias for alias, text in texts if ENTRY in text)
            correction = next((key for key, text in texts if UPDATE in text), None)
            revised = correction is not None
            need = re.search(r'"requirement_id":\s*"([^"]+)"', prompt).group(1)
            if writer:
                obligation = re.search(r'"obligation_id":\s*"([^"]+)"', prompt).group(1)
                covered = dict(
                    state="covered", evidence_aliases=[alias], support_summary="Entry named."
                )
                return dict(
                    status="sufficient",
                    disposition="answer",
                    assessed_requirement_ids=[need],
                    assessed_obligation_ids=[obligation],
                    relevant_evidence_aliases=[alias],
                    requirement_coverage=[dict(requirement_id=need, **covered)],
                    obligation_coverage=[dict(obligation_id=obligation, **covered)],
                    issue="none",
                    reasons=["The entry is named directly."],
                )
            return dict(
                status="insufficient" if withhold else "sufficient",
                disposition="abstain" if withhold else "answer",
                assessed_requirement_ids=[need],
                relevant_evidence_aliases=[alias, correction] if correction else [alias],
                missing_requirement_ids=[need] if withhold else [],
                requirement_coverage=[
                    dict(
                        requirement_id=need,
                        state="missing_recoverable",
                        evidence_aliases=[alias],
                        gap_description="Check the adjoining paragraph.",
                        adjacent_context_needed=True,
                    )
                ]
                if adjacent
                else [],
                issue="reasoning_uncertainty" if withhold else "none",
                reasons=[
                    "The requested relationship is not established."
                    if withhold
                    else "The entry is named directly."
                ],
            )
        if kind == "follow-up":
            if withhold and "action" in schema["properties"]:
                return dict(
                    action="stop",
                    query=None,
                    requirement_ids=[],
                    queries=[],
                    reasons=["No further lead."],
                )
            assert "searches" in schema["properties"]
            lines = prompt.split("NUMBERED PASSAGES\n")[1].splitlines()
            passage = next(int(v.split(". ")[0]) for v in lines if ENTRY in v)
            if no_lead:
                return dict(searches=[])
            return dict(
                searches=[
                    dict(
                        passage=passage,
                        need=1,
                        cue=ENTRY,
                        relation="correction",
                        query=SEARCH,
                        reason=PURPOSE,
                    )
                ]
            )
        if kind == "claim-extraction" and writer:
            span = re.search(r"\[((E\d+)S\d+)\] Reference: Synthetic source entry", prompt)
            return dict(
                claims=[
                    dict(
                        claim_alias="C1", source_span_id=span.group(1),
                        evidence_aliases=[span.group(2)], requirement_aliases=["R1"],
                    )
                ],
            )
        if kind == "claim-extraction":
            sources = re.findall(r'<source alias="(\w+)">\n(.*?)\n</source>', prompt, flags=re.S)
            return dict(
                claims=[
                    dict(
                        claim_alias=f"C{i}",
                        text=fact,
                        exact_quote=fact,
                        evidence_aliases=[next(key for key, text in sources if fact in text)],
                        requirement_aliases=["R1"],
                        qualifiers=[],
                    )
                    for i, fact in enumerate([ENTRY, UPDATE] if revised else [ENTRY], 1)
                ]
            )
        claims = ["C1", "C2"] if revised else ["C1"]
        if kind == "answer-draft":
            return dict(
                units=[
                    dict(
                        text=ENTRY + ". " + UPDATE if revised else ENTRY,
                        claim_aliases=claims,
                        requirement_aliases=["R1"],
                        unit_kind="direct_answer",
                    )
                ],
                limitations=[],
            )
        if kind == "factual-review" and "factual_review" in schema["properties"]:
            factual = reply(kind, prompt, {"properties": {}})
            useful = reply("usefulness-review", prompt, schema)
            return dict(
                factual_review=dict(
                    factual,
                    retained_unit_indexes=[0],
                    retained_set_releaseable=True,
                    retained_set_release_reasons=["Complete and accurate."],
                ),
                usefulness_review=dict(
                    useful,
                    gap_classification="none",
                    requirement_findings=[
                        dict(
                            requirement_alias="R1",
                            decision="fulfilled",
                            used_claim_aliases=claims,
                            reasons=["The name matches."],
                        ),
                    ],
                    limitation_findings=[],
                ),
            )
        if kind == "factual-review":
            return dict(
                accepted=True,
                unsupported_unit_indexes=[],
                finding_codes=[],
                reasons=["The reference is literal."],
                unit_reviews=[
                    dict(
                        unit_index=0,
                        decision="supported",
                        claim_aliases=claims,
                        reasons=["The reference matches the passage."],
                    )
                ],
            )
        if kind == "usefulness-review":
            if withhold:
                return dict(
                    action="insufficient_evidence",
                    missing_requirement_aliases=["R1"],
                    gap_classification="corpus_absent",
                    reasons=["The source does not establish the requested relationship."],
                )
            return dict(
                action="accept",
                missing_requirement_aliases=[],
                reasons=["The reference answers the question."],
            )
        raise AssertionError(kind)

    def invoke(self, *, binding, prompt, output_schema, **kwargs):
        kind = binding.task_kind.value
        calls.append((kind, prompt))
        result = reply(kind, prompt, output_schema)
        return SemanticProviderResponse(
            output_json=json.dumps(result),
            usage=SemanticProviderUsage(input_tokens=400, output_tokens=160),
        )

    for cls in (profiles.CodexCliSemanticProvider, profiles.OllamaSemanticProvider):
        monkeypatch.setattr(cls, "invoke", invoke)
        monkeypatch.setattr(
            cls,
            "preflight",
            lambda self: SemanticProviderReadiness(
                ready=True, execution_identity=profile.execution_identity
            ),
        )
    return calls


@pytest.mark.parametrize("mode", ["W", "S"])
@pytest.mark.parametrize(
    "profile",
    [profiles.CODEX_SEMANTIC_PROFILE_V2, profiles.OLLAMA_SEMANTIC_PROFILE_V2],
    ids=["service", "local"],
)
def test_chat_records_discovery_on_one_workflow_and_returns_only_checked_sources(
    chat, monkeypatch, profile, mode
):
    calls = recorded_reader(monkeypatch, chat.runtime, profile)
    assert (
        chat.client.patch(PATH, json=dict(enabled=True, expected_enabled=False)).status_code == 200
    )
    job = chat(mode, profile=FRESH)
    message = job["message"]
    assert job["policy"]["passage_informed_search"]
    assert message["answer_text"].startswith(ENTRY) and message["citations"]
    assert message["answer_citation_count"] == len(message["citations"])
    assert message["answer_word_count"] == len(message["answer_text"].split())
    assert sum(kind == "follow-up" for kind, _ in calls) == 1
    assert all(PURPOSE not in prompt and SEARCH not in prompt for _, prompt in calls)
    assert "factual-review" in dict(calls) and "usefulness-review" in dict(calls)
    assert any("Passage-informed search" in note for note in message["processing_notes"])
    with chat.runtime.database.connect() as connection:
        stored = connection.execute(
            "SELECT record_json FROM chat_observations WHERE message_id=?", (message["message_id"],)
        ).fetchone()[0]
    assert all(text not in stored for text in (PURPOSE, SEARCH, ENTRY, QUESTION))
    assert json.loads(stored)["passage_search"]["state"] in (
        "no_new_evidence",
        "reviewed",
        "not_retained",
    )
    calls.clear()
    assert (
        chat.client.patch(PATH, json=dict(enabled=False, expected_enabled=True)).status_code == 200
    )
    again = chat(mode, profile=FRESH)
    assert again["citations"] == job["citations"]
    assert not any(
        "Passage-informed search" in note for note in again["message"]["processing_notes"]
    )
    assert not any(kind == "follow-up" for kind, _ in calls)


def test_a_verified_answer_and_its_original_sources_survive_switch_changes(chat):
    first = chat("S")["message"]
    assert (
        chat.client.patch(PATH, json=dict(enabled=True, expected_enabled=False)).status_code == 200
    )
    repeated = chat("W")["message"]
    assert repeated["exact_memory_shortcut_used"]
    assert first["answer_text"] == repeated["answer_text"]
    assert first["citations"] == repeated["citations"]
    assert any("verified answer" in note for note in repeated["processing_notes"])
    with chat.runtime.database.connect() as connection:
        stored = connection.execute(
            "SELECT record_json FROM chat_observations WHERE message_id=?",
            (repeated["message_id"],),
        ).fetchone()[0]
    assert json.loads(stored)["passage_search"] == {"state": "preserved_answer"}
    assert json.loads(stored)["reuse"] == "exact"


@pytest.mark.parametrize("exclude_seen", [False, True])
def test_only_the_permitted_edition_can_contribute_a_new_document_and_final_citation(
    chat, tmp_path, monkeypatch, exclude_seen
):
    from tests.unit import test_super_rag_document_library as fixtures

    source = fixtures.GOLDEN
    root = tmp_path / "errata"
    root.mkdir()
    (root / "reconstruction.json").write_bytes((source / "reconstruction.json").read_bytes())
    ir = json.loads((source / "document-ir.json").read_text())
    for i, item in enumerate(ir["elements"]):
        item["text"] = UPDATE if i == 1 else f"Additional notes {i}."
    (root / "document-ir.json").write_text(json.dumps(ir))
    monkeypatch.setattr(fixtures, "GOLDEN", root)
    store = chat.runtime.store
    doc = store.inbox / "new-edition.pdf"
    doc.write_bytes(fixtures.SOURCE.read_bytes() + b"\n% errata\n")
    importer = DocumentLibraryApplication(
        store, reconstructor=fixtures._FixtureReconstructor(run_scoped=True)
    )
    assert importer.process_document(doc, run_id="test:errata").ingested_count == 1
    # Tiny collections can fit both sources into the first request. Give
    # lower-ranked distractors the same vocabulary as the original question.
    for j in range(8):
        for i, item in enumerate(ir["elements"]):
            item["text"] = f"Background on the synthetic listing issued in volume {j} at page {i}."
        (root / "document-ir.json").write_text(json.dumps(ir))
        other = store.inbox / f"volume-{j}.pdf"
        other.write_bytes(fixtures.SOURCE.read_bytes() + f"\n% volume {j}\n".encode())
        assert importer.process_document(other, run_id=f"test:volume-{j}").ingested_count == 1
    calls = recorded_reader(monkeypatch, chat.runtime, profiles.CODEX_SEMANTIC_PROFILE_V2)
    assert (
        chat.client.patch(PATH, json=dict(enabled=True, expected_enabled=False)).status_code == 200
    )
    original = chat("S", profile=FRESH)["message"]
    assert UPDATE not in original["answer_text"] and not any("Zephyr" in p for _, p in calls)
    calls.clear()
    if exclude_seen:
        from tests.integration.test_super_rag_single_chat import PRODUCTION

        require_multiple_scopes(monkeypatch)
        enriched = chat("E", eff="thorough", profile=PRODUCTION)["message"]
    else:
        enriched = chat("E", profile=FRESH)["message"]
    assert sum(k == "follow-up" for k, _ in calls) == 1
    assert UPDATE not in next(p for k, p in calls if k == "follow-up")
    assert UPDATE in enriched["answer_text"] and len(enriched["citations"]) == 2
    assert len({c["document_id"] for c in enriched["citations"]}) == 2
    with chat.runtime.database.connect() as connection:
        observed = json.loads(
            connection.execute(
                "SELECT record_json FROM chat_observations WHERE message_id=?",
                (enriched["message_id"],),
            ).fetchone()[0]
        )
    record = observed["passage_search"]
    assert record["state"] == "reviewed"
    (single,) = record["links"]
    assert single["trigger_cited"] and single["cited"]
    assert {single["source"], *single["cited"]} == set(enriched["evidence_ids"])
    assert all(k not in json.dumps(record) for k in (PURPOSE, SEARCH, UPDATE, ENTRY))


def test_ordinary_working_library_honours_the_setting_without_the_single_chat_rollout(
    chat, monkeypatch
):
    chat.runtime.single_chat_enabled = False
    calls = recorded_reader(monkeypatch, chat.runtime, profiles.OLLAMA_SEMANTIC_PROFILE_V2)
    assert (
        chat.client.patch(PATH, json=dict(enabled=True, expected_enabled=False)).status_code == 200
    )
    result = chat("W", profile=FRESH)
    assert result["policy"]["passage_informed_search"]
    assert sum(kind == "follow-up" for kind, _ in calls) == 1
    assert any("Passage-informed search" in note for note in result["message"]["processing_notes"])


@pytest.mark.parametrize("enabled", [False, True])
def test_blocked_repeat_never_republishes_original_through_chat(chat, monkeypatch, enabled):
    from super_rag.ragi.contracts import JobKind
    from super_rag.wiki import memory
    from tests.integration.test_super_rag_single_chat import PRODUCTION, _submit_selection

    first = chat("S")["message"]
    assert first["answer_text"] and first["citations"]
    assert first["wiki_admission_status"] == "accepted"
    if enabled:
        assert (
            chat.client.patch(PATH, json={"enabled": True, "expected_enabled": False}).status_code
            == 200
        )
    original = memory.graph_allows_exact_answer_reuse
    checks = []

    def gate(snapshot, revision, *, graph_store):
        approved = original(snapshot, revision, graph_store=graph_store) and not checks
        checks.append(approved)
        return approved

    monkeypatch.setattr(memory, "graph_allows_exact_answer_reuse", gate)
    sid = chat.client.post("/api/v1/chat/sessions").json()["session_id"]
    submitted = _submit_selection(
        chat,
        sid,
        "last-check",
        [{"project_id": chat.project.project_id, "version_id": chat.project.version_id}],
        evidence_lane_profile_id=PRODUCTION.profile_id,
    )
    assert submitted.status_code == 202
    chat.runtime.process_one(JobKind.chat)
    msg = chat.runtime.database.get_message(submitted.json()["message_id"])
    assert checks == [True, False]
    assert msg.job.chat_outcome.value == "insufficient_evidence"
    assert msg.user_message and not msg.answer_text and not msg.answer_presentation
    assert not msg.citations and not msg.evidence_ids
    assert msg.exact_memory_shortcut_used and not msg.exact_memory_audit.passed
    assert not msg.wiki_contribution.exact_reused_revision_id
    assert not msg.wiki_revision_id and not msg.wiki_admission_status
    assert not msg.graph_publication_status
    assert not chat.runtime.database.get_reviewed_answer_claims(msg.message_id)
    assert not any("reused a verified answer" in note for note in msg.processing_notes)
    assert any("withheld" in note for note in msg.processing_notes) is enabled


@pytest.mark.parametrize("mode", ["W", "S"])
@pytest.mark.parametrize("first_enabled", [False, True])
def test_no_lead_with_fixed_decisions_keeps_original_answer_and_review(
    chat, monkeypatch, mode, first_enabled
):
    calls = recorded_reader(
        monkeypatch, chat.runtime, profiles.OLLAMA_SEMANTIC_PROFILE_V2, no_lead=True
    )
    outcomes = {}
    current = False
    for enabled in (first_enabled, not first_enabled):
        if enabled != current:
            assert (
                chat.client.patch(
                    PATH, json=dict(enabled=enabled, expected_enabled=current)
                ).status_code
                == 200
            )
            current = enabled
        calls.clear()
        job = chat(mode, profile=FRESH)
        message = job["message"]
        assert job["policy"].get("passage_informed_search", False) is enabled
        assert not message["exact_memory_shortcut_used"]
        assert sum(kind == "follow-up" for kind, _ in calls) == int(enabled)
        with chat.runtime.database.connect() as connection:
            stored = connection.execute(
                "SELECT record_json FROM chat_observations WHERE message_id=?",
                (message["message_id"],),
            ).fetchone()[0]
        observation = json.loads(stored)
        if enabled:
            assert observation["passage_search"]["state"] == "no_lead"
            assert not observation["passage_search"]["links"]
        assert message["answer_text"].startswith(ENTRY)
        assert message["citations"]
        required = {kind for kind, _ in calls}
        assert {
            "question-plan",
            "evidence-assessment",
            "claim-extraction",
            "answer-draft",
            "factual-review",
            "usefulness-review",
        } <= required
        outcomes[enabled] = (
            message["answer_text"],
            message["citations"],
            message["answer_presentation"],
            job["writer"],
            observation["search_calls"],
            [(k, p) for k, p in calls if k != "follow-up"],
        )
    assert outcomes[True] == outcomes[False]


@pytest.mark.parametrize("enabled", [False, True])
def test_inspected_sources_do_not_count_towards_a_withheld_answer(chat, monkeypatch, enabled):
    from super_rag.ragi.contracts import JobKind
    from tests.integration.test_super_rag_single_chat import PRODUCTION, _submit_selection

    calls = recorded_reader(
        monkeypatch, chat.runtime, profiles.OLLAMA_SEMANTIC_PROFILE_V2, no_lead=True, withhold=True
    )
    if enabled:
        assert (
            chat.client.patch(PATH, json=dict(enabled=True, expected_enabled=False)).status_code
            == 200
        )
    sid = chat.client.post("/api/v1/chat/sessions").json()["session_id"]
    submission = _submit_selection(
        chat,
        sid,
        "withhold-inspection",
        [{"project_id": chat.project.project_id, "version_id": chat.project.version_id}],
        evidence_lane_profile_id=PRODUCTION.profile_id,
    )
    assert submission.status_code == 202
    chat.runtime.process_one(JobKind.chat)
    mid = submission.json()["message_id"]
    msg = chat.runtime.database.get_message(mid)
    assert "evidence-assessment" in dict(calls)
    assert msg.job.chat_outcome.value == "insufficient_evidence"
    assert not msg.answer_text and not msg.answer_presentation
    assert msg.evidence_ids and msg.citations
    assert msg.answer_citation_count == msg.answer_word_count == 0
    assert not any(project.cited_evidence_count for project in msg.project_searches)
    assert not msg.wiki_admission_status and not msg.wiki_revision_id
    assert not chat.runtime.database.get_reviewed_answer_claims(mid)
    with chat.runtime.database.connect() as connection:
        obs = json.loads(
            connection.execute(
                "SELECT record_json FROM chat_observations WHERE message_id=?", (mid,)
            ).fetchone()[0]
        )
    assert msg.wiki_contribution.admitted_evidence_ids
    assert not msg.wiki_contribution.final_used_evidence_ids
    assert not obs["new_cited"] and not obs["prior_cited"]
    assert obs["reuse"] == "withheld"


def require_multiple_scopes(monkeypatch):
    from dataclasses import replace

    from super_rag.ragi import saved_project_search as saved
    from super_rag.retrieval.answer_detail import AdaptiveContextMode

    original = saved._plan_saved_question

    def compare(request, provider, session, **kwargs):
        planned = original(request, provider, session, **kwargs)
        plan = planned.question_requirement_plan
        multiple = type(plan).model_validate(
            {**plan.model_dump(), "adaptive_context_modes": (AdaptiveContextMode.multi_scope,)}
        )
        provider.configure_plan(multiple, kwargs["progress"])
        return replace(planned, question_requirement_plan=multiple)

    monkeypatch.setattr(saved, "_plan_saved_question", compare)


@pytest.mark.parametrize("mode", ["S", "W"])
def test_search_beyond_one_document_keeps_checked_answer_when_no_other_documents_exist(
    chat, monkeypatch, mode
):
    from tests.integration.test_super_rag_single_chat import PRODUCTION

    require_multiple_scopes(monkeypatch)
    calls = recorded_reader(monkeypatch, chat.runtime, profiles.OLLAMA_SEMANTIC_PROFILE_V2)
    assert (
        chat.client.patch(PATH, json=dict(enabled=True, expected_enabled=False)).status_code == 200
    )
    job = chat(mode, eff="thorough", profile=PRODUCTION)
    message = job["message"]
    assert message["answer_text"].startswith(ENTRY) and message["citations"]
    assert sum(k == "follow-up" for k, _ in calls) == 1
    with chat.runtime.database.connect() as connection:
        obs = json.loads(
            connection.execute(
                "SELECT record_json FROM chat_observations WHERE message_id=?",
                (message["message_id"],),
            ).fetchone()[0]
        )
    assert obs["passage_search"]["state"] == "no_new_evidence"
    assert not obs["passage_search"]["links"]


@pytest.mark.parametrize("enabled", [False, True])
def test_expiry_in_exact_source_check_cannot_publish_an_old_answer(chat, monkeypatch, enabled):
    from super_rag.ragi.contracts import JobKind
    from super_rag.runtime.executor import DeterministicRequestRunner
    from tests.integration.test_super_rag_single_chat import PRODUCTION, _submit_selection

    first = chat("S")["message"]
    assert first["answer_text"] and first["wiki_admission_status"] == "accepted"
    if enabled:
        assert (
            chat.client.patch(PATH, json=dict(enabled=True, expected_enabled=False)).status_code
            == 200
        )
    applied = []
    original = DeterministicRequestRunner.run

    def expire(self, request):
        if self.providers[0].name.startswith("exact-answer-memory-"):
            request.cancellation.expire()
            applied.append(True)
        return original(self, request)

    monkeypatch.setattr(DeterministicRequestRunner, "run", expire)
    sid = chat.client.post("/api/v1/chat/sessions").json()["session_id"]
    submission = _submit_selection(
        chat,
        sid,
        "expiring-repeat",
        [{"project_id": chat.project.project_id, "version_id": chat.project.version_id}],
        evidence_lane_profile_id=PRODUCTION.profile_id,
    )
    assert submission.status_code == 202
    chat.runtime.process_one(JobKind.chat)
    mid = submission.json()["message_id"]
    msg = chat.runtime.database.get_message(mid)
    assert applied == [True]
    assert msg.job.chat_outcome.value == "timeout"
    assert not msg.answer_text and not msg.citations and not msg.answer_presentation
    assert not msg.wiki_revision_id and not msg.wiki_admission_status
    assert not msg.graph_publication_status and not msg.evidence_ids
    assert not chat.runtime.database.get_reviewed_answer_claims(mid)
    assert not any("reused a verified answer" in n for n in msg.processing_notes)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("use_history", [False, True])
def test_saved_hybrid_chat_can_request_adjacent_text_in_either_history_mode(
    chat, monkeypatch, enabled, use_history
):
    from super_rag.ragi.contracts import JobKind
    from super_rag.ragi.saved_project_search import SavedProjectSearch
    from super_rag.runtime.executor import DeterministicRequestRunner
    from tests.integration.test_super_rag_single_chat import PRODUCTION, _submit_selection

    chat.hybrid()
    calls = recorded_reader(
        monkeypatch,
        chat.runtime,
        profiles.OLLAMA_SEMANTIC_PROFILE_V2,
        no_lead=True,
        withhold=True,
        adjacent=True,
    )
    runner = DeterministicRequestRunner.run
    methods = []

    def inspect(self, request):
        methods.append(
            {
                k
                for k in (
                    "recover_structural_context",
                    "recover_publication_context",
                    "prepare_reference_resolution",
                    "recover_reference_context",
                )
                if callable(getattr(self.providers[0], k, None))
            }
        )
        return runner(self, request)

    monkeypatch.setattr(DeterministicRequestRunner, "run", inspect)
    # The fixture normally records only the original question's projection.
    # Give its requirement expansions the same synthetic unit vector, too.
    embedding = chat.runtime.saved_embedding_provider
    embed = embedding.embed
    vector = next(iter(embedding.vectors_by_text_digest.values()))

    def expanded(request, **kwargs):
        embedding.vectors_by_text_digest = {
            **embedding.vectors_by_text_digest,
            **{item.text_digest: vector for item in request.items},
        }
        return embed(request, **kwargs)

    monkeypatch.setattr(embedding, "embed", expanded)
    ordinary = SavedProjectSearch.recover_structural_context
    reached = []

    def recover(self, request, **kwargs):
        reached.append(
            (
                tuple(request.anchor_evidence_ids),
                tuple(x.evidence_id for x in kwargs["admitted_source_leaves"]),
            )
        )
        return ordinary(self, request, **kwargs)

    monkeypatch.setattr(SavedProjectSearch, "recover_structural_context", recover)
    if enabled:
        assert (
            chat.client.patch(PATH, json=dict(enabled=True, expected_enabled=False)).status_code
            == 200
        )
    sid = chat.client.post("/api/v1/chat/sessions").json()["session_id"]
    submission = _submit_selection(
        chat,
        sid,
        "context-recovery",
        [{"project_id": chat.project.project_id, "version_id": chat.project.version_id}],
        evidence_lane_profile_id=(PRODUCTION if use_history else FRESH).profile_id,
    )
    assert submission.status_code == 202
    chat.runtime.process_one(JobKind.chat)
    msg = chat.runtime.database.get_message(submission.json()["message_id"])
    assert "evidence-assessment" in dict(calls)
    assert methods and all(len(s) == 4 for s in methods)
    assert reached and all(set(anchor) <= set(admitted) for anchor, admitted in reached)
    assert msg.job.chat_outcome.value == "insufficient_evidence"
    assert not msg.answer_text and not msg.wiki_revision_id

@pytest.mark.parametrize("order", ["WS", "SW", "ES", "SE"])
@pytest.mark.parametrize("earlier", ["approved-claims.v5", "approved-claims.v5-linked"])
def test_chat_rechecks_the_same_question_if_review_policy_changes(chat, monkeypatch, order, earlier):
    current = "approved-claims.v5" if earlier.endswith("-linked") else "approved-claims.v5-linked"
    profile = profiles.CODEX_SEMANTIC_PROFILE_V62
    calls = recorded_reader(monkeypatch, chat.runtime, profile, writer=earlier)
    original = chat(order[0])["message"]
    assert not original["exact_memory_shortcut_used"]
    assert original["answer_text"].startswith(ENTRY)
    original_citations = original["citations"]
    assert original_citations and "factual-review" in dict(calls)
    calls.clear()
    matching = chat(order[1])["message"]
    assert matching["exact_memory_shortcut_used"] and not calls
    assert matching["citations"] == original_citations
    changed_calls = recorded_reader(monkeypatch, chat.runtime, profile, writer=current)
    checked = chat(order[1])["message"]
    assert not checked["exact_memory_shortcut_used"]
    assert {"question-plan", "claim-extraction", "answer-draft", "factual-review"} <= dict(changed_calls).keys()
    assert checked["citations"] == original_citations
    assert checked["answer_text"] == original["answer_text"]
    changed_calls.clear()
    refreshed = chat(order[0])["message"]
    assert refreshed["exact_memory_shortcut_used"] and not changed_calls
    assert refreshed["citations"] == original_citations
