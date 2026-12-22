"""Exercise the new reading choices with real saved and working topics and isolated history."""

import json

import pytest

from super_rag.ragi.saved_project_search import SavedProjectSearch
from super_rag.runtime.profiles import ChatStudyOptions
from super_rag.semantic import profiles
from tests.integration.test_super_rag_passage_chat import ENTRY, PATH, recorded_reader
from tests.integration.test_super_rag_single_chat import chat as chat


def reader(
    chat, monkeypatch, *, context=True, focus=False, secondary=False, writer="approved-claims.v5"
):
    chat.hybrid()
    runtime = chat.runtime
    runtime.chat_study_options = ChatStudyOptions(
        surrounding_prose=context, focused_review_correction=focus
    )
    if secondary:
        assert (
            chat.client.patch(PATH, json=dict(enabled=True, expected_enabled=False)).status_code
            == 200
        )

    # The fixture contains known synthetic vectors. The deterministic planner
    # can also issue expansions of its original query.
    embedding = runtime.saved_embedding_provider
    embed = embedding.embed
    vector = next(iter(embedding.vectors_by_text_digest.values()))

    def expanded(request, **kwargs):
        embedding.vectors_by_text_digest = {
            **embedding.vectors_by_text_digest,
            **{item.text_digest: vector for item in request.items},
        }
        return embed(request, **kwargs)

    monkeypatch.setattr(embedding, "embed", expanded)
    return recorded_reader(
        monkeypatch,
        runtime,
        profiles.CODEX_SEMANTIC_PROFILE_V62,
        no_lead=True,
        writer=writer,
    )


@pytest.mark.parametrize("order", ["SW", "ES"])
@pytest.mark.parametrize("secondary", [True, False])
def test_single_chat_still_recovers_and_rechecks_verified_history(
    chat, monkeypatch, order, secondary
):
    runtime = chat.runtime
    calls = reader(chat, monkeypatch, secondary=secondary)
    read = SavedProjectSearch._scope_passages
    attempts = []

    def capture(self, *args, **kwargs):
        result = read(self, *args, **kwargs)
        if kwargs.get("read_surroundings"):
            assert self._single_chat and self._surrounding_prose and self._indexes
            assert any(index.corpus and index.hybrid_provider for index in self._indexes.values())
            trace = result.diagnostics["surrounding_prose"]
            assert trace["selected_characters"] <= trace["original_characters"]
            attempts.append((trace, kwargs["discovery"]))
        return result

    monkeypatch.setattr(SavedProjectSearch, "_scope_passages", capture)

    first = chat(order[0])
    msg = first["message"]
    assert first["policy"]["surrounding_prose"]
    assert first["policy"].get("passage_informed_search", False) is secondary
    assert len(attempts) == 1 and attempts[0][1] is secondary
    assert "factual-review" in dict(calls)
    assert msg["answer_text"].startswith(ENTRY)
    assert msg["citations"] and all(c["current"] for c in msg["citations"])
    calls.clear()
    again = chat(order[1])["message"]
    assert again["exact_memory_shortcut_used"] and not calls
    assert again["citations"] == msg["citations"] and again["answer_text"] == msg["answer_text"]
    assert len(attempts) == 1
    runtime.chat_study_options = ChatStudyOptions()
    restored = chat(order[0])["message"]
    assert restored["citations"] == msg["citations"]
    assert len(attempts) == 1


def insert_label(monkeypatch, *, repeat=False, amend=None):
    """Constrain the recorded failure to the response. Use the real application for everything else."""
    invoke = profiles.CodexCliSemanticProvider.invoke
    claims = {}
    reviews = []

    def erroneous_review(self, *, binding, prompt, **kwargs):
        result = invoke(self, binding=binding, prompt=prompt, **kwargs)
        kind = binding.task_kind.value
        data = json.loads(result.output_json)
        if kind == "claim-extraction":
            claims.update(
                {item["claim_alias"]: item["evidence_aliases"][0] for item in data["claims"]}
            )
        if kind == "factual-review":
            reviews.append(prompt)
            if repeat or len(reviews) == 1:
                row = data["factual_review"]["unit_reviews"][0]
                fact = row["claim_aliases"][0]
                source = claims[fact]
                row["publication_credits"] = [
                    dict(
                        outlet=source,
                        asserted_role="publisher",
                        evidence_role="publisher",
                        report_claim=fact,
                        report_evidence=source,
                    )
                ]
                return result.model_copy(update={"output_json": json.dumps(data)})
            if len(reviews) == 2 and amend:
                amend(data["factual_review"], data["usefulness_review"])
                return result.model_copy(update={"output_json": json.dumps(data)})
        return result

    monkeypatch.setattr(profiles.CodexCliSemanticProvider, "invoke", erroneous_review)
    return reviews


@pytest.mark.parametrize("policy", ["approved-claims.v5", "approved-claims.v5-linked"])
@pytest.mark.parametrize("order", ["SW", "ES"])
def test_rechecking_the_original_draft_preserves_the_verified_repeat_and_both_routes(
    chat, monkeypatch, policy, order
):
    secondary = order == "SW"
    calls = reader(
        chat, monkeypatch, context=secondary, focus=True, secondary=secondary, writer=policy
    )
    reviews = insert_label(monkeypatch)
    first = chat(order[0])
    assert first["policy"]["focused_review_correction"]
    assert first["policy"].get("surrounding_prose", False) == secondary
    assert len(reviews) == 2 and reviews[1].startswith(reviews[0])
    assert "CHECK THE PREVIOUS REVIEW" in reviews[1]
    assert [kind for kind, _ in calls].count("answer-draft") == 1
    answer = first["message"]
    assert answer["wiki_admission_status"] == "accepted"
    assert all(r["current"] for r in answer["citations"])
    calls.clear()
    second = chat(order[1])["message"]
    assert second["exact_memory_shortcut_used"] and not calls
    assert (
        second["citations"] == answer["citations"]
        and second["answer_text"] == answer["answer_text"]
    )


def checked_submission(chat, key):
    from super_rag.ragi.contracts import JobKind
    from tests.integration.test_super_rag_single_chat import PRODUCTION, _submit_selection

    runtime = chat.runtime
    sid = chat.client.post("/api/v1/chat/sessions").json()["session_id"]
    selection = {
        "project_id": chat.project.project_id,
        "version_id": chat.project.version_id,
        "working_pointer_digest": runtime.knowledge_bodies.read_active_pointer().pointer_digest,
    }
    response = _submit_selection(
        chat, sid, key, [selection], evidence_lane_profile_id=PRODUCTION.profile_id
    )
    assert response.status_code == 202
    job = runtime.process_one(JobKind.chat)
    return job, runtime.database.get_message(response.json()["message_id"])


def test_a_failed_repeat_cannot_supply_an_answer_from_the_wiki(chat, monkeypatch):
    calls = reader(chat, monkeypatch, focus=True)
    reviews = insert_label(monkeypatch, repeat=True)
    _, message = checked_submission(chat, "failed-review")
    assert len(reviews) == 2 and "CHECK THE PREVIOUS REVIEW" in reviews[1]
    assert (
        not message.answer_text and not message.citations and not message.exact_memory_shortcut_used
    )
    assert message.user_message and "verif" in message.user_message.lower()
    assert message.wiki_admission_status != "accepted"
    calls.clear()
    _, second = checked_submission(chat, "retry-question")
    assert not second.exact_memory_shortcut_used and not second.answer_text and not second.citations
    assert "claim-extraction" in dict(calls) and len(reviews) == 4


def test_working_generation_replaced_after_a_successful_correction(chat, monkeypatch):
    from super_rag.library.workflow import DocumentLibraryApplication
    from super_rag.ragi import saved_project_search
    from tests.unit import test_super_rag_document_library as fixtures

    reader(chat, monkeypatch, focus=True)
    reviews = insert_label(monkeypatch)
    before = saved_project_search.answer_saved_projects

    def replace(*args, **kwargs):
        result = before(*args, **kwargs)
        assert result.outcome.answer_text and len(reviews) == 2
        source = chat.runtime.store.inbox / "replacement.pdf"
        source.write_bytes(fixtures.SOURCE.read_bytes() + b"\n% changed\n")
        app = DocumentLibraryApplication(
            chat.runtime.store, reconstructor=fixtures._FixtureReconstructor(run_scoped=True)
        )
        assert app.process_document(source, run_id="fixture:review-change").ingested_count == 1
        return result

    monkeypatch.setattr(saved_project_search, "answer_saved_projects", replace)
    job, msg = checked_submission(chat, "replace-after-correction")
    assert len(reviews) == 2
    assert job.error_code == "chat_source_unavailable" and not job.retryable
    assert not msg.citations and not msg.answer_text and not msg.exact_memory_shortcut_used


@pytest.mark.parametrize(
    "problem",
    [
        "unsupported",
        "negative_subset",
        "new_gap",
        "ambiguous",
        "repair",
        "unreported_gap",
    ],
)
def test_a_conflicting_approval_cannot_be_saved_and_reused_when_the_switch_is_off(
    chat, monkeypatch, problem
):
    calls = reader(chat, monkeypatch, context=False, focus=True)

    def amend(factual, usefulness):
        if problem == "unsupported":
            factual["finding_codes"] = ["unsupported_comparison"]
        elif problem == "negative_subset":
            factual.update(
                retained_set_releaseable=False, retained_set_release_reasons=["Missing support."]
            )
        elif problem == "repair":
            usefulness["repair_instructions"] = ["Remove the unsupported claim."]
        elif problem == "ambiguous":
            usefulness.update(action="clarify_scope", gap_classification="ambiguous_scope")
        else:
            usefulness.update(action="retrieve_named_gap", gap_classification="new_retrieval")
            if problem == "unreported_gap":
                usefulness["requirement_findings"][0]["decision"] = "under_explained"

    reviews = insert_label(monkeypatch, amend=amend)
    _, first = checked_submission(chat, "conflicting")
    assert len(reviews) == 2
    assert (
        not first.answer_text and not first.citations and first.wiki_admission_status != "accepted"
    )
    expected = "verif" if problem in {"unsupported", "negative_subset"} else "final review"
    assert first.user_message and expected in first.user_message.lower()
    calls.clear()
    chat.runtime.chat_study_options = ChatStudyOptions()
    _, second = checked_submission(chat, "after-conflict")
    assert len(reviews) == 3 and "claim-extraction" in dict(calls)
    assert not second.exact_memory_shortcut_used
    assert second.answer_text and second.answer_text.startswith(ENTRY)
    assert all(c.current for c in second.citations)


@pytest.mark.parametrize("writer", ["approved-claims.v5", "approved-claims.v5-linked"])
@pytest.mark.parametrize(
    "issue",
    [
        "ordinary_gap",
        "rechecked_gap",
        "ambiguous",
        "repairs",
        "unresolved",
        "rewrite",
        "retrieve",
        "clarify",
        "veto",
    ],
)
def test_a_gap_does_not_clear_a_warning_or_authorise_a_repaired_note(
    chat, monkeypatch, writer, issue
):
    reader(chat, monkeypatch, context=False, focus=True, writer=writer)

    def amend(use):
        use["limitation_findings"] = [
            dict(
                limitation_index=0,
                kind="material_gap",
                requirement_aliases=["R1"],
                reason="Check the edition.",
            )
        ]
        if issue == "ambiguous":
            use.update(gap_classification="ambiguous_scope")
        elif issue == "repairs":
            use.update(repair_instructions=["Remove the unsupported conclusion."])
        elif issue == "unresolved":
            use["requirement_findings"][0]["unresolved_question"] = "Which version is correct?"
        elif issue == "rewrite":
            use.update(
                action="recompose_same_evidence",
                gap_classification="same_evidence",
                repair_instructions=["Rewrite the answer before publication."],
            )
        elif issue == "retrieve":
            use.update(action="retrieve_named_gap", gap_classification="new_retrieval")
        elif issue == "clarify":
            use.update(action="clarify_scope", gap_classification="ambiguous_scope")
        elif issue == "veto":
            use.update(action="reject_invalid", gap_classification="new_retrieval")

    corrected = issue == "rechecked_gap"
    if corrected:
        insert_label(monkeypatch)
    invoke = profiles.CodexCliSemanticProvider.invoke
    reviews = []

    def limited(self, *, binding, prompt, **kwargs):
        if len(reviews) == (2 if corrected else 1):
            raise TimeoutError("No further evidence available")
        output = invoke(self, binding=binding, prompt=prompt, **kwargs)
        body = json.loads(output.output_json)
        if binding.task_kind.value == "answer-draft":
            body["limitations"] = ["The records do not identify the edition."]
        elif binding.task_kind.value == "factual-review":
            reviews.append(prompt)
            if not corrected or len(reviews) == 2:
                amend(body["usefulness_review"])
        return output.model_copy(update={"output_json": json.dumps(body)})

    monkeypatch.setattr(profiles.CodexCliSemanticProvider, "invoke", limited)
    job, first = checked_submission(chat, "gap")
    assert len(reviews) == (2 if corrected else 1)
    if issue == "ordinary_gap":
        assert job.chat_outcome == "partial_answer" and first.citations and first.answer_text
        return
    assert not first.answer_text and not first.citations
    assert first.wiki_admission_status != "accepted"


@pytest.mark.parametrize("writer", ["approved-claims.v5", "approved-claims.v5-linked"])
@pytest.mark.parametrize(
    "duplicate",
    [
        "same",
        "space",
        "prepend",
        "append",
        "different",
        "veto",
        "ambiguous",
        "partial",
        "forgotten",
        "invalid_gap",
    ],
)
def test_shortening_cannot_reinstate_the_same_vetoed_statement(
    chat, monkeypatch, writer, duplicate
):
    calls = reader(chat, monkeypatch, context=False, focus=True, writer=writer)
    original = profiles.CodexCliSemanticProvider.invoke
    drafts, reviews = [], []
    extra = " number 2941."

    def reduce(self, *, binding, prompt, **kwargs):
        output = original(self, binding=binding, prompt=prompt, **kwargs)
        body = json.loads(output.output_json)
        if binding.task_kind.value == "answer-draft":
            drafts.append(prompt)
            unit = body["units"][0]
            if len(drafts) <= 2:
                unit["text"] = ENTRY + f" version {len(drafts)}"
            else:
                unit["text"] = ENTRY + extra
                body["units"].append(
                    dict(unit, text=unit["text"] if duplicate in ("same", "space") else ENTRY)
                )
                if duplicate == "prepend":
                    body["units"][1]["text"] = ENTRY + ". " + unit["text"]
                if duplicate == "append":
                    body["units"][1]["text"] = unit["text"] + " " + ENTRY + "."
                if duplicate == "space":
                    unit["text"] = unit["text"].replace(" ", "  ")
        elif binding.task_kind.value == "factual-review":
            reviews.append(prompt)
            facts, use = body["factual_review"], body["usefulness_review"]
            if len(drafts) <= 2:
                use.update(
                    action="recompose_same_evidence",
                    gap_classification="same_evidence",
                    repair_instructions=["Give the final source label."],
                )
            elif "CHECK THE PREVIOUS REVIEW" in prompt:
                # Only the last review distinguishes the two units.
                units = facts["unit_reviews"]
                units.append(dict(units[0], unit_index=1))
                units[0].update(decision="contradicted", reasons=["No number is supported."])
                facts.update(
                    accepted=False,
                    unsupported_unit_indexes=[0],
                    retained_unit_indexes=[1],
                    retained_set_releaseable=True,
                    retained_set_release_reasons=["Keep the second unit."],
                )
                if duplicate in {"forgotten", "invalid_gap", "partial"}:
                    use.update(
                        action="retrieve_named_gap",
                        missing_requirement_aliases=["R1"],
                        gap_classification="new_retrieval",
                    )
                    if duplicate != "invalid_gap":
                        use["requirement_findings"][0].update(
                            decision="partly_fulfilled",
                            unresolved_question="Which entry?",
                            reasons=["Incomplete."],
                        )
                if duplicate == "ambiguous":
                    use.update(action="clarify_scope", gap_classification="ambiguous_scope")
                if duplicate == "veto":
                    use.update(action="reject_invalid")
            else:
                assert len(facts["unit_reviews"]) == 1
        elif binding.task_kind.value == "usefulness-review":
            body.update(
                action="accept",
                gap_classification="none",
                missing_requirement_aliases=[],
                requirement_findings=[
                    dict(
                        requirement_alias="R1",
                        decision="fulfilled",
                        used_claim_aliases=["C1"],
                        reasons=["Entry identified."],
                    )
                ],
                limitation_findings=[],
            )
            if duplicate in {"forgotten", "invalid_gap", "partial"}:
                body.update(
                    limitation_findings=[
                        dict(limitation_index=0, kind="scope_note", reason="Only partial support.")
                    ]
                )
            if duplicate == "partial":
                body.update(
                    action="publish_partial",
                    missing_requirement_aliases=["R1"],
                    gap_classification="new_retrieval",
                )
                body["requirement_findings"][0].update(decision="partly_fulfilled")
        return output.model_copy(update={"output_json": json.dumps(body)})

    with monkeypatch.context() as scoped:
        scoped.setattr(profiles.CodexCliSemanticProvider, "invoke", reduce)
        _, first = checked_submission(chat, "shorten")
    assert len(drafts) == 3 and len(reviews) == 4 and "CHECK THE PREVIOUS REVIEW" in reviews[-1]
    if duplicate in {"different", "partial"}:
        if duplicate == "partial":
            assert first.evidence_limitations
        assert first.answer_text and first.citations and "2941" not in first.answer_text
        return
    assert (
        not first.answer_text and not first.citations and first.wiki_admission_status != "accepted"
    )
    calls.clear()
    chat.runtime.chat_study_options = ChatStudyOptions()
    _, second = checked_submission(chat, "ordinary")
    assert calls and not second.exact_memory_shortcut_used and "2941" not in second.answer_text


@pytest.mark.parametrize("writer", ["approved-claims.v5", "approved-claims.v5-linked"])
@pytest.mark.parametrize("action", ["recompose_same_evidence", "publish_partial"])
@pytest.mark.parametrize("revision", ["drop_unit", "new_answer", "interrupted"])
def test_a_known_gap_survives_a_usefulness_rewrite_and_a_wiki_repeat(
    chat, monkeypatch, writer, action, revision
):
    calls = reader(chat, monkeypatch, context=False, focus=True, writer=writer)
    invoke = profiles.CodexCliSemanticProvider.invoke
    drafts, reviews = [], []
    wrong = ENTRY + " number 2941."

    def revise(self, *, binding, prompt, **kwargs):
        kind = binding.task_kind.value
        if kind == "answer-draft" and drafts and revision == "interrupted":
            raise TimeoutError("Interrupted while trying to resolve the gap.")
        output = invoke(self, binding=binding, prompt=prompt, **kwargs)
        body = json.loads(output.output_json)
        if kind == "answer-draft":
            drafts.append(prompt)
            unit = body["units"][0]
            if len(drafts) == 1:
                unit["text"] = wrong
                body["units"].append(dict(unit, text="The record is a synthetic entry."))
            elif revision == "drop_unit":
                unit["text"] = wrong
        elif kind == "factual-review" and len(drafts) == 1:
            # One missing unit on the first pass. The corrected factual pass still
            # leaves a specific gap in the answer. Later approvals disregard it.
            reviews.append(prompt)
            if "CHECK THE PREVIOUS REVIEW" in prompt:
                fact, use = body["factual_review"], body["usefulness_review"]
                fact["unit_reviews"].append(dict(fact["unit_reviews"][0], unit_index=1))
                fact["retained_unit_indexes"] = [0, 1]
                use.update(
                    action=action,
                    missing_requirement_aliases=["R1"],
                    gap_classification="same_evidence",
                )
                if action == "recompose_same_evidence":
                    use["repair_instructions"] = ["Check the entry number."]
                use["requirement_findings"][0].update(
                    decision="partly_fulfilled", unresolved_question="Which entry?"
                )
        elif kind == "usefulness-review":
            body.update(
                action="accept",
                gap_classification="none",
                missing_requirement_aliases=[],
                requirement_findings=[
                    dict(
                        requirement_alias="R1",
                        decision="fulfilled",
                        used_claim_aliases=["C1"],
                        reasons=["The entry has been identified."],
                    )
                ],
                limitation_findings=[],
            )
        return output.model_copy(update={"output_json": json.dumps(body)})

    with monkeypatch.context() as scoped:
        scoped.setattr(profiles.CodexCliSemanticProvider, "invoke", revise)
        _, first = checked_submission(chat, "usefulness-revision")
    assert len(reviews) == 2 and "CHECK THE PREVIOUS REVIEW" in reviews[-1]
    assert len(drafts) == (1 if revision == "interrupted" else 2)
    if revision == "new_answer":
        assert first.answer_text.startswith(ENTRY) and first.wiki_admission_status == "accepted"
    else:
        assert not first.answer_text and not first.citations
        assert first.wiki_admission_status != "accepted"
    calls.clear()
    chat.runtime.chat_study_options = ChatStudyOptions()
    _, second = checked_submission(chat, "after-usefulness-revision")
    assert second.answer_text and "2941" not in second.answer_text
    if revision == "new_answer":
        assert not calls and second.exact_memory_shortcut_used
    else:
        assert calls and not second.exact_memory_shortcut_used


@pytest.mark.parametrize("writer", ["approved-claims.v5", "approved-claims.v5-linked"])
@pytest.mark.parametrize("corrected", [True, False])
def test_private_search_reasons_are_not_factual_processing_notes(
    chat, monkeypatch, writer, corrected
):
    calls = reader(chat, monkeypatch, context=False, focus=True, writer=writer)
    if corrected:
        insert_label(monkeypatch)
    invoke = profiles.CodexCliSemanticProvider.invoke
    reason = "The source number is 2941."
    checks = []

    def search(self, *, binding, prompt, **kwargs):
        if binding.task_kind.value == "follow-up":
            from super_rag.semantic.providers import SemanticProviderResponse, SemanticProviderUsage

            calls.append(("follow-up", prompt))
            return SemanticProviderResponse(
                output_json=json.dumps(
                    dict(
                        action="stop",
                        query=None,
                        requirement_ids=[],
                        queries=[],
                        reasons=["No further lead."],
                    )
                ),
                usage=SemanticProviderUsage(input_tokens=400, output_tokens=160),
            )
        output = invoke(self, binding=binding, prompt=prompt, **kwargs)
        if binding.task_kind.value != "factual-review":
            return output
        checks.append(prompt)
        if corrected and len(checks) == 1:
            return output
        body = json.loads(output.output_json)
        use = body["usefulness_review"]
        use.update(
            action="retrieve_named_gap",
            gap_classification="new_retrieval",
            missing_requirement_aliases=["R1"],
            reasons=[reason],
        )
        use["requirement_findings"][0].update(
            decision="partly_fulfilled", unresolved_question=reason
        )
        return output.model_copy(update={"output_json": json.dumps(body)})

    monkeypatch.setattr(profiles.CodexCliSemanticProvider, "invoke", search)
    job, first = checked_submission(chat, "search-reason")
    assert len(checks) == 1 + int(corrected)
    assert job.chat_outcome == "partial_answer"
    assert first.answer_text.startswith(ENTRY) and first.citations
    assert first.processing_notes and first.evidence_limitations
    assert first.wiki_admission_status != "accepted"
    assert "2941" not in str(
        (first.answer_text, first.processing_notes, first.evidence_limitations, first.user_message)
    )
    assert any(kind == "follow-up" and reason in prompt for kind, prompt in calls)


@pytest.mark.parametrize("writer", ["approved-claims.v5", "approved-claims.v5-linked"])
@pytest.mark.parametrize("qualified", [False, True])
def test_a_required_qualification_follows_the_same_quotation_into_history(
    chat, monkeypatch, writer, qualified
):
    calls = reader(chat, monkeypatch, context=False, focus=True, writer=writer)
    invoke = profiles.CodexCliSemanticProvider.invoke
    drafts, checks = [], []
    condition = "in this synthetic record"

    def renumber(self, *, binding, prompt, **kwargs):
        output = invoke(self, binding=binding, prompt=prompt, **kwargs)
        body = json.loads(output.output_json)
        kind = binding.task_kind.value
        if kind == "claim-extraction":
            body["claims"].append(
                dict(body["claims"][0], claim_alias="C2", claim_type="definition")
            )
        elif kind == "answer-draft":
            drafts.append(prompt)
            if len(drafts) > 1:
                unit = body["units"][0]
                unit["claim_aliases"] = ["C2"]
                if qualified:
                    unit["text"] += " " + condition
        elif kind == "factual-review":
            checks.append(prompt)
            facts = body["factual_review"]
            if len(checks) == 1:
                facts["unit_reviews"] = []
            elif len(drafts) == 1:
                facts["unit_reviews"][0].update(
                    decision="supported_with_qualification", required_qualification=condition
                )
            else:
                facts["unit_reviews"][0]["claim_aliases"] = ["C2"]
                use = body["usefulness_review"]
                use["requirement_findings"][0]["used_claim_aliases"] = ["C2"]
        return output.model_copy(update={"output_json": json.dumps(body)})

    with monkeypatch.context() as scoped:
        scoped.setattr(profiles.CodexCliSemanticProvider, "invoke", renumber)
        _, first = checked_submission(chat, "same-source")
    assert len(drafts) >= 2 and "CHECK THE PREVIOUS REVIEW" in checks[1]
    if qualified:
        assert condition in first.answer_text and first.wiki_admission_status == "accepted"
    else:
        assert not first.answer_text and not first.citations
        assert first.wiki_admission_status != "accepted"
    calls.clear()
    chat.runtime.chat_study_options = ChatStudyOptions()
    _, second = checked_submission(chat, "after-same-source")
    if qualified:
        assert not calls and second.exact_memory_shortcut_used and condition in second.answer_text
    else:
        assert calls and not second.exact_memory_shortcut_used and second.answer_text


@pytest.mark.parametrize("writer", ["approved-claims.v5", "approved-claims.v5-linked"])
@pytest.mark.parametrize("first_review", ["gap", "veto"])
@pytest.mark.parametrize("focus", [False, True])
def test_a_final_edit_cannot_restore_a_rejected_answer_in_chat_or_in_memory(
    chat, monkeypatch, writer, first_review, focus
):
    from super_rag.semantic.providers import SemanticProviderResponse, SemanticProviderUsage

    calls = reader(chat, monkeypatch, context=False, focus=focus, writer=writer)
    invoke = profiles.CodexCliSemanticProvider.invoke
    original = "The staff moved ten items."
    amended = "The staff moved ten items from York."
    drafts = []
    checks = []

    def edit(self, *, binding, prompt, **kwargs):
        kind = binding.task_kind.value
        if kind in {"transfer-origin-review", "narrow-amendment-verification"}:
            checks.append(kind)
            assert amended in prompt
            result = (
                dict(cuts=[dict(unit_index=0, origin_phrase="from York")])
                if kind == "transfer-origin-review"
                else dict(
                    changed_text_supported=True,
                    supported_facts_and_qualifications_preserved=True,
                    addresses_original_gap=True,
                    reason="Removing the place preserves every supported fact.",
                )
            )
            return SemanticProviderResponse(
                output_json=json.dumps(result),
                usage=SemanticProviderUsage(input_tokens=400, output_tokens=160),
            )
        output = invoke(self, binding=binding, prompt=prompt, **kwargs)
        body = json.loads(output.output_json)
        if kind == "answer-draft":
            text = amended if drafts else original
            drafts.append(text)
            body["units"][0]["text"] = text
        if kind == "factual-review" and len(drafts) == 1:
            fact, use = body["factual_review"], body["usefulness_review"]
            if first_review == "veto":
                fact.update(
                    accepted=False,
                    unsupported_unit_indexes=[0],
                    retained_unit_indexes=[],
                    retained_set_releaseable=False,
                    retained_set_release_reasons=[],
                )
                fact["unit_reviews"][0].update(decision="unsupported")
            else:
                use.update(
                    action="recompose_same_evidence",
                    missing_requirement_aliases=["R1"],
                    gap_classification="same_evidence",
                    repair_instructions=["Give the origin supported by the record."],
                )
                use["requirement_findings"][0].update(
                    decision="partly_fulfilled", unresolved_question="Which origin?"
                )
        return output.model_copy(update={"output_json": json.dumps(body)})

    with monkeypatch.context() as scoped:
        scoped.setattr(profiles.CodexCliSemanticProvider, "invoke", edit)
        _, first = checked_submission(chat, "review-before-edit")
    assert drafts == [original, amended]
    assert checks == ["transfer-origin-review", "narrow-amendment-verification"]
    if focus:
        assert not first.answer_text and not first.citations
        assert first.wiki_admission_status != "accepted"
        assert first.user_message and "verif" in first.user_message.lower()
    else:
        # Preserve the observed, unsafe control for this adversarial script.
        assert first.answer_text.startswith(original) and first.wiki_admission_status == "accepted"

    calls.clear()
    chat.runtime.chat_study_options = ChatStudyOptions()
    _, second = checked_submission(chat, "repeat-after-edit")
    if focus:
        assert "claim-extraction" in dict(calls) and not second.exact_memory_shortcut_used
        assert second.answer_text.startswith(ENTRY) and "ten items" not in second.answer_text
        assert second.citations and all(c.current for c in second.citations)
    else:
        assert second.exact_memory_shortcut_used and second.answer_text == first.answer_text
