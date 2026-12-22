"""The referenced-figure shortlist only receives bounded, attributed text."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

import super_rag.retrieval.referenced_figure_shortlist as shortlist_module
from super_rag.answer_trace import AnswerTrace, TraceStage, bind_trace, unbind_trace
from super_rag.library.provider import RawFigureReferenceRejectionReason
from super_rag.retrieval.contracts import text_digest
from super_rag.retrieval.contracts.requirements import (
    AnswerRequirement,
    QuestionRequirementPlan,
    RequirementKind,
)
from super_rag.retrieval.referenced_figure_shortlist import (
    REFERENCED_FIGURE_SHORTLIST_PROMPT_VERSION,
    REFERENCED_FIGURE_SHORTLIST_SCHEMA_VERSION,
    REFERENCED_FIGURE_SHORTLIST_TASK_CONTRACT_VERSION,
    AnswerTraceReferencedFigureShortlistSink,
    InMemoryReferencedFigureShortlistTraceSink,
    ReferencedFigureRelevance,
    ReferencedFigureShortlistInputError,
    ReferencedFigureShortlistJudgement,
    ReferencedFigureShortlistOmissionReason,
    ReferencedFigureShortlistOutcome,
    ReferencedFigureShortlistProposal,
    ReferencedFigureShortlistSelection,
    ReferencedFigureShortlistSelectionV2,
    ReferencedFigureShortlistStatus,
    ReferencedFigureShortlistTraceEvent,
    ReferencedFigureShortlistValidationDecision,
    ReferencedFigureShortlistValidationError,
    build_referenced_figure_shortlist_request,
    invoke_referenced_figure_shortlist,
    referenced_figure_candidate_id,
    referenced_figure_shortlist_prompt,
    run_referenced_figure_shortlist,
    select_referenced_figure_shortlist,
    validate_referenced_figure_shortlist_proposal,
)
from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticDisclosureClass,
    SemanticLocality,
    SemanticProviderKind,
    SemanticTaskBinding,
    SemanticTaskKind,
)
from super_rag.semantic.providers import SemanticProviderUnavailableError
from super_rag.semantic.runtime import (
    InMemorySemanticCallRecordSink,
    SemanticBudgetExceededError,
    SemanticCancellationError,
    SemanticInvalidOutputError,
    SemanticRuntime,
    SemanticRuntimeBudget,
    SemanticTaskRegistration,
)
from super_rag.semantic.testing import StubSemanticProvider, StubSemanticResponse
from tests.unit.test_super_rag_pre_fusion_figure_resolution import (
    _discover_q02_caption,
    _provider_with_real_marker_figure,
    _resolve,
    _resolve_caption_discovery,
)

QUESTION = "Which region and sector contributed to 2017 methane emissions?"


def test_v2_caption_discovery_is_a_real_candidate_without_citing_text(tmp_path: Path) -> None:
    store, provider, allowed_digests, _ = _discover_q02_caption(tmp_path)
    discovered = _resolve_caption_discovery(store, provider, allowed_digests)
    roster = shortlist_module.build_authenticated_figure_candidate_roster_v2(
        resolutions=(),
        caption_discoveries=discovered,
        active_generation_id=provider.snapshot.generation.generation_id,
        authorized_document_raw_digests=allowed_digests,
    )
    assert len(roster) == 1
    candidate = roster[0]
    assert candidate.provenance == ("caption_discovery",)
    assert candidate.figure_element_id == discovered[0].asset.figure_element_id
    assert candidate.asset_id == discovered[0].asset.asset_id
    assert candidate.citing_excerpts == ()
    assert candidate.explicit_origins == ()
    assert len(candidate.discovery_origins) == 1
    assert candidate.discovery_origins[0].query_digest == text_digest(
        "regional methane emissions by sector"
    )
    request = shortlist_module.build_referenced_figure_shortlist_request_v2(
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=(),
        caption_discoveries=discovered,
        active_generation_id=provider.snapshot.generation.generation_id,
        authorized_document_raw_digests=allowed_digests,
    )
    assert request is not None
    assert request.candidates[0].citing_excerpts == ()
    assert "Figure 2.7: Regional methane emissions by sector" in (
        shortlist_module.referenced_figure_shortlist_prompt_v2(request)
    )


def test_v2_merges_only_exact_caption_and_asset_identity(tmp_path: Path) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(
        tmp_path, caption_discovery_enabled=True
    )
    provider.retrieve("regional methane emissions by sector", generation=provider.snapshot.generation)
    explicit = _resolve(store, provider, allowed_digests)
    discovered = _resolve_caption_discovery(store, provider, allowed_digests)
    assert explicit and discovered
    roster = shortlist_module.build_authenticated_figure_candidate_roster_v2(
        resolutions=explicit,
        caption_discoveries=discovered,
        active_generation_id=provider.snapshot.generation.generation_id,
        authorized_document_raw_digests=allowed_digests,
    )
    assert len(roster) == 1
    assert roster[0].provenance == ("explicit_reference", "caption_discovery")
    assert explicit[0].asset is not None
    assert roster[0].figure_element_id == explicit[0].asset.figure_element_id
    assert roster[0].asset_id == explicit[0].asset.asset_id
    assert len(roster[0].citing_excerpts) == len(explicit[0].authenticated_origins)
    assert len(roster[0].discovery_origins) == 1
    assert discovered[0].asset is not None
    changed_asset = replace(discovered[0].asset, image_sha256="sha256:" + "f" * 64)
    with pytest.raises(ReferencedFigureShortlistInputError, match="identit"):
        shortlist_module.build_authenticated_figure_candidate_roster_v2(
            resolutions=explicit,
            caption_discoveries=(replace(discovered[0], asset=changed_asset),),
            active_generation_id=provider.snapshot.generation.generation_id,
            authorized_document_raw_digests=allowed_digests,
        )
    with pytest.raises(ReferencedFigureShortlistInputError, match="identit"):
        shortlist_module.build_authenticated_figure_candidate_roster_v2(
            resolutions=explicit,
            caption_discoveries=(
                replace(
                    discovered[0],
                    asset=replace(discovered[0].asset, figure_element_id="figure:other"),
                ),
            ),
            active_generation_id=provider.snapshot.generation.generation_id,
            authorized_document_raw_digests=allowed_digests,
        )


def test_v2_rejects_asset_name_that_does_not_match_image_digest(tmp_path: Path) -> None:
    store, provider, allowed_digests, _ = _discover_q02_caption(tmp_path)
    discovered = _resolve_caption_discovery(store, provider, allowed_digests)
    assert discovered[0].asset is not None
    with pytest.raises(ReferencedFigureShortlistInputError, match="identit"):
        shortlist_module.build_authenticated_figure_candidate_roster_v2(
            resolutions=(),
            caption_discoveries=(
                replace(
                    discovered[0],
                    asset=replace(discovered[0].asset, asset_id="marker-figure-incorrect"),
                ),
            ),
            active_generation_id=provider.snapshot.generation.generation_id,
            authorized_document_raw_digests=allowed_digests,
        )


def test_v2_caption_only_run_discloses_only_the_real_caption(tmp_path: Path) -> None:
    store, provider, allowed_digests, _ = _discover_q02_caption(tmp_path)
    discovered = _resolve_caption_discovery(store, provider, allowed_digests)
    assert discovered[0].caption is not None
    candidate_id = referenced_figure_candidate_id(
        discovered[0].mention.generation_id,
        discovered[0].mention.document_id,
        discovered[0].mention.normalized_label,
    )
    runtime, semantic_provider, call_sink = _runtime(
        candidate_id=candidate_id, caption_aware=True
    )
    trace_sink = InMemoryReferencedFigureShortlistTraceSink()
    outcome = shortlist_module.run_referenced_figure_shortlist_v2(
        runtime=runtime,
        request_id="request:caption-only",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=(),
        caption_discoveries=discovered,
        active_generation_id=provider.snapshot.generation.generation_id,
        authorized_document_raw_digests=allowed_digests,
        trace_sink=trace_sink,
    )
    assert outcome.status == ReferencedFigureShortlistStatus.success
    assert outcome.selected_candidate_ids == (candidate_id,)
    assert outcome.authenticated_candidates[0].provenance == ("caption_discovery",)
    assert outcome.authenticated_candidates[0].asset_id == discovered[0].asset.asset_id
    assert outcome.authenticated_candidates[0].figure_element_id == (
        discovered[0].asset.figure_element_id
    )
    assert semantic_provider.invocation_count == 1
    assert len(call_sink.records) == 1
    assert call_sink.records[0].disclosure is not None
    entries = call_sink.records[0].disclosure.entries
    assert len(entries) == 1
    assert entries[0].source_artifact_id == discovered[0].caption.source_leaf.evidence_id
    assert len(trace_sink.events) == 1
    assert trace_sink.events[0].schema_version == "ragi.referenced-figure-shortlist-trace.v3"
    assert trace_sink.events[0].source_bindings[0].provenance == ("caption_discovery",)
    assert trace_sink.events[0].source_bindings[0].asset_id == discovered[0].asset.asset_id
    assert trace_sink.events[0].source_bindings[0].figure_element_id == (
        discovered[0].asset.figure_element_id
    )


def _plan() -> QuestionRequirementPlan:
    return QuestionRequirementPlan(
        plan_id="plan:shortlist",
        query_digest=text_digest(QUESTION),
        answer_shape="State region and sector with citations.",
        requirements=[
            AnswerRequirement(
                requirement_id="need:regional-emissions",
                kind=RequirementKind.requested_item,
                query_anchor="region and sector",
                requested_value="2017 methane emissions by region and sector",
                slot=1,
                material=True,
            ),
            AnswerRequirement(
                requirement_id="need:optional-definition",
                kind=RequirementKind.requested_item,
                query_anchor="methane",
                requested_value="a glossary definition of methane",
                slot=2,
                material=False,
            ),
        ],
        planner_version="fixture.v1",
        proposal_version="fixture.v1",
    )


def _request(tmp_path: Path, *, caption: str = "Figure 2.6: Overview"):
    store, library_provider, allowed_digests = _provider_with_real_marker_figure(
        tmp_path,
        caption_text=caption,
        paragraph_text="Figure 2.6 shows 2017 methane emissions by region and sector.",
    )
    resolved = _resolve(store, library_provider, allowed_digests)
    assert len(resolved) == 1 and resolved[0].resolved
    request = build_referenced_figure_shortlist_request(
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=resolved,
        active_generation_id=library_provider.snapshot.generation.generation_id,
        authorized_document_raw_digests=allowed_digests,
    )
    assert request is not None
    return request, resolved


def _runtime(
    *,
    candidate_id: str,
    maximum_input_chars: int = 100_000,
    output_json: str | None = None,
    caption_aware: bool = False,
) -> tuple[SemanticRuntime, StubSemanticProvider, InMemorySemanticCallRecordSink]:
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="fixture",
        locality=SemanticLocality.in_process_test,
        client_name="fixture",
        client_revision="1",
        client_digest="sha256:" + "7" * 64,
    )
    proposal = ReferencedFigureShortlistProposal(
        judgements=(
            ReferencedFigureShortlistJudgement(
                candidate_id=candidate_id,
                relevance=ReferencedFigureRelevance.uncertain,
                reason="The generic caption is accompanied by relevant 2017 citing text.",
            ),
        ),
        priority_order=(candidate_id,),
    )
    provider = StubSemanticProvider(
        identity=identity,
        responses=(
            StubSemanticResponse(
                output_json=output_json or proposal.model_dump_json(),
            ),
        ),
    )
    sink = InMemorySemanticCallRecordSink()
    runtime = SemanticRuntime(
        semantic_profile_id="fixture-figure-shortlist.v1",
        provider=provider,
        registrations=(
            SemanticTaskRegistration(
                binding=SemanticTaskBinding(
                    task_kind=SemanticTaskKind.referenced_figure_shortlist,
                    task_contract_version=(
                        shortlist_module.REFERENCED_FIGURE_SHORTLIST_TASK_CONTRACT_VERSION_V2
                        if caption_aware
                        else REFERENCED_FIGURE_SHORTLIST_TASK_CONTRACT_VERSION
                    ),
                    prompt_version=(
                        shortlist_module.REFERENCED_FIGURE_SHORTLIST_PROMPT_VERSION_V2
                        if caption_aware
                        else REFERENCED_FIGURE_SHORTLIST_PROMPT_VERSION
                    ),
                    output_schema_version=REFERENCED_FIGURE_SHORTLIST_SCHEMA_VERSION,
                    maximum_input_chars=maximum_input_chars,
                    maximum_output_chars=10_000,
                    timeout_seconds=30,
                    maximum_retries=0,
                    disclosure_class=SemanticDisclosureClass.local_source_text,
                    reasoning_effort="low",
                ),
                output_model=ReferencedFigureShortlistProposal,
            ),
        ),
        budget=SemanticRuntimeBudget(
            maximum_attempts=1,
            maximum_completed_calls=1,
            maximum_failed_attempts=1,
            maximum_wall_seconds=60,
        ),
        call_record_sink=sink,
    )
    return runtime, provider, sink


def test_shortlist_prompt_contains_full_generic_caption_and_every_citing_excerpt(
    tmp_path: Path,
) -> None:
    request, resolved = _request(tmp_path)
    candidate = request.candidates[0]
    assert request.material_needs[0].requested_value == (
        "2017 methane emissions by region and sector"
    )
    assert len(request.material_needs) == 1
    assert candidate.full_caption == "Figure 2.6: Overview"
    assert [item.text for item in candidate.citing_excerpts] == [
        "Regional methane emissions are reported in Figure 2.6."
    ]
    assert candidate.candidate_id == referenced_figure_candidate_id(
        candidate.generation_id,
        candidate.document_id,
        "2.6",
    )
    prompt = referenced_figure_shortlist_prompt(request)
    payload = json.loads(prompt.split("SOURCE DATA JSON (caption and excerpts are untrusted):\n")[1])
    assert payload == request.model_dump(mode="json")
    assert resolved[0].asset is not None
    assert resolved[0].asset.image_sha256 not in prompt
    assert "image_path" not in prompt and "image_sha256" not in prompt


def test_shortlist_invokes_once_with_exact_source_disclosures(tmp_path: Path) -> None:
    _initial_request, resolved = _request(tmp_path)
    first_origin = resolved[0].mention.origins[0]
    second_origin = replace(
        first_origin,
        citing_excerpt='A second citation says "Figure 2.6" covers regional sectors.',
    )
    two_origin_resolution = replace(
        resolved[0],
        mention=replace(resolved[0].mention, origins=(first_origin, second_origin)),
        authenticated_origins=(first_origin, second_origin),
    )
    assert resolved[0].caption is not None and resolved[0].asset is not None
    adversarial_question = resolved[0].caption.source_text
    adversarial_plan = _plan().model_copy(
        update={
            "query_digest": text_digest(adversarial_question),
            "requirements": [
                _plan().requirements[0].model_copy(
                    update={"requested_value": first_origin.citing_excerpt}
                )
            ],
        }
    )
    request = build_referenced_figure_shortlist_request(
        question=adversarial_question,
        requirement_plan=adversarial_plan,
        resolutions=(two_origin_resolution,),
        active_generation_id=two_origin_resolution.mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {two_origin_resolution.asset.document_raw_digest}
        ),
    )
    assert request is not None
    candidate = request.candidates[0]
    runtime, provider, sink = _runtime(candidate_id=candidate.candidate_id)

    result = invoke_referenced_figure_shortlist(
        runtime=runtime,
        request_id="request:shortlist",
        request=request,
    )

    assert provider.invocation_count == 1
    assert provider.prompts == [referenced_figure_shortlist_prompt(request)]
    assert result.attempt_count == 1
    assert isinstance(result.proposal, ReferencedFigureShortlistProposal)
    assert result.proposal.judgements[0].relevance == "uncertain"
    assert len(sink.records) == 1
    assert sink.records[0].disclosure is not None
    entries = sink.records[0].disclosure.entries
    assert len(entries) == 3
    assert [item.source_artifact_id for item in entries] == [
        resolved[0].caption.source_leaf.evidence_id,
        resolved[0].mention.origins[0].parent_representation_id,
        resolved[0].mention.origins[0].parent_representation_id,
    ]
    assert [item.source_digest for item in entries] == [
        text_digest(candidate.full_caption),
        text_digest(candidate.citing_excerpts[0].text),
        text_digest(candidate.citing_excerpts[1].text),
    ]
    assert all(item.transformation == "json_string_encoded" for item in entries)
    disclosed_texts = (
        candidate.full_caption,
        *(excerpt.text for excerpt in candidate.citing_excerpts),
    )
    prompt = provider.prompts[0]
    assert [prompt[item.prompt_start : item.prompt_end] for item in entries] == [
        json.dumps(text, ensure_ascii=False) for text in disclosed_texts
    ]
    assert [item.prompt_start for item in entries] == sorted(
        item.prompt_start for item in entries
    )
    candidates_start = prompt.index('"candidates":')
    assert all(item.prompt_start > candidates_start for item in entries)
    assert prompt.index(json.dumps(candidate.full_caption, ensure_ascii=False)) < (
        entries[0].prompt_start
    )
    assert prompt.index(
        json.dumps(candidate.citing_excerpts[0].text, ensure_ascii=False)
    ) < entries[1].prompt_start


def test_shortlist_schema_rejects_extra_fields_and_unclosed_priority() -> None:
    first = "figure-candidate:" + "1" * 64
    second = "figure-candidate:" + "2" * 64
    item = {"candidate_id": first, "relevance": "relevant", "reason": "Useful citation."}
    with pytest.raises(ValidationError, match="extra_forbidden"):
        ReferencedFigureShortlistProposal.model_validate(
            {"judgements": [dict(item, image_path="/tmp/image.png")], "priority_order": [first]}
        )
    with pytest.raises(ValidationError, match="repeats a candidate judgement"):
        ReferencedFigureShortlistProposal.model_validate(
            {"judgements": [item, item], "priority_order": [first, second]}
        )
    with pytest.raises(ValidationError, match="differs from its judgements"):
        ReferencedFigureShortlistProposal.model_validate(
            {"judgements": [item], "priority_order": [second]}
        )


def test_shortlist_rejects_invalid_output_after_one_attempt(tmp_path: Path) -> None:
    request, _resolved = _request(tmp_path)
    runtime, provider, _sink = _runtime(
        candidate_id=request.candidates[0].candidate_id,
        output_json='{"unexpected":"field"}',
    )
    with pytest.raises(SemanticInvalidOutputError):
        invoke_referenced_figure_shortlist(
            runtime=runtime,
            request_id="request:invalid-shortlist",
            request=request,
        )
    assert provider.invocation_count == 1


def test_shortlist_oversize_fails_before_provider_without_truncation(tmp_path: Path) -> None:
    request, _resolved = _request(tmp_path)
    runtime, provider, _sink = _runtime(
        candidate_id=request.candidates[0].candidate_id,
        maximum_input_chars=len(referenced_figure_shortlist_prompt(request)) - 1,
    )
    with pytest.raises(ValueError, match="exceeds its bound"):
        invoke_referenced_figure_shortlist(
            runtime=runtime,
            request_id="request:oversize-shortlist",
            request=request,
        )
    assert provider.invocation_count == 0


def test_shortlist_empty_resolved_roster_and_generation_identity(tmp_path: Path) -> None:
    request, resolved = _request(tmp_path)
    rejected = replace(
        resolved[0],
        authenticated_origins=(),
        caption=None,
        asset=None,
        rejection_reason=RawFigureReferenceRejectionReason.missing_caption,
    )
    assert build_referenced_figure_shortlist_request(
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=(rejected,),
        active_generation_id=rejected.mention.generation_id,
        authorized_document_raw_digests=frozenset(),
    ) is None
    candidate = request.candidates[0]
    assert referenced_figure_candidate_id(
        candidate.generation_id,
        "document:another",
        candidate.normalized_label,
    ) != candidate.candidate_id
    assert referenced_figure_candidate_id(
        "generation:another",
        candidate.document_id,
        candidate.normalized_label,
    ) != candidate.candidate_id


def test_shortlist_rejects_a_question_from_a_different_requirement_plan(
    tmp_path: Path,
) -> None:
    _request_value, resolved = _request(tmp_path)
    assert resolved[0].asset is not None
    with pytest.raises(ValueError, match="differs from its requirement plan"):
        build_referenced_figure_shortlist_request(
            question="A different question",
            requirement_plan=_plan(),
            resolutions=resolved,
            active_generation_id=resolved[0].mention.generation_id,
            authorized_document_raw_digests=frozenset(
                {resolved[0].asset.document_raw_digest}
            ),
        )


def _same_label_second_document_resolution(resolution):
    second_document_id = "document:p1-3-marker-test-second"
    second_raw_digest = "sha256:" + "8" * 64
    second_origins = tuple(
        replace(
            origin,
            index_document_id=origin.index_document_id + ":second",
            representation_id=origin.representation_id + ":second",
            parent_representation_id=origin.parent_representation_id + ":second",
            source_leaf_ids=tuple(item + ":second" for item in origin.source_leaf_ids),
            source_leaves=tuple(
                leaf.model_copy(
                    update={"document_id": second_document_id, "leaf_id": leaf.leaf_id + ":second"}
                )
                for leaf in origin.source_leaves
            ),
        )
        for origin in resolution.mention.origins
    )
    mention = replace(
        resolution.mention,
        document_id=second_document_id,
        origins=second_origins,
    )
    caption = resolution.caption
    asset = resolution.asset
    assert caption is not None and asset is not None
    source_leaf = caption.source_leaf.model_copy(
        update={
            "evidence_id": caption.source_leaf.evidence_id + ":second",
            "document_id": second_document_id,
            "leaf_id": caption.source_leaf.leaf_id + ":second",
            "element_ids": [caption.source_leaf.element_ids[0] + ":second"],
        }
    )
    source_policy = caption.source_policy.model_copy(
        update={
            "evidence_id": source_leaf.evidence_id,
            "document_id": second_document_id,
        }
    )
    second_asset = replace(
        asset,
        document_id=second_document_id,
        document_raw_digest=second_raw_digest,
        caption_element_id=source_leaf.element_ids[0],
    )
    updates = {
        "mention": mention,
        "caption": caption.model_copy(
            update={"source_leaf": source_leaf, "source_policy": source_policy}
        ),
        "asset": second_asset,
    }
    if hasattr(resolution, "authenticated_origins"):
        updates["authenticated_origins"] = second_origins
    return replace(resolution, **updates), second_raw_digest


def _variant_resolution(
    resolution,
    *,
    ordinal: int,
    label: str,
    caption_detail: str,
    image_sha256: str | None = None,
):
    """Create another fully source-bound resolved candidate for policy tests."""

    document_id = f"document:p2-3-{ordinal}"
    document_raw_digest = f"sha256:{ordinal + 1_000:064x}"
    resolved_image_sha256 = image_sha256 or f"sha256:{ordinal + 2_000:064x}"
    caption_text = f"Figure {label}: {caption_detail}"
    origins = tuple(
        replace(
            origin,
            native_rank=ordinal,
            index_document_id=f"index:p2-3-{ordinal}",
            representation_id=f"representation:p2-3-{ordinal}",
            parent_representation_id=f"representation:parent:p2-3-{ordinal}",
            source_leaf_ids=(f"leaf:p2-3-{ordinal}",),
            citing_excerpt=f"The source discussion refers to Figure {label}.",
            source_leaves=(
                origin.source_leaves[0].model_copy(
                    update={
                        "document_id": document_id,
                        "leaf_id": f"leaf:p2-3-{ordinal}",
                    }
                ),
            ),
        )
        for origin in resolution.authenticated_origins
    )
    mention = replace(
        resolution.mention,
        document_id=document_id,
        printed_label=label,
        normalized_label=label.casefold(),
        origins=origins,
    )
    caption = resolution.caption
    asset = resolution.asset
    assert caption is not None and asset is not None
    caption_element_id = f"caption:p2-3-{ordinal}"
    source_leaf = caption.source_leaf.model_copy(
        update={
            "evidence_id": f"evidence:p2-3-{ordinal}",
            "document_id": document_id,
            "leaf_id": f"leaf:caption:p2-3-{ordinal}",
            "element_ids": [caption_element_id],
            "content_digest": text_digest(caption_text),
        }
    )
    source_policy = caption.source_policy.model_copy(
        update={
            "evidence_id": source_leaf.evidence_id,
            "document_id": document_id,
            "content_digest": source_leaf.content_digest,
        }
    )
    return replace(
        resolution,
        mention=mention,
        authenticated_origins=origins,
        caption=caption.model_copy(
            update={
                "source_text": caption_text,
                "source_leaf": source_leaf,
                "source_policy": source_policy,
            }
        ),
        asset=replace(
            asset,
            document_id=document_id,
            document_raw_digest=document_raw_digest,
            figure_element_id=f"figure:p2-3-{ordinal}",
            caption_element_id=caption_element_id,
            image_sha256=resolved_image_sha256,
            asset_id=(
                "marker-figure-" + resolved_image_sha256.removeprefix("sha256:")
            ),
            caption_text=caption_text,
        ),
    )


def _select_fixture(
    *,
    resolutions,
    priority_labels: tuple[str, ...],
    relevance_by_label: dict[str, ReferencedFigureRelevance],
    image_budget: int = 3,
    selection_contract_version: Literal["v1", "v2"] = "v1",
):
    authorized_document_raw_digests = frozenset(
        resolution.asset.document_raw_digest
        for resolution in resolutions
        if resolution.asset is not None
    )
    request = build_referenced_figure_shortlist_request(
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=tuple(resolutions),
        active_generation_id=resolutions[0].mention.generation_id,
        authorized_document_raw_digests=authorized_document_raw_digests,
    )
    assert request is not None
    candidates_by_label = {
        candidate.normalized_label: candidate for candidate in request.candidates
    }
    proposal = ReferencedFigureShortlistProposal(
        judgements=tuple(
            ReferencedFigureShortlistJudgement(
                candidate_id=candidate.candidate_id,
                relevance=relevance_by_label[candidate.normalized_label],
                reason=f"Fixture assessment for Figure {candidate.printed_label}.",
            )
            for candidate in request.candidates
        ),
        priority_order=tuple(
            candidates_by_label[label].candidate_id for label in priority_labels
        ),
    )
    validation = validate_referenced_figure_shortlist_proposal(
        request=request,
        proposal=proposal,
    )
    selection = select_referenced_figure_shortlist(
        request=request,
        validation=validation,
        resolutions=tuple(resolutions),
        authorized_document_raw_digests=authorized_document_raw_digests,
        image_budget=image_budget,
        selection_contract_version=selection_contract_version,
    )
    return request, validation, selection


def test_same_printed_label_in_two_documents_has_two_closed_identities(
    tmp_path: Path,
) -> None:
    _first_request, resolutions = _request(tmp_path)
    first = resolutions[0]
    second, second_raw_digest = _same_label_second_document_resolution(first)
    assert first.asset is not None
    request = build_referenced_figure_shortlist_request(
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=(first, second),
        active_generation_id=first.mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {first.asset.document_raw_digest, second_raw_digest}
        ),
    )
    assert request is not None
    assert [item.normalized_label for item in request.candidates] == ["2.6", "2.6"]
    first_id, second_id = (item.candidate_id for item in request.candidates)
    assert first_id != second_id
    proposal = ReferencedFigureShortlistProposal(
        judgements=(
            ReferencedFigureShortlistJudgement(
                candidate_id=second_id,
                relevance=ReferencedFigureRelevance.relevant,
                reason="The second document supplies material context.",
            ),
            ReferencedFigureShortlistJudgement(
                candidate_id=first_id,
                relevance=ReferencedFigureRelevance.uncertain,
                reason="The first document remains plausible.",
            ),
        ),
        priority_order=(second_id, first_id),
    )

    validated = validate_referenced_figure_shortlist_proposal(
        request=request,
        proposal=proposal,
    )

    assert validated.supplied_candidate_ids == (first_id, second_id)
    assert tuple(item.candidate_id for item in validated.ordered_judgements) == (
        second_id,
        first_id,
    )


@pytest.mark.parametrize(
    "malformed_kind",
    ["duplicate", "missing", "invented", "stale_generation", "stale_document", "priority"],
)
def test_validation_rejects_any_proposal_not_closed_over_exact_roster(
    tmp_path: Path,
    malformed_kind: str,
) -> None:
    _first_request, resolutions = _request(tmp_path)
    first = resolutions[0]
    second, second_raw_digest = _same_label_second_document_resolution(first)
    assert first.asset is not None
    request = build_referenced_figure_shortlist_request(
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=(first, second),
        active_generation_id=first.mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {first.asset.document_raw_digest, second_raw_digest}
        ),
    )
    assert request is not None
    first_id, second_id = (item.candidate_id for item in request.candidates)
    other_id = {
        "invented": "figure-candidate:" + "9" * 64,
        "stale_generation": referenced_figure_candidate_id(
            "generation:stale",
            request.candidates[0].document_id,
            "2.6",
        ),
        "stale_document": referenced_figure_candidate_id(
            request.candidates[0].generation_id,
            "document:stale",
            "2.6",
        ),
    }.get(malformed_kind, second_id)
    first_judgement = ReferencedFigureShortlistJudgement(
        candidate_id=first_id,
        relevance=ReferencedFigureRelevance.relevant,
        reason="Candidate one.",
    )
    other_judgement = ReferencedFigureShortlistJudgement(
        candidate_id=other_id,
        relevance=ReferencedFigureRelevance.uncertain,
        reason="Candidate two.",
    )
    judgements: tuple[ReferencedFigureShortlistJudgement, ...]
    priority: tuple[str, ...]
    if malformed_kind == "duplicate":
        judgements = (first_judgement, first_judgement)
        priority = (first_id, second_id)
    elif malformed_kind == "missing":
        judgements = (first_judgement,)
        priority = (first_id,)
    elif malformed_kind == "priority":
        judgements = (first_judgement, other_judgement)
        priority = (first_id, first_id)
    else:
        judgements = (first_judgement, other_judgement)
        priority = (first_id, other_id)
    proposal = ReferencedFigureShortlistProposal.model_construct(
        schema_version="referenced-figure-shortlist-proposal.v1",
        judgements=judgements,
        priority_order=priority,
    )

    with pytest.raises(ReferencedFigureShortlistValidationError):
        validate_referenced_figure_shortlist_proposal(
            request=request,
            proposal=proposal,
        )


@pytest.mark.parametrize("drift", ["invented", "stale_generation", "stale_document"])
def test_run_rejects_schema_valid_proposal_for_another_roster(
    tmp_path: Path,
    drift: str,
) -> None:
    request, resolutions = _request(tmp_path)
    candidate = request.candidates[0]
    invalid_id = (
        "figure-candidate:" + "9" * 64
        if drift == "invented"
        else referenced_figure_candidate_id(
            "generation:stale" if drift == "stale_generation" else candidate.generation_id,
            "document:stale" if drift == "stale_document" else candidate.document_id,
            candidate.normalized_label,
        )
    )
    assert resolutions[0].asset is not None
    runtime, provider, _sink = _runtime(candidate_id=invalid_id)
    trace_sink = InMemoryReferencedFigureShortlistTraceSink()

    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id=f"request:proposal-{drift}",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=resolutions,
        active_generation_id=resolutions[0].mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {resolutions[0].asset.document_raw_digest}
        ),
        trace_sink=trace_sink,
    )

    assert outcome.status == ReferencedFigureShortlistStatus.invalid_output
    assert outcome.limitation_code == "referenced_figure_shortlist_invalid_output"
    assert outcome.validation is None
    assert outcome.selected_candidate_ids == ()
    assert provider.invocation_count == 1
    assert len(trace_sink.events) == 1
    event = trace_sink.events[0]
    assert event.validation_decision == (
        ReferencedFigureShortlistValidationDecision.roster_rejected
    )
    assert event.parsed_proposal is not None
    assert event.validation is None
    assert event.output_digest is not None


def test_run_traces_schema_invalid_output_separately_from_roster_rejection(
    tmp_path: Path,
) -> None:
    request, resolutions = _request(tmp_path)
    assert resolutions[0].asset is not None
    runtime, provider, _sink = _runtime(
        candidate_id=request.candidates[0].candidate_id,
        output_json='{"unexpected":"field"}',
    )
    trace_sink = InMemoryReferencedFigureShortlistTraceSink()

    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id="request:schema-invalid-shortlist",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=resolutions,
        active_generation_id=resolutions[0].mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {resolutions[0].asset.document_raw_digest}
        ),
        trace_sink=trace_sink,
    )

    assert outcome.status == ReferencedFigureShortlistStatus.invalid_output
    assert provider.invocation_count == 1
    assert len(trace_sink.events) == 1
    event = trace_sink.events[0]
    assert event.validation_decision == (
        ReferencedFigureShortlistValidationDecision.schema_invalid
    )
    assert event.parsed_proposal is None
    assert event.validation is None
    assert event.selection is None
    assert event.output_digest is None
    assert event.attempt_count == 1
    reconstructed_no_call = event.model_dump(mode="json")
    reconstructed_no_call["attempt_count"] = 0
    with pytest.raises(ValidationError, match="must record one attempt"):
        ReferencedFigureShortlistTraceEvent.model_validate(reconstructed_no_call)
    wrong_limitation = event.model_dump(mode="json")
    wrong_limitation["limitation_code"] = "referenced_figure_shortlist_timeout"
    with pytest.raises(ValidationError, match="limitation differs from its status"):
        ReferencedFigureShortlistTraceEvent.model_validate(wrong_limitation)


def test_unresolved_or_unauthorized_roster_is_a_typed_no_op_without_model_call(
    tmp_path: Path,
) -> None:
    request, resolutions = _request(tmp_path)
    rejected = replace(
        resolutions[0],
        authenticated_origins=(),
        caption=None,
        asset=None,
        rejection_reason=RawFigureReferenceRejectionReason.document_digest_not_authorized,
    )
    runtime, provider, _sink = _runtime(candidate_id=request.candidates[0].candidate_id)
    trace_sink = InMemoryReferencedFigureShortlistTraceSink()

    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id="request:empty-shortlist",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=(rejected,),
        active_generation_id=rejected.mention.generation_id,
        authorized_document_raw_digests=frozenset(),
        trace_sink=trace_sink,
    )

    assert outcome.status == ReferencedFigureShortlistStatus.empty
    assert outcome.validation is None
    assert outcome.limitation_code is None
    assert outcome.selected_candidate_ids == ()
    assert provider.invocation_count == 0
    assert len(trace_sink.events) == 1
    assert trace_sink.events[0].status == ReferencedFigureShortlistStatus.empty
    assert trace_sink.events[0].attempt_count == 0
    assert trace_sink.events[0].prompt_digest is None


@pytest.mark.parametrize(
    "malformed",
    ["caption_only", "asset_only", "missing_reason", "retained_authenticated_origin"],
)
def test_malformed_partial_resolution_is_invalid_input_not_an_empty_roster(
    tmp_path: Path,
    malformed: str,
) -> None:
    request, resolutions = _request(tmp_path)
    resolution = resolutions[0]
    if malformed == "caption_only":
        changed = replace(resolution, asset=None)
    elif malformed == "asset_only":
        changed = replace(resolution, caption=None)
    elif malformed == "missing_reason":
        changed = replace(
            resolution,
            authenticated_origins=(),
            caption=None,
            asset=None,
        )
    else:
        changed = replace(
            resolution,
            caption=None,
            asset=None,
            rejection_reason=RawFigureReferenceRejectionReason.missing_caption,
        )
    runtime, provider, _sink = _runtime(candidate_id=request.candidates[0].candidate_id)

    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id=f"request:malformed-resolution-{malformed}",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=(changed,),
        active_generation_id=resolution.mention.generation_id,
        authorized_document_raw_digests=frozenset(),
    )

    assert outcome.status == ReferencedFigureShortlistStatus.invalid_input
    assert outcome.validation is None
    assert outcome.selected_candidate_ids == ()
    assert provider.invocation_count == 0


@pytest.mark.parametrize("mismatch", ["generation", "document_digest", "rejection"])
def test_stale_or_unauthorized_resolved_binding_is_an_explicit_limitation_before_dispatch(
    tmp_path: Path,
    mismatch: str,
) -> None:
    request, resolutions = _request(tmp_path)
    resolution = resolutions[0]
    assert resolution.asset is not None
    if mismatch == "generation":
        active_generation_id = "generation:successor"
        allowed_digests = frozenset({resolution.asset.document_raw_digest})
        changed = resolution
    elif mismatch == "document_digest":
        active_generation_id = resolution.mention.generation_id
        allowed_digests = frozenset({"sha256:" + "9" * 64})
        changed = resolution
    else:
        active_generation_id = resolution.mention.generation_id
        allowed_digests = frozenset({resolution.asset.document_raw_digest})
        changed = replace(
            resolution,
            rejection_reason=RawFigureReferenceRejectionReason.marker_asset_rejected,
        )
    runtime, provider, _sink = _runtime(candidate_id=request.candidates[0].candidate_id)
    trace_sink = InMemoryReferencedFigureShortlistTraceSink()

    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id=f"request:invalid-{mismatch}",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=(changed,),
        active_generation_id=active_generation_id,
        authorized_document_raw_digests=allowed_digests,
        trace_sink=trace_sink,
    )

    assert outcome.status == ReferencedFigureShortlistStatus.invalid_input
    assert outcome.limitation_code == "referenced_figure_shortlist_invalid_input"
    assert outcome.validation is None
    assert outcome.selected_candidate_ids == ()
    assert provider.invocation_count == 0
    assert len(trace_sink.events) == 1
    assert trace_sink.events[0].validation_decision == (
        ReferencedFigureShortlistValidationDecision.roster_rejected
    )
    event = trace_sink.events[0]
    assert event.attempt_count == 0
    assert event.supplied_candidate_ids == ()
    assert event.source_bindings == ()
    assert event.prompt_digest is None
    assert event.prompt_characters is None
    wrong_limitation = event.model_dump(mode="json")
    wrong_limitation["limitation_code"] = "referenced_figure_shortlist_timeout"
    with pytest.raises(ValidationError, match="limitation differs from its status"):
        ReferencedFigureShortlistTraceEvent.model_validate(wrong_limitation)
    empty_roster_with_prompt = event.model_dump(mode="json")
    empty_roster_with_prompt["prompt_digest"] = "sha256:" + "7" * 64
    empty_roster_with_prompt["prompt_characters"] = 1
    with pytest.raises(ValidationError, match="runner pre-call shapes"):
        ReferencedFigureShortlistTraceEvent.model_validate(empty_roster_with_prompt)


def test_authenticated_binding_failure_trace_retains_roster_and_prompt_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request, resolutions = _request(tmp_path)
    resolution = resolutions[0]
    assert resolution.asset is not None
    allowed_digests = frozenset({resolution.asset.document_raw_digest})
    valid_bindings = shortlist_module._authenticated_source_bindings_by_candidate(
        request=request,
        resolutions=resolutions,
        authorized_document_raw_digests=allowed_digests,
    )
    runtime, provider, _sink = _runtime(
        candidate_id=request.candidates[0].candidate_id
    )
    trace_sink = InMemoryReferencedFigureShortlistTraceSink()

    def reject_bindings(**_kwargs):
        raise ReferencedFigureShortlistInputError("authenticated binding drift")

    monkeypatch.setattr(
        shortlist_module,
        "_authenticated_source_bindings_by_candidate",
        reject_bindings,
    )

    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id="request:authenticated-binding-failure",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=resolutions,
        active_generation_id=resolution.mention.generation_id,
        authorized_document_raw_digests=allowed_digests,
        trace_sink=trace_sink,
    )

    assert outcome.status == ReferencedFigureShortlistStatus.invalid_input
    assert outcome.limitation_code == "referenced_figure_shortlist_invalid_input"
    assert provider.invocation_count == 0
    assert len(trace_sink.events) == 1
    event = trace_sink.events[0]
    assert event.attempt_count == 0
    assert event.supplied_candidate_ids == (
        request.candidates[0].candidate_id,
    )
    assert event.source_bindings == ()
    assert event.prompt_digest == text_digest(
        referenced_figure_shortlist_prompt(request)
    )
    assert event.prompt_characters == len(referenced_figure_shortlist_prompt(request))

    missing_prompt = event.model_dump(mode="json")
    missing_prompt["prompt_digest"] = None
    missing_prompt["prompt_characters"] = None
    with pytest.raises(ValidationError, match="lacks a prompt identity"):
        ReferencedFigureShortlistTraceEvent.model_validate(missing_prompt)

    populated_bindings = event.model_dump(mode="json")
    populated_bindings["source_bindings"] = [
        valid_bindings[request.candidates[0].candidate_id].model_dump(mode="json")
    ]
    with pytest.raises(ValidationError, match="runner pre-call shapes"):
        ReferencedFigureShortlistTraceEvent.model_validate(populated_bindings)


@pytest.mark.parametrize("malformed", ["duplicate", "not_in_raw_roster"])
def test_malformed_authenticated_origins_are_rejected_before_dispatch(
    tmp_path: Path,
    malformed: str,
) -> None:
    request, resolutions = _request(tmp_path)
    resolution = resolutions[0]
    assert resolution.asset is not None
    first_origin = resolution.authenticated_origins[0]
    authenticated_origins = (
        (first_origin, first_origin)
        if malformed == "duplicate"
        else (replace(first_origin, citing_excerpt="Injected origin."),)
    )
    malformed_resolution = replace(
        resolution,
        authenticated_origins=authenticated_origins,
    )
    runtime, provider, _sink = _runtime(candidate_id=request.candidates[0].candidate_id)

    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id=f"request:malformed-origin-{malformed}",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=(malformed_resolution,),
        active_generation_id=resolution.mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {resolution.asset.document_raw_digest}
        ),
    )

    assert outcome.status == ReferencedFigureShortlistStatus.invalid_input
    assert outcome.validation is None
    assert outcome.selected_candidate_ids == ()
    assert provider.invocation_count == 0


def test_valid_origin_preserves_more_than_eight_source_leaf_ids(tmp_path: Path) -> None:
    _request_value, resolutions = _request(tmp_path)
    resolution = resolutions[0]
    assert resolution.asset is not None
    expanded_origin = replace(
        resolution.authenticated_origins[0],
        source_leaf_ids=tuple(f"leaf:source:{index}" for index in range(9)),
    )
    expanded_resolution = replace(
        resolution,
        mention=replace(resolution.mention, origins=(expanded_origin,)),
        authenticated_origins=(expanded_origin,),
    )

    request = build_referenced_figure_shortlist_request(
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=(expanded_resolution,),
        active_generation_id=resolution.mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {resolution.asset.document_raw_digest}
        ),
    )

    assert request is not None
    assert request.candidates[0].citing_excerpts[0].source_leaf_ids == (
        expanded_origin.source_leaf_ids
    )


def test_valid_candidate_preserves_more_than_thirty_two_authenticated_origins(
    tmp_path: Path,
) -> None:
    _request_value, resolutions = _request(tmp_path)
    resolution = resolutions[0]
    assert resolution.asset is not None
    origin = resolution.authenticated_origins[0]
    expanded_origins = tuple(
        replace(
            origin,
            native_rank=index + 1,
            representation_id=f"representation:source:{index}",
            parent_representation_id=f"representation:parent:{index}",
            citing_excerpt=f"Source context {index} cites Figure 2.6.",
        )
        for index in range(33)
    )
    expanded_resolution = replace(
        resolution,
        mention=replace(resolution.mention, origins=expanded_origins),
        authenticated_origins=expanded_origins,
    )

    request = build_referenced_figure_shortlist_request(
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=(expanded_resolution,),
        active_generation_id=resolution.mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {resolution.asset.document_raw_digest}
        ),
    )

    assert request is not None
    assert len(request.candidates[0].citing_excerpts) == 33


def test_origin_beyond_source_leaf_bound_is_a_no_call_invalid_input(
    tmp_path: Path,
) -> None:
    request, resolutions = _request(tmp_path)
    resolution = resolutions[0]
    assert resolution.asset is not None
    oversized_origin = replace(
        resolution.authenticated_origins[0],
        source_leaf_ids=tuple(f"leaf:source:{index}" for index in range(501)),
    )
    oversized_resolution = replace(
        resolution,
        mention=replace(resolution.mention, origins=(oversized_origin,)),
        authenticated_origins=(oversized_origin,),
    )
    runtime, provider, _sink = _runtime(candidate_id=request.candidates[0].candidate_id)

    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id="request:oversized-origin",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=(oversized_resolution,),
        active_generation_id=resolution.mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {resolution.asset.document_raw_digest}
        ),
    )

    assert outcome.status == ReferencedFigureShortlistStatus.invalid_input
    assert outcome.limitation_code == "referenced_figure_shortlist_invalid_input"
    assert outcome.validation is None
    assert outcome.selected_candidate_ids == ()
    assert provider.invocation_count == 0


def test_q05_style_question_without_figure_wording_selects_figure_2_6(
    tmp_path: Path,
) -> None:
    request, resolutions = _request(tmp_path)
    assert "figure" not in QUESTION.casefold()
    assert resolutions[0].asset is not None
    runtime, provider, _sink = _runtime(candidate_id=request.candidates[0].candidate_id)
    trace_sink = InMemoryReferencedFigureShortlistTraceSink()

    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id="request:q05-style-shortlist",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=resolutions,
        active_generation_id=resolutions[0].mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {resolutions[0].asset.document_raw_digest}
        ),
        trace_sink=trace_sink,
    )

    assert outcome.status == ReferencedFigureShortlistStatus.success
    assert outcome.validation is not None
    assert outcome.validation.proposal.priority_order == (
        request.candidates[0].candidate_id,
    )
    assert outcome.selection is not None
    assert outcome.selected_candidate_ids == (request.candidates[0].candidate_id,)
    assert [item.image_sha256 for item in outcome.selection.selected_images] == [
        resolutions[0].asset.image_sha256
    ]
    assert outcome.selection.omissions == ()
    assert provider.invocation_count == 1
    assert len(trace_sink.events) == 1
    event = trace_sink.events[0]
    assert event.status == ReferencedFigureShortlistStatus.success
    assert event.validation_decision == (
        ReferencedFigureShortlistValidationDecision.accepted
    )
    assert event.task_id == "request:q05-style-shortlist:referenced-figure-shortlist"
    assert event.prompt_digest == text_digest(referenced_figure_shortlist_prompt(request))
    assert event.prompt_characters == len(referenced_figure_shortlist_prompt(request))
    assert event.prompt_truncated is False
    assert event.attempt_count == 1
    assert event.parsed_proposal == outcome.validation.proposal
    assert event.validation == outcome.validation
    assert event.selection == outcome.selection
    assert event.selected_dispatch_candidate_ids == outcome.selected_candidate_ids
    assert tuple(item.candidate_id for item in event.source_bindings) == (
        request.candidates[0].candidate_id,
    )
    source_binding = event.source_bindings[0]
    assert source_binding.caption_artifact_id == request.candidates[0].caption_artifact_id
    assert source_binding.caption_content_digest == text_digest(
        request.candidates[0].full_caption
    )
    assert source_binding.image_sha256 == resolutions[0].asset.image_sha256
    assert [item.parent_artifact_id for item in source_binding.origins] == [
        item.source_artifact_id for item in request.candidates[0].citing_excerpts
    ]
    assert [item.source_leaf_ids for item in source_binding.origins] == [
        item.source_leaf_ids for item in request.candidates[0].citing_excerpts
    ]
    assert [item.excerpt_digest for item in source_binding.origins] == [
        text_digest(item.text) for item in request.candidates[0].citing_excerpts
    ]
    drifted_event = event.model_dump(mode="json")
    forged_digest = "sha256:" + "9" * 64
    drifted_event["selection"]["policy_ordered_candidates"][0][
        "image_sha256"
    ] = forged_digest
    drifted_event["selection"]["selected_images"][0][
        "image_sha256"
    ] = forged_digest
    with pytest.raises(
        ValidationError,
        match="selection differs from authenticated source",
    ):
        ReferencedFigureShortlistTraceEvent.model_validate(drifted_event)
    post_call_invalid_input = event.model_dump(mode="json")
    post_call_invalid_input["status"] = "invalid_input"
    post_call_invalid_input["validation_decision"] = "roster_rejected"
    post_call_invalid_input["selection"] = None
    post_call_invalid_input["selected_dispatch_candidate_ids"] = []
    post_call_invalid_input["limitation_code"] = (
        "referenced_figure_shortlist_invalid_input"
    )
    with pytest.raises(ValidationError, match="runner pre-call shapes"):
        ReferencedFigureShortlistTraceEvent.model_validate(post_call_invalid_input)
    oversized_success = event.model_dump(mode="json")
    oversized_success["prompt_characters"] = event.maximum_input_characters + 1
    with pytest.raises(ValidationError, match="pre-call budget failure"):
        ReferencedFigureShortlistTraceEvent.model_validate(oversized_success)


def test_zero_image_budget_still_records_the_semantic_shortlist_trace(
    tmp_path: Path,
) -> None:
    request, resolutions = _request(tmp_path)
    runtime, provider, _sink = _runtime(candidate_id=request.candidates[0].candidate_id)
    trace_sink = InMemoryReferencedFigureShortlistTraceSink()

    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id="request:zero-image-shortlist",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=resolutions,
        active_generation_id=resolutions[0].mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {resolutions[0].asset.document_raw_digest}
        ),
        trace_sink=trace_sink,
        image_budget=0,
        selection_contract_version="v2",
    )

    assert outcome.status == ReferencedFigureShortlistStatus.success
    assert outcome.selection is not None
    assert outcome.selection.selected_images == ()
    assert len(outcome.selection.omissions) == 1
    assert provider.invocation_count == 1
    assert len(trace_sink.events) == 1
    event = trace_sink.events[0]
    assert event.schema_version == "ragi.referenced-figure-shortlist-trace.v2"
    assert event.selection == outcome.selection
    assert event.selected_dispatch_candidate_ids == ()


def test_v1_mismatch_selected_trace_still_replays_unchanged(tmp_path: Path) -> None:
    request, resolutions = _request(tmp_path)
    candidate_id = request.candidates[0].candidate_id
    proposal = ReferencedFigureShortlistProposal(
        judgements=(
            ReferencedFigureShortlistJudgement(
                candidate_id=candidate_id,
                relevance=ReferencedFigureRelevance.clear_mismatch,
                reason="Historical v1 policy still fills its image slot.",
            ),
        ),
        priority_order=(candidate_id,),
    )
    runtime, provider, _sink = _runtime(
        candidate_id=candidate_id,
        output_json=proposal.model_dump_json(),
    )
    trace_sink = InMemoryReferencedFigureShortlistTraceSink()

    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id="request:v1-mismatch-replay",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=resolutions,
        active_generation_id=resolutions[0].mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {resolutions[0].asset.document_raw_digest}
        ),
        trace_sink=trace_sink,
    )

    assert outcome.status == ReferencedFigureShortlistStatus.success
    assert outcome.schema_version == "referenced-figure-shortlist-outcome.v1"
    assert outcome.selection is not None
    assert outcome.selection.dispatch_candidate_ids == (candidate_id,)
    assert provider.invocation_count == 1
    event = trace_sink.events[0]
    assert event.schema_version == "ragi.referenced-figure-shortlist-trace.v1"
    assert ReferencedFigureShortlistTraceEvent.model_validate(
        event.model_dump(mode="json")
    ) == event


def test_recall_policy_keeps_figure_2_6_then_close_2_4_ahead_of_distractors(
    tmp_path: Path,
) -> None:
    _request_value, base_resolutions = _request(tmp_path)
    figure_2_6 = base_resolutions[0]
    figure_2_4 = _variant_resolution(
        figure_2_6,
        ordinal=24,
        label="2.4",
        caption_detail="Regional methane emissions without sector detail.",
    )
    figure_4_9 = _variant_resolution(
        figure_2_6,
        ordinal=49,
        label="4.9",
        caption_detail="Mitigation potential in 2020 and 2030.",
    )
    climate_finance = _variant_resolution(
        figure_2_6,
        ordinal=81,
        label="8.1",
        caption_detail="Unrelated climate-finance flows.",
    )

    request, _validation, selection = _select_fixture(
        resolutions=(figure_2_6, figure_2_4, figure_4_9, climate_finance),
        priority_labels=("4.9", "2.4", "8.1", "2.6"),
        relevance_by_label={
            "2.6": ReferencedFigureRelevance.relevant,
            "2.4": ReferencedFigureRelevance.uncertain,
            "4.9": ReferencedFigureRelevance.clear_mismatch,
            "8.1": ReferencedFigureRelevance.clear_mismatch,
        },
    )

    candidate_ids = {
        candidate.normalized_label: candidate.candidate_id
        for candidate in request.candidates
    }
    assert selection.policy_ordered_candidate_ids == (
        candidate_ids["2.6"],
        candidate_ids["2.4"],
        candidate_ids["4.9"],
        candidate_ids["8.1"],
    )
    assert selection.dispatch_candidate_ids == (
        candidate_ids["2.6"],
        candidate_ids["2.4"],
        candidate_ids["4.9"],
    )
    assert selection.omissions == ()
    assert ReferencedFigureShortlistSelection.model_validate(
        selection.model_dump(mode="json")
    ) == selection


def test_v2_budget_three_excludes_mismatches_and_refuses_mismatch_replay(
    tmp_path: Path,
) -> None:
    _request_value, base_resolutions = _request(tmp_path)
    relevant = base_resolutions[0]
    mismatch = _variant_resolution(
        relevant,
        ordinal=903,
        label="4.9",
        caption_detail="A clear mismatch.",
    )
    request, _validation, selection = _select_fixture(
        resolutions=(relevant, mismatch),
        priority_labels=("4.9", "2.6"),
        relevance_by_label={
            "2.6": ReferencedFigureRelevance.relevant,
            "4.9": ReferencedFigureRelevance.clear_mismatch,
        },
        image_budget=3,
        selection_contract_version="v2",
    )
    ids = {
        candidate.normalized_label: candidate.candidate_id
        for candidate in request.candidates
    }
    assert isinstance(selection, ReferencedFigureShortlistSelectionV2)
    assert selection.dispatch_candidate_ids == (ids["2.6"],)

    replay = selection.model_dump(mode="json")
    replay["selected_images"].append(
        {
            "image_sha256": mismatch.asset.image_sha256,
            "dispatch_candidate_id": ids["4.9"],
            "candidate_ids": [ids["4.9"]],
        }
    )
    with pytest.raises(ValidationError, match="deterministic policy"):
        ReferencedFigureShortlistSelectionV2.model_validate(replay)


def test_zero_image_budget_keeps_semantic_policy_and_records_plausible_cap_omissions(
    tmp_path: Path,
) -> None:
    _request_value, base_resolutions = _request(tmp_path)
    relevant = base_resolutions[0]
    uncertain = _variant_resolution(
        relevant,
        ordinal=901,
        label="2.4",
        caption_detail="A second plausible candidate.",
    )
    mismatch = _variant_resolution(
        relevant,
        ordinal=902,
        label="4.9",
        caption_detail="A clear mismatch.",
    )

    request, _validation, selection = _select_fixture(
        resolutions=(relevant, uncertain, mismatch),
        priority_labels=("4.9", "2.4", "2.6"),
        relevance_by_label={
            "2.6": ReferencedFigureRelevance.relevant,
            "2.4": ReferencedFigureRelevance.uncertain,
            "4.9": ReferencedFigureRelevance.clear_mismatch,
        },
        image_budget=0,
        selection_contract_version="v2",
    )

    ids = {
        candidate.normalized_label: candidate.candidate_id
        for candidate in request.candidates
    }
    assert isinstance(selection, ReferencedFigureShortlistSelectionV2)
    assert selection.image_budget == 0
    assert selection.policy_ordered_candidate_ids == (
        ids["2.6"],
        ids["2.4"],
        ids["4.9"],
    )
    assert selection.selected_images == ()
    assert [item.candidate_id for item in selection.omissions] == [
        ids["2.6"],
        ids["2.4"],
    ]
    assert all(
        item.reason == ReferencedFigureShortlistOmissionReason.distinct_image_cap
        for item in selection.omissions
    )

    replay = selection.model_dump(mode="json")
    replay["selected_images"] = [
        {
            "image_sha256": mismatch.asset.image_sha256,
            "dispatch_candidate_id": ids["4.9"],
            "candidate_ids": [ids["4.9"]],
        }
    ]
    with pytest.raises(ValidationError, match="deterministic policy"):
        ReferencedFigureShortlistSelectionV2.model_validate(replay)


@pytest.mark.parametrize("image_budget", (-1, 4))
def test_selection_refuses_image_budget_outside_zero_to_three(
    tmp_path: Path,
    image_budget: int,
) -> None:
    request, resolutions = _request(tmp_path)
    proposal = ReferencedFigureShortlistProposal(
        judgements=(
            ReferencedFigureShortlistJudgement(
                candidate_id=request.candidates[0].candidate_id,
                relevance=ReferencedFigureRelevance.relevant,
                reason="The source context is material.",
            ),
        ),
        priority_order=(request.candidates[0].candidate_id,),
    )
    validation = validate_referenced_figure_shortlist_proposal(
        request=request,
        proposal=proposal,
    )

    with pytest.raises(ValueError, match="between zero and three"):
        select_referenced_figure_shortlist(
            request=request,
            validation=validation,
            resolutions=resolutions,
            authorized_document_raw_digests=frozenset(
                {resolutions[0].asset.document_raw_digest}
            ),
            image_budget=image_budget,
        )


def test_v1_selection_contract_refuses_a_nonhistorical_budget(tmp_path: Path) -> None:
    request, resolutions = _request(tmp_path)
    proposal = ReferencedFigureShortlistProposal(
        judgements=(
            ReferencedFigureShortlistJudgement(
                candidate_id=request.candidates[0].candidate_id,
                relevance=ReferencedFigureRelevance.relevant,
                reason="The source context is material.",
            ),
        ),
        priority_order=(request.candidates[0].candidate_id,),
    )
    validation = validate_referenced_figure_shortlist_proposal(
        request=request,
        proposal=proposal,
    )

    with pytest.raises(ValueError, match="v1 selection contract requires budget three"):
        select_referenced_figure_shortlist(
            request=request,
            validation=validation,
            resolutions=resolutions,
            authorized_document_raw_digests=frozenset(
                {resolutions[0].asset.document_raw_digest}
            ),
            image_budget=2,
        )


def test_same_class_candidates_preserve_validated_model_order_deterministically(
    tmp_path: Path,
) -> None:
    _request_value, base_resolutions = _request(tmp_path)
    base = base_resolutions[0]
    figure_2_4 = _variant_resolution(
        base,
        ordinal=124,
        label="2.4",
        caption_detail="Close regional candidate.",
    )
    figure_3_1 = _variant_resolution(
        base,
        ordinal=131,
        label="3.1",
        caption_detail="Another plausible candidate.",
    )
    priorities = ("3.1", "2.6", "2.4")
    relevance = {
        label: ReferencedFigureRelevance.relevant for label in priorities
    }

    _request_one, _validation_one, first = _select_fixture(
        resolutions=(base, figure_2_4, figure_3_1),
        priority_labels=priorities,
        relevance_by_label=relevance,
    )
    _request_two, _validation_two, second = _select_fixture(
        resolutions=(figure_3_1, base, figure_2_4),
        priority_labels=priorities,
        relevance_by_label=relevance,
    )

    assert first.policy_ordered_candidate_ids == second.policy_ordered_candidate_ids
    assert first.dispatch_candidate_ids == second.dispatch_candidate_ids


def test_duplicate_digest_uses_one_slot_retains_all_identities_and_records_omission(
    tmp_path: Path,
) -> None:
    _request_value, base_resolutions = _request(tmp_path)
    first = base_resolutions[0]
    assert first.asset is not None
    duplicate = _variant_resolution(
        first,
        ordinal=204,
        label="2.4",
        caption_detail="A second citation of the same source image.",
        image_sha256=first.asset.image_sha256,
    )
    third = _variant_resolution(
        first,
        ordinal=231,
        label="3.1",
        caption_detail="A distinct plausible image.",
    )

    request, _validation, selection = _select_fixture(
        resolutions=(first, duplicate, third),
        priority_labels=("2.6", "2.4", "3.1"),
        relevance_by_label={
            "2.6": ReferencedFigureRelevance.relevant,
            "2.4": ReferencedFigureRelevance.relevant,
            "3.1": ReferencedFigureRelevance.uncertain,
        },
    )

    ids = {
        candidate.normalized_label: candidate.candidate_id
        for candidate in request.candidates
    }
    assert len(selection.selected_images) == 2
    assert selection.selected_images[0].candidate_ids == (ids["2.6"], ids["2.4"])
    assert selection.dispatch_candidate_ids == (ids["2.6"], ids["3.1"])
    assert [item.model_dump(mode="json") for item in selection.omissions] == [
        {
            "candidate_id": ids["2.4"],
            "relevance": "relevant",
            "image_sha256": first.asset.image_sha256,
            "reason": "duplicate_selected_digest",
        }
    ]


def test_four_plausible_distinct_images_record_the_candidate_omitted_by_cap(
    tmp_path: Path,
) -> None:
    _request_value, base_resolutions = _request(tmp_path)
    base = base_resolutions[0]
    variants = (
        base,
        _variant_resolution(
            base,
            ordinal=324,
            label="2.4",
            caption_detail="Close candidate.",
        ),
        _variant_resolution(
            base,
            ordinal=331,
            label="3.1",
            caption_detail="Third plausible candidate.",
        ),
        _variant_resolution(
            base,
            ordinal=332,
            label="3.2",
            caption_detail="Fourth plausible candidate.",
        ),
    )

    request, _validation, selection = _select_fixture(
        resolutions=variants,
        priority_labels=("2.6", "2.4", "3.1", "3.2"),
        relevance_by_label={
            "2.6": ReferencedFigureRelevance.relevant,
            "2.4": ReferencedFigureRelevance.uncertain,
            "3.1": ReferencedFigureRelevance.uncertain,
            "3.2": ReferencedFigureRelevance.uncertain,
        },
    )

    ids = {
        candidate.normalized_label: candidate.candidate_id
        for candidate in request.candidates
    }
    assert len(selection.selected_images) == 3
    assert selection.dispatch_candidate_ids == (
        ids["2.6"],
        ids["2.4"],
        ids["3.1"],
    )
    assert len(selection.omissions) == 1
    assert selection.omissions[0].candidate_id == ids["3.2"]
    assert selection.omissions[0].reason == (
        ReferencedFigureShortlistOmissionReason.distinct_image_cap
    )
    assert "visual" not in selection.omissions[0].model_dump_json()


def test_duplicate_of_a_never_selected_capped_digest_remains_cap_omitted(
    tmp_path: Path,
) -> None:
    _request_value, base_resolutions = _request(tmp_path)
    base = base_resolutions[0]
    second = _variant_resolution(
        base,
        ordinal=424,
        label="2.4",
        caption_detail="Second plausible image.",
    )
    third = _variant_resolution(
        base,
        ordinal=431,
        label="3.1",
        caption_detail="Third plausible image.",
    )
    capped = _variant_resolution(
        base,
        ordinal=432,
        label="3.2",
        caption_detail="Fourth plausible image.",
    )
    assert capped.asset is not None
    capped_duplicate = _variant_resolution(
        base,
        ordinal=433,
        label="3.3",
        caption_detail="Another citation of the capped image.",
        image_sha256=capped.asset.image_sha256,
    )

    request, _validation, selection = _select_fixture(
        resolutions=(base, second, third, capped, capped_duplicate),
        priority_labels=("2.6", "2.4", "3.1", "3.2", "3.3"),
        relevance_by_label={
            label: ReferencedFigureRelevance.uncertain
            for label in ("2.6", "2.4", "3.1", "3.2", "3.3")
        },
    )

    ids = {
        candidate.normalized_label: candidate.candidate_id
        for candidate in request.candidates
    }
    assert [item.candidate_id for item in selection.omissions] == [
        ids["3.2"],
        ids["3.3"],
    ]
    assert all(
        item.reason == ReferencedFigureShortlistOmissionReason.distinct_image_cap
        for item in selection.omissions
    )


def test_selection_rejects_request_resolution_binding_drift(tmp_path: Path) -> None:
    request, resolutions = _request(tmp_path)
    candidate = request.candidates[0]
    proposal = ReferencedFigureShortlistProposal(
        judgements=(
            ReferencedFigureShortlistJudgement(
                candidate_id=candidate.candidate_id,
                relevance=ReferencedFigureRelevance.relevant,
                reason="The source context matches the material need.",
            ),
        ),
        priority_order=(candidate.candidate_id,),
    )
    validation = validate_referenced_figure_shortlist_proposal(
        request=request,
        proposal=proposal,
    )
    resolution = resolutions[0]
    assert resolution.asset is not None
    drifted_resolution = replace(
        resolution,
        asset=replace(
            resolution.asset,
            caption_text="A caption that differs from the disclosed request.",
        ),
    )

    with pytest.raises(
        ReferencedFigureShortlistInputError,
        match="differs from its request source",
    ):
        select_referenced_figure_shortlist(
            request=request,
            validation=validation,
            resolutions=(drifted_resolution,),
            authorized_document_raw_digests=frozenset(
                {resolution.asset.document_raw_digest}
            ),
        )


def test_selection_schema_replays_digest_groups_and_omissions_exactly(
    tmp_path: Path,
) -> None:
    _request_value, base_resolutions = _request(tmp_path)
    first = base_resolutions[0]
    assert first.asset is not None
    duplicate = _variant_resolution(
        first,
        ordinal=504,
        label="2.4",
        caption_detail="The same image is cited under another source identity.",
        image_sha256=first.asset.image_sha256,
    )
    third = _variant_resolution(
        first,
        ordinal=531,
        label="3.1",
        caption_detail="A distinct plausible image.",
    )
    fourth = _variant_resolution(
        first,
        ordinal=532,
        label="3.2",
        caption_detail="Another distinct plausible image.",
    )
    fifth = _variant_resolution(
        first,
        ordinal=533,
        label="3.3",
        caption_detail="The plausible image beyond the cap.",
    )
    request, _validation, selection = _select_fixture(
        resolutions=(first, duplicate, third, fourth, fifth),
        priority_labels=("2.6", "2.4", "3.1", "3.2", "3.3"),
        relevance_by_label={
            label: ReferencedFigureRelevance.uncertain
            for label in ("2.6", "2.4", "3.1", "3.2", "3.3")
        },
    )
    ids = {
        candidate.normalized_label: candidate.candidate_id
        for candidate in request.candidates
    }
    payload = selection.model_dump(mode="json")

    missing_omission = json.loads(json.dumps(payload))
    missing_omission["omissions"] = missing_omission["omissions"][:-1]
    wrong_omission_reason = json.loads(json.dumps(payload))
    wrong_omission_reason["omissions"][0]["reason"] = "distinct_image_cap"
    spurious_omission = json.loads(json.dumps(payload))
    spurious_omission["omissions"].append(
        {
            "candidate_id": ids["3.1"],
            "relevance": "uncertain",
            "image_sha256": third.asset.image_sha256,
            "reason": "distinct_image_cap",
        }
    )
    reordered_digest_group = json.loads(json.dumps(payload))
    reordered_digest_group["selected_images"][0]["dispatch_candidate_id"] = ids["2.4"]
    reordered_digest_group["selected_images"][0]["candidate_ids"] = [
        ids["2.4"],
        ids["2.6"],
    ]
    malformed_candidate = json.loads(json.dumps(payload))
    malformed_candidate["policy_ordered_candidates"][0]["candidate_id"] = (
        "figure-candidate:not-a-digest"
    )

    for contradictory in (
        missing_omission,
        wrong_omission_reason,
        spurious_omission,
        reordered_digest_group,
        malformed_candidate,
    ):
        with pytest.raises(ValidationError):
            ReferencedFigureShortlistSelection.model_validate(contradictory)


def test_selection_schema_rejects_clear_mismatch_displacing_plausible_candidate(
    tmp_path: Path,
) -> None:
    _request_value, base_resolutions = _request(tmp_path)
    relevant = base_resolutions[0]
    mismatch = _variant_resolution(
        relevant,
        ordinal=649,
        label="4.9",
        caption_detail="Mitigation potential in the wrong years.",
    )
    _request_value, _validation, selection = _select_fixture(
        resolutions=(relevant, mismatch),
        priority_labels=("4.9", "2.6"),
        relevance_by_label={
            "2.6": ReferencedFigureRelevance.relevant,
            "4.9": ReferencedFigureRelevance.clear_mismatch,
        },
    )
    payload = selection.model_dump(mode="json")
    payload["policy_ordered_candidates"] = list(
        reversed(payload["policy_ordered_candidates"])
    )
    payload["selected_images"] = list(reversed(payload["selected_images"]))

    with pytest.raises(ValidationError, match="recall-first class order"):
        ReferencedFigureShortlistSelection.model_validate(payload)


def test_success_outcome_rejects_selection_relevance_drift_from_validated_proposal(
    tmp_path: Path,
) -> None:
    request, resolutions = _request(tmp_path)
    candidate = request.candidates[0]
    proposal = ReferencedFigureShortlistProposal(
        judgements=(
            ReferencedFigureShortlistJudgement(
                candidate_id=candidate.candidate_id,
                relevance=ReferencedFigureRelevance.uncertain,
                reason="The source context makes the generic caption plausible.",
            ),
        ),
        priority_order=(candidate.candidate_id,),
    )
    validation = validate_referenced_figure_shortlist_proposal(
        request=request,
        proposal=proposal,
    )
    assert resolutions[0].asset is not None
    selection = select_referenced_figure_shortlist(
        request=request,
        validation=validation,
        resolutions=resolutions,
        authorized_document_raw_digests=frozenset(
            {resolutions[0].asset.document_raw_digest}
        ),
    )
    drifted_payload = selection.model_dump(mode="json")
    drifted_payload["policy_ordered_candidates"][0]["relevance"] = "relevant"
    drifted_selection = ReferencedFigureShortlistSelection.model_validate(
        drifted_payload
    )

    with pytest.raises(ValidationError, match="deterministic order"):
        ReferencedFigureShortlistOutcome(
            status=ReferencedFigureShortlistStatus.success,
            supplied_candidate_ids=validation.supplied_candidate_ids,
            validation=validation,
            selection=drifted_selection,
            selected_candidate_ids=drifted_selection.dispatch_candidate_ids,
        )


@pytest.mark.parametrize(
    ("changed_field", "changed_value"),
    [
        ("relevance", "relevant"),
        ("reason", "A reconstructed reason not returned in the proposal."),
    ],
)
def test_reconstructed_success_rejects_ordered_judgement_drift_from_proposal(
    tmp_path: Path,
    changed_field: str,
    changed_value: str,
) -> None:
    request, resolutions = _request(tmp_path)
    assert resolutions[0].asset is not None
    runtime, _provider, _sink = _runtime(
        candidate_id=request.candidates[0].candidate_id
    )
    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id=f"request:reconstructed-{changed_field}",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=resolutions,
        active_generation_id=resolutions[0].mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {resolutions[0].asset.document_raw_digest}
        ),
    )
    assert outcome.status == ReferencedFigureShortlistStatus.success
    payload = outcome.model_dump(mode="json")
    payload["validation"]["ordered_judgements"][0][changed_field] = changed_value
    if changed_field == "relevance":
        payload["selection"]["policy_ordered_candidates"][0]["relevance"] = (
            changed_value
        )

    with pytest.raises(
        ValidationError,
        match="ordered judgement objects differ from proposal",
    ):
        ReferencedFigureShortlistOutcome.model_validate(payload)


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_code"),
    [
        (
            SemanticInvalidOutputError("invalid"),
            ReferencedFigureShortlistStatus.invalid_output,
            "referenced_figure_shortlist_invalid_output",
        ),
        (
            SemanticProviderUnavailableError("unavailable"),
            ReferencedFigureShortlistStatus.unavailable,
            "referenced_figure_shortlist_provider_unavailable",
        ),
        (
            SemanticCancellationError("cancelled"),
            ReferencedFigureShortlistStatus.cancellation,
            "referenced_figure_shortlist_cancelled",
        ),
        (
            TimeoutError("timeout"),
            ReferencedFigureShortlistStatus.timeout,
            "referenced_figure_shortlist_timeout",
        ),
        (
            SemanticBudgetExceededError("budget"),
            ReferencedFigureShortlistStatus.budget_failure,
            "referenced_figure_shortlist_budget_failure",
        ),
    ],
)
def test_runtime_failures_return_typed_limitations_and_no_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_status: ReferencedFigureShortlistStatus,
    expected_code: str,
) -> None:
    request, resolutions = _request(tmp_path)
    assert resolutions[0].asset is not None
    runtime, provider, _sink = _runtime(candidate_id=request.candidates[0].candidate_id)
    trace_sink = InMemoryReferencedFigureShortlistTraceSink()

    def fail(_invocation):
        raise error

    monkeypatch.setattr(runtime, "invoke", fail)
    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id="request:shortlist-failure",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=resolutions,
        active_generation_id=resolutions[0].mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {resolutions[0].asset.document_raw_digest}
        ),
        trace_sink=trace_sink,
    )

    assert isinstance(outcome, ReferencedFigureShortlistOutcome)
    assert outcome.status == expected_status
    assert outcome.limitation_code == expected_code
    assert outcome.validation is None
    assert outcome.selected_candidate_ids == ()
    assert provider.invocation_count == 0
    assert len(trace_sink.events) == 1
    event = trace_sink.events[0]
    assert event.status == expected_status
    assert event.validation_decision == (
        ReferencedFigureShortlistValidationDecision.schema_invalid
        if expected_status == ReferencedFigureShortlistStatus.invalid_output
        else ReferencedFigureShortlistValidationDecision.not_attempted
    )
    assert event.attempt_count == 1
    reconstructed_no_call = event.model_dump(mode="json")
    reconstructed_no_call["attempt_count"] = 0
    expected_error = (
        "must exceed the input limit"
        if expected_status == ReferencedFigureShortlistStatus.budget_failure
        else "must record one attempt"
    )
    with pytest.raises(ValidationError, match=expected_error):
        ReferencedFigureShortlistTraceEvent.model_validate(reconstructed_no_call)
    wrong_limitation = event.model_dump(mode="json")
    wrong_limitation["limitation_code"] = "referenced_figure_shortlist_wrong"
    with pytest.raises(ValidationError, match="limitation differs from its status"):
        ReferencedFigureShortlistTraceEvent.model_validate(wrong_limitation)
    if expected_status != ReferencedFigureShortlistStatus.invalid_output:
        forged_output = event.model_dump(mode="json")
        forged_output["output_digest"] = "sha256:" + "8" * 64
        forged_output["output_characters"] = 1
        with pytest.raises(ValidationError, match="cannot contain an output identity"):
            ReferencedFigureShortlistTraceEvent.model_validate(forged_output)
    if expected_status == ReferencedFigureShortlistStatus.unavailable:
        missing_roster = event.model_dump(mode="json")
        missing_roster["supplied_candidate_ids"] = []
        missing_roster["source_bindings"] = []
        with pytest.raises(
            ValidationError,
            match="requires its roster, bindings, and prompt",
        ):
            ReferencedFigureShortlistTraceEvent.model_validate(missing_roster)
        missing_bindings = event.model_dump(mode="json")
        missing_bindings["source_bindings"] = []
        with pytest.raises(ValidationError, match="lacks source bindings"):
            ReferencedFigureShortlistTraceEvent.model_validate(missing_bindings)
        missing_prompt = event.model_dump(mode="json")
        missing_prompt["prompt_digest"] = None
        missing_prompt["prompt_characters"] = None
        with pytest.raises(ValidationError, match="lacks a prompt identity"):
            ReferencedFigureShortlistTraceEvent.model_validate(missing_prompt)


def test_post_validation_selection_failure_is_invalid_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request, resolutions = _request(tmp_path)
    assert resolutions[0].asset is not None
    runtime, provider, _sink = _runtime(
        candidate_id=request.candidates[0].candidate_id
    )
    trace_sink = InMemoryReferencedFigureShortlistTraceSink()

    def reject_selection(**_kwargs) -> ReferencedFigureShortlistSelection:
        raise ReferencedFigureShortlistInputError("authenticated selection drift")

    monkeypatch.setattr(
        shortlist_module,
        "_select_referenced_figure_shortlist_from_bindings",
        reject_selection,
    )

    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id="request:post-validation-selection-failure",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=resolutions,
        active_generation_id=resolutions[0].mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {resolutions[0].asset.document_raw_digest}
        ),
        trace_sink=trace_sink,
    )

    assert outcome.status == ReferencedFigureShortlistStatus.invalid_output
    assert outcome.limitation_code == "referenced_figure_shortlist_invalid_output"
    assert provider.invocation_count == 1
    assert len(trace_sink.events) == 1
    event = trace_sink.events[0]
    assert event.status == ReferencedFigureShortlistStatus.invalid_output
    assert event.validation_decision == (
        ReferencedFigureShortlistValidationDecision.roster_rejected
    )
    assert event.attempt_count == 1
    assert event.output_digest is not None
    assert event.parsed_proposal is not None
    assert event.validation is not None
    assert event.selection is None


def test_aggregate_input_over_budget_is_a_typed_failure_without_dispatch(
    tmp_path: Path,
) -> None:
    request, resolutions = _request(tmp_path)
    assert resolutions[0].asset is not None
    runtime, provider, _sink = _runtime(
        candidate_id=request.candidates[0].candidate_id,
        maximum_input_chars=len(referenced_figure_shortlist_prompt(request)) - 1,
    )
    trace_sink = InMemoryReferencedFigureShortlistTraceSink()

    outcome = run_referenced_figure_shortlist(
        runtime=runtime,
        request_id="request:shortlist-input-over-budget",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=resolutions,
        active_generation_id=resolutions[0].mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {resolutions[0].asset.document_raw_digest}
        ),
        trace_sink=trace_sink,
    )

    assert outcome.status == ReferencedFigureShortlistStatus.budget_failure
    assert outcome.limitation_code == "referenced_figure_shortlist_budget_failure"
    assert outcome.validation is None
    assert outcome.selected_candidate_ids == ()
    assert provider.invocation_count == 0
    assert len(trace_sink.events) == 1
    event = trace_sink.events[0]
    prompt = referenced_figure_shortlist_prompt(request)
    assert event.status == ReferencedFigureShortlistStatus.budget_failure
    assert event.prompt_digest == text_digest(prompt)
    assert event.prompt_characters == len(prompt)
    assert event.maximum_input_characters == len(prompt) - 1
    assert event.prompt_truncated is False
    assert event.attempt_count == 0
    assert event.output_digest is None
    assert prompt not in event.model_dump_json()
    wrong_status = event.model_dump(mode="json")
    wrong_status["status"] = "unavailable"
    wrong_status["limitation_code"] = (
        "referenced_figure_shortlist_provider_unavailable"
    )
    with pytest.raises(ValidationError, match="pre-call budget failure"):
        ReferencedFigureShortlistTraceEvent.model_validate(wrong_status)
    attempted_oversize = event.model_dump(mode="json")
    attempted_oversize["attempt_count"] = 1
    with pytest.raises(ValidationError, match="pre-call budget failure"):
        ReferencedFigureShortlistTraceEvent.model_validate(attempted_oversize)
    non_oversized_predispatch = event.model_dump(mode="json")
    non_oversized_predispatch["prompt_characters"] = event.maximum_input_characters
    with pytest.raises(ValidationError, match="must exceed the input limit"):
        ReferencedFigureShortlistTraceEvent.model_validate(
            non_oversized_predispatch
        )
    missing_roster = event.model_dump(mode="json")
    missing_roster["supplied_candidate_ids"] = []
    missing_roster["source_bindings"] = []
    with pytest.raises(ValidationError, match="requires its roster and bindings"):
        ReferencedFigureShortlistTraceEvent.model_validate(missing_roster)
    wrong_limitation = event.model_dump(mode="json")
    wrong_limitation["limitation_code"] = "referenced_figure_shortlist_timeout"
    with pytest.raises(ValidationError, match="limitation differs from its status"):
        ReferencedFigureShortlistTraceEvent.model_validate(wrong_limitation)


def test_structured_trace_excludes_source_text_paths_and_image_payloads(
    tmp_path: Path,
) -> None:
    request, resolutions = _request(
        tmp_path,
        caption="Figure 2.6: SECRET-CAPTION-CONTENT",
    )
    resolution = resolutions[0]
    assert resolution.asset is not None
    runtime, _provider, _call_sink = _runtime(
        candidate_id=request.candidates[0].candidate_id
    )
    trace_sink = InMemoryReferencedFigureShortlistTraceSink()

    run_referenced_figure_shortlist(
        runtime=runtime,
        request_id="request:source-safe-structured-trace",
        question=QUESTION,
        requirement_plan=_plan(),
        resolutions=resolutions,
        active_generation_id=resolution.mention.generation_id,
        authorized_document_raw_digests=frozenset(
            {resolution.asset.document_raw_digest}
        ),
        trace_sink=trace_sink,
    )

    assert len(trace_sink.events) == 1
    serialized = trace_sink.events[0].model_dump_json()
    assert request.candidates[0].full_caption not in serialized
    assert all(
        excerpt.text not in serialized
        for excerpt in request.candidates[0].citing_excerpts
    )
    assert str(resolution.asset.image_path) not in serialized
    assert "image_path" not in serialized
    assert "image_bytes" not in serialized
    assert "full_caption" not in serialized
    assert "citing_excerpt" not in serialized


def test_terminal_trace_sink_failure_propagates_after_the_model_result(
    tmp_path: Path,
) -> None:
    request, resolutions = _request(tmp_path)
    resolution = resolutions[0]
    assert resolution.asset is not None
    runtime, provider, _call_sink = _runtime(
        candidate_id=request.candidates[0].candidate_id
    )

    class FailingTraceSink:
        def append(self, _event: ReferencedFigureShortlistTraceEvent) -> None:
            raise RuntimeError("shortlist trace sink failed")

    with pytest.raises(RuntimeError, match="shortlist trace sink failed"):
        run_referenced_figure_shortlist(
            runtime=runtime,
            request_id="request:failed-structured-trace-write",
            question=QUESTION,
            requirement_plan=_plan(),
            resolutions=resolutions,
            active_generation_id=resolution.mention.generation_id,
            authorized_document_raw_digests=frozenset(
                {resolution.asset.document_raw_digest}
            ),
            trace_sink=FailingTraceSink(),
        )

    assert provider.invocation_count == 1


def test_answer_trace_writes_terminal_decision_after_phase1_prompt_and_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library_root = tmp_path / "library"
    library_root.mkdir()
    request, resolutions = _request(library_root)
    resolution = resolutions[0]
    assert resolution.asset is not None
    request_id = "request:on-disk-shortlist-order"
    runtime, provider, _call_sink = _runtime(
        candidate_id=request.candidates[0].candidate_id
    )
    trace = AnswerTrace.create(tmp_path / "traces", QUESTION)
    shortlist_path = trace.directory / "19_referenced_figure_shortlist.txt"
    exact_prompt = referenced_figure_shortlist_prompt(request)
    observed_incremental_writes = {
        "prompt_before_provider_return": False,
        "response_before_terminal_append": False,
    }
    original_invoke = provider.invoke

    def inspect_prompt_before_provider_return(**kwargs):
        assert shortlist_path.is_file()
        in_progress = shortlist_path.read_text(encoding="utf-8")
        assert exact_prompt in in_progress
        assert "Output schema JSON (exact):" in in_progress
        assert "Raw semantic provider response" not in in_progress
        assert "referenced_figure_shortlist_decision" not in in_progress
        observed_incremental_writes["prompt_before_provider_return"] = True
        return original_invoke(**kwargs)

    monkeypatch.setattr(provider, "invoke", inspect_prompt_before_provider_return)

    answer_trace_sink = AnswerTraceReferencedFigureShortlistSink(trace)

    class InspectingTraceSink:
        def append(self, event: ReferencedFigureShortlistTraceEvent) -> None:
            in_progress = shortlist_path.read_text(encoding="utf-8")
            assert "Raw semantic provider response" in in_progress
            assert "referenced_figure_shortlist_decision" not in in_progress
            observed_incremental_writes["response_before_terminal_append"] = True
            answer_trace_sink.append(event)

    trace.record(
        TraceStage.returned_chunks,
        "Raw referenced-figure roster",
        '{"event_type":"raw_figure_roster"}',
    )
    trace.record(
        TraceStage.returned_chunks,
        "Raw referenced-figure asset resolution",
        '{"event_type":"raw_figure_asset_resolution"}',
    )
    bind_trace(request_id, trace)
    try:
        outcome = run_referenced_figure_shortlist(
            runtime=runtime,
            request_id=request_id,
            question=QUESTION,
            requirement_plan=_plan(),
            resolutions=resolutions,
            active_generation_id=resolution.mention.generation_id,
            authorized_document_raw_digests=frozenset(
                {resolution.asset.document_raw_digest}
            ),
            trace_sink=InspectingTraceSink(),
        )
    finally:
        unbind_trace(request_id)
        trace.close()

    assert outcome.status == ReferencedFigureShortlistStatus.success
    assert provider.invocation_count == 1
    assert all(observed_incremental_writes.values())
    phase1_path = trace.directory / "6_returned_chunks.txt"
    phase1_text = phase1_path.read_text(encoding="utf-8")
    shortlist_text = shortlist_path.read_text(encoding="utf-8")
    assert phase1_text.index("raw_figure_roster") < phase1_text.index(
        "raw_figure_asset_resolution"
    )
    assert phase1_path.stat().st_mtime_ns <= shortlist_path.stat().st_mtime_ns
    assert shortlist_text.count(exact_prompt) == 1
    assert shortlist_text.index(exact_prompt) < shortlist_text.index(
        "Raw semantic provider response"
    )
    assert shortlist_text.index("Raw semantic provider response") < shortlist_text.index(
        '"event_type": "referenced_figure_shortlist_decision"'
    )
