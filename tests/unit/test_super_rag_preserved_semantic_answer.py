"""Focused coverage for canonicalizing an already composed semantic answer."""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from super_rag.retrieval.admission import SourcePolicyRecord
from super_rag.retrieval.answer_pipeline import DisclosurePolicy, ReaderVariant
from super_rag.retrieval.contracts import (
    ExtractionAssurance,
    GenerationRef,
    SourceLeafRef,
    SufficiencyStatus,
    TerminalOutcomeKind,
    text_digest,
)
from super_rag.retrieval.semantic_answer_slice import (
    AnswerSemanticAssuranceBinding,
    SemanticAnswerDraftProposal,
    SemanticAnswerDraftUnit,
    SemanticAnswerRequirementCoverage,
    SemanticAnswerSlice,
    SemanticClaimExtractionProposal,
    SemanticClaimProposal,
    SemanticEvidencePack,
    SemanticFactualReviewProposal,
    SemanticUnitFactualReview,
    SemanticUsefulnessRequirementFinding,
    SemanticUsefulnessReviewProposal,
    SemanticVerticalAnswer,
)
from super_rag.retrieval.sufficiency import AnswerDisposition
from super_rag.runner import RetrievalObservation
from super_rag.runtime.executor import (
    DeterministicRequestRunner,
    DeterministicRunResult,
    RunnerRequest,
)
from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticLocality,
    SemanticProviderKind,
)
from super_rag.semantic.profiles import CODEX_SEMANTIC_PROFILE_V2, semantic_task_registrations
from super_rag.semantic.runtime import SemanticRuntime
from super_rag.semantic.testing import StubSemanticProvider
from super_rag.wiki.admission import WikiRetentionPolicy, admit_verified_answer
from super_rag.wiki.contracts import WikiAdmissionStatus


class _TwoLeafProvider:
    name = "preserved-answer-fixture"

    def retrieve(self, query: str, *, generation: GenerationRef) -> RetrievalObservation:
        del query
        texts = {
            "source-leaf:1": "Background material that is not used by the answer.",
            "source-leaf:2": "The source says the preserved answer is supported.",
        }
        leaves = tuple(
            SourceLeafRef(
                evidence_id=evidence_id,
                generation_id=generation.generation_id,
                document_id=f"document:{index}",
                leaf_id=f"leaf:{index}",
                citation_label=f"[Document {index}, paragraph 1]",
                content_digest=text_digest(text),
                extraction_assurance=ExtractionAssurance.verified,
                element_ids=[f"element:{index}"],
                region_ids=[f"region:{index}"],
            )
            for index, (evidence_id, text) in enumerate(texts.items(), start=1)
        )
        return RetrievalObservation(
            provider_name=self.name,
            source_leaves=leaves,
            answer_text="",
            returned_text_by_evidence_id=texts,
            source_policy_records=tuple(
                SourcePolicyRecord(
                    evidence_id=leaf.evidence_id,
                    generation_id=leaf.generation_id,
                    document_id=leaf.document_id,
                    content_digest=leaf.content_digest,
                )
                for leaf in leaves
            ),
        )


class _UnexpectedSemanticSufficiencyAssessor:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def assess(self, **kwargs: object) -> object:
        del kwargs
        self.calls.append("sufficiency")
        raise AssertionError("preserved answer canonicalization ran semantic sufficiency")


def _request(*, disclosure_policy: DisclosurePolicy | None = None) -> RunnerRequest:
    return RunnerRequest(
        request_id="request:preserved-semantic-answer",
        user_query="What does the source say?",
        generation=GenerationRef(
            generation_id="generation:preserved-semantic-answer",
            manifest_digest="sha256:" + "1" * 64,
            corpus_root_digest="sha256:" + "2" * 64,
            activation_sequence=1,
        ),
        minimum_query_term_overlap=0,
        semantic_authoritative=True,
        disclosure_policy=disclosure_policy or DisclosurePolicy(),
    )


def _answer(request: RunnerRequest) -> SemanticVerticalAnswer:
    answer_text = "The preserved answer is supported. [Document 2, paragraph 1]"
    pack_digest = "sha256:" + "3" * 64
    factual_invocation_digest = "sha256:" + "4" * 64
    return SemanticVerticalAnswer(
        answer_text=answer_text,
        evidence_pack=SemanticEvidencePack(
            question_digest=text_digest(request.user_query),
            evidence_aliases=("E1", "E2"),
            requirement_aliases=("R1",),
            answer_brief="Answer from the admitted source evidence.",
            rendered_text="E1: background\nE2: support",
            pack_digest=pack_digest,
        ),
        claims=SemanticClaimExtractionProposal(
            claims=(
                SemanticClaimProposal(
                    claim_alias="C1",
                    text="The preserved answer is supported.",
                    exact_quote="The source says the preserved answer is supported.",
                    evidence_aliases=("E2",),
                    requirement_aliases=("R1",),
                ),
            )
        ),
        draft=SemanticAnswerDraftProposal(
            units=(
                SemanticAnswerDraftUnit(
                    text=answer_text,
                    claim_aliases=("C1",),
                    requirement_aliases=("R1",),
                    unit_kind="direct_answer",
                ),
            )
        ),
        factual_review=SemanticFactualReviewProposal(
            accepted=True,
            reasons=("The answer unit is supported.",),
            unit_reviews=(
                SemanticUnitFactualReview(
                    unit_index=0,
                    decision="supported",
                    claim_aliases=("C1",),
                    reasons=("C1 and E2 support the answer unit.",),
                ),
            ),
        ),
        usefulness_review=SemanticUsefulnessReviewProposal(
            action="accept",
            reasons=("The answer directly addresses the question.",),
        ),
        assurance_bindings=(
            AnswerSemanticAssuranceBinding(
                unit_index=0,
                answer_text=answer_text,
                answer_text_digest=text_digest(answer_text),
                claim_aliases=("C1",),
                evidence_aliases=("E2",),
                factual_review_accepted=True,
                factual_review_decision="supported",
                evidence_pack_digest=pack_digest,
                factual_review_invocation_digest=factual_invocation_digest,
                semantic_profile_id="semantic-preserved-test.v1",
            ),
        ),
        audit_passed=True,
        invocation_digests=(
            "sha256:" + "5" * 64,
            factual_invocation_digest,
        ),
        release_checkpoint_digest="sha256:" + "6" * 64,
    )


def _runner(
    *,
    answer_calls: list[str],
    sufficiency_calls: list[str],
) -> DeterministicRequestRunner:
    identity = ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub",
        locality=SemanticLocality.in_process_test,
        client_name="stub",
        client_revision="1",
        client_digest="sha256:" + "7" * 64,
    )
    runtime = SemanticRuntime(
        semantic_profile_id="semantic-preserved-test.v1",
        provider=StubSemanticProvider(identity=identity, responses=()),
        registrations=semantic_task_registrations(CODEX_SEMANTIC_PROFILE_V2),
        budget=CODEX_SEMANTIC_PROFILE_V2.budget,
    )
    answer_slice = SemanticAnswerSlice(runtime)

    def unexpected_answer_call(**kwargs: object) -> SemanticVerticalAnswer:
        del kwargs
        answer_calls.append("answer")
        raise AssertionError("preserved answer canonicalization composed another answer")

    answer_slice.answer = unexpected_answer_call  # type: ignore[method-assign]
    return DeterministicRequestRunner(
        providers=(_TwoLeafProvider(),),
        reader_variant=ReaderVariant.requirement_plan,
        semantic_sufficiency_assessor=(_UnexpectedSemanticSufficiencyAssessor(sufficiency_calls)),
        semantic_answer_slice=answer_slice,
    )


def _canonicalize(
    *,
    request: RunnerRequest,
    mapping: Mapping[str, str],
    answer_calls: list[str],
    sufficiency_calls: list[str],
) -> DeterministicRunResult:
    return _runner(
        answer_calls=answer_calls,
        sufficiency_calls=sufficiency_calls,
    ).run_preserved_semantic_answer(
        request,
        semantic_answer=_answer(request),
        semantic_evidence_id_by_alias=mapping,
    )


def test_preserved_answer_skips_composition_and_keeps_only_used_canonical_evidence() -> None:
    request = _request()
    answer_calls: list[str] = []
    sufficiency_calls: list[str] = []

    result = _canonicalize(
        request=request,
        mapping={"E1": "source-leaf:1", "E2": "source-leaf:2"},
        answer_calls=answer_calls,
        sufficiency_calls=sufficiency_calls,
    )

    assert answer_calls == []
    assert sufficiency_calls == []
    assert result.terminal_outcome.kind == TerminalOutcomeKind.completed
    assert result.terminal_outcome.evidence_ids == ["source-leaf:2"]
    assert result.canonical_run is not None
    assert result.canonical_run.evidence.source_evidence_ids == ["source-leaf:2"]
    assert result.semantic_evidence_id_by_alias == {"E2": "source-leaf:2"}


def test_completed_preserved_answer_keeps_a_qualified_disposition_for_a_source_limitation(
) -> None:
    request = _request()
    answer_calls: list[str] = []
    sufficiency_calls: list[str] = []
    answer = _answer(request)
    answer = answer.model_copy(
        update={
            "evidence_pack": answer.evidence_pack.model_copy(
                update={"answer_disposition": AnswerDisposition.qualified_answer}
            ),
            "claims": answer.claims.model_copy(
                update={
                    "claims": (
                        answer.claims.claims[0].model_copy(
                            update={"evidence_aliases": ("E1", "E2")}
                        ),
                    )
                }
            ),
            "assurance_bindings": (
                answer.assurance_bindings[0].model_copy(
                    update={"evidence_aliases": ("E1", "E2")}
                ),
            ),
            "evidence_limitations": (
                "One internal source reference could not be followed safely.",
            ),
        }
    )

    result = _runner(
        answer_calls=answer_calls,
        sufficiency_calls=sufficiency_calls,
    ).run_preserved_semantic_answer(
        request,
        semantic_answer=answer,
        semantic_evidence_id_by_alias={
            "E1": "source-leaf:2",
            "E2": "source-leaf:2",
        },
    )

    assert answer_calls == []
    assert sufficiency_calls == []
    assert result.terminal_outcome.kind == TerminalOutcomeKind.completed
    assert result.terminal_outcome.answer_text == answer.answer_text
    assert result.semantic_answer == answer
    sufficiency = result.provider_diagnostics["sufficiency_decision"]
    assert sufficiency["status"] == SufficiencyStatus.sufficient.value
    assert sufficiency["answerability_issue"] == "none"
    assert sufficiency["weak_requirement_ids"] == []

    bundle = admit_verified_answer(
        result=result,
        title="Preserved answer with one projected citation",
        tenant_scope="public",
        access_scope=("public",),
        verified_at="2026-08-28T10:00:00Z",
        expires_at="2027-08-28T10:00:00Z",
        retention_policy=WikiRetentionPolicy(),
        answer_shape="source-grounded answer",
    )

    assert bundle.decision.status == WikiAdmissionStatus.accepted
    assert bundle.revision is not None
    assert bundle.revision.answer_unit_bindings[0].evidence_ids == ["source-leaf:2"]


def test_final_audited_answer_can_close_a_provisional_hierarchical_requirement_gap() -> None:
    request = _request()
    answer_calls: list[str] = []
    sufficiency_calls: list[str] = []
    answer = _answer(request)
    answer = answer.model_copy(
        update={
            "evidence_pack": answer.evidence_pack.model_copy(
                update={
                    "answer_disposition": AnswerDisposition.qualified_answer,
                    "unresolved_requirement_aliases": ("R1",),
                    "requirement_coverage": (
                        SemanticAnswerRequirementCoverage(
                            requirement_alias="R1",
                            state="missing_unrecoverable",
                            gap_description=(
                                "No single source scope could complete the combined requirement."
                            ),
                        ),
                    ),
                }
            ),
            "usefulness_review": SemanticUsefulnessReviewProposal(
                action="accept",
                requirement_findings=(
                    SemanticUsefulnessRequirementFinding(
                        requirement_alias="R1",
                        decision="fulfilled",
                        used_claim_aliases=("C1",),
                        reasons=(
                            "The factually supported answer unit fulfils the requirement.",
                        ),
                    ),
                ),
                reasons=("The final answer closes the reviewed requirement.",),
            ),
        }
    )

    result = _runner(
        answer_calls=answer_calls,
        sufficiency_calls=sufficiency_calls,
    ).run_preserved_semantic_answer(
        request,
        semantic_answer=answer,
        semantic_evidence_id_by_alias={
            "E1": "source-leaf:1",
            "E2": "source-leaf:2",
        },
    )

    assert result.terminal_outcome.kind == TerminalOutcomeKind.completed
    sufficiency = result.provider_diagnostics["sufficiency_decision"]
    assert sufficiency["status"] == SufficiencyStatus.sufficient.value
    assert sufficiency["missing_requirement_ids"] == []
    assert sufficiency["weak_requirement_ids"] == []
    finding = sufficiency["requirement_findings"][0]
    assert finding["state"] == "covered"
    assert finding["evidence_ids"] == ["source-leaf:2"]
    assert finding["support_summary"] == (
        "The final factually supported answer and usefulness review closed this "
        "provisional requirement gap."
    )
    assert finding["gap_description"] == ""


def test_provisional_hierarchical_gap_stays_unresolved_without_final_review_closure() -> None:
    request = _request()
    answer_calls: list[str] = []
    sufficiency_calls: list[str] = []
    answer = _answer(request)
    answer = answer.model_copy(
        update={
            "evidence_pack": answer.evidence_pack.model_copy(
                update={
                    "answer_disposition": AnswerDisposition.qualified_answer,
                    "unresolved_requirement_aliases": ("R1",),
                    "requirement_coverage": (
                        SemanticAnswerRequirementCoverage(
                            requirement_alias="R1",
                            state="missing_unrecoverable",
                            gap_description="The requirement remains unsupported.",
                        ),
                    ),
                }
            )
        }
    )

    result = _runner(
        answer_calls=answer_calls,
        sufficiency_calls=sufficiency_calls,
    ).run_preserved_semantic_answer(
        request,
        semantic_answer=answer,
        semantic_evidence_id_by_alias={
            "E1": "source-leaf:1",
            "E2": "source-leaf:2",
        },
    )

    assert result.terminal_outcome.kind == TerminalOutcomeKind.insufficient_evidence
    assert result.terminal_outcome.diagnostics["cause"] == "semantic_answer_rejected"


@pytest.mark.parametrize(
    "mapping",
    [
        {"E2": "source-leaf:2"},
        {"E1": "source-leaf:1", "E2": "source-leaf:not-admitted"},
    ],
)
def test_preserved_answer_rejects_open_alias_or_evidence_mappings(
    mapping: Mapping[str, str],
) -> None:
    request = _request()
    answer_calls: list[str] = []
    sufficiency_calls: list[str] = []

    result = _canonicalize(
        request=request,
        mapping=mapping,
        answer_calls=answer_calls,
        sufficiency_calls=sufficiency_calls,
    )

    assert answer_calls == []
    assert sufficiency_calls == []
    assert result.terminal_outcome.kind == TerminalOutcomeKind.insufficient_evidence
    assert result.terminal_outcome.diagnostics["cause"] == "semantic_answer_rejected"
    assert result.semantic_answer is None


def test_preserved_answer_still_fails_closed_at_disclosure() -> None:
    request = _request(disclosure_policy=DisclosurePolicy(canary_tokens=("preserved",)))
    answer_calls: list[str] = []
    sufficiency_calls: list[str] = []

    result = _canonicalize(
        request=request,
        mapping={"E1": "source-leaf:1", "E2": "source-leaf:2"},
        answer_calls=answer_calls,
        sufficiency_calls=sufficiency_calls,
    )

    assert answer_calls == []
    assert sufficiency_calls == []
    assert result.terminal_outcome.kind == TerminalOutcomeKind.security_blocked
    assert result.terminal_outcome.answer_text is None
    assert result.semantic_disclosure is not None
    assert result.semantic_disclosure.status.value == "blocked"
