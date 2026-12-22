"""Admit only closed, relevant referenced-figure readings as typed visual evidence."""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import (
    CanonicalRequest,
    EvidenceSet,
    ReferencedFigureCaptionDiscoveryOriginBindingV2,
    ReferencedFigureObservation,
    ReferencedFigureObservationEvidence,
    ReferencedFigureObservationEvidenceV2,
    ReferencedFigureObservationOriginBinding,
    ReferencedFigureObservationSourceBinding,
    ReferencedFigureObservationSourceBindingV2,
    referenced_figure_observation_evidence_id,
    referenced_figure_observation_evidence_v2_id,
)
from super_rag.retrieval.referenced_figure_dispatch import (
    ReferencedFigureDispatchBatch,
    ReferencedFigureDispatchBatchStatus,
    ReferencedFigureDispatchBatchV3,
    ReferencedFigureDispatchRead,
    ReferencedFigureDispatchReadStatus,
    ReferencedFigureDispatchReadV2,
)
from super_rag.retrieval.referenced_figure_reading import (
    ReferencedFigureQuestionRelevance,
    ReferencedFigureReadability,
    ReferencedFigureReadingUncertainty,
)

_SHA256_PATTERN = r"^sha256:[0-9a-f]{64}$"


class ReferencedFigureReadAdmissionDecision(StrEnum):
    admitted = "admitted"
    failed = "failed"
    unrelated = "unrelated"
    uncertain = "uncertain"
    unreadable = "unreadable"


class ReferencedFigureReadAdmission(BaseModel):
    """Per-read adapter decision and the figure evidence IDs it admitted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    read_ordinal: int = Field(ge=1, le=3)
    decision: ReferencedFigureReadAdmissionDecision
    evidence_ids: tuple[str, ...] = Field(max_length=100)
    limitation_code: str | None = Field(default=None, min_length=1, max_length=100)

    @model_validator(mode="after")
    def _decision_matches_admitted_ids(self) -> ReferencedFigureReadAdmission:
        if self.decision == ReferencedFigureReadAdmissionDecision.admitted:
            if not self.evidence_ids or self.limitation_code is not None:
                raise ValueError("admitted figure read requires evidence IDs and no limitation")
        elif self.evidence_ids:
            raise ValueError("non-admitted figure read cannot contain evidence IDs")
        elif self.limitation_code is None:
            raise ValueError("non-admitted figure read requires a limitation code")
        return self


class ReferencedFigureObservationAdapterResult(BaseModel):
    """Typed observations plus explicit per-read admission metadata for the runner."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1, max_length=200)
    generation_id: str = Field(min_length=1, max_length=500)
    batch_status: ReferencedFigureDispatchBatchStatus
    batch_limitation_code: str | None = Field(default=None, min_length=1, max_length=100)
    evidence: tuple[ReferencedFigureObservation, ...] = Field(max_length=300)
    read_admissions: tuple[ReferencedFigureReadAdmission, ...] = Field(max_length=3)

    @property
    def evidence_ids(self) -> list[str]:
        return [item.evidence_id for item in self.evidence]

    @property
    def origin_source_leaf_ids(self) -> list[str]:
        return list(
            dict.fromkeys(
                source_leaf_id
                for item in self.evidence
                for source_leaf_id in item.origin_source_leaf_ids
            )
        )


def adapt_referenced_figure_dispatch(
    batch: ReferencedFigureDispatchBatch,
    *,
    request: CanonicalRequest,
    current_evidence: EvidenceSet,
    authorized_document_raw_digests: Mapping[str, str],
) -> ReferencedFigureObservationAdapterResult:
    """Convert successful relevant P3.2 readings without creating native PDF text."""

    if isinstance(batch, ReferencedFigureDispatchBatchV3):
        batch = ReferencedFigureDispatchBatchV3.model_validate(batch.model_dump(mode="json"))
    if batch.request_id != request.request_id:
        raise ValueError("referenced figure dispatch belongs to another request")
    if batch.active_generation_id != request.generation.generation_id:
        raise ValueError("referenced figure dispatch belongs to another generation")
    if (
        current_evidence.request_id != request.request_id
        or current_evidence.generation != request.generation
    ):
        raise ValueError("source evidence set differs from the canonical request")

    canonical_evidence: list[ReferencedFigureObservation] = []
    read_admissions: list[ReferencedFigureReadAdmission] = []
    for read in batch.reads:
        source_bindings = _validate_read_source_bindings(
            read,
            expected_generation_id=request.generation.generation_id,
            authorized_document_raw_digests=authorized_document_raw_digests,
        )
        if read.status != ReferencedFigureDispatchReadStatus.success:
            assert read.limitation_code is not None
            read_admissions.append(
                ReferencedFigureReadAdmission(
                    read_ordinal=read.ordinal,
                    decision=ReferencedFigureReadAdmissionDecision.failed,
                    evidence_ids=(),
                    limitation_code=read.limitation_code,
                )
            )
            continue

        response = read.response
        assert response is not None
        decision = _read_admission_decision(read)
        if decision is not ReferencedFigureReadAdmissionDecision.admitted:
            read_admissions.append(
                ReferencedFigureReadAdmission(
                    read_ordinal=read.ordinal,
                    decision=decision,
                    evidence_ids=(),
                    limitation_code=f"referenced_figure_{decision.value}",
                )
            )
            continue

        admitted_for_read: list[ReferencedFigureObservation] = []
        for observation in response.supported_observations:
            identity_fields = dict(
                request_id=request.request_id,
                generation_id=request.generation.generation_id,
                document_id=read.source_bindings[0].document_id,
                document_raw_digest=read.document_raw_digest,
                figure_element_id=read.figure_element_id,
                caption_element_id=read.caption_element_id,
                caption_content_digest=read.caption_content_digest,
                image_sha256=read.image_sha256,
                asset_id=read.asset_id,
                output_digest=_required_digest(read.output_digest, "output"),
                invocation_digest=_required_digest(read.invocation_digest, "invocation"),
                observation=observation,
                source_bindings=source_bindings,
            )
            if isinstance(read, ReferencedFigureDispatchReadV2):
                admitted_for_read.append(
                    ReferencedFigureObservationEvidenceV2(
                        evidence_id=referenced_figure_observation_evidence_v2_id(
                            **identity_fields  # type: ignore[arg-type]
                        ),
                        **identity_fields,  # type: ignore[arg-type]
                    )
                )
            else:
                admitted_for_read.append(
                    ReferencedFigureObservationEvidence(
                        evidence_id=referenced_figure_observation_evidence_id(
                            **identity_fields  # type: ignore[arg-type]
                        ),
                        **identity_fields,  # type: ignore[arg-type]
                    )
                )
        canonical_evidence.extend(admitted_for_read)
        read_admissions.append(
            ReferencedFigureReadAdmission(
                read_ordinal=read.ordinal,
                decision=ReferencedFigureReadAdmissionDecision.admitted,
                evidence_ids=tuple(item.evidence_id for item in admitted_for_read),
            )
        )

    evidence_ids = [item.evidence_id for item in canonical_evidence]
    if len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("referenced figure dispatch produced duplicate evidence identities")
    existing_ids = set(current_evidence.evidence_ids)
    if existing_ids.intersection(evidence_ids):
        raise ValueError("referenced figure evidence is already present in the evidence set")

    return ReferencedFigureObservationAdapterResult(
        request_id=request.request_id,
        generation_id=request.generation.generation_id,
        batch_status=batch.status,
        batch_limitation_code=batch.limitation_code,
        evidence=tuple(canonical_evidence),
        read_admissions=tuple(read_admissions),
    )


def _read_admission_decision(
    read: ReferencedFigureDispatchRead,
) -> ReferencedFigureReadAdmissionDecision:
    response = read.response
    assert response is not None
    if response.readability == ReferencedFigureReadability.unreadable:
        return ReferencedFigureReadAdmissionDecision.unreadable
    if response.question_relevance == ReferencedFigureQuestionRelevance.unrelated:
        return ReferencedFigureReadAdmissionDecision.unrelated
    if response.question_relevance == ReferencedFigureQuestionRelevance.uncertain:
        return ReferencedFigureReadAdmissionDecision.uncertain
    if (
        response.readability != ReferencedFigureReadability.readable
        or response.uncertainty != ReferencedFigureReadingUncertainty.none
    ):
        return ReferencedFigureReadAdmissionDecision.uncertain
    return ReferencedFigureReadAdmissionDecision.admitted


def _validate_read_source_bindings(
    read: ReferencedFigureDispatchRead,
    *,
    expected_generation_id: str,
    authorized_document_raw_digests: Mapping[str, str],
) -> list[ReferencedFigureObservationSourceBinding] | list[ReferencedFigureObservationSourceBindingV2]:
    if isinstance(read, ReferencedFigureDispatchReadV2):
        return _validate_read_source_bindings_v2(
            read,
            expected_generation_id=expected_generation_id,
            authorized_document_raw_digests=authorized_document_raw_digests,
        )
    canonical_bindings: list[ReferencedFigureObservationSourceBinding] = []
    for binding in read.source_bindings:
        if binding.generation_id != expected_generation_id:
            raise ValueError("referenced figure source binding belongs to another generation")
        expected_digest = authorized_document_raw_digests.get(binding.document_id)
        if expected_digest is None:
            raise ValueError("referenced figure source document has no authorized raw digest")
        if binding.document_raw_digest is None or binding.document_raw_digest != expected_digest:
            raise ValueError("referenced figure source binding raw digest differs")

        caption_leaf = binding.caption_source_leaf
        if (
            caption_leaf.generation_id != binding.generation_id
            or caption_leaf.document_id != binding.document_id
            or caption_leaf.leaf_id != binding.caption_leaf_id
            or caption_leaf.evidence_id != binding.caption_artifact_id
            or caption_leaf.content_digest != binding.caption_content_digest
            or binding.caption_element_id not in caption_leaf.element_ids
        ):
            raise ValueError("referenced figure caption binding differs from its retained source")
        for origin in binding.origins:
            for source_leaf in origin.source_leaves:
                if (
                    source_leaf.generation_id != binding.generation_id
                    or source_leaf.document_id != binding.document_id
                    or source_leaf.leaf_id not in origin.source_leaf_ids
                ):
                    raise ValueError(
                        "referenced figure origin leaf differs from its retained source"
                    )

        try:
            canonical_bindings.append(
                ReferencedFigureObservationSourceBinding.model_validate(
                    binding.model_dump(mode="json")
                )
            )
        except ValueError as exc:
            raise ValueError("referenced figure source binding is not canonical") from exc

    if not read.source_bindings:
        raise ValueError("referenced figure read has no authenticated source bindings")
    representative = read.source_bindings[0]
    if (
        read.document_raw_digest != representative.document_raw_digest
        or read.caption_element_id != representative.caption_element_id
        or read.caption_content_digest != representative.caption_content_digest
        or read.image_sha256 != representative.image_sha256
    ):
        raise ValueError("referenced figure read digests differ from its representative source")
    return canonical_bindings


def _validate_read_source_bindings_v2(
    read: ReferencedFigureDispatchReadV2,
    *,
    expected_generation_id: str,
    authorized_document_raw_digests: Mapping[str, str],
) -> list[ReferencedFigureObservationSourceBindingV2]:
    """Retain explicit and discovered provenance without inventing citation origins."""

    # Revalidate even typed objects at this handoff; model_copy can bypass validators.
    validated = ReferencedFigureDispatchReadV2.model_validate(read.model_dump(mode="json"))
    bindings: list[ReferencedFigureObservationSourceBindingV2] = []
    for source in validated.source_bindings:
        if source.generation_id != expected_generation_id:
            raise ValueError("referenced figure source binding belongs to another generation")
        if authorized_document_raw_digests.get(source.document_id) != source.document_raw_digest:
            raise ValueError("referenced figure source binding raw digest differs")
        bindings.append(
            ReferencedFigureObservationSourceBindingV2(
                candidate_id=source.candidate_id,
                generation_id=source.generation_id,
                document_id=source.document_id,
                document_raw_digest=source.document_raw_digest,
                printed_label=source.printed_label,
                normalized_label=source.normalized_label,
                caption_artifact_id=source.caption_artifact_id,
                caption_leaf_id=source.caption_leaf_id,
                caption_source_leaf=source.caption_source_leaf,
                caption_element_id=source.caption_element_id,
                caption_content_digest=source.caption_content_digest,
                explicit_origins=[
                    ReferencedFigureObservationOriginBinding.model_validate(
                        origin.model_dump(mode="json")
                    )
                    for origin in source.explicit_origins
                ],
                discovery_origins=[
                    ReferencedFigureCaptionDiscoveryOriginBindingV2(
                        **origin.model_dump(mode="json"),
                        caption_source_leaf=source.caption_source_leaf,
                    )
                    for origin in source.discovery_origins
                ],
                provenance=source.provenance,
                image_sha256=source.image_sha256,
                figure_element_id=source.figure_element_id,
                asset_id=source.asset_id,
            )
        )
    return bindings


def _required_digest(value: str | None, identity_name: str) -> str:
    if value is None:
        raise ValueError(f"successful referenced figure read has no {identity_name} digest")
    if re.fullmatch(_SHA256_PATTERN, value) is None:
        raise ValueError(f"successful referenced figure read has an invalid {identity_name} digest")
    return value


__all__ = [
    "ReferencedFigureObservationAdapterResult",
    "ReferencedFigureReadAdmission",
    "ReferencedFigureReadAdmissionDecision",
    "adapt_referenced_figure_dispatch",
]
