"""Exact named profiles for local learned retrieval candidates."""

from __future__ import annotations

from dataclasses import dataclass

from super_rag.retrieval.learned_retrieval_contracts import (
    DenseIndexMatrixProfile,
    DenseIndexProfile,
    EmbeddingMatrixDType,
    EmbeddingModelProfile,
    EmbeddingNormalization,
    EmbeddingProjectionProfile,
    EmbeddingProviderKind,
    EmbeddingRepresentationKind,
)
from super_rag.retrieval.local_reranker import LocalRerankerModelProfile

QWEN3_EMBEDDING_8B_Q8_MANIFEST = (
    "sha256:9704fd987c12aa746934ea9f99dc85527c83c6e4b98b3a10b94689332ee866bb"
)
QWEN3_EMBEDDING_8B_FP16_MANIFEST = (
    "sha256:aa924958585e7b0268debccaf7138cd7e2475de0b2cc2e01c09cc347963ea203"
)
QWEN3_EMBEDDING_4B_Q8_MANIFEST = (
    "sha256:357d756ba8e5a3f26040d5e61c78f889c9f81f75b1d8b087855daa4432a5d9d3"
)
QWEN3_8B_Q8_MANIFEST = QWEN3_EMBEDDING_8B_Q8_MANIFEST
QWEN3_RERANKER_4B_MANIFEST = (
    "sha256:4f9a848f5640246105b669f96c4172c1f5019949692a1d5c049aea1f7e61f83b"
)
QWEN3_RERANKER_4B_REVISION = "22e683669bc0f0bd69640a1354a6d0aebcfeede5"

QWEN3_RERANKER_4B_MODEL = LocalRerankerModelProfile(
    profile_id="ragi-qwen3-reranker-4b-bf16.v1",
    provider_id="ragi-local-qwen-reranker.v1",
    endpoint="http://127.0.0.1:8878",
    model_id="Qwen/Qwen3-Reranker-4B",
    model_revision=QWEN3_RERANKER_4B_REVISION,
    model_manifest_digest=QWEN3_RERANKER_4B_MANIFEST,
    scoring_contract_id="qwen3-reranker-yes-no-logit.v1",
    maximum_batch_size=20,
    maximum_total_characters=200_000,
    timeout_seconds=180,
)


# Exact official clean artifact already qualified by local_retrieval_reranker.
# Retain the historical artifact as a separate selectable identity.
QWEN3_RERANKER_4B_CLEAN_MODEL = QWEN3_RERANKER_4B_MODEL.model_copy(
    update={
        "profile_id": "ragi-qwen3-reranker-4b-clean-bf16.v1",
        "model_manifest_digest": "sha256:e68e5c3e42514cdbba92cbe66ce1394d228e57bdbfebe7ac410ba0cd1737d4a5",
    }
)

# The admitted local sidecar accepts reranker batches up to 32 candidates. Keep
# this capacity as a separate model identity so existing profiles retain their
# authenticated model-profile digest and batch bound.
QWEN3_RERANKER_4B_CLEAN_BATCH32_MODEL = QWEN3_RERANKER_4B_CLEAN_MODEL.model_copy(
    update={
        "profile_id": "ragi-qwen3-reranker-4b-clean-bf16-batch32.v1",
        "maximum_batch_size": 32,
    }
)


@dataclass(frozen=True, slots=True)
class LearnedIndexProfileBundle:
    model: EmbeddingModelProfile
    projection: EmbeddingProjectionProfile
    matrix: DenseIndexMatrixProfile
    index: DenseIndexProfile


QWEN3_8B_Q8_MODEL = EmbeddingModelProfile(
    profile_id="ragi-qwen3-embedding-8b-q8-4096.v1",
    provider=EmbeddingProviderKind.ollama,
    endpoint="http://127.0.0.1:11434",
    endpoint_policy="plain_http_loopback_no_proxy_no_redirect",
    admitted_provider_runtime_version="0.32.15",
    install_name="qwen3-embedding:8b-q8_0",
    model_manifest_digest=QWEN3_EMBEDDING_8B_Q8_MANIFEST,
    quantization="Q8_0",
    licence_id="Apache-2.0",
    trained_dimensions=4_096,
    output_dimensions=4_096,
    maximum_context_tokens=32_768,
    normalization=EmbeddingNormalization.l2,
    query_instruction="Instruct: Retrieve passages that answer the user's question.\nQuery:",
    passage_instruction="",
    batch_size=8,
    maximum_input_characters=131_072,
    maximum_input_tokens=32_768,
    timeout_seconds=180,
    maximum_provider_concurrency=1,
    model_residency_policy="bounded_keep_alive",
    keep_alive_seconds=300,
    truncate=False,
)

QWEN3_8B_FP16_MODEL = QWEN3_8B_Q8_MODEL.model_copy(
    update={
        "profile_id": "ragi-qwen3-embedding-8b-fp16-4096.v1",
        "install_name": "qwen3-embedding:8b-fp16",
        "model_manifest_digest": QWEN3_EMBEDDING_8B_FP16_MANIFEST,
        "quantization": "F16",
        "batch_size": 4,
    }
)

QWEN3_4B_Q8_MODEL = QWEN3_8B_Q8_MODEL.model_copy(
    update={
        "profile_id": "ragi-qwen3-embedding-4b-q8-2560.v1",
        "admitted_provider_runtime_version": "0.33.1",
        "install_name": "qwen3-embedding:4b-q8_0",
        "model_manifest_digest": QWEN3_EMBEDDING_4B_Q8_MANIFEST,
        "trained_dimensions": 2_560,
        "output_dimensions": 2_560,
    }
)

PARAGRAPH_CHILD_PROJECTION = EmbeddingProjectionProfile(
    profile_id="ragi-paragraph-child-title-heading-embedding.v1",
    representation_kinds=(EmbeddingRepresentationKind.paragraph_child,),
    include_document_title=True,
    include_heading_path=True,
    include_routing_context=False,
    table_format="markdown_with_caption_and_footnotes",
    field_separator="\n\n",
    maximum_projected_characters=16_384,
)

PARAGRAPH_PARENT_PROJECTION = PARAGRAPH_CHILD_PROJECTION.model_copy(
    update={
        "profile_id": "ragi-paragraph-parent-title-heading-embedding.v1",
        "representation_kinds": (EmbeddingRepresentationKind.paragraph_parent,),
        "maximum_projected_characters": 32_768,
    }
)

CHILD_AND_PARENT_PROJECTION = PARAGRAPH_CHILD_PROJECTION.model_copy(
    update={
        "profile_id": "ragi-child-parent-title-heading-embedding.v1",
        "representation_kinds": (EmbeddingRepresentationKind.child_and_parent,),
        "maximum_projected_characters": 32_768,
    }
)

DOCUMENT_ROUTING_PROJECTION = EmbeddingProjectionProfile(
    profile_id="ragi-document-routing-extractive-embedding.v1",
    representation_kinds=(EmbeddingRepresentationKind.document_routing,),
    include_document_title=False,
    include_heading_path=False,
    include_routing_context=False,
    table_format="plain_text_with_caption_and_footnotes",
    field_separator="\n\n",
    maximum_projected_characters=16_384,
)

QWEN3_8B_FLOAT32_MATRIX = DenseIndexMatrixProfile(
    profile_id="ragi-qwen3-8b-4096-float32-matrix.v1",
    dtype=EmbeddingMatrixDType.float32_le,
    dimensions=4_096,
    normalization=EmbeddingNormalization.l2,
    norm_tolerance=1e-3,
    near_tie_tolerance=1e-7,
    maximum_rows=2_000_000,
    maximum_matrix_bytes=2_000_000 * 4_096 * 4,
    private_file_mode=0o600,
    maximum_cache_generations=4,
)

QWEN3_4B_FLOAT32_MATRIX = QWEN3_8B_FLOAT32_MATRIX.model_copy(
    update={
        "profile_id": "ragi-qwen3-4b-2560-float32-matrix.v1",
        "dimensions": 2_560,
        "maximum_matrix_bytes": 2_000_000 * 2_560 * 4,
    }
)

QWEN3_8B_CHILD_INDEX = DenseIndexProfile(
    profile_id="ragi-qwen3-8b-q8-paragraph-child-index.v1",
    model_profile_digest=QWEN3_8B_Q8_MODEL.digest,
    projection_profile_digest=PARAGRAPH_CHILD_PROJECTION.digest,
    matrix_profile_digest=QWEN3_8B_FLOAT32_MATRIX.digest,
    build_batch_size=8,
    maximum_build_seconds=604_800,
)

QWEN3_8B_Q8_CHILD_BUNDLE = LearnedIndexProfileBundle(
    model=QWEN3_8B_Q8_MODEL,
    projection=PARAGRAPH_CHILD_PROJECTION,
    matrix=QWEN3_8B_FLOAT32_MATRIX,
    index=QWEN3_8B_CHILD_INDEX,
)


def _bundle(
    *,
    model: EmbeddingModelProfile,
    projection: EmbeddingProjectionProfile,
    matrix: DenseIndexMatrixProfile,
    profile_id: str,
) -> LearnedIndexProfileBundle:
    index = DenseIndexProfile(
        profile_id=profile_id,
        model_profile_digest=model.digest,
        projection_profile_digest=projection.digest,
        matrix_profile_digest=matrix.digest,
        build_batch_size=model.batch_size,
        maximum_build_seconds=604_800,
    )
    return LearnedIndexProfileBundle(
        model=model,
        projection=projection,
        matrix=matrix,
        index=index,
    )


# Keep this bundle out of _BUNDLES so profile lookup cannot enable document routing.
QWEN3_8B_Q8_DOCUMENT_ROUTING_BUNDLE = _bundle(
    model=QWEN3_8B_Q8_MODEL,
    projection=DOCUMENT_ROUTING_PROJECTION,
    matrix=QWEN3_8B_FLOAT32_MATRIX,
    profile_id="ragi-qwen3-8b-q8-document-routing-index.v1",
)


QWEN3_8B_Q8_PARENT_BUNDLE = _bundle(
    model=QWEN3_8B_Q8_MODEL,
    projection=PARAGRAPH_PARENT_PROJECTION,
    matrix=QWEN3_8B_FLOAT32_MATRIX,
    profile_id="ragi-qwen3-8b-q8-paragraph-parent-index.v1",
)
QWEN3_8B_Q8_MULTI_BUNDLE = _bundle(
    model=QWEN3_8B_Q8_MODEL,
    projection=CHILD_AND_PARENT_PROJECTION,
    matrix=QWEN3_8B_FLOAT32_MATRIX,
    profile_id="ragi-qwen3-8b-q8-child-parent-index.v1",
)
QWEN3_8B_FP16_CHILD_BUNDLE = _bundle(
    model=QWEN3_8B_FP16_MODEL,
    projection=PARAGRAPH_CHILD_PROJECTION,
    matrix=QWEN3_8B_FLOAT32_MATRIX,
    profile_id="ragi-qwen3-8b-fp16-paragraph-child-index.v1",
)
QWEN3_8B_FP16_PARENT_BUNDLE = _bundle(
    model=QWEN3_8B_FP16_MODEL,
    projection=PARAGRAPH_PARENT_PROJECTION,
    matrix=QWEN3_8B_FLOAT32_MATRIX,
    profile_id="ragi-qwen3-8b-fp16-paragraph-parent-index.v1",
)
QWEN3_8B_FP16_MULTI_BUNDLE = _bundle(
    model=QWEN3_8B_FP16_MODEL,
    projection=CHILD_AND_PARENT_PROJECTION,
    matrix=QWEN3_8B_FLOAT32_MATRIX,
    profile_id="ragi-qwen3-8b-fp16-child-parent-index.v1",
)
QWEN3_4B_Q8_CHILD_BUNDLE = _bundle(
    model=QWEN3_4B_Q8_MODEL,
    projection=PARAGRAPH_CHILD_PROJECTION,
    matrix=QWEN3_4B_FLOAT32_MATRIX,
    profile_id="ragi-qwen3-4b-q8-paragraph-child-index.v1",
)
QWEN3_4B_Q8_PARENT_BUNDLE = _bundle(
    model=QWEN3_4B_Q8_MODEL,
    projection=PARAGRAPH_PARENT_PROJECTION,
    matrix=QWEN3_4B_FLOAT32_MATRIX,
    profile_id="ragi-qwen3-4b-q8-paragraph-parent-index.v1",
)
QWEN3_4B_Q8_MULTI_BUNDLE = _bundle(
    model=QWEN3_4B_Q8_MODEL,
    projection=CHILD_AND_PARENT_PROJECTION,
    matrix=QWEN3_4B_FLOAT32_MATRIX,
    profile_id="ragi-qwen3-4b-q8-child-parent-index.v1",
)

_BUNDLES = {
    item.index.profile_id: item
    for item in (
        QWEN3_8B_Q8_CHILD_BUNDLE,
        QWEN3_8B_Q8_PARENT_BUNDLE,
        QWEN3_8B_Q8_MULTI_BUNDLE,
        QWEN3_8B_FP16_CHILD_BUNDLE,
        QWEN3_8B_FP16_PARENT_BUNDLE,
        QWEN3_8B_FP16_MULTI_BUNDLE,
        QWEN3_4B_Q8_CHILD_BUNDLE,
        QWEN3_4B_Q8_PARENT_BUNDLE,
        QWEN3_4B_Q8_MULTI_BUNDLE,
    )
}


def learned_index_profile_bundle_by_id(profile_id: str) -> LearnedIndexProfileBundle:
    if profile_id not in _BUNDLES:
        raise ValueError(f"unknown learned index profile: {profile_id}")
    return _BUNDLES[profile_id]


__all__ = [
    "CHILD_AND_PARENT_PROJECTION",
    "DOCUMENT_ROUTING_PROJECTION",
    "PARAGRAPH_CHILD_PROJECTION",
    "PARAGRAPH_PARENT_PROJECTION",
    "QWEN3_4B_Q8_CHILD_BUNDLE",
    "QWEN3_4B_Q8_MODEL",
    "QWEN3_4B_Q8_MULTI_BUNDLE",
    "QWEN3_4B_Q8_PARENT_BUNDLE",
    "QWEN3_8B_CHILD_INDEX",
    "QWEN3_8B_FLOAT32_MATRIX",
    "QWEN3_8B_FP16_CHILD_BUNDLE",
    "QWEN3_8B_FP16_MODEL",
    "QWEN3_8B_FP16_MULTI_BUNDLE",
    "QWEN3_8B_FP16_PARENT_BUNDLE",
    "QWEN3_8B_Q8_CHILD_BUNDLE",
    "QWEN3_8B_Q8_DOCUMENT_ROUTING_BUNDLE",
    "QWEN3_8B_Q8_MANIFEST",
    "QWEN3_8B_Q8_MODEL",
    "QWEN3_8B_Q8_MULTI_BUNDLE",
    "QWEN3_8B_Q8_PARENT_BUNDLE",
    "QWEN3_RERANKER_4B_CLEAN_MODEL",
    "QWEN3_RERANKER_4B_MANIFEST",
    "QWEN3_RERANKER_4B_MODEL",
    "QWEN3_RERANKER_4B_REVISION",
    "LearnedIndexProfileBundle",
    "learned_index_profile_bundle_by_id",
]
