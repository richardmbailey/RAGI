"""Generation-pinned build and open factories for learned retrieval artifacts."""

from __future__ import annotations

import threading
from collections import defaultdict
from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path

from super_rag.ingestion.contracts import DocumentElement, DocumentIR, ElementType
from super_rag.library.contracts import CorpusSnapshot, StoredDocument
from super_rag.library.figure_captions import FigureCaption, read_captions
from super_rag.library.marker_associations import (
    ReviewedTableAssociation,
    load_reviewed_table_associations,
)
from super_rag.library.marker_references import marker_table_reference_representations
from super_rag.library.migration import _load_retained_document_ir
from super_rag.library.provider import (
    InternalReferenceRuntime,
    LearnedDenseRuntime,
    LearnedRerankerRuntime,
    LibraryRetrievalProfile,
)
from super_rag.library.store import DocumentLibraryStore
from super_rag.ragi.contracts import (
    IndexingOutcome,
    JobKind,
    JobRecord,
    PreparationProgressStage,
    PreparationProgressUnit,
    PreparationProgressUpdate,
)
from super_rag.retrieval.contracts import canonical_digest
from super_rag.retrieval.graphs import CorpusGraphEdge
from super_rag.retrieval.internal_reference_contracts import (
    DocumentInternalReferenceObservation,
    InternalReferenceArtifactManifest,
    ReferenceTargetAnchor,
    ReferenceTargetKind,
)
from super_rag.retrieval.internal_reference_store import (
    InternalReferenceArtifactStore,
    OpenInternalReferenceArtifact,
    ProjectedInternalReferenceBase,
    TableCaptionBindings,
    project_internal_reference_base,
    resolve_table_captions,
)
from super_rag.retrieval.learned_fusion_diagnostics import RetrievalFusionDiagnosticCollector
from super_rag.retrieval.learned_index_jobs import (
    LearnedIndexJobHandler,
    LearnedIndexJobResult,
    PreparationProgressCallback,
)
from super_rag.retrieval.learned_index_store import (
    DenseIndexBuildProgress,
    DenseIndexBuildStage,
    DenseIndexProgressCallback,
    PersistentLearnedDenseIndexStore,
    compile_embedding_projection_inputs,
)
from super_rag.retrieval.learned_profiles import (
    QWEN3_RERANKER_4B_CLEAN_BATCH32_MODEL,
    QWEN3_RERANKER_4B_CLEAN_MODEL,
    QWEN3_RERANKER_4B_MODEL,
    LearnedIndexProfileBundle,
    learned_index_profile_bundle_by_id,
)
from super_rag.retrieval.learned_retrieval_contracts import (
    DenseIndexBuildReceipt,
    EmbeddingProvider,
)
from super_rag.retrieval.local_index import IndexedLeaf
from super_rag.retrieval.local_reranker import LoopbackRerankerProvider
from super_rag.retrieval.ollama_embedding import OllamaEmbeddingProvider

PUBLIC_LEARNED_ACCESS_SCOPE = frozenset({"public"})
PUBLIC_LEARNED_ACCESS_DOMAIN_DIGEST = canonical_digest(
    {"tenant_scope": "public", "allowed_access_scope": ["public"]}
)
_V1_INTERNAL_REFERENCE_PROFILE_DIGEST = canonical_digest(
    {
        "profile_id": "ragi-internal-reference-structural-base.v1",
        "anchor_projection": "document-ir-structural-targets.v1",
        "native_relation_projection": "document-ir-native-relations.v1",
        "unsupported_native_kinds": ["bookmarks", "annotations"],
    }
)

_V2_INTERNAL_REFERENCE_PROFILE_DIGEST = canonical_digest({
    "previous_profile_digest": _V1_INTERNAL_REFERENCE_PROFILE_DIGEST,
    "anchor_projection": "document-page-order-and-table-layout.v2",
})
INTERNAL_REFERENCE_PROFILE_DIGEST = canonical_digest({
    "previous_profile_digest": _V2_INTERNAL_REFERENCE_PROFILE_DIGEST,
    "anchor_projection": "declared-and-layout-table-labels.v3",
})


def build_dense_index_for_active_snapshot(
    store: DocumentLibraryStore,
    *,
    profiles: LearnedIndexProfileBundle,
    provider: EmbeddingProvider,
    cancellation: threading.Event,
    progress: DenseIndexProgressCallback | None = None,
    read_only_passage_cache: Path | None = None,
) -> DenseIndexBuildReceipt:
    snapshot = store.active_snapshot()
    if snapshot is None:
        raise ValueError("learned index build requires an active corpus")
    bundles = store.load_paragraph_bundles(snapshot)
    inputs = compile_embedding_projection_inputs(
        snapshot=snapshot,
        paragraph_bundles=bundles,
        representation_kinds=profiles.projection.representation_kinds,
    )
    return PersistentLearnedDenseIndexStore(store.root, read_only_passage_cache=read_only_passage_cache).build(
        inputs=inputs,
        model_profile=profiles.model,
        projection_profile=profiles.projection,
        matrix_profile=profiles.matrix,
        index_profile=profiles.index,
        corpus_manifest_digest=snapshot.generation.manifest_digest,
        access_domain_digest=PUBLIC_LEARNED_ACCESS_DOMAIN_DIGEST,
        embedding_input_records_digest=canonical_digest(
            [item.model_dump(mode="json") for item in inputs]
        ),
        embedding_specification_record_digest=canonical_digest(
            {
                "model_profile_digest": profiles.model.digest,
                "projection_profile_digest": profiles.projection.digest,
                "matrix_profile_digest": profiles.matrix.digest,
                "index_profile_digest": profiles.index.digest,
            }
        ),
        provider=provider,
        cancellation=cancellation,
        progress=progress,
    )


def open_learned_dense_runtime(
    store: DocumentLibraryStore,
    *,
    retrieval_profile: LibraryRetrievalProfile,
    provider: EmbeddingProvider | None = None,
    cancellation: threading.Event | None = None,
    index_store: PersistentLearnedDenseIndexStore | None = None,
    diagnostic_collector: RetrievalFusionDiagnosticCollector | None = None,
) -> LearnedDenseRuntime:
    if retrieval_profile.learned_index_profile_id is None:
        raise ValueError("retrieval profile does not select a learned index")
    if retrieval_profile.learned_fusion_profile is None:
        raise ValueError("retrieval profile does not select learned fusion")
    snapshot = store.active_snapshot()
    if snapshot is None:
        raise ValueError("learned query requires an active corpus")
    profiles = learned_index_profile_bundle_by_id(retrieval_profile.learned_index_profile_id)
    opened = (index_store or PersistentLearnedDenseIndexStore(store.root)).open(
        generation_id=snapshot.generation.generation_id,
        index_profile=profiles.index,
        model_profile=profiles.model,
        projection_profile=profiles.projection,
        matrix_profile=profiles.matrix,
        corpus_manifest_digest=snapshot.generation.manifest_digest,
        access_domain_digest=PUBLIC_LEARNED_ACCESS_DOMAIN_DIGEST,
    )
    return LearnedDenseRuntime(
        index=opened,
        provider=provider or OllamaEmbeddingProvider(profiles.model),
        fusion_profile=retrieval_profile.learned_fusion_profile,
        required_access_scope=PUBLIC_LEARNED_ACCESS_SCOPE,
        cancellation=cancellation or threading.Event(),
        diagnostic_collector=diagnostic_collector,
    )


def open_learned_reranker_runtime(
    *, retrieval_profile: LibraryRetrievalProfile
) -> LearnedRerankerRuntime:
    profile = retrieval_profile.reranker_profile
    if profile is None:
        raise ValueError("retrieval profile does not select a reranker")
    admitted_models = tuple(
        candidate
        for candidate in (
            QWEN3_RERANKER_4B_MODEL,
            QWEN3_RERANKER_4B_CLEAN_MODEL,
            QWEN3_RERANKER_4B_CLEAN_BATCH32_MODEL,
        )
        if profile.provider_id == candidate.provider_id
        and profile.model_manifest_digest == candidate.model_manifest_digest
        and candidate.maximum_batch_size >= profile.input_depth
    )
    model = min(
        admitted_models,
        key=lambda candidate: (candidate.maximum_batch_size, candidate.profile_id),
        default=None,
    )
    if model is None:
        raise ValueError(
            "selected reranker profile has no admitted local model with sufficient batch capacity"
        )
    provider = LoopbackRerankerProvider(model)
    if not provider.readiness(timeout_seconds=5.0):
        raise ValueError("selected local reranker is not ready")
    return LearnedRerankerRuntime(
        provider=provider,
        model_profile=model,
        profile=profile,
        cancellation=threading.Event(),
    )


def _association_profile_digest(associations, base=INTERNAL_REFERENCE_PROFILE_DIGEST) -> str:
    if not associations:
        return base
    return canonical_digest(
        {
            "base_profile_digest": base,
            "reviewed_table_association_digests": sorted(item.digest for item in associations),
        }
    )


def effective_internal_reference_profile_digest(store: DocumentLibraryStore) -> str:
    return _association_profile_digest(load_reviewed_table_associations(store))


def build_internal_reference_base_for_active_snapshot(
    store: DocumentLibraryStore,
    *,
    progress: PreparationProgressCallback | None = None,
) -> InternalReferenceArtifactManifest:
    return _build_internal_reference_base(
        store,
        associations=load_reviewed_table_associations(store),
        progress=progress,
    )


def _build_internal_reference_base(
    store: DocumentLibraryStore,
    *,
    associations,
    progress: PreparationProgressCallback | None = None,
) -> InternalReferenceArtifactManifest:
    snapshot = store.active_snapshot()
    if snapshot is None:
        raise ValueError("internal reference build requires an active corpus")
    bundles = store.load_paragraph_bundles(snapshot)
    leaves_by_id = {item.leaf_id: item for item in snapshot.leaves}
    leaf_ids_by_document_element: dict[tuple[str, str], list[str]] = defaultdict(list)
    for leaf in snapshot.leaves:
        for element_id in leaf.element_ids:
            leaf_ids_by_document_element[(leaf.document_id, element_id)].append(leaf.leaf_id)
    representation_ids_by_document_element: dict[tuple[str, str], list[str]] = defaultdict(list)
    for bundle in bundles:
        for artifact in (*bundle.children, *bundle.parents):
            for leaf_id in artifact.reference.source_leaf_ids:
                leaf = leaves_by_id[leaf_id]
                for element_id in leaf.element_ids:
                    representation_ids_by_document_element[(leaf.document_id, element_id)].append(
                        artifact.reference.representation_id
                    )
    associated_members = {
        (item.document_id, element_id) for item in associations for element_id in item.element_ids
    }
    for bundle in bundles:
        for artifact in (*bundle.children, *bundle.parents):
            if any(
                (leaves_by_id[leaf_id].document_id, element_id) in associated_members
                for leaf_id in artifact.reference.source_leaf_ids
                for element_id in leaves_by_id[leaf_id].element_ids
            ):
                if set(artifact.reference.taint_access_scope) != {"public"}:
                    raise ValueError("reviewed table association crosses an access scope")
    anchors: list[ReferenceTargetAnchor] = []
    observations: list[DocumentInternalReferenceObservation] = []
    edges: list[CorpusGraphEdge] = []
    document_ir_digests: list[str] = []
    document_total = len(snapshot.documents)
    _report_preparation_progress(
        progress,
        PreparationProgressUpdate(
            stage=PreparationProgressStage.mapping_references,
            completed_units=0,
            total_units=document_total or None,
            unit=PreparationProgressUnit.documents,
        ),
    )
    for completed_documents, document in enumerate(snapshot.documents, start=1):
        document_ir = _load_retained_document_ir(store, document)
        caption_bindings = resolve_table_captions(document_ir)
        table_captions = caption_bindings.declared | caption_bindings.inferred
        source_orders = {
            element_id: min(
                leaves_by_id[leaf_id].source_order
                for leaf_id in leaf_ids_by_document_element[(document.document_id, element_id)]
            )
            for element_id in (element.element_id for element in document_ir.elements)
            if leaf_ids_by_document_element[(document.document_id, element_id)]
        }
        document_leaf_ids = dict.fromkeys(
            leaf_id
            for element in document_ir.elements
            for leaf_id in leaf_ids_by_document_element[(document.document_id, element.element_id)]
        )
        document_leaves = (leaves_by_id[leaf_id] for leaf_id in document_leaf_ids)
        table_representations = marker_table_reference_representations(
            document_leaves,
            caption_element_ids=frozenset(caption.element_id for caption in table_captions.values()),
            table_element_ids=frozenset(table_captions),
        )
        for artifact in table_representations.values():
            for leaf_id in artifact.reference.source_leaf_ids:
                for element_id in leaves_by_id[leaf_id].element_ids:
                    representation_ids_by_document_element[
                        (document.document_id, element_id)
                    ].append(artifact.reference.representation_id)

        document_ir_digest = canonical_digest(document_ir.model_dump(mode="json"))
        document_ir_digests.append(document_ir_digest)
        projection = project_internal_reference_base(
            document_ir=document_ir,
            generation_id=snapshot.generation.generation_id,
            source_leaf_ids_by_element={
                element.element_id: tuple(
                    dict.fromkeys(
                        leaf_ids_by_document_element[(document.document_id, element.element_id)]
                    )
                )
                for element in document_ir.elements
            },
            representation_ids_by_element={
                element.element_id: tuple(
                    dict.fromkeys(
                        representation_ids_by_document_element[
                            (document.document_id, element.element_id)
                        ]
                    )
                )
                for element in document_ir.elements
            },
            parser_component_id="authenticated-retained-document-ir.v1",
            parser_artifact_digest=document_ir_digest,
            source_order_by_element=source_orders,
            reviewed_table_groups=tuple(
                (association.digest, association.element_ids)
                for association in associations
                if association.document_id == document.document_id
            ),
        )
        anchors.extend(projection.anchors)
        observations.extend(projection.native_observations)
        edges.extend(projection.graph_edges)
        _report_preparation_progress(
            progress,
            PreparationProgressUpdate(
                stage=PreparationProgressStage.mapping_references,
                completed_units=completed_documents,
                total_units=document_total,
                unit=PreparationProgressUnit.documents,
            ),
        )
    structure_digest = _internal_reference_structure_digest(snapshot, associations, document_ir_digests)
    _report_preparation_progress(
        progress,
        PreparationProgressUpdate(
            stage=PreparationProgressStage.finalizing_reference_map,
            completed_units=0,
            total_units=1,
            unit=PreparationProgressUnit.steps,
        ),
    )
    manifest = InternalReferenceArtifactStore(store.root).build(
        generation_id=snapshot.generation.generation_id,
        corpus_manifest_digest=snapshot.generation.manifest_digest,
        structure_artifact_digest=structure_digest,
        profile_digest=_association_profile_digest(associations),
        access_domain_digest=PUBLIC_LEARNED_ACCESS_DOMAIN_DIGEST,
        anchors=tuple(anchors),
        native_observations=tuple(observations),
        graph_edges=tuple(edges),
    )
    _report_preparation_progress(
        progress,
        PreparationProgressUpdate(
            stage=PreparationProgressStage.finalizing_reference_map,
            completed_units=1,
            total_units=1,
            unit=PreparationProgressUnit.steps,
        ),
    )
    return manifest


def authenticated_internal_reference_structure_digest(
    store: DocumentLibraryStore,
) -> str:
    """Recompute the exact retained structure identity for the active snapshot."""

    snapshot = store.active_snapshot()
    if snapshot is None:
        raise ValueError("internal reference structure requires an active corpus")
    associations = load_reviewed_table_associations(store)
    document_ir_digests = [
        canonical_digest(_load_retained_document_ir(store, document).model_dump(mode="json"))
        for document in snapshot.documents
    ]
    return _internal_reference_structure_digest(snapshot, associations, document_ir_digests)


def _internal_reference_structure_digest(
    snapshot: CorpusSnapshot,
    associations: tuple[ReviewedTableAssociation, ...],
    document_ir_digests: list[str],
) -> str:
    return canonical_digest(
        {
            "paragraph_structure_digests": [
                item.structure_digest for item in snapshot.paragraph_artifacts
            ],
            "document_ir_digests": document_ir_digests,
            **(
                {"reviewed_table_association_digests": sorted(item.digest for item in associations)}
                if associations
                else {}
            ),
        }
    )


def _legacy_layout_table_anchors(
    document_ir: DocumentIR, generation_id: str, leaves: Iterable[IndexedLeaf],
) -> tuple[ReferenceTargetAnchor, ...]:
    """Rehydrate only unique, exact caption/body leaves from the pinned legacy document."""
    return _project_legacy_table_bindings(
        document_ir, generation_id, leaves, resolve_table_captions(document_ir).inferred,
    ).anchors


def _project_legacy_table_bindings(
    document_ir: DocumentIR,
    generation_id: str,
    leaves: Iterable[IndexedLeaf],
    captions: dict[str, DocumentElement],
) -> ProjectedInternalReferenceBase:
    if not captions:
        return ProjectedInternalReferenceBase((), (), ())
    caption_ids = frozenset(caption.element_id for caption in captions.values())
    members = {
        element.element_id: element for element in document_ir.elements
        if element.element_id in captions or element.element_id in caption_ids
    }
    sources = defaultdict(list)
    for leaf in leaves:
        if (leaf.document_id == document_ir.document_id and leaf.generation_id == generation_id
                and len(leaf.element_ids) == 1 and leaf.element_ids[0] in members):
            sources[leaf.element_ids[0]].append(leaf)
    unique = {
        identity: leaf for identity, items in sources.items() if len(items) == 1
        for leaf in items
        if leaf.text == (members[identity].text or "").strip()
        and leaf.page_index == members[identity].page_index
        and leaf.modality == members[identity].element_type.value
    }
    views = marker_table_reference_representations(
        unique.values(), table_element_ids=frozenset(captions), caption_element_ids=caption_ids,
    )
    projection = project_internal_reference_base(
        document_ir=document_ir, generation_id=generation_id,
        source_leaf_ids_by_element={key: (leaf.leaf_id,) for key, leaf in unique.items()},
        representation_ids_by_element={view.source_element_ids[0]: (key,) for key, view in views.items()},
        source_order_by_element={key: leaf.source_order for key, leaf in unique.items()},
        parser_component_id="authenticated-retained-document-ir.v1",
        parser_artifact_digest=canonical_digest(document_ir.model_dump(mode="json")),
    )
    anchors = tuple(
        anchor for anchor in projection.anchors
        if anchor.target_kind == ReferenceTargetKind.table and len(anchor.target_element_ids) == 2
        and anchor.target_element_ids[-1] in captions
    )
    anchor_ids = {anchor.anchor_id for anchor in anchors}
    return ProjectedInternalReferenceBase(
        anchors=anchors,
        native_observations=tuple(
            observation for observation in projection.native_observations
            if observation.selected_anchor_id in anchor_ids
        ),
        graph_edges=(),
    )


def _revise_legacy_table_bindings(
    store: DocumentLibraryStore,
    artifact: OpenInternalReferenceArtifact,
    document_bindings: list[tuple[StoredDocument, frozenset[str], TableCaptionBindings]],
    snapshot: CorpusSnapshot,
    associations: tuple[ReviewedTableAssociation, ...],
) -> tuple[tuple[ReferenceTargetAnchor, ...], tuple[DocumentInternalReferenceObservation, ...]] | None:
    """Validate old table membership and rehydrate missing explicit links in memory."""
    anchors_by_document = defaultdict(list)
    for anchor in artifact.anchors:
        anchors_by_document[anchor.document_id].append(anchor)
    reviewed_members: dict[str, set[str]] = defaultdict(set)
    for association in associations:
        reviewed_members[association.document_id].update(association.element_ids)
    native_pairs = {
        (item.document_id, item.native_target_identifier, item.mention.source_element_id)
        for item in artifact.native_observations
    }
    excluded_anchor_ids = set()
    additions: dict[str, ReferenceTargetAnchor] = {}
    new_observations: list[DocumentInternalReferenceObservation] = []
    leaves_by_document: dict[str, list[IndexedLeaf]] | None = None
    for document, table_ids, bindings in document_bindings:
        document_id = document.document_id
        captions = bindings.declared | bindings.inferred
        caption_ids = bindings.reserved_caption_ids | {caption.element_id for caption in captions.values()}
        retained_tables: set[str] = set()
        for anchor in anchors_by_document[document_id]:
            members = set(anchor.target_element_ids)
            if anchor.target_kind != ReferenceTargetKind.table:
                if (
                    len(members) == 1
                    and members.issubset(caption_ids)
                    and anchor.target_kind != ReferenceTargetKind.parser_target
                ):
                    excluded_anchor_ids.add(anchor.anchor_id)
                continue
            tables = members & table_ids
            expected = tables | {captions[table_id].element_id for table_id in tables if table_id in captions}
            if not tables or tables.intersection(bindings.rejected_table_ids) or members != expected:
                excluded_anchor_ids.add(anchor.anchor_id)
            else:
                retained_tables.update(tables)
        missing_declarations = {
            table_id: caption for table_id, caption in bindings.declared.items()
            if table_id not in reviewed_members[document_id]
            and (table_id not in retained_tables or (document_id, table_id, caption.element_id) not in native_pairs)
        }
        if not missing_declarations:
            continue
        if leaves_by_document is None:
            leaves_by_document = defaultdict(list)
            for leaf in snapshot.leaves:
                leaves_by_document[leaf.document_id].append(leaf)
        projected = _project_legacy_table_bindings(
            _load_retained_document_ir(store, document),
            snapshot.generation.generation_id,
            leaves_by_document[document_id],
            missing_declarations,
        )
        additions.update({anchor.anchor_id: anchor for anchor in projected.anchors})
        new_observations.extend(projected.native_observations)
    if not excluded_anchor_ids and not additions:
        return None
    anchors = {
        anchor.anchor_id: anchor for anchor in artifact.anchors if anchor.anchor_id not in excluded_anchor_ids
    }
    anchors.update(additions)
    observations = {
        item.observation_id: item for item in (*artifact.native_observations, *new_observations)
        if item.selected_anchor_id in anchors
    }
    return tuple(anchors.values()), tuple(observations.values())


def open_internal_reference_runtime(
    store: DocumentLibraryStore,
    *,
    retrieval_profile: LibraryRetrievalProfile,
    resolver_profile_digest: str,
) -> InternalReferenceRuntime:
    policy = retrieval_profile.reference_traversal_policy
    if policy is None:
        raise ValueError("retrieval profile does not select internal-reference traversal")
    snapshot = store.active_snapshot()
    if snapshot is None:
        raise ValueError("internal-reference query requires an active corpus")
    reference_store = InternalReferenceArtifactStore(store.root, initialize=False)
    associations = load_reviewed_table_associations(store)
    profile_digest = _association_profile_digest(associations)
    current = reference_store.manifest_path(snapshot.generation.generation_id, profile_digest)
    supplemental = None
    legacy_profile = None
    if not current.exists() and not current.is_symlink():
        for base_profile in (_V2_INTERNAL_REFERENCE_PROFILE_DIGEST, _V1_INTERNAL_REFERENCE_PROFILE_DIGEST):
            legacy_digest = _association_profile_digest(associations, base_profile)
            path = reference_store.manifest_path(snapshot.generation.generation_id, legacy_digest)
            if path.exists() or path.is_symlink():
                profile_digest = legacy_digest
                legacy_profile = base_profile
                break
    documents = {document.document_id: document for document in snapshot.documents}

    @lru_cache(maxsize=16)
    def figure_captions(document_id: str) -> tuple[FigureCaption, ...]:
        ir = _load_retained_document_ir(store, documents[document_id])
        return read_captions(ir, snapshot.leaves)

    if legacy_profile is not None:
        @lru_cache(maxsize=16)
        def supplemental(document_id: str) -> tuple[ReferenceTargetAnchor, ...]:
            ir = _load_retained_document_ir(store, documents[document_id])
            return _legacy_layout_table_anchors(ir, snapshot.generation.generation_id, snapshot.leaves)

    document_digests: list[str] = []
    document_bindings = []
    for document in snapshot.documents:
        ir = _load_retained_document_ir(store, document)
        document_digests.append(canonical_digest(ir.model_dump(mode="json")))
        if legacy_profile is not None:
            table_ids = frozenset(
                element.element_id for element in ir.elements if element.element_type == ElementType.table
            )
            if table_ids:
                document_bindings.append((document, table_ids, resolve_table_captions(ir)))
    artifact = reference_store.open(
        generation_id=snapshot.generation.generation_id,
        profile_digest=profile_digest,
        corpus_manifest_digest=snapshot.generation.manifest_digest,
        structure_artifact_digest=_internal_reference_structure_digest(snapshot, associations, document_digests),
        access_domain_digest=PUBLIC_LEARNED_ACCESS_DOMAIN_DIGEST,
    )
    revision = (
        _revise_legacy_table_bindings(store, artifact, document_bindings, snapshot, associations)
        if document_bindings else None
    )
    return InternalReferenceRuntime(
        artifact=artifact,
        policy=policy,
        supplemental_table_anchors=supplemental,
        figure_captions=figure_captions,
        # The persisted cache key authenticates the original base, so use no
        # persisted decisions for a revised view of the same artifact.
        store=reference_store if revision is None else None,
        resolver_profile_digest=resolver_profile_digest,
        revised_anchors=revision[0] if revision is not None else None,
        revised_native_observations=revision[1] if revision is not None else None,
    )


def learned_index_job_handlers(
    store: DocumentLibraryStore,
    *,
    retrieval_profile: LibraryRetrievalProfile,
    provider: EmbeddingProvider | None = None,
) -> Mapping[JobKind, LearnedIndexJobHandler]:
    if retrieval_profile.learned_index_profile_id is None:
        return {}
    profiles = learned_index_profile_bundle_by_id(retrieval_profile.learned_index_profile_id)
    active_provider = provider or OllamaEmbeddingProvider(profiles.model)

    def dense(
        job: JobRecord,
        cancellation: threading.Event,
        progress: PreparationProgressCallback,
    ) -> LearnedIndexJobResult:
        if job.component_profile_digest != profiles.index.digest:
            raise ValueError("dense-index job profile differs from the selected application")
        snapshot = store.active_snapshot()
        if snapshot is None or snapshot.generation.generation_id != job.generation_id:
            raise ValueError("dense-index job does not match the active generation")
        dense_store = PersistentLearnedDenseIndexStore(store.root)
        dense_status = dense_store.status(job.generation_id, profiles.index.digest)
        if dense_status.state.value == "deactivated":
            dense_store.activate(
                generation_id=job.generation_id,
                index_profile=profiles.index,
                model_profile=profiles.model,
                projection_profile=profiles.projection,
                matrix_profile=profiles.matrix,
                corpus_manifest_digest=snapshot.generation.manifest_digest,
                access_domain_digest=PUBLIC_LEARNED_ACCESS_DOMAIN_DIGEST,
            )
            assert dense_status.manifest_digest is not None
            return LearnedIndexJobResult(
                dense_status.manifest_digest,
                IndexingOutcome.validated,
            )
        receipt = build_dense_index_for_active_snapshot(
            store,
            profiles=profiles,
            provider=active_provider,
            cancellation=cancellation,
            progress=lambda update: progress(_dense_progress_update(update)),
        )
        if receipt.generation_id != job.generation_id or receipt.manifest_digest is None:
            raise ValueError("dense-index job result differs from its pinned generation")
        return LearnedIndexJobResult(receipt.manifest_digest, IndexingOutcome.published)

    def references(
        job: JobRecord,
        cancellation: threading.Event,
        progress: PreparationProgressCallback,
    ) -> LearnedIndexJobResult:
        if cancellation.is_set():
            raise RuntimeError("internal reference build cancelled")
        if job.component_profile_digest != effective_internal_reference_profile_digest(store):
            raise ValueError("reference-index job profile differs from the selected application")
        snapshot = store.active_snapshot()
        if snapshot is None or snapshot.generation.generation_id != job.generation_id:
            raise ValueError("reference-index job does not match the active generation")
        reference_store = InternalReferenceArtifactStore(store.root)
        reference_manifest_path = reference_store.manifest_path(
            job.generation_id,
            effective_internal_reference_profile_digest(store),
        )
        if (
            reference_manifest_path.exists()
            and (reference_manifest_path.parent / "DEACTIVATED").exists()
        ):
            reference_store.activate(
                generation_id=job.generation_id,
                profile_digest=effective_internal_reference_profile_digest(store),
                corpus_manifest_digest=snapshot.generation.manifest_digest,
                structure_artifact_digest=authenticated_internal_reference_structure_digest(store),
                access_domain_digest=PUBLIC_LEARNED_ACCESS_DOMAIN_DIGEST,
            )
            manifest = reference_store.open(
                generation_id=job.generation_id,
                profile_digest=effective_internal_reference_profile_digest(store),
                corpus_manifest_digest=snapshot.generation.manifest_digest,
                structure_artifact_digest=authenticated_internal_reference_structure_digest(store),
                access_domain_digest=PUBLIC_LEARNED_ACCESS_DOMAIN_DIGEST,
            ).manifest
            return LearnedIndexJobResult(
                manifest.manifest_digest,
                IndexingOutcome.validated,
            )
        manifest = build_internal_reference_base_for_active_snapshot(
            store,
            progress=progress,
        )
        if cancellation.is_set():
            raise RuntimeError("internal reference build cancelled")
        if manifest.generation_id != job.generation_id:
            raise ValueError("reference-index job result differs from its pinned generation")
        return LearnedIndexJobResult(manifest.manifest_digest, IndexingOutcome.published)

    return {
        JobKind.dense_index: dense,
        JobKind.internal_reference_projection: references,
    }


def _dense_progress_update(update: DenseIndexBuildProgress) -> PreparationProgressUpdate:
    stage = {
        DenseIndexBuildStage.inventorying: PreparationProgressStage.inventorying_passages,
        DenseIndexBuildStage.embedding: PreparationProgressStage.embedding_passages,
        DenseIndexBuildStage.finalizing: PreparationProgressStage.finalizing_dense_index,
    }[update.stage]
    return PreparationProgressUpdate(
        stage=stage,
        completed_units=update.completed_units,
        total_units=update.total_units,
        unit=(
            PreparationProgressUnit.passages
            if update.stage == DenseIndexBuildStage.embedding
            else PreparationProgressUnit.steps
        ),
    )


def _report_preparation_progress(
    progress: PreparationProgressCallback | None,
    update: PreparationProgressUpdate,
) -> None:
    if progress is None:
        return
    try:
        progress(update)
    except Exception:
        # Progress is operational telemetry. It cannot change authenticated
        # reference artifacts or turn a valid build into a failed build.
        return


__all__ = [
    "INTERNAL_REFERENCE_PROFILE_DIGEST",
    "PUBLIC_LEARNED_ACCESS_DOMAIN_DIGEST",
    "PUBLIC_LEARNED_ACCESS_SCOPE",
    "authenticated_internal_reference_structure_digest",
    "build_dense_index_for_active_snapshot",
    "build_internal_reference_base_for_active_snapshot",
    "effective_internal_reference_profile_digest",
    "learned_index_job_handlers",
    "open_internal_reference_runtime",
    "open_learned_dense_runtime",
    "open_learned_reranker_runtime",
]
