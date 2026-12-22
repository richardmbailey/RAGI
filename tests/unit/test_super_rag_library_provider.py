"""Local-library retrieval policy tests."""

from __future__ import annotations

from super_rag.library.provider import (
    RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
    _explicit_table_composite_leaf_ids,
    _fused_leaf_ids,
    _is_direct_structured_evidence_leaf,
    _joined_visual_line_text,
    _recover_opening_name_mentions,
)
from super_rag.retrieval.contracts import text_digest
from super_rag.retrieval.local_index import (
    RAGI_PARAGRAPH_BM25_CONFIGURATION,
    RAGI_TABLE_ROUTING_CONFIGURATION,
    IndexedLeaf,
    LocalIndexKind,
    LocalSearchHit,
)


def _hit(
    leaf_id: str,
    *,
    rank: int,
    kind: LocalIndexKind,
) -> LocalSearchHit:
    return LocalSearchHit(
        leaf_id=leaf_id,
        score=1.0 / rank,
        rank=rank,
        index_kind=kind,
    )


def test_local_fusion_preserves_bm25_order_and_appends_dense_only_hits() -> None:
    lexical = (
        _hit("lexical-first", rank=1, kind=LocalIndexKind.lexical_bm25),
        _hit("lexical-second", rank=2, kind=LocalIndexKind.lexical_bm25),
    )
    dense = (
        _hit("lexical-second", rank=1, kind=LocalIndexKind.dense_feature_hash),
        _hit("dense-only", rank=2, kind=LocalIndexKind.dense_feature_hash),
        _hit("lexical-first", rank=9, kind=LocalIndexKind.dense_feature_hash),
    )

    assert _fused_leaf_ids(lexical, dense, top_k=3) == (
        "lexical-first",
        "lexical-second",
        "dense-only",
    )


def test_local_fusion_never_displaces_a_lexical_top_k_hit() -> None:
    lexical = tuple(
        _hit(f"lexical-{rank}", rank=rank, kind=LocalIndexKind.lexical_bm25)
        for rank in range(1, 6)
    )
    dense = (
        _hit("dense-only", rank=1, kind=LocalIndexKind.dense_feature_hash),
        _hit("lexical-5", rank=2, kind=LocalIndexKind.dense_feature_hash),
    )

    assert _fused_leaf_ids(lexical, dense, top_k=3) == (
        "lexical-1",
        "lexical-2",
        "lexical-3",
    )


def test_local_fusion_uses_dense_order_when_lexical_has_no_hits() -> None:
    dense = (
        _hit("dense-1", rank=1, kind=LocalIndexKind.dense_feature_hash),
        _hit("dense-2", rank=2, kind=LocalIndexKind.dense_feature_hash),
    )

    assert _fused_leaf_ids((), dense, top_k=2) == ("dense-1", "dense-2")


def _table_leaf(
    suffix: str,
    text: str,
    *,
    document_id: str = "document:manuscript",
    table: str = "Table 2: Reader profiles.",
    composite: bool = True,
    source_order: int = 1,
) -> IndexedLeaf:
    return IndexedLeaf(
        leaf_id=(f"leaf:table-cell:{suffix}" if composite else f"leaf:{suffix}"),
        generation_id="generation:table",
        document_id=document_id,
        text=text,
        content_digest=text_digest(text),
        routing_context=(table, "Primary", "Reader and runtime"),
        page_index=0,
        element_ids=(f"element:{suffix}",),
        source_order=source_order,
        modality="table_cell",
    )


def test_paragraph_profile_uses_general_text_ranking_not_table_routing_weight() -> None:
    assert (
        RAGI_PARAGRAPH_CHILD_PARENT_PROFILE.lexical_configuration
        == RAGI_PARAGRAPH_BM25_CONFIGURATION
    )


def test_paragraph_precision_lane_retains_reference_evidence() -> None:
    reference = _table_leaf(
        "reference",
        "Reference: Synthetic source entry",
        composite=False,
    ).model_copy(update={"modality": "reference"})
    heading = reference.model_copy(
        update={"leaf_id": "leaf:heading", "modality": "heading"}
    )

    assert _is_direct_structured_evidence_leaf(reference)
    assert _is_direct_structured_evidence_leaf(heading)
    assert (
        RAGI_PARAGRAPH_CHILD_PARENT_PROFILE.source_leaf_lexical_configuration
        == RAGI_TABLE_ROUTING_CONFIGURATION
    )


def test_explicit_table_query_expands_only_authenticated_composites_from_selected_document(
) -> None:
    selected = _table_leaf("selected", "Primary", composite=False)
    primary = _table_leaf("primary", "gpt-5.6-sol through Codex CLI", source_order=2)
    local = _table_leaf("local", "qwen3.5:9b through Ollama", source_order=3)
    primary_row = _table_leaf(
        "primary-row",
        "Primary | gpt-5.6-sol through Codex CLI | High reasoning effort",
        source_order=4,
    ).model_copy(
        update={"routing_context": ("Table 2: Reader profiles.", "Primary", "Complete row")}
    )
    local_row = _table_leaf(
        "local-row",
        "Local ablation | qwen3.5:9b through Ollama | Fixed Q4_K_M",
        source_order=5,
    ).model_copy(
        update={
            "routing_context": (
                "Table 2: Reader profiles.",
                "Local ablation",
                "Complete row",
            )
        }
    )
    other_table = _table_leaf(
        "other-table",
        "unrelated",
        table="Table 3: Other results.",
        source_order=4,
    )
    other_document = _table_leaf(
        "other-document",
        "unrelated second document",
        document_id="document:other",
        source_order=5,
    )
    atomic = {
        leaf.leaf_id: leaf
        for leaf in (
            selected,
            primary,
            local,
            primary_row,
            local_row,
            other_table,
            other_document,
        )
    }

    assert _explicit_table_composite_leaf_ids(
        "According to Table 2, compare the readers.",
        selected_leaves=(selected,),
        atomic_leaves=atomic,
    ) == (primary_row.leaf_id, local_row.leaf_id)
    assert not _explicit_table_composite_leaf_ids(
        "Compare the readers.",
        selected_leaves=(selected,),
        atomic_leaves=atomic,
    )


def test_visual_line_join_preserves_compounds_and_removes_clear_word_breaks() -> None:
    def lines(left: str, right: str) -> tuple[IndexedLeaf, IndexedLeaf]:
        return (
            _table_leaf("left", left, composite=False, source_order=1).model_copy(
                update={"modality": "paragraph"}
            ),
            _table_leaf("right", right, composite=False, source_order=2).model_copy(
                update={"modality": "paragraph"}
            ),
        )

    assert _joined_visual_line_text(lines("state-of-", "the-art results.")) == (
        "state-of-the-art results."
    )
    assert _joined_visual_line_text(lines("efficient-", "serving components.")) == (
        "efficient-serving components."
    )
    assert _joined_visual_line_text(lines("require-", "ments remain.")) == (
        "requirements remain."
    )
    assert _joined_visual_line_text(lines("har-", "ness timings.")) == (
        "harness timings."
    )


def test_numbered_opening_name_recovers_only_exact_evidence_in_the_selected_document() -> None:
    def leaf(identity: str, document: str, page: int, text: str) -> IndexedLeaf:
        return IndexedLeaf(
            leaf_id=identity, generation_id="generation:one", document_id=document,
            text=text, content_digest=text_digest(text), page_index=page,
            element_ids=(identity,), source_order=page, modality="paragraph",
        )

    abstract = leaf("abstract", "admitted", 0, "The field trials measured food waste.")
    byline = leaf("byline", "admitted", 0, "Claudia F. Nisa1, Jocelyn J. Bélanger2")
    other = leaf("other", "not-admitted", 0, "A. Nisa1, B. Other2")
    back_reference = leaf("reference", "admitted", 11, "A. Nisa1, B. Reference2")
    atomic = {item.leaf_id: item for item in (abstract, byline, other, back_reference)}

    assert _recover_opening_name_mentions(
        "What did Nisa and colleagues measure?", selected_leaves=(abstract,),
        atomic_leaves=atomic, maximum_items=2,
    ) == (byline,)
    assert _recover_opening_name_mentions(
        "What did the behavioural studies measure?", selected_leaves=(abstract,),
        atomic_leaves=atomic, maximum_items=2,
    ) == ()


def test_shared_table_reference_promotes_matching_composites_across_printed_label_forms():
    selected = _table_leaf("selected", "Selected text", composite=False)
    captions = ["Tableau A.17: counts", "Table XVII: counts", "Table 17a: counts", "Table 17: counts"]
    rows = [_table_leaf(str(n), "Count", table=caption, source_order=n) for n, caption in enumerate(captions)]
    assert _explicit_table_composite_leaf_ids(
        "Compare Tables A.17, XVII and 17a.", selected_leaves=(selected,),
        atomic_leaves={row.leaf_id: row for row in rows},
    ) == tuple(row.leaf_id for row in rows[:3])
