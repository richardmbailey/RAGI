"""Read only authenticated stored text coordinates for admitted table cells."""

from types import SimpleNamespace as Obj

import pytest

from super_rag.ingestion.contracts import ElementType, ExtractionAssurance
from super_rag.ragi import original_table_text as tables
from super_rag.retrieval.direct_scientific_answers import tabular
from super_rag.retrieval.local_index import IndexedLeaf
from tests.unit.test_super_rag_text_tables import example, faults


def mapped(monkeypatch):
    old, anchors, boxes = example()
    space = "canonical"
    items = []
    leaves = {}
    store = object()
    doc = Obj(
        document_id="doc", document_version="raw", original_name="Example.pdf", raw_digest="input"
    )
    for b, row in zip(boxes, old.index.values(), strict=True):
        code = "element:" + row.leaf
        items.append(
            Obj(
                document_id="doc",
                document_version="raw",
                page_index=3,
                text=row.text,
                element_id=code,
                bounding_box=Obj(x0=b.left, y0=b.top, x1=b.right, y1=b.bottom),
                coordinate_space_id=space,
                element_type=ElementType.paragraph,
                extraction_assurance=ExtractionAssurance.single_route,
                requires_review=False,
            )
        )
        leaves[row.leaf] = IndexedLeaf(
            leaf_id=row.leaf,
            generation_id="generation",
            document_id="doc",
            page_index=3,
            source_order=row.order,
            content_digest=row.digest,
            text=row.text,
            element_ids=[code],
            modality="paragraph",
        )
    ir = Obj(
        document_id="doc", document_version="raw", raw_file_hash=Obj(digest="input"), elements=items
    )
    calls = []

    def load(ref, document):
        assert ref is store and document is doc
        calls.append(document)
        return ir

    monkeypatch.setattr(tables, "_load_retained_document_ir", load)

    def inspect():
        return tabular.annotate(
            old, tables.locate(old, store, {"doc": doc, "other": object()}, leaves, "generation")
        )

    return inspect, old, anchors, calls, items, leaves, ir


def test_only_one_admitted_version_is_opened(monkeypatch):
    inspect, old, anchors, calls, _, _, _ = mapped(monkeypatch)
    new = inspect()
    assert len(calls) == 1
    assert new.text.startswith(old.text) and not faults(new, anchors)
    assert new.tables[0].rows[-1] == ("A5", "A7", "A9")


def test_without_a_candidate_page_or_a_store_the_reader_adds_nothing(monkeypatch):
    _, old, _, calls, _, _, _ = mapped(monkeypatch)
    assert tables.locate(old, None, {}, {}, "generation") == ()
    from super_rag.retrieval.direct_scientific_answers import science

    smaller = science.subset(old, {"A3", "A5", "A7", "A9"})
    assert tables.locate(smaller, object(), {}, {}, "generation") == ()
    assert not calls


@pytest.mark.parametrize(
    "field,value",
    [
        ("page_index", 2),
        ("element_type", ElementType.figure),
        ("requires_review", True),
        ("document_version", "other"),
        ("document_id", "wrong"),
        ("extraction_assurance", ExtractionAssurance.unverified),
        ("text", "other"),
        ("coordinate_space_id", "coord2"),
        ("bounding_box", None),
        ("element_id", "other"),
    ],
)
def test_mismatched_headers_are_never_read_as_units(monkeypatch, field, value):
    inspect, old, anchors, _, items, _, _ = mapped(monkeypatch)
    setattr(items[3], field, value)
    assert inspect() == old
    assert faults(inspect(), anchors)


@pytest.mark.parametrize(
    "change", ["extra", "missing", "duplicate", "page", "id", "text", "raw", "generation", "offset"]
)
def test_unauthorised_or_changed_locations_cannot_authorise_a_calculation(monkeypatch, change):
    inspect, _, anchors, _, items, leaves, ir = mapped(monkeypatch)
    key = "original-8"
    cell = leaves[key]
    if change == "offset":
        leaves[key] = cell.model_copy(update=dict(source_order=cell.source_order + 1000000))
    elif change == "generation":
        leaves[key] = cell.model_copy(update=dict(generation_id="other"))
    elif change == "extra":
        items.append(Obj(**{**vars(items[8]), "element_id": "other", "text": "unavailable"}))
    elif change == "missing":
        del leaves[key]
    elif change == "duplicate":
        leaves["original-6"] = leaves["original-6"].model_copy(
            update=dict(element_ids=cell.element_ids)
        )
    elif change == "raw":
        ir.raw_file_hash.digest = "changed"
    else:
        field = {"id": "leaf_id", "page": "page_index", "text": "text"}[change]
        leaves[key] = cell.model_copy(update={field: 2 if change == "page" else "other"})
    try:
        book = inspect()
    except ValueError:
        return
    assert "unavailable" not in book.text and faults(book, anchors)
