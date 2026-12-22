"""Strict extraction of page, text, and figure records from Marker 2.0 JSON."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
import struct
import zlib
from collections.abc import Mapping
from enum import StrEnum
from html.parser import HTMLParser
from typing import Annotated, Any, Literal, TypeAlias, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from super_rag.ingestion.contracts import BoundingBox

MARKER_NATIVE_PARSER_VERSION: Literal["marker-native-json.v2"] = "marker-native-json.v2"
DEFAULT_MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_FIGURE_CAPTION_GAP_POINTS = 24.0
MIN_FIGURE_CAPTION_HORIZONTAL_OVERLAP_RATIO = 0.5
MAX_FIGURE_IMAGE_PIXELS = 40_000_000
_PAGE_ID = re.compile(r"^/page/(?P<page_index>0|[1-9][0-9]*)/Page/[^/]+$")
_SHA256_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SOF_MARKERS = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)


class MarkerNativeParseError(ValueError):
    """The native Marker JSON is malformed or outside the supported shape."""


class MarkerUnrepresentedListError(MarkerNativeParseError):
    """A recognized list contains structure this Marker adapter cannot represent."""

    def __init__(self, message: str, *, page_index: int | None = None) -> None:
        super().__init__(message)
        self.page_index = page_index


class _FrozenRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MarkerTextKind(StrEnum):
    text = "text"
    heading = "heading"
    caption = "caption"


class MarkerTextBlock(_FrozenRecord):
    block_id: str = Field(min_length=1, max_length=1_000)
    page_index: int = Field(ge=0)
    source_page_bbox: BoundingBox
    reading_order_index: int = Field(ge=0)
    kind: Literal["text", "heading", "caption"]
    marker_block_type: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=5_000_000)
    figure_group_id: str | None = Field(default=None, max_length=1_000)
    table_group_id: str | None = Field(default=None, max_length=1_000)
    table_html: str | None = Field(default=None, max_length=5_000_000)
    table_structure_supported: bool | None = None
    nested_source_block_ids: tuple[str, ...] = Field(default=(), max_length=100_000)
    nested_source_bboxes: tuple[BoundingBox, ...] = Field(default=(), max_length=100_000)

    @model_validator(mode="after")
    def _group_binding_is_caption_only(self) -> MarkerTextBlock:
        if self.figure_group_id is not None and self.kind != MarkerTextKind.caption:
            raise ValueError("only caption blocks can bind to a FigureGroup")
        if self.table_group_id is not None and self.marker_block_type not in {"Table", "Caption"}:
            raise ValueError("only table and caption blocks can bind to a TableGroup")
        if self.figure_group_id is not None and self.table_group_id is not None:
            raise ValueError("a caption cannot belong to both a FigureGroup and TableGroup")
        if len(self.nested_source_block_ids) != len(self.nested_source_bboxes):
            raise ValueError("nested source IDs and boxes must have matching lengths")
        return self


class MarkerEmptyBlock(_FrozenRecord):
    kind: Literal["empty"] = "empty"
    block_id: str = Field(min_length=1, max_length=1_000)
    page_index: int = Field(ge=0)
    source_page_bbox: BoundingBox
    reading_order_index: int = Field(ge=0)
    marker_block_type: str = Field(min_length=1, max_length=100)
    nested_source_block_ids: tuple[str, ...] = Field(default=(), max_length=100_000)
    nested_source_bboxes: tuple[BoundingBox, ...] = Field(default=(), max_length=100_000)

    @model_validator(mode="after")
    def _nested_records_are_paired(self) -> MarkerEmptyBlock:
        if len(self.nested_source_block_ids) != len(self.nested_source_bboxes):
            raise ValueError("nested source IDs and boxes must have matching lengths")
        return self


class MarkerFigureBlock(_FrozenRecord):
    kind: Literal["figure"] = "figure"
    block_id: str = Field(min_length=1, max_length=1_000)
    marker_block_type: Literal["Figure", "Picture", "Diagram"] = "Figure"
    page_index: int = Field(ge=0)
    source_page_bbox: BoundingBox
    reading_order_index: int = Field(ge=0)
    figure_group_id: str | None = Field(default=None, max_length=1_000)
    caption_block_id: str | None = Field(default=None, max_length=1_000)
    caption_association: Literal["figure_group", "adjacent_geometry", "unlinked"]
    image_bytes: bytes = Field(min_length=1)
    image_sha256: str = Field(pattern=_SHA256_PATTERN)
    image_format: Literal["png", "jpg"]
    nested_source_block_ids: tuple[str, ...] = Field(default=(), max_length=100_000)
    nested_source_bboxes: tuple[BoundingBox, ...] = Field(default=(), max_length=100_000)

    @model_validator(mode="after")
    def _digest_matches_image(self) -> MarkerFigureBlock:
        actual = f"sha256:{hashlib.sha256(self.image_bytes).hexdigest()}"
        if self.image_sha256 != actual:
            raise ValueError("figure image SHA-256 does not match its bytes")
        if _validate_image_bytes(self.image_bytes) != self.image_format:
            raise ValueError("figure image format does not match its bytes")
        if self.caption_association == "figure_group":
            if self.figure_group_id is None or self.caption_block_id is None:
                raise ValueError("FigureGroup association requires group and caption IDs")
        elif self.caption_association == "adjacent_geometry":
            if self.figure_group_id is not None or self.caption_block_id is None:
                raise ValueError("adjacent caption association requires only a caption ID")
        elif self.figure_group_id is not None or self.caption_block_id is not None:
            raise ValueError("unlinked figures must not carry association IDs")
        return self


MarkerBlock: TypeAlias = Annotated[
    MarkerTextBlock | MarkerFigureBlock | MarkerEmptyBlock,
    Field(discriminator="kind"),
]


class MarkerGroupReference(_FrozenRecord):
    """An inert native anchor retained on its owning group, never as figure content."""

    block_id: str = Field(min_length=1, max_length=1_000)
    page_index: int = Field(ge=0)
    source_page_bbox: BoundingBox
    reading_order_index: int = Field(ge=0)
    raw_html: str


class MarkerFigureGroup(_FrozenRecord):
    group_id: str = Field(min_length=1, max_length=1_000)
    page_index: int = Field(ge=0)
    source_page_bbox: BoundingBox
    reading_order_index: int = Field(ge=0)
    figure_block_id: str = Field(min_length=1, max_length=1_000)
    caption_block_id: str | None = Field(default=None, max_length=1_000)
    footnote_block_ids: tuple[str, ...] = Field(default=(), max_length=100_000)
    inert_references: tuple[MarkerGroupReference, ...] = Field(default=(), max_length=100_000)

    @model_serializer(mode="wrap")
    def _omit_absent_inert_references(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if not self.inert_references:
            data.pop("inert_references", None)
        return data


class MarkerAmbiguousFigureGroup(_FrozenRecord):
    """Native membership retained without choosing among competing captions."""

    group_id: str = Field(min_length=1, max_length=1_000)
    marker_block_type: Literal["FigureGroup", "PictureGroup"]
    page_index: int = Field(ge=0)
    source_page_bbox: BoundingBox
    reading_order_index: int = Field(ge=0)
    figure_block_id: str = Field(min_length=1, max_length=1_000)
    caption_block_ids: tuple[str, ...] = Field(min_length=2, max_length=100_000)
    footnote_block_ids: tuple[str, ...] = Field(default=(), max_length=100_000)
    child_block_ids: tuple[str, ...] = Field(min_length=3, max_length=100_000)
    inert_references: tuple[MarkerGroupReference, ...] = Field(default=(), max_length=100_000)

    @model_serializer(mode="wrap")
    def _omit_absent_inert_references(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if not self.inert_references:
            data.pop("inert_references", None)
        return data

    @model_validator(mode="after")
    def _membership_is_closed(self) -> MarkerAmbiguousFigureGroup:
        expected = (
            self.figure_block_id, *self.caption_block_ids, *self.footnote_block_ids,
            *(reference.block_id for reference in self.inert_references),
        )
        if (
            len(expected) != len(set(expected))
            or len(self.child_block_ids) != len(expected)
            or set(self.child_block_ids) != set(expected)
        ):
            raise ValueError("ambiguous figure membership must be unique and closed")
        if (
            tuple(i for i in self.child_block_ids if i in self.caption_block_ids)
            != self.caption_block_ids
            or tuple(i for i in self.child_block_ids if i in self.footnote_block_ids)
            != self.footnote_block_ids
            or tuple(i for i in self.child_block_ids if i in {
                reference.block_id for reference in self.inert_references
            }) != tuple(reference.block_id for reference in self.inert_references)
        ):
            raise ValueError("ambiguous figure member lists must preserve native child order")
        return self


class MarkerAmbiguousTableGroup(_FrozenRecord):
    """Native table membership retained without selecting a caption target."""

    group_id: str = Field(min_length=1, max_length=1_000)
    page_index: int = Field(ge=0)
    source_page_bbox: BoundingBox
    reading_order_index: int = Field(ge=0)
    table_block_id: str = Field(min_length=1, max_length=1_000)
    caption_block_ids: tuple[str, ...] = Field(min_length=2, max_length=100_000)
    footnote_block_ids: tuple[str, ...] = Field(default=(), max_length=100_000)
    child_block_ids: tuple[str, ...] = Field(min_length=3, max_length=100_000)

    @model_validator(mode="after")
    def _membership_is_closed(self) -> MarkerAmbiguousTableGroup:
        expected = (self.table_block_id, *self.caption_block_ids, *self.footnote_block_ids)
        if (
            len(expected) != len(set(expected))
            or len(self.child_block_ids) != len(expected)
            or set(self.child_block_ids) != set(expected)
        ):
            raise ValueError("ambiguous table membership must be unique and closed")
        if (
            tuple(i for i in self.child_block_ids if i in self.caption_block_ids)
            != self.caption_block_ids
            or tuple(i for i in self.child_block_ids if i in self.footnote_block_ids)
            != self.footnote_block_ids
        ):
            raise ValueError("ambiguous table member lists must preserve native child order")
        return self


class MarkerTableGroup(_FrozenRecord):
    group_id: str = Field(min_length=1, max_length=1_000)
    page_index: int = Field(ge=0)
    source_page_bbox: BoundingBox
    reading_order_index: int = Field(ge=0)
    table_block_id: str = Field(min_length=1, max_length=1_000)
    caption_block_id: str | None = Field(default=None, min_length=1, max_length=1_000)
    footnote_block_ids: tuple[str, ...] = Field(default=(), max_length=100_000)

    @model_validator(mode="after")
    def _captionless_group_requires_footnotes(self) -> MarkerTableGroup:
        if self.caption_block_id is None and (
            not self.footnote_block_ids
            or len(set(self.footnote_block_ids)) != len(self.footnote_block_ids)
        ):
            raise ValueError("captionless TableGroup requires distinct Footnote members")
        return self


class MarkerListGroup(_FrozenRecord):
    group_id: str = Field(min_length=1, max_length=1_000)
    page_index: int = Field(ge=0)
    source_page_bbox: BoundingBox
    reading_order_index: int = Field(ge=0)
    item_block_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)


class MarkerPage(_FrozenRecord):
    page_block_id: str = Field(min_length=1, max_length=1_000)
    page_index: int = Field(ge=0)
    source_page_bbox: BoundingBox
    blocks: tuple[MarkerBlock, ...] = Field(max_length=100_000)
    figure_groups: tuple[MarkerFigureGroup, ...] = Field(max_length=10_000)
    table_groups: tuple[MarkerTableGroup, ...] = Field(max_length=10_000)
    list_groups: tuple[MarkerListGroup, ...] = Field(max_length=10_000)

    ambiguous_figure_groups: tuple[MarkerAmbiguousFigureGroup, ...] = Field(
        default=(), max_length=10_000
    )

    ambiguous_table_groups: tuple[MarkerAmbiguousTableGroup, ...] = Field(
        default=(), max_length=10_000
    )

    @model_serializer(mode="wrap")
    def _omit_absent_ambiguity(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if not self.ambiguous_figure_groups:
            data.pop("ambiguous_figure_groups", None)
        if not self.ambiguous_table_groups:
            data.pop("ambiguous_table_groups", None)
        return data

    @model_validator(mode="after")
    def _page_records_are_closed(self) -> MarkerPage:
        block_ids = [block.block_id for block in self.blocks]
        group_ids = [group.group_id for group in self.figure_groups]
        group_ids.extend(group.group_id for group in self.table_groups)
        group_ids.extend(group.group_id for group in self.list_groups)
        group_ids.extend(group.group_id for group in self.ambiguous_figure_groups)
        group_ids.extend(group.group_id for group in self.ambiguous_table_groups)
        nested_ids = [
            source_id for block in self.blocks for source_id in block.nested_source_block_ids
        ]
        reference_ids = [r.block_id for g in self.figure_groups for r in g.inert_references]
        reference_ids.extend(
            r.block_id for ambiguous in self.ambiguous_figure_groups for r in ambiguous.inert_references
        )
        all_ids = [self.page_block_id, *block_ids, *group_ids, *nested_ids, *reference_ids]
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("page records contain duplicate block IDs")
        reading_order_indexes = [block.reading_order_index for block in self.blocks]
        if reading_order_indexes != sorted(set(reading_order_indexes)):
            raise ValueError("page blocks must have unique, increasing reading-order indexes")
        blocks_by_id: dict[str, MarkerBlock] = {block.block_id: block for block in self.blocks}
        groups_by_id: dict[str, MarkerFigureGroup] = {
            group.group_id: group for group in self.figure_groups
        }
        table_groups_by_id: dict[str, MarkerTableGroup] = {
            group.group_id: group for group in self.table_groups
        }
        block_positions: dict[str, MarkerBlock] = {block.block_id: block for block in self.blocks}
        ambiguous_member_ids: set[str] = set()
        normal_member_ids = {
            member
            for group in self.figure_groups
            for member in (group.figure_block_id, group.caption_block_id, *group.footnote_block_ids)
            if member is not None
        }
        normal_member_ids.update(
            member
            for group in self.table_groups
            for member in (group.table_block_id, group.caption_block_id, *group.footnote_block_ids)
            if member is not None
        )
        normal_member_ids.update(
            member for group in self.list_groups for member in group.item_block_ids
        )
        for group in self.ambiguous_figure_groups:
            if group.page_index != self.page_index or not re.fullmatch(
                rf"/page/{self.page_index}/{group.marker_block_type}/[^/]+", group.group_id
            ):
                raise ValueError("ambiguous figure group must retain its source page scope")
            _ensure_bbox_contains(
                self.source_page_bbox,
                group.source_page_bbox,
                "ambiguous figure group must be within its source page",
            )
            if ambiguous_member_ids.intersection(
                group.child_block_ids
            ) or normal_member_ids.intersection(group.child_block_ids):
                raise ValueError("ambiguous figure members must belong to exactly one native group")
            references_by_id = {reference.block_id: reference for reference in group.inert_references}
            for reference in group.inert_references:
                if reference.page_index != self.page_index or not re.fullmatch(
                    rf"/page/{self.page_index}/Reference/[0-9]+", reference.block_id
                ):
                    raise ValueError("ambiguous group Reference must retain its source page")
                _ensure_bbox_contains(
                    group.source_page_bbox, reference.source_page_bbox,
                    "ambiguous group must contain its Reference",
                )
                _inert_navigation_values(reference.raw_html, tag="span", attribute="id", container=False)
            members = [blocks_by_id.get(i) for i in group.child_block_ids if i not in references_by_id]
            if any(member is None for member in members):
                raise ValueError("ambiguous figure group has missing children")
            for member in members:
                if member is None:
                    continue
                if member.page_index != self.page_index or not re.fullmatch(
                    rf"/page/{self.page_index}/{member.marker_block_type}/[^/]+", member.block_id
                ):
                    raise ValueError("ambiguous figure child must retain its source page scope")
                _ensure_bbox_contains(
                    group.source_page_bbox,
                    member.source_page_bbox,
                    "ambiguous figure group must contain every child",
                )
                if isinstance(member, MarkerFigureBlock):
                    expected_type = (
                        "Picture" if group.marker_block_type == "PictureGroup" else "Figure"
                    )
                    if (
                        member.block_id != group.figure_block_id
                        or member.marker_block_type != expected_type
                        or member.caption_association != "unlinked"
                        or member.figure_group_id is not None
                        or member.caption_block_id is not None
                    ):
                        raise ValueError("ambiguous figure must remain semantically unlinked")
                else:
                    expected_type = (
                        "Caption" if member.block_id in group.caption_block_ids else "Footnote"
                    )
                    if member.marker_block_type != expected_type or (
                        isinstance(member, MarkerTextBlock)
                        and (
                            member.figure_group_id is not None
                            or member.table_group_id is not None
                            or (
                                expected_type == "Caption" and member.kind != MarkerTextKind.caption
                            )
                        )
                    ):
                        raise ValueError(
                            "ambiguous captions and footnotes must remain semantically unlinked"
                        )
            if not isinstance(blocks_by_id.get(group.figure_block_id), MarkerFigureBlock):
                raise ValueError("ambiguous figure group must contain its image")
            member_order = {
                member.block_id: member.reading_order_index for member in members if member is not None
            }
            member_order.update({r.block_id: r.reading_order_index for r in group.inert_references})
            if [member_order[i] for i in group.child_block_ids] != list(
                range(group.reading_order_index, group.reading_order_index + len(group.child_block_ids))
            ):
                raise ValueError("ambiguous group reading order must retain native child order")
            ambiguous_member_ids.update(group.child_block_ids)
        for ambiguous_table_group in self.ambiguous_table_groups:
            if ambiguous_table_group.page_index != self.page_index or not re.fullmatch(
                rf"/page/{self.page_index}/TableGroup/[^/]+", ambiguous_table_group.group_id
            ):
                raise ValueError("ambiguous table group must retain its source page scope")
            _ensure_bbox_contains(
                self.source_page_bbox,
                ambiguous_table_group.source_page_bbox,
                "ambiguous table group must be within its source page",
            )
            if ambiguous_member_ids.intersection(
                ambiguous_table_group.child_block_ids
            ) or normal_member_ids.intersection(ambiguous_table_group.child_block_ids):
                raise ValueError("ambiguous table members must belong to exactly one native group")
            members = [blocks_by_id.get(i) for i in ambiguous_table_group.child_block_ids]
            if any(member is None for member in members):
                raise ValueError("ambiguous table group has missing children")
            for member in members:
                if member is None:
                    continue
                expected_type = (
                    "Table" if member.block_id == ambiguous_table_group.table_block_id
                    else "Caption" if member.block_id in ambiguous_table_group.caption_block_ids
                    else "Footnote"
                )
                if (
                    not isinstance(member, (MarkerTextBlock, MarkerEmptyBlock))
                    or member.marker_block_type != expected_type
                    or member.page_index != self.page_index
                    or not re.fullmatch(
                        rf"/page/{self.page_index}/{expected_type}/[^/]+", member.block_id
                    )
                ):
                    raise ValueError("ambiguous table child must retain its source type and scope")
                _ensure_bbox_contains(
                    ambiguous_table_group.source_page_bbox,
                    member.source_page_bbox,
                    "ambiguous table group must contain every child",
                )
                if isinstance(member, MarkerTextBlock) and (
                    member.figure_group_id is not None
                    or member.table_group_id is not None
                    or (expected_type == "Caption" and member.kind != MarkerTextKind.caption)
                ):
                    raise ValueError("ambiguous table members must remain semantically unlinked")
            if [member.reading_order_index for member in members if member is not None] != list(
                range(ambiguous_table_group.reading_order_index, ambiguous_table_group.reading_order_index + len(members))
            ):
                raise ValueError("ambiguous table reading order must retain native child order")
            ambiguous_member_ids.update(ambiguous_table_group.child_block_ids)
        adjacent_caption_ids: set[str] = set()
        for figure_group in self.figure_groups:
            for reference in figure_group.inert_references:
                if reference.page_index != self.page_index or not re.fullmatch(
                    rf"/page/{self.page_index}/Reference/[0-9]+", reference.block_id
                ):
                    raise ValueError("group Reference must retain its source page")
                _ensure_bbox_contains(figure_group.source_page_bbox, reference.source_page_bbox,
                                      "group must contain its Reference")
                _inert_navigation_values(reference.raw_html, tag="span", attribute="id", container=False)
            figure = blocks_by_id.get(figure_group.figure_block_id)
            if not isinstance(figure, MarkerFigureBlock):
                raise ValueError("FigureGroup must contain one figure block")
            figure_caption: MarkerTextBlock | MarkerEmptyBlock | None = None
            if figure_group.caption_block_id is None:
                if figure.figure_group_id is not None:
                    raise ValueError("FigureGroup without a native caption must keep its membership uncaptioned")
            else:
                candidate_caption = blocks_by_id.get(figure_group.caption_block_id)
                if not isinstance(candidate_caption, (MarkerTextBlock, MarkerEmptyBlock)):
                    raise ValueError("FigureGroup must bind one caption block")
                figure_caption = candidate_caption
                if isinstance(figure_caption, MarkerTextBlock):
                    if figure_caption.kind != MarkerTextKind.caption:
                        raise ValueError("FigureGroup target must be a caption block")
                    if figure_caption.figure_group_id != figure_group.group_id:
                        raise ValueError("caption block and FigureGroup identities differ")
                elif figure_caption.marker_block_type != "Caption":
                    raise ValueError("FigureGroup target must be a caption block")
                if figure.figure_group_id != figure_group.group_id:
                    raise ValueError("figure block and FigureGroup identities differ")
                if figure.caption_block_id != figure_caption.block_id:
                    raise ValueError("figure block and FigureGroup caption identities differ")
                if figure_caption.page_index != self.page_index:
                    raise ValueError("FigureGroup caption must belong to its source page")
                _ensure_bbox_contains(
                    figure_group.source_page_bbox,
                    figure_caption.source_page_bbox,
                    "FigureGroup must contain its caption",
                )
            if figure.page_index != self.page_index:
                raise ValueError("FigureGroup figure must belong to its source page")
            footnotes = [blocks_by_id.get(block_id) for block_id in figure_group.footnote_block_ids]
            if any(
                not isinstance(item, (MarkerTextBlock, MarkerEmptyBlock))
                or item.marker_block_type != "Footnote"
                for item in footnotes
            ):
                raise ValueError("FigureGroup may retain only Footnote children in addition")
            if any(item.page_index != self.page_index for item in footnotes if item is not None):
                raise ValueError("FigureGroup footnotes must belong to their source page")
            child_indexes = [figure.reading_order_index]
            if figure_caption is not None:
                child_indexes.append(figure_caption.reading_order_index)
            child_indexes.extend(item.reading_order_index for item in footnotes if item is not None)
            child_indexes.extend(item.reading_order_index for item in figure_group.inert_references)
            if figure_group.inert_references and sorted(child_indexes) != list(range(
                figure_group.reading_order_index, figure_group.reading_order_index + len(child_indexes)
            )):
                raise ValueError("group Reference order must retain every native child position")
            if figure_group.reading_order_index != min(child_indexes):
                raise ValueError("FigureGroup reading order must match its first child")
            _ensure_bbox_contains(
                figure_group.source_page_bbox,
                figure.source_page_bbox,
                "FigureGroup must contain its figure",
            )
            for footnote in footnotes:
                if footnote is not None:
                    _ensure_bbox_contains(
                        figure_group.source_page_bbox,
                        footnote.source_page_bbox,
                        "FigureGroup must contain its footnote",
                    )
        for table_group in self.table_groups:
            table_block = blocks_by_id.get(table_group.table_block_id)
            table_caption = (
                blocks_by_id.get(table_group.caption_block_id)
                if table_group.caption_block_id is not None else None
            )
            if not isinstance(table_block, (MarkerTextBlock, MarkerEmptyBlock)) or (
                table_block.marker_block_type != "Table"
            ):
                raise ValueError("TableGroup must bind one table block")
            if table_group.caption_block_id is not None and (
                not isinstance(table_caption, (MarkerTextBlock, MarkerEmptyBlock))
                or table_caption.marker_block_type != "Caption"
            ):
                raise ValueError("TableGroup must bind one caption block")
            if table_caption is None:
                scope_members = [("TableGroup", table_group.group_id), ("Table", table_block.block_id)]
                scope_members.extend(("Footnote", block_id) for block_id in table_group.footnote_block_ids)
                if table_group.page_index != self.page_index or any(
                    re.fullmatch(rf"/page/{self.page_index}/{kind}/[^/]+", block_id) is None
                    for kind, block_id in scope_members
                ):
                    raise ValueError("captionless TableGroup must retain exact source scope")
                _ensure_bbox_contains(
                    self.source_page_bbox, table_group.source_page_bbox,
                    "captionless TableGroup must be within its source page",
                )
            if isinstance(table_caption, MarkerEmptyBlock):
                if table_group.page_index != self.page_index or any(
                    re.fullmatch(rf"/page/{self.page_index}/{kind}/[^/]+", block_id) is None
                    for kind, block_id in (
                        ("TableGroup", table_group.group_id),
                        ("Caption", table_caption.block_id),
                        ("Table", table_block.block_id),
                    )
                ):
                    raise ValueError("empty-caption TableGroup must retain its source scope")
                _ensure_bbox_contains(
                    self.source_page_bbox,
                    table_group.source_page_bbox,
                    "empty-caption TableGroup must be within its source page",
                )
            # Empty table blocks are bound by TableGroup.table_block_id above.
            if isinstance(table_block, MarkerTextBlock) and (
                table_block.table_group_id != table_group.group_id
            ):
                raise ValueError("table block and TableGroup identities differ")
            if (
                isinstance(table_caption, MarkerTextBlock)
                and table_caption.table_group_id != table_group.group_id
            ):
                raise ValueError("caption block and TableGroup identities differ")
            if (
                table_block.page_index != self.page_index
                or (table_caption is not None and table_caption.page_index != self.page_index)
            ):
                raise ValueError("TableGroup blocks must belong to their source page")
            if table_group.reading_order_index != min(
                table_block.reading_order_index,
                *([table_caption.reading_order_index] if table_caption is not None else []),
                *(
                    blocks_by_id[block_id].reading_order_index
                    for block_id in table_group.footnote_block_ids
                    if block_id in blocks_by_id
                ),
            ):
                raise ValueError("TableGroup reading order must match its first child")
            _ensure_bbox_contains(
                table_group.source_page_bbox,
                table_block.source_page_bbox,
                "TableGroup must contain its table",
            )
            if table_caption is not None:
                _ensure_bbox_contains(
                    table_group.source_page_bbox,
                    table_caption.source_page_bbox,
                    "TableGroup must contain its caption",
                )
            footnotes = [blocks_by_id.get(block_id) for block_id in table_group.footnote_block_ids]
            if any(
                not isinstance(item, (MarkerTextBlock, MarkerEmptyBlock))
                or item.marker_block_type != "Footnote"
                for item in footnotes
            ):
                raise ValueError("TableGroup may retain only Footnote children in addition")
            if any(item.page_index != self.page_index for item in footnotes if item is not None):
                raise ValueError("TableGroup footnotes must belong to their source page")
            for footnote in footnotes:
                if footnote is not None:
                    _ensure_bbox_contains(
                        table_group.source_page_bbox,
                        footnote.source_page_bbox,
                        "TableGroup must contain its footnote",
                    )
        for list_group in self.list_groups:
            items = [block_positions.get(block_id) for block_id in list_group.item_block_ids]
            if any(
                not isinstance(item, (MarkerTextBlock, MarkerEmptyBlock))
                or item.marker_block_type != "ListItem"
                for item in items
            ):
                raise ValueError("ListGroup must bind only ListItem blocks")
            if list_group.page_index != self.page_index:
                raise ValueError("ListGroup must belong to its source page")
            if list_group.reading_order_index != min(
                item.reading_order_index for item in items if item is not None
            ):
                raise ValueError("ListGroup reading order must match its first item")
            for item in items:
                if item is None:
                    continue
                _ensure_bbox_contains(
                    list_group.source_page_bbox,
                    item.source_page_bbox,
                    "ListGroup must contain its item",
                )
        for block in self.blocks:
            if block.marker_block_type == "ListGroup":
                if (
                    not isinstance(block, MarkerTextBlock)
                    or block.kind != MarkerTextKind.text
                    or block.nested_source_block_ids
                    or block.nested_source_bboxes
                    or block.figure_group_id is not None
                    or block.table_group_id is not None
                    or not re.fullmatch(rf"/page/{self.page_index}/ListGroup/[^/]+", block.block_id)
                    or block.page_index != self.page_index
                ):
                    raise ValueError(
                        "flattened ListGroup must retain one unlinked source text block"
                    )
                _ensure_bbox_contains(
                    self.source_page_bbox,
                    block.source_page_bbox,
                    "flattened ListGroup must be within its source page",
                )
            for nested_bbox in block.nested_source_bboxes:
                _ensure_bbox_contains(
                    block.source_page_bbox,
                    nested_bbox,
                    "container block must contain nested source blocks",
                )
            if isinstance(block, MarkerFigureBlock):
                if block.caption_association == "figure_group":
                    figure_for_group = groups_by_id.get(cast(str, block.figure_group_id))
                    if (
                        figure_for_group is None
                        or figure_for_group.figure_block_id != block.block_id
                    ):
                        raise ValueError("figure block must belong to exactly one FigureGroup")
                elif block.caption_association == "adjacent_geometry":
                    if (
                        block.block_id in ambiguous_member_ids
                        or block.caption_block_id in ambiguous_member_ids
                    ):
                        raise ValueError(
                            "ambiguous figure members must not receive adjacent associations"
                        )
                    caption = blocks_by_id.get(cast(str, block.caption_block_id))
                    if (
                        not isinstance(caption, MarkerTextBlock)
                        or caption.kind != MarkerTextKind.caption
                        or caption.figure_group_id is not None
                    ):
                        raise ValueError("adjacent figure target must be an ungrouped caption")
                    if not _caption_is_geometrically_adjacent(
                        block.source_page_bbox, caption.source_page_bbox
                    ):
                        raise ValueError("adjacent figure caption does not meet geometry rule")
                    if block.caption_block_id in adjacent_caption_ids:
                        raise ValueError("one caption cannot be linked to multiple figures")
                    adjacent_caption_ids.add(cast(str, block.caption_block_id))
                elif block.figure_group_id is not None or block.caption_block_id is not None:
                    raise ValueError("unlinked figures must not carry association IDs")
            elif isinstance(block, MarkerTextBlock) and block.figure_group_id is not None:
                figure_for_caption = groups_by_id.get(block.figure_group_id)
                if (
                    figure_for_caption is None
                    or figure_for_caption.caption_block_id != block.block_id
                ):
                    raise ValueError("caption block has an unknown FigureGroup binding")
            elif isinstance(block, MarkerTextBlock) and block.table_group_id is not None:
                table_for_block = table_groups_by_id.get(block.table_group_id)
                expected_block_id = (
                    table_for_block.table_block_id
                    if table_for_block is not None and block.marker_block_type == "Table"
                    else (table_for_block.caption_block_id if table_for_block is not None else None)
                )
                if table_for_block is None or expected_block_id != block.block_id:
                    raise ValueError("block has an unknown TableGroup binding")
        return self


class MarkerNativeDocument(_FrozenRecord):
    parser_version: Literal["marker-native-json.v2"] = MARKER_NATIVE_PARSER_VERSION
    pages: tuple[MarkerPage, ...] = Field(min_length=1, max_length=10_000)

    @model_validator(mode="after")
    def _document_ids_and_order_are_unique(self) -> MarkerNativeDocument:
        indexes = [page.page_index for page in self.pages]
        if len(indexes) != len(set(indexes)):
            raise ValueError("document contains duplicate page indexes")
        if indexes != sorted(indexes):
            raise ValueError("Marker pages must be in ascending source-page order")
        block_ids = [
            item
            for page in self.pages
            for block in page.blocks
            for item in (block.block_id, *block.nested_source_block_ids)
        ]
        page_and_group_ids: list[str] = []
        for page in self.pages:
            page_and_group_ids.append(page.page_block_id)
            page_and_group_ids.extend(group.group_id for group in page.figure_groups)
            page_and_group_ids.extend(group.group_id for group in page.table_groups)
            page_and_group_ids.extend(group.group_id for group in page.list_groups)
            page_and_group_ids.extend(group.group_id for group in page.ambiguous_figure_groups)
            page_and_group_ids.extend(group.group_id for group in page.ambiguous_table_groups)
        all_ids = [*page_and_group_ids, *block_ids]
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("document contains duplicate block IDs")
        return self


_SUPPORTED_NODE_KEYS = frozenset(
    {
        "id",
        "block_type",
        "html",
        "polygon",
        "bbox",
        "children",
        "section_hierarchy",
        "images",
    }
)
_TEXT_TYPES: dict[str, MarkerTextKind] = {
    "Text": MarkerTextKind.text,
    "PageHeader": MarkerTextKind.text,
    "PageFooter": MarkerTextKind.text,
    "Footnote": MarkerTextKind.text,
    "SectionHeader": MarkerTextKind.heading,
    "ListItem": MarkerTextKind.text,
    "ListGroup": MarkerTextKind.text,
    "Line": MarkerTextKind.text,
    "Equation": MarkerTextKind.text,
    "ChemicalBlock": MarkerTextKind.text,
    "TableOfContents": MarkerTextKind.text,
    "Form": MarkerTextKind.text,
    "Table": MarkerTextKind.text,
}
_BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "blockquote",
        "dd",
        "div",
        "dl",
        "dt",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "td",
        "th",
        "tr",
    }
)
_DROP_CONTENT_TAGS = frozenset({"script", "style", "template", "noscript"})
_VOID_TAGS = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input"})


class _ReadableHTML(HTMLParser):
    """Collect visible text without carrying markup, attributes, or active content."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._dropped_tag_depth = 0
        self._row_has_cell = False
        self.table_structure_supported = True
        self.table_count = 0
        self.table_row_count = 0
        self.table_cell_count = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self.table_count += 1
            if self.table_count > 1:
                self.table_structure_supported = False
        if tag in {"td", "th"} and any(
            name in {"rowspan", "colspan"} and value != "1" for name, value in attrs
        ):
            self.table_structure_supported = False
        if tag in _DROP_CONTENT_TAGS:
            self._dropped_tag_depth += 1
            return
        if self._dropped_tag_depth:
            return
        if tag == "tr":
            self.table_row_count += 1
            self._append_newline()
            self._row_has_cell = False
            return
        if tag in {"td", "th"}:
            self.table_cell_count += 1
            if self._row_has_cell:
                self.parts.append(" | ")
            self._row_has_cell = True
            return
        if tag in _BLOCK_TAGS or tag in {"br", "hr"}:
            self._append_newline()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in _DROP_CONTENT_TAGS:
            if self._dropped_tag_depth:
                self._dropped_tag_depth -= 1
            return
        if self._dropped_tag_depth:
            return
        if tag == "tr":
            self._append_newline()
            self._row_has_cell = False
            return
        if tag in {"td", "th"}:
            return
        if tag in _BLOCK_TAGS:
            self._append_newline()

    def _append_newline(self) -> None:
        if not self.parts or not self.parts[-1].endswith("\n"):
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.table_count and "|" in data:
            self.table_structure_supported = False
        if not self._dropped_tag_depth:
            self.parts.append(data)


class _FlattenedListHTML(_ReadableHTML):
    """Reject structure that cannot be retained as one plain text block."""

    unrepresented_structure = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"content-ref", "img", "table", "svg", "math"}:
            self.unrepresented_structure = True
        if tag in {
            "iframe",
            "object",
            "embed",
            "video",
            "audio",
            "canvas",
        }:
            raise MarkerNativeParseError("flattened ListGroup contains unrepresented structure")
        super().handle_starttag(tag, attrs)


def parse_marker_native_json(
    source: str | bytes | Mapping[str, Any],
    *,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> MarkerNativeDocument:
    """Parse supported Marker 2.0 page/block JSON without guessing missing data.

    Supported pages contain readable text, conservatively flattened tables, grouped
    figures, and standalone figures. A figure without a native caption can link
    to a caption when page geometry gives a unique adjacent match. Figure bytes
    are retained along with a raw-byte SHA-256 digest.
    """

    if type(max_image_bytes) is not int or max_image_bytes < 1:
        raise ValueError("max_image_bytes must be a positive integer")
    payload = _load_source(source)
    if payload.get("block_type") != "Document":
        raise MarkerNativeParseError("native Marker root must be a Document block")
    if set(payload) != {"block_type", "children"}:
        raise MarkerNativeParseError("unsupported Marker Document shape")
    raw_pages = payload.get("children")
    if not isinstance(raw_pages, list) or not raw_pages:
        raise MarkerNativeParseError("Marker Document must contain at least one Page")
    pages = tuple(_parse_page(raw_page, max_image_bytes=max_image_bytes) for raw_page in raw_pages)
    return MarkerNativeDocument(pages=pages)


def _load_source(source: str | bytes | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(source, str | bytes):
        try:
            payload = json.loads(
                source,
                object_pairs_hook=_object_without_duplicate_keys,
                parse_constant=_reject_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MarkerNativeParseError("input is not valid Marker JSON") from exc
    elif isinstance(source, Mapping):
        payload = dict(source)
    else:
        raise MarkerNativeParseError("input must be JSON text, bytes, or a mapping")
    if not isinstance(payload, dict):
        raise MarkerNativeParseError("native Marker JSON root must be an object")
    return payload


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise MarkerNativeParseError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise MarkerNativeParseError(f"non-finite JSON number is unsupported: {value}")


def _parse_page(raw: Any, *, max_image_bytes: int) -> MarkerPage:
    node = _require_node(raw, "Page")
    _check_allowed_keys(node, "Page")
    if not isinstance(node.get("children"), list):
        raise MarkerNativeParseError("Page children must be an array")
    page_id = _required_id(node)
    match = _PAGE_ID.fullmatch(page_id)
    if match is None:
        raise MarkerNativeParseError("Page ID does not expose a source page index")
    page_index = int(match.group("page_index"))
    page_bbox = _parse_bbox(node.get("bbox"), "Page")
    _validate_empty_images(node, "Page")
    blocks: list[MarkerBlock] = []
    groups: list[MarkerFigureGroup] = []
    ambiguous_groups: list[MarkerAmbiguousFigureGroup] = []
    table_groups: list[MarkerTableGroup] = []
    ambiguous_table_groups: list[MarkerAmbiguousTableGroup] = []
    list_groups: list[MarkerListGroup] = []
    seen_ids = {page_id}
    reading_order = 0
    for child in node["children"]:
        if not isinstance(child, dict):
            raise MarkerNativeParseError("Page children must be Marker block objects")
        block_type = child.get("block_type")
        if block_type in {"FigureGroup", "PictureGroup"}:
            figure_group, group_blocks = _parse_figure_group(
                child,
                page_index=page_index,
                first_reading_order=reading_order,
                max_image_bytes=max_image_bytes,
                seen_ids=seen_ids,
            )
            if isinstance(figure_group, MarkerAmbiguousFigureGroup):
                ambiguous_groups.append(figure_group)
            else:
                groups.append(figure_group)
            blocks.extend(group_blocks)
            reading_order += len(child["children"])
        elif block_type == "TableGroup":
            table_group, group_blocks = _parse_table_group(
                child,
                page_index=page_index,
                first_reading_order=reading_order,
                seen_ids=seen_ids,
            )
            if isinstance(table_group, MarkerAmbiguousTableGroup):
                ambiguous_table_groups.append(table_group)
            else:
                table_groups.append(table_group)
            blocks.extend(group_blocks)
            reading_order += len(child["children"])
        elif block_type == "ListGroup":
            list_group, group_blocks = _parse_list_group(
                child,
                page_index=page_index,
                first_reading_order=reading_order,
                seen_ids=seen_ids,
            )
            if list_group is not None:
                list_groups.append(list_group)
            blocks.extend(group_blocks)
            reading_order += len(group_blocks)
        elif block_type in {"Figure", "Picture", "Diagram"}:
            figure_block = _parse_figure_block(
                child,
                page_index=page_index,
                reading_order=reading_order,
                marker_block_type=cast(Literal["Figure", "Picture", "Diagram"], block_type),
                group_id=None,
                caption_id=None,
                max_image_bytes=max_image_bytes,
                seen_ids=seen_ids,
            )
            blocks.append(figure_block)
            reading_order += 1
        else:
            text_block = _parse_text_block(
                child,
                page_index=page_index,
                reading_order=reading_order,
                figure_group_id=None,
                table_group_id=None,
                seen_ids=seen_ids,
            )
            blocks.append(text_block)
            reading_order += 1
    blocks = _associate_figures_with_adjacent_captions(
        blocks,
        page_bbox=page_bbox,
        excluded_ids={member for group in ambiguous_groups for member in group.child_block_ids}
        | {member for group in ambiguous_table_groups for member in group.child_block_ids},
    )
    return MarkerPage(
        page_block_id=page_id,
        page_index=page_index,
        source_page_bbox=page_bbox,
        blocks=tuple(blocks),
        figure_groups=tuple(groups),
        table_groups=tuple(table_groups),
        list_groups=tuple(list_groups),
        ambiguous_figure_groups=tuple(ambiguous_groups),
        ambiguous_table_groups=tuple(ambiguous_table_groups),
    )


def _parse_figure_group(
    raw: dict[str, Any],
    *,
    page_index: int,
    first_reading_order: int,
    max_image_bytes: int,
    seen_ids: set[str],
) -> tuple[MarkerFigureGroup | MarkerAmbiguousFigureGroup, tuple[MarkerBlock, ...]]:
    group_type = raw.get("block_type")
    if group_type not in {"FigureGroup", "PictureGroup"}:
        raise MarkerNativeParseError("unsupported figure group type")
    figure_type = "Picture" if group_type == "PictureGroup" else "Figure"
    node = _require_node(raw, group_type)
    _check_allowed_keys(node, "FigureGroup")
    _validate_empty_images(node, "FigureGroup")
    group_id = _claim_id(_required_id(node), seen_ids)
    group_bbox = _parse_bbox(node.get("bbox"), "FigureGroup")
    children = node.get("children")
    if not isinstance(children, list) or not children:
        raise MarkerNativeParseError("FigureGroup must contain a Figure")
    by_type: dict[str, dict[str, Any]] = {}
    footnote_nodes: list[dict[str, Any]] = []
    caption_nodes: list[dict[str, Any]] = []
    references: list[MarkerGroupReference] = []
    for ordinal, child in enumerate(children):
        if not isinstance(child, dict):
            raise MarkerNativeParseError("FigureGroup children must be Marker block objects")
        child_type = child.get("block_type")
        if child_type == "Reference":
            reference = _require_node(child, "Reference")
            _check_allowed_keys(reference, "Reference")
            _validate_empty_images(reference, "Reference")
            reference_id = _required_id(reference)
            if reference.get("children") not in (None, []) or not re.fullmatch(
                rf"/page/{page_index}/Reference/[0-9]+", reference_id
            ):
                raise MarkerNativeParseError("group Reference must be a same-page leaf")
            _inert_navigation_values(reference["html"], tag="span", attribute="id", container=False)
            reference_box = _parse_bbox(reference.get("bbox"), "Reference")
            _ensure_bbox_contains(group_bbox, reference_box, "group must contain its Reference")
            references.append(MarkerGroupReference(
                block_id=_claim_id(reference_id, seen_ids), page_index=page_index,
                source_page_bbox=reference_box, reading_order_index=first_reading_order + ordinal,
                raw_html=reference["html"],
            ))
        elif child_type == "Footnote":
            footnote_nodes.append(child)
        elif child_type == "Caption":
            caption_nodes.append(child)
        elif isinstance(child_type, str) and child_type == figure_type:
            if child_type in by_type:
                raise MarkerNativeParseError("FigureGroup may contain only one Figure and Caption")
            by_type[child_type] = child
        else:
            raise MarkerNativeParseError("FigureGroup contains an unsupported child block")
    if references:
        if _inert_navigation_values(node["html"], tag="content-ref", attribute="src", container=True) != tuple(
            _required_id(child) for child in children
        ):
            raise MarkerNativeParseError("group Reference membership differs from parent HTML")
    if figure_type not in by_type:
        raise MarkerNativeParseError("FigureGroup must contain a Figure")
    if len(caption_nodes) > 1:
        parsed_children: list[MarkerBlock] = []
        for offset, child in enumerate(children):
            if child["block_type"] == "Reference":
                continue
            if child["block_type"] == figure_type:
                parsed_children.append(
                    _parse_figure_block(
                        child,
                        page_index=page_index,
                        reading_order=first_reading_order + offset,
                        marker_block_type=cast(
                            Literal["Figure", "Picture", "Diagram"], figure_type
                        ),
                        group_id=None,
                        caption_id=None,
                        max_image_bytes=max_image_bytes,
                        seen_ids=seen_ids,
                    )
                )
            else:
                parsed_children.append(
                    _parse_text_block(
                        child,
                        page_index=page_index,
                        reading_order=first_reading_order + offset,
                        figure_group_id=None,
                        table_group_id=None,
                        seen_ids=seen_ids,
                    )
                )
        return MarkerAmbiguousFigureGroup(
            group_id=group_id,
            marker_block_type=cast(Literal["FigureGroup", "PictureGroup"], group_type),
            page_index=page_index,
            source_page_bbox=group_bbox,
            reading_order_index=first_reading_order,
            figure_block_id=_required_id(by_type[figure_type]),
            caption_block_ids=tuple(_required_id(child) for child in caption_nodes),
            footnote_block_ids=tuple(_required_id(child) for child in footnote_nodes),
            child_block_ids=tuple(_required_id(child) for child in children),
            inert_references=tuple(references),
        ), tuple(parsed_children)
    if caption_nodes:
        by_type["Caption"] = caption_nodes[0]
    figure_raw = by_type[figure_type]
    figure_id = _required_id(figure_raw)
    caption_raw = by_type.get("Caption")
    caption_id = _required_id(caption_raw) if caption_raw is not None else None
    figure_order = children.index(figure_raw) + first_reading_order
    caption_order = (
        children.index(caption_raw) + first_reading_order if caption_raw is not None else None
    )
    figure_block = _parse_figure_block(
        figure_raw,
        page_index=page_index,
        reading_order=figure_order,
        marker_block_type=cast(Literal["Figure", "Picture", "Diagram"], figure_type),
        group_id=group_id if caption_id is not None else None,
        caption_id=caption_id,
        max_image_bytes=max_image_bytes,
        seen_ids=seen_ids,
    )
    parsed_by_id: dict[str, MarkerBlock] = {figure_id: figure_block}
    if caption_raw is not None and caption_order is not None:
        caption_block = _parse_text_block(
            caption_raw,
            page_index=page_index,
            reading_order=caption_order,
            figure_group_id=group_id,
            table_group_id=None,
            seen_ids=seen_ids,
        )
        if not isinstance(caption_block, (MarkerTextBlock, MarkerEmptyBlock)):
            raise MarkerNativeParseError("FigureGroup caption block has an unsupported shape")
        parsed_by_id[caption_block.block_id] = caption_block
    footnote_ids: list[str] = []
    for child in footnote_nodes:
        footnote_id = _required_id(child)
        footnote_block = _parse_text_block(
            child,
            page_index=page_index,
            reading_order=children.index(child) + first_reading_order,
            figure_group_id=None,
            table_group_id=None,
            seen_ids=seen_ids,
        )
        if not isinstance(footnote_block, (MarkerTextBlock, MarkerEmptyBlock)):
            raise MarkerNativeParseError("FigureGroup Footnote has an unsupported shape")
        parsed_by_id[footnote_id] = footnote_block
        footnote_ids.append(footnote_id)
    ordered_blocks = tuple(parsed_by_id[child["id"]] for child in children
                           if child["block_type"] != "Reference")
    group = MarkerFigureGroup(
        group_id=group_id,
        page_index=page_index,
        source_page_bbox=group_bbox,
        reading_order_index=first_reading_order,
        figure_block_id=figure_id,
        caption_block_id=caption_id,
        footnote_block_ids=tuple(footnote_ids),
        inert_references=tuple(references),
    )
    return group, ordered_blocks


def _parse_table_group(
    raw: dict[str, Any],
    *,
    page_index: int,
    first_reading_order: int,
    seen_ids: set[str],
) -> tuple[MarkerTableGroup | MarkerAmbiguousTableGroup, tuple[MarkerBlock, ...]]:
    node = _require_node(raw, "TableGroup")
    _check_allowed_keys(node, "TableGroup")
    _validate_empty_images(node, "TableGroup")
    group_id = _claim_id(_required_id(node), seen_ids)
    group_bbox = _parse_bbox(node.get("bbox"), "TableGroup")
    children = node.get("children")
    if not isinstance(children, list) or not children:
        raise MarkerNativeParseError("TableGroup must contain one Table and one Caption")
    by_type: dict[str, dict[str, Any]] = {}
    footnote_nodes: list[dict[str, Any]] = []
    caption_nodes: list[dict[str, Any]] = []
    for child in children:
        if not isinstance(child, dict):
            raise MarkerNativeParseError("TableGroup children must be Marker block objects")
        child_type = child.get("block_type")
        if child_type == "Footnote":
            footnote_nodes.append(child)
        elif child_type == "Caption":
            caption_nodes.append(child)
        elif child_type == "Table":
            if child_type in by_type:
                raise MarkerNativeParseError("TableGroup may contain only one Table and Caption")
            by_type[child_type] = child
        else:
            raise MarkerNativeParseError("TableGroup contains an unsupported child block")
    if len(caption_nodes) > 1 and "Table" in by_type:
        child_ids = tuple(_required_id(child) for child in children)
        references = _InertNavigationHTML(tag="content-ref", attribute="src", container=False)
        references.feed(node["html"])
        references.close()
        if not references.valid or references.open or tuple(references.values) != child_ids:
            raise MarkerNativeParseError("ambiguous TableGroup HTML must retain exact child membership")
        parsed_children: list[MarkerBlock] = []
        for offset, child in enumerate(children):
            parsed_children.append(
                _parse_text_block(
                    child,
                    page_index=page_index,
                    reading_order=first_reading_order + offset,
                    figure_group_id=None,
                    table_group_id=None,
                    seen_ids=seen_ids,
                )
            )
        return MarkerAmbiguousTableGroup(
            group_id=group_id,
            page_index=page_index,
            source_page_bbox=group_bbox,
            reading_order_index=first_reading_order,
            table_block_id=_required_id(by_type["Table"]),
            caption_block_ids=tuple(_required_id(child) for child in caption_nodes),
            footnote_block_ids=tuple(_required_id(child) for child in footnote_nodes),
            child_block_ids=child_ids,
        ), tuple(parsed_children)
    if caption_nodes:
        by_type["Caption"] = caption_nodes[0]
    if "Table" not in by_type or (not caption_nodes and not footnote_nodes):
        raise MarkerNativeParseError("supported TableGroup requires one Table and Caption or Footnote")
    if not caption_nodes:
        references = _InertNavigationHTML(tag="content-ref", attribute="src", container=False)
        references.feed(node["html"])
        references.close()
        if (
            not references.valid or references.open
            or tuple(references.values) != tuple(_required_id(child) for child in children)
        ):
            raise MarkerNativeParseError("captionless TableGroup HTML must retain exact child membership")
    table_raw = by_type["Table"]
    caption_raw = by_type.get("Caption")
    table_id = _required_id(table_raw)
    caption_id = _required_id(caption_raw) if caption_raw is not None else None
    table_order = children.index(table_raw) + first_reading_order
    table_block = _parse_text_block(
        table_raw,
        page_index=page_index,
        reading_order=table_order,
        figure_group_id=None,
        table_group_id=group_id,
        seen_ids=seen_ids,
    )
    caption_block = (
        _parse_text_block(
            caption_raw,
            page_index=page_index,
            reading_order=children.index(caption_raw) + first_reading_order,
            figure_group_id=None,
            table_group_id=group_id,
            seen_ids=seen_ids,
        )
        if caption_raw is not None else None
    )
    if not isinstance(table_block, (MarkerTextBlock, MarkerEmptyBlock)):
        raise MarkerNativeParseError("TableGroup table block has an unsupported shape")
    if caption_block is not None and not isinstance(caption_block, (MarkerTextBlock, MarkerEmptyBlock)):
        raise MarkerNativeParseError("TableGroup caption block has an unsupported shape")
    parsed_by_id: dict[str, MarkerBlock] = {table_id: table_block}
    if caption_id is not None and caption_block is not None:
        parsed_by_id[caption_id] = caption_block
    footnote_ids: list[str] = []
    for child in footnote_nodes:
        footnote_id = _required_id(child)
        footnote_block = _parse_text_block(
            child,
            page_index=page_index,
            reading_order=children.index(child) + first_reading_order,
            figure_group_id=None,
            table_group_id=None,
            seen_ids=seen_ids,
        )
        if not isinstance(footnote_block, (MarkerTextBlock, MarkerEmptyBlock)):
            raise MarkerNativeParseError("TableGroup Footnote has an unsupported shape")
        parsed_by_id[footnote_id] = footnote_block
        footnote_ids.append(footnote_id)
    ordered_blocks = tuple(parsed_by_id[child["id"]] for child in children)
    group = MarkerTableGroup(
        group_id=group_id,
        page_index=page_index,
        source_page_bbox=group_bbox,
        reading_order_index=first_reading_order,
        table_block_id=table_id,
        caption_block_id=caption_id,
        footnote_block_ids=tuple(footnote_ids),
    )
    return group, ordered_blocks


def _parse_list_group(
    raw: dict[str, Any],
    *,
    page_index: int,
    first_reading_order: int,
    seen_ids: set[str],
) -> tuple[MarkerListGroup | None, tuple[MarkerBlock, ...]]:
    node = _require_node(raw, "ListGroup")
    _check_allowed_keys(node, "ListGroup")
    _validate_empty_images(node, "ListGroup")
    children = node.get("children")
    if not isinstance(children, list):
        raise MarkerNativeParseError("ListGroup children must be an array")
    if not children:
        reader = _FlattenedListHTML()
        reader.feed(node["html"])
        reader.close()
        block = _parse_text_block(
            node,
            page_index=page_index,
            reading_order=first_reading_order,
            figure_group_id=None,
            table_group_id=None,
            seen_ids=seen_ids,
        )
        if not isinstance(block, MarkerTextBlock):
            raise MarkerNativeParseError("flattened ListGroup requires readable native HTML")
        if reader.unrepresented_structure:
            raise MarkerUnrepresentedListError(
                "flattened ListGroup contains unrepresented structure", page_index=page_index,
            )
        return None, (block,)
    group_id = _claim_id(_required_id(node), seen_ids)
    group_bbox = _parse_bbox(node.get("bbox"), "ListGroup")
    blocks: list[MarkerBlock] = []
    for offset, child in enumerate(children):
        if not isinstance(child, dict) or child.get("block_type") != "ListItem":
            raise MarkerNativeParseError("ListGroup may contain only ListItem blocks")
        blocks.append(
            _parse_text_block(
                child,
                page_index=page_index,
                reading_order=first_reading_order + offset,
                figure_group_id=None,
                table_group_id=None,
                seen_ids=seen_ids,
            )
        )
    group = MarkerListGroup(
        group_id=group_id,
        page_index=page_index,
        source_page_bbox=group_bbox,
        reading_order_index=first_reading_order,
        item_block_ids=tuple(_required_id(child) for child in children),
    )
    return group, tuple(blocks)


class _InertNavigationHTML(HTMLParser):
    """Validate empty navigation nodes without resolving or interpreting targets."""

    def __init__(self, *, tag: str, attribute: str, container: bool) -> None:
        super().__init__(convert_charrefs=True)
        self.tag = tag
        self.attribute = attribute
        self.container = container
        self.open = False
        self.valid = True
        self.values: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != self.tag:
            if self.open or not self.container:
                self.valid = False
            return
        if (
            self.open
            or len(attrs) != 1
            or attrs[0][0] != self.attribute
            or not isinstance(attrs[0][1], str)
            or not attrs[0][1].strip()
            or len(attrs[0][1]) > 1_000
            or any(ord(c) < 32 or ord(c) == 127 for c in attrs[0][1])
        ):
            self.valid = False
            return
        self.values.append(attrs[0][1])
        self.open = True

    def handle_endtag(self, tag: str) -> None:
        if tag == self.tag:
            if not self.open:
                self.valid = False
            self.open = False
        elif self.open or not self.container:
            self.valid = False

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == self.tag or self.open or not self.container:
            self.valid = False

    def handle_data(self, data: str) -> None:
        if data.strip() and (self.open or not self.container):
            self.valid = False

    def handle_comment(self, data: str) -> None:
        if self.open or not self.container:
            self.valid = False

    def handle_decl(self, decl: str) -> None:
        self.handle_comment(decl)

    def handle_pi(self, data: str) -> None:
        self.handle_comment(data)

    def unknown_decl(self, data: str) -> None:
        self.handle_comment(data)


def _inert_navigation_values(
    html: str, *, tag: str, attribute: str, container: bool
) -> tuple[str, ...]:
    reader = _InertNavigationHTML(tag=tag, attribute=attribute, container=container)
    reader.feed(html)
    reader.close()
    if not reader.valid or reader.open or (not container and len(reader.values) != 1):
        raise MarkerNativeParseError("Table Reference requires an empty inert navigation anchor")
    return tuple(reader.values)


_CONTENTS_LINE_MARKUP = re.compile(
    r'(?:[^<>]|<b>[^<>]+</b>|<a href="#page-[0-9]+-[0-9]+">[^<>]+</a>)+'
)


def _parse_text_block(
    raw: dict[str, Any],
    *,
    page_index: int,
    reading_order: int,
    figure_group_id: str | None,
    table_group_id: str | None,
    seen_ids: set[str],
) -> MarkerTextBlock | MarkerEmptyBlock:
    block_type = raw.get("block_type")
    if not isinstance(block_type, str):
        raise MarkerNativeParseError("Marker block type must be a string")
    kind = MarkerTextKind.caption if block_type == "Caption" else _TEXT_TYPES.get(block_type)
    if kind is None:
        raise MarkerNativeParseError(f"unsupported Marker block type: {block_type!r}")
    node = _require_node(raw, block_type)
    _check_allowed_keys(node, str(block_type))
    _validate_empty_images(node, str(block_type))
    block_id = _claim_id(_required_id(node), seen_ids)
    source_page_bbox = _parse_bbox(node.get("bbox"), str(block_type))
    text = _html_to_text(node["html"])
    nested_ids: list[str] = []
    nested_bboxes: list[BoundingBox] = []
    children = node.get("children")
    if block_type == "Table" or (
        block_type == "TableOfContents" and children not in (None, [])
    ):
        if not isinstance(children, list):
            raise MarkerNativeParseError(f"{block_type} children must be an array")
        printed_toc_lines = (
            block_type == "TableOfContents"
            and node["html"].strip() == "<p></p>"
            and all(isinstance(child, dict) and child.get("block_type") == "Line" for child in children)
        )
        line_text: list[str] = []
        reference_ids: list[str] = []
        for child in children:
            if isinstance(child, dict) and child.get("block_type") == "Reference":
                reference = _require_node(child, "Reference")
                _check_allowed_keys(reference, "Reference")
                _validate_empty_images(reference, "Reference")
                reference_id = _required_id(reference)
                if reference.get("children") not in (None, []) or not re.fullmatch(
                    rf"/page/{page_index}/Reference/[0-9]+", reference_id
                ):
                    raise MarkerNativeParseError(f"{block_type} Reference must be a same-page leaf")
                _inert_navigation_values(
                    reference["html"], tag="span", attribute="id", container=False
                )
                reference_box = _parse_bbox(reference.get("bbox"), "Reference")
                _ensure_bbox_contains(
                    source_page_bbox, reference_box, f"{block_type} must contain its Reference"
                )
                nested_ids.append(_claim_id(reference_id, seen_ids))
                nested_bboxes.append(reference_box)
                reference_ids.append(reference_id)
                continue
            if block_type == "TableOfContents" and not printed_toc_lines:
                raise MarkerNativeParseError("TableOfContents children must be inert Reference anchors or printed lines")
            if not isinstance(child, dict) or child.get("block_type") != "Line":
                raise MarkerNativeParseError(
                    "Table children must be Line blocks or inert Reference anchors"
                )
            line = _require_node(child, "Line")
            _check_allowed_keys(line, "Line")
            if line.get("children") not in (None, []):
                raise MarkerNativeParseError("Line blocks must not have children")
            _validate_empty_images(line, "Line")
            line_id = _required_id(line)
            line_box = _parse_bbox(line.get("bbox"), "Line")
            if printed_toc_lines:
                if not re.fullmatch(rf"/page/{page_index}/Line/[0-9]+", line_id):
                    raise MarkerNativeParseError("Printed contents Line must be a same-page leaf")
                if not _CONTENTS_LINE_MARKUP.fullmatch(line["html"]):
                    raise MarkerNativeParseError("Printed contents Line has unsupported markup")
                _ensure_bbox_contains(source_page_bbox, line_box, "Contents must contain its printed line")
                if line_box.x0 == line_box.x1 or line_box.y0 == line_box.y1:
                    raise MarkerNativeParseError("Printed contents Line must have positive area")
            nested_ids.append(_claim_id(line_id, seen_ids))
            nested_bboxes.append(line_box)
            readable_line = _html_to_text(line["html"])
            if printed_toc_lines and not readable_line:
                raise MarkerNativeParseError("Printed contents Line must contain readable text")
            if readable_line:
                line_text.append(readable_line)
        if reference_ids and _inert_navigation_values(
            node["html"], tag="content-ref", attribute="src", container=True
        ) != tuple(reference_ids):
            raise MarkerNativeParseError(f"{block_type} Reference membership differs from parent HTML")
        if not text:
            text = "\n".join(line_text)
    elif children not in (None, []):
        raise MarkerNativeParseError(f"{block_type} blocks must not have children")
    if not text:
        return MarkerEmptyBlock(
            block_id=block_id,
            page_index=page_index,
            source_page_bbox=source_page_bbox,
            reading_order_index=reading_order,
            marker_block_type=block_type,
            nested_source_block_ids=tuple(nested_ids),
            nested_source_bboxes=tuple(nested_bboxes),
        )
    table_structure_supported = None
    if block_type == "Table":
        html_reader = _ReadableHTML()
        html_reader.feed(node["html"])
        html_reader.close()
        table_structure_supported = (
            html_reader.table_structure_supported
            and html_reader.table_count == 1
            and html_reader.table_row_count > 0
            and html_reader.table_cell_count > 0
        )
    return MarkerTextBlock(
        block_id=block_id,
        page_index=page_index,
        source_page_bbox=source_page_bbox,
        reading_order_index=reading_order,
        kind=cast(Literal["text", "heading", "caption"], kind),
        marker_block_type=block_type,
        text=text,
        figure_group_id=figure_group_id,
        table_group_id=table_group_id,
        table_html=node["html"] if block_type == "Table" else None,
        table_structure_supported=table_structure_supported,
        nested_source_block_ids=tuple(nested_ids),
        nested_source_bboxes=tuple(nested_bboxes),
    )


def _parse_figure_block(
    raw: dict[str, Any],
    *,
    page_index: int,
    reading_order: int,
    marker_block_type: str,
    group_id: str | None,
    caption_id: str | None,
    max_image_bytes: int,
    seen_ids: set[str],
) -> MarkerFigureBlock:
    node = _require_node(raw, marker_block_type)
    _check_allowed_keys(node, marker_block_type)
    if node.get("children") not in (None, []):
        raise MarkerNativeParseError(f"{marker_block_type} blocks must not have children")
    figure_id = _claim_id(_required_id(node), seen_ids)
    images = node.get("images")
    if not isinstance(images, dict) or set(images) != {figure_id}:
        raise MarkerNativeParseError(
            f"{marker_block_type} images must contain exactly its own image"
        )
    encoded = images[figure_id]
    if not isinstance(encoded, str) or not encoded:
        raise MarkerNativeParseError(f"{marker_block_type} image must be a non-empty base64 string")
    maximum_encoded_length = 4 * ((max_image_bytes + 2) // 3)
    if len(encoded) > maximum_encoded_length:
        raise MarkerNativeParseError(f"{marker_block_type} image exceeds the configured size limit")
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise MarkerNativeParseError(f"{marker_block_type} image must be valid base64") from exc
    if not image_bytes:
        raise MarkerNativeParseError(f"{marker_block_type} image must decode to non-empty bytes")
    if len(image_bytes) > max_image_bytes:
        raise MarkerNativeParseError(f"{marker_block_type} image exceeds the configured size limit")
    if base64.b64encode(image_bytes).decode("ascii") != encoded:
        raise MarkerNativeParseError(
            f"{marker_block_type} image must use canonical base64 encoding"
        )
    image_format = _validate_image_bytes(image_bytes)
    return MarkerFigureBlock(
        block_id=figure_id,
        marker_block_type=cast(Literal["Figure", "Picture", "Diagram"], marker_block_type),
        page_index=page_index,
        source_page_bbox=_parse_bbox(node.get("bbox"), "Figure"),
        reading_order_index=reading_order,
        figure_group_id=group_id,
        caption_block_id=caption_id,
        caption_association="figure_group" if group_id is not None else "unlinked",
        image_bytes=image_bytes,
        image_sha256=f"sha256:{hashlib.sha256(image_bytes).hexdigest()}",
        image_format=image_format,
    )


def _require_node(value: Any, expected_type: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise MarkerNativeParseError(f"{expected_type} must be a Marker block object")
    if value.get("block_type") != expected_type:
        raise MarkerNativeParseError(f"expected a {expected_type} block")
    required = {"id", "block_type", "bbox", "children", "html"}
    missing = required - set(value)
    if missing:
        raise MarkerNativeParseError(
            f"{expected_type} block is missing required fields: {', '.join(sorted(missing))}"
        )
    if not isinstance(value["html"], str):
        raise MarkerNativeParseError(f"{expected_type} block HTML must be a string")
    return value


def _check_allowed_keys(node: dict[str, Any], context: str) -> None:
    if any(not isinstance(key, str) for key in node):
        raise MarkerNativeParseError(f"{context} field names must be strings")
    extra = set(node) - _SUPPORTED_NODE_KEYS
    if extra:
        raise MarkerNativeParseError(f"unsupported {context} fields: {', '.join(sorted(extra))}")


def _parse_bbox(value: Any, context: str) -> BoundingBox:
    if (
        not isinstance(value, list | tuple)
        or len(value) != 4
        or any(
            isinstance(coordinate, bool) or not isinstance(coordinate, int | float)
            for coordinate in value
        )
    ):
        raise MarkerNativeParseError(f"{context} bbox must contain four numeric coordinates")
    try:
        return BoundingBox(
            x0=float(value[0]),
            y0=float(value[1]),
            x1=float(value[2]),
            y1=float(value[3]),
        )
    except (TypeError, ValueError) as exc:
        raise MarkerNativeParseError(f"{context} bbox is invalid: {exc}") from exc


def _bbox_within_page(box: BoundingBox, page: BoundingBox) -> bool:
    return box.x0 >= page.x0 and box.y0 >= page.y0 and box.x1 <= page.x1 and box.y1 <= page.y1


def _ensure_bbox_contains(container: BoundingBox, contained: BoundingBox, message: str) -> None:
    if (
        container.x0 > contained.x0
        or container.y0 > contained.y0
        or container.x1 < contained.x1
        or container.y1 < contained.y1
    ):
        raise MarkerNativeParseError(message)


def _validate_image_bytes(payload: bytes) -> Literal["png", "jpg"]:
    if payload.startswith(_PNG_SIGNATURE):
        return _validate_png(payload)
    if payload.startswith(b"\xff\xd8"):
        return _validate_jpeg(payload)
    raise MarkerNativeParseError("figure image has an unsupported format; expected PNG or JPEG")


def _validate_png(payload: bytes) -> Literal["png"]:
    offset = len(_PNG_SIGNATURE)
    dimensions: tuple[int, int] | None = None
    saw_idat = False
    while offset < len(payload):
        if len(payload) - offset < 12:
            raise MarkerNativeParseError("figure PNG image is malformed")
        chunk_length = struct.unpack_from(">I", payload, offset)[0]
        chunk_type = payload[offset + 4 : offset + 8]
        data_start = offset + 8
        data_end = data_start + chunk_length
        chunk_end = data_end + 4
        if chunk_end > len(payload):
            raise MarkerNativeParseError("figure PNG image is malformed")
        chunk_data = payload[data_start:data_end]
        expected_crc = struct.unpack_from(">I", payload, data_end)[0]
        actual_crc = zlib.crc32(chunk_data, zlib.crc32(chunk_type)) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise MarkerNativeParseError("figure PNG image is malformed")
        if dimensions is None:
            if chunk_type != b"IHDR" or chunk_length != 13:
                raise MarkerNativeParseError("figure PNG image is malformed")
            width, height, bit_depth, color_type, compression, filter_method, interlace = (
                struct.unpack(">IIBBBBB", chunk_data)
            )
            valid_depths = {
                0: {1, 2, 4, 8, 16},
                2: {8, 16},
                3: {1, 2, 4, 8},
                4: {8, 16},
                6: {8, 16},
            }
            if (
                width == 0
                or height == 0
                or width * height > MAX_FIGURE_IMAGE_PIXELS
                or bit_depth not in valid_depths.get(color_type, set())
                or compression != 0
                or filter_method != 0
                or interlace not in {0, 1}
            ):
                raise MarkerNativeParseError("figure PNG image has invalid dimensions or header")
            dimensions = (width, height)
        elif chunk_type == b"IHDR":
            raise MarkerNativeParseError("figure PNG image has multiple headers")
        if chunk_type == b"IDAT":
            saw_idat = True
        if chunk_type == b"IEND":
            if chunk_length != 0 or not saw_idat or chunk_end != len(payload):
                raise MarkerNativeParseError("figure PNG image is malformed")
            return "png"
        offset = chunk_end
    raise MarkerNativeParseError("figure PNG image is missing IDAT or IEND")


def _validate_jpeg(payload: bytes) -> Literal["jpg"]:
    if len(payload) < 4 or not payload.startswith(b"\xff\xd8") or not payload.endswith(b"\xff\xd9"):
        raise MarkerNativeParseError("figure JPEG image is malformed")
    offset = 2
    dimensions: tuple[int, int] | None = None
    while offset < len(payload) - 2:
        if payload[offset] != 0xFF:
            raise MarkerNativeParseError("figure JPEG image is malformed")
        while offset < len(payload) and payload[offset] == 0xFF:
            offset += 1
        if offset >= len(payload):
            raise MarkerNativeParseError("figure JPEG image is malformed")
        marker = payload[offset]
        offset += 1
        if marker in {0xD8, 0xD9, 0x00}:
            raise MarkerNativeParseError("figure JPEG image is malformed")
        if marker == 0xDA:
            if offset + 2 > len(payload):
                raise MarkerNativeParseError("figure JPEG image is malformed")
            scan_length = struct.unpack_from(">H", payload, offset)[0]
            if (
                scan_length < 2
                or offset + scan_length > len(payload)
                or dimensions is None
                or len(payload) - (offset + scan_length) < 3
            ):
                raise MarkerNativeParseError("figure JPEG image is malformed")
            return "jpg"
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            continue
        if offset + 2 > len(payload):
            raise MarkerNativeParseError("figure JPEG image is malformed")
        segment_length = struct.unpack_from(">H", payload, offset)[0]
        segment_end = offset + segment_length
        if segment_length < 2 or segment_end > len(payload):
            raise MarkerNativeParseError("figure JPEG image is malformed")
        if marker in _JPEG_SOF_MARKERS:
            if dimensions is not None or segment_length < 11:
                raise MarkerNativeParseError("figure JPEG image is malformed")
            components = payload[offset + 7]
            if segment_length < 8 + 3 * components:
                raise MarkerNativeParseError("figure JPEG image is malformed")
            height = struct.unpack_from(">H", payload, offset + 3)[0]
            width = struct.unpack_from(">H", payload, offset + 5)[0]
            if width == 0 or height == 0 or width * height > MAX_FIGURE_IMAGE_PIXELS:
                raise MarkerNativeParseError("figure JPEG image has invalid dimensions")
            dimensions = (width, height)
        offset = segment_end
    raise MarkerNativeParseError("figure JPEG image is missing dimensions or scan data")


def _caption_is_geometrically_adjacent(
    figure: BoundingBox,
    caption: BoundingBox,
) -> bool:
    if caption.y0 >= figure.y1:
        vertical_gap = caption.y0 - figure.y1
    elif figure.y0 >= caption.y1:
        vertical_gap = figure.y0 - caption.y1
    else:
        return False
    if vertical_gap > MAX_FIGURE_CAPTION_GAP_POINTS:
        return False
    horizontal_overlap = max(0.0, min(figure.x1, caption.x1) - max(figure.x0, caption.x0))
    narrower_width = min(figure.x1 - figure.x0, caption.x1 - caption.x0)
    return horizontal_overlap / narrower_width >= MIN_FIGURE_CAPTION_HORIZONTAL_OVERLAP_RATIO


def _associate_figures_with_adjacent_captions(
    blocks: list[MarkerBlock],
    *,
    page_bbox: BoundingBox,
    excluded_ids: set[str] | None = None,
) -> list[MarkerBlock]:
    excluded_ids = set() if excluded_ids is None else excluded_ids
    figures = [
        block
        for block in blocks
        if isinstance(block, MarkerFigureBlock)
        and block.caption_association == "unlinked"
        and block.block_id not in excluded_ids
    ]
    captions = [
        block
        for block in blocks
        if isinstance(block, MarkerTextBlock)
        and block.kind == MarkerTextKind.caption
        and block.figure_group_id is None
        and block.block_id not in excluded_ids
    ]
    candidates = {
        figure.block_id: [
            caption
            for caption in captions
            if _bbox_within_page(figure.source_page_bbox, page_bbox)
            and _bbox_within_page(caption.source_page_bbox, page_bbox)
            if _caption_is_geometrically_adjacent(
                figure.source_page_bbox,
                caption.source_page_bbox,
            )
        ]
        for figure in figures
    }
    caption_candidate_counts: dict[str, int] = {}
    for matches in candidates.values():
        if len(matches) == 1:
            caption_id = matches[0].block_id
            caption_candidate_counts[caption_id] = caption_candidate_counts.get(caption_id, 0) + 1
    associations = {
        figure_id: matches[0].block_id
        for figure_id, matches in candidates.items()
        if len(matches) == 1 and caption_candidate_counts.get(matches[0].block_id) == 1
    }
    return [
        MarkerFigureBlock.model_validate(
            {
                **block.model_dump(),
                "caption_association": "adjacent_geometry",
                "caption_block_id": associations[block.block_id],
            }
        )
        if isinstance(block, MarkerFigureBlock) and block.block_id in associations
        else block
        for block in blocks
    ]


def _required_id(node: dict[str, Any]) -> str:
    value = node.get("id")
    if not isinstance(value, str) or not value or len(value) > 1_000:
        raise MarkerNativeParseError("Marker block ID must be a non-empty string")
    return value


def _claim_id(block_id: str, seen_ids: set[str]) -> str:
    if block_id in seen_ids:
        raise MarkerNativeParseError(f"duplicate block ID: {block_id}")
    seen_ids.add(block_id)
    return block_id


def _validate_empty_images(node: dict[str, Any], context: str) -> None:
    images = node.get("images")
    if images is not None and images != {}:
        raise MarkerNativeParseError(f"{context} block has unsupported image data")


def _html_to_text(value: str) -> str:
    parser = _ReadableHTML()
    try:
        parser.feed(value)
        parser.close()
    except Exception as exc:  # HTMLParser is tolerant; malformed parser states still fail closed.
        raise MarkerNativeParseError("Marker HTML could not be converted to text") from exc
    visible = "".join(parser.parts).replace("\xa0", " ").replace("\r", "\n")
    lines = [re.sub(r"[\t\f\v ]+", " ", line).strip() for line in visible.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    collapsed: list[str] = []
    for line in lines:
        if not line and (not collapsed or not collapsed[-1]):
            continue
        collapsed.append(line)
    return "\n".join(collapsed)


__all__ = [
    "DEFAULT_MAX_IMAGE_BYTES",
    "MARKER_NATIVE_PARSER_VERSION",
    "MAX_FIGURE_CAPTION_GAP_POINTS",
    "MAX_FIGURE_IMAGE_PIXELS",
    "MIN_FIGURE_CAPTION_HORIZONTAL_OVERLAP_RATIO",
    "MarkerEmptyBlock",
    "MarkerFigureBlock",
    "MarkerFigureGroup",
    "MarkerListGroup",
    "MarkerNativeDocument",
    "MarkerNativeParseError",
    "MarkerPage",
    "MarkerTableGroup",
    "MarkerTextBlock",
    "MarkerTextKind",
    "parse_marker_native_json",
]
