"""Lossless transport of evidence qualifications across bounded public contracts."""

from collections.abc import Iterable

COMPLETE_DOCUMENT_SCOPE_LIMITATION = (
    "This answer uses selected excerpts because the complete document could not be "
    "included within the evidence limits. Whole-document coverage has not been verified."
)


def merge_evidence_limitations(
    *groups: Iterable[str], maximum_items: int = 100,
) -> tuple[str, ...]:
    """Deduplicate in order; retain overflow verbatim in the final display item."""
    if maximum_items < 1:
        raise ValueError("evidence limitation capacity must be positive")
    values = tuple(dict.fromkeys(item for group in groups for item in group if item.strip()))
    if len(values) <= maximum_items:
        return values
    return (*values[:maximum_items - 1], "\n".join(values[maximum_items - 1:]))
