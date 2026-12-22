"""Read printed table identifiers without inferring labels from subject matter."""

import re

_NUMBER = r"(?:[A-Z][.-]?)?\d+[a-z]?(?:[.-](?:\d+[a-z]?|[a-z](?:\d+[a-z]?)?))*"
# A Roman numeral has canonical thousands, hundreds, tens, and units.
_ROMAN = r"(?=[MDCLXVI])M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
_IDENTIFIER = rf"(?:{_NUMBER}|{_ROMAN})(?![\w]|[.-]\w)"
_LABEL = rf"(?P<label>(?P<noun>tableaux|tableau|tables|table)\s+(?P<identifier>{_IDENTIFIER}))"
_REFERENCE = re.compile(rf"\b{_LABEL}", re.IGNORECASE)
_CONTINUATION = re.compile(
    rf"(?:\s*,\s*(?:(?P<comma_join>and|et)\s+)?|\s+(?P<join>and|et|&)\s+)(?P<identifier>{_IDENTIFIER})",
    re.IGNORECASE,
)
_LIST_END = re.compile(r"\s*(?:$|[.,;:!?)}\]\u2014\u2013])")
_LEADING_LABEL = re.compile(rf"^(?:Caption:\s*)?{_LABEL}", re.IGNORECASE)
_TABLE_TITLE = re.compile(
    rf"^(?:Caption:\s*)?{_LABEL}(?:\s*(?P<delimiter>[:.\u2014\u2013])\s*|\s+)(?P<title>\S.*)$",
    re.IGNORECASE,
)


def table_reference_ids(text: str) -> set[str]:
    """Read explicitly named identifiers and coordinated lists sharing a printed label."""
    identifiers = set()
    for match in _REFERENCE.finditer(text):
        identifiers.add(match["identifier"].casefold())
        following_ids = []
        pos = match.end()
        coordinated = False
        while following := _CONTINUATION.match(text, pos):
            following_ids.append(following["identifier"].casefold())
            coordinated = coordinated or bool(following["join"] or following["comma_join"])
            pos = following.end()
        # With a singular noun, a following number can instead quantify what comes next.
        # Accept "Table 3 and 4." but keep "Table 3 and 4 samples" scoped to Table 3.
        plural = match["noun"].casefold() in {"tables", "tableaux"}
        if plural or (coordinated and _LIST_END.match(text, pos)):
            identifiers.update(following_ids)
    return identifiers


def leading_table_label(text: str) -> re.Match[str] | None:
    """Only the leading identifier identifies a table. Its title can cite others."""
    match = _LEADING_LABEL.match(text)
    return match if match and match["noun"].casefold() not in {"tables", "tableaux"} else None


def is_table_title(text: str, *, structural_caption: bool = False) -> bool:
    match = _TABLE_TITLE.fullmatch(text)
    if not match or match["noun"].casefold() in {"tables", "tableaux"}:
        return False
    first = match["title"][0]
    return bool(match["delimiter"] or structural_caption or first.isupper() or first.isdigit())
