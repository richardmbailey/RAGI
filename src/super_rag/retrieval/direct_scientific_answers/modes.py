"""Features of the isolated direct-answer experiments. Ordinary Chat enables none."""

from typing import Literal

Method = Literal[
    "off",
    "capture",
    "review",
    "edit",
    "explore",
    "paragraphs",
    "displays",
    "explain",
    "reconstruct",
    "revise",
    "revise_claims",
    "stepwise",
    "stepwise_claims",
    "coherent",
    "inquiry",
    "scrutiny",
    "papers",
    "retained",
    "primary",
]

# The two original modes are pinned to the first pilot for read-only comparisons.
PAPERS = frozenset({"papers", "retained"})
SCRUTINY = PAPERS | {"scrutiny"}
INQUIRY = SCRUTINY | {"inquiry"}
TEXTUAL = INQUIRY | {"coherent"}
STEPWISE = TEXTUAL | {"stepwise", "stepwise_claims"}
CLAIM_BASED = frozenset({"revise_claims", "stepwise_claims"})
BOUNDED = STEPWISE | {"revise", "revise_claims"}
LOOKUP = BOUNDED | {"explore"}
MAX_REVISIONS = 2
MEASURED = BOUNDED | {"explain", "reconstruct"}
DISPLAYS = MEASURED | {"displays"}
MAPPED = (DISPLAYS | {"paragraphs"}) - CLAIM_BASED
SOURCE_ORDER = MAPPED | {"explore"}
CORRECT = SOURCE_ORDER | CLAIM_BASED | {"edit"}
PUBLISH = CORRECT | {"review"}
REGISTERED = PUBLISH | {"capture", "primary"}
