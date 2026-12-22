"""Freeze both the underlying verification rules and the additions to source handling."""

from super_rag.retrieval.answer_verification.review import contract_digest as verification_digest
from super_rag.retrieval.associative_evidence.policy import digest

VERSION = "evidence-context.v7"
MAX_PARTS = 8
MAX_LINE = 4000


def contract_digest() -> str:
    from . import grounding
    from .binding import LEGEND, WRITER

    return digest(
        verification_digest("off"),
        VERSION,
        MAX_PARTS,
        MAX_LINE,
        LEGEND,
        WRITER,
        grounding.VERSION,
        grounding.RULES,
        grounding.ContextReview.model_json_schema(),
    )
