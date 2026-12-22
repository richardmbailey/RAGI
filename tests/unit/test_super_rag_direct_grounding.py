"""An isolated change of the direct writer still requires the same checks."""

from typing import get_args

import pytest
from pydantic import ValidationError

from super_rag.retrieval.direct_scientific_answers import review, writer
from super_rag.runtime.profiles import ChatStudyOptions


def test_registration_only_changes_the_first_writing_task():
    a = ChatStudyOptions(answer_verification=True, direct_answer="explain")
    b = ChatStudyOptions(answer_verification=True, direct_answer="reconstruct")
    assert b.isolated_study and a.study_digest() != b.study_digest()
    assert ChatStudyOptions().study_digest() is None
    with pytest.raises(ValidationError):
        ChatStudyOptions(direct_answer="reconstruct")
    with pytest.raises(ValidationError):
        ChatStudyOptions(
            answer_verification=True,
            direct_answer="reconstruct",
            direct_order=["sha256:" + "1" * 64],
        )
    assert review.directions("reconstruct") == review.directions("explain")
    assert writer.instructions("reconstruct", review.EDIT) == writer.instructions(
        "explain", review.EDIT
    )
    writing = writer.instructions("reconstruct", writer.WRITE)
    assert writing != writer.instructions("explain", writer.WRITE)
    assert writing.startswith(writer.WRITE) and writer.COMPARE not in writing
    assert not any(
        name in writing
        for name in ("Ridge", "Hollow", "Washington", "storage", "Alonzo", "Du ", "storm")
    )


def test_combinations_preserve_the_original_capture_and_review_boundaries():
    from super_rag.retrieval.direct_scientific_answers import modes

    assert set(get_args(modes.Method)) == modes.REGISTERED | {"off"}
    # The complete reading has its own isolated display. It must never
    # enter the earlier publisher, editor or evidence ranking operations.
    assert {"primary", "capture"} <= modes.REGISTERED
    assert not modes.PUBLISH.intersection({"primary", "capture"})
    assert modes.PUBLISH == modes.REGISTERED - {"capture", "primary"}
    assert modes.CORRECT == modes.PUBLISH - {"review"}
    # Changing how many passages survive a second ranking must preserve the
    # same safeguards, instructions and display checks for the paper reader.
    assert modes.PAPERS == {"papers", "retained"}
    assert modes.SCRUTINY == {"scrutiny"} | modes.PAPERS
    assert review.directions("retained") == review.directions("papers")
    assert review.directions("papers").startswith(review.directions("scrutiny") + "\n")
    for task in (writer.WRITE, review.EDIT):
        assert writer.instructions("papers", task).startswith(
            writer.instructions("scrutiny", task) + "\n"
        )
    assert modes.INQUIRY == {"inquiry"} | modes.SCRUTINY
    assert modes.TEXTUAL == {"coherent"} | modes.INQUIRY
    assert modes.STEPWISE == {"stepwise", "stepwise_claims"} | modes.TEXTUAL
    assert modes.BOUNDED == modes.STEPWISE | {"revise", "revise_claims"}
    assert modes.CLAIM_BASED == {"revise_claims", "stepwise_claims"}
    assert modes.LOOKUP == modes.BOUNDED | {"explore"}
    assert modes.SOURCE_ORDER == modes.CORRECT - {"edit"} - modes.CLAIM_BASED
    assert modes.MAPPED == modes.SOURCE_ORDER - {"explore"}
    assert modes.DISPLAYS == (modes.MAPPED - {"paragraphs"}) | modes.CLAIM_BASED
    assert modes.MEASURED == modes.DISPLAYS - {"displays"}
    assert modes.MEASURED == {"explain", "reconstruct"} | modes.BOUNDED
