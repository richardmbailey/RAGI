"""Report only work actually performed, without exposing drafts, notes or passages."""

from collections.abc import Iterator
from contextlib import contextmanager

from super_rag.runtime.progress import (
    QuestionProgressCallback,
    QuestionProgressStage,
    QuestionProgressStatus,
    report_question_progress,
)
from super_rag.semantic.runtime import SemanticCancellationError

_STEPS = {
    "opening": (
        QuestionProgressStage.validating_sources,
        "Opening the selected Topic and checking its document version and search indexes.",
        "The selected Topic and its indexes are ready.",
    ),
    "plan": (
        QuestionProgressStage.planning_requirements,
        "Identifying parts of the original question that merit particular scientific scrutiny.",
        "Finished preparing questions for the first scientific review.",
    ),
    "semantic": (
        QuestionProgressStage.searching_dense_index,
        "Searching the permitted paragraphs in this Topic by meaning on this Mac.",
        "The local semantic search has finished.",
    ),
    "keywords": (
        QuestionProgressStage.searching_documents,
        "Searching the same documents for matching words and phrases.",
        "The keyword search has finished.",
    ),
    "select": (
        QuestionProgressStage.assembling_evidence_pack,
        "Selecting relevant papers and recovering the surrounding original text.",
        "The selected reading is ready for source checks.",
    ),
    "sources": (
        QuestionProgressStage.reading_document_scopes,
        "Checking permissions and reading the selected texts.",
        "The authorised text is ready.",
    ),
    "write": (
        QuestionProgressStage.producing_answer,
        "Drafting the answer from the selected texts.",
        "The writer has returned a draft.",
    ),
    "links": (
        QuestionProgressStage.checking_answer,
        "Correcting references to the original passages.",
        "The model finished its attempt to correct the references.",
    ),
    "review": (
        QuestionProgressStage.checking_factual_support,
        "Checking the wording and citations against the original texts.",
        "The scientific reviewer has returned a judgement.",
    ),
    "correct": (
        QuestionProgressStage.revising_answer,
        "Revising the passages that need correction.",
        "The editor has proposed a revision.",
    ),
    "gaps": (
        QuestionProgressStage.checking_coverage,
        "Checking which missing details could change the scientific answer.",
        "The reader has checked the selected passages for missing evidence.",
    ),
    "follow_up": (
        QuestionProgressStage.searching_requirements,
        "Checking which passages the follow-up search can add to the reading.",
        "The matches have been compared with the earlier reading.",
    ),
    "read": (
        QuestionProgressStage.corrective_retrieval,
        "Rereading the texts to resolve a specific question.",
        "The focused reading has finished.",
    ),
    "coverage": (
        QuestionProgressStage.checking_usefulness,
        "Checking which parts of the Topic guidance the answer addresses.",
        "The model finished checking the guidance.",
    ),
    "display": (
        QuestionProgressStage.final_checks,
        "Checking the final wording and numbered references.",
        "The displayed text and references match the reviewed answer.",
    ),
}


def reference_activity(row: dict[str, object], *, failed: bool = False) -> str:
    """Only fixed labels and counts are safe for Chat history."""
    count = row.get("invalid")
    reason = []
    if isinstance(count, int) and count > 0:
        reason.append(f"{count} invalid reference" + ("s" if count != 1 else ""))
    if row.get("over_limit"):
        reason.append("too many cited lines")
    action = "Retrying reference correction" if row.get("attempt") else "Correcting references"
    if failed:
        action = "RAGI could not verify the references after correction"
    message = action + (" (" + " and ".join(reason) + ")" if reason else "") + "."
    if row.get("has_gap"):
        message += " A cited range includes unavailable lines."
    return message + (" A revised paragraph is affected." if row.get("edited") else "")


def report_page_split(progress: QuestionProgressCallback | None) -> None:
    report_question_progress(
        progress, stage=QuestionProgressStage.checking_answer,
        status=QuestionProgressStatus.completed,
        safe_message="Split references at page boundaries. All original lines were retained.",
    )


def report_unverified_references(
    progress: QuestionProgressCallback | None, row: dict[str, object]
) -> None:
    report_question_progress(
        progress, stage=QuestionProgressStage.checking_answer,
        status=QuestionProgressStatus.failed,
        safe_message=reference_activity(row, failed=True),
    )


@contextmanager
def report_step(
    progress: QuestionProgressCallback | None, step: str, *, active: str | None = None
) -> Iterator[None]:
    if progress is None:
        yield
        return
    stage, default, done = _STEPS[step]

    def report(status: QuestionProgressStatus, text: str) -> None:
        report_question_progress(progress, stage=stage, status=status, safe_message=text)

    report(QuestionProgressStatus.started, active or default)
    try:
        yield
    except SemanticCancellationError:
        report(QuestionProgressStatus.cancelled, "This step was cancelled.")
        raise
    except Exception:
        report(QuestionProgressStatus.failed, "This step could not be completed.")
        raise
    else:
        report(QuestionProgressStatus.completed, done)
