"""Lane-aware performance reports derived from durable question-run records."""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from super_rag.library.contracts import QuestionResult, QuestionRunReport
from super_rag.retrieval.contracts import canonical_digest
from super_rag.retrieval.efficient_serving import (
    ServingLane,
    ServingPerformanceObservation,
    ServingPerformanceSummary,
    summarize_serving_performance,
)


class LanePerformanceReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    lane: ServingLane
    summary: ServingPerformanceSummary


class QuestionRunPerformanceReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi-question-run-performance.v1"] = (
        "ragi-question-run-performance.v1"
    )
    run_id: str = Field(min_length=1, max_length=300)
    source_report_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    question_count: int = Field(ge=0)
    observed_question_count: int = Field(ge=0)
    unclassified_question_ids: tuple[str, ...]
    lane_reports: tuple[LanePerformanceReport, ...]
    report_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


def classify_serving_lane(result: QuestionResult) -> ServingLane | None:
    """Classify the actual evidence work, without inferring from profile names."""

    if result.exact_memory_shortcut_used:
        return ServingLane.exact_memory
    lanes = set(result.candidate_lanes_ran)
    graph = "question_graph" in lanes
    fresh = "fresh_retrieval" in lanes
    if graph and fresh:
        return ServingLane.combined
    if graph:
        return ServingLane.graph_only
    if fresh:
        return ServingLane.fresh
    return None


def adapt_question_performance(
    result: QuestionResult,
) -> ServingPerformanceObservation | None:
    performance = result.performance
    lane = classify_serving_lane(result)
    if performance is None or lane is None:
        return None
    return ServingPerformanceObservation(
        lane=lane,
        grounded_success=result.expected_terms_passed,
        total_latency_ms=performance.total_latency_ms,
        queue_latency_ms=performance.queue_latency_ms,
        time_to_first_evidence_ms=performance.time_to_first_evidence_ms,
        time_to_first_token_ms=performance.time_to_first_token_ms,
        stage_latency_ms=performance.stage_latency_ms,
        retrieval_calls=performance.retrieval_calls,
        model_calls=performance.model_calls,
        input_tokens=performance.input_tokens,
        output_tokens=performance.output_tokens,
        peak_rss_bytes=performance.peak_rss_bytes,
    )


def build_question_run_performance_report(
    report: QuestionRunReport,
) -> QuestionRunPerformanceReport:
    questions = tuple(
        question for session in report.sessions for question in session.questions
    )
    grouped: dict[ServingLane, list[ServingPerformanceObservation]] = defaultdict(list)
    unclassified: list[str] = []
    for question in questions:
        observation = adapt_question_performance(question)
        if observation is None:
            unclassified.append(question.question_id)
            continue
        grouped[observation.lane].append(observation)
    lane_reports = tuple(
        LanePerformanceReport(
            lane=lane,
            summary=summarize_serving_performance(tuple(grouped[lane])),
        )
        for lane in sorted(grouped, key=lambda value: value.value)
    )
    source_digest = canonical_digest(report.model_dump(mode="json"))
    payload = {
        "schema_version": "ragi-question-run-performance.v1",
        "run_id": report.run_id,
        "source_report_digest": source_digest,
        "question_count": len(questions),
        "observed_question_count": sum(len(items) for items in grouped.values()),
        "unclassified_question_ids": tuple(unclassified),
        "lane_reports": [item.model_dump(mode="json") for item in lane_reports],
    }
    return QuestionRunPerformanceReport(
        run_id=report.run_id,
        source_report_digest=source_digest,
        question_count=len(questions),
        observed_question_count=sum(len(items) for items in grouped.values()),
        unclassified_question_ids=tuple(unclassified),
        lane_reports=lane_reports,
        report_digest=canonical_digest(payload),
    )


__all__ = [
    "LanePerformanceReport",
    "QuestionRunPerformanceReport",
    "adapt_question_performance",
    "build_question_run_performance_report",
    "classify_serving_lane",
]
