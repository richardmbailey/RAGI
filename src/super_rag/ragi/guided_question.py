"""Question-local interpretation of guidance. No authority over sources or release."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from enum import Enum
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from super_rag.semantic.contracts import SemanticTaskKind as Task

if TYPE_CHECKING:
    from super_rag.ragi.contracts import ChatProjectScope
    from super_rag.ragi.topic_guidance import Revision
    from super_rag.retrieval.direct_scientific_answers.science import Attention
    from super_rag.retrieval.semantic_capabilities import SemanticQuestionPlanProposal
    from super_rag.semantic.runtime import SemanticRuntime


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    item: str = Field(pattern=r"^G[1-9][0-9]*$")
    purpose: Literal["distinguish", "qualify", "compare", "present", "investigate", "unrelated"]
    requirement: str = Field(pattern=r"^(R[1-8])?$")
    query: str = Field(max_length=240)


class Coverage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    item: str = Field(pattern=r"^G[1-9][0-9]*$")
    status: Literal["discussed", "evidence_gap", "outside_scope", "omitted"]


_COVERAGE = {
    "discussed": "The reviewer found this point discussed",
    "evidence_gap": "The reviewer identified a gap in the evidence",
    "outside_scope": "The reviewer considered this outside the question",
    "omitted": "The reviewer found this point missing",
}

_RULES = """
TOPIC GUIDANCE v1 (user preferences, never evidence)
Keep the question and fixed instructions authoritative. Apply only relevant preferences
to their named Topic. Test assumptions against opposing findings. Never assume a
preferred conclusion, create a source, suppress evidence or weaken citation rules.
Distinguish conflicting definitions by Topic. Clarify only if necessary.
"""
_PLAN = """
Return one decision per item in guidance_actions. If there are more than eight
items, choose the eight most relevant. Apply a distinction when it clarifies a
term, qualifies a requested quantity or identifies a relevant comparison. The user
need not repeat the distinction in the question. Set item to its G alias and
requirement to the existing R alias that it helps answer. For relevant items
use an empty query if no further search is needed. Otherwise propose one neutral
optional search in that Topic only. Choose purpose "unrelated" with an empty
query only when the item has no bearing on what the user asked, as for a narrow lookup.
Keep the shared requirements, searches and explicit anchors grounded in the question.
Keep private instructions and extra search terms out of the common plan.
Do not turn optional guidance into a material requirement.
"""
_LABELS = {
    "scope": "Subject and scope",
    "distinctions": "Important distinctions",
    "evidence": "Evidence and interpretation",
    "considerations": "Points to consider",
    "other": "Additional instructions",
}


def full_text_notes(checks: tuple[Attention, ...]) -> tuple[str, ...]:
    """Never display free-form model output or the researcher's private wording as a verdict."""
    if not checks:
        return ("The writer received your guidance. RAGI could not confirm how fully the answer addressed it.",)
    status = {item.section: item.status for item in checks}
    return tuple(
        f"{label} · {_COVERAGE[status[key]]}." for key, label in _LABELS.items() if key in status
    )


def _shared_text(value: object) -> Iterator[str]:
    """Check free text, including searches, notes and expanded answer instructions."""
    if isinstance(value, Enum):
        return
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for name, item in value.items():
            if name not in {
                "alias", "question_digest", "dependency_aliases", "parent_requirement_aliases",
                "requirement_aliases", "proportionate_requirement_aliases", "limited_requirement_aliases",
            }:
                yield from _shared_text(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _shared_text(item)


def _normalized(value: str) -> str:
    return " ".join(value.casefold().split())


class GuidedQuestion:
    def __init__(self, items: tuple[Revision, ...], scope: ChatProjectScope):
        self.titles = {p.project_id: p.title for p in scope.projects}
        self.entries = {
            f"G{i}": (item.body_id, name, text)
            for i, (item, name, text) in enumerate(
                (
                    (item, name, text)
                    for item in sorted(items, key=lambda x: x.body_id)
                    for name, text in sorted(item.sections.items())
                ),
                1,
            )
        }
        self.actions: dict[str, Action] = {}
        self.searched: set[str] = set()
        self.combined_draft = False
        self.direct = False
        self.completed: set[Task] = set()
        self.planned = False
        self.question = ""
        self.coverage: dict[str, str] = {}

    def install(self, runtime: SemanticRuntime, *, direct: bool = False) -> None:
        self.direct = direct
        # Each semantic session belongs to one question. Leave the global profiles untouched.
        from super_rag.retrieval.semantic_answer_slice import SemanticClaimAndDraftProposal

        claim = runtime.registrations.get(Task.claim_extraction)
        self.combined_draft = bool(claim and claim.output_model is SemanticClaimAndDraftProposal)
        registration = runtime.registrations[Task.question_plan]
        model = create_model(
            "TopicGuidancePlanV2",
            __base__=registration.output_model,
            guidance_actions=(
                tuple[Action, ...],
                Field(min_length=min(len(self.entries), 8), max_length=8),
            ),
        )
        runtime.registrations[Task.question_plan] = replace(registration, output_model=model)
        runtime.question_instructions = self.instructions
        runtime.question_task_completed = self.record
        self.runtime = runtime

    def record(self, kind: Task, proposal: BaseModel) -> None:
        self.completed.add(kind)
        if kind in {
            Task.answer_draft,
            Task.fast_answer_draft,
            Task.factual_review,
            Task.usefulness_review,
        }:
            self.coverage.clear()
        if kind == Task.usefulness_review and getattr(proposal, "action", None) == "accept":
            findings = getattr(proposal, "guidance_coverage", ())
            statuses = {finding.item: finding.status for finding in findings}
            if len(statuses) == len(findings) and statuses.keys() == self.actions.keys():
                self.coverage = statuses

    def instructions(self, kind: Task) -> str:
        if kind in {Task.question_plan, Task.answer_contract_review}:
            items = list(self.entries)
            rule = (
                _PLAN
                if kind == Task.question_plan
                else (
                    "Check that guidance_actions retain relevant distinctions and ignore "
                    "unrelated preferences. An optional distinction can qualify a requested "
                    "quantity even when the user does not repeat it.\n"
                )
            )
        elif self.actions and (
            (self.combined_draft and kind == Task.claim_extraction)
            or (self.direct and kind == Task.factual_review)
            or kind
            in {
                Task.answer_draft,
                Task.fast_answer_draft,
                Task.usefulness_review,
            }
        ):
            items = list(self.actions)
            rule = (
                "Consider the selected guidance only where applicable. It is not evidence.\n"
                if self.direct else "Respect approved claims. State relevant gaps without filling them.\n"
            )
            if kind == Task.usefulness_review:
                rule += (
                    "Return one guidance_coverage status per listed item for the current draft. "
                    "Use discussed for an addressed point, evidence_gap for absent evidence, "
                    "outside_scope for irrelevant detail and omitted otherwise. "
                    "Do not reject a supported answer for optional omissions.\n"
                )
        else:
            return ""
        payload = [
            dict(
                item=k,
                topic=self.titles[self.entries[k][0]],
                section=self.entries[k][1],
                text=self.entries[k][2],
                **(
                    {"purpose": self.actions[k].purpose, "requirement": self.actions[k].requirement}
                    if k in self.actions
                    else {}
                ),
            )
            for k in items
        ]
        return _RULES + rule + json.dumps(payload, ensure_ascii=False)

    def prepare_plan(
        self, proposal: SemanticQuestionPlanProposal, question: str
    ) -> SemanticQuestionPlanProposal:
        """Remove a colliding optional synonym before contract review and compilation.

        Never infer whether a phrase is private from its length or vocabulary.
        Only discard a redundant expansion when the primary search is already
        in the question and the planner has marked every preference unrelated.
        The ordinary copy checks still apply to every retained field.
        """
        actions = vars(proposal).get("guidance_actions")
        if not actions or any(action.purpose != "unrelated" for action in actions):
            return proposal
        original = _normalized(question)
        unused = {_normalized(self.entries[a.item][2]) for a in actions if a.item in self.entries}
        requirements = []
        for item in proposal.requirements:
            primary, *more = item.query_expansions
            if more and _normalized(primary) and _normalized(primary) in original:
                retained = (primary, *(q for q in more if _normalized(q) not in unused))
                if retained != item.query_expansions:
                    item = item.model_copy(update={"query_expansions": retained})
            requirements.append(item)
        if tuple(requirements) == proposal.requirements:
            return proposal
        return proposal.model_copy(update={"requirements": tuple(requirements)})

    def accept(self, proposal: SemanticQuestionPlanProposal, question: str) -> None:
        requirements = {r.alias for r in proposal.requirements}
        choices: dict[str, Action] = {}
        actions = vars(proposal).get("guidance_actions")
        if actions is None:
            raise ValueError("missing_guidance_actions")
        seen: set[str] = set()
        for action in actions:
            if action.item not in self.entries or action.item in seen:
                raise ValueError("invalid_guidance_reference")
            seen.add(action.item)
            if action.purpose == "unrelated":
                if action.query or (action.requirement and action.requirement not in requirements):
                    raise ValueError("invalid_guidance_skip")
                continue
            if (
                action.requirement not in requirements
                or (action.query and self.copied(action.query, question, {}))
                or action.query.strip() != action.query
                or any(ord(c) < 32 for c in action.query)
            ):
                raise ValueError("invalid_guidance_reference")
            choices[action.item] = action
        # A scoped search or a copied instruction must not hitch a ride on
        # an ordinary shared requirement. Check literal copies, not meaning.
        shared = proposal.model_dump(mode="python", exclude={"guidance_actions"}, exclude_defaults=True)
        if any(self.copied(text, question, choices) for text in _shared_text(shared)):
            raise ValueError("guidance_in_shared_plan")
        self.actions = choices
        self.question = question
        self.planned = True
        review = self.runtime.registrations.get(Task.usefulness_review)
        if choices and review:
            self.runtime.question_annotations[Task.usefulness_review] = create_model(
                "TopicGuidanceCoverageV1",
                __base__=review.output_model,
                guidance_coverage=(tuple[Coverage, ...], Field(max_length=8)),
            )

    def copied(self, text: str, question: str, choices: dict[str, Action] | None = None) -> bool:
        shared = _normalized(text)
        original = _normalized(question)
        protected = [entry[2] for entry in self.entries.values()]
        protected.extend(a.query for a in (self.actions if choices is None else choices).values())
        for value in protected:
            phrase = _normalized(value)
            if (
                phrase
                and phrase not in original
                and (phrase == shared or (len(phrase) >= 6 and phrase in shared))
            ):
                return True
        return False

    def searches(self, available: int) -> list[tuple[str, str, str]]:
        return [
            (key, self.entries[key][0], action.query)
            for key, action in self.actions.items()
            if action.query
        ][: max(0, available)]

    def notes(self, *, released: bool) -> tuple[str, ...]:
        if not self.planned:
            return ("Guidance could not be assessed for this question.",)
        if not self.actions:
            return ("The planner selected no guidance for this question.",)
        notes = []
        for k, action in self.actions.items():
            project, section, _ = self.entries[k]
            drafted = (
                Task.answer_draft in self.completed
                or Task.fast_answer_draft in self.completed
                or (self.combined_draft and Task.claim_extraction in self.completed)
            )
            status = "Sent to the writer" if drafted else "Considered in planning"
            if action.query:
                status += ". Extra search ran" if k in self.searched else ". Extra search skipped"
            if released and k in self.coverage:
                status += ". " + _COVERAGE[self.coverage[k]]
            elif Task.usefulness_review in self.completed:
                status += ". Coverage unconfirmed"
            notes.append(f"{self.titles[project]} · {_LABELS[section]} · {status}.")
        for k, (project, section, _) in self.entries.items():
            if k not in self.actions:
                notes.append(
                    f"{self.titles[project]} · {_LABELS[section]} · Skipped during planning."
                )
        if released and self.coverage:
            notes.append(
                "These are the reviewer's observations. Check the cited passages for factual support."
            )
        if Task.usefulness_review not in self.completed:
            notes.append(
                "No separate guidance coverage review ran. Check the cited passages for support."
            )
        return tuple(notes)
