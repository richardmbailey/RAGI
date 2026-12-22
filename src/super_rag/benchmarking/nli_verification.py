"""Digest-bound offline NLI support verification for benchmark answers."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

_LABELS = ("contradiction", "entailment", "neutral")


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class NliVerifierPin(_FrozenModel):
    schema_version: Literal["ragi-nli-verifier-pin.v1"] = "ragi-nli-verifier-pin.v1"
    verifier_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,99}$")
    model_id: str = Field(min_length=1, max_length=300)
    upstream_repository: str = Field(min_length=1, max_length=500)
    upstream_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    licence_spdx: str = Field(min_length=1, max_length=100)
    file_digests: dict[str, str]
    hypothesis_version: Literal["qa-answer-entailment-v1"]
    decision_policy: Literal["entailment-argmax-v1"]
    max_length: int = Field(default=512, ge=32, le=4_096)

    @model_validator(mode="after")
    def _files_are_complete_and_safe(self) -> NliVerifierPin:
        required = {
            "README.md",
            "added_tokens.json",
            "config.json",
            "model.safetensors",
            "special_tokens_map.json",
            "spm.model",
            "tokenizer.json",
            "tokenizer_config.json",
        }
        if set(self.file_digests) != required:
            raise ValueError("NLI verifier pin must identify the exact admitted file set")
        for name, digest in self.file_digests.items():
            path = PurePosixPath(name)
            if path.is_absolute() or len(path.parts) != 1 or path.name != name:
                raise ValueError("NLI verifier file names must be confined basenames")
            if not digest.startswith("sha256:") or len(digest) != 71:
                raise ValueError("NLI verifier files require complete SHA-256 digests")
        if self.licence_spdx in {"NOASSERTION", "NONE"}:
            raise ValueError("NLI verifier requires a known licence")
        return self

    @property
    def digest(self) -> str:
        payload = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        return "sha256:" + hashlib.sha256(payload).hexdigest()


class NliBackendPrediction(_FrozenModel):
    scores: dict[str, float]
    input_tokens: int = Field(ge=1)
    duration_ms: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _scores_are_probabilities(self) -> NliBackendPrediction:
        if set(self.scores) != set(_LABELS):
            raise ValueError("NLI backend must return contradiction, entailment, and neutral")
        if any(not math.isfinite(value) or value < 0 or value > 1 for value in self.scores.values()):
            raise ValueError("NLI backend scores must be finite probabilities")
        if not math.isclose(sum(self.scores.values()), 1.0, rel_tol=1e-5, abs_tol=1e-5):
            raise ValueError("NLI backend probabilities must sum to one")
        return self


class NliVerificationObservation(_FrozenModel):
    verifier_id: str
    verifier_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    hypothesis_version: str
    decision_policy: str
    label: Literal["contradiction", "entailment", "neutral"]
    supported: bool
    scores: dict[str, float]
    input_tokens: int = Field(ge=1)
    duration_ms: float = Field(ge=0, allow_inf_nan=False)
    candidate_answer_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    premise_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    hypothesis_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class NliContext(Protocol):
    text: str
    citation_label: str


class NliBackend(Protocol):
    def predict(
        self,
        *,
        premise: str,
        hypothesis: str,
        max_length: int,
    ) -> NliBackendPrediction: ...


class AnswerSupportVerifier(Protocol):
    @property
    def verifier_digest(self) -> str: ...

    def verify(
        self,
        *,
        question: str,
        candidate_answer: str,
        contexts: Sequence[NliContext],
    ) -> NliVerificationObservation: ...


class TransformersNliBackend:
    """Load one admitted local model without repository code or network access."""

    def __init__(self, model_root: Path) -> None:
        self.model_root = model_root
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None

    def _load(self) -> tuple[Any, Any, Any]:
        if self._tokenizer is not None and self._model is not None and self._torch is not None:
            return self._tokenizer, self._model, self._torch
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "local NLI verification requires the pinned transformers runtime"
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_root,
            local_files_only=True,
            trust_remote_code=False,
            use_fast=True,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_root,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        )
        labels = {
            int(index): str(label).casefold() for index, label in model.config.id2label.items()
        }
        if labels != {0: "contradiction", 1: "entailment", 2: "neutral"}:
            raise ValueError("loaded NLI model labels differ from the admitted contract")
        model.eval()
        self._tokenizer = tokenizer
        self._model = model
        self._torch = torch
        return tokenizer, model, torch

    def predict(
        self,
        *,
        premise: str,
        hypothesis: str,
        max_length: int,
    ) -> NliBackendPrediction:
        tokenizer, model, torch = self._load()
        started = time.perf_counter_ns()
        encoded = tokenizer(
            premise,
            hypothesis,
            padding=False,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        with torch.inference_mode():
            probabilities = torch.softmax(model(**encoded).logits[0], dim=-1).tolist()
        input_tokens = int(encoded["attention_mask"].sum().item())
        return NliBackendPrediction(
            scores=dict(zip(_LABELS, map(float, probabilities), strict=True)),
            input_tokens=input_tokens,
            duration_ms=(time.perf_counter_ns() - started) / 1_000_000,
        )


class LocalNliAnswerVerifier:
    def __init__(
        self,
        *,
        pin: NliVerifierPin,
        model_root: Path,
        backend: NliBackend | None = None,
    ) -> None:
        self.pin = pin
        self.model_root = _verify_model_root(model_root, pin)
        self.backend = backend or TransformersNliBackend(self.model_root)

    @property
    def verifier_digest(self) -> str:
        return self.pin.digest

    def verify(
        self,
        *,
        question: str,
        candidate_answer: str,
        contexts: Sequence[NliContext],
    ) -> NliVerificationObservation:
        if not question.strip() or not candidate_answer.strip() or not contexts:
            raise ValueError("NLI verification requires a question, candidate, and context")
        candidate = candidate_answer.strip()
        for context in contexts:
            candidate = candidate.replace(context.citation_label, " ")
        candidate = " ".join(candidate.split()).strip().strip("*").strip()
        if not candidate:
            raise ValueError("NLI candidate contains no claim after citation removal")
        premise = "\n\n".join(context.text for context in contexts)
        hypothesis = f'The answer to the question "{question.strip()}" is: {candidate}'
        prediction = self.backend.predict(
            premise=premise,
            hypothesis=hypothesis,
            max_length=self.pin.max_length,
        )
        label = cast(
            Literal["contradiction", "entailment", "neutral"],
            max(_LABELS, key=lambda name: prediction.scores[name]),
        )
        return NliVerificationObservation(
            verifier_id=self.pin.verifier_id,
            verifier_digest=self.pin.digest,
            hypothesis_version=self.pin.hypothesis_version,
            decision_policy=self.pin.decision_policy,
            label=label,
            supported=label == "entailment",
            scores=prediction.scores,
            input_tokens=prediction.input_tokens,
            duration_ms=prediction.duration_ms,
            candidate_answer_digest="sha256:"
            + hashlib.sha256(candidate.encode()).hexdigest(),
            premise_digest="sha256:" + hashlib.sha256(premise.encode()).hexdigest(),
            hypothesis_digest="sha256:" + hashlib.sha256(hypothesis.encode()).hexdigest(),
        )


def _verify_model_root(model_root: Path, pin: NliVerifierPin) -> Path:
    if model_root.is_symlink():
        raise ValueError("NLI model root cannot be a symbolic link")
    root = model_root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("NLI model root must be a directory")
    observed_names = {
        path.name
        for path in root.iterdir()
        if path.is_file() and not path.is_symlink()
    }
    unsafe = [path.name for path in root.iterdir() if path.is_symlink() or not path.is_file()]
    if unsafe:
        raise ValueError("NLI model root contains unsafe entries")
    if observed_names != set(pin.file_digests):
        raise ValueError("NLI model root contains missing or unpinned files")
    for name, expected in pin.file_digests.items():
        observed = "sha256:" + hashlib.sha256((root / name).read_bytes()).hexdigest()
        if observed != expected:
            raise ValueError(f"NLI model file digest mismatch: {name}")
    config = json.loads((root / "config.json").read_text())
    if not isinstance(config, Mapping):
        raise ValueError("NLI model configuration must be an object")
    if config.get("auto_map") is not None:
        raise ValueError("NLI model configuration requests remote custom code")
    if config.get("architectures") != ["DebertaV2ForSequenceClassification"]:
        raise ValueError("NLI model architecture differs from the admitted contract")
    if config.get("id2label") != {
        "0": "contradiction",
        "1": "entailment",
        "2": "neutral",
    }:
        raise ValueError("NLI model label mapping differs from the admitted contract")
    return root


__all__ = [
    "AnswerSupportVerifier",
    "LocalNliAnswerVerifier",
    "NliBackend",
    "NliBackendPrediction",
    "NliVerificationObservation",
    "NliVerifierPin",
    "TransformersNliBackend",
]
