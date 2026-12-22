"""Small deterministic paired intervals for runtime optimization experiments."""

from __future__ import annotations

import math
import random
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class OptimizationDirection(StrEnum):
    higher_is_better = "higher_is_better"
    lower_is_better = "lower_is_better"


class PairedOptimizationInterval(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["estimated", "insufficient_sample"]
    sample_size: int = Field(ge=0)
    mean_delta: float = Field(allow_inf_nan=False)
    confidence_level: float = Field(gt=0.0, lt=1.0)
    direction: OptimizationDirection
    iterations: int = Field(ge=1)
    seed: int
    minimum_sample_size: int = Field(ge=2)
    lower_bound: float | None = Field(default=None, allow_inf_nan=False)
    upper_bound: float | None = Field(default=None, allow_inf_nan=False)
    supports_improvement: bool
    limitation: str | None = None


def paired_optimization_interval(
    baseline: list[float],
    candidate: list[float],
    *,
    confidence_level: float = 0.95,
    iterations: int = 2_000,
    seed: int = 20_260_728,
    minimum_sample_size: int = 20,
    direction: OptimizationDirection = OptimizationDirection.higher_is_better,
) -> PairedOptimizationInterval:
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("paired optimization samples must be equally sized and non-empty")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence level must be between zero and one")
    if iterations < 1 or minimum_sample_size < 2:
        raise ValueError("iterations must be positive and minimum sample at least two")
    if any(not math.isfinite(value) for value in (*baseline, *candidate)):
        raise ValueError("paired optimization samples must be finite")
    deltas = [after - before for before, after in zip(baseline, candidate, strict=True)]
    mean_delta = sum(deltas) / len(deltas)
    if len(deltas) < minimum_sample_size:
        return PairedOptimizationInterval(
            status="insufficient_sample",
            sample_size=len(deltas),
            mean_delta=mean_delta,
            confidence_level=confidence_level,
            direction=direction,
            iterations=iterations,
            seed=seed,
            minimum_sample_size=minimum_sample_size,
            supports_improvement=False,
            limitation=(
                f"Only {len(deltas)} paired observations were available; "
                f"the prespecified minimum is {minimum_sample_size}."
            ),
        )
    generator = random.Random(seed)
    size = len(deltas)
    means = sorted(
        sum(deltas[generator.randrange(size)] for _ in range(size)) / size
        for _ in range(iterations)
    )
    alpha = (1.0 - confidence_level) / 2.0
    lower = _quantile(means, alpha)
    upper = _quantile(means, 1.0 - alpha)
    return PairedOptimizationInterval(
        status="estimated",
        sample_size=size,
        mean_delta=mean_delta,
        confidence_level=confidence_level,
        direction=direction,
        iterations=iterations,
        seed=seed,
        minimum_sample_size=minimum_sample_size,
        lower_bound=lower,
        upper_bound=upper,
        supports_improvement=(
            lower > 0 if direction == OptimizationDirection.higher_is_better else upper < 0
        ),
    )


def _quantile(values: list[float], probability: float) -> float:
    position = probability * (len(values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    fraction = position - lower
    return values[lower] + fraction * (values[upper] - values[lower])


__all__ = [
    "OptimizationDirection",
    "PairedOptimizationInterval",
    "paired_optimization_interval",
]
