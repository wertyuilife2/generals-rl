"""Observation-only Generals baseline strategies sharing the standard arena_policy.h ABI."""
from .registry import (
    AI_KINDS,
    ALL_BASELINES,
    ANONYMOUS_KINDS,
    anonymous_execution,
    anonymous_source,
    baseline_source,
    create_controller,
    make_controllers,
)

__all__ = [
    "AI_KINDS",
    "ANONYMOUS_KINDS",
    "ALL_BASELINES",
    "baseline_source",
    "anonymous_source",
    "anonymous_execution",
    "create_controller",
    "make_controllers",
]
