"""Claims stage: turns notes into claims, and links claims that agree, disagree or replace each other."""

from __future__ import annotations

from .judge import (
    ClaimJudge,
    ClaimSpec,
    ClaudeClaimJudge,
    ClusterJudgment,
    NumericClaimJudge,
)
from .stage import (
    ClaimsReport,
    ClaimsStage,
    claims_stale_for_entity,
    entities_with_changed_evidence,
)

__all__ = [
    "ClaimJudge",
    "ClaimSpec",
    "ClaudeClaimJudge",
    "ClusterJudgment",
    "NumericClaimJudge",
    "ClaimsReport",
    "ClaimsStage",
    "claims_stale_for_entity",
    "entities_with_changed_evidence",
]
