"""Graceful-degradation primitives shared across stages.

A per-unit LLM failure skips that unit (record it and continue) rather than aborting
the run. The unit stays in its stage's "not-done" state and the incremental machinery
retries it on re-run. Two guards keep this convergent:

- **FailureBreaker** — a systemic failure (gateway or auth down) makes every unit fail.
  When failures arrive back-to-back past a threshold, the breaker trips: the stage stops
  attempting new units and emits its completion report. Completed work is preserved.
- **attempt ceiling** — a deterministic failure re-fails every run. A unit whose
  (unit, stage) journal `attempts` reaches the ceiling is parked (excluded from the
  auto-worklist, surfaced for a human), like ingest's `transient_exhausted`.

Each stage wires these into its own worker/writer loop and worklist. Both are
store-agnostic; parking is a worklist filter the driver applies. Thresholds are
env-overridable.
"""

from __future__ import annotations

import os

_DEFAULT_FAIL_ABORT_CONSEC = 20   # back-to-back unit failures => systemic => early-complete
_DEFAULT_MAX_UNIT_ATTEMPTS = 3    # cross-run attempts before a unit is parked


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    if v is None:
        return default
    try:
        return int(v)
    except ValueError:
        return default


def fail_abort_consec() -> int:
    """Consecutive unit-failures that trip the breaker (systemic-failure signal)."""
    return max(1, _env_int("EKG_STAGE_FAIL_ABORT_CONSEC", _DEFAULT_FAIL_ABORT_CONSEC))


def max_unit_attempts() -> int:
    """Cross-run (unit, stage) attempts before the unit is parked out of the worklist."""
    return max(1, _env_int("EKG_MAX_UNIT_ATTEMPTS", _DEFAULT_MAX_UNIT_ATTEMPTS))


class FailureBreaker:
    """Trips when `consec` unit failures arrive with no success between them.

    That pattern signals a systemic outage rather than an isolated per-unit failure. A
    trip means: stop attempting new units and emit the completion report."""

    def __init__(self, consec: int | None = None) -> None:
        self._limit = consec if consec is not None else fail_abort_consec()
        self._run = 0
        self.tripped = False

    def record_success(self) -> None:
        self._run = 0

    def record_failure(self) -> bool:
        """Record one unit failure; returns True once the run of consecutive failures
        reaches the limit (the caller should then stop and report)."""
        self._run += 1
        if self._run >= self._limit:
            self.tripped = True
        return self.tripped
