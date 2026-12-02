"""Parallel model calls for Stage 1, following the engine's worker pattern.

`stratified_sample` is a pure function of `(seed, round_idx)`, so every round's sample is known
up front, and within a round the only dependency is P1 -> P2 (P2 sees P1's entity classes).
Almost all calls are therefore independent. The pattern follows `ekg/resolve/stage.py`
(`_prefill_expand_cache`) and `ekg/harmonize/stage.py`:

  1. Only the pure part is parallel. Thunks contain a model call and a parse (`ask()`) and
     nothing else; every corpus read happens on the main thread before the fan-out, so
     `CorpusView` needs no thread-safety contract.
  2. The serial consume is unchanged, so output matches `workers=1`.
  3. A per-unit failure is recorded and skipped, never a stage abort: a thunk that raises
     returns an `ask`-shaped error triple.
  4. A breaker for systemic failure: `Breaker` wraps the engine's `FailureBreaker` and takes
     its limit from `fail_abort_consec()`.

Unlike ekg, results are returned in submission order, not completion order. `Proposal.extras`
is merged with `setdefault` (first writer wins), so completion order would leak scheduler
timing into the artefact. `as_completed` drives only the heartbeat.

`--workers N` changes wall clock and nothing else;
`test_workers_do_not_change_the_artefact` asserts one content digest at workers=1 and 4.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Sequence

#: Returned when a thunk could not run. Shaped like `ask()`'s failure return so the fold
#: needs no special case; `by_probe.failed` counts it like any other failure.
_ERROR_META = {"refused": False, "dropped": [], "n_raw": 0}


def ask_error(reason: str) -> tuple[list, dict, None]:
    """An `ask`-shaped failure triple. Public because the fold-side tests assert on it."""
    return [], {"error": reason[:300], **_ERROR_META}, None


class Breaker:
    """`ekg.core.degrade.FailureBreaker` behind a lock, for concurrent callers.

    Adds a lock, a tally of short-circuited calls and the artefact block; every decision is
    delegated to `FailureBreaker`, so `EKG_STAGE_FAIL_ABORT_CONSEC` applies here too.

    Consecutive failures are counted in completion order. That suffices for deciding whether
    to stop launching calls, since a systemic outage fails every call regardless of order.
    In a tripped run, which calls were short-circuited depends on timing, so that artefact is
    not comparable to another (`llm.breaker_tripped` records this). A completed run is
    identical at any worker count.
    """

    def __init__(self, limit: int | None = None) -> None:
        # Lazy import: nothing in `stages/` imports ekg until it is needed.
        from ekg.core.degrade import FailureBreaker, fail_abort_consec

        self._limit = max(1, limit if limit is not None else fail_abort_consec())
        self._inner = FailureBreaker(self._limit)
        self._lock = threading.Lock()
        self.short_circuited = 0

    def record(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self._inner.record_success()
            else:
                self._inner.record_failure()

    @property
    def tripped(self) -> bool:
        return self._inner.tripped

    @property
    def open(self) -> bool:
        with self._lock:
            return self._inner.tripped

    def note_short_circuit(self) -> None:
        with self._lock:
            self.short_circuited += 1

    def report(self) -> dict:
        return {"tripped": self.tripped, "limit": self._limit,
                "calls_short_circuited": self.short_circuited,
                "reading": ("a tripped breaker means N calls failed back to back, which is an "
                            "outage or an exhausted quota rather than a bad prompt. The run "
                            "stops launching calls and writes what it has; the artefact is a "
                            "record of a failed run and is not comparable to a complete one")
                if self.tripped else "no systemic failure detected"}


def _ok(triple) -> bool:
    """True if this `ask` triple came back usable. Mirrors the fold's own test."""
    try:
        return not (triple[1] or {}).get("error")
    except Exception:                                          # noqa: BLE001 — a bug, not data
        return False


def fan_out(thunks: Sequence[Callable[[], tuple]], *, workers: int = 1,
            progress: Callable[[str], None] | None = None, label: str = "calls",
            every: int = 5, breaker: Breaker | None = None) -> list[tuple]:
    """Run `ask`-shaped thunks concurrently; return their results in submission order.

    `workers <= 1` runs them inline with no pool or threads.

    A thunk that raises is converted to an `ask` error triple and recorded, so one bad call
    does not lose the others. `KeyboardInterrupt`/`SystemExit` still propagate.
    """
    total = len(thunks)
    if total == 0:
        return []
    if workers <= 1:
        out = []
        for i, fn in enumerate(thunks, 1):
            out.append(_run_one(fn, breaker))
            if progress and (i % every == 0 or i == total):
                progress(f"{label} {i}/{total}")
        return out

    done = 0
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="assay") as ex:
        futures = [ex.submit(_run_one, fn, breaker) for fn in thunks]
        # `as_completed` drives the heartbeat only; results are read off `futures` in
        # submission order because `Proposal.extras` merges first-writer-wins.
        for _ in as_completed(futures):
            done += 1
            if progress and (done % every == 0 or done == total):
                progress(f"{label} {done}/{total} ({workers} workers)")
        return [f.result() for f in futures]


def _run_one(fn: Callable[[], tuple], breaker: Breaker | None) -> tuple:
    if breaker is not None and breaker.open:
        breaker.note_short_circuit()
        return ask_error("breaker open: too many consecutive failures, call not attempted")
    try:
        triple = fn()
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:                               # noqa: BLE001 — recorded skip
        triple = ask_error(f"{type(exc).__name__}: {exc}")
    if breaker is not None:
        breaker.record(_ok(triple))
    return triple
