"""`--rebuild`: run a stage as if for the first time.

A rebuild first resets the stage: one bulk delete of everything the stage wrote and decided,
human decisions included. The stage then runs as usual and, finding nothing done, does all of it.

  * Upstream stages are never touched.
  * Downstream outputs are not deleted. Each records the versions it was built from, so it goes
    stale and the next ordinary run of that stage redoes exactly what changed.
  * Resume: the reset stores a marker, `rebuilding:<stage>` = the run label, and the stage
    removes it when its run finishes. A rebuild that stopped part way (a crash, a kill, a fatal
    error, a stage's systemic-failure breaker) keeps the marker, so the same command with the
    same `--run-label` skips the reset and carries on. A finished rebuild leaves no marker, so
    the next `--rebuild` resets again under any label. Units that failed during a finished
    rebuild are retried by the next ordinary run.
"""

from __future__ import annotations

import logging

from ..store import KnowledgeStore

_log = logging.getLogger(__name__)

#: The store method that resets each stage that supports `--rebuild`.
RESETS = {
    "decode": "reset_decode",
    "claims": "reset_claims",
    "ingest": "reset_ingest",
    "resolve": "reset_resolve",
    "harmonize": "reset_harmonize",
    "generate": "reset_generate",
}


def marker(stage: str) -> str:
    """The artefact key that marks a rebuild of `stage` in progress."""
    return f"rebuilding:{stage}"


def _finished_key(stage: str) -> str:
    """A key that records a finished rebuild of `stage`. It never blocks a reset; the reset
    deletes it."""
    return f"rebuild:{stage}"


def prepare_rebuild(store: KnowledgeStore, stage: str, run_label: str, **scope) -> bool:
    """Reset `stage` for a rebuild under `run_label`, unless a stopped rebuild under this label
    already reset it. `scope` narrows the reset where the stage takes a selection (ingest:
    `doc_ids`). Returns True when it reset, False when it resumes."""
    if store.get_artefact(marker(stage)) == run_label:
        _log.info("%s: --rebuild resumes %s; its reset already ran", stage, run_label)
        return False
    counts = getattr(store, RESETS[stage])(**scope)
    store.delete_artefact(_finished_key(stage))
    store.set_artefact(marker(stage), run_label)
    _log.info("%s: --rebuild reset (%s)", stage,
              ", ".join(f"{n} {kind}" for kind, n in counts.items()))
    return True


def finish_rebuild(store: KnowledgeStore, stage: str, run_label: str) -> None:
    """Record that the rebuild of `stage` under `run_label` finished: remove its marker, so the
    next `--rebuild` resets again. A marker another label wrote is left alone."""
    if store.get_artefact(marker(stage)) == run_label:
        store.delete_artefact(marker(stage))
