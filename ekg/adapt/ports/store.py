"""Adapter: the assay's store seam, its only write path and one read.

A profiling run spends model tokens and reads documents. Writing to the store lets an operator
answer two questions from the store itself:

    * what the profile cost: the ledger is visible to `llm_usage_rollup()`, where a run's spend
      is summed; and
    * which documents taught it: the artefact names at most 20 evidence ids per proposal
      (`Proposal.as_dict` truncates), so the full set is recorded here.

Two tables, nothing else:

    llm_usage   stage="profile", unit_type="probe", unit_id=<probe id>   one row per probe
    journal     stage="profile", status=OK, reason=<role(s)>             one row per document

Both are operational pipeline state excluded from the portable JSONL dump (`sqlite_store.py`):
they record what a build did, not what it knows. Nothing here touches `sources`, `nodes`,
`entities`, `edges` or the alias index.

`stage="profile"` rather than per-probe stages because `llm_usage_rollup()` groups by `stage`;
probe ids go in `unit_type`/`unit_id`, the dimension ekg uses for units within a stage.

The journal covers the documents the model saw or cited, not every document a leaf was
measured over (`content_scan_chars` covers every readable document). Journalling the whole
corpus would mark every document as having taught the profile; corpus-wide denominators stay in
the artefact's `verification` block.

Writes are two-phase: `record()` buffers with no I/O, and `flush()` opens the store and writes.
The caller writes the artefact first and flushes after, so a locked, missing or read-only store
cannot cost a long measurement; a flush failure is a warning, not an exit code.

`quarantine_counts` opens the store, counts quarantined journal rows by (stage, reason), and
closes. It lives here because `ports/` is the only place ekg may be imported.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Mapping, Protocol

from ekg.core.provenance import git_sha  # noqa: E402

# The role vocabulary written into `journal.reason` lives in `stages/stage1.py`
# (`ROLE_ORDER`, `profiling_roles`) so it is computable without ekg; this file is store
# mechanics only.


class Telemetry(Protocol):
    """All Stage 1 needs of a sink: one buffering call, no I/O."""

    def record(self, *, usage_by_probe: Mapping[str, object],
               roles: Mapping[str, str]) -> None: ...


class StoreTelemetry:
    """Buffers Stage 1's ledger and document roles, then writes them to an ekg store."""

    def __init__(self, store_path: str | Path, run_label: str, *, command: str = "") -> None:
        self.store_path = Path(store_path)
        self.run_label = run_label
        self.command = command
        self._usage: dict[str, object] = {}
        self._roles: dict[str, str] = {}

    # -- phase 1: buffer (called by the stage; no I/O) ------------------------------
    def record(self, *, usage_by_probe: Mapping[str, object],
               roles: Mapping[str, str]) -> None:
        self._usage = dict(usage_by_probe)
        self._roles = dict(roles)

    # -- phase 2: write (called by the command, after the artefact is on disk) ------
    def flush(self) -> dict:
        """Open the store, write the two tables, close. Returns what landed, for the caller
        to print."""
        from ekg.core import JournalStatus
        from ekg.llm import UsageTotals
        from ekg.store import SqliteStore

        if not self.store_path.exists():
            # `SqliteStore` would create it, leaving a store with a profiling ledger and no
            # knowledge. A mistyped path also lands here.
            raise FileNotFoundError(
                f"no ekg store at {self.store_path} — `--store` records into an EXISTING store "
                f"and will not create one")
        store = SqliteStore(self.store_path)
        try:
            store.begin_run(self.run_label, command=self.command,
                            git_sha=git_sha(mark_dirty=True, default="unknown"))
            n_probes = 0
            for probe, usage in sorted(self._usage.items()):
                totals = _as_usage_totals(usage, UsageTotals)
                if totals.n_calls == 0:
                    continue  # `record_llm_usage` would drop it anyway; don't claim a row
                store.record_llm_usage(self.run_label, "profile", "probe", probe, totals)
                n_probes += 1
            for doc_id, role in sorted(self._roles.items()):
                store.set_journal(doc_id, "profile", JournalStatus.OK, reason=role)
            store.finish_run(self.run_label)
        finally:
            store.close()
        return {"store": str(self.store_path), "run_label": self.run_label,
                "probes": n_probes, "documents": len(self._roles)}


def quarantine_counts(store_path: str | Path) -> dict:
    """Read-only: `{(stage, reason): n}` over every quarantined journal row.

    The re-induction trigger is `("ingest", "low_confidence_genre")`: documents whose genre the
    bound profile could not settle. They are rejected before extract, so covering them is
    additive. Other reasons are reported beside it, since a queue that is mostly `decode_fail`
    is not a profile gap.

    Uses `list_journal`, not SQL, so the table has one definition.
    """
    from ekg.core import JournalStatus
    from ekg.store import SqliteStore

    p = Path(store_path)
    if not p.exists():
        raise FileNotFoundError(f"no ekg store at {p}")
    store = SqliteStore(p)
    try:
        rows = store.list_journal(status=JournalStatus.QUARANTINED)
    finally:
        store.close()
    out: dict[tuple[str, str], int] = {}
    for r in rows:
        key = (str(r.stage), str(r.reason or "?"))
        out[key] = out.get(key, 0) + 1
    return out


def _as_usage_totals(usage, totals_cls):
    """The assay's `Usage` -> the engine's `UsageTotals`, by field name.

    A `**`-splat rather than a mapping: `stage1.Usage` uses the engine's field names, so a
    rename on either side fails here.
    """
    return totals_cls(**{f.name: getattr(usage, f.name) for f in fields(usage)})
