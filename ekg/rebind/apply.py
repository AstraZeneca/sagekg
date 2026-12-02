"""Perform a rebind: carry the document over, move its text, record what was done.

`perform_rebind` serves both the automatic path inside the check and the human path in
`review.py`. They differ only in `decided_by`, so both leave the same audit row.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel, Field

from ..decode import artefact
from ..decode.source import mint_source
from .plan import RebindCandidate, plan_rebinds

_log = logging.getLogger(__name__)


class RebindReport(BaseModel):
    rebound: int = 0        # identities carried over (same bytes, new path)
    parked: int = 0         # candidates left for a human — `sagekg rebind --review`
    text_moved: int = 0     # decoded text files carried over (not re-decoded)
    vanished: int = 0       # registered paths gone with no claimant (reported; `sagekg purge`)
    warnings: list[str] = Field(default_factory=list)

    def summary(self) -> str:
        s = (f"rebound {self.rebound} / parked {self.parked} / text carried {self.text_moved}"
             + (f" / vanished {self.vanished}" if self.vanished else ""))
        return s + (f" — {len(self.warnings)} warning(s)" if self.warnings else "")


def _move_text(text_root: Path | str | None, old_doc_id: str, new_doc_id: str) -> bool:
    """Move the decoded text file to the new doc_id so the next decode does not re-decode it.
    A destination that already exists wins (it was decoded from the same bytes) and the old file
    is dropped. Returns whether a file was moved."""
    if text_root is None:
        return False
    old_p = artefact.doc_path(text_root, old_doc_id)
    new_p = artefact.doc_path(text_root, new_doc_id)
    if not old_p.exists():
        return False
    if new_p.exists():
        old_p.unlink()
        return False
    new_p.parent.mkdir(parents=True, exist_ok=True)
    old_p.replace(new_p)
    return True


def perform_rebind(store, cand: RebindCandidate, *, sources_dir: Path | str,
                   text_root: Path | str | None = None, decided_by: str = "auto",
                   report: RebindReport | None = None) -> bool:
    """Carry one document's identity to its new path. Returns whether it happened.

    Never raises for one candidate: a file that is unreadable or vanished between plan and act,
    or a failed store rebind, becomes a warning on the report."""
    rep = report if report is not None else RebindReport()
    path = Path(sources_dir) / cand.new_rel_path
    try:
        src = mint_source(path, sources_dir=sources_dir)
    except Exception as exc:  # noqa: BLE001 — the file moved again / is unreadable: skip it
        rep.warnings.append(f"{cand.new_rel_path}: cannot read to rebind ({exc})")
        return False
    try:
        store.rebind_doc(cand.old_doc_id, src)
    except Exception as exc:  # noqa: BLE001 — one document, not the pass
        rep.warnings.append(f"{cand.old_rel_path} -> {cand.new_rel_path}: rebind failed ({exc})")
        return False
    if _move_text(text_root, cand.old_doc_id, cand.new_doc_id):
        rep.text_moved += 1
    store.record_rebind(cand.as_rebind(status="done", decided_by=decided_by))
    rep.rebound += 1
    _log.info("rebind: %s -> %s (%s, %s)", cand.old_rel_path, cand.new_rel_path, cand.method,
              decided_by)
    return True


def run_rebind_check(store, paths: list[Path], sources_dir: Path | str, *,
                     text_root: Path | str | None = None) -> RebindReport:
    """The check `decode` and `ingest` run before they do work.

    Automatic candidates are performed; ambiguous ones are parked as `pending` rows and logged
    with the command that reviews them. Returns a report even when nothing moved."""
    plan = plan_rebinds(store, paths, sources_dir)
    rep = RebindReport(vanished=len(plan.vanished))
    if plan.empty():
        if plan.vanished:
            _log.info("rebind: %d registered path(s) are gone with nothing claiming them "
                      "(a deletion, not a move) — knowledge left in place; `sagekg purge` removes it",
                      len(plan.vanished))
        return rep
    for cand in plan.auto:
        perform_rebind(store, cand, sources_dir=sources_dir, text_root=text_root,
                       decided_by="auto", report=rep)
    for cand in plan.rulings:
        store.record_rebind(cand.as_rebind(status="pending", decided_by=""))
        rep.parked += 1
        _log.warning("rebind needs a ruling (%s): %s -> %s", cand.needs, cand.old_rel_path,
                     cand.new_rel_path)
    if rep.parked:
        _log.warning("rebind: %d candidate(s) await a ruling — `sagekg rebind --project <name> "
                     "--export-reviews FILE`, then `--apply-reviews FILE`. Until then each is "
                     "TWO documents in the KB, one of them at a path that no longer exists",
                     rep.parked)
    for w in rep.warnings:
        _log.warning("rebind: %s", w)
    return rep

