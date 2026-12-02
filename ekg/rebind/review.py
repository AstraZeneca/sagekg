"""The rebind review loop: export the pending candidates, a human rules, apply back.

Same review pattern as `harmonize` and `decode`: a persisted queue, an editable TSV with a
`decision` column, and `--apply-reviews` acting on it. The `source_rebinds` row is the durable
record.

Decisions:
  * `rebind` - one document that moved: carry it over, as the check does for an unambiguous case.
  * `new`    - the new path is a different document: mark the pair `rejected` so the check stops
    asking. The old document keeps its knowledge and path; the new one is ingested separately.
  * blank/skip/review - leave pending.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from .apply import RebindReport, perform_rebind
from .plan import RebindCandidate

_EXPORT_COLS = ["old_doc_id", "old_rel_path", "new_doc_id", "new_rel_path", "method", "basis",
                "decision", "note"]
_VALID_DECISIONS = {"rebind", "new", "skip", "review", ""}
#: the menu in the unfilled `decision` cell; the reviewer replaces it with one choice.
_DECISION_MENU = "rebind|new"


def _tsv_clean(s: str) -> str:
    return (s or "").replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()


def list_pending(store) -> list:
    """The pending queue, as `SourceRebind` rows."""
    return store.pending_rebinds()


def export_reviews(store, path: str) -> int:
    """Write the pending rebind queue to an editable TSV. Read-only on the store; returns rows."""
    items = list_pending(store)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(_EXPORT_COLS) + "\n")
        for r in items:
            row = {"old_doc_id": r.old_doc_id, "old_rel_path": r.old_rel_path,
                   "new_doc_id": r.new_doc_id, "new_rel_path": r.new_rel_path,
                   "method": r.method, "basis": r.basis,
                   "decision": _DECISION_MENU, "note": ""}
            f.write("\t".join(_tsv_clean(str(row[c])) for c in _EXPORT_COLS) + "\n")
    return len(items)


class RebindApplyReport(BaseModel):
    rebound: int = 0       # ruled `rebind` → carried over
    rejected: int = 0      # ruled `new` → recorded as not-the-same-document, never asked again
    skipped: int = 0       # blank/skip/review → left pending
    text_moved: int = 0
    warnings: list[str] = Field(default_factory=list)

    def summary(self) -> str:
        s = (f"rebound {self.rebound} / kept separate {self.rejected} / skipped {self.skipped}"
             f" / text carried {self.text_moved}")
        return s + (f" — {len(self.warnings)} warning(s)" if self.warnings else "")


def apply_reviews(store, path: str, *, sources_dir: Path | str,
                  text_root: Path | str | None = None) -> RebindApplyReport:
    """Apply an edited rebind TSV. Idempotent: a ruled row whose pair is no longer pending
    (already ruled, or unknown) is skipped with a warning."""
    rep = RebindApplyReport()
    pending = {(r.new_doc_id, r.old_doc_id): r for r in list_pending(store)}
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        try:
            i_old, i_new, i_dec = (header.index("old_doc_id"), header.index("new_doc_id"),
                                   header.index("decision"))
        except ValueError:
            rep.warnings.append("missing required column (old_doc_id/new_doc_id/decision); "
                                "is this a rebind export TSV?")
            return rep
        for lineno, line in enumerate(f, start=2):
            if not line.strip():
                continue
            cells = line.rstrip("\n").split("\t")

            def cell(i: int, _cells=cells) -> str:
                return _cells[i] if i < len(_cells) else ""

            old_id, new_id = cell(i_old), cell(i_new)
            decision = cell(i_dec).strip().lower()
            if not old_id or not new_id:
                continue
            if decision == _DECISION_MENU:   # unedited row: not ruled yet, not an error
                decision = ""
            if decision not in _VALID_DECISIONS:
                rep.warnings.append(f"line {lineno}: unknown decision {decision!r} "
                                    f"(rebind|new|skip) — skipped")
                rep.skipped += 1
                continue
            row = pending.get((new_id, old_id))
            if decision in ("", "skip", "review"):
                rep.skipped += 1
                continue
            if row is None:
                rep.warnings.append(f"line {lineno}: no pending rebind for {old_id} -> {new_id} "
                                    f"(already ruled, or a typo)")
                continue
            if decision == "new":
                store.record_rebind(row.model_copy(update={"status": "rejected",
                                                           "decided_by": "human"}))
                rep.rejected += 1
                continue
            cand = RebindCandidate(old_doc_id=row.old_doc_id, old_rel_path=row.old_rel_path,
                                   new_doc_id=row.new_doc_id, new_rel_path=row.new_rel_path,
                                   content_hash=row.content_hash, method=row.method,
                                   basis=row.basis)
            sub = RebindReport()
            if perform_rebind(store, cand, sources_dir=sources_dir, text_root=text_root,
                              decided_by="human", report=sub):
                rep.rebound += 1
                rep.text_moved += sub.text_moved
            rep.warnings.extend(sub.warnings)
    return rep
