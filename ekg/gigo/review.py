"""GIGO review loop: export the quarantine queue, a human edits it, apply it back.

Mirrors the harmonize review workflow (`harmonize/review.py`): the queue is persisted (here,
as `gigo`/QUARANTINED journal rows), exported to an editable TSV, a human sets the `decision`
column, and `apply` acts on it. The edited TSV is the human-adjudication audit trail.

Decisions (what a reviewer can rule on a quarantined decode):
  * `keep`      — the decode is adequate despite the flag (false positive) → mark gigo OK; the
                  doc becomes trusted downstream.
  * `drop`      — exclude this decode from the KB → mark gigo `error_fatal` (terminal, human-ruled,
                  distinct from QUARANTINED = awaiting review). Downstream stages exclude it; the
                  decision persists so a re-run honours it even if the source file is removed.
                  The decoded text and audit row remain.
  * `reprocess` — the decode was bad but recoverable → clear the `dump_text` and gigo journal rows
                  and the source's decode stamp so the next decode pass re-decodes it (e.g. with a
                  longer --decode-timeout or different config).
  * blank/skip/review — leave pending (still quarantined).

Uses the existing JournalStatus vocabulary; no new enum values.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from ..core import JournalStatus
from ..store import KnowledgeStore
from .assess import GIGO_STAGE

# TSV (not CSV): filenames/paths contain commas; tab never does → no quoting ambiguity, pastes into a sheet.
_EXPORT_COLS = ["doc_id", "filename", "rel_path", "reason", "detail", "decision", "note"]
_VALID_DECISIONS = {"keep", "drop", "reprocess", "skip", "review", ""}
#: The menu shown in the unfilled `decision` cell; the reviewer replaces it with one choice.
#: Deliberately not a recommendation.
_DECISION_MENU = "keep|drop|reprocess"

_PATH_RE = re.compile(r"(/[^\s'\"]+\.[A-Za-z0-9]+)")  # first filesystem path in an error blob


def _tsv_clean(s: str) -> str:
    return (s or "").replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()


def _path_from_error(error: str | None) -> str:
    """Fallback identity source: pull the source path out of a decode `error` blob (the failed
    `Command [... /path/to/file.pdf]` repr). For a store with no `sources` row for a failed
    doc. Returns '' if no path is found."""
    if not error:
        return ""
    m = _PATH_RE.search(error)
    return m.group(1) if m else ""


def _clean_detail(reason: str | None, error: str | None) -> str:
    """Human-useful detail for the review card, not the raw subprocess repr. A decode timeout
    becomes 'timed out after Ns'; otherwise the reason plus a short error tail. The path lives in
    its own column, so it is not repeated here."""
    err = error or ""
    if reason == "decode_timeout":
        m = re.search(r"timed out after ([\d.]+)\s*seconds", err)
        return f"decode timed out after {m.group(1)}s" if m else "decode timed out"
    # Drop the subprocess `Command '[...]'` repr; the source path has its own column.
    tail = re.sub(r"Command\s+'\[.*\]'\s*", "", err, flags=re.DOTALL).strip()
    return (reason or "quarantined") + ((": " + tail[:120]) if tail else "")


def list_quarantined(store: KnowledgeStore) -> list:
    """Every `gigo`/QUARANTINED journal row (the pending review queue)."""
    return [j for j in store.list_journal(status=JournalStatus.QUARANTINED)
            if j.stage == GIGO_STAGE]


def export_reviews(store: KnowledgeStore, path: str, *, dump_manifest: str | None = None) -> int:
    """Write the GIGO quarantine queue to an editable TSV. Identity (filename/rel_path) comes from
    the store's `sources` row, falling back to parsing the path out of the journal `error` for
    a doc with no `sources` row. The `decision` cell shows the menu `keep|drop|reprocess` for the reviewer to
    replace with one choice; `note` is blank for free text. Returns rows written. Read-only on
    the store. `dump_manifest` is accepted for compatibility and ignored."""
    items = list_quarantined(store)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(_EXPORT_COLS) + "\n")
        for j in items:
            src = store.get_source(j.doc_id)
            if src is not None:
                filename, rel_path = src.filename, src.rel_path
            else:  # older store without a sources row: recover identity from the error blob
                p = _path_from_error(j.error)
                rel_path = p
                filename = p.rsplit("/", 1)[-1] if p else ""
            row = {"doc_id": j.doc_id, "filename": filename, "rel_path": rel_path,
                   "reason": j.reason or "", "detail": _clean_detail(j.reason, j.error),
                   "decision": _DECISION_MENU, "note": ""}
            f.write("\t".join(_tsv_clean(str(row[c])) for c in _EXPORT_COLS) + "\n")
    return len(items)


class GigoApplyReport(BaseModel):
    kept: int = 0          # ruled keep → gigo OK (now trusted)
    dropped: int = 0       # ruled drop → gigo error_fatal (excluded, persisted)
    reprocess: int = 0     # ruled reprocess → dump_text row cleared → re-decoded next run
    skipped: int = 0       # blank/skip/review → left quarantined
    warnings: list[str] = Field(default_factory=list)  # unknown doc_id / bad decision

    def summary(self) -> str:
        s = f"kept {self.kept} / dropped {self.dropped} / reprocess {self.reprocess} / skipped {self.skipped}"
        return s + (f" — {len(self.warnings)} warning(s)" if self.warnings else "")


def apply_reviews(store: KnowledgeStore, path: str) -> GigoApplyReport:
    """Apply an edited GIGO review TSV. Per row, act on `decision`. Idempotent + safe to
    re-apply: a doc no longer quarantined (already ruled) is a benign skip, not a warning;
    only an unknown doc_id warns (typo / wrong file)."""
    rep = GigoApplyReport()
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        try:
            di_id, di_dec = header.index("doc_id"), header.index("decision")
        except ValueError:
            rep.warnings.append("missing required column (doc_id/decision); is this a gigo export TSV?")
            return rep
        for lineno, line in enumerate(f, start=2):
            if not line.strip():
                continue
            cells = line.rstrip("\n").split("\t")
            doc_id = cells[di_id] if di_id < len(cells) else ""
            decision = (cells[di_dec] if di_dec < len(cells) else "").strip().lower()
            if not doc_id:
                continue
            # An unedited row still carries the menu string: treat it as unreviewed.
            if decision == _DECISION_MENU:
                decision = ""
            if decision not in _VALID_DECISIONS:
                rep.warnings.append(f"line {lineno}: unknown decision {decision!r} "
                                    f"(keep|drop|reprocess|skip) — skipped")
                rep.skipped += 1
                continue
            existing = store.get_journal(doc_id, GIGO_STAGE)
            if decision in ("", "skip", "review"):
                rep.skipped += 1
            elif decision == "keep":
                store.set_journal(doc_id, GIGO_STAGE, JournalStatus.OK,
                                  reason="reviewed_keep")
                rep.kept += 1
            elif decision == "drop":
                store.set_journal(doc_id, GIGO_STAGE, JournalStatus.ERROR_FATAL,
                                  reason="reviewed_drop")
                rep.dropped += 1
            elif decision == "reprocess":
                # Clear the dump_text row and the decode stamp so the next decode re-decodes
                # this doc; `_decode_done` checks the stamp, so clearing rows alone is not
                # enough. The gigo row is cleared so it is re-assessed.
                store.delete_journal(doc_id, "dump_text")
                store.clear_decode_stamp(doc_id)
                store.delete_journal(doc_id, GIGO_STAGE)
                rep.reprocess += 1
            if existing is None and decision in ("keep", "drop"):
                rep.warnings.append(f"line {lineno}: {decision} on doc_id with no gigo row "
                                    f"(already ruled or typo?): {doc_id}")
    return rep
