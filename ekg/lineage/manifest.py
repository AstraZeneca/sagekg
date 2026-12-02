"""Declared replacements, read from the corpus's lineage manifest.

Some corpora come as a series whose producer knows which document replaces which: a monthly
update replaces last month's issue. Only the producer knows it, so it writes it next to the
corpus, one JSON object per pair:

    {"rel_path": "updates/2026-02.pptx", "supersedes": "updates/2026-01.pptx",
     "declared_at": "2026-02-01T09:00:00+00:00"}

The manifest is `<sources>/_lineage.jsonl`, or the file `EKG_CORPUS_LINEAGE` names (for a corpus
that is not a local folder). Both paths are relative to the corpus folder. The claims stage
reloads it on every run (`resolve_lineage`), because `claims --rebuild`, `redate --apply` and
purge delete the stored relations. A missing manifest declares nothing; a bad line is skipped.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

_log = logging.getLogger(__name__)

MANIFEST_NAME = "_lineage.jsonl"
#: Names the manifest file instead of `<sources>/_lineage.jsonl`.
MANIFEST_ENV = "EKG_CORPUS_LINEAGE"


@dataclass(frozen=True)
class DeclaredReplacement:
    """One manifest line: the document at `new_rel_path` replaces the one at `old_rel_path`."""

    new_rel_path: str
    old_rel_path: str
    declared_at: datetime

    def __str__(self) -> str:
        return f"{self.new_rel_path} replaces {self.old_rel_path} (declared {self.declared_at.isoformat()})"


def manifest_path(sources_dir: str | Path) -> Path:
    """The manifest in use: `EKG_CORPUS_LINEAGE` when set, else `<sources>/_lineage.jsonl`."""
    env = os.environ.get(MANIFEST_ENV, "").strip()
    return Path(env) if env else Path(sources_dir) / MANIFEST_NAME


def readable(sources_dir: str | Path) -> bool:
    """Whether the manifest can be read for this corpus: always with `EKG_CORPUS_LINEAGE`, else
    only when the corpus is a local folder (a remote corpus has no file beside it to read)."""
    from ..decode.provider import is_remote

    return bool(os.environ.get(MANIFEST_ENV, "").strip()) or not is_remote(sources_dir)


def _when(raw) -> datetime | None:
    try:
        at = datetime.fromisoformat(str(raw))
        # In UTC, so declarations order by real time wherever they are compared or sorted.
        return at.astimezone(timezone.utc) if at.tzinfo else at.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError, OverflowError):  # OverflowError: a time UTC cannot hold
        return None


def _pair(row) -> DeclaredReplacement | None:
    if not isinstance(row, dict):
        return None
    new, old, at = row.get("rel_path"), row.get("supersedes"), _when(row.get("declared_at"))
    if not isinstance(new, str) or not isinstance(old, str) or not new or not old or new == old or at is None:
        return None
    return DeclaredReplacement(new_rel_path=new, old_rel_path=old, declared_at=at)


def load_declared(sources_dir: str | Path) -> list[DeclaredReplacement]:
    """Every declared pair, in file order. A line that cannot be read (not UTF-8, not JSON, a
    missing or bad field), or that repeats or reverses an earlier pair, is skipped; the skipped
    lines are counted in one warning. No manifest declares nothing; a manifest that exists but
    cannot be read raises `OSError`, so a caller never mistakes it for one that declares nothing."""
    path = manifest_path(sources_dir)
    if not path.is_file():
        return []
    raw = path.read_bytes()
    out: list[DeclaredReplacement] = []
    seen: set[tuple[str, str]] = set()
    bad = 0
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            pair = _pair(json.loads(line.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError):
            pair = None
        if pair is None or (pair.new_rel_path, pair.old_rel_path) in seen \
                or (pair.old_rel_path, pair.new_rel_path) in seen:
            bad += 1
            continue
        seen.add((pair.new_rel_path, pair.old_rel_path))
        out.append(pair)
    if bad:
        _log.warning("lineage manifest %s: %d line(s) ignored (unreadable, repeated or reversed)", path, bad)
    return out

