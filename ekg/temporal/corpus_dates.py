"""A document's own date, read from the corpus's date manifest.

Some corpora come with each document's date already known to whatever produced them: an export
stamps every record with its last-update date, a registry dump with each version's posting date,
a document system with its revision date. Only the producer knows it, so it writes it next to the
corpus, one JSON object per document:

    {"rel_path": "records/R-17.txt", "start": "2020-01-23",
     "end": "2020-01-23",            # optional, defaults to start
     "display": "Last updated 2020-01-23",   # optional: the date as the producer states it
     "role": "updated_at"}           # optional: what the date is (a `DateRole` value)

The manifest is `<sources>/_dates.jsonl`, or the file named by `EKG_CORPUS_DATES` when the corpus
folder cannot be written. `rel_path` is the document's path relative to the corpus folder. The
date becomes a `DateSource.CORPUS` candidate, which the adjudicator ranks above every date read
from the text (`temporal.adjudicate`). A missing manifest, a missing row or a bad line yields no
candidate, never an error: dating then falls back to the text.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import date
from pathlib import Path

from ..core import DatePrecision, DateRole, DateSource, Ordinal, TemporalValue

_log = logging.getLogger(__name__)

MANIFEST_NAME = "_dates.jsonl"
MANIFEST_ENV = "EKG_CORPUS_DATES"
RESOLVER_VERSION = "corpus-1"

_cache: dict[str, tuple[tuple[int, int], dict[str, TemporalValue]]] = {}
_lock = threading.Lock()


def manifest_path(sources_dir: str | Path) -> Path:
    """The manifest in use: `EKG_CORPUS_DATES` when set, else `<sources>/_dates.jsonl`."""
    env = os.environ.get(MANIFEST_ENV, "").strip()
    return Path(env) if env else Path(sources_dir) / MANIFEST_NAME


def _value(row: dict) -> TemporalValue | None:
    try:
        start = date.fromisoformat(str(row["start"])[:10])
        end = date.fromisoformat(str(row.get("end") or row["start"])[:10])
    except (KeyError, ValueError, TypeError):
        return None
    try:
        role = DateRole(row["role"]) if row.get("role") else DateRole.UNKNOWN
    except ValueError:
        role = DateRole.UNKNOWN
    display = str(row.get("display") or start.isoformat())
    return TemporalValue(start=start, end=end, display=display, precision=DatePrecision.DAY,
                         role=role, source=DateSource.CORPUS, confidence=Ordinal.HIGH,
                         evidence_quote=display, resolver_version=RESOLVER_VERSION)


def _load(path: Path) -> dict[str, TemporalValue]:
    st = path.stat()
    key = (st.st_mtime_ns, st.st_size)
    with _lock:
        hit = _cache.get(str(path))
        if hit is not None and hit[0] == key:
            return hit[1]
    out: dict[str, TemporalValue] = {}
    bad = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            v = _value(row) if isinstance(row, dict) and row.get("rel_path") else None
            if v is None:
                bad += 1
                continue
            out[str(row["rel_path"])] = v
    if bad:
        _log.warning("corpus date manifest %s: %d unreadable line(s) ignored", path, bad)
    with _lock:
        _cache[str(path)] = (key, out)
    return out


def corpus_date(sources_dir: str | Path, rel_path: str) -> TemporalValue | None:
    """The producer-supplied date for one document, or None when the corpus states none."""
    path = manifest_path(sources_dir)
    if not path.is_file():
        return None
    try:
        return _load(path).get(rel_path)
    except OSError:
        return None
