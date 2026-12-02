"""The corpus date manifest from a date column of the corpus's tabular documents.

A tabular export usually states each record's date in a column of its own: when a mail was sent,
when a record was last updated, when a version was posted. That is the producer's own answer, and
`temporal.corpus_dates` carries it: a manifest row becomes a `DateSource.CORPUS` candidate, which
outranks every date read from the text. `redate --from-columns` builds the rows here; without
`--apply` they are used for the preview only, and with `--apply` they are written to the manifest.

It shares the tabular row reader of `decode.source_links` (the link manifest from columns), so one
notion of "a tabular document" serves both.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

from ..core import DateRole
from ..decode.source_links import TABULAR_SUFFIXES, table_rows
from .corpus_dates import _value, manifest_path

_log = logging.getLogger(__name__)

#: The roles a column date may be declared as.
ROLES = tuple(r.value for r in DateRole)


def parse_cell_date(value) -> date | None:
    """One cell's date, or None when it holds no date this reads: a spreadsheet date cell, ISO
    (`2026-07-27T22:34:02`) or RFC 2822 (`Fri, 24 Jul 2026 15:02:25 +0000`), read as the day it
    states. A cell that is a sentence with a date in it is not read: the column is asserted to be
    the date, and choosing a date inside prose is the extractor's job."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    return parsed.date() if parsed is not None else None


def date_from_columns(path: Path, columns: list[str], *, latest: bool = False) -> tuple[date | None, bool]:
    """(the document's date, whether its rows disagree) from the first named column that holds a
    date. Column order is precedence. Every row is read; the earliest date is taken, or the latest
    when `latest` (a column of update dates)."""
    want = {c.strip().lower(): c.strip() for c in columns if c.strip()}
    found: dict[str, list[date]] = {c: [] for c in want.values()}
    for row in table_rows(path):
        for key, value in row.items():
            name = want.get(str(key or "").strip().lower())
            if name is not None and (parsed := parse_cell_date(value)) is not None:
                found[name].append(parsed)
    for name in columns:
        hits = found.get(name.strip(), [])
        if hits:
            return (max(hits) if latest else min(hits)), len(set(hits)) > 1
    return None, False


def manifest_rows(sources_dir: str | Path, paths: list[Path], columns: list[str], *,
                  role: str | None = None) -> tuple[list[dict], dict]:
    """(manifest rows, counts) for the tabular documents among `paths`. `role` is a `DateRole`
    value; `updated_at` takes each document's latest date, any other role its earliest."""
    if role is not None and role not in ROLES:
        raise ValueError(f"unknown date role {role!r}; one of {', '.join(ROLES)}")
    root = Path(sources_dir)
    rows: list[dict] = []
    counts = {"tabular": 0, "dated": 0, "undated": 0, "unreadable": 0, "rows_disagree": 0}
    for p in sorted(paths):
        if p.suffix.lower() not in TABULAR_SUFFIXES:
            continue
        counts["tabular"] += 1
        try:
            found, disagree = date_from_columns(p, columns, latest=role == DateRole.UPDATED_AT.value)
        except Exception as exc:  # noqa: BLE001 — one unreadable file does not stop the manifest
            _log.warning("corpus dates: cannot read %s (%s); no date for it", p, exc)
            counts["unreadable"] += 1
            continue
        if found is None:
            counts["undated"] += 1
            continue
        counts["dated"] += 1
        counts["rows_disagree"] += disagree
        row = {"rel_path": p.relative_to(root).as_posix(), "start": found.isoformat(),
               "display": found.isoformat()}
        if role:
            row["role"] = role
        rows.append(row)
    return rows, counts


def as_manifest(rows: list[dict]) -> dict:
    """`{rel_path: TemporalValue}` for rows, as the manifest reader would give them."""
    return {r["rel_path"]: v for r in rows if (v := _value(r)) is not None}


def write_manifest(sources_dir: str | Path, rows: list[dict], *, force: bool = False) -> Path | None:
    """Write rows to the manifest in use (`<sources>/_dates.jsonl` or `EKG_CORPUS_DATES`) through
    a temporary file. Writes nothing when there are no rows; refuses to replace an existing
    manifest unless `force`, since a producer may have written it."""
    dest = manifest_path(sources_dir)
    if not rows:
        return None
    if dest.exists() and not force:
        raise FileExistsError(f"{dest} exists; pass --force to replace it")
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, dest)
    return dest
