"""Document metadata: the columns a profile names, read from a one-record table.

A document that is one record of a table (a one-row CSV, or an Excel file with one sheet and one
data row) decodes to one markdown table (`ekg/decoders/spreadsheet/to_md.py`). Its header and its
single row give the fields the profile's `source_metadata_fields` maps: `{"sender": "SENDER"}`
copies the cell under the SENDER column into the document's `sender`. Nothing here knows which
fields a corpus has; the profile does.

Values are as decoded: a newline is a space, and the CSV reader's type guessing may already have
dropped a leading zero or turned `NA`, `N/A` or `null` into an empty cell.
"""

from __future__ import annotations

import hashlib
import json
import re

from .core import DocFormat, Source

#: How a read went, stored in `sources.metadata_status`.
OK = "ok"
NOT_ONE_RECORD = "not_one_record"
MISSING_COLUMN = "missing_column"
UNREADABLE = "unreadable"

_CELL_SPLIT = re.compile(r"(?<!\\)\|")
_SEPARATOR = re.compile(r"^\|(\s*:?-{3,}:?\s*\|)+\s*$")
#: Header spellings the CSV reader invents for a duplicate or a blank header.
_RENAMED = re.compile(r"^(.*)\.\d+$|^unnamed: \d+$")


def is_tabular(source: Source) -> bool:
    """A document decoded as a table: CSV, XLSX and XLSM all have format XLSX."""
    return source.format == DocFormat.XLSX


def _cells(line: str) -> list[str]:
    inner = line.strip()
    if inner.startswith("|"):
        inner = inner[1:]
    if inner.endswith("|") and not inner.endswith("\\|"):
        inner = inner[:-1]
    return [c.strip().replace("\\|", "|") for c in _CELL_SPLIT.split(inner)]


def _tables(text: str) -> list[list[str]]:
    """The markdown tables in `text`, each as its lines (header, separator, rows)."""
    tables, cur = [], []
    for line in text.splitlines():
        if line.lstrip().startswith("|"):
            cur.append(line)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    return [t for t in tables if len(t) >= 2 and _SEPARATOR.match(t[1].strip())]


def _norm(header: str) -> str:
    return header.strip().casefold()


def read_fields(text: str, fields: tuple[tuple[str, str], ...]) -> tuple[dict[str, str] | None, str]:
    """The profile's fields from a decoded one-record table, and how the read went.

    Returns `(metadata, status)`: the fields in the profile's order with status `ok`, or None and
    `not_one_record` (not exactly one table with exactly one data row, or a mapped column the
    reader had to rename) or `missing_column` (a mapped column is absent)."""
    tables = _tables(text or "")
    if len(tables) != 1 or len(tables[0]) != 3:
        return None, NOT_ONE_RECORD
    header, row = _cells(tables[0][0]), _cells(tables[0][2])
    if len(row) != len(header):
        return None, NOT_ONE_RECORD
    index: dict[str, int] = {}
    for i, h in enumerate(header):
        index.setdefault(_norm(h), i)
    wanted = {_norm(col) for _, col in fields}
    for h in header:
        m = _RENAMED.match(_norm(h))
        if m and (m.group(1) or "") in wanted:
            return None, NOT_ONE_RECORD          # a duplicated or blank mapped header
    if len(index) != len(header) and any(header.count(h) > 1 for h in header
                                         if _norm(h) in wanted):
        return None, NOT_ONE_RECORD
    out: dict[str, str] = {}
    for field, column in fields:
        i = index.get(_norm(column))
        if i is None:
            return None, MISSING_COLUMN
        out[field] = row[i]
    return out, OK


_FIELD_CHARS, _ALL_CHARS = 120, 300


def _cut(text: str, n: int) -> str:
    return text if len(text) <= n else (text[:n].rsplit(" ", 1)[0] or text[:n])


def searchable(metadata: dict[str, str] | None) -> str:
    """A document's metadata as `query` searches it (`doc_fts`): `field: value` per line, each
    value cut at a word boundary to 120 characters, 300 in all."""
    lines = [f"{k}: {_cut(v, _FIELD_CHARS)}" for k, v in (metadata or {}).items() if v and v.strip()]
    return _cut("\n".join(lines), _ALL_CHARS)


def stamp(fields: tuple[tuple[str, str], ...], source: Source) -> str:
    """What a document's metadata was read from: the mapping and the stored text. A row with no
    text hash (an older store) is stamped from its bytes and decoder instead."""
    basis = source.text_hash or f"{source.content_hash}|{source.decoder_version}"
    return hashlib.sha256(json.dumps([list(map(list, fields)), basis],
                                     ensure_ascii=False).encode()).hexdigest()


def with_metadata(source: Source, fields: tuple[tuple[str, str], ...] | None,
                  read: tuple[dict[str, str] | None, str] | None) -> Source:
    """`source` with its metadata set from a read (`read_fields`), stamped against the row it will
    be written as. Unchanged when the profile names no fields or the document is not tabular, so
    the stored metadata is kept (`SqliteStore.add_source`)."""
    if not fields or read is None or not is_tabular(source):
        return source
    metadata, status = read
    return source.model_copy(update={"metadata": metadata, "metadata_status": status,
                                     "metadata_stamp": stamp(fields, source)})


def stale_documents(store, fields: tuple[tuple[str, str], ...] | None) -> list[str]:
    """The tabular documents whose metadata does not match the profile's fields and their text:
    never read, read under another mapping, or read from other text. With an empty mapping, every
    document still holding metadata (to clear). With no mapping (None), none: stored metadata is
    left as it is."""
    if fields is None:
        return []
    out = []
    for doc_id in store.list_source_ids():
        src = store.get_source(doc_id)
        if src is None or not is_tabular(src):
            continue
        if not fields:
            if src.metadata_stamp is not None:
                out.append(doc_id)
        elif src.metadata_stamp != stamp(fields, src):
            out.append(doc_id)
    return out


def orphaned_count(store, fields: tuple[tuple[str, str], ...] | None) -> int:
    """Documents holding metadata while the bound profile names no fields at all."""
    if fields is not None:
        return 0
    return sum(1 for d in store.list_source_ids()
               if (s := store.get_source(d)) is not None and s.metadata_stamp is not None)


def fill(store, text_root, fields: tuple[tuple[str, str], ...], doc_ids: list[str]) -> int:
    """Read (or clear) the metadata of `doc_ids` from their decoded text; returns how many."""
    from .decode import artefact

    n = 0
    for doc_id in doc_ids:
        src = store.get_source(doc_id)
        if src is None:
            continue
        if not fields:
            store.set_source_metadata(doc_id, None, None, None)
        else:
            try:
                text = artefact.read_txt(text_root, doc_id) if text_root is not None else None
            except (artefact.ArtefactMissing, OSError, UnicodeDecodeError):
                text = None
            metadata, status = read_fields(text, fields) if text is not None else (None, UNREADABLE)
            store.set_source_metadata(doc_id, metadata, stamp(fields, src), status)
        n += 1
    return n
