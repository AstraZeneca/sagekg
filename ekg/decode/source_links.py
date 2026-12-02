"""A document's own web links: where it came from, read from the corpus's link manifest.

A note's provenance ends at the corpus file. For a document exported from somewhere else (a feed
row, a file synced from Box, a record downloaded from a registry), the page it came from is a
link, and only whatever produced the corpus knows it. That producer writes the links next to the
corpus, in `<sources>/_links.jsonl`, one JSON object per document:

    {"rel_path": "alerts/A-123.csv",
     "url": "https://www.fda.gov/…",                        # optional: the one link to cite
     "links": {"press release": ["https://www.fda.gov/…"],  # every link, by the producer's role
               "attachments": [{"url": "https://…/deck.pdf", "name": "deck.pdf"}]}}

`rel_path` is the document's path relative to the corpus folder. Without `url`, the link to cite is
the first link of the first role. Only http and https links are kept. The engine knows no role,
column or feed: those stay with the producer, or with `sagekg links --from-columns`, which writes the
manifest from the columns a user names (`write_manifest_from_columns`).

`links_for` is called from `mint_source`, which every path that materializes a `Source` goes
through, so it never raises: its callers read an exception from `mint_source` as "this file is
unreadable, skip it", and a bad manifest line must not quarantine a sound document. `.jsonl` is not
a document format, so the manifest itself is never ingested.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import re
import threading
from pathlib import Path
from urllib.parse import urlparse

from ..core import SourceLink

_log = logging.getLogger(__name__)

MANIFEST_NAME = "_links.jsonl"

#: A cell's JSON may be encoded more than once (a JSON string whose content is JSON); decode until
#: the value stops being a string, at most this many times.
_MAX_JSON_DEPTH = 4
#: Free-text cells (a full email body) can run past the stdlib's 128 KiB field cap, which raises.
_MAX_FIELD_BYTES = 10_000_000
_URL_IN_TEXT = re.compile(r"https?://[^\s<>\"'\[\]{}|\\^`]+", re.IGNORECASE)
_URL_KEY = re.compile(r"url|link|href", re.IGNORECASE)
_NAME_KEY = re.compile(r"name|title|label", re.IGNORECASE)
TABULAR_SUFFIXES = (".csv", ".xlsx", ".xlsm")

Links = dict[str, list[SourceLink]]

_cache: dict[str, tuple[tuple[int, int], dict[str, tuple[str | None, Links]], int]] = {}
_lock = threading.Lock()


def manifest_path(sources_dir: str | Path) -> Path:
    return Path(sources_dir) / MANIFEST_NAME


def _web(url: object) -> str | None:
    """`url` stripped, if it is an http or https link with a host; else None."""
    if not isinstance(url, str):
        return None
    u = url.strip().rstrip(".,;:")
    p = urlparse(u)
    return u if p.scheme.lower() in ("http", "https") and p.netloc else None


def _as_links(value: object) -> list[SourceLink]:
    """The links in one value: a URL string, text holding URLs, a `{url, name}` object, or a list
    of any of these (nested lists flatten). Duplicates keep their first place."""
    out: list[SourceLink] = []
    if isinstance(value, str):
        out = [SourceLink(url=u) for u in (_web(m) for m in _URL_IN_TEXT.findall(value)) if u]
    elif isinstance(value, list):
        for item in value:
            out += _as_links(item)
    elif isinstance(value, dict):
        url = next((_web(v) for k, v in value.items() if isinstance(k, str) and _URL_KEY.search(k)
                    and _web(v)), None)
        name = next((v.strip() for k, v in value.items() if isinstance(k, str) and _NAME_KEY.search(k)
                     and isinstance(v, str) and v.strip()), "")
        if url:
            out = [SourceLink(url=url, name=name)]
        else:
            for v in value.values():
                out += _as_links(v)
    seen: set[str] = set()
    return [x for x in out if not (x.url in seen or seen.add(x.url))]


def cell_links(raw: object) -> list[SourceLink]:
    """The links in one spreadsheet cell, however it holds them: a URL, text with URLs, or JSON
    (a list, an object, possibly encoded more than once)."""
    value = raw
    for _ in range(_MAX_JSON_DEPTH):
        if not isinstance(value, str):
            break
        text = value.strip()
        if not text or text[0] not in "[{\"":
            break
        try:
            value = json.loads(text)
        except ValueError:
            break
    return _as_links(value)


def canonical_url(links: Links) -> str | None:
    """The link to cite when the producer named none: the first link of the first role."""
    return next((ls[0].url for ls in links.values() if ls), None)


def _norm_rel(rel: str) -> str:
    rel = rel.replace("\\", "/").strip()
    while rel.startswith("./"):
        rel = rel[2:]
    return rel.lstrip("/")


def parse_line(line: str) -> tuple[str, str | None, Links] | None:
    """`(rel_path, url, links)` from one manifest line, or None when it names no document or no
    web link. Raises nothing."""
    try:
        obj = json.loads(line)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("rel_path"), str) or not obj["rel_path"].strip():
        return None
    links: Links = {}
    raw = obj.get("links")
    if isinstance(raw, dict):
        for role, value in raw.items():
            found = _as_links(value)
            if found:
                links[str(role).strip() or "link"] = found
    url = _web(obj.get("url")) or canonical_url(links)
    if url is None:
        return None
    if not links:
        links = {"link": [SourceLink(url=url)]}
    return _norm_rel(obj["rel_path"]), url, links


def read_manifest(sources_dir: str | Path) -> tuple[dict[str, tuple[str | None, Links]], int]:
    """`({rel_path: (url, links)}, unreadable_lines)` for the corpus. A missing manifest is empty.
    A later line for the same document wins. Cached per manifest version (mtime and size)."""
    path = manifest_path(sources_dir)
    try:
        st = path.stat()
    except OSError:
        return {}, 0
    key, stamp = str(path), (st.st_mtime_ns, st.st_size)
    with _lock:
        hit = _cache.get(key)
        if hit and hit[0] == stamp:
            return hit[1], hit[2]
    entries: dict[str, tuple[str | None, Links]] = {}
    bad = 0
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                parsed = parse_line(line)
                if parsed is None:
                    bad += 1
                    continue
                entries[parsed[0]] = (parsed[1], parsed[2])
    except (OSError, UnicodeDecodeError) as exc:
        _log.warning("source links: cannot read %s (%s); documents get no links", path, exc)
        return {}, 0
    if bad:
        _log.warning("source links: %d line(s) of %s name no document or no web link; skipped", bad, path)
    with _lock:
        _cache[key] = (stamp, entries, bad)
    return entries, bad


def links_for(sources_dir: str | Path, rel_path: str) -> tuple[str | None, Links | None]:
    """`(url, links)` the manifest gives the document at `rel_path`, or `(None, None)`.
    Never raises (see the module docstring)."""
    try:
        hit = read_manifest(sources_dir)[0].get(_norm_rel(rel_path))
    except Exception:  # noqa: BLE001 — mint_source must not fail over links
        return None, None
    return hit if hit else (None, None)


# ---------------------------------------------------------------- writing a manifest from columns


def table_rows(path: Path):
    """Each row of a tabular document as `{column: value}`."""
    if path.suffix.lower() == ".csv":
        csv.field_size_limit(max(csv.field_size_limit(), _MAX_FIELD_BYTES))
        with path.open(encoding="utf-8-sig", newline="") as fh:
            yield from csv.DictReader(fh)
        return
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("reading Excel needs openpyxl, a dependency of sagekg: reinstall sagekg") from exc

    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        for ws in wb.worksheets:
            rows = ws.iter_rows(values_only=True)
            header = next(rows, None)
            if not header:
                continue
            names = [str(h) if h is not None else "" for h in header]
            for row in rows:
                yield dict(zip(names, row))
    finally:
        wb.close()


def links_from_columns(path: Path, columns: list[str]) -> Links:
    """`{column: links}` from the named columns of every row of a tabular document, in the order
    the columns are named. Columns match case-insensitively; a role is the column name as given."""
    want = {c.strip().lower(): c.strip() for c in columns if c.strip()}
    found: dict[str, list[SourceLink]] = {c: [] for c in want.values()}
    for row in table_rows(path):
        for key, value in row.items():
            role = want.get(str(key or "").strip().lower())
            if role is None or value is None:
                continue
            have = {x.url for x in found[role]}
            found[role] += [x for x in cell_links(str(value) if not isinstance(value, str) else value)
                            if x.url not in have]
    return {k: v for k, v in found.items() if v}


def write_manifest_from_columns(sources_dir: str | Path, paths: list[Path], columns: list[str], *,
                                force: bool = False) -> dict:
    """Write `<sources>/_links.jsonl` from the named columns of the corpus's tabular documents.

    The column order is the citation order: a document's link to cite is the first link of the
    first named column it has. Refuses to replace an existing manifest unless `force`, since a
    producer may have written it. Returns counts."""
    root = Path(sources_dir)
    dest = manifest_path(root)
    if dest.exists() and not force:
        raise FileExistsError(f"{dest} exists; pass --force to replace it")
    lines, counts = [], {"tabular": 0, "with_links": 0, "without_links": 0, "unreadable": 0}
    for p in sorted(paths):
        if p.suffix.lower() not in TABULAR_SUFFIXES:
            continue
        counts["tabular"] += 1
        try:
            links = links_from_columns(p, columns)
        except Exception as exc:  # noqa: BLE001 — one unreadable file does not stop the manifest
            _log.warning("source links: cannot read %s (%s); no links for it", p, exc)
            counts["unreadable"] += 1
            continue
        if not links:
            counts["without_links"] += 1
            continue
        counts["with_links"] += 1
        rel = p.relative_to(root).as_posix()
        lines.append(json.dumps({"rel_path": rel, "url": canonical_url(links),
                                 "links": {k: [x.model_dump(exclude_defaults=True) for x in v]
                                           for k, v in links.items()}}, ensure_ascii=False))
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text("".join(f"{x}\n" for x in lines), encoding="utf-8")
    os.replace(tmp, dest)
    counts["manifest"] = str(dest)
    return counts
