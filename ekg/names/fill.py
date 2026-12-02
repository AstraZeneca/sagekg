"""Lint's name fill: read the names of every document that has none for its current bytes and text.

Names only: the notes, claims and pages of a document are not touched, as lint's vector fill
touches only vectors. Model calls run on `workers` threads, one window each, so a long document's
windows are read at once; the store is written on the calling thread only. A window whose reply
does not parse after `_PARSE_ATTEMPTS` calls is skipped, and the document keeps the names of its
other windows, with the skipped windows noted on its row. A document none of whose windows parse,
or whose call keeps failing, is recorded `failed` and the pass goes on; the next lint tries it
again."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from pydantic import BaseModel

from ..core import profile_digest
from ..core.progress import heartbeat, one_line
from ..decode import artefact
from ..extract.llm_extractor import _PARSE_ATTEMPTS, _loads_obj, split_windows, window_chars
from ..llm import (UsageTotals, collect_usage, drain_usage, replay_usage, reset_usage,
                   retry_delay)
from ..orchestrate.errors import TransientError, classify_exception
from .models import NAMES_RULES, NameMention, valid_names

_log = logging.getLogger(__name__)

_SYSTEM = ("You list the names a document contains. Output a single JSON object "
           "{\"names\": [...]}. " + NAMES_RULES
           + " Do not invent names; do not output anything except the JSON object.")

#: Transient-failure retries per window (a gateway blip), as ingest retries a document.
_TRANSIENT_RETRIES = 3


class NamesFill(BaseModel):
    """What one fill pass did, by document."""

    filled: int = 0
    unreadable: int = 0
    failed: int = 0
    names: int = 0
    dropped: int = 0
    skipped_windows: int = 0         # windows whose reply never parsed; their documents kept the rest


@dataclass
class _Read:
    doc_id: str
    names: list[NameMention] = field(default_factory=list)
    dropped: int = 0
    error: str | None = None
    usage: UsageTotals | None = None
    skipped: int = 0                 # windows whose reply never parsed
    skip_note: str | None = None


def _ask(llm, prompt: str) -> dict:
    """One window's reply as a JSON object: a reply that does not parse is asked again, a
    transient failure waits and retries; the last error is raised."""
    transient = 0
    parse = 0
    while True:
        try:
            return _loads_obj(llm.extract(_SYSTEM, prompt, tier="EXTRACT"))
        except json.JSONDecodeError:
            parse += 1
            if parse >= _PARSE_ATTEMPTS:
                raise
        except Exception as exc:  # noqa: BLE001 — classified, then retried or raised
            if isinstance(classify_exception(exc), TransientError) and transient < _TRANSIENT_RETRIES:
                transient += 1
                time.sleep(retry_delay(transient - 1))
                continue
            raise


@dataclass
class _Window:
    """One window's read: its names, or the error that stopped it."""
    names: list[NameMention] = field(default_factory=list)
    dropped: int = 0
    unparsed: str | None = None      # the reply never parsed: the window is skipped
    error: str | None = None         # any other failure: the document fails
    usage: list = field(default_factory=list)


def _read_window(llm, source, part: str, label: str, first, entity_types) -> _Window:
    """One window of one document; runs on a worker thread and never touches the store."""
    reset_usage()
    out = _Window()
    where = f" ({label})" if label else ""
    prompt = (f"Allowed entity types: {', '.join(entity_types)}.\n\n"
              f"Path: {source.rel_path}\n\nText{where}:\n{part}")
    try:
        out.names, out.dropped = valid_names(_ask(llm, prompt).get("names"), text=part,
                                             path=source.rel_path, entity_types=entity_types,
                                             first=first)
    except json.JSONDecodeError as exc:
        out.unparsed = one_line(f"{type(exc).__name__}: {exc}")
    except Exception as exc:  # noqa: BLE001 — the per-document boundary
        out.error = one_line(f"{type(exc).__name__}: {exc}")
    out.usage = drain_usage()
    return out


def _gather(doc_id: str, windows: list[_Window]) -> _Read:
    """A document's read from its windows, in order. Usage is summed on the calling thread."""
    out = _Read(doc_id)
    reset_usage()
    for w in windows:
        replay_usage(w.usage)
    out.usage = collect_usage()
    failed = next((w.error for w in windows if w.error), None)
    unparsed = [w.unparsed for w in windows if w.unparsed]
    if failed or len(unparsed) == len(windows):
        out.error = failed or unparsed[0]
        return out
    for w in windows:
        out.names += w.names
        out.dropped += w.dropped
    if unparsed:
        out.skipped = len(unparsed)
        out.skip_note = f"{len(unparsed)} of {len(windows)} window(s) skipped: {unparsed[0]}"
    return out


def missing_names(store) -> list[str]:
    """The documents with no names read from their current bytes and text."""
    out = []
    for doc_id in store.list_source_ids():
        source = store.get_source(doc_id)
        row = store.inventory_row(doc_id) if source is not None else None
        if source is not None and not (row and row["status"] == "complete"
                                       and row["content_hash"] == source.content_hash
                                       and row["text_hash"] == source.text_hash):
            out.append(doc_id)
    return out


def fill_names(store, project, llm, *, workers: int = 1,
               run_label: str | None = None) -> NamesFill:
    """Read the names of every document `missing_names` lists."""
    report = NamesFill()
    profile = project.profile
    phash = profile_digest(profile)
    store.prune_inventory()
    root = artefact.recorded_text_root(store, project.data_dir)
    todo = []
    for doc_id in missing_names(store):
        source = store.get_source(doc_id)
        base = dict(content_hash=source.content_hash, text_hash=source.text_hash,
                    rel_path=source.rel_path, profile_hash=phash, entity_types=profile.entity_types)
        try:
            if root is None:
                raise artefact.ArtefactMissing("no decoded-text folder is recorded; run decode")
            text = artefact.read_txt(root, doc_id)
        except (artefact.ArtefactMissing, OSError, UnicodeDecodeError) as exc:
            store.set_inventory(doc_id, **base, status="unreadable", error=one_line(exc))
            report.unreadable += 1
            continue
        if source.text_hash and hashlib.sha256(text.encode()).hexdigest() != source.text_hash:
            store.set_inventory(doc_id, **base, status="unreadable",
                                error="the decoded text is not the text decode recorded; run decode")
            report.unreadable += 1
            continue
        if not text.strip():
            store.set_inventory(doc_id, **base, status="unreadable", error="empty decoded text")
            report.unreadable += 1
            continue
        todo.append((source, text, base))

    done = 0
    # Every window of every document is one task, so a long document's windows run at once.
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        jobs = [[pool.submit(_read_window, llm, s, part, label, first, profile.entity_types)
                 for part, label, first in split_windows(t, window_chars())] for s, t, _ in todo]
        for (source, _, base), futures in zip(todo, jobs):
            got = _gather(source.doc_id, [f.result() for f in futures])
            if run_label and got.usage is not None:
                store.record_llm_usage(run_label, "lint", "names", got.doc_id, got.usage)
            if got.error:
                store.set_inventory(got.doc_id, **base, status="failed", error=got.error)
                report.failed += 1
                _log.warning("lint: names of %s not read: %s", source.rel_path, got.error)
            else:
                store.set_inventory(got.doc_id, **base, status="complete", mentions=got.names,
                                    error=got.skip_note)
                report.filled += 1
                report.names += len(got.names)
                report.dropped += got.dropped
                report.skipped_windows += got.skipped
                if got.skip_note:
                    _log.warning("lint: names of %s: %s", source.rel_path, got.skip_note)
            done += 1
            heartbeat(_log, "lint", "documents' names", done, len(todo), f"{report.names} names")
    return report
