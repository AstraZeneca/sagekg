"""Re-date a built store: date every document again with the dating ingest uses, without re-extracting.

Ingest dates a document from deterministic candidates (path, filename, content patterns, venues),
the dates the extraction model reported with the notes, and the corpus date manifest, and asks the
classify model only when the rules' pick is flagged (`resolve.judge_resolution`). `redate` repeats
that for documents already in a store: the deterministic candidates are read again from each
document's decoded text (the stored ones are used when the text is missing), the extraction model's
stored dates and a human's dates are kept, and the manifest is read again. No note is re-extracted.

A document with no recorded genre takes the genre ingest classified it as (its `classify` journal
row); only when there is none is it classified again from its decoded text, by signals only, and an
ambiguous result is not used. Each document's authority is set again from its genre.

The flagged documents are judged first, in a pool and outside any transaction; every result is then
written in one transaction, so a failure part way leaves the store as it was. Revision relations
are ordered by these dates, so they are cleared; claims and pages built on the old dates are stale
until claims and generate run again (`--rebuild`).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from ..classify.classify import classify
from ..core import DateSource, JournalStatus
from ..core.errors import UnknownGenreError
from ..decode import artefact
from ..decode.types import DecodedDocument
from ..llm import collect_usage, reset_usage
from .adjudicate import RESOLVER_VERSION
from .corpus_dates import corpus_date
from .judge import PROMPT_VERSION, JudgeDecision
from .resolve import flags, judge_resolution, resolve_valid_time


@dataclass
class RedateReport:
    documents: int = 0
    changed: int = 0
    corpus_dated: int = 0
    genre_from_journal: int = 0
    reclassified: int = 0
    unclassified: int = 0
    authority_changed: int = 0
    unknown_genre: int = 0
    lineage_cleared: int = 0
    flagged: int = 0
    text_missing: int = 0   # documents with no decoded text: their stored content dates are kept
    judged: Counter = field(default_factory=Counter)   # picked / none / failed / cached
    reasons: Counter = field(default_factory=Counter)


def _latest_candidates(candidates):
    """The candidate rows of the newest resolution pass, without any corpus date (re-read from the
    manifest instead, so an edited manifest takes effect)."""
    if not candidates:
        return []
    newest = max((c.resolver_version or "" for c in candidates), key=_version_key)
    return [c for c in candidates if (c.resolver_version or "") == newest and c.source is not DateSource.CORPUS]


def _version_key(v: str) -> tuple[str, int]:
    """Order `adj-2` before `adj-10`: the text before the trailing number, then the number."""
    m = re.match(r"^(.*?)(\d+)$", v)
    return (m.group(1), int(m.group(2))) if m else (v, -1)


@dataclass
class _Dated:
    doc_id: str
    src: object
    genre: str | None
    authority: object
    rules: object
    text: str
    cands: list
    res: object
    usage: object = None


class _CachedJudge:
    """A `DateJudge` whose decisions are kept in a JSON-lines file keyed by the prompt version,
    the document's bytes and its candidate list, so a dry run's decisions are reused by `--apply`."""

    def __init__(self, inner, path: Path | None) -> None:
        self._inner, self._path, self._seen = inner, path, {}
        if path is not None and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self._seen[rec["key"]] = JudgeDecision(rec["index"], rec["role"], rec["reason"])
        self.hits = 0

    @staticmethod
    def key(content_hash: str, candidates) -> str:
        sig = [(c.start.isoformat() if c.start else None, c.end.isoformat() if c.end else None,
                c.evidence_quote) for c in candidates]
        return hashlib.sha256(json.dumps([PROMPT_VERSION, content_hash, sig]).encode()).hexdigest()

    def for_doc(self, content_hash: str):
        outer = self

        class _One:
            def choose(self, candidates, text, *, filename, roles):
                k = outer.key(content_hash, candidates)
                if k in outer._seen:
                    outer.hits += 1
                    return outer._seen[k]
                d = outer._inner.choose(candidates, text, filename=filename, roles=roles)
                outer._seen[k] = d
                if outer._path is not None:
                    with outer._path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"key": k, "index": d.index, "role": d.role,
                                             "reason": d.reason}) + "\n")
                return d
        return _One()


def redate(store, profile, sources_dir, *, apply: bool, judge=None, workers: int = 1,
           run_date: date | None = None, judge_cache: Path | None = None,
           diff_path: Path | None = None, run_label: str | None = None,
           corpus_dates: dict | None = None) -> RedateReport:
    """Date every document again; with `apply`, persist the dates (and repaired genre and
    authority) and clear lineage, in one transaction. `judge` (a `DateJudge`) is
    asked about flagged documents, `workers` at a time; its decisions are cached in `judge_cache`. `diff_path` receives one line per document whose date changes. `corpus_dates`
    (`{rel_path: TemporalValue}`), when given, is used in place of the corpus date manifest."""
    rep = RedateReport()
    run_date = run_date or date.today()
    text_root = artefact.recorded_text_root(store, None)
    dated = [d for d in (_date_one(store, profile, sources_dir, doc_id, rep, text_root, corpus_dates)
                         for doc_id in store.list_source_ids()) if d is not None]
    flagged = [d for d in dated if flags(d.res, run_date)]
    rep.flagged = len(flagged)
    if judge is not None and flagged:
        cache = _CachedJudge(judge, judge_cache)

        def one(d: _Dated) -> None:
            reset_usage()
            d.res = judge_resolution(d.res, d.cands, d.rules, cache.for_doc(d.src.content_hash),
                                     d.text, d.src.filename, run_date)
            d.usage = collect_usage()
            kind = ("picked" if d.res.reason.startswith("model pick") else
                    "failed" if "model call failed" in d.res.reason else "none")
            rep.judged[kind] += 1

        with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="redate-judge") as ex:
            list(ex.map(one, flagged))
        rep.judged["cached"] = cache.hits
    changed = []
    for d in dated:
        rep.reasons[d.res.reason.split(" conf=")[0].split(" latest of")[0].split(" [flagged")[0]] += 1
        old, new = d.src.valid_time, d.res.valid_time
        if _date_key(old) != _date_key(new):
            rep.changed += 1
            changed.append(d)
    if diff_path is not None:
        _write_diff(diff_path, changed, run_date)
    if apply:
        with store.transaction():
            for d in dated:
                if d.genre != d.src.genre:
                    store.set_source_genre(d.doc_id, d.genre)
                if d.authority != d.src.authority:
                    store.set_source_authority(d.doc_id, d.authority)
                store.record_date_resolution(
                    d.doc_id, d.cands, d.res.valid_time, reason=d.res.reason,
                    needs_review=d.res.needs_review, resolver_version=RESOLVER_VERSION,
                    refresh_card=_date_key(d.src.valid_time) != _date_key(d.res.valid_time))
                if run_label and d.usage is not None and d.usage.n_calls:
                    store.record_llm_usage(run_label, "date", "doc", d.doc_id, d.usage)
            rep.lineage_cleared = store.clear_source_lineage()
    return rep


def _date_key(vt):
    return None if vt is None else (vt.start, vt.end, vt.display, vt.precision, vt.role)


def _write_diff(path: Path, changed, run_date: date) -> None:
    cols = ["doc_id", "rel_path", "genre", "before", "before_display", "after", "after_display",
            "needs_review", "reason"]
    lines = [f"# redate {run_date.isoformat()}: {len(changed)} document(s) change their date",
             "\t".join(cols)]
    for d in changed:
        o, n = d.src.valid_time, d.res.valid_time
        row = [d.doc_id, d.src.rel_path, d.genre or "",
               o.start.isoformat() if o and o.start else "", (o.display or "") if o else "",
               n.start.isoformat() if n and n.start else "", (n.display or "") if n else "",
               "yes" if d.res.needs_review else "", d.res.reason]
        lines.append("\t".join(str(x).replace("\t", " ").replace("\n", " ") for x in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _date_one(store, profile, sources_dir, doc_id, rep: RedateReport, text_root,
              corpus_dates: dict | None = None) -> _Dated | None:
    """One document's genre, authority and date, by the rules (no model call)."""
    src = store.get_source(doc_id)
    if src is None:
        return None
    rep.documents += 1
    ingested = store.notes_content_hash(doc_id) == src.content_hash
    text = ""
    if text_root is not None:
        try:
            text = artefact.read_txt(text_root, doc_id)
        except (artefact.ArtefactMissing, OSError, UnicodeDecodeError):
            text = ""
    genre = src.genre
    # The classify record is of the bytes the notes were built from; it says nothing of others.
    record = store.get_journal(doc_id, "classify") if genre is None and ingested else None
    if record is not None and record.status is JournalStatus.OK and record.reason:
        genre = record.reason
        rep.genre_from_journal += 1
    elif genre is None:
        cls = classify(DecodedDocument(source=src, text=text), profile, llm=None)
        genre = None if cls.low_confidence else cls.genre   # a tie picks the first genre
        if genre is None:
            rep.unclassified += 1
        else:
            rep.reclassified += 1
    rules = profile.effective_date_rules(genre)
    stored = _latest_candidates(store.get_date_candidates(doc_id))
    extra = [c for c in stored if c.source in (DateSource.LLM, DateSource.MANUAL)]
    if not text:   # no decoded text: keep the stored content candidates the text would give
        rep.text_missing += 1
        extra += [c for c in stored if c.source in (DateSource.CONTENT, DateSource.REGISTRY,
                                                    DateSource.METADATA)]
    stated = (corpus_dates.get(src.rel_path) if corpus_dates is not None
              else corpus_date(sources_dir, src.rel_path))
    if stated is not None:
        extra.append(stated)
        rep.corpus_dated += 1
    cands, res = resolve_valid_time(rel_path=src.rel_path, filename=src.filename, rules=rules,
                                    text=text or None, extra_candidates=extra)
    authority = src.authority
    if genre is not None:
        try:
            authority = profile.authority_for_genre(genre)
        except UnknownGenreError:
            rep.unknown_genre += 1   # a genre the profile no longer declares keeps its authority
    if authority != src.authority:
        rep.authority_changed += 1
    return _Dated(doc_id, src, genre, authority, rules, text, cands, res)
