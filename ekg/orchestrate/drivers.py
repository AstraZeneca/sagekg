"""Pipeline drivers — parallel, resilient per-stage orchestration.

`decode` commits each document's text once; `ingest` loads that text and runs
classify→extract→load per document, in parallel, with:
  * **idempotency recomputable from the store** — skip a doc whose notes for the
    current `content_hash` are already materialized, so a wiped journal still resumes;
  * **self-healing re-entry** — delete the doc's prior output before redo;
  * **transient retry / fatal quarantine** via `orchestrate.errors`;
  * the journal written as an audit log, never the resume authority.

Later stages (resolve, harmonize, claims, generate) are driven per entity. All model
tiering flows through `ekg.llm` (per-stage `EKG_MODEL_<STAGE>`).
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
import re
import sqlite3
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from ..claims import ClaimJudge, ClaimsStage, entities_with_changed_evidence
from ..classify import apply_authority, classify
from ..classify.classify import GenreLLM
from ..core import JournalStatus, Tier, git_sha, profile_digest
from ..metadata import is_tabular, read_fields, with_metadata
from ..decode import artefact, decode, decoder_version_for
from ..embed import embed_nodes, record_embed_usage
from ..decode.provider import SourceFetchError, provider_for
from ..decode.source import (_rel_to_corpus, _stable_doc_id, content_hash_of,
                             mint_source)
from ..extract import ExtractLLM, build_default_registry
from ..extract.registry import ExtractorRegistry
from ..generate import PageGenerator, PageLLM
from ..generate.generator import GenerateReport
from ..gigo import GIGO_STAGE, assess as gigo_assess
from ..llm import MODEL_FAILURE_REASONS, collect_usage, ingest_retry_policy, reset_usage, retry_delay
from ..rebind import run_rebind_check
from ..resolve import Adjudicator, ResolveStage, Strategy, load_profile_vocabularies
from ..store import KnowledgeStore
from ..temporal import candidates_from_llm_dates, corpus_date, resolve_valid_time
from ..core.progress import one_line
from .errors import FatalError, TransientError, classify_exception
from .project import Project

_log = logging.getLogger(__name__)

#: Documents between progress heartbeat log lines.
_HEARTBEAT_DOCS = 25

_SUPPORTED = {".pdf", ".pptx", ".docx", ".xlsx", ".xlsm", ".csv", ".txt", ".md", ".markdown", ".html", ".htm",
              ".json", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

# How long the coordinator waits on a queue before checking whether the writer or
# workers are still alive. Only matters on the failure path.
_RESULT_POLL_S = 5.0


def _reasons(counts: dict[str, int]) -> str:
    """` (reason=k, …)`, or empty."""
    return f" ({', '.join(f'{k}={v}' for k, v in sorted(counts.items()))})" if counts else ""


def _review_line(review_needed: int, reasons: dict[str, int]) -> str:
    """The ` / decode review-needed N (reason=k, …)` clause shared by decode and ingest."""
    return f" / decode review-needed {review_needed}{_reasons(reasons)}" if review_needed else ""


class IngestReport(BaseModel):
    ok: int = 0
    skipped: int = 0
    quarantined: int = 0
    gigo_quarantined: int = 0  # decode tagged suspect: classify/extract skipped, doc not promoted
                               # to the KB (parked on a prior verdict or gated now). See `sagekg gigo`.
    by_reason: dict[str, int] = Field(default_factory=dict)
    gigo_reasons: dict[str, int] = Field(default_factory=dict)  # empty_text | decode_garbage | …

    def coverage(self) -> str:
        return (f"ingested {self.ok} / skipped {self.skipped} / quarantined {self.quarantined}"
                f"{_reasons(self.by_reason)}{_review_line(self.gigo_quarantined, self.gigo_reasons)}")


class DecodeReport(BaseModel):
    """What one `decode` pass did. Separate from `IngestReport`: decode counts documents whose
    text it committed (no notes, no LLM); ingest counts documents promoted to the KB."""

    ok: int = 0             # text committed this pass
    skipped: int = 0        # already decoded for this (content_hash, decoder_version), or parked
    quarantined: int = 0    # decode produced no text (decode_timeout / decode_fail) — parked
    review_needed: int = 0  # text committed but tagged suspect — `sagekg gigo`
    by_reason: dict[str, int] = Field(default_factory=dict)
    gigo_reasons: dict[str, int] = Field(default_factory=dict)  # empty_text | decode_garbage | …

    def coverage(self) -> str:
        return (f"decoded {self.ok} / skipped {self.skipped} / quarantined {self.quarantined}"
                f"{_reasons(self.by_reason)}{_review_line(self.review_needed, self.gigo_reasons)}")


def discover(sources_dir: Path, *, pattern: str | None = None,
             exclude: str | None = None) -> list[Path]:
    """Supported files under the corpus, optionally filtered by regex on the path
    (matched against the path *relative to* the corpus root, so you filter on the
    meaningful part, not the absolute prefix). `re.search`, so a bare substring like
    `2026` works.

    `pattern` keeps only matching paths; `exclude` drops matching paths, applied
    after `pattern`, so you can keep a subset and drop a doc type
    (e.g. pattern=`2025`, exclude=`draft`). A path matching both is excluded."""
    root = Path(sources_dir)
    paths = sorted(p for p in provider_for(root).paths() if p.suffix.lower() in _SUPPORTED)
    if pattern:
        rx = re.compile(pattern)
        paths = [p for p in paths if rx.search(str(p.relative_to(root)))]
    if exclude:
        rx_ex = re.compile(exclude)
        paths = [p for p in paths if not rx_ex.search(str(p.relative_to(root)))]
    return paths


def _default_run_label() -> str:
    """A UTC-timestamp pass label when the operator supplies none. A resume must
    pass the same --run-label to append to the same pass."""
    from datetime import datetime, timezone

    return "run-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _log_file() -> str | None:
    """The file the `ekg` logger writes to (`--log-file`), or None."""
    for h in logging.getLogger("ekg").handlers:
        if isinstance(h, logging.FileHandler):
            return h.baseFilename
    return None


def _begin_pass(store, project, run_label: str, command: str, text_root=None) -> None:
    """Open a pass and stamp the profile it is running under.

    `text_root` (when this pass writes decoded text) is recorded in the store, so later
    readers (ingest, lint) look it up instead of being given the path again.

    The profile stamp (name, version, content digest, binding) lets a reader see which
    profile edition each pass ran under. Best-effort: a stamping failure never fails the stage.
    """
    store.begin_run(run_label, command=command, git_sha=git_sha(), log_file=_log_file())
    if text_root is not None:
        store.set_artefact(artefact.TEXT_DIRNAME, text_root)
    if not project.profile_bound:
        return          # a `decode` pass runs before a profile exists — nothing to stamp
    try:
        p = project.profile
        store.stamp_profile(run_label, name=p.name, version=p.version,
                            content_digest=profile_digest(p),
                            bound_from=project.profile_name)
    except Exception:  # noqa: BLE001 — telemetry, never fatal
        pass


def _elapsed_ms(since: float) -> int:
    """Per-step wall-clock in integer ms, from a monotonic clock (each thread times its
    own step; under workers>1 contention inflates absolutes, not relative stage costs)."""
    return int((time.monotonic() - since) * 1000)


def _decode_done(doc_id: str, chash: str, want_version: str, prev, text_root) -> bool:
    """Is this doc's decoded text already on disk AND current?

    The decode cache key is **(content_hash, decoder_version)**, and the artefact is the
    completion signal: `prev` (what the `sources` row records) must match both halves of the
    key and the text file must exist. So:

      * a file whose bytes changed under an unchanged path re-decodes;
      * a decoder version bump re-decodes everything that decoder produced.

    Keyed on the artefact rather than the `dump_text` journal row, so a wiped journal still
    resumes. The journal remains the only record of parked failures, since a failed decode
    produced no text — see `_gigo_verdict`.

    `prev` = the (content_hash, decoder_version) on the doc's `sources` row, or None;
    `text_root` = the resolved artefact directory (`artefact.text_dir(...)`)."""
    return bool(text_root is not None and prev is not None
                and tuple(prev) == (chash, want_version)
                and artefact.doc_path(text_root, doc_id).exists())


def _gigo_verdict(status, ruled_hash: str | None, chash: str) -> str | None:
    """A prior `gigo` review ruling for this content: `"park"`, `"drop"`, `"keep"`, or None.

    Keyed to content_hash, so a changed file is re-assessed instead of inheriting an old ruling.

    * QUARANTINED = pending review -> **park**: reported as review-needed on every pass.
    * ERROR_FATAL = ruled drop -> **drop**: a decided exclusion, reported as a plain skip.
    * OK = reviewed keep -> **keep**: ingest with the deterministic gate bypassed, so the gate
      does not override the human's verdict.

    A `reprocess` ruling deletes the row, which is how a doc gets re-decoded.
    """
    if status is None or ruled_hash != chash:
        return None
    s = getattr(status, "value", status)
    if s == JournalStatus.QUARANTINED.value:
        return "park"
    if s == JournalStatus.ERROR_FATAL.value:
        return "drop"
    return "keep" if s == JournalStatus.OK.value else None


def _artefact_state(doc_id: str, chash: str, path, prev, text_root) -> tuple[str, str | None]:
    """Can ingest load this doc's text? `"current"` | `"stale"` | `"missing"` (+ the detail for the
    quarantine message). Text decoded from other bytes is stale, so it is never ingested under
    this document's provenance."""
    if prev is None or not artefact.doc_path(text_root, doc_id).exists():
        return "missing", None
    if prev[0] != chash:
        return "stale", "the file changed since it was decoded"
    want = decoder_version_for(path)
    if prev[1] != want:
        return "stale", f"decoded by {prev[1]}, current decoder is {want}"
    return "current", None


def _load_decoded_or_fail(path, sources_dir, text_root, *, doc_id: str, chash: str, prev) -> object:
    """The read side of `decode`, and the only way ingest gets text.

    A missing or stale artefact raises a non-retryable `FatalError` naming the command that
    produces it; ingest never falls back to decoding.

    The `Source` is minted from the path (a worker thread cannot open the store). Its
    `decoded_at` / `decoder_version` are empty; `_carry_decode_stamp` restores decode's stamp
    at write time."""
    state, detail = _artefact_state(doc_id, chash, path, prev, text_root)
    if state != "current":
        reason = "no_decoded_text" if state == "missing" else "stale_decoded_text"
        rel = _rel_to_corpus(Path(path), Path(sources_dir))
        raise FatalError(reason, f"{rel}: {detail or 'no decoded text'} — "
                                 f"run `sagekg decode --project <name>` first")
    src = mint_source(path, sources_dir=sources_dir)
    try:
        return artefact.load_decoded(src, text_root)
    except artefact.ArtefactMissing as exc:   # raced with a delete between the check and the read
        raise FatalError("no_decoded_text",
                         f"{exc} — run `sagekg decode --project <name>` first") from exc


def _carry_decode_stamp(store, src):
    """Keep decode's provenance on the `sources` row ingest rewrites.

    Ingest re-mints the Source from the path and persists it with the genre authority and
    resolved `valid_time`. The minted row has no `decoded_at` / `decoder_version`; writing it
    as-is would erase the decode cache key and force the next decode pass to re-decode."""
    if src.decoder_version is not None:
        return src
    prev = store.get_source(src.doc_id)
    if prev is None or prev.decoder_version is None:
        return src
    # `mint_source` reads the document's links from the corpus's link manifest, so `src` normally
    # carries them; `or prev` keeps links the manifest no longer gives (it was moved or removed).
    # `sagekg links --apply` is how a store takes the manifest as it is, removals included.
    return src.model_copy(update={"decoded_at": prev.decoded_at,
                                  "decoder_version": prev.decoder_version,
                                  "text_hash": prev.text_hash,
                                  "source_url": src.source_url or prev.source_url,
                                  "source_links": src.source_links or prev.source_links})


class _GigoQuarantine(Exception):  # noqa: N818 — a control-flow signal, not an error condition
    """GIGO gate verdict during ingest: the decode is suspect (empty_text / decode_garbage),
    so classify/extract are skipped and the doc is not promoted to the KB. Carries the decoded
    doc so the writer can register its source. Distinct from FatalError: it is never written
    as an `ingest` quarantine row and is never retried."""

    def __init__(self, reason: str, detail: str | None, decoded) -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail = detail
        self.decoded = decoded


def _write_gigo_quarantine(store, doc_id, reason, detail, decoded) -> None:
    """Persist an ingest-time GIGO quarantine (serial path, one txn).

    Writes the decoded source's `sources` row plus a `gigo` QUARANTINED row, so the doc is
    visible in `sagekg gigo`. Journal and source rows only; no nodes."""
    with store.transaction():
        store.add_source(_carry_decode_stamp(store, decoded.source))
        store.set_journal(doc_id, GIGO_STAGE, JournalStatus.QUARANTINED,
                          reason=reason, error=detail)


class _EmptyExtract(FatalError):
    """Zero notes. Carries the names the same read found, so a title-only document keeps them."""

    def __init__(self, inventory: dict | None) -> None:
        super().__init__("empty_extract", "extract produced no notes")
        self.inventory = inventory


def _inventory_for(extracted, decoded, profile) -> dict:
    """The `set_inventory` arguments for one extraction: its names and the bytes it read."""
    src = decoded.source
    return dict(content_hash=src.content_hash, text_hash=src.text_hash, rel_path=src.rel_path,
                profile_hash=profile_digest(profile), entity_types=profile.entity_types,
                status="complete", mentions=extracted.names)


def _extract_or_empty(registry, genre, decoded, profile):
    """Extract, treating zero notes as a fatal `empty_extract` quarantine.

    A doc with no notes never enters the resume snapshot (materialized_docs requires a
    nodes row), so reporting it OK would miscount coverage. The quarantine is re-attempted
    next run, since extract yield on OCR-marginal docs is non-deterministic. The names the read
    found are kept all the same (`_EmptyExtract.inventory`)."""
    extracted = registry.extract(genre, decoded, profile)
    if not extracted.nodes:
        raise _EmptyExtract(_inventory_for(extracted, decoded, profile) if extracted.names else None)
    return extracted


def _ingest_pipeline(store, project, registry, genre_llm, path, *, text_root: Path,
                     prev=None, run_label: str | None = None,
                     gigo_override: bool = False, date_judge=None) -> None:
    profile = project.profile
    doc_id = _stable_doc_id(_rel_to_corpus(Path(path), Path(project.sources_dir)))

    # Load, never decode: `decode` is the only decoder, so ingest reads the artefact it
    # committed. A missing/stale artefact quarantines with the command that fixes it.
    decoded = _load_decoded_or_fail(path, project.sources_dir, text_root, doc_id=doc_id,
                                    chash=content_hash_of(path, project.sources_dir), prev=prev)

    # GIGO gate, before any LLM spend. Only fires for text with no recorded verdict
    # (`decode` normally records one, which sets `gigo_override`).
    if not gigo_override:
        verdict = gigo_assess(decoded.text)
        if not verdict.ok:
            raise _GigoQuarantine(verdict.reason, verdict.detail, decoded)

    t = time.monotonic()
    reset_usage()
    cls = classify(decoded, profile, llm=genre_llm)
    if cls.low_confidence or cls.genre is None:
        # `diagnostic()` includes the signal score and the LLM fallback's verdict (when
        # it ran), so the quarantine shows why the gate stayed shut.
        raise FatalError(cls.reason_code, cls.diagnostic())
    # `reason` carries the genre on an OK classify row; it is the only place the store
    # records which genre each document was ingested as. `journal` is excluded from the
    # portable dump, so the genre does not survive a dump/restore.
    store.set_journal(doc_id, "classify", JournalStatus.OK, reason=cls.genre,
                      duration_ms=_elapsed_ms(t))
    if run_label:
        store.record_llm_usage(run_label, "classify", "doc", doc_id, collect_usage())

    # Extract: one LLM read returns notes + date candidates (no separate date request).
    t = time.monotonic()
    reset_usage()
    extracted = _extract_or_empty(registry, cls.genre, decoded, profile)  # may raise
    store.set_journal(doc_id, "extract", JournalStatus.OK, duration_ms=_elapsed_ms(t))
    if run_label:
        store.record_llm_usage(run_label, "extract", "doc", doc_id, collect_usage())

    # Date resolution: pool the extractor's validated date candidates with the
    # deterministic tier, adjudicate role-first, attach valid_time and persist. A doc
    # with no date resolves to None and is excluded from temporal ordering.
    src = apply_authority(decoded.source, cls.genre, profile)
    llm_cands = candidates_from_llm_dates(
        extracted.raw_dates, text=decoded.text, filename=src.filename, rel_path=src.rel_path)
    stated = corpus_date(project.sources_dir, src.rel_path)
    reset_usage()
    cands, res = resolve_valid_time(rel_path=src.rel_path, filename=src.filename,
                                    rules=profile.effective_date_rules(cls.genre),
                                    text=decoded.text,
                                    extra_candidates=llm_cands + ([stated] if stated else []),
                                    judge=date_judge)
    if run_label:
        store.record_llm_usage(run_label, "date", "doc", doc_id, collect_usage())
    src = src.model_copy(update={"valid_time": res.valid_time, "genre": cls.genre})
    # Document metadata from the decoded table, stamped against the row as it is written.
    fields = profile.source_metadata_fields
    row = _carry_decode_stamp(store, src)
    store.add_source(with_metadata(row, fields, read_fields(decoded.text, fields)
                                   if fields and is_tabular(row) else None))
    store.record_date_resolution(doc_id, cands, res.valid_time, reason=res.reason,
                                 needs_review=res.needs_review,
                                 resolver_version=res.resolver_version)

    vectors = embed_nodes(extracted.nodes)   # None when embedding is off or the call failed
    t = time.monotonic()
    # The notes record the content hash they were extracted from; this is the ingest done-signal.
    decoded_row = store.get_source(doc_id)
    store.add_nodes(extracted.nodes, source_content_hash=src.content_hash,
                    source_text_hash=decoded_row.text_hash if decoded_row else None,
                    vectors=vectors)
    store.set_inventory(doc_id, **_inventory_for(extracted, decoded, profile))
    record_embed_usage(store, run_label, "doc", doc_id, vectors)
    store.set_journal(doc_id, "load", JournalStatus.OK, duration_ms=_elapsed_ms(t))


def ingest_one(
    store: KnowledgeStore,
    project: Project,
    registry: ExtractorRegistry,
    genre_llm: GenreLLM | None,
    path: Path,
    *,
    text_root: Path,
    max_retries: int = 3,
    llm_retry: float = 120.0,
    run_label: str | None = None,
    date_judge=None,
) -> tuple[str, str | None]:
    """Ingest one document — load its decoded text, then classify→extract→load. Returns
    (outcome, reason). Never raises.

    On a transient (retryable) failure — a gateway/LLM hiccup such as 429/timeout/
    overloaded or a CLI that received no stdin — wait and retry the doc.
    The wait grows each attempt: `llm_retry` * attempt (so 120/240/360s by default
    over 3 retries), ±10% jitter so concurrent workers don't retry in lockstep.
    Long outages exceed the envelope and quarantine `transient_exhausted` — those
    are reclaimed by a later idempotent re-ingest sweep, not by parking a worker.

    `text_root` is the artefact directory `decode` recorded in the store. Ingest never decodes:
    a doc whose text is absent or describes other bytes quarantines `no_decoded_text` /
    `stale_decoded_text`, naming the command that fixes it.
    """
    rel = _rel_to_corpus(Path(path), Path(project.sources_dir))
    doc_id = _stable_doc_id(rel)
    chash = content_hash_of(path, project.sources_dir)

    # Idempotency, recomputable from the store: notes materialized for these bytes. Compared
    # against the notes' stamp, not `sources.content_hash`, which advances on re-decode while
    # the notes are still the old ones.
    src = store.get_source(doc_id)
    if store.ingested_hash(doc_id) == chash:
        return "skip", None

    # Honor the GIGO verdict `decode` recorded (or a human's ruling over it) before spending
    # anything; see `_gigo_verdict`.
    g = store.get_journal(doc_id, GIGO_STAGE)
    verdict = _gigo_verdict(g.status if g else None, src.content_hash if src else None, chash)
    if verdict == "park":
        return "gigo_quarantine", g.reason        # pending review: still out of the KB
    if verdict == "drop":
        return "skip", None                       # reviewed and excluded: a decided skip
    gigo_override = verdict == "keep"
    prev = (src.content_hash, src.decoder_version) if src else None

    store.delete_doc(doc_id)  # self-healing re-entry
    # Logged after every skip, so it names only the documents this pass works on.
    _log.debug("ingest: %s — classify, extract", rel)

    attempt = 0
    while True:
        t = time.monotonic()
        try:
            _ingest_pipeline(store, project, registry, genre_llm, path, text_root=text_root,
                             prev=prev, run_label=run_label, gigo_override=gigo_override,
                             date_judge=date_judge)
            # Clear any stale ingest-boundary row from a prior failed attempt, so
            # coverage does not count a now-successful doc as quarantined.
            store.delete_journal(doc_id, "ingest")
            return "ok", None
        except _GigoQuarantine as gq:
            # Suspect decode: tag for review, no retry, no `ingest` row. delete_doc first so
            # a prior attempt's partial notes do not survive a doc gated out of the KB.
            store.delete_doc(doc_id)
            store.delete_journal(doc_id, "ingest")   # clear any stale ingest-boundary row
            _write_gigo_quarantine(store, doc_id, gq.reason, gq.detail, gq.decoded)
            return "gigo_quarantine", gq.reason
        except Exception as exc:  # noqa: BLE001 — the per-doc boundary
            err = classify_exception(exc)
            if isinstance(err, TransientError) and attempt < max_retries:
                attempt += 1
                store.set_journal(doc_id, "ingest", JournalStatus.ERROR_TRANSIENT,
                                  error=str(err), duration_ms=_elapsed_ms(t))
                time.sleep(retry_delay(attempt - 1, base=llm_retry))  # shared timing
                continue
            reason = err.reason_code if isinstance(err, FatalError) else "transient_exhausted"
            # time-to-failure for this attempt (e.g. how long an image-only PDF spent
            # in decode before classify short-circuited to empty_text_layer).
            store.set_journal(
                doc_id, "ingest", JournalStatus.QUARANTINED, reason=reason, error=str(err),
                duration_ms=_elapsed_ms(t),
            )
            if getattr(exc, "inventory", None):
                store.set_inventory(doc_id, **exc.inventory)
            return "quarantine", reason


# --------------------------------------------------------------- writer actor
# At workers>1 the slow per-doc work (decode, classify, extract) runs in N compute
# threads that never touch SQLite; a single writer thread owns the only mutating
# connection and applies each doc in one `BEGIN IMMEDIATE … COMMIT`, so connections
# never contend for the write lock. The pipeline is LLM-bound, so one writer keeps up.

# SQLITE_BUSY retries inside the writer — covers a stray reader (the status tool) or
# an auto-checkpoint bouncing a single commit.
_WRITER_BUSY_RETRIES = 5
_WRITER_BUSY_BASE_S = 0.1


@dataclass(frozen=True)
class _DocResult:
    """Immutable hand-off from a compute worker to the single writer, shared by `decode` and
    `ingest`. The worker has done all the slow work; the writer only persists."""

    outcome: str                                  # "ok" | "skip" | "quarantine" | …
    doc_id: str | None = None
    source: object | None = None                  # ok: the authority-stamped Source
    nodes: list = field(default_factory=list)     # ok: extracted notes (materialized)
    vectors: object | None = None                 # ok: the notes' NodeVectors (None = keyword-only)
    durations: dict = field(default_factory=dict)  # ok: {stage: ms} for decode/classify/extract
    tokens: dict = field(default_factory=dict)     # ok: {stage: UsageTotals} for classify/extract
    genre: str | None = None                      # ok: what classify decided
    date_candidates: list = field(default_factory=list)  # ok: temporal candidates
    date_resolution: object | None = None          # ok: the adjudicated Resolution
    reason: str | None = None                     # quarantine: reason code
    error: str | None = None                      # quarantine: message
    fail_ms: int | None = None                    # quarantine: time-to-failure
    decoded: object | None = None                 # decode: the DecodedDocument to commit
    gigo_reason: str | None = None                 # GIGO: reason code if the decode is quarantined
    gigo_detail: str | None = None                 # GIGO: human-readable detail for the review card
    inventory: dict | None = None                  # ingest: the names read, as `set_inventory` takes them
    meta_fields: tuple | None = None               # ingest: the profile's metadata fields
    meta_read: tuple | None = None                 # ingest: (metadata, status) read from the text


def _ingest_extract(
    project, registry, genre_llm, path, done, *,
    text_root, max_retries=3, llm_retry=120.0, decoded_snap=None, gigo_rulings=None,
    date_judge=None,
) -> _DocResult:
    """Compute half of ingest (no SQLite): load the decoded text, classify, extract, with
    transient retry — returning an immutable result the writer persists. Resume is decided
    against the in-memory snapshots read once on the coordinator, so a worker never opens the
    store. Always returns a `_DocResult`; never raises.

    `decoded_snap` = `{doc_id: (content_hash, decoder_version)}` from the `sources` rows; with
    the text file under `text_root` it decides whether the artefact is current for these bytes.

    Transient retry/backoff sleeps happen in the worker, so a doc waiting out a gateway
    error never stalls the writer or the other workers."""
    rel = _rel_to_corpus(Path(path), Path(project.sources_dir))
    doc_id = _stable_doc_id(rel)
    try:
        chash = content_hash_of(path, project.sources_dir)
    except Exception as exc:  # noqa: BLE001 — file vanished/unreadable: terminal, not a crash
        return _DocResult("quarantine", doc_id=doc_id, reason="error", error=str(exc), fail_ms=0)

    if done.get(doc_id) == chash:                   # already materialized for this content
        return _DocResult("skip", doc_id=doc_id)

    # Honor the GIGO verdict before spending anything (as in `ingest_one`). `gigo_rulings` =
    # {doc_id: (status, content_hash, reason)}, read once on the coordinator.
    ruling = (gigo_rulings or {}).get(doc_id)
    verdict = _gigo_verdict(ruling[0] if ruling else None,
                            ruling[1] if ruling else None, chash)
    if verdict == "park":
        return _DocResult("gigo_parked", doc_id=doc_id, reason=ruling[2] if ruling else None)
    if verdict == "drop":
        return _DocResult("skip", doc_id=doc_id)
    gigo_override = verdict == "keep"
    prev = (decoded_snap or {}).get(doc_id)

    # Logged after every skip: names the document this worker is on.
    _log.debug("ingest: %s — classify, extract", rel)

    attempt = 0
    while True:
        t = time.monotonic()
        durations: dict[str, int] = {}
        tokens: dict = {}
        try:
            # Load, never decode. A missing or stale artefact raises a FatalError
            # (no_decoded_text / stale_decoded_text) and lands in the quarantine taxonomy.
            decoded = _load_decoded_or_fail(path, project.sources_dir, text_root,
                                            doc_id=doc_id, chash=chash, prev=prev)

            # GIGO gate (as in the serial path): fires only for text with no recorded verdict.
            # Carried to the writer as a `gigo_quarantine` result; no LLM spent.
            if not gigo_override:
                verdict = gigo_assess(decoded.text)
                if not verdict.ok:
                    return _DocResult("gigo_quarantine", doc_id=doc_id, decoded=decoded,
                                      gigo_reason=verdict.reason, gigo_detail=verdict.detail)

            # The profile is read here, at the first step that needs one (classify).
            profile = project.profile
            # Bracket each LLM stage with reset/collect so its tokens attribute to
            # this doc. Runs on the worker thread (thread-local buffer); the writer
            # persists the totals. classify may be signal-only (no LLM) -> n_calls=0.
            t0 = time.monotonic()
            reset_usage()
            cls = classify(decoded, profile, llm=genre_llm)
            if cls.low_confidence or cls.genre is None:
                raise FatalError(cls.reason_code, cls.diagnostic())
            source = apply_authority(decoded.source, cls.genre, profile)
            durations["classify"] = _elapsed_ms(t0)
            tokens["classify"] = collect_usage()

            # Extract: one LLM read -> notes + date candidates (no separate date request).
            t0 = time.monotonic()
            reset_usage()
            extracted = _extract_or_empty(registry, cls.genre, decoded, profile)
            notes = list(extracted.nodes)
            durations["extract"] = _elapsed_ms(t0)
            tokens["extract"] = collect_usage()

            # Date resolution — pure, on the worker; the writer persists. Pool the
            # extractor's validated date candidates with the deterministic tier and
            # adjudicate role-first.
            llm_cands = candidates_from_llm_dates(
                extracted.raw_dates, text=decoded.text, filename=source.filename,
                rel_path=source.rel_path)
            stated = corpus_date(project.sources_dir, source.rel_path)
            reset_usage()
            cands, res = resolve_valid_time(
                rel_path=source.rel_path, filename=source.filename,
                rules=profile.effective_date_rules(cls.genre), text=decoded.text,
                extra_candidates=llm_cands + ([stated] if stated else []), judge=date_judge)
            tokens["date"] = collect_usage()
            source = source.model_copy(update={"valid_time": res.valid_time, "genre": cls.genre})
            # Read on the worker; stamped by the writer against the row it writes.
            fields = profile.source_metadata_fields
            meta_read = (read_fields(decoded.text, fields)
                         if fields and is_tabular(source) else None)
            vectors = embed_nodes(notes)       # on the worker, so the writer only persists

            return _DocResult("ok", doc_id=doc_id, source=source, nodes=notes, vectors=vectors,
                              durations=durations, tokens=tokens, genre=cls.genre,
                              date_candidates=cands, date_resolution=res,
                              inventory=_inventory_for(extracted, decoded, profile),
                              meta_fields=fields, meta_read=meta_read)
        except Exception as exc:  # noqa: BLE001 — the per-doc boundary
            err = classify_exception(exc)
            if isinstance(err, TransientError) and attempt < max_retries:
                attempt += 1
                time.sleep(retry_delay(attempt - 1, base=llm_retry))  # shared timing
                continue
            reason = err.reason_code if isinstance(err, FatalError) else "transient_exhausted"
            return _DocResult("quarantine", doc_id=doc_id, reason=reason,
                              error=str(err), fail_ms=_elapsed_ms(t),
                              inventory=getattr(exc, "inventory", None))


def _apply_once(store: KnowledgeStore, res: _DocResult,
                run_label: str | None = None) -> tuple[str, str | None]:
    """Persist one ingest result in a single atomic transaction (writer thread only).
    `delete_doc` (self-healing re-entry) + all writes for the doc commit
    together or not at all. Returns the tally tuple (outcome, reason)."""
    # A doc parked on a prior GIGO verdict: nothing to write, it is already recorded.
    if res.outcome == "gigo_parked":
        return "gigo_quarantine", res.reason
    # GIGO quarantine (worker path): suspect decode, no notes. Register the source and tag for
    # review. delete_doc first so partial notes from a prior attempt do not survive.
    if res.outcome == "gigo_quarantine":
        with store.transaction():
            store.delete_doc(res.doc_id)
            store.delete_journal(res.doc_id, "ingest")
            store.add_source(_carry_decode_stamp(store, res.decoded.source))
            store.set_journal(res.doc_id, GIGO_STAGE, JournalStatus.QUARANTINED,
                              reason=res.gigo_reason, error=res.gigo_detail)
        return "gigo_quarantine", res.gigo_reason
    with store.transaction():
        store.delete_doc(res.doc_id)  # clear any prior output before redo
        if res.outcome == "ok":
            # The worker re-minted this Source from the path, so it has no decoder stamp; keep
            # decode's, or the next decode pass re-decodes the doc.
            store.add_source(with_metadata(_carry_decode_stamp(store, res.source),
                                           res.meta_fields, res.meta_read))
            # Date resolution rows, persisted in the same txn as the source they date.
            if res.date_resolution is not None:
                dr = res.date_resolution
                store.record_date_resolution(
                    res.doc_id, res.date_candidates, dr.valid_time, reason=dr.reason,
                    needs_review=dr.needs_review, resolver_version=dr.resolver_version)
            t = time.monotonic()
            decoded_row = store.get_source(res.doc_id)
            store.add_nodes(res.nodes, source_content_hash=res.source.content_hash,
                            source_text_hash=decoded_row.text_hash if decoded_row else None,
                            vectors=res.vectors)
            if res.inventory is not None:
                store.set_inventory(res.doc_id, **res.inventory)
            load_ms = _elapsed_ms(t)
            # Per-(doc, stage) timing; the `decode` row belongs to the decode stage.
            # `reason` = the genre the worker assigned (see the serial path).
            store.set_journal(res.doc_id, "classify", JournalStatus.OK, reason=res.genre,
                              duration_ms=res.durations.get("classify"))
            store.set_journal(res.doc_id, "extract", JournalStatus.OK,
                              duration_ms=res.durations.get("extract"))
            store.set_journal(res.doc_id, "load", JournalStatus.OK, duration_ms=load_ms)
            # Token usage per LLM stage, persisted in the same txn as the doc's notes.
            if run_label:
                for stage, totals in res.tokens.items():
                    store.record_llm_usage(run_label, stage, "doc", res.doc_id, totals)
                record_embed_usage(store, run_label, "doc", res.doc_id, res.vectors)
            # Clear any stale ingest-boundary row from a prior failed attempt so a
            # now-successful doc is not counted as quarantined.
            store.delete_journal(res.doc_id, "ingest")
            return "ok", None
        store.set_journal(res.doc_id, "ingest", JournalStatus.QUARANTINED,
                          reason=res.reason, error=res.error, duration_ms=res.fail_ms)
        if res.inventory:
            store.set_inventory(res.doc_id, **res.inventory)
        return "quarantine", res.reason


def _write_decode_failure(store: KnowledgeStore, doc_id: str, reason: str,
                          error: str, fail_ms: int | None, source=None) -> None:
    """Record a decode failure (timeout / decode_fail) as a quarantine, in one txn.

    Writes two journal rows: `dump_text` QUARANTINED (parks the doc so a re-run skips it
    instead of repeating the timeout) and `gigo` QUARANTINED (the review queue, so
    `sagekg gigo --export/--apply` can rule reprocess|drop). Journal rows only; never delete_doc.

    When `source` (a Source minted from the path) is given, also writes its `sources` row so
    the failed doc is registered by identity. Its `decoded_at` stays NULL, meaning "seen but
    not decoded". As in `_write_decode`, the bytes the KB was built from keep the previous row's
    date, genre and authority."""
    def _persist() -> None:
        if source is not None:
            prev = store.get_source(doc_id)
            if prev is not None and store.notes_content_hash(doc_id) == source.content_hash:
                store.add_source(source.model_copy(update={
                    "valid_time": prev.valid_time, "genre": prev.genre, "authority": prev.authority}))
            else:
                store.add_source(source)
        store.set_journal(doc_id, artefact.DECODE_STAGE, JournalStatus.QUARANTINED,
                          reason=reason, error=error, duration_ms=fail_ms)
        store.set_journal(doc_id, GIGO_STAGE, JournalStatus.QUARANTINED,
                          reason=reason, error=error)
    if store._in_txn:
        _persist()
    else:
        with store.transaction():
            _persist()


def _write_decode(store: KnowledgeStore, res: _DocResult, text_root: Path) -> None:
    """Commit one doc's decode: the text file, its `sources` identity row, the `dump_text`
    journal row and the GIGO verdict. Writer-thread only; one txn (its own, or the caller's).

    Every decoded doc gets a `sources` row carrying the `(content_hash, decoder_version)` decode
    cache key, so this write and the text file must land together.

    A suspect decode's text is written anyway so the reviewer can see it; the QUARANTINED
    `gigo` row, not deletion, keeps downstream stages from trusting it.

    The minted row has no date, no genre and the default authority. A re-decode of the bytes the
    KB was built from keeps the previous row's: ingest skips those bytes, so nothing else restores
    them. Other bytes get them from their own ingest."""
    def _persist() -> None:
        update = {"text_hash": hashlib.sha256(res.decoded.text.encode("utf-8")).hexdigest()}
        prev = store.get_source(res.doc_id)
        if prev is not None and store.notes_content_hash(res.doc_id) == res.decoded.source.content_hash:
            update |= {"valid_time": prev.valid_time, "genre": prev.genre, "authority": prev.authority}
        store.add_source(res.decoded.source.model_copy(update=update))
        store.set_journal(res.doc_id, artefact.DECODE_STAGE, JournalStatus.OK,
                          duration_ms=res.durations.get("decode"))
        if res.gigo_reason is None:
            store.set_journal(res.doc_id, GIGO_STAGE, JournalStatus.OK,
                              duration_ms=res.durations.get("gigo"))
        else:
            store.set_journal(res.doc_id, GIGO_STAGE, JournalStatus.QUARANTINED,
                              reason=res.gigo_reason, error=res.gigo_detail,
                              duration_ms=res.durations.get("gigo"))
        # Decode throughput telemetry.
        if res.durations.get("decode") is not None:
            store.set_journal(res.doc_id, "decode", JournalStatus.OK,
                              duration_ms=res.durations["decode"])

    artefact.write_doc(text_root, res.doc_id, res.decoded)     # per-doc text file
    if store._in_txn:
        _persist()
    else:
        with store.transaction():
            _persist()


def _apply_decode(store: KnowledgeStore, res: _DocResult, text_root: Path) -> tuple[str, str | None]:
    """Writer half of `decode`: commit the artefact, or park a decode that produced no text.
    A fetch that failed writes nothing, so the document is tried again on the next pass."""
    if res.outcome == "fetch_failed":
        return "quarantine", res.reason
    if res.outcome == "decode_failed":
        # No text to commit or assess; record the failure so it appears in `sagekg gigo`.
        _write_decode_failure(store, res.doc_id, res.reason, res.error, res.fail_ms,
                              source=res.source)
        return "quarantine", res.reason
    _write_decode(store, res, text_root)
    if res.gigo_reason is not None:
        return "review_needed", res.gigo_reason
    return "ok", None


def _apply_with_retry(apply_one, store: KnowledgeStore, res: _DocResult) -> tuple[str, str | None]:
    """Writer-side persist with whole-txn retry on a transient SQLITE_BUSY/locked.
    A skip touches nothing. Any non-busy write failure propagates → the writer
    thread dies → the coordinator aborts the run (a writer that can't commit is
    fatal); it never silently drops a doc."""
    if res.outcome == "skip":
        return "skip", None
    attempt = 0
    while True:
        try:
            return apply_one(store, res)
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if ("locked" in msg or "busy" in msg) and attempt < _WRITER_BUSY_RETRIES:
                attempt += 1
                time.sleep(_WRITER_BUSY_BASE_S * attempt * random.uniform(0.9, 1.1))
                continue
            raise


def _drive(paths, *, project: Project, workers: int, run_label: str, command: str, tally,
           serial_one, snapshot, compute, apply_one,
           store: KnowledgeStore | None = None, text_root: Path | None = None) -> None:
    """The per-document drive shared by `decode` and `ingest`: serial in-process, or the
    writer-actor topology at workers>1. One implementation keeps resume, abort and
    backpressure behaviour identical for both stages.

    `serial_one(store, path)` computes AND persists on one thread (workers=1). At workers>1,
    `snapshot(store)` reads the resume state ONCE, here, on a short-lived connection (a worker
    must never open the store); `compute(path, snap)` is the slow half on a worker thread and
    `apply_one(store, res)` the persist half on the single writer. Both halves speak `_DocResult`.

    `text_root` is passed only by the stage that writes the decoded text; `_begin_pass` records
    it in the store for later readers.
    """
    if workers == 1:
        s = store or project.open_store()
        _begin_pass(s, project, run_label, command, text_root=text_root)
        for p in paths:
            tally(*serial_one(s, p))
        s.finish_run(run_label)
        return

    # Many workers, one committer. N compute threads do the slow work (no SQLite) and `put()` an
    # immutable `_DocResult` on a bounded queue; a single writer thread owns the only mutating
    # connection and persists each doc in one `BEGIN IMMEDIATE`. The bounded queue gives
    # backpressure. An `abort` event unblocks workers from a full queue when the writer dies, so
    # the run aborts instead of hanging.
    from queue import Empty, Full, Queue

    probe = project.open_store()
    try:
        snap = snapshot(probe)
    finally:
        probe.close()

    work: Queue = Queue()
    for p in paths:
        work.put(p)
    result_q: Queue = Queue(maxsize=max(workers * 4, 8))  # workers -> writer
    ack_q: Queue = Queue()                                # writer -> coordinator
    abort = threading.Event()
    writer_failure: list[BaseException] = []

    def _worker() -> None:
        while not abort.is_set():
            try:
                p = work.get_nowait()
            except Empty:                     # no work left -> this worker is done
                return
            res = compute(p, snap)
            while not abort.is_set():          # backpressure, but never hang on abort
                try:
                    result_q.put(res, timeout=_RESULT_POLL_S)
                    break
                except Full:
                    continue

    def _writer() -> None:
        # The single owner of the only mutating connection (opened + closed in this thread —
        # sqlite3 forbids cross-thread use). A write that fails for a non-transient reason is
        # fatal: record it, set `abort`, exit -> the coordinator turns that into a run abort.
        s = project.open_store()
        _begin_pass(s, project, run_label, command, text_root=text_root)
        try:
            while not abort.is_set():
                try:
                    res = result_q.get(timeout=_RESULT_POLL_S)
                except Empty:
                    # Done iff no worker can still produce AND nothing is queued.
                    if not any(w.is_alive() for w in workers_list) and result_q.empty():
                        return
                    continue
                if res is None:               # wake-up sentinel (clean shutdown)
                    continue                  # re-check `abort` at the loop top
                try:
                    ack_q.put(_apply_with_retry(apply_one, s, res))
                except BaseException as exc:  # noqa: BLE001 — writer death is fatal
                    writer_failure.append(exc)
                    abort.set()
                    return
        finally:
            s.finish_run(run_label)
            s.close()

    workers_list = [threading.Thread(target=_worker, name=f"ekg-{command}-{i}")
                    for i in range(workers)]
    writer = threading.Thread(target=_writer, name="ekg-writer")
    for w in workers_list:
        w.start()
    writer.start()

    # Exactly one ack per path (skip/ok/quarantine all ack). Never block forever: if the writer
    # has died or the whole pipeline has exited with docs undelivered, abort deterministically
    # instead of waiting.
    collected = 0
    while collected < len(paths):
        try:
            tally(*ack_q.get(timeout=_RESULT_POLL_S))
            collected += 1
        except Empty:
            if writer_failure or not writer.is_alive():
                break  # writer gone -> remaining docs can never be acked
    abort.set()  # release any worker parked on a full queue
    try:
        result_q.put_nowait(None)  # wake the writer from its get() at once
    except Full:
        pass                       # already busy -> it'll see `abort` next loop
    for w in workers_list:
        w.join()
    writer.join()
    # Drain any acks that landed between the last poll and the joins.
    while True:
        try:
            tally(*ack_q.get_nowait())
            collected += 1
        except Empty:
            break
    if writer_failure:
        raise RuntimeError(
            f"{command} writer thread failed — aborting the run rather than "
            f"silently dropping documents: {writer_failure[0]!r}"
        ) from writer_failure[0]
    if collected < len(paths):
        raise RuntimeError(
            f"{command} pipeline delivered {collected} of {len(paths)} documents "
            "before all threads exited — aborting rather than hanging"
        )


def _heartbeat(command: str, seen: list[int], total: int, report) -> None:
    """One coverage line every `_HEARTBEAT_DOCS` documents (and on the last). Called from the
    tally, which both the serial loop and the writer thread pass through."""
    if seen[0] % _HEARTBEAT_DOCS == 0 or seen[0] == total:
        _log.info("%s: %d/%d documents — %s", command, seen[0], total, report.coverage())


def _rebind_check(project: Project, paths, *, text_root, store: KnowledgeStore | None = None,
                  enabled: bool = True) -> None:
    """The rebind check — runs on the coordinator before decode or ingest does any work.

    A whole-corpus decision that must be settled before the first worker mints a doc_id. Costs
    one SELECT when nothing moved (`plan_rebinds`).

    Never fatal: on failure the moved document is treated as a new one.
    """
    if not enabled or not paths:
        return
    s = store or project.open_store()
    try:
        run_rebind_check(s, paths, project.sources_dir, text_root=text_root)
    except Exception as exc:  # noqa: BLE001 — a check must not be the reason a pass fails
        _log.warning("rebind check skipped (%s) — the pass continues; a moved document will be "
                     "decoded as a new one", exc)
    finally:
        if store is None:
            s.close()


# ------------------------------------------------------------------------ decode
# The corpus is decoded once, by this stage, and every later stage reads the artefact it commits
# (`ekg/decode/artefact.py`).

def _doc_id_of(project: Project, path) -> str:
    return _stable_doc_id(_rel_to_corpus(Path(path), Path(project.sources_dir)))


def _decode_skip(doc_id: str, chash: str, path, prev, ruling, text_root: Path) -> bool:
    """Leave this doc alone? Either its artefact is already current for these bytes
    (`_decode_done`), or a GIGO verdict parks it. A decode that produced no text leaves no
    artefact, so the park is what stops a timeout being repeated every run.
    A `reprocess` ruling deletes the row, which is how a doc gets decoded again."""
    if _decode_done(doc_id, chash, decoder_version_for(path), prev, text_root):
        return True
    return _gigo_verdict(ruling[0] if ruling else None,
                         ruling[1] if ruling else None, chash) in ("park", "drop")


def _decode_extract(project: Project, path, *, prev, ruling, text_root: Path,
                    use_ocr: bool = True, decode_timeout: float = 600.0) -> _DocResult:
    """Compute half of `decode` (no SQLite): decode the file and assess the text. Never raises;
    a decode failure comes back as a `decode_failed` result the writer parks.

    No transient retry: a decode is a local subprocess, and its failures (timeout, a corrupt
    container) are terminal for this doc. Re-attempting is a human decision — `sagekg gigo` rules
    `reprocess`, e.g. with a longer `--decode-timeout`."""
    rel = _rel_to_corpus(Path(path), Path(project.sources_dir))
    doc_id = _stable_doc_id(rel)
    try:
        chash = content_hash_of(path, project.sources_dir)
    except Exception as exc:  # noqa: BLE001 — file vanished/unreadable: terminal, not a crash
        return _DocResult("decode_failed", doc_id=doc_id, reason="error", error=str(exc), fail_ms=0)
    if _decode_skip(doc_id, chash, path, prev, ruling, text_root):
        return _DocResult("skip", doc_id=doc_id)

    _log.debug("decode: %s", rel)
    t = time.monotonic()
    try:
        decoded = decode(path, sources_dir=project.sources_dir, use_ocr=use_ocr,
                         timeout=decode_timeout)
    except SourceFetchError as exc:
        # The bytes never arrived (network, storage, credentials): nothing was decoded, so nothing
        # is parked, and the next pass tries this document again.
        _log.warning("decode: %s SKIPPED (fetch_failed) — not decoded, retried next pass: %s",
                     rel, one_line(exc))
        return _DocResult("fetch_failed", doc_id=doc_id, reason="fetch_failed", error=str(exc),
                          fail_ms=_elapsed_ms(t))
    except Exception as exc:  # noqa: BLE001 — terminal for THIS doc, not the pass
        err = classify_exception(exc)
        reason = err.reason_code if isinstance(err, FatalError) else "decode_fail"
        _log.warning("decode: %s QUARANTINED (%s) — review with `sagekg decode --review`: %s",
                     rel, reason, one_line(exc))
        # A Source minted from the path, so the writer registers the failed doc in `sources`.
        return _DocResult("decode_failed", doc_id=doc_id, reason=reason, error=str(exc),
                          fail_ms=_elapsed_ms(t),
                          source=mint_source(path, sources_dir=project.sources_dir))
    # GIGO gate: assess the text and carry the verdict. The text is committed either way; the
    # verdict governs downstream trust.
    decode_ms = _elapsed_ms(t)
    g = time.monotonic()
    verdict = gigo_assess(decoded.text)
    return _DocResult("ok", doc_id=doc_id, decoded=decoded,
                      durations={"decode": decode_ms, "gigo": _elapsed_ms(g)},
                      gigo_reason=None if verdict.ok else verdict.reason,
                      gigo_detail=None if verdict.ok else verdict.detail)


def _prepare_doc_rebuild(project: Project, store: KnowledgeStore | None, stage: str,
                         run_label: str, paths: list[Path]) -> None:
    """`--rebuild` for a per-document stage: reset `stage` for exactly the documents this run
    covers, on a short-lived connection when the caller passed no store."""
    from .rebuild import prepare_rebuild

    rs = store or project.open_store()
    try:
        prepare_rebuild(rs, stage, run_label, doc_ids=[
            _stable_doc_id(_rel_to_corpus(Path(p), Path(project.sources_dir))) for p in paths])
    finally:
        if store is None:
            rs.close()


def _finish_rebuild(store: KnowledgeStore, stage: str, run_label: str, report) -> None:
    """Close `stage`'s `--rebuild` once its run has finished; see rebuild.py. A run the
    systemic-failure breaker stopped (`report.aborted`) has not finished, so its marker stays and
    the same command resumes it."""
    if getattr(report, "aborted", False):
        return
    from .rebuild import finish_rebuild

    finish_rebuild(store, stage, run_label)


def _finish_doc_rebuild(project: Project, store: KnowledgeStore | None, stage: str,
                        run_label: str, report) -> None:
    """Close a per-document stage's `--rebuild` once its run has finished, on a short-lived
    connection when the caller passed no store."""
    rs = store or project.open_store()
    try:
        _finish_rebuild(rs, stage, run_label, report)
    finally:
        if store is None:
            rs.close()


def run_decode(
    project: Project,
    paths: list[Path] | None = None,
    *,
    out: str | Path | None = None,
    workers: int = 1,
    store: KnowledgeStore | None = None,
    use_ocr: bool = True,
    decode_timeout: float = 600.0,
    run_label: str | None = None,
    rebind: bool = True,
    to_txt: bool = False,
    rebuild: bool = False,
) -> DecodeReport:
    """Decode a corpus once: commit each doc's text, register its identity, gate it (GIGO).

    No LLM, no profile, no notes, so this stage can run before a profile exists; later readers
    (ingest, the profile assay, other tools) load what it wrote. Idempotent on
    **(content_hash, decoder_version)** plus the text file itself: a resume decodes only what is
    missing or stale, a file changed under an unchanged path is re-decoded, and a wiped journal
    changes nothing.

    `out` sets the destination: text goes to `<out>/decoded_text/md/` (plain files, so it can sit
    on durable storage); `to_txt` writes the same bytes as `<doc_id>.txt` under
    `decoded_text/txt/` instead. A store keeps the format and dir it already records
    (`artefact.decode_text_root`; `to_txt` on an md store raises `TextFormatConflict`); only a
    new store defaults to `<project.data_dir>/decoded_text/`. A later pass without the flag
    therefore tops up the same directory.

    `use_ocr=False` reads only the native PDF text layer (no OCR) — a fast text-only pass;
    image-only PDFs then decode empty and are tagged `empty_text` for review.
    `decode_timeout` (seconds) bounds each decode subprocess; on exceed the doc is parked
    `decode_timeout` and queued for `sagekg gigo`.
    """
    paths = paths if paths is not None else discover(project.sources_dir)
    run_label = run_label or _default_run_label()
    text_root = _decode_text_root(project, store, out, to_txt)
    report = DecodeReport()
    counter: Counter[str] = Counter()
    gigo_counter: Counter[str] = Counter()
    _log.info("decode: %d document(s) under %s -> %s, %d worker(s)",
              len(paths), project.sources_dir, text_root, workers)
    # Before the first doc_id is minted: a moved file is otherwise a new document and would be
    # re-decoded. `rebind=False` skips the check.
    _rebind_check(project, paths, text_root=text_root, store=store, enabled=rebind)
    if rebuild:  # decode's stamps and journal rows for these documents go; see rebuild.py
        _prepare_doc_rebuild(project, store, "decode", run_label, paths)

    seen = [0]        # a list, because `tally` is a closure and the count is not the report's

    def tally(outcome: str, reason: str | None) -> None:
        seen[0] += 1
        if outcome == "ok":
            report.ok += 1
        elif outcome == "review_needed":       # text committed, tagged suspect
            report.review_needed += 1
            if reason:
                gigo_counter[reason] += 1
        elif outcome == "skip":
            report.skipped += 1
        else:
            report.quarantined += 1
            if reason:
                counter[reason] += 1
        _heartbeat("decode", seen, len(paths), report)

    def serial_one(s, path):
        doc_id = _doc_id_of(project, path)
        src = s.get_source(doc_id)
        g = s.get_journal(doc_id, GIGO_STAGE)
        res = _decode_extract(
            project, path, text_root=text_root, use_ocr=use_ocr, decode_timeout=decode_timeout,
            prev=(src.content_hash, src.decoder_version) if src else None,
            ruling=(g.status, src.content_hash if src else None, g.reason) if g else None)
        if res.outcome == "skip":
            return "skip", None
        return _apply_decode(s, res, text_root)

    def snapshot(s):
        # Read once on the coordinator: the decode cache key per doc, and the GIGO verdicts.
        return {"decoded": s.decoded_docs(), "rulings": s.gigo_rulings()}

    def compute(path, snap):
        doc_id = _doc_id_of(project, path)
        return _decode_extract(project, path, text_root=text_root, use_ocr=use_ocr,
                               decode_timeout=decode_timeout,
                               prev=snap["decoded"].get(doc_id),
                               ruling=snap["rulings"].get(doc_id))

    def apply_one(s, res):
        return _apply_decode(s, res, text_root)

    _drive(paths, project=project, workers=workers, run_label=run_label, command="decode",
           tally=tally, serial_one=serial_one, snapshot=snapshot, compute=compute,
           apply_one=apply_one, store=store, text_root=text_root)
    if rebuild:
        _finish_doc_rebuild(project, store, "decode", run_label, report)

    report.by_reason = dict(counter)
    report.gigo_reasons = dict(gigo_counter)
    return report


def _decode_text_root(project: Project, store: KnowledgeStore | None, out, to_txt: bool) -> Path:
    """Where this decode pass writes (`artefact.decode_text_root`). A store that has decoded docs
    but records no dir predates the `artefacts` row: its text is the legacy flat layout."""
    s = store or project.open_store()
    try:
        recorded = s.get_artefact(artefact.TEXT_DIRNAME)
        if recorded is None and s.decoded_docs():
            recorded = artefact.legacy_text_dir(out or project.data_dir)
    finally:
        if store is None:
            s.close()
    return artefact.decode_text_root(recorded, out, project.data_dir, to_txt=to_txt)


# ------------------------------------------------------------------------ ingest

def _recorded_text_root(project: Project, store: KnowledgeStore | None = None) -> Path:
    """Where `decode` put the text, for a caller that holds a project rather than a store —
    `artefact.recorded_text_root` is the resolution itself, shared with every other reader."""
    s = store or project.open_store()
    try:
        return artefact.recorded_text_root(s, project.data_dir)
    finally:
        if store is None:
            s.close()


def run_ingest(
    project: Project,
    paths: list[Path] | None = None,
    *,
    extract_llm: ExtractLLM | None = None,
    genre_llm: GenreLLM | None = None,
    date_judge=None,
    workers: int = 1,
    store: KnowledgeStore | None = None,
    max_retries: int | None = None,
    llm_retry: float | None = None,
    run_label: str | None = None,
    text_root: str | Path | None = None,
    rebind: bool = True,
    rebuild: bool = False,
) -> IngestReport:
    """Drive load→classify→extract→load over a corpus (parallel, resilient).

    The text comes from `decode`; ingest never decodes. A doc whose text is missing or describes
    other bytes quarantines `no_decoded_text` / `stale_decoded_text`, naming the command that
    fixes it. `text_root` defaults to the directory `decode` recorded in the store.

    `run_label` names the pass for LLM/token accounting; a resume must reuse the same label to
    append. `max_retries`/`llm_retry` default (None) to `llm.ingest_retry_policy()`, the same
    env knobs `call_claude`'s retry reads. An explicit value wins.
    """
    if max_retries is None or llm_retry is None:
        _mr, _br = ingest_retry_policy()
        max_retries = _mr if max_retries is None else max_retries
        llm_retry = _br if llm_retry is None else llm_retry
    paths = paths if paths is not None else discover(project.sources_dir)
    if extract_llm is None:
        raise ValueError("ingest needs an extract LLM — pass extract_llm= "
                         "(decoding without one is `sagekg decode`)")
    registry = build_default_registry(project.profile, llm=extract_llm)
    run_label = run_label or _default_run_label()
    root = Path(text_root) if text_root is not None else _recorded_text_root(project, store)
    report = IngestReport()
    counter: Counter[str] = Counter()
    gigo_counter: Counter[str] = Counter()
    _log.info("ingest: %d document(s) under %s, text from %s, %d worker(s)",
              len(paths), project.sources_dir, root, workers)
    # Same check as decode: ingest can run without a fresh decode, and an unrebound moved
    # document would ingest twice.
    _rebind_check(project, paths, text_root=root, store=store, enabled=rebind)
    if rebuild:  # the notes of the documents this run covers go; see rebuild.py
        _prepare_doc_rebuild(project, store, "ingest", run_label, paths)

    seen = [0]        # a list, because `tally` is a closure and the count is not the report's

    def tally(outcome: str, reason: str | None) -> None:
        seen[0] += 1
        if outcome == "ok":
            report.ok += 1
        elif outcome == "gigo_quarantine":  # suspect decode: not promoted, no LLM spent
            report.gigo_quarantined += 1
            if reason:
                gigo_counter[reason] += 1
        elif outcome == "skip":
            report.skipped += 1
        else:
            report.quarantined += 1
            if reason:
                counter[reason] += 1
        _heartbeat("ingest", seen, len(paths), report)

    def serial_one(s, path):
        return ingest_one(s, project, registry, genre_llm, path, text_root=root,
                          max_retries=max_retries, llm_retry=llm_retry, run_label=run_label,
                          date_judge=date_judge)

    def snapshot(s):
        # Resume snapshots, read once here (a worker never opens the store): notes materialized
        # per doc, the decode cache key per doc, and the GIGO verdicts.
        return {"done": s.materialized_docs(), "decoded": s.decoded_docs(),
                "rulings": s.gigo_rulings()}

    def compute(path, snap):
        return _ingest_extract(project, registry, genre_llm, path, snap["done"], text_root=root,
                               max_retries=max_retries, llm_retry=llm_retry,
                               decoded_snap=snap["decoded"], gigo_rulings=snap["rulings"],
                               date_judge=date_judge)

    def apply_one(s, res):
        return _apply_once(s, res, run_label)

    _drive(paths, project=project, workers=workers, run_label=run_label, command="ingest",
           tally=tally, serial_one=serial_one, snapshot=snapshot, compute=compute,
           apply_one=apply_one, store=store)
    if rebuild:
        _finish_doc_rebuild(project, store, "ingest", run_label, report)
    if project.profile.source_metadata_fields:
        _refresh_doc_fts(project, store)

    report.by_reason = dict(counter)
    report.gigo_reasons = dict(gigo_counter)   # GIGO review-needed reasons
    return report


def _refresh_doc_fts(project: Project, store: KnowledgeStore | None) -> None:
    """Rebuild `query`'s metadata search index when the metadata ingest wrote has changed it."""
    kb_store = store or project.open_store()
    try:
        if kb_store.stale_doc_fts():
            kb_store.rebuild_doc_fts()
    finally:
        if store is None:
            kb_store.close()


# ----------------------------------------------------------------- later stages
#: the package-shipped vocabulary registry (name -> strategy/source/format).
_VOCAB_CONFIG = Path(__file__).resolve().parent.parent / "resolve" / "vocabularies.yaml"


def _controlled_types(project: Project) -> set[str]:
    """Entity types the profile declares a controlled vocabulary for (strategy != alias).

    These backends must load; an unresolved one degrades to alias surface-dedup (entity
    fragmentation). A profile with only alias bindings returns an empty set.

    A row with a blank `entity_type` is not a binding and is ignored; otherwise it would
    always count as missing and force `--allow-missing-vocab` for every type.
    """
    return {b.entity_type for b in project.profile.resolvers
            if b.entity_type and not b.is_alias}


def _default_vocabularies(project: Project) -> dict[str, Strategy]:
    """Build the profile's controlled-vocab backends. Ontology *data* is large, so it
    lives outside the repo: `$EKG_VOCAB_DIR` names the directory holding the source
    files (mondo.json, hgnc.csv, …). Absent that env, no data dir is assumed and every
    binding whose file is missing is skipped — resolution falls back to the alias DB, so
    a deployment with no ontologies still runs. Parsed terms are cached under the project
    data dir so reload is fast."""
    base = os.environ.get("EKG_VOCAB_DIR")
    if not base:
        return {}
    # One vector-store embedder per project, shared across all `rag` vocabularies, built the
    # first time a binding resolves to `rag` (from the registry, or inferred for a file).
    from ..resolve.embedder import VectorStoreEmbedder
    return load_profile_vocabularies(
        project.profile,
        config_path=_VOCAB_CONFIG,
        base_dir=base,
        cache_dir=project.data_dir / "vocab_cache",
        # The rag index is cached beside the parsed terms: embedded once per vocabulary version.
        embedder_factory=lambda: VectorStoreEmbedder(cache_dir=project.data_dir / "vocab_cache"),
    )


def grounding_identity_for(project: Project):
    """Which of the profile's vocabulary ids name one thing (`ekg.resolve.identity`), read with
    the vocabulary folder `$EKG_VOCAB_DIR` so a form-level vocabulary is compared through its
    `form_of` links. Without the folder only the registry is read and a form-level vocabulary is
    not compared. A harmonize run and its review path both use this."""
    from ..resolve.identity import grounding_identity

    base = os.environ.get("EKG_VOCAB_DIR")
    return grounding_identity(project.profile, config_path=_VOCAB_CONFIG, base_dir=base or None,
                              cache_dir=project.data_dir / "vocab_cache")


def run_resolve(
    project: Project,
    *,
    store: KnowledgeStore | None = None,
    vocabularies: dict[str, Strategy] | None = None,
    adjudicator: Adjudicator | None = None,
    allow_missing_vocab: bool = False,
    workers: int = 1,
    run_label: str | None = None,
    rebuild: bool = False,
    entity_ids: list[str] | None = None,
):
    """Resolve entity mentions to canonical entities.

    `entity_ids` re-resolves the mentions linked to those entities: their links, aliases and
    entity rows are cleared first (`clear_entity_links`), then the stage runs as usual. A named
    entity left with no notes loses its claims and page (`purge.remove_entity_knowledge`).
    Ids that are unknown or have merge records are refused before anything changes.

    Raises `FatalError` if the profile declares a controlled-vocab binding (strategy != alias)
    whose backend did not load, since those entities would fall back to alias surface-dedup
    and fragment. `allow_missing_vocab=True` tolerates the absence; it never disables a
    vocabulary that did load.
    """
    s = store or project.open_store()
    if vocabularies is None:
        vocabularies = _default_vocabularies(project)
    missing = _controlled_types(project) - set(vocabularies)
    if missing and not allow_missing_vocab:
        base = os.environ.get("EKG_VOCAB_DIR") or "<unset>"
        raise FatalError(
            "resolve: the profile declares controlled vocabularies for "
            f"{sorted(missing)} but their backends did not load "
            f"(EKG_VOCAB_DIR={base}). Without them these entity types degrade to "
            "alias surface-dedup (fragmentation). Fix the vocabulary data dir, or pass "
            "--allow-missing-vocab to run without them deliberately."
        )
    run_label = run_label or _default_run_label()
    if rebuild:  # every link, entity and alias goes; the vocabulary check above ran first
        from .rebuild import prepare_rebuild

        prepare_rebuild(s, "resolve", run_label)
    cleared = _clear_named_entities(s, entity_ids) if entity_ids else 0
    _begin_pass(s, project, run_label, "resolve")
    try:
        report = ResolveStage(s, project.profile, vocabularies=vocabularies,
                              adjudicator=adjudicator, run_label=run_label).run(workers=workers)
        if rebuild:
            _finish_rebuild(s, "resolve", run_label, report)
        if entity_ids:
            report.cleared = cleared
            report.emptied = _sweep_named_entities(s, entity_ids)
        return report
    finally:
        s.finish_run(run_label)


def _clear_named_entities(store: KnowledgeStore, entity_ids: list[str]) -> int:
    """Refuse unknown or merged ids, then clear the named entities' links. Returns the mentions
    cleared."""
    from .errors import ConfigurationError

    merged = sorted(store.merged_entities() & set(entity_ids))
    if merged:
        raise ConfigurationError(f"resolve: {len(merged)} id(s) have merge records "
                                 f"({', '.join(merged[:5])}{' …' if len(merged) > 5 else ''}); "
                                 "--entity-ids runs before harmonize. Nothing was changed")
    unknown = [e for e in entity_ids if store.get_entity(e) is None]
    if unknown:
        raise ConfigurationError(f"resolve: {len(unknown)} id(s) are not entities in this KB: "
                                 f"{', '.join(unknown[:5])}{' …' if len(unknown) > 5 else ''}. "
                                 "Nothing was changed")
    counts = store.clear_entity_links(entity_ids)
    _log.info("resolve: cleared %s", ", ".join(f"{k} {v}" for k, v in counts.items()))
    return counts["node_entity_refs"]


def _sweep_named_entities(store: KnowledgeStore, entity_ids: list[str]) -> int:
    """After a `--entity-ids` pass: a named entity with no notes left loses its claims and page,
    and its row goes when no mention names it. Returns the entities emptied."""
    from ..claims.stage import entity_has_notes
    from ..purge import PurgeReport, remove_entity_knowledge

    report, emptied = PurgeReport(), 0
    for entity_id in entity_ids:
        if entity_has_notes(store, entity_id):
            continue
        with store.transaction():
            remove_entity_knowledge(store, entity_id, report)
            if store.get_entity(entity_id) is not None and not store.mention_count(entity_id):
                store.delete_entity(entity_id)
        emptied += 1
    return emptied


def run_claims(
    project: Project,
    *,
    store: KnowledgeStore | None = None,
    judge: ClaimJudge | None = None,
    entity_ids: list[str] | None = None,
    workers: int = 1,
    run_label: str | None = None,
    rebuild: bool = False,
):
    s = store or project.open_store()
    run_label = run_label or _default_run_label()
    if rebuild:  # every claim, consumed-input record and lineage relation goes; see rebuild.py
        from .rebuild import prepare_rebuild

        prepare_rebuild(s, "claims", run_label)
    # Incremental by default: recompute only entities whose evidence
    # changed. First run -> all entities with notes; clean re-run -> none (no-op).
    # A named list is built as given, parked entities included: naming one is the retry.
    parked = set()
    if entity_ids is None:
        entity_ids = entities_with_changed_evidence(s)
        parked = parked_units(s, "claims")
    if parked:
        before = len(entity_ids)
        entity_ids = [e for e in entity_ids if e not in parked]
        print(f"claims: {len(parked)} entit{'y' if len(parked)==1 else 'ies'} parked "
              f"(repeatedly failed — needs review), {before - len(entity_ids)} excluded this run")
    _begin_pass(s, project, run_label, "claims")
    try:
        report = ClaimsStage(s, project.profile, judge=judge, run_label=run_label,
                             sources_dir=project.sources_dir).run(
            entity_ids, workers=workers)
        if rebuild:
            _finish_rebuild(s, "claims", run_label, report)
        return report
    finally:
        s.finish_run(run_label)


def run_harmonize(
    project: Project,
    *,
    store: KnowledgeStore | None = None,
    llm=None,
    apply: bool = False,
    workers: int = 1,
    run_label: str | None = None,
    rebuild: bool = False,
):
    """Harmonization stage: block possibly-duplicate entities, veto must-not-merge
    pairs deterministically, adjudicate each cluster, and (when `apply`) fold high-confidence
    un-vetoed merges. Runs after resolve and before claims, so claims build on de-duplicated
    entities. Per-cluster LLM usage is recorded under `run_label`."""
    from ..harmonize import run_harmonize as _run_harmonize

    s = store or project.open_store()
    run_label = run_label or _default_run_label()
    if rebuild:  # undo every recorded merge, drop every decision; see rebuild.py
        from .rebuild import prepare_rebuild

        try:
            prepare_rebuild(s, "harmonize", run_label)
        except ValueError as exc:  # a merge from before merges were recorded
            raise FatalError(f"harmonize --rebuild: {exc}") from exc
    _begin_pass(s, project, run_label, "harmonize")
    try:
        report = _run_harmonize(
            s, project.profile, llm=llm, apply=apply, workers=workers, run_label=run_label,
            identity=grounding_identity_for(project),
        )
        if rebuild:
            _finish_rebuild(s, "harmonize", run_label, report)
        return report
    finally:
        s.finish_run(run_label)


def entities_with_claims(store: KnowledgeStore) -> list[str]:
    seen: list[str] = []
    known: set[str] = set()
    for c in store.query(tier=Tier.DERIVED.value, type="claim"):
        for r in c.entity_refs:
            if r.entity_id and r.entity_id not in known:
                known.add(r.entity_id)
                seen.append(r.entity_id)
    return seen


def parked_units(store: KnowledgeStore, stage: str) -> set[str]:
    """Units (by journal unit-key) that have failed this `stage` at least
    `max_unit_attempts()` times across runs, excluded from the auto-worklist and surfaced for a
    human. Clearing the journal row returns a unit to the worklist."""
    from ..core import max_unit_attempts

    ceiling = max_unit_attempts()
    return {
        j.doc_id
        for j in store.list_journal(status=JournalStatus.QUARANTINED)
        if j.stage == stage and j.reason in MODEL_FAILURE_REASONS and j.attempts >= ceiling
    }


def run_generate(
    project: Project,
    *,
    store: KnowledgeStore | None = None,
    page_llm: PageLLM | None = None,
    entity_ids: list[str] | None = None,
    workers: int = 1,
    run_label: str | None = None,
    rebuild: bool = False,
) -> GenerateReport:
    """Write entity pages: every entity with claims whose page is stale, or, with `entity_ids`,
    exactly those entities' pages, fresh or not and parked or not."""
    s = store or project.open_store()
    run_label = run_label or _default_run_label()
    if rebuild:  # every entity page goes; query answers stay and go stale; see rebuild.py
        from .rebuild import prepare_rebuild

        prepare_rebuild(s, "generate", run_label)
    ids = entity_ids if entity_ids is not None else entities_with_claims(s)
    parked = parked_units(s, "generate") if entity_ids is None else set()
    if parked:
        before = len(ids)
        ids = [e for e in ids if e not in parked]
        print(f"generate: {len(parked)} entit{'y' if len(parked)==1 else 'ies'} parked "
              f"(repeatedly failed — needs review), {before - len(ids)} excluded this run")
    _begin_pass(s, project, run_label, "generate")
    try:
        report = PageGenerator(s, project.profile, llm=page_llm, run_label=run_label,
                               force=entity_ids is not None).generate(ids, workers=workers)
        if rebuild:
            _finish_rebuild(s, "generate", run_label, report)
        return report
    finally:
        s.finish_run(run_label)
