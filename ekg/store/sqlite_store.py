"""`SqliteStore`: the default backend, one SQLite file per project.

The store of record. Holds the prose knowledge (`nodes.body`, a `TEXT` field) and the
typed spine:

  * `nodes`: immutable after LOAD; the core node, `body` and `source_provenance`.
  * `node_refs`: the verbatim mention `surface`, `entity_type` and `role`
    (EXTRACT output, immutable).
  * `node_entity_refs`: the `entity_id` filled at RESOLVE, indexed by `entity_id`
    (GENERATE gathers an entity's notes on it). A mention with no row here is
    unresolved, which is RESOLVE's resume marker.
  * `nodes_fts`: an FTS5 index over `body`/`title`/`summary`/`card`. `card` is the
    note's source identity (document name, what its date means, the date, the year,
    its authority tier, and whether it revises another document), so a question can
    find a note by when it was written, how authoritative it is, or what it replaced.
    Derived from `sources` and `source_lineage`, so the index is reconstructible.

WAL and `busy_timeout` let many workers commit safely; the
write transaction is taken after the LLM call, so lock contention is short.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import IO, Iterable, Iterator

import numpy as np

from ..core import (
    AliasEntry,
    Authority,
    BodyFormat,
    Edge,
    EdgeType,
    Entity,
    EntityRef,
    LINEAGE_DECLARED,
    Node,
    Ordinal,
    ResolutionMethod,
    Source,
    SourceLineage,
    SourceLink,
    SourceLocus,
    SourceRebind,
    TemporalValue,
    Tier,
    dump_jsonl,
    alias_key,
    load_jsonl,
    normalize_surface,
    note_card,
    numeral_variants,
    source_card,
    work_id_of,
)
from ..core.enums import DocFormat, JournalStatus
from ..llm import UsageTotals
from .base import (
    HarmonizeDecision,
    JournalEntry,
    KnowledgeStore,
    NodeVectors,
    ProfileStamp,
    SearchHit,
    UnresolvedRef,
)

_log = logging.getLogger(__name__)


def _links_json(links: dict[str, list[SourceLink]] | None) -> str | None:
    """A source's links as the JSON the `sources.source_links` column holds."""
    if not links:
        return None
    return json.dumps({role: [x.model_dump(exclude_defaults=True) for x in ls] for role, ls in links.items()},
                      ensure_ascii=False)


def _links_from_json(raw: str | None) -> dict[str, list[SourceLink]] | None:
    """The column's JSON as links; None for NULL or a value this version cannot read."""
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        return {str(role): [SourceLink.model_validate(x) for x in ls] for role, ls in obj.items()} or None
    except (ValueError, TypeError, AttributeError):
        return None


def _vec_blob(vec: list[float]) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    doc_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    format TEXT NOT NULL,
    decoded_at TEXT,
    decoder_version TEXT,
    text_hash TEXT,              -- sha256 of the decoded text this row's decode wrote
    doc_date TEXT,
    valid_time TEXT,             -- structured TemporalValue JSON; NULL until the resolver runs
    authority TEXT NOT NULL,
    source_url TEXT,             -- the document's canonical web link; NULL when it has none
    source_links TEXT,           -- every link it carries: JSON {role: [{url, name}]}
    genre TEXT,                  -- the profile genre ingest classified it as
    work_id TEXT                 -- the work it is a copy of (`work_id_of`); NULL: its own
);

-- Temporal grounding — the date-resolution substrate, keyed by the immutable doc_id.
-- Empty until the date resolver runs.
-- `source_date_candidates`: every raw candidate a generator/LLM proposed (audit + backfill).
-- `source_date_resolution`: the adjudicated canonical valid_time + why (bitemporal: keeps
-- resolver_version/resolved_at so a re-resolution is a new row, not a silent overwrite).
CREATE TABLE IF NOT EXISTS source_date_candidates (
    doc_id TEXT NOT NULL,
    start_date TEXT,
    end_date TEXT,
    display TEXT,
    precision TEXT,
    role TEXT,
    source TEXT,
    confidence TEXT,
    evidence_quote TEXT,
    resolver_version TEXT,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_date_candidates_doc ON source_date_candidates(doc_id);
CREATE TABLE IF NOT EXISTS source_date_resolution (
    doc_id TEXT NOT NULL,
    valid_time TEXT,             -- chosen TemporalValue JSON (NULL = honestly no date)
    reason TEXT,                 -- why this candidate won (role/confidence/precision/source)
    needs_review INTEGER NOT NULL DEFAULT 0,
    resolver_version TEXT,
    resolved_at TEXT,
    PRIMARY KEY (doc_id, resolver_version)
);
CREATE INDEX IF NOT EXISTS ix_sources_hash ON sources(content_hash);

CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    canonical_name TEXT NOT NULL,
    aliases TEXT NOT NULL,
    resolver_provenance TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS aliases (
    entity_type TEXT NOT NULL,
    normalized_surface TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    provenance TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (entity_type, normalized_surface, entity_id)
);
CREATE INDEX IF NOT EXISTS ix_aliases_key ON aliases(entity_type, normalized_surface);
CREATE INDEX IF NOT EXISTS ix_aliases_entity ON aliases(entity_id);

CREATE TABLE IF NOT EXISTS nodes (
    node_id TEXT PRIMARY KEY,
    tier TEXT NOT NULL,
    type TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    keywords TEXT NOT NULL,
    body TEXT NOT NULL,
    format TEXT NOT NULL,
    doc_id TEXT,                 -- denormalized from source_provenance for delete/index
    source_content_hash TEXT,    -- primary notes: WHICH BYTES they were extracted from
    source_text_hash TEXT,       -- primary notes: which decoded text (sources.text_hash) they read
    source_provenance TEXT,
    proposition TEXT,
    confidence TEXT,
    contested INTEGER NOT NULL DEFAULT 0,
    version TEXT NOT NULL,
    prompt_version TEXT,
    profile_version TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_nodes_doc ON nodes(doc_id);
CREATE INDEX IF NOT EXISTS ix_nodes_tier_type ON nodes(tier, type);
-- Version checks against a node read this index, not the row with its body.
CREATE INDEX IF NOT EXISTS ix_nodes_version ON nodes(node_id, version);

-- Immutable EXTRACT output: the verbatim mention surfaces.
CREATE TABLE IF NOT EXISTS node_refs (
    node_id TEXT NOT NULL,
    ref_index INTEGER NOT NULL,
    surface TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    role TEXT,
    PRIMARY KEY (node_id, ref_index)
);

-- RESOLVE output: the entity_id, indexed by entity_id.
CREATE TABLE IF NOT EXISTS node_entity_refs (
    node_id TEXT NOT NULL,
    ref_index INTEGER NOT NULL,
    entity_id TEXT NOT NULL,
    resolution TEXT,
    resolver_provenance TEXT,
    PRIMARY KEY (node_id, ref_index)
);
CREATE INDEX IF NOT EXISTS ix_noderefs_entity ON node_entity_refs(entity_id);

CREATE TABLE IF NOT EXISTS edges (
    type TEXT NOT NULL,
    src TEXT NOT NULL,
    dst TEXT NOT NULL,
    strength TEXT NOT NULL,
    consumed_version TEXT,
    provenance TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (type, src, dst)
);
CREATE INDEX IF NOT EXISTS ix_edges_src ON edges(src);
CREATE INDEX IF NOT EXISTS ix_edges_dst ON edges(dst);

CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
    node_id UNINDEXED, body, title, summary, card
);

-- `node_vectors`: the semantic index (ekg.embed). One unit-length float32 vector per node, in the
-- space named by `model` (`<model>@<dim>`). `node_version` is the node version the vector was
-- computed from; a row whose version no longer matches the node is stale and is dropped on the
-- node's next write. Derived like nodes_fts: not dumped, and `sagekg lint` refills it.
CREATE TABLE IF NOT EXISTS node_vectors (
    node_id      TEXT PRIMARY KEY,
    model        TEXT NOT NULL,
    dim          INTEGER NOT NULL,
    node_version TEXT NOT NULL,
    vec          BLOB NOT NULL
);
-- Which vectors are current is read from this index, without reading the vectors.
CREATE INDEX IF NOT EXISTS ix_vectors_version ON node_vectors(node_id, node_version, model);

-- `source_lineage`: one source is a LATER REVISION of another (the source-level analogue of
-- entity identity). Keyed on the pair so a re-run upserts. `basis` is prose and is copied onto the
-- `supersedes` edges this relation licenses — a supersession a reader cannot see the grounds for
-- is an assertion, not evidence.
CREATE TABLE IF NOT EXISTS source_lineage (
    new_doc_id TEXT NOT NULL,
    old_doc_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    method TEXT,
    basis TEXT,
    signals TEXT,
    adjudicator_version TEXT,
    decided_at TEXT NOT NULL,
    PRIMARY KEY (new_doc_id, old_doc_id)
);
CREATE INDEX IF NOT EXISTS ix_lineage_old ON source_lineage(old_doc_id);

-- `source_rebinds`: one document's identity MOVED (same bytes, new path) — the audit trail of
-- every rebind, automatic or human-ruled, and the pending queue for the ones a human must rule
-- on. Not `source_lineage`: that is REVISION (two documents, one replacing the other), this is
-- IDENTITY (one document, at a new path). A `pending` row is a question, a `rejected` row is a
-- remembered "no" so the check stops re-asking, and a `done` row is why a doc_id that used to
-- exist does not any more.
CREATE TABLE IF NOT EXISTS source_rebinds (
    new_doc_id TEXT NOT NULL,
    old_doc_id TEXT NOT NULL,
    old_rel_path TEXT NOT NULL,
    new_rel_path TEXT NOT NULL,
    content_hash TEXT,
    method TEXT,                 -- identical_bytes | same_filename
    basis TEXT,                  -- prose: why this is one document, and what needed a human
    status TEXT NOT NULL,        -- pending | done | rejected
    decided_by TEXT,             -- auto | human
    decided_at TEXT NOT NULL,
    PRIMARY KEY (new_doc_id, old_doc_id)
);
CREATE INDEX IF NOT EXISTS ix_rebinds_status ON source_rebinds(status);

CREATE TABLE IF NOT EXISTS journal (
    doc_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT,
    error TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT,
    duration_ms INTEGER,
    PRIMARY KEY (doc_id, stage)
);
CREATE INDEX IF NOT EXISTS ix_journal_status ON journal(status);

-- `artefacts`: where a stage PUT the files it produced, so a later stage reads them without
-- being told the path a second time. One row per artefact kind (`decoded_text` = the directory
-- holding `txt/<doc_id>.txt`). The operator names the destination once, on the stage that
-- writes it; ingest and lint ask the store. A path recorded here is authoritative but not
-- load-bearing: a reader that finds nothing falls back to the project data dir.
CREATE TABLE IF NOT EXISTS artefacts (
    kind TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    updated_at TEXT
);

-- LLM/token accounting. Operational telemetry (NOT portable knowledge,
-- so excluded from the JSONL dump like `journal`). `runs` is the per-pass dimension;
-- `llm_usage` is the fact table, one row per (pass, stage, unit). The store is
-- cumulative + append-only across integration passes, so a re-integration lands
-- under a NEW run_label and never overwrites a prior pass's rows.
CREATE TABLE IF NOT EXISTS runs (
    run_label TEXT PRIMARY KEY,
    started_at TEXT,
    ended_at TEXT,
    command TEXT,
    git_sha TEXT,
    log_file TEXT               -- the `--log-file` the pass wrote, when it had one
);
CREATE TABLE IF NOT EXISTS llm_usage (
    run_label TEXT NOT NULL,
    stage TEXT NOT NULL,
    unit_type TEXT NOT NULL,
    unit_id TEXT NOT NULL,
    model TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cache_read_tokens INTEGER,
    cache_creation_tokens INTEGER,
    n_calls INTEGER,
    duration_api_ms INTEGER,
    updated_at TEXT,
    PRIMARY KEY (run_label, stage, unit_type, unit_id)
);
CREATE INDEX IF NOT EXISTS ix_llm_usage_stage ON llm_usage(stage);

-- The profile a pass ran under. `nodes.profile_version` records a version while
-- nothing in the store says what that version WAS, so a swapped profile is invisible: two
-- editions of one measured profile collide on the shelf's name, and a file bound by path can
-- be edited without its version moving. This is identity ONLY — the full JSON is immutable in
-- the build-artefact dir, and git retains every edition a developer promoted onto the shelf, so
-- the row is a pointer into two retained copies rather than a third copy of the source of truth.
-- Append-only and keyed by (pass, identity): a resume under the same label re-stamps to the same
-- row, and a pass that somehow saw two different profiles gets two rows instead of a silent
-- overwrite. Operational pipeline state, excluded from the portable JSONL dump like `journal`.
CREATE TABLE IF NOT EXISTS profile_stamps (
    run_label TEXT NOT NULL,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    content_digest TEXT NOT NULL,  -- every field, incl. those `version` does not cover
    bound_from TEXT,               -- the binding as typed: a shelf name, or a path to a .json
    stamped_at TEXT,
    PRIMARY KEY (run_label, name, version, content_digest)
);

-- Harmonize decision cache (incrementality + review persistence). Content-addressed
-- by `cluster_key` = a hash of the cluster's IDENTITY (member ids/names/aliases/grounding)
-- plus the adjudicator version — NOT ref-count, so an entity merely gaining mentions does
-- not bust the cache. A cache hit lets harmonize SKIP the LLM (resume no-op), and the row
-- doubles as the persisted, queryable review record. `status`: 'auto' (high-conf applied or
-- confidently kept-separate — no human needed), 'pending' (a needs_review item awaiting
-- OPTIONAL human review), 'approved'/'rejected' (a human ruled). Operational pipeline state,
-- excluded from the portable JSONL dump like `journal`/`llm_usage`.
CREATE TABLE IF NOT EXISTS harmonize_decisions (
    cluster_key TEXT PRIMARY KEY,
    entity_type TEXT NOT NULL,
    member_ids TEXT NOT NULL,      -- JSON list of the cluster's entity ids (review display)
    verdict_json TEXT NOT NULL,    -- merges / keep_separate / needs_review (per-merge granularity)
    status TEXT NOT NULL,          -- auto | pending | approved | rejected
    run_label TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_harmonize_status ON harmonize_decisions(status);

-- One row per entity merge, written by `merge_entity` before it changes anything: what the merge
-- did, so it can be audited and undone (`undo_merges`, `harmonize --rebuild`). The survivor's
-- merge provenance carries `#m<merge_id>`, which marks a merge as recorded. The loser's pages are
-- deleted with it, so `removed_pages` keeps their rows to restore.
CREATE TABLE IF NOT EXISTS entity_merges (
    merge_id INTEGER PRIMARY KEY AUTOINCREMENT,
    loser_id TEXT NOT NULL,
    survivor_id TEXT NOT NULL,
    loser_json TEXT NOT NULL,      -- the merged-away entity as it was (Entity JSON)
    survivor_json TEXT NOT NULL,   -- the survivor just before the merge (Entity JSON)
    moved_refs TEXT NOT NULL,      -- JSON [[node_id, ref_index], ...] re-pointed to the survivor
    loser_aliases TEXT NOT NULL,   -- JSON [[entity_type, normalized_surface, provenance, created_at], ...]
    added_aliases TEXT NOT NULL,   -- JSON [[entity_type, normalized_surface], ...] new on the survivor
    provenance TEXT,
    cluster_key TEXT,
    run_label TEXT,
    merged_at TEXT NOT NULL,
    removed_pages TEXT             -- JSON {table: {cols, rows}}: the loser's page rows; NULL when none
);

-- Claims consumed-input record. Per entity, the (note_id, version) set that the
-- LAST claims build CONSUMED as input (ALL anchored primary notes fed to the judge) — NOT the
-- subset the judge cited into a claim. Claims-staleness compares the entity's current anchored
-- notes against THIS set, so a note that was consumed but produced no distinct claim (LLM
-- synthesis omits/merges some) does not make the entity perpetually stale. `derived_from` edges
-- stay honest (only real citations) and are unaffected. Operational; excluded from the JSONL dump.
-- A document's subject: the entity a record is about, read from how the document opens
-- (`claims.subject`). Recomputed by every claims run; anchors notes that name no subject.
CREATE TABLE IF NOT EXISTS document_subjects (
    doc_id TEXT PRIMARY KEY,
    entity_id TEXT NOT NULL,
    basis TEXT,                     -- the identifier in the opening that named the entity
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS claims_input (
    entity_id TEXT PRIMARY KEY,
    input_json TEXT NOT NULL,       -- JSON list of [note_id, version] consumed by the last build
    updated_at TEXT NOT NULL
);

-- The claims judge's revision verdicts, kept while the two statements and the judge are unchanged
-- (`ClaimsStage._revision_verdicts`). key = sha256 of (judge, earlier text, later text).
CREATE TABLE IF NOT EXISTS revision_verdicts (
    key TEXT PRIMARY KEY,
    verdict TEXT NOT NULL,
    why TEXT NOT NULL,
    judge TEXT NOT NULL,            -- the judge's `revision_cache_id`: model, prompt, reply parser
    judged_at TEXT NOT NULL
);

-- Live-progress heartbeat for a running stage. One row per stage,
-- overwritten as work advances, so a read-only sidecar snapshot can surface "N/total done"
-- for stages whose LLM usage is batched/deferred (e.g. resolve's parallel expand pre-pass,
-- which is otherwise invisible until it finishes). Operational telemetry only — NOT knowledge,
-- excluded from the JSONL dump like journal/llm_usage; never read back by the pipeline.
CREATE TABLE IF NOT EXISTS stage_progress (
    stage TEXT PRIMARY KEY,
    label TEXT,                     -- free-text phase label, e.g. 'expand-prepass'
    done INTEGER NOT NULL,
    total INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);

-- The names each document contains, kept apart from its notes (`ekg/names/`): titles,
-- headers, reference lists and passing mentions a note may not carry. Written by ingest in the
-- note's transaction, or by `lint` for a build ingested before. Contract version
-- `source_inventory_meta.version`; a document's row says which bytes and text it was read from.
CREATE TABLE IF NOT EXISTS source_inventory_meta (
    version INTEGER PRIMARY KEY, profile_hash TEXT NOT NULL, entity_types TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS source_inventory_documents (
    doc_id TEXT PRIMARY KEY,
    version INTEGER NOT NULL,
    input_hash TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    text_hash TEXT,
    rel_path TEXT NOT NULL,
    profile_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('complete', 'unreadable', 'failed')),
    error TEXT
);
CREATE TABLE IF NOT EXISTS source_inventory_mentions (
    mention_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    canonical_key TEXT NOT NULL,
    surface_key TEXT NOT NULL,
    year INTEGER,
    relationship TEXT NOT NULL CHECK (relationship IN ('direct', 'mention', 'uncertain')),
    payload TEXT NOT NULL,
    surface_norm TEXT,           -- `normalize_surface` keys, as `query` looks names up; NULL
    canonical_norm TEXT          -- on rows written before them until `lint` fills them
);
CREATE INDEX IF NOT EXISTS ix_inventory_doc ON source_inventory_mentions(doc_id);
CREATE INDEX IF NOT EXISTS ix_inventory_type_year ON source_inventory_mentions(entity_type, year);

-- Document metadata (`sources.metadata`) as one searchable row per document, for `query`. A
-- derived index: `rebuild_doc_fts` rewrites it whole; `doc_fts_meta.stamp` says which metadata
-- it was built from, and `query` confirms every match against `sources`.
CREATE VIRTUAL TABLE IF NOT EXISTS doc_fts USING fts5(doc_id UNINDEXED, meta);
CREATE TABLE IF NOT EXISTS doc_fts_meta (id INTEGER PRIMARY KEY CHECK (id = 1), stamp TEXT);
"""

#: The indexes `query`'s name lookup reads. Created with the table on a new store, and by `lint`
#: on an older one (`fill_inventory_keys`), never on open: on a big store that is a long write.
_INVENTORY_KEY_INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_inventory_surface_norm ON source_inventory_mentions(surface_norm)",
    "CREATE INDEX IF NOT EXISTS ix_inventory_canonical_norm ON source_inventory_mentions(canonical_norm)",
)

#: The inventory tables, one doc_id column each: cleared, moved and purged with the document.
_INVENTORY_TABLES = ("source_inventory_mentions", "source_inventory_documents")


def _unique_words(terms: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for t in terms:
        for w in re.findall(r"\w+", t.lower()):
            seen.setdefault(w, None)
    return list(seen)


def _iso(v: datetime | date | None) -> str | None:
    return v.isoformat() if v is not None else None


#: The tag `merge_entity` appends to a merge's provenance: the `entity_merges` row that records it.
_MERGE_TAG = re.compile(r" #m(\d+)$")

#: `nodes_fts` declares `node_id` UNINDEXED, so `WHERE node_id=?` on it reads every row. FTS5
#: stores that column as `c0` of its content shadow table, whose `id` is the FTS rowid; an index
#: on `c0` (`_ensure_fts_index`) turns a lookup by node into an index search. Every statement
#: that addresses `nodes_fts` rows by node goes through this fragment, with `{nodes}` an SQL
#: expression giving the node ids.
_FTS_ROWS = "rowid IN (SELECT id FROM nodes_fts_content WHERE c0 IN ({nodes}))"
_FTS_ROW = "rowid IN (SELECT id FROM nodes_fts_content WHERE c0=?)"

#: The rows a page node owns, by table: what a merge deletes with the loser's page and undo puts
#: back. Inbound `derived_from` edges (an answer built on the page) stay, as `delete_node` keeps them.
_PAGE_ROWS = (
    ("nodes", "node_id IN ({ids})"),
    ("node_refs", "node_id IN ({ids})"),
    ("node_entity_refs", "node_id IN ({ids})"),
    ("nodes_fts", _FTS_ROWS.replace("{nodes}", "{ids}")),
    ("node_vectors", "node_id IN ({ids})"),
    ("edges", "src IN ({ids}) OR (dst IN ({ids}) AND type != '" + EdgeType.DERIVED_FROM.value + "')"),
)


def _cell_json(v):
    return {"blob": v.hex()} if isinstance(v, bytes) else v


def _cell_sql(v):
    return bytes.fromhex(v["blob"]) if isinstance(v, dict) else v

class SqliteStore(KnowledgeStore):
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.executescript(_SCHEMA)
        self._migrate()
        # Inside a `transaction()` block per-method commits are suppressed so the block is
        # one atomic unit. Outside a block each write self-commits.
        self._in_txn = False
        # Cache for `vector_scores`: the stacked matrix per model, valid while neither this
        # connection (`_vec_gen`) nor another one (`PRAGMA data_version`) has written.
        self._vec_gen = 0
        self._vec_cache: dict[str, tuple[tuple[int, int], list[str], np.ndarray]] = {}
        self._vec_lock = threading.Lock()
        self._conn.commit()

    @classmethod
    def open_read_only(cls, path: str | Path) -> "SqliteStore":
        """Open an existing store read-only, for helpers that report on a store a run may still
        own (or its snapshot on a read-only mount). Unlike `__init__`, nothing is created,
        switched to WAL or migrated; any write method fails with `attempt to write a readonly
        database`."""
        p = Path(path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"no store at {p}")
        self = cls.__new__(cls)
        self.path = str(p)
        try:
            self._conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
            self._conn.execute("SELECT 1 FROM sqlite_master LIMIT 1")
        except sqlite3.OperationalError:
            # A WAL store on a directory we cannot write: mode=ro still needs its -shm file.
            # `immutable` reads the main file as it stands, which is what a snapshot is.
            self._conn = sqlite3.connect(f"file:{p}?immutable=1", uri=True)
        self._conn.row_factory = sqlite3.Row
        self._in_txn = False
        self._vec_gen = 0
        self._vec_cache = {}
        self._vec_lock = threading.Lock()
        return self

    def _commit(self) -> None:
        """Commit unless inside a `transaction()` block (then defer to its COMMIT)."""
        if not self._in_txn:
            self._conn.commit()

    def transaction_open(self) -> bool:
        return not self._in_txn or self._conn.in_transaction

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """One atomic write unit via `BEGIN IMMEDIATE … COMMIT` (the writer actor's
        per-doc boundary). `IMMEDIATE` takes the write lock up front, which avoids the
        SELECT-then-INSERT upgrade race (SQLITE_BUSY_SNAPSHOT). Inner write methods see
        `_in_txn` and skip their own commit; this block owns the single COMMIT."""
        if self._in_txn:  # no re-entrancy: one writer, one doc at a time
            raise RuntimeError("SqliteStore.transaction() is not re-entrant")
        self._conn.execute("BEGIN IMMEDIATE")
        self._in_txn = True
        try:
            yield
        except BaseException:
            self._in_txn = False
            self._conn.rollback()
            raise
        else:
            self._in_txn = False
            self._conn.commit()

    def _migrate(self) -> None:
        """Idempotent column adds for stores created before a column existed.
        `CREATE TABLE IF NOT EXISTS` does not alter an existing table, so new columns
        are added here."""
        jcols = {r["name"] for r in self._conn.execute("PRAGMA table_info(journal)")}
        if "duration_ms" not in jcols:
            self._conn.execute("ALTER TABLE journal ADD COLUMN duration_ms INTEGER")
        # Structured valid time on an existing store (the temporal tables themselves are
        # created by _SCHEMA, which runs before this).
        scols = {r["name"] for r in self._conn.execute("PRAGMA table_info(sources)")}
        if "valid_time" not in scols:
            self._conn.execute("ALTER TABLE sources ADD COLUMN valid_time TEXT")
        # Which source bytes a note was extracted from. Left NULL on existing rows:
        # `_INGESTED_HASH` falls back to sources.content_hash for NULL, so an
        # already-ingested corpus is not re-extracted.
        ncols = {r["name"] for r in self._conn.execute("PRAGMA table_info(nodes)")}
        if "source_content_hash" not in ncols:
            self._conn.execute("ALTER TABLE nodes ADD COLUMN source_content_hash TEXT")
        # Which decoded text a source holds and its notes read. NULL on existing rows: a NULL
        # on either side means "unknown", and `_INGESTED_HASH` then compares the bytes only.
        if "text_hash" not in scols:
            self._conn.execute("ALTER TABLE sources ADD COLUMN text_hash TEXT")
        if "source_text_hash" not in ncols:
            self._conn.execute("ALTER TABLE nodes ADD COLUMN source_text_hash TEXT")
        # Where the document came from on the web. Left NULL on existing rows: `sagekg links --apply`
        # fills them from the corpus's link manifest, and a document with no link keeps NULL.
        if "source_url" not in scols:
            self._conn.execute("ALTER TABLE sources ADD COLUMN source_url TEXT")
        if "source_links" not in scols:
            self._conn.execute("ALTER TABLE sources ADD COLUMN source_links TEXT")
        # The classified genre. NULL on existing rows: `sagekg redate` reclassifies from the decoded
        # text when it needs one.
        if "genre" not in scols:
            self._conn.execute("ALTER TABLE sources ADD COLUMN genre TEXT")
        # The work each file is a copy of: set on every write from format and content hash; existing
        # rows are filled here, once, from what they already store (no model call, nothing else).
        if "work_id" not in scols:
            self._conn.execute("ALTER TABLE sources ADD COLUMN work_id TEXT")
            for doc, fmt, h in self._conn.execute(
                    "SELECT doc_id, format, content_hash FROM sources").fetchall():
                w = work_id_of(fmt, h)
                if w:
                    self._conn.execute("UPDATE sources SET work_id=? WHERE doc_id=?", (w, doc))
        self._conn.execute("CREATE INDEX IF NOT EXISTS ix_sources_work ON sources(work_id)")
        # Document metadata (`ekg.metadata`). NULL on existing rows: lint fills them.
        for col in ("metadata", "metadata_stamp", "metadata_status"):
            if col not in scols:
                self._conn.execute(f"ALTER TABLE sources ADD COLUMN {col} TEXT")
        # The names' lookup keys (`query`). NULL on existing rows: lint fills them and adds the
        # indexes; a store with no names yet gets the indexes now, as a new store does.
        icols = {r["name"] for r in self._conn.execute("PRAGMA table_info(source_inventory_mentions)")}
        for col in ("surface_norm", "canonical_norm"):
            if col not in icols:
                self._conn.execute(f"ALTER TABLE source_inventory_mentions ADD COLUMN {col} TEXT")
        if self._conn.execute("SELECT 1 FROM source_inventory_mentions LIMIT 1").fetchone() is None:
            for sql in _INVENTORY_KEY_INDEXES:
                self._conn.execute(sql)
        # Where a pass wrote its log. NULL on existing rows: the report then names the journal only.
        rcols = {r["name"] for r in self._conn.execute("PRAGMA table_info(runs)")}
        if "log_file" not in rcols:
            self._conn.execute("ALTER TABLE runs ADD COLUMN log_file TEXT")
        # The loser's page rows a merge deleted. NULL on existing rows: those merges deleted none.
        mcols = {r["name"] for r in self._conn.execute("PRAGMA table_info(entity_merges)")}
        if "removed_pages" not in mcols:
            self._conn.execute("ALTER TABLE entity_merges ADD COLUMN removed_pages TEXT")
        self._migrate_fts_card()
        self._ensure_fts_index()

    def _ensure_fts_index(self) -> None:
        """Index `nodes_fts` rows by node id (see `_FTS_ROW`). Runs after `_migrate_fts_card`,
        because dropping `nodes_fts` drops its shadow tables and this index with them."""
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(nodes_fts_content)")}
        if not {"id", "c0"} <= cols:
            raise RuntimeError(
                "store: nodes_fts_content has no (id, c0) columns; the FTS5 shadow-table layout "
                f"this store relies on has changed (found {sorted(cols)})"
            )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS ix_nodes_fts_content_node ON nodes_fts_content(c0)"
        )
        self._conn.commit()

    def _migrate_fts_card(self) -> None:
        """Add the `card` column to `nodes_fts`. An fts5 table takes no `ALTER TABLE ADD COLUMN`,
        so this drops and rebuilds the index, which is safe because it holds nothing not in
        `nodes` and `sources`. No-op once the column exists."""
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(nodes_fts)")}
        if "card" in cols:
            return
        self._conn.execute("DROP TABLE IF EXISTS nodes_fts")
        self._conn.execute(
            "CREATE VIRTUAL TABLE nodes_fts USING fts5(node_id UNINDEXED, body, title, summary, card)"
        )
        cards: dict[str | None, str] = {None: ""}
        rows = self._conn.execute(
            "SELECT node_id, body, title, summary, doc_id, "
            "json_extract(source_provenance, '$.section') AS section FROM nodes").fetchall()
        for r in rows:
            doc = r["doc_id"]
            if doc not in cards:
                cards[doc] = source_card(self.get_source(doc), self.get_source_lineage(doc))
            self._conn.execute(
                "INSERT INTO nodes_fts (node_id, body, title, summary, card) VALUES (?,?,?,?,?)",
                (r["node_id"], r["body"], r["title"], r["summary"], note_card(cards[doc], r["section"])),
            )
        self._conn.commit()
        _log.info("store: nodes_fts rebuilt with the source card (%d node(s))", len(rows))

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ sources
    def add_source(self, source: Source) -> None:
        # The metadata columns move as one unit: a Source carrying a stamp writes all three; one
        # without keeps the stored three when the bytes are the same, and drops them when not.
        kept = ("(SELECT {col} FROM sources WHERE doc_id=? AND content_hash=?)")
        meta_sql = ", ".join(f"CASE WHEN ? IS NOT NULL THEN ? ELSE {kept.format(col=c)} END"
                             for c in ("metadata", "metadata_stamp", "metadata_status"))
        meta_vals = []
        for value in (json.dumps(source.metadata, ensure_ascii=False)
                      if source.metadata is not None else None,
                      source.metadata_stamp, source.metadata_status):
            meta_vals += [source.metadata_stamp, value, source.doc_id, source.content_hash]
        self._conn.execute(
            "INSERT OR REPLACE INTO sources "
            "(doc_id, filename, rel_path, content_hash, format, decoded_at, "
            "decoder_version, text_hash, doc_date, valid_time, authority, "
            "source_url, source_links, genre, work_id, metadata, metadata_stamp, metadata_status) "
            f"VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?, {meta_sql})",
            (
                source.doc_id,
                source.filename,
                source.rel_path,
                source.content_hash,
                source.format.value,
                _iso(source.decoded_at),
                source.decoder_version,
                source.text_hash,
                _iso(source.doc_date),
                source.valid_time.model_dump_json() if source.valid_time else None,
                source.authority.value,
                source.source_url,
                _links_json(source.source_links),
                source.genre,
                work_id_of(source.format.value, source.content_hash),
                *meta_vals,
            ),
        )
        # A source can be re-put with its date or authority resolved after its notes were
        # loaded. Refresh those notes' FTS cards so the index agrees with `sources`.
        self._refresh_card(source.doc_id)
        self._commit()

    def get_source(self, doc_id: str) -> Source | None:
        row = self._conn.execute(
            "SELECT * FROM sources WHERE doc_id=?", (doc_id,)
        ).fetchone()
        if row is None:
            return None
        # `valid_time` may be absent on an older store read mid-upgrade; guard the key.
        vt = row["valid_time"] if "valid_time" in row.keys() else None
        links = row["source_links"] if "source_links" in row.keys() else None
        return Source(
            doc_id=row["doc_id"],
            filename=row["filename"],
            rel_path=row["rel_path"],
            content_hash=row["content_hash"],
            format=DocFormat(row["format"]),
            decoded_at=row["decoded_at"],
            decoder_version=row["decoder_version"],
            text_hash=row["text_hash"] if "text_hash" in row.keys() else None,
            doc_date=row["doc_date"],
            valid_time=TemporalValue.model_validate_json(vt) if vt else None,
            authority=Ordinal(row["authority"]),
            source_url=row["source_url"] if "source_url" in row.keys() else None,
            source_links=_links_from_json(links),
            genre=row["genre"] if "genre" in row.keys() else None,
            work_id=row["work_id"] if "work_id" in row.keys() else None,
            metadata=(json.loads(row["metadata"])
                      if "metadata" in row.keys() and row["metadata"] is not None else None),
            metadata_stamp=row["metadata_stamp"] if "metadata_stamp" in row.keys() else None,
            metadata_status=row["metadata_status"] if "metadata_status" in row.keys() else None,
        )

    def copies_of(self, work_id: str) -> list[str]:
        """The documents that are copies of one work, by `doc_id`."""
        if not work_id:
            return []
        return [r[0] for r in self._conn.execute(
            "SELECT doc_id FROM sources WHERE work_id=? ORDER BY doc_id", (work_id,))]

    def set_source_metadata(self, doc_id: str, metadata: dict[str, str] | None,
                            stamp: str | None, status: str | None) -> None:
        """Set one document's metadata, stamp and status as one unit, touching no other column
        (`lint`'s fill; None for all three clears)."""
        self._conn.execute(
            "UPDATE sources SET metadata=?, metadata_stamp=?, metadata_status=? WHERE doc_id=?",
            (json.dumps(metadata, ensure_ascii=False) if metadata is not None else None,
             stamp, status, doc_id))
        self._commit()

    def set_source_links(self, doc_id: str, url: str | None,
                         links: dict[str, list[SourceLink]] | None) -> bool:
        """Set one document's web links in place, touching no other column (`sagekg links`).

        `add_source` would rewrite the whole row, so this is how links reach a store whose
        documents are already registered. Returns whether the document is registered."""
        cur = self._conn.execute("UPDATE sources SET source_url=?, source_links=? WHERE doc_id=?",
                                 (url, _links_json(links), doc_id))
        self._commit()
        return cur.rowcount == 1

    def record_date_resolution(
        self,
        doc_id: str,
        candidates: list[TemporalValue],
        chosen: TemporalValue | None,
        *,
        reason: str,
        needs_review: bool,
        resolver_version: str,
        refresh_card: bool = True,
    ) -> None:
        """Persist a date-resolution pass: all candidates, the adjudicated row (keyed by
        resolver_version, so a new version adds a row rather than overwriting), and the
        denormalized canonical valid_time on `sources`. Re-running the same resolver_version
        replaces that version's candidate rows."""
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "DELETE FROM source_date_candidates WHERE doc_id=? AND resolver_version=?",
            (doc_id, resolver_version),
        )
        for c in candidates:
            self._conn.execute(
                "INSERT INTO source_date_candidates "
                "(doc_id, start_date, end_date, display, precision, role, source, "
                "confidence, evidence_quote, resolver_version, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (doc_id, _iso(c.start), _iso(c.end), c.display, c.precision.value,
                 c.role.value, c.source.value if c.source else None,
                 c.confidence.value, c.evidence_quote, resolver_version, now),
            )
        self._conn.execute(
            "INSERT OR REPLACE INTO source_date_resolution "
            "(doc_id, valid_time, reason, needs_review, resolver_version, resolved_at) "
            "VALUES (?,?,?,?,?,?)",
            (doc_id, chosen.model_dump_json() if chosen else None, reason,
             1 if needs_review else 0, resolver_version, now),
        )
        # Denormalize the canonical choice onto sources for cheap reads (claims/lint).
        self._conn.execute(
            "UPDATE sources SET valid_time=? WHERE doc_id=?",
            (chosen.model_dump_json() if chosen else None, doc_id),
        )
        # The card states the date, so the document's notes are re-indexed with the new one
        # (a caller that knows the date and its display did not change may skip it).
        if refresh_card:
            self._refresh_card(doc_id)
        self._commit()

    def list_source_ids(self) -> list[str]:
        return [r["doc_id"] for r in self._conn.execute("SELECT doc_id FROM sources ORDER BY doc_id")]

    def set_source_genre(self, doc_id: str, genre: str | None) -> None:
        self._conn.execute("UPDATE sources SET genre=? WHERE doc_id=?", (genre, doc_id))
        self._commit()

    def set_source_authority(self, doc_id: str, authority: Authority) -> None:
        self._conn.execute("UPDATE sources SET authority=? WHERE doc_id=?", (authority.value, doc_id))
        self._commit()

    def clear_source_lineage(self) -> int:
        docs = {d for r in self._conn.execute("SELECT new_doc_id, old_doc_id FROM source_lineage")
                for d in (r["new_doc_id"], r["old_doc_id"])}
        n = self._conn.execute("DELETE FROM source_lineage").rowcount
        for doc_id in docs:  # the card's lineage clause goes with the relation
            self._refresh_card(doc_id)
        self._commit()
        return n

    def get_date_candidates(self, doc_id: str) -> list[TemporalValue]:
        rows = self._conn.execute(
            "SELECT * FROM source_date_candidates WHERE doc_id=? ORDER BY rowid", (doc_id,)
        ).fetchall()
        out: list[TemporalValue] = []
        for r in rows:
            out.append(TemporalValue(
                start=r["start_date"], end=r["end_date"], display=r["display"],
                precision=r["precision"], role=r["role"], source=r["source"],
                confidence=r["confidence"], evidence_quote=r["evidence_quote"],
                resolver_version=r["resolver_version"],
            ))
        return out

    # ----------------------------------------------------------------- entities
    def has_notes_for_doc(self, doc_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM nodes WHERE doc_id=? LIMIT 1", (doc_id,)
        ).fetchone()
        return row is not None

    _INGESTED_HASH = (
        # The bytes the notes came from. `sources.content_hash` is decode's stamp and can move
        # ahead of the notes, so it is only a fallback: MAX() ignores NULLs, so notes written
        # before the per-note column existed fall back to `sources.content_hash`. When decode's
        # text no longer matches the text the notes read, the doc counts as not ingested; a
        # NULL text hash on either side compares the bytes only.
        "SELECT s.doc_id AS doc_id, "
        "CASE WHEN s.text_hash IS NOT NULL AND MAX(n.source_text_hash) IS NOT NULL "
        "AND MAX(n.source_text_hash) != s.text_hash THEN NULL "
        "ELSE COALESCE(MAX(n.source_content_hash), s.content_hash) END AS ingested_hash "
        "FROM sources s JOIN nodes n ON n.doc_id = s.doc_id "
    )

    def materialized_docs(self) -> dict[str, str]:
        # One pass over ix_nodes_doc: a doc is done iff it has >=1 primary note and that note
        # names these bytes.
        rows = self._conn.execute(self._INGESTED_HASH + "GROUP BY s.doc_id").fetchall()
        return {r["doc_id"]: r["ingested_hash"] for r in rows}

    def ingested_hash(self, doc_id: str) -> str | None:
        """The one-doc form of `materialized_docs` (the serial path's skip check): the source bytes
        this doc's notes were extracted from, or None when it has no notes."""
        row = self._conn.execute(self._INGESTED_HASH + "WHERE s.doc_id=?", (doc_id,)).fetchone()
        return row["ingested_hash"] if row else None

    def notes_content_hash(self, doc_id: str) -> str | None:
        """The source bytes this doc's notes were extracted from, or None when it has no notes.
        Unlike `ingested_hash`, it does not ask whether the decoded text still matches the notes:
        a re-decode that changes the text leaves the bytes, and what ingest learned of them, as
        they were."""
        row = self._conn.execute(
            "SELECT COALESCE(MAX(n.source_content_hash), s.content_hash) AS h "
            "FROM sources s JOIN nodes n ON n.doc_id = s.doc_id WHERE s.doc_id=?", (doc_id,)).fetchone()
        return row["h"] if row else None

    def dumped_docs(self) -> set[str]:
        # A doc is dump-done (skipped on resume) if it has a terminal dump_text row: OK, or
        # QUARANTINED (decode timeout/failure, parked until a `reprocess` review decision).
        # ERROR_TRANSIENT is excluded so a transient failure is retried.
        rows = self._conn.execute(
            "SELECT doc_id FROM journal WHERE stage=? AND status IN (?,?)",
            ("dump_text",  # ekg.decode.artefact.DECODE_STAGE (inlined; the store has no decode dep).
                           # The stage string stays `dump_text` so existing journal rows still match.
             JournalStatus.OK.value, JournalStatus.QUARANTINED.value),
        ).fetchall()
        return {r["doc_id"] for r in rows}

    def set_artefact(self, kind: str, path: str | Path) -> None:
        """Record where a stage put an artefact (`kind='decoded_text'` -> the text dir).
        Idempotent; the newest write wins."""
        self._conn.execute(
            "INSERT OR REPLACE INTO artefacts (kind, path, updated_at) VALUES (?,?,?)",
            (kind, str(path), _iso(datetime.now(timezone.utc))),
        )
        self._commit()

    def get_artefact(self, kind: str) -> str | None:
        row = self._conn.execute(
            "SELECT path FROM artefacts WHERE kind=?", (kind,)
        ).fetchone()
        return row["path"] if row else None

    def delete_artefact(self, kind: str) -> None:
        """Forget the artefact recorded under `kind`; a no-op when there is none."""
        self._conn.execute("DELETE FROM artefacts WHERE kind=?", (kind,))
        self._commit()

    def decoded_docs(self) -> dict[str, tuple[str, str]]:
        """Decode resume snapshot: {doc_id: (content_hash, decoder_version)}.

        The decode cache key is (content_hash, decoder_version), not doc_id: doc_id derives
        from rel_path, so a file whose bytes change in place keeps its id. A decoder version
        bump invalidates every artefact that decoder produced.

        `decoder_version IS NOT NULL` separates a decoded doc from one merely registered: a
        failed decode writes a `sources` row with no decoder_version and no `decoded_at`, and
        its `gigo` journal row parks it instead.

        Presence here is not on its own "done": the caller also requires the .txt to exist, so
        decode-done is recomputable from the artefact and survives a wiped journal."""
        rows = self._conn.execute(
            "SELECT doc_id, content_hash, decoder_version FROM sources "
            "WHERE decoder_version IS NOT NULL"
        ).fetchall()
        return {r["doc_id"]: (r["content_hash"], r["decoder_version"]) for r in rows}

    def gigo_rulings(self) -> dict[str, tuple[str, str | None, str | None]]:
        """GIGO resume: every doc with a `gigo` journal row, its status joined to the source
        `content_hash` so a changed file is assessed fresh.

        Returns {doc_id: (status, content_hash, reason)}. `decode` and `ingest` read this to
        honor a verdict before doing work: QUARANTINED/ERROR_FATAL park the doc; OK means
        clear or reviewed_keep (ingest bypasses the gate). This keeps the gate from overwriting
        a human keep/drop verdict. `reprocess` deletes the row, so the doc is decoded again.
        `reason` lets the coverage line say why a doc is parked."""
        rows = self._conn.execute(
            "SELECT j.doc_id AS doc_id, j.status AS status, s.content_hash AS content_hash, "
            "j.reason AS reason "
            "FROM journal j LEFT JOIN sources s ON s.doc_id = j.doc_id "
            "WHERE j.stage=?",
            ("gigo",),  # ekg.gigo.GIGO_STAGE (inlined; store has no gigo dep)
        ).fetchall()
        return {r["doc_id"]: (r["status"], r["content_hash"], r["reason"]) for r in rows}

    def upsert_entity(self, entity: Entity) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO entities "
            "(entity_id, type, canonical_name, aliases, resolver_provenance, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (
                entity.entity_id,
                entity.type,
                entity.canonical_name,
                json.dumps(entity.aliases),
                entity.resolver_provenance,
                _iso(entity.created_at),
            ),
        )
        self._commit()

    def get_entity(self, entity_id: str) -> Entity | None:
        row = self._conn.execute(
            "SELECT * FROM entities WHERE entity_id=?", (entity_id,)
        ).fetchone()
        if row is None:
            return None
        return Entity(
            entity_id=row["entity_id"],
            type=row["type"],
            canonical_name=row["canonical_name"],
            aliases=json.loads(row["aliases"]),
            resolver_provenance=row["resolver_provenance"],
            created_at=row["created_at"],
        )

    def list_entities(self) -> list[Entity]:
        rows = self._conn.execute("SELECT entity_id FROM entities").fetchall()
        return [e for r in rows if (e := self.get_entity(r["entity_id"]))]

    def upsert_alias(self, entry: AliasEntry) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO aliases "
            "(entity_type, normalized_surface, entity_id, provenance, created_at) "
            "VALUES (?,?,?,?,?)",
            (
                entry.entity_type,
                entry.normalized_surface,
                entry.entity_id,
                entry.provenance,
                _iso(entry.created_at),
            ),
        )
        self._commit()

    def lookup_alias(self, entity_type: str, surface: str) -> list[str]:
        norm = alias_key(surface)
        rows = self._conn.execute(
            "SELECT entity_id FROM aliases WHERE entity_type=? AND normalized_surface=?",
            (entity_type, norm),
        ).fetchall()
        return [r["entity_id"] for r in rows]

    def delete_entity(self, entity_id: str) -> None:
        # Unconditional: the caller decides whether reaping is safe. node_entity_refs are
        # left alone.
        cur = self._conn.cursor()
        cur.execute("DELETE FROM aliases WHERE entity_id=?", (entity_id,))
        cur.execute("DELETE FROM entities WHERE entity_id=?", (entity_id,))
        self._commit()

    def delete_alias(self, entity_type: str, normalized_surface: str, entity_id: str) -> None:
        self._conn.execute(
            "DELETE FROM aliases WHERE entity_type=? AND normalized_surface=? AND entity_id=?",
            (entity_type, normalized_surface, entity_id),
        )
        self._commit()

    def merge_entity(self, loser_id: str, survivor_id: str, *, provenance: str | None = None,
                     cluster_key: str | None = None, run_label: str | None = None) -> None:
        if loser_id == survivor_id:
            return
        loser = self.get_entity(loser_id)
        survivor = self.get_entity(survivor_id)
        if loser is None or survivor is None:
            return  # nothing to fold
        cur = self._conn.cursor()
        pages = self.pages_of(loser_id)
        # Record the merge before changing anything (see the entity_merges table).
        loser_aliases = [list(r) for r in cur.execute(
            "SELECT entity_type, normalized_surface, provenance, created_at FROM aliases "
            "WHERE entity_id=?", (loser_id,))]
        held = {(r[0], r[1]) for r in cur.execute(
            "SELECT entity_type, normalized_surface FROM aliases WHERE entity_id=?", (survivor_id,))}
        merge_id = cur.execute(
            "INSERT INTO entity_merges (loser_id, survivor_id, loser_json, survivor_json, "
            "moved_refs, loser_aliases, added_aliases, provenance, cluster_key, run_label, "
            "merged_at, removed_pages) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (loser_id, survivor_id, loser.model_dump_json(), survivor.model_dump_json(),
             json.dumps([[nid, idx] for nid, idx in cur.execute(
                 "SELECT node_id, ref_index FROM node_entity_refs WHERE entity_id=?", (loser_id,))
                 if nid not in pages]),
             json.dumps(loser_aliases),
             json.dumps([a[:2] for a in loser_aliases if (a[0], a[1]) not in held]),
             provenance, cluster_key, run_label, _iso(datetime.now(timezone.utc)),
             self._page_rows(pages)),
        ).lastrowid
        # The loser's pages go with it: `generate` writes no page for an entity that is gone, so
        # left in place they would be re-pointed at the survivor beside its own page.
        for page_id in pages:
            self._delete_node_rows(cur, page_id)
        if pages:
            self._vec_gen += 1
        if provenance:
            provenance = f"{provenance} #m{merge_id}"
        # Re-point mentions. node_entity_refs PK is (node_id, ref_index), which is unchanged
        # by swapping the entity_id, so a plain UPDATE never collides.
        cur.execute(
            "UPDATE node_entity_refs SET entity_id=? WHERE entity_id=?", (survivor_id, loser_id)
        )
        # Re-point alias rows. The PK includes entity_id, so a moved row can collide with a
        # survivor row on (entity_type, normalized_surface); INSERT OR IGNORE keeps the
        # survivor's, and delete_entity below removes the loser's leftovers.
        cur.execute(
            "INSERT OR IGNORE INTO aliases "
            "(entity_type, normalized_surface, entity_id, provenance, created_at) "
            "SELECT entity_type, normalized_surface, ?, provenance, created_at "
            "FROM aliases WHERE entity_id=?",
            (survivor_id, loser_id),
        )
        # Union the loser's aliases (and its former canonical name) onto the survivor.
        merged_aliases = list(
            dict.fromkeys([*survivor.aliases, *loser.aliases, loser.canonical_name])
        )
        prov = survivor.resolver_provenance
        if provenance:
            prov = f"{prov} | {provenance}" if prov else provenance
        self.upsert_entity(
            Entity(
                entity_id=survivor.entity_id,
                type=survivor.type,
                canonical_name=survivor.canonical_name,
                aliases=merged_aliases,
                resolver_provenance=prov,
                created_at=survivor.created_at,
            )
        )
        # delete_entity drops the loser row and its remaining alias rows.
        self.delete_entity(loser_id)
        self._commit()

    def pages_of(self, entity_id: str) -> list[str]:
        return [r["node_id"] for r in self._conn.execute(
            "SELECT n.node_id FROM nodes n JOIN node_entity_refs r ON r.node_id = n.node_id "
            "WHERE n.type='page' AND r.ref_index=0 AND r.entity_id=? ORDER BY n.node_id", (entity_id,))]

    def _page_rows(self, pages: list[str]) -> str | None:
        """The rows `pages` own (`_PAGE_ROWS`) as JSON, for `undo_merges`; None for no pages."""
        if not pages:
            return None
        ids = ",".join("?" * len(pages))
        out = {}
        for table, where in _PAGE_ROWS:
            cur = self._conn.execute(f"SELECT * FROM {table} WHERE {where.format(ids=ids)}",
                                     tuple(pages) * where.count("{ids}"))
            out[table] = {"cols": [d[0] for d in cur.description],
                          "rows": [[_cell_json(v) for v in row] for row in cur]}
        return json.dumps(out)

    def _restore_page_rows(self, cur: sqlite3.Cursor, raw: str | None) -> None:
        if not raw:
            return
        for table, part in json.loads(raw).items():
            cols = ", ".join(part["cols"])
            marks = ",".join("?" * len(part["cols"]))
            verb = "INSERT" if table == "nodes_fts" else "INSERT OR REPLACE"
            cur.executemany(f"{verb} INTO {table} ({cols}) VALUES ({marks})",
                            [[_cell_sql(v) for v in row] for row in part["rows"]])
        self._vec_gen += 1

    def merged_into(self, entity_id: str) -> str | None:
        seen = {entity_id}
        current = entity_id
        while True:
            row = self._conn.execute(
                "SELECT survivor_id FROM entity_merges WHERE loser_id=? ORDER BY merge_id DESC LIMIT 1",
                (current,)).fetchone()
            if row is None:
                return None if current == entity_id else current
            current = row["survivor_id"]
            if current in seen or self.get_entity(current) is not None:
                return current
            seen.add(current)

    def primary_mentions_of(self, entity_id: str) -> list[tuple[str, int, str, str, str | None]]:
        rows = self._conn.execute(
            "SELECT j.node_id, j.ref_index, r.surface, r.entity_type, n.doc_id "
            "FROM node_entity_refs j JOIN nodes n ON n.node_id = j.node_id "
            "JOIN node_refs r ON r.node_id = j.node_id AND r.ref_index = j.ref_index "
            "WHERE j.entity_id = ? AND n.tier = ?", (entity_id, Tier.PRIMARY.value)).fetchall()
        return [(r[0], r[1], r[2], r[3], r[4]) for r in rows]

    def merged_entities(self) -> set[str]:
        return {e for row in self._conn.execute("SELECT loser_id, survivor_id FROM entity_merges")
                for e in row}

    def mention_count(self, entity_id: str) -> int:
        pages = self.pages_of(entity_id)
        row = self._conn.execute(
            f"SELECT count(*) AS n FROM node_entity_refs WHERE entity_id=? "
            f"AND node_id NOT IN ({','.join('?' * len(pages))})", (entity_id, *pages)).fetchone()
        return int(row["n"])

    def unrecorded_merges(self) -> int:
        """Merges no `entity_merges` row can undo, counted over every live entity and every
        entity a recorded merge would restore: a `harmonize:` provenance segment without a
        `#m<id>` tag (made before merges were recorded), or with a tag whose row is gone (a
        store rebuilt from a dump, which does not carry the record)."""
        rows = {r[0] for r in self._conn.execute("SELECT merge_id FROM entity_merges")}

        def unrecorded(prov: str | None) -> int:
            n = 0
            for seg in (prov or "").split(" | "):
                if seg.startswith("harmonize:"):
                    tag = _MERGE_TAG.search(seg)
                    n += tag is None or int(tag.group(1)) not in rows
            return n
        n = sum(unrecorded(r[0]) for r in self._conn.execute("SELECT resolver_provenance FROM entities"))
        for loser_json, survivor_json in self._conn.execute(
                "SELECT loser_json, survivor_json FROM entity_merges"):
            n += sum(unrecorded(json.loads(j).get("resolver_provenance"))
                     for j in (loser_json, survivor_json))
        return n

    def undo_merges(self) -> int:
        """Undo every recorded merge, newest first: restore the survivor as it was and the loser,
        point the moved mentions back at the loser, move its alias rows back, put back the pages
        the merge deleted, and drop the record. Returns the merges undone."""
        rows = self._conn.execute("SELECT * FROM entity_merges ORDER BY merge_id DESC").fetchall()
        # A merged-away id can be minted again later; undoing its merge would write the old entity
        # over the live one. Check every merge first, as the undo would replay them, and change
        # nothing if one would.
        live = {r["entity_id"] for r in self._conn.execute("SELECT entity_id FROM entities")}
        for r in rows:
            if r["loser_id"] in live:
                raise ValueError(
                    f"merge {r['merge_id']} cannot be undone: its merged-away id {r['loser_id']} is "
                    "a live entity again (minted after the merge). Nothing was undone.")
            live.add(r["loser_id"])
        cur = self._conn.cursor()
        for r in rows:
            survivor, loser = r["survivor_id"], r["loser_id"]
            self.upsert_entity(Entity.model_validate_json(r["survivor_json"]))
            self.upsert_entity(Entity.model_validate_json(r["loser_json"]))
            cur.executemany(
                "UPDATE node_entity_refs SET entity_id=? WHERE node_id=? AND ref_index=? "
                "AND entity_id=?", [(loser, nid, idx, survivor) for nid, idx in json.loads(r["moved_refs"])])
            cur.executemany(
                "DELETE FROM aliases WHERE entity_type=? AND normalized_surface=? AND entity_id=?",
                [(t, n, survivor) for t, n in json.loads(r["added_aliases"])])
            cur.executemany(
                "INSERT OR REPLACE INTO aliases (entity_type, normalized_surface, entity_id, "
                "provenance, created_at) VALUES (?,?,?,?,?)",
                [(t, n, loser, prov, created) for t, n, prov, created in json.loads(r["loser_aliases"])])
            self._restore_page_rows(cur, r["removed_pages"])
            cur.execute("DELETE FROM entity_merges WHERE merge_id=?", (r["merge_id"],))
        self._commit()
        return len(rows)

    def reset_harmonize(self) -> dict[str, int]:
        if (n := self.unrecorded_merges()):
            raise ValueError(
                f"{n} entity merge(s) were made before merges were recorded, so harmonize cannot "
                "undo them. Rebuild from resolve instead (`sagekg resolve --rebuild`), which recreates "
                "the entities harmonize starts from.")
        cur = self._conn.cursor()
        out = {"merges_undone": self.undo_merges()}
        out["reviewed"] = cur.execute(
            "SELECT COUNT(*) FROM harmonize_decisions WHERE status IN ('approved','rejected')"
        ).fetchone()[0]
        out["decisions"] = cur.execute("DELETE FROM harmonize_decisions").rowcount
        out["journal"] = cur.execute("DELETE FROM journal WHERE stage='harmonize'").rowcount
        self._commit()
        return out

    # ------------------------------------------------ harmonize decision cache
    def get_harmonize_decision(self, cluster_key: str) -> HarmonizeDecision | None:
        row = self._conn.execute(
            "SELECT * FROM harmonize_decisions WHERE cluster_key=?", (cluster_key,)
        ).fetchone()
        return self._harmonize_row(row) if row else None

    def put_harmonize_decision(self, decision: HarmonizeDecision) -> None:
        now = datetime.now(timezone.utc).isoformat()
        # Preserve created_at on update (INSERT OR REPLACE would reset it), so the row's
        # first-seen time survives a re-cache of the same key.
        prior = self._conn.execute(
            "SELECT created_at FROM harmonize_decisions WHERE cluster_key=?",
            (decision.cluster_key,),
        ).fetchone()
        created = (prior["created_at"] if prior else None) or decision.created_at or now
        self._conn.execute(
            "INSERT OR REPLACE INTO harmonize_decisions "
            "(cluster_key, entity_type, member_ids, verdict_json, status, run_label, "
            "created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
            (
                decision.cluster_key,
                decision.entity_type,
                json.dumps(decision.member_ids),
                json.dumps(decision.verdict),
                decision.status,
                decision.run_label,
                created,
                now,
            ),
        )
        self._commit()

    def list_harmonize_decisions(self, *, status: str | None = None) -> list[HarmonizeDecision]:
        if status is None:
            rows = self._conn.execute("SELECT * FROM harmonize_decisions").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM harmonize_decisions WHERE status=?", (status,)
            ).fetchall()
        return [self._harmonize_row(r) for r in rows]

    def _harmonize_row(self, row: sqlite3.Row) -> HarmonizeDecision:
        return HarmonizeDecision(
            cluster_key=row["cluster_key"],
            entity_type=row["entity_type"],
            member_ids=json.loads(row["member_ids"]),
            verdict=json.loads(row["verdict_json"]),
            status=row["status"],
            run_label=row["run_label"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # ------------------------------------------------ source lineage (revision identity)
    def put_source_lineage(self, lineage: SourceLineage) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO source_lineage (new_doc_id, old_doc_id, relation, method, "
            "basis, signals, adjudicator_version, decided_at) VALUES (?,?,?,?,?,?,?,?)",
            (lineage.new_doc_id, lineage.old_doc_id, lineage.relation, lineage.method,
             lineage.basis, json.dumps(lineage.signals), lineage.adjudicator_version,
             _iso(lineage.decided_at)),
        )
        # The card carries the lineage clause, so both sides' notes are re-indexed now, keeping
        # search and the query context consistent.
        for doc_id in (lineage.new_doc_id, lineage.old_doc_id):
            self._refresh_card(doc_id)
        self._commit()

    def delete_source_lineage(self, new_doc_id: str, old_doc_id: str) -> None:
        self._conn.execute("DELETE FROM source_lineage WHERE new_doc_id=? AND old_doc_id=?",
                           (new_doc_id, old_doc_id))
        for doc_id in (new_doc_id, old_doc_id):  # the card's lineage clause goes with the relation
            self._refresh_card(doc_id)
        self._commit()

    def get_source_lineage(self, doc_id: str) -> SourceLineage | None:
        """A declared relation before an inferred one, then the newest by parsed time (stored text
        with two offsets does not sort by time); the rule `query._revised_docs` follows."""
        rows = self._conn.execute(
            "SELECT * FROM source_lineage WHERE new_doc_id=? OR old_doc_id=?", (doc_id, doc_id),
        ).fetchall()
        return max((self._lineage_of(r) for r in rows),
                   key=lambda l: (l.method == LINEAGE_DECLARED, l.decided_at), default=None)

    def list_source_lineage(self) -> list[SourceLineage]:
        rows = self._conn.execute("SELECT * FROM source_lineage ORDER BY decided_at").fetchall()
        return [self._lineage_of(r) for r in rows]

    @staticmethod
    def _lineage_of(row) -> SourceLineage:
        return SourceLineage(
            new_doc_id=row["new_doc_id"], old_doc_id=row["old_doc_id"], relation=row["relation"],
            method=row["method"] or "", basis=row["basis"] or "",
            signals=json.loads(row["signals"] or "[]"),
            adjudicator_version=row["adjudicator_version"] or "",
            decided_at=datetime.fromisoformat(row["decided_at"]),
        )

    def alias_keys_without_spaces(self, entity_type: str) -> set[str]:
        """Every alias key of `entity_type` with its spaces removed, so spellings apart only by
        spaces or hyphens ("Corvafuse 007", "Corvafuse-007") meet."""
        return {r[0] for r in self._conn.execute(
            "SELECT DISTINCT replace(normalized_surface, ' ', '') FROM aliases WHERE entity_type=?",
            (entity_type,))}

    def note_sections(self, doc_id: str) -> list[tuple[str, int | None, str | None, str | None]]:
        """The document's primary notes as `(node_id, slide, section, source_text_hash)`."""
        out = []
        for r in self._conn.execute(
                "SELECT node_id, source_provenance, source_text_hash FROM nodes WHERE doc_id=? AND "
                "tier=? AND source_provenance IS NOT NULL", (doc_id, Tier.PRIMARY.value)):
            locus = SourceLocus.model_validate_json(r["source_provenance"])
            out.append((r["node_id"], locus.slide, locus.section, r["source_text_hash"]))
        return out

    def set_note_sections(self, doc_id: str, sections: dict[str, str | None]) -> None:
        """Write each note's section (`node_id -> section`) into its locus, then the document's
        search cards. A note's version is not touched: `content_version` leaves the section out."""
        for nid, section in sections.items():
            row = self._conn.execute("SELECT source_provenance FROM nodes WHERE node_id=?",
                                     (nid,)).fetchone()
            if row is None or row["source_provenance"] is None:
                continue
            locus = SourceLocus.model_validate_json(row["source_provenance"])
            self._conn.execute("UPDATE nodes SET source_provenance=? WHERE node_id=?",
                               (locus.model_copy(update={"section": section}).model_dump_json(), nid))
        self._refresh_card(doc_id)
        self._commit()

    def _refresh_card(self, doc_id: str) -> None:
        """Rewrite the FTS card for every note of one document from the current source and
        lineage, each note keeping its own section (`note_card`). The single place the card is
        recomputed, so all callers produce the same string."""
        src = self.get_source(doc_id)
        if src is None:
            return
        card = source_card(src, self.get_source_lineage(doc_id))
        section = "json_extract(source_provenance, '$.section')"
        # One statement per distinct section, not per note: a document has few.
        for (s,) in self._conn.execute(f"SELECT DISTINCT {section} FROM nodes WHERE doc_id=?", (doc_id,)):
            self._conn.execute(
                "UPDATE nodes_fts SET card=? WHERE "
                + _FTS_ROWS.replace("{nodes}", f"SELECT node_id FROM nodes WHERE doc_id=? AND {section} IS ?"),
                (note_card(card, s), doc_id, s),
            )

    # ------------------------------------------------ source rebinds (identity moved)
    def sources_index(self) -> dict[str, tuple[str, str]]:
        """`{doc_id: (content_hash, rel_path)}` for every registered document, read once by the
        rebind check. The hash recognises a moved document; the path tells whether it is still
        where the store expects."""
        rows = self._conn.execute("SELECT doc_id, content_hash, rel_path FROM sources").fetchall()
        return {r["doc_id"]: (r["content_hash"], r["rel_path"]) for r in rows}

    def record_rebind(self, rebind: SourceRebind) -> None:
        """Upsert one rebind row. Keyed on the pair, so a `pending` row becomes `done` or
        `rejected` in place."""
        self._conn.execute(
            "INSERT OR REPLACE INTO source_rebinds (new_doc_id, old_doc_id, old_rel_path, "
            "new_rel_path, content_hash, method, basis, status, decided_by, decided_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (rebind.new_doc_id, rebind.old_doc_id, rebind.old_rel_path, rebind.new_rel_path,
             rebind.content_hash, rebind.method, rebind.basis, rebind.status, rebind.decided_by,
             _iso(rebind.decided_at)),
        )
        self._commit()

    def list_rebinds(self, *, status: str | None = None) -> list[SourceRebind]:
        sql = "SELECT * FROM source_rebinds"
        args: tuple = ()
        if status is not None:
            sql, args = sql + " WHERE status=?", (status,)
        rows = self._conn.execute(sql + " ORDER BY decided_at", args).fetchall()
        return [SourceRebind(
            new_doc_id=r["new_doc_id"], old_doc_id=r["old_doc_id"],
            old_rel_path=r["old_rel_path"], new_rel_path=r["new_rel_path"],
            content_hash=r["content_hash"] or "", method=r["method"] or "",
            basis=r["basis"] or "", status=r["status"], decided_by=r["decided_by"] or "",
            decided_at=datetime.fromisoformat(r["decided_at"]),
        ) for r in rows]

    def pending_rebinds(self) -> list[SourceRebind]:
        """The review queue: candidates the check refused to decide on its own."""
        return self.list_rebinds(status="pending")

    def rebind_doc(self, old_doc_id: str, new_source: Source) -> None:
        """Carry one document's identity to a new `doc_id`, in one transaction.

        Moves the `sources` row (decode stamp, resolved dates, authority), the temporal
        tables, its `nodes` and their `source_provenance`, its `journal` rows, and both sides
        of any `source_lineage`. Note `node_id`s do not move: the `"<doc_id>:n<i>"` prefix is
        opaque, and the provenance of record is the `doc_id` column, which does move.

        If the new `doc_id` is already registered (same bytes under two identities), the newer
        row wins every collision and the old row's leftovers are dropped. If the new doc
        already has notes, the old doc's notes are deleted rather than duplicated.

        Does not touch the decoded `.txt`; `ekg/rebind` moves it."""
        old = self.get_source(old_doc_id)
        if old is None:
            raise KeyError(f"rebind: no source row for {old_doc_id}")
        new_id = new_source.doc_id
        if new_id == old_doc_id:
            return                      # the path did not move; nothing to carry
        with self.transaction():
            cur = self._conn.cursor()
            existing_new = self.get_source(new_id)
            if existing_new is None:
                # Carry the old row forward under the new identity: the minted Source has the
                # path and bytes, the old row has what the pipeline learned.
                self.add_source(new_source.model_copy(update={
                    "decoded_at": new_source.decoded_at or old.decoded_at,
                    "decoder_version": new_source.decoder_version or old.decoder_version,
                    "text_hash": new_source.text_hash or old.text_hash,
                    "doc_date": new_source.doc_date or old.doc_date,
                    "valid_time": new_source.valid_time or old.valid_time,
                    "authority": old.authority,
                    "source_url": new_source.source_url or old.source_url,
                    "source_links": new_source.source_links or old.source_links,
                    # Same bytes, so the same metadata; moved as one unit.
                    **({} if new_source.metadata_stamp is not None else {
                        "metadata": old.metadata, "metadata_stamp": old.metadata_stamp,
                        "metadata_status": old.metadata_status}),
                }))
            if self.has_notes_for_doc(new_id):
                self.delete_doc(old_doc_id)          # same bytes, same evidence: do not duplicate
            else:
                cur.execute("UPDATE nodes SET doc_id=? WHERE doc_id=?", (new_id, old_doc_id))
                for node_id, prov in cur.execute(
                        "SELECT node_id, source_provenance FROM nodes WHERE doc_id=?",
                        (new_id,)).fetchall():
                    if not prov:
                        continue
                    d = json.loads(prov)
                    d["doc_id"] = new_id
                    cur.execute("UPDATE nodes SET source_provenance=? WHERE node_id=?",
                                (json.dumps(d), node_id))
                for table in ("source_date_candidates", "source_date_resolution", *_INVENTORY_TABLES):
                    cur.execute(f"UPDATE OR IGNORE {table} SET doc_id=? WHERE doc_id=?",
                                (new_id, old_doc_id))
                    cur.execute(f"DELETE FROM {table} WHERE doc_id=?", (old_doc_id,))
                cur.execute("UPDATE source_inventory_documents SET rel_path=? WHERE doc_id=?",
                            (new_source.rel_path, new_id))
            # `OR IGNORE` then `DELETE`: a row the new id already has is the one that survives.
            cur.execute("UPDATE OR IGNORE journal SET doc_id=? WHERE doc_id=?",
                        (new_id, old_doc_id))
            cur.execute("DELETE FROM journal WHERE doc_id=?", (old_doc_id,))
            for col in ("new_doc_id", "old_doc_id"):
                cur.execute(f"UPDATE OR IGNORE source_lineage SET {col}=? WHERE {col}=?",
                            (new_id, old_doc_id))
            cur.execute("DELETE FROM source_lineage WHERE new_doc_id=? OR old_doc_id=?",
                        (old_doc_id, old_doc_id))
            cur.execute("DELETE FROM sources WHERE doc_id=?", (old_doc_id,))
            self._refresh_card(new_id)

    # ------------------------------------------------ claims consumed-input
    def set_claims_input(self, entity_id: str, note_versions: set[tuple[str, str]]) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO claims_input (entity_id, input_json, updated_at) VALUES (?,?,?)",
            (entity_id, json.dumps(sorted(list(nv) for nv in note_versions)),
             datetime.now(timezone.utc).isoformat()),
        )
        self._commit()

    def get_claims_input(self, entity_id: str) -> set[tuple[str, str]]:
        row = self._conn.execute(
            "SELECT input_json FROM claims_input WHERE entity_id=?", (entity_id,)
        ).fetchone()
        return {tuple(x) for x in json.loads(row["input_json"])} if row else set()

    # ---------------------------------------------- revision verdicts
    def get_revision_verdicts(self, keys: Iterable[str]) -> dict[str, tuple[str, str, str]]:
        keys = list(keys)
        out: dict[str, tuple[str, str, str]] = {}
        try:
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                for r in self._conn.execute(
                        "SELECT key, verdict, why, judged_at FROM revision_verdicts WHERE key IN "
                        f"({','.join('?' * len(part))})", part):
                    out[r["key"]] = (r["verdict"], r["why"], r["judged_at"])
        except sqlite3.OperationalError:   # an older store opened read-only: no table yet
            return {}
        return out

    def put_revision_verdicts(self, rows: Iterable[tuple[str, str, str, str]]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.executemany(
            "INSERT OR REPLACE INTO revision_verdicts (key, verdict, why, judge, judged_at) "
            "VALUES (?,?,?,?,?)", [(k, v, w, j, now) for k, v, w, j in rows])
        self._commit()

    def prune_revision_verdicts(self, judge: str) -> int:
        n = self._conn.execute("DELETE FROM revision_verdicts WHERE judge != ?", (judge,)).rowcount
        self._commit()
        return n

    # --------------------------------------------- live stage progress
    def set_stage_progress(self, stage: str, done: int, total: int, label: str = "") -> None:
        """Overwrite the single progress row for `stage` (a heartbeat a read-only monitor can
        show). Best-effort: a failure never breaks the stage."""
        try:
            self._conn.execute(
                "INSERT OR REPLACE INTO stage_progress (stage, label, done, total, updated_at) "
                "VALUES (?,?,?,?,?)",
                (stage, label, done, total, datetime.now(timezone.utc).isoformat()),
            )
            self._commit()
        except Exception:  # noqa: BLE001 — monitoring heartbeat, never fatal
            pass

    # -------------------------------------------------------------------- nodes
    def add_nodes(self, nodes: Iterable[Node], *, source_content_hash: str | None = None,
                  source_text_hash: str | None = None,
                  vectors: NodeVectors | None = None) -> None:
        cur = self._conn.cursor()
        cards: dict[str | None, str] = {None: ""}  # per-batch source-card memo (one lookup per doc)
        for node in nodes:
            doc_id = node.source_provenance.doc_id if node.source_provenance else None
            cur.execute(
                "INSERT OR REPLACE INTO nodes "
                "(node_id, tier, type, title, summary, keywords, body, format, doc_id, "
                "source_content_hash, source_text_hash, source_provenance, proposition, "
                "confidence, contested, version, prompt_version, profile_version, created_at, "
                "updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    node.node_id,
                    node.tier.value,
                    node.type,
                    node.title,
                    node.summary,
                    json.dumps(node.keywords),
                    node.body,
                    node.format.value,
                    doc_id,
                    source_content_hash if doc_id else None,
                    source_text_hash if doc_id else None,
                    node.source_provenance.model_dump_json() if node.source_provenance else None,
                    node.proposition,
                    node.confidence.value if node.confidence else None,
                    1 if node.contested else 0,
                    node.version,
                    node.prompt_version,
                    node.profile_version,
                    _iso(node.created_at),
                    _iso(node.updated_at),
                ),
            )
            # Mentions: immutable surfaces, plus any already-resolved entity_ids.
            cur.execute("DELETE FROM node_refs WHERE node_id=?", (node.node_id,))
            cur.execute("DELETE FROM node_entity_refs WHERE node_id=?", (node.node_id,))
            for i, ref in enumerate(node.entity_refs):
                cur.execute(
                    "INSERT INTO node_refs "
                    "(node_id, ref_index, surface, entity_type, role) VALUES (?,?,?,?,?)",
                    (node.node_id, i, ref.surface, ref.entity_type, ref.role),
                )
                if ref.entity_id is not None:
                    cur.execute(
                        "INSERT INTO node_entity_refs "
                        "(node_id, ref_index, entity_id, resolution, resolver_provenance) "
                        "VALUES (?,?,?,?,?)",
                        (
                            node.node_id,
                            i,
                            ref.entity_id,
                            ref.resolution.value if ref.resolution else None,
                            ref.resolver_provenance,
                        ),
                    )
            # FTS: keep one row per node. `card` = the source's identity, so the note is
            # findable by when it was written and how authoritative it is, not only by its prose.
            if doc_id not in cards:
                cards[doc_id] = source_card(self.get_source(doc_id), self.get_source_lineage(doc_id))
            section = node.source_provenance.section if node.source_provenance else None
            cur.execute(f"DELETE FROM nodes_fts WHERE {_FTS_ROW}", (node.node_id,))
            cur.execute(
                "INSERT INTO nodes_fts (node_id, body, title, summary, card) VALUES (?,?,?,?,?)",
                (node.node_id, node.body, node.title, node.summary, note_card(cards[doc_id], section)),
            )
            # Vector: replace with the one supplied, else drop it if the content moved on.
            vec = vectors.by_node.get(node.node_id) if vectors else None
            if vec is not None:
                cur.execute(
                    "INSERT OR REPLACE INTO node_vectors (node_id, model, dim, node_version, vec) "
                    "VALUES (?,?,?,?,?)",
                    (node.node_id, vectors.model, vectors.dim, node.version, _vec_blob(vec)),
                )
            else:
                cur.execute("DELETE FROM node_vectors WHERE node_id=? AND node_version != ?",
                            (node.node_id, node.version))
        self._vec_gen += 1
        self._commit()

    # ----------------------------------------------------------- node vectors
    def put_vectors(self, vectors: NodeVectors) -> int:
        cur = self._conn.cursor()
        n = 0
        for node_id, vec in vectors.by_node.items():
            cur.execute(
                "INSERT OR REPLACE INTO node_vectors (node_id, model, dim, node_version, vec) "
                "SELECT node_id, ?, ?, version, ? FROM nodes WHERE node_id=?",
                (vectors.model, vectors.dim, _vec_blob(vec), node_id),
            )
            n += cur.rowcount
        self._vec_gen += 1
        self._commit()
        return n

    def missing_vector_ids(self, model: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT n.node_id FROM nodes n LEFT JOIN node_vectors v "
            "ON v.node_id=n.node_id AND v.model=? AND v.node_version=n.version "
            "WHERE v.node_id IS NULL ORDER BY n.node_id",
            (model,),
        ).fetchall()
        return [r["node_id"] for r in rows]

    def vector_count(self, model: str) -> int:
        row = self._conn.execute(
            "SELECT count(*) AS n FROM node_vectors v JOIN nodes n "
            "ON n.node_id=v.node_id AND n.version=v.node_version WHERE v.model=?",
            (model,),
        ).fetchone()
        return int(row["n"]) if row else 0

    def _vector_matrix(self, model: str) -> tuple[list[str], np.ndarray]:
        """All current-version vectors in `model`'s space, stacked (rows unit-length)."""
        key = (self._vec_gen, int(self._conn.execute("PRAGMA data_version").fetchone()[0]))
        with self._vec_lock:
            hit = self._vec_cache.get(model)
            if hit is not None and hit[0] == key:
                return hit[1], hit[2]
            rows = self._conn.execute(
                "SELECT v.node_id, v.dim, v.vec FROM node_vectors v JOIN nodes n "
                "ON n.node_id=v.node_id AND n.version=v.node_version "
                "WHERE v.model=? ORDER BY v.node_id",
                (model,),
            ).fetchall()
            ids = [r["node_id"] for r in rows]
            dim = int(rows[0]["dim"]) if rows else 0
            mat = np.empty((len(rows), dim), dtype=np.float32)  # preallocated: no list-of-arrays copy
            for i, r in enumerate(rows):
                mat[i] = np.frombuffer(r["vec"], dtype=np.float32)
            self._vec_cache[model] = (key, ids, mat)
            return ids, mat

    def vector_scores(self, model: str, query: list[float]) -> tuple[list[str], np.ndarray]:
        ids, mat = self._vector_matrix(model)
        if not ids:
            return [], np.zeros(0, dtype=np.float32)
        q = np.asarray(query, dtype=np.float32)
        if q.shape[0] != mat.shape[1]:
            raise ValueError(f"query dim {q.shape[0]} != stored dim {mat.shape[1]} for {model}")
        return ids, mat @ q

    def _row_to_node(self, row: sqlite3.Row) -> Node:
        ref_rows = self._conn.execute(
            "SELECT * FROM node_refs WHERE node_id=? ORDER BY ref_index", (row["node_id"],)
        ).fetchall()
        join = {
            j["ref_index"]: j
            for j in self._conn.execute(
                "SELECT * FROM node_entity_refs WHERE node_id=?", (row["node_id"],)
            ).fetchall()
        }
        refs: list[EntityRef] = []
        for rr in ref_rows:
            j = join.get(rr["ref_index"])
            refs.append(
                EntityRef(
                    surface=rr["surface"],
                    entity_type=rr["entity_type"],
                    role=rr["role"],
                    entity_id=j["entity_id"] if j else None,
                    resolution=ResolutionMethod(j["resolution"]) if j and j["resolution"] else None,
                    resolver_provenance=j["resolver_provenance"] if j else None,
                )
            )
        prov = (
            SourceLocus.model_validate_json(row["source_provenance"])
            if row["source_provenance"]
            else None
        )
        return Node(
            node_id=row["node_id"],
            tier=Tier(row["tier"]),
            type=row["type"],
            title=row["title"],
            summary=row["summary"],
            keywords=json.loads(row["keywords"]),
            body=row["body"],
            format=BodyFormat(row["format"]),
            entity_refs=refs,
            source_provenance=prov,
            proposition=row["proposition"],
            confidence=Ordinal(row["confidence"]) if row["confidence"] else None,
            contested=bool(row["contested"]),
            version=row["version"],
            prompt_version=row["prompt_version"],
            profile_version=row["profile_version"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get_vectors(self, node_ids: list[str]) -> dict[str, tuple[str, np.ndarray]]:
        out: dict[str, tuple[str, np.ndarray]] = {}
        for i in range(0, len(node_ids), 500):
            chunk = node_ids[i:i + 500]
            rows = self._conn.execute(
                "SELECT v.node_id, v.model, v.vec FROM node_vectors v JOIN nodes n "
                "ON n.node_id=v.node_id AND n.version=v.node_version "
                f"WHERE v.node_id IN ({','.join('?' * len(chunk))})", chunk).fetchall()
            for r in rows:
                out[r["node_id"]] = (r["model"], np.frombuffer(r["vec"], dtype=np.float32))
        return out

    def get_node(self, node_id: str) -> Node | None:
        row = self._conn.execute(
            "SELECT * FROM nodes WHERE node_id=?", (node_id,)
        ).fetchone()
        return self._row_to_node(row) if row else None

    def get_nodes_for_docs(self, doc_ids: list[str], *, tier: str | None = None) -> list[Node]:
        """Every node of these documents (optionally of one tier).

        With a tier, the query names `ix_nodes_doc`: a store without `ANALYZE` statistics would
        otherwise walk `ix_nodes_tier_type`, every node of the tier, for each chunk. The order is
        the one that walk gave, `type` then rowid, within each chunk of 500 documents."""
        out: list[Node] = []
        for i in range(0, len(doc_ids), 500):
            chunk = doc_ids[i:i + 500]
            marks = ",".join("?" * len(chunk))
            q = f"SELECT node_id FROM nodes WHERE doc_id IN ({marks})"
            args: list = list(chunk)
            if tier is not None:
                q = (f"SELECT node_id FROM nodes INDEXED BY ix_nodes_doc WHERE doc_id IN ({marks}) "
                     "AND tier=? ORDER BY type, rowid")
                args.append(tier)
            out += [n for n in (self.get_node(r["node_id"]) for r in self._conn.execute(q, args)) if n]
        return out

    def entity_name_index(self) -> dict[str, set[str]]:
        """`{lowercased name: entity ids}` over every entity's canonical name and aliases."""
        index: dict[str, set[str]] = {}
        for r in self._conn.execute("SELECT entity_id, canonical_name FROM entities"):
            if r["canonical_name"]:
                index.setdefault(r["canonical_name"].lower(), set()).add(r["entity_id"])
        for r in self._conn.execute("SELECT entity_id, normalized_surface FROM aliases"):
            index.setdefault(r["normalized_surface"].lower(), set()).add(r["entity_id"])
        return index

    def set_document_subjects(self, subjects: dict[str, tuple[str, str]]) -> None:
        """Replace every document subject with `{doc_id: (entity_id, basis)}`, in one transaction."""
        now = datetime.now(timezone.utc).isoformat()
        with self.transaction():
            self._conn.execute("DELETE FROM document_subjects")
            self._conn.executemany(
                "INSERT INTO document_subjects (doc_id, entity_id, basis, updated_at) VALUES (?,?,?,?)",
                [(d, e, b, now) for d, (e, b) in subjects.items()])
        self._subjects = None

    def document_subjects(self) -> dict[str, tuple[str, str, str]]:
        """`{doc_id: (entity_id, canonical_name, entity_type)}`, read once per connection. Empty on
        a store without the table (an older store opened read-only)."""
        cached = getattr(self, "_subjects", None)
        if cached is not None:
            return cached
        try:
            rows = self._conn.execute(
                "SELECT s.doc_id, s.entity_id, e.canonical_name, e.type FROM document_subjects s "
                "JOIN entities e ON e.entity_id = s.entity_id").fetchall()
        except sqlite3.OperationalError:
            rows = []
        self._subjects = {r["doc_id"]: (r["entity_id"], r["canonical_name"], r["type"]) for r in rows}
        self._subject_docs: dict[str, list[str]] = {}
        for doc_id, (entity_id, _name, _type) in self._subjects.items():
            self._subject_docs.setdefault(entity_id, []).append(doc_id)
        return self._subjects

    def documents_with_subject(self, entity_id: str) -> list[str]:
        """The documents whose subject is this entity (see `document_subjects`)."""
        self.document_subjects()
        return self._subject_docs.get(entity_id, [])

    def get_nodes_for_entity(
        self, entity_id: str, *, tier: str | None = None, type: str | None = None
    ) -> list[Node]:
        rows = self._conn.execute(
            "SELECT DISTINCT node_id FROM node_entity_refs WHERE entity_id=?", (entity_id,)
        ).fetchall()
        nodes = [self.get_node(r["node_id"]) for r in rows]
        return [
            n
            for n in nodes
            if n is not None
            and (tier is None or n.tier.value == tier)
            and (type is None or n.type == type)
        ]

    def query(
        self,
        *,
        tier: str | None = None,
        type: str | None = None,
        entity_id: str | None = None,
    ) -> list[Node]:
        if entity_id is not None:
            return self.get_nodes_for_entity(entity_id, tier=tier, type=type)
        clauses, params = [], []
        if tier is not None:
            clauses.append("tier=?")
            params.append(tier)
        if type is not None:
            clauses.append("type=?")
            params.append(type)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._conn.execute(
            f"SELECT node_id FROM nodes{where}", params
        ).fetchall()
        return [n for r in rows if (n := self.get_node(r["node_id"]))]

    # --------------------------------------------------------------- resolution
    def set_entity_ref(
        self,
        node_id: str,
        ref_index: int,
        entity_id: str,
        method: ResolutionMethod,
        provenance: str | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO node_entity_refs "
            "(node_id, ref_index, entity_id, resolution, resolver_provenance) "
            "VALUES (?,?,?,?,?)",
            (node_id, ref_index, entity_id, method.value, provenance),
        )
        self._commit()

    def get_unresolved_refs(self) -> list[UnresolvedRef]:
        rows = self._conn.execute(
            "SELECT r.node_id, r.ref_index, r.surface, r.entity_type "
            "FROM node_refs r LEFT JOIN node_entity_refs j "
            "ON r.node_id=j.node_id AND r.ref_index=j.ref_index "
            "WHERE j.entity_id IS NULL ORDER BY r.node_id, r.ref_index"
        ).fetchall()
        return [
            UnresolvedRef(
                node_id=r["node_id"],
                ref_index=r["ref_index"],
                surface=r["surface"],
                entity_type=r["entity_type"],
            )
            for r in rows
        ]

    # -------------------------------------------------------------------- edges
    def add_edges(self, edges: Iterable[Edge]) -> None:
        cur = self._conn.cursor()
        for e in edges:
            cur.execute(
                "INSERT OR REPLACE INTO edges "
                "(type, src, dst, strength, consumed_version, provenance, created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (
                    e.type.value,
                    e.src,
                    e.dst,
                    e.strength.value,
                    e.consumed_version,
                    e.provenance,
                    _iso(e.created_at),
                ),
            )
        self._commit()

    def get_edges(
        self,
        *,
        src: str | None = None,
        dst: str | None = None,
        type: EdgeType | None = None,
    ) -> list[Edge]:
        clauses, params = [], []
        if src is not None:
            clauses.append("src=?")
            params.append(src)
        if dst is not None:
            clauses.append("dst=?")
            params.append(dst)
        if type is not None:
            clauses.append("type=?")
            params.append(type.value)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._conn.execute(f"SELECT * FROM edges{where}", params).fetchall()
        return [self._edge_from_row(r) for r in rows]

    def delete_edges(self, edges: Iterable[Edge]) -> int:
        n = 0
        with self.transaction():
            for e in edges:
                n += self._conn.execute("DELETE FROM edges WHERE type=? AND src=? AND dst=?",
                                        (e.type.value, e.src, e.dst)).rowcount
        return n

    @staticmethod
    def _edge_from_row(r) -> Edge:
        return Edge(
            type=EdgeType(r["type"]),
            src=r["src"],
            dst=r["dst"],
            strength=Ordinal(r["strength"]),
            consumed_version=r["consumed_version"],
            provenance=r["provenance"],
            created_at=r["created_at"],
        )

    def dangling_edges(self, type: EdgeType | None = None) -> list[Edge]:
        """Edges whose `dst` node is gone: one set-based query over the whole edge table
        (`nodes.node_id` is the PK, so the NOT EXISTS is an indexed lookup)."""
        clause, params = "", []
        if type is not None:
            clause = " AND e.type=?"
            params.append(type.value)
        rows = self._conn.execute(
            f"SELECT e.* FROM edges e "
            f"WHERE NOT EXISTS (SELECT 1 FROM nodes n WHERE n.node_id=e.dst){clause}",
            params,
        ).fetchall()
        return [self._edge_from_row(r) for r in rows]

    # ------------------------------------------------------------------- search
    def search(self, query: str, *, limit: int = 20) -> list[SearchHit]:
        # Sanitize arbitrary user text into a safe FTS5 query: quote each token
        # (so punctuation/operators are literal) and OR them for keyword recall.
        tokens = re.findall(r"\w+", query)
        if not tokens:
            return []
        parts = [f'"{t}"' for t in tokens]
        # The extractor may write `200 mg` as "two hundred milligrams", which the tokenizer
        # splits into unrelated terms. So the query also asks for the other spelling of each
        # integer (`core.numeral_variants`), as a conjunction rather than a phrase so word
        # order does not matter. Query-side, so no re-index is needed.
        parts += ["(" + " AND ".join(f'"{w}"' for w in group) + ")"
                  for group in numeral_variants(query)]
        match = " OR ".join(parts)
        rows = self._conn.execute(
            "SELECT node_id, bm25(nodes_fts) AS rank FROM nodes_fts "
            "WHERE nodes_fts MATCH ? ORDER BY rank LIMIT ?",
            (match, limit),
        ).fetchall()
        hits: list[SearchHit] = []
        for r in rows:
            node = self.get_node(r["node_id"])
            if node is not None:
                hits.append(SearchHit(node=node, score=-float(r["rank"])))
        return hits

    def search_phrase(self, phrase: str, *, limit: int = 20) -> list[SearchHit]:
        # One FTS5 phrase: the tokens adjacent and in order, so `AVZO-021` matches `avzo 021`
        # and not a node that has `avzo` in one place and `021` in another.
        tokens = re.findall(r"\w+", phrase)
        if not tokens:
            return []
        rows = self._conn.execute(
            "SELECT node_id, bm25(nodes_fts) AS rank FROM nodes_fts "
            "WHERE nodes_fts MATCH ? ORDER BY rank LIMIT ?",
            ('"' + " ".join(tokens) + '"', limit),
        ).fetchall()
        hits: list[SearchHit] = []
        for r in rows:
            node = self.get_node(r["node_id"])
            if node is not None:
                hits.append(SearchHit(node=node, score=-float(r["rank"])))
        return hits

    def entity_surfaces(self) -> dict[str, tuple[str, ...]]:
        # Cached like the vector matrix: valid while neither this connection (`total_changes`)
        # nor another one (`PRAGMA data_version`) has written.
        key = (self._conn.total_changes, int(self._conn.execute("PRAGMA data_version").fetchone()[0]))
        hit = getattr(self, "_surface_cache", None)
        if hit is not None and hit[0] == key:
            return hit[1]
        acc: dict[str, set[str]] = {}
        for r in self._conn.execute("SELECT normalized_surface, entity_id FROM aliases"):
            acc.setdefault(r["normalized_surface"], set()).add(r["entity_id"])
        for r in self._conn.execute("SELECT entity_id, canonical_name FROM entities"):
            acc.setdefault(normalize_surface(r["canonical_name"]), set()).add(r["entity_id"])
        out = {s: tuple(sorted(ids)) for s, ids in acc.items() if s}
        by_token: dict[str, list[str]] = {}
        for s in out:
            words = s.split()
            if len(words) > 1:
                for w in set(words):
                    by_token.setdefault(w, []).append(s)
        self._surface_cache = (key, out)
        self._surface_tokens = by_token
        return out

    def surfaces_with_token(self, token: str) -> list[str]:
        self.entity_surfaces()
        return self._surface_tokens.get(token.lower(), [])

    def term_doc_freq_outside(self, term: str, phrases: list[str]) -> int | None:
        tok = re.findall(r"\w+", term.lower())
        if not tok or not phrases:
            return None
        quoted = []
        for p in phrases:
            words = re.findall(r"\w+", p.lower())
            if words:
                quoted.append('"' + " ".join(words) + '"')
        if not quoted:
            return None
        match = " ".join(f'"{t}"' for t in tok) + " NOT (" + " OR ".join(quoted) + ")"
        try:
            row = self._conn.execute(
                "SELECT count(*) AS n FROM nodes_fts WHERE nodes_fts MATCH ?", (match,)
            ).fetchone()
            return int(row["n"]) if row else None
        except Exception:
            return None

    def entity_documents(self, entity_id: str) -> set[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT n.doc_id FROM node_entity_refs r JOIN nodes n ON n.node_id = r.node_id "
            "WHERE r.entity_id = ? AND n.doc_id IS NOT NULL",
            (entity_id,),
        ).fetchall()
        return {r["doc_id"] for r in rows} | set(self.documents_with_subject(entity_id))

    def node_count(self) -> int:
        """Total nodes: the IDF denominator for query-stage retrieval ranking."""
        row = self._conn.execute("SELECT count(*) AS n FROM nodes").fetchone()
        return int(row["n"]) if row else 0

    def term_doc_freq(self, term: str) -> int:
        """FTS document frequency of `term`: one COUNT over the FTS index, no node hydration."""
        tok = re.findall(r"\w+", term.lower())
        if not tok:
            return 0
        match = " ".join(f'"{t}"' for t in tok)  # AND all sub-tokens of a multiword term
        try:
            row = self._conn.execute(
                "SELECT count(*) AS n FROM nodes_fts WHERE nodes_fts MATCH ?", (match,)
            ).fetchone()
            return int(row["n"]) if row else 0
        except Exception:
            return 0

    # ----------------------------------------------------------- self-healing
    # --- the name inventory (`ekg/names/`) ------------------------------------------------

    def set_inventory(self, doc_id: str, *, content_hash: str, text_hash: str | None,
                      rel_path: str, profile_hash: str, entity_types: Iterable[str], status: str,
                      mentions: Iterable = (), error: str | None = None) -> None:
        """Replace one document's names and its coverage row. Inside the caller's transaction
        when there is one, so ingest writes the names with the notes they were read beside."""
        from ..core.models import alias_key
        from ..names import VERSION

        def digest(value) -> str:
            return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False)
                                  .encode()).hexdigest()

        cur = self._conn.cursor()
        cur.execute("INSERT OR REPLACE INTO source_inventory_meta VALUES (?,?,?)",
                    (VERSION, profile_hash, json.dumps(list(entity_types))))
        cur.execute("DELETE FROM source_inventory_mentions WHERE doc_id=?", (doc_id,))
        for m in mentions:
            payload = m.model_dump(mode="json")
            cur.execute("INSERT OR IGNORE INTO source_inventory_mentions (mention_id, doc_id, "
                        "entity_type, canonical_key, surface_key, year, relationship, payload, "
                        "surface_norm, canonical_norm) VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (digest([doc_id, payload]), doc_id, m.entity_type, alias_key(m.canonical_name),
                         alias_key(m.surface), m.year, m.relationship.value,
                         json.dumps(payload, sort_keys=True, ensure_ascii=False),
                         normalize_surface(m.surface), normalize_surface(m.canonical_name)))
        input_hash = digest([VERSION, doc_id, content_hash, text_hash, rel_path])
        cur.execute("INSERT OR REPLACE INTO source_inventory_documents VALUES (?,?,?,?,?,?,?,?,?)",
                    (doc_id, VERSION, input_hash, content_hash, text_hash, rel_path, profile_hash,
                     status, error))
        self._commit()

    def inventory_row(self, doc_id: str) -> dict | None:
        """The document's coverage row (status, and the bytes and text it was read from)."""
        row = self._conn.execute("SELECT * FROM source_inventory_documents WHERE doc_id=?",
                                 (doc_id,)).fetchone()
        return dict(row) if row else None

    def inventory_mentions(self, doc_id: str) -> list[dict]:
        """The document's names, each as its stored payload."""
        return [json.loads(r["payload"]) for r in self._conn.execute(
            "SELECT payload FROM source_inventory_mentions WHERE doc_id=? ORDER BY mention_id",
            (doc_id,))]

    def _inventory_key_indexed(self) -> bool:
        names = {r["name"] for r in self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='source_inventory_mentions'")}
        return {"ix_inventory_surface_norm", "ix_inventory_canonical_norm"} <= names

    def missing_inventory_keys(self) -> int:
        """Names `query` cannot look up yet: rows without their keys, or every row when the key
        indexes are missing."""
        try:
            if not self._inventory_key_indexed():
                return int(self._conn.execute(
                    "SELECT count(*) FROM source_inventory_mentions").fetchone()[0])
            return int(self._conn.execute("SELECT count(*) FROM source_inventory_mentions "
                                          "WHERE surface_norm IS NULL").fetchone()[0])
        except sqlite3.OperationalError:     # a read-only open of a store without the columns
            return 0

    def fill_inventory_keys(self, *, batch: int = 5000) -> int:
        """Write the lookup keys of rows without them, then add the key indexes; returns how many
        rows got keys."""
        n = 0
        while True:
            rows = self._conn.execute("SELECT mention_id, payload FROM source_inventory_mentions "
                                      "WHERE surface_norm IS NULL LIMIT ?", (batch,)).fetchall()
            if not rows:
                break
            for r in rows:
                p = json.loads(r["payload"])
                surface = p.get("surface") or ""
                self._conn.execute(
                    "UPDATE source_inventory_mentions SET surface_norm=?, canonical_norm=? "
                    "WHERE mention_id=?", (normalize_surface(surface),
                                           normalize_surface(p.get("canonical_name") or surface),
                                           r["mention_id"]))
            n += len(rows)
            self._conn.commit()
        for sql in _INVENTORY_KEY_INDEXES:
            self._conn.execute(sql)
        self._conn.commit()
        return n

    def named_documents(self, key: str, *, year: int | None = None) -> list[dict]:
        """The names stored under one `normalize_surface` key, as surface or as full name: one dict
        per name with `doc_id`, `surface`, `entity_type`, `relationship`, `year`. With `year`, only
        names of that edition year. A store without the keys returns none."""
        sql = ("SELECT doc_id, entity_type, relationship, year, json_extract(payload, '$.surface') "
               "AS surface FROM source_inventory_mentions WHERE {col} = ?"
               + (" AND year = ?" if year is not None else ""))
        args = (key,) if year is None else (key, year)
        try:
            rows = [*self._conn.execute(sql.format(col="surface_norm"), args),
                    *self._conn.execute(sql.format(col="canonical_norm"), args)]
        except sqlite3.OperationalError:
            return []
        return [dict(r) for r in rows]

    def _doc_fts_stamp(self) -> str:
        h = hashlib.sha256()
        for r in self._conn.execute("SELECT doc_id, metadata FROM sources "
                                    "WHERE metadata IS NOT NULL ORDER BY doc_id"):
            h.update(f"{r['doc_id']}\x00{r['metadata']}\x00".encode())
        return h.hexdigest()

    def stale_doc_fts(self) -> int:
        """How many documents `doc_fts` misses or holds wrongly: 0 when it matches the stored
        metadata, else the larger of the documents with metadata and the rows it holds."""
        try:
            row = self._conn.execute("SELECT stamp FROM doc_fts_meta WHERE id = 1").fetchone()
            held = int(self._conn.execute("SELECT count(*) FROM doc_fts").fetchone()[0])
            have = int(self._conn.execute(
                "SELECT count(*) FROM sources WHERE metadata IS NOT NULL").fetchone()[0])
        except sqlite3.OperationalError:
            return 0
        if (row is None and held == 0 and have == 0) or (row and row["stamp"] == self._doc_fts_stamp()):
            return 0
        return max(have, held, 1)

    def rebuild_doc_fts(self) -> int:
        """Rewrite `doc_fts` from `sources.metadata`; returns the documents it holds."""
        from ..metadata import searchable

        cur = self._conn.cursor()
        cur.execute("DELETE FROM doc_fts")
        n = 0
        for r in self._conn.execute("SELECT doc_id, metadata FROM sources WHERE metadata IS NOT NULL"):
            text = searchable(json.loads(r["metadata"]))
            if text:
                cur.execute("INSERT INTO doc_fts (doc_id, meta) VALUES (?, ?)", (r["doc_id"], text))
                n += 1
        cur.execute("INSERT OR REPLACE INTO doc_fts_meta (id, stamp) VALUES (1, ?)",
                    (self._doc_fts_stamp(),))
        self._conn.commit()
        return n

    def metadata_documents(self, phrase: str, *, limit: int = 50) -> list[str]:
        """The documents whose metadata holds `phrase` (its words adjacent, in order), from
        `doc_fts`; a store without it returns none. Callers confirm against `sources.metadata`."""
        words = re.findall(r"\w+", phrase.lower())
        if not words:
            return []
        try:
            return [r["doc_id"] for r in self._conn.execute(
                "SELECT doc_id FROM doc_fts WHERE doc_fts MATCH ? LIMIT ?",
                ('meta : "' + " ".join(words) + '"', limit))]
        except sqlite3.OperationalError:
            return []

    def doc_fts_count(self) -> int:
        try:
            return int(self._conn.execute("SELECT count(*) FROM doc_fts").fetchone()[0])
        except sqlite3.OperationalError:
            return 0

    def first_notes(self, doc_ids: list[str], terms: list[str]) -> dict[str, str]:
        """Each document's note that best matches `terms` (BM25, one statement), else its first
        note: doc_id -> node_id. A document with no notes is absent."""
        if not doc_ids:
            return {}
        marks = ",".join("?" * len(doc_ids))
        out: dict[str, str] = {}
        words = _unique_words(terms)
        if words:
            try:
                for r in self._conn.execute(
                        "SELECT n.doc_id, f.node_id FROM nodes_fts f JOIN nodes n "
                        "ON n.node_id = f.node_id WHERE nodes_fts MATCH ? AND f.rowid IN "
                        "(SELECT c.id FROM nodes_fts_content c JOIN nodes m ON m.node_id = c.c0 "
                        f"WHERE m.doc_id IN ({marks}) AND m.tier = 'primary') ORDER BY bm25(nodes_fts)",
                        (" OR ".join(f'"{w}"' for w in words), *doc_ids)):
                    out.setdefault(r["doc_id"], r["node_id"])
            except sqlite3.OperationalError:
                pass
        for d in doc_ids:
            if d not in out:
                r = self._conn.execute("SELECT node_id FROM nodes WHERE doc_id = ? AND tier = 'primary' "
                                       "ORDER BY node_id LIMIT 1", (d,)).fetchone()
                if r is not None:
                    out[d] = r["node_id"]
        return out

    def prune_inventory(self) -> int:
        """Drop the names of documents the store no longer has."""
        cur = self._conn.cursor()
        n = 0
        for table in _INVENTORY_TABLES:
            n += cur.execute(f"DELETE FROM {table} WHERE doc_id NOT IN (SELECT doc_id FROM sources)"
                             ).rowcount
        self._commit()
        return n

    def delete_doc(self, doc_id: str) -> None:
        cur = self._conn.cursor()
        node_ids = [
            r["node_id"]
            for r in cur.execute(
                "SELECT node_id FROM nodes WHERE doc_id=?", (doc_id,)
            ).fetchall()
        ]
        cur.execute(
            "DELETE FROM nodes_fts WHERE "
            + _FTS_ROWS.replace("{nodes}", "SELECT node_id FROM nodes WHERE doc_id=?"),
            (doc_id,),
        )
        for nid in node_ids:
            cur.execute("DELETE FROM node_refs WHERE node_id=?", (nid,))
            cur.execute("DELETE FROM node_entity_refs WHERE node_id=?", (nid,))
            cur.execute("DELETE FROM node_vectors WHERE node_id=?", (nid,))
            cur.execute(
                "DELETE FROM edges WHERE src=? OR (dst=? AND type != ?)",
                (nid, nid, EdgeType.DERIVED_FROM.value),
            )
        cur.execute("DELETE FROM nodes WHERE doc_id=?", (doc_id,))
        # Temporal rows are re-created idempotently on re-ingest (keyed by
        # resolver_version), but a genuine delete must not orphan them.
        cur.execute("DELETE FROM source_date_candidates WHERE doc_id=?", (doc_id,))
        cur.execute("DELETE FROM source_date_resolution WHERE doc_id=?", (doc_id,))
        for table in _INVENTORY_TABLES:
            cur.execute(f"DELETE FROM {table} WHERE doc_id=?", (doc_id,))
        self._vec_gen += 1
        self._commit()

    def delete_node(self, node_id: str) -> None:
        self._delete_node_rows(self._conn.cursor(), node_id)
        self._vec_gen += 1
        self._commit()

    def _delete_node_rows(self, cur: sqlite3.Cursor, node_id: str) -> None:
        """`delete_node` without the commit, for a caller that owns the write."""
        cur.execute("DELETE FROM node_refs WHERE node_id=?", (node_id,))
        cur.execute("DELETE FROM node_entity_refs WHERE node_id=?", (node_id,))
        cur.execute(f"DELETE FROM nodes_fts WHERE {_FTS_ROW}", (node_id,))
        cur.execute("DELETE FROM node_vectors WHERE node_id=?", (node_id,))
        # Keep inbound `derived_from` edges so derived-staleness (`is_answer_stale`) and the
        # dangling-link check can see the deletion. Stale inbound edges are rewritten when
        # the dependent regenerates.
        cur.execute(
            "DELETE FROM edges WHERE src=? OR (dst=? AND type != ?)",
            (node_id, node_id, EdgeType.DERIVED_FROM.value),
        )
        cur.execute("DELETE FROM nodes WHERE node_id=?", (node_id,))

    def _delete_nodes_bulk(self, select_sql: str, params: tuple = ()) -> int:
        """`delete_node` for every node `select_sql` returns, in one transaction. Inbound
        `derived_from` edges are kept, as `delete_node` keeps them."""
        cur = self._conn.cursor()
        cur.execute("DROP TABLE IF EXISTS temp._bulk_gone")
        cur.execute(f"CREATE TEMP TABLE _bulk_gone AS {select_sql}", params)
        gone = "(SELECT node_id FROM temp._bulk_gone)"
        cur.execute("DELETE FROM nodes_fts WHERE " + _FTS_ROWS.replace("{nodes}", gone[1:-1]))
        for table in ("node_refs", "node_entity_refs", "node_vectors"):
            cur.execute(f"DELETE FROM {table} WHERE node_id IN {gone}")
        cur.execute(f"DELETE FROM edges WHERE src IN {gone} OR (dst IN {gone} AND type != ?)",
                    (EdgeType.DERIVED_FROM.value,))
        n = cur.execute(f"DELETE FROM nodes WHERE node_id IN {gone}").rowcount
        cur.execute("DROP TABLE temp._bulk_gone")
        self._vec_gen += 1
        return n

    def doc_note_refs(self, doc_id: str) -> tuple[int, set[str]]:
        notes = self._conn.execute("SELECT COUNT(*) FROM nodes WHERE doc_id=?", (doc_id,)).fetchone()[0]
        entities = {r[0] for r in self._conn.execute(
            "SELECT DISTINCT r.entity_id FROM node_entity_refs r JOIN nodes n USING (node_id) "
            "WHERE n.doc_id=?", (doc_id,))}
        return notes, entities

    def purge_source(self, doc_id: str) -> dict[str, int]:
        partners = {d for r in self._conn.execute(
            "SELECT new_doc_id, old_doc_id FROM source_lineage WHERE new_doc_id=? OR old_doc_id=?",
            (doc_id, doc_id)) for d in r} - {doc_id}
        notes = self._conn.execute("SELECT COUNT(*) FROM nodes WHERE doc_id=?", (doc_id,)).fetchone()[0]
        self.delete_doc(doc_id)
        cur = self._conn.cursor()
        out = {"notes": notes}
        for table, where in (("journal", "doc_id=?"),
                             ("source_lineage", "new_doc_id=? OR old_doc_id=?"),
                             ("source_rebinds", "new_doc_id=? OR old_doc_id=?"),
                             ("sources", "doc_id=?")):
            params = (doc_id,) * where.count("?")
            out[table] = cur.execute(f"DELETE FROM {table} WHERE {where}", params).rowcount
        for other in partners:            # their cards carried a lineage clause naming this doc
            self._refresh_card(other)
        self._commit()
        return out

    def reset_claims(self) -> dict[str, int]:
        cur = self._conn.cursor()
        lineage_docs = {d for r in cur.execute("SELECT new_doc_id, old_doc_id FROM source_lineage")
                        for d in r}
        out = {"claims": self._delete_nodes_bulk("SELECT node_id FROM nodes WHERE type='claim'")}
        out["claims_input"] = cur.execute("DELETE FROM claims_input").rowcount
        out["journal"] = cur.execute("DELETE FROM journal WHERE stage='claims'").rowcount
        out["source_lineage"] = cur.execute("DELETE FROM source_lineage").rowcount
        out["revision_verdicts"] = cur.execute("DELETE FROM revision_verdicts").rowcount
        for doc_id in lineage_docs:  # the cards carried the lineage clause
            self._refresh_card(doc_id)
        self._commit()
        return out

    def _reset_scope(self, doc_ids: Iterable[str] | None) -> str:
        """Fill `temp._reset_docs` with `doc_ids` (every source when None); returns the subquery
        that selects them."""
        cur = self._conn.cursor()
        cur.execute("DROP TABLE IF EXISTS temp._reset_docs")
        cur.execute("CREATE TEMP TABLE _reset_docs (doc_id TEXT PRIMARY KEY)")
        if doc_ids is None:
            cur.execute("INSERT INTO temp._reset_docs SELECT doc_id FROM sources")
        else:
            cur.executemany("INSERT OR IGNORE INTO temp._reset_docs VALUES (?)",
                            [(d,) for d in doc_ids])
        return "(SELECT doc_id FROM temp._reset_docs)"

    def reset_decode(self, doc_ids: Iterable[str] | None = None) -> dict[str, int]:
        cur = self._conn.cursor()
        docs = self._reset_scope(doc_ids)
        out = {"gigo_reviewed": cur.execute(  # human rulings this reset discards (gigo/review.py)
            "SELECT COUNT(*) FROM journal WHERE stage='gigo' AND reason LIKE 'reviewed_%' "
            f"AND doc_id IN {docs}").fetchone()[0]}
        out["sources"] = cur.execute(
            "UPDATE sources SET decoder_version=NULL, decoded_at=NULL, text_hash=NULL "
            f"WHERE doc_id IN {docs}").rowcount
        out["journal"] = cur.execute(
            f"DELETE FROM journal WHERE stage IN ('dump_text','decode','gigo') AND doc_id IN {docs}"
        ).rowcount
        cur.execute("DROP TABLE temp._reset_docs")
        self._commit()
        return out

    def reset_ingest(self, doc_ids: Iterable[str] | None = None) -> dict[str, int]:
        cur = self._conn.cursor()
        docs = self._reset_scope(doc_ids)
        out = {"notes": self._delete_nodes_bulk(f"SELECT node_id FROM nodes WHERE doc_id IN {docs}")}
        for table in ("source_date_candidates", "source_date_resolution", *_INVENTORY_TABLES):
            out[table] = cur.execute(f"DELETE FROM {table} WHERE doc_id IN {docs}").rowcount
        out["journal"] = cur.execute(
            "DELETE FROM journal WHERE stage IN ('classify','extract','ingest','load') "
            f"AND doc_id IN {docs}").rowcount
        cur.execute("DROP TABLE temp._reset_docs")
        self._commit()
        return out

    def reset_resolve(self) -> dict[str, int]:
        cur = self._conn.cursor()
        out = {table: cur.execute(f"DELETE FROM {table}").rowcount
               for table in ("node_entity_refs", "aliases", "entities", "entity_merges")}
        out["journal"] = cur.execute("DELETE FROM journal WHERE stage='resolve'").rowcount
        self._commit()
        return out

    def clear_entity_links(self, entity_ids: list[str]) -> dict[str, int]:
        from ..core.models import alias_key

        with self.transaction():
            cur = self._conn.cursor()
            cur.execute("CREATE TEMP TABLE IF NOT EXISTS _clear_ids (entity_id TEXT PRIMARY KEY)")
            cur.execute("DELETE FROM temp._clear_ids")
            cur.executemany("INSERT OR IGNORE INTO temp._clear_ids VALUES (?)",
                            [(e,) for e in entity_ids])
            linked = cur.execute(
                "SELECT j.node_id, j.ref_index, r.surface, r.entity_type "
                "FROM node_entity_refs j JOIN temp._clear_ids c ON c.entity_id = j.entity_id "
                "JOIN nodes n ON n.node_id = j.node_id "
                "JOIN node_refs r ON r.node_id = j.node_id AND r.ref_index = j.ref_index "
                "WHERE n.tier = ?", (Tier.PRIMARY.value,)).fetchall()
            cur.executemany("DELETE FROM node_entity_refs WHERE node_id=? AND ref_index=?",
                            [(r["node_id"], r["ref_index"]) for r in linked])
            keys = {(r["entity_type"], alias_key(r["surface"])) for r in linked}
            aliases = cur.execute(
                "DELETE FROM aliases WHERE entity_id IN (SELECT entity_id FROM temp._clear_ids)"
            ).rowcount
            for key in keys:
                aliases += cur.execute(
                    "DELETE FROM aliases WHERE entity_type=? AND normalized_surface=?", key).rowcount
            entities = cur.execute(
                "DELETE FROM entities WHERE entity_id IN (SELECT entity_id FROM temp._clear_ids)"
            ).rowcount
            cur.execute("DROP TABLE temp._clear_ids")
        return {"node_entity_refs": len(linked), "aliases": aliases, "entities": entities}

    def reset_generate(self) -> dict[str, int]:
        out = {"pages": self._delete_nodes_bulk(
            "SELECT node_id FROM nodes WHERE type='page' AND substr(node_id, 1, 5)='page_'")}
        out["journal"] = self._conn.execute("DELETE FROM journal WHERE stage='generate'").rowcount
        self._commit()
        return out

    # ------------------------------------------------------------------ journal
    def set_journal(
        self,
        doc_id: str,
        stage: str,
        status: JournalStatus,
        *,
        reason: str | None = None,
        error: str | None = None,
        duration_ms: int | None = None,
    ) -> None:
        prior = self._conn.execute(
            "SELECT attempts FROM journal WHERE doc_id=? AND stage=?", (doc_id, stage)
        ).fetchone()
        attempts = (prior["attempts"] if prior else 0) + 1
        from datetime import datetime, timezone

        self._conn.execute(
            "INSERT OR REPLACE INTO journal "
            "(doc_id, stage, status, reason, error, attempts, updated_at, duration_ms) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (doc_id, stage, status.value, reason, error, attempts,
             datetime.now(timezone.utc).isoformat(), duration_ms),
        )
        self._commit()

    def _journal_row(self, row: sqlite3.Row) -> JournalEntry:
        return JournalEntry(
            doc_id=row["doc_id"],
            stage=row["stage"],
            status=JournalStatus(row["status"]),
            reason=row["reason"],
            error=row["error"],
            attempts=row["attempts"],
            updated_at=row["updated_at"],
            duration_ms=row["duration_ms"],
        )

    def get_journal(self, doc_id: str, stage: str) -> JournalEntry | None:
        row = self._conn.execute(
            "SELECT * FROM journal WHERE doc_id=? AND stage=?", (doc_id, stage)
        ).fetchone()
        return self._journal_row(row) if row else None

    def delete_journal(self, doc_id: str, stage: str) -> None:
        self._conn.execute(
            "DELETE FROM journal WHERE doc_id=? AND stage=?", (doc_id, stage)
        )
        self._commit()

    def clear_decode_stamp(self, doc_id: str) -> None:
        # `decoded_docs` reads only rows with a decoder_version, so the doc drops out of the
        # decode cache and `_decode_done` no longer skips it.
        self._conn.execute(
            "UPDATE sources SET decoder_version=NULL, decoded_at=NULL WHERE doc_id=?", (doc_id,)
        )
        self._commit()

    def list_journal(self, *, status: JournalStatus | None = None) -> list[JournalEntry]:
        if status is None:
            rows = self._conn.execute("SELECT * FROM journal").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM journal WHERE status=?", (status.value,)
            ).fetchall()
        return [self._journal_row(r) for r in rows]

    # ------------------------------------------------------ LLM/token accounting
    def begin_run(self, run_label: str, *, command: str | None = None,
                  git_sha: str | None = None, log_file: str | None = None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        # Idempotent on run_label: first call inserts started_at; a resume with the
        # same label keeps started_at and only refreshes command/git_sha/log_file.
        self._conn.execute(
            "INSERT INTO runs (run_label, started_at, command, git_sha, log_file) VALUES (?,?,?,?,?) "
            "ON CONFLICT(run_label) DO UPDATE SET "
            "command=COALESCE(excluded.command, runs.command), "
            "git_sha=COALESCE(excluded.git_sha, runs.git_sha), "
            "log_file=COALESCE(excluded.log_file, runs.log_file)",
            (run_label, now, command, git_sha, log_file),
        )
        self._commit()

    def finish_run(self, run_label: str) -> None:
        self._conn.execute(
            "UPDATE runs SET ended_at=? WHERE run_label=?",
            (datetime.now(timezone.utc).isoformat(), run_label),
        )
        self._commit()

    def record_llm_usage(self, run_label: str, stage: str, unit_type: str,
                         unit_id: str, totals: UsageTotals) -> None:
        if totals.n_calls == 0:
            return  # no real LLM call ran -> no row
        self._conn.execute(
            "INSERT OR REPLACE INTO llm_usage "
            "(run_label, stage, unit_type, unit_id, model, input_tokens, output_tokens, "
            "cache_read_tokens, cache_creation_tokens, n_calls, duration_api_ms, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_label, stage, unit_type, unit_id, totals.model,
             totals.input_tokens, totals.output_tokens, totals.cache_read_tokens,
             totals.cache_creation_tokens, totals.n_calls, totals.duration_api_ms,
             datetime.now(timezone.utc).isoformat()),
        )
        self._commit()

    def llm_usage_rollup(self, *, run_label: str | None = None) -> list[dict]:
        where = "WHERE run_label=?" if run_label else ""
        params = (run_label,) if run_label else ()
        rows = self._conn.execute(
            "SELECT stage, COUNT(*) AS units, SUM(n_calls) AS calls, "
            "SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens, "
            "SUM(cache_read_tokens) AS cache_read_tokens, "
            "SUM(cache_creation_tokens) AS cache_creation_tokens, "
            "SUM(duration_api_ms) AS duration_api_ms "
            f"FROM llm_usage {where} GROUP BY stage ORDER BY stage",
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------- the profile a pass ran under
    def stamp_profile(self, run_label: str, *, name: str, version: str,
                      content_digest: str, bound_from: str | None = None) -> None:
        self._conn.execute(
            "INSERT INTO profile_stamps "
            "(run_label, name, version, content_digest, bound_from, stamped_at) "
            "VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(run_label, name, version, content_digest) DO UPDATE SET "
            "bound_from=COALESCE(excluded.bound_from, profile_stamps.bound_from)",
            (run_label, name, version, content_digest, bound_from,
             datetime.now(timezone.utc).isoformat()),
        )
        self._commit()

    def list_profile_stamps(self, *, run_label: str | None = None) -> list[ProfileStamp]:
        where = "WHERE run_label=?" if run_label else ""
        params = (run_label,) if run_label else ()
        rows = self._conn.execute(
            f"SELECT * FROM profile_stamps {where} ORDER BY stamped_at, run_label", params
        ).fetchall()
        return [ProfileStamp(**dict(r)) for r in rows]

    # ---------------------------------------------------------- portability
    def dump(self, fp: IO[str]) -> int:
        def _stream():
            for r in self._conn.execute("SELECT doc_id FROM sources"):
                yield self.get_source(r["doc_id"])
            for r in self._conn.execute("SELECT entity_id FROM entities"):
                yield self.get_entity(r["entity_id"])
            for r in self._conn.execute("SELECT * FROM aliases"):
                yield AliasEntry(
                    entity_type=r["entity_type"],
                    normalized_surface=r["normalized_surface"],
                    entity_id=r["entity_id"],
                    provenance=r["provenance"],
                    created_at=r["created_at"],
                )
            for r in self._conn.execute("SELECT node_id FROM nodes"):
                yield self.get_node(r["node_id"])
            yield from self.get_edges()

        return dump_jsonl(_stream(), fp)

    def load(self, fp: IO[str]) -> int:
        n = 0
        for obj in load_jsonl(fp):
            if isinstance(obj, Source):
                self.add_source(obj)
            elif isinstance(obj, Entity):
                self.upsert_entity(obj)
            elif isinstance(obj, AliasEntry):
                self.upsert_alias(obj)
            elif isinstance(obj, Node):
                self.add_nodes([obj])
            elif isinstance(obj, Edge):
                self.add_edges([obj])
            n += 1
        return n
