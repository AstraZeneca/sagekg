"""The storage abstraction: a repository interface over the knowledge graph.

The pipeline issues interface calls, never raw SQL, so the backend (SQLite by default)
can be swapped. The knowledge body is portable prose; the spine is portable structure.
`dump()`/`load()` is the backend-neutral JSONL seam for moving a graph between backends.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import IO, Iterable, Iterator

import numpy as np
from pydantic import BaseModel

from ..core import (
    AliasEntry,
    Authority,
    Edge,
    EdgeType,
    Entity,
    JournalStatus,
    Node,
    ResolutionMethod,
    Source,
    SourceLineage,
)
from ..llm import UsageTotals


class SearchHit(BaseModel):
    """One FTS5 result: the matched node and a relevance score (higher is better)."""

    node: Node
    score: float


class NodeVectors(BaseModel):
    """Embeddings for some nodes, all in one vector space (`model` = `<model>@<dim>`, see
    `ekg.embed`). Unit-length, so a dot product is the cosine."""

    model: str
    dim: int
    by_node: dict[str, list[float]]
    # What producing them cost (gateway-reported prompt tokens); 0 calls for an offline fake.
    tokens: int = 0
    n_calls: int = 0
    duration_api_ms: int = 0


class UnresolvedRef(BaseModel):
    """A mention awaiting RESOLVE; the resume marker is `entity_id is None`."""

    node_id: str
    ref_index: int
    surface: str
    entity_type: str


class HarmonizeDecision(BaseModel):
    """One cached harmonize cluster decision, also the persisted review record.

    Content-addressed by `cluster_key` (hash of the cluster's identity and adjudicator
    version), so a re-run with unchanged membership is a cache hit and skips the LLM.
    `verdict` is the raw adjudicator JSON (merges / keep_separate / needs_review). `status`:
    'auto' (applied or kept, no human needed), 'pending' (awaiting optional human review),
    'approved'/'rejected' (human decision)."""

    cluster_key: str
    entity_type: str
    member_ids: list[str]
    verdict: dict
    status: str = "auto"
    run_label: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class JournalEntry(BaseModel):
    """One (doc, stage) audit row. An audit log, not the resume authority."""

    doc_id: str
    stage: str
    status: JournalStatus
    reason: str | None = None  # quarantine reason code; the assigned genre on OK classify
    error: str | None = None
    attempts: int = 0
    updated_at: str | None = None
    duration_ms: int | None = None  # wall-clock of this (doc, stage) step, per-thread monotonic


class ProfileStamp(BaseModel):
    """The identity of the profile one pass ran under.

    `content_digest` covers every field, so it changes even when `version` was not bumped.
    `bound_from` is the binding as the operator typed it (a shelf name, or a path to a
    profile JSON)."""

    run_label: str
    name: str
    version: str
    content_digest: str
    bound_from: str | None = None
    stamped_at: str | None = None


class KnowledgeStore(ABC):
    """Backend-neutral repository over the prose-bearing knowledge graph."""

    # --- sources (provenance anchors) ---
    @abstractmethod
    def add_source(self, source: Source) -> None: ...

    @abstractmethod
    def get_source(self, doc_id: str) -> Source | None: ...

    def document_subjects(self) -> dict[str, tuple[str, str, str]]:
        """`{doc_id: (entity_id, canonical_name, entity_type)}`: each document's subject as the last
        claims run found it (`claims.subject`). A store that records none returns {}."""
        return {}

    def documents_with_subject(self, entity_id: str) -> list[str]:
        """The documents whose subject is this entity (see `document_subjects`)."""
        return []

    @abstractmethod
    def set_source_links(self, doc_id: str, url: str | None, links: dict | None) -> bool:
        """Set one document's `source_url` and `source_links` in place, touching no other
        column. Returns whether the document is registered."""

    @abstractmethod
    def has_notes_for_doc(self, doc_id: str) -> bool:
        """Whether any primary note for this document is materialized (resume check)."""

    @abstractmethod
    def dumped_docs(self) -> set[str]:
        """doc_ids with a `dump_text` journal row: the decoded-text-dump idempotency
        ledger, read into the resume snapshot alongside `materialized_docs`."""

    @abstractmethod
    def materialized_docs(self) -> dict[str, str]:
        """`{doc_id: content_hash}`: the source bytes the notes of each ingested doc were
        extracted from.

        The resume done-set, computed in one pass so ingest workers can skip finished docs
        from an in-memory snapshot. A doc is done iff it has at least one primary note and
        that note was extracted from the file as it stands now. `sources.content_hash` is
        decode's stamp and can advance ahead of the notes, so it is not used here."""

    # --- entities + the writable alias index ---
    @abstractmethod
    def upsert_entity(self, entity: Entity) -> None: ...

    @abstractmethod
    def get_entity(self, entity_id: str) -> Entity | None: ...

    @abstractmethod
    def list_entities(self) -> list[Entity]:
        """All entities (lint/sleep iterates the whole graph)."""

    @abstractmethod
    def upsert_alias(self, entry: AliasEntry) -> None: ...

    @abstractmethod
    def lookup_alias(self, entity_type: str, surface: str) -> list[str]:
        """Candidate entity_ids for a (type, surface). May be >1 (ambiguous)."""

    @abstractmethod
    def delete_entity(self, entity_id: str) -> None:
        """Remove an entity and its alias-index rows, unconditionally.

        The caller must only reap an unreferenced entity (see resolve's loser-reap). Node
        `entity_refs` are not touched."""

    @abstractmethod
    def delete_alias(self, entity_type: str, normalized_surface: str, entity_id: str) -> None:
        """Drop one `{entity_type, normalized_surface} -> entity_id` alias row. Used to
        un-learn a surface that was registered against a losing homonym candidate, so a
        later identical surface no longer routes to it."""

    @abstractmethod
    def merge_entity(self, loser_id: str, survivor_id: str, *, provenance: str | None = None,
                     cluster_key: str | None = None, run_label: str | None = None) -> None:
        """Fold `loser_id` into `survivor_id` (the harmonization executor).

        Re-points every mention (`node_entity_refs`) and alias row from loser to survivor,
        unions the loser's aliases onto the survivor, stamps merge provenance, then deletes
        the loser. Claims and edges follow, since they reach an entity only through mentions.
        The loser's pages (`pages_of`) are deleted with their rows, as `delete_node` deletes
        them; the survivor's next `generate` writes its own page from the pooled claims.
        The caller owns the identity decision. No-op if either id is missing or they are equal.

        Each merge is recorded in `entity_merges` first (what it moved), and its provenance is
        tagged `#m<merge_id>`; `cluster_key` and `run_label` say which decision and pass made it.
        The record keeps the deleted page rows, so `undo_merges` puts them back as they were."""

    @abstractmethod
    def pages_of(self, entity_id: str) -> list[str]:
        """The ids of the pages written for this entity: page nodes whose anchor (first mention)
        is it. What a merge of it would delete."""

    @abstractmethod
    def merged_into(self, entity_id: str) -> str | None:
        """The live entity a recorded merge folded `entity_id` into, following later merges of
        the survivor. None when no recorded merge folded it away."""

    @abstractmethod
    def primary_mentions_of(self, entity_id: str) -> list[tuple[str, int, str, str, str | None]]:
        """The mentions on primary notes linked to this entity, as `(node_id, ref_index, surface,
        entity_type, doc_id)`."""

    @abstractmethod
    def merged_entities(self) -> set[str]:
        """Every entity id a recorded merge names, as loser or survivor."""

    @abstractmethod
    def mention_count(self, entity_id: str) -> int:
        """The mentions (`node_entity_refs` rows) that point at this entity, outside its own
        pages: what a merge of it would re-point."""

    # --- harmonize decision cache (incrementality and persisted review) ---
    @abstractmethod
    def get_harmonize_decision(self, cluster_key: str) -> "HarmonizeDecision | None":
        """The cached decision for a cluster content-key, or None. A hit lets harmonize
        reuse the verdict and skip the LLM."""

    @abstractmethod
    def put_harmonize_decision(self, decision: "HarmonizeDecision") -> None:
        """Upsert a cluster's decision (cache entry and persisted review record)."""

    @abstractmethod
    def list_harmonize_decisions(
        self, *, status: str | None = None
    ) -> list["HarmonizeDecision"]:
        """All cached decisions, optionally filtered by status (e.g. 'pending' is the
        review queue)."""

    # --- source lineage (one artifact at two revisions) ---
    @abstractmethod
    def put_source_lineage(self, lineage: "SourceLineage") -> None:
        """Record that one source is a later revision of another. Upserts on (new, old).

        Lineage lets claims order two versions of the same document instead of treating them
        as independent sources.

        Implementations must refresh the affected notes' `nodes_fts` cards, because the card
        carries the lineage clause and search must agree with the stored relation."""

    @abstractmethod
    def get_source_lineage(self, doc_id: str) -> "SourceLineage | None":
        """The lineage this source participates in as either side, or None. Returns a declared
        relation before an inferred one, then the newest, when a document has more than one,
        since that is the one that decides whether this document is current."""

    @abstractmethod
    def list_source_lineage(self) -> list["SourceLineage"]:
        """Every recorded revision relation (read by claims, lint and audit)."""

    # --- claims consumed-input record (staleness convergence) ---
    @abstractmethod
    def set_claims_input(self, entity_id: str, note_versions: set[tuple[str, str]]) -> None:
        """Record the (note_id, version) set the last claims build consumed for this entity.

        This is every anchored primary note fed to the judge, not only the cited subset, so an
        uncited but consumed note does not keep the entity stale."""

    @abstractmethod
    def get_claims_input(self, entity_id: str) -> set[tuple[str, str]]:
        """The consumed-input set from the last claims build, or empty if never built."""

    def copies_of(self, work_id: str) -> list[str]:
        """The documents that are copies of one work (`Source.work_id`), by `doc_id`."""
        return []

    # --- revision verdicts (optional: a store without them keeps none) ---
    def get_revision_verdicts(self, keys) -> dict[str, tuple[str, str, str]]:
        """The kept revision verdicts among `keys`: key -> (verdict, why, judged_at)."""
        return {}

    def put_revision_verdicts(self, rows) -> None:
        """Keep revision verdicts: (key, verdict, why, judge) rows."""

    def prune_revision_verdicts(self, judge: str) -> int:
        """Drop the kept verdicts of any other judge; how many went."""
        return 0

    # --- live stage progress heartbeat ---
    @abstractmethod
    def set_stage_progress(self, stage: str, done: int, total: int, label: str = "") -> None:
        """Overwrite the single live-progress row for `stage`, so a read-only monitor can show
        'done/total' for stages whose LLM usage is batched or deferred. Best-effort; a failure
        must never break the stage."""

    # --- nodes (note | claim | page) ---
    @abstractmethod
    def add_nodes(self, nodes: Iterable[Node], *,
                  source_content_hash: str | None = None,
                  source_text_hash: str | None = None,
                  vectors: NodeVectors | None = None) -> None:
        """Upsert nodes (body, immutable mention surfaces, and any pre-resolved refs).

        `source_content_hash` stamps primary notes with the source bytes they were
        extracted from: the ingest done-signal (`materialized_docs`). `source_text_hash`
        stamps them with the decoded text they read (`Source.text_hash`), so a re-decode that
        changes the text makes them stale. Derived nodes (claims, pages) have no source
        document, so they never carry either.

        `vectors` (optional) are the nodes' embeddings, committed in the same write. A node
        whose content version changes loses its old vector either way, so a vector never
        describes text the node no longer holds."""

    # --- node vectors (the semantic index; like nodes_fts, derived and not dumped) ---
    @abstractmethod
    def put_vectors(self, vectors: NodeVectors) -> int:
        """Store vectors for existing nodes at their current version. Returns rows written."""

    @abstractmethod
    def missing_vector_ids(self, model: str) -> list[str]:
        """Nodes with no vector in `model`'s space at their current version (lint refills)."""

    @abstractmethod
    def vector_count(self, model: str) -> int:
        """Current-version vectors stored in `model`'s space."""

    @abstractmethod
    def vector_scores(self, model: str, query: list[float]) -> tuple[list[str], np.ndarray]:
        """Cosine of `query` against every current-version vector in `model`'s space, as
        parallel (node_ids, float32 scores). Returns all scores, not a top-k, because the query
        stage's stand-out test needs the whole distribution."""

    def get_vectors(self, node_ids: list[str]) -> dict[str, tuple[str, np.ndarray]]:
        """`{node_id: (model, unit vector)}` for these nodes' current versions; a node without a
        vector is absent. A store that keeps no vectors returns {}."""
        return {}

    @abstractmethod
    def get_node(self, node_id: str) -> Node | None: ...

    @abstractmethod
    def get_nodes_for_entity(
        self, entity_id: str, *, tier: str | None = None, type: str | None = None
    ) -> list[Node]:
        """All nodes referencing an entity (what GENERATE gathers per entity)."""

    @abstractmethod
    def query(
        self,
        *,
        tier: str | None = None,
        type: str | None = None,
        entity_id: str | None = None,
    ) -> list[Node]:
        """Structured node lookup by simple spine filters (not raw SQL)."""

    # --- resolution (the two-phase ref join) ---
    @abstractmethod
    def set_entity_ref(
        self,
        node_id: str,
        ref_index: int,
        entity_id: str,
        method: ResolutionMethod,
        provenance: str | None = None,
    ) -> None:
        """Fill a mention's entity_id at RESOLVE; the surface is never overwritten."""

    @abstractmethod
    def get_unresolved_refs(self) -> list[UnresolvedRef]: ...

    # --- edges ---
    @abstractmethod
    def add_edges(self, edges: Iterable[Edge]) -> None: ...

    @abstractmethod
    def get_edges(
        self,
        *,
        src: str | None = None,
        dst: str | None = None,
        type: EdgeType | None = None,
    ) -> list[Edge]: ...

    @abstractmethod
    def delete_edges(self, edges: Iterable[Edge]) -> int:
        """Delete these edges, matched on (type, src, dst), in one transaction. Returns the
        number deleted."""

    @abstractmethod
    def dangling_edges(self, type: EdgeType | None = None) -> list[Edge]:
        """Edges whose `dst` node no longer exists (broken provenance). One set-based
        query, not a per-edge lookup, since the integrity check runs over the whole edge table."""

    # --- search (FTS5 over the prose body) ---
    @abstractmethod
    def search(self, query: str, *, limit: int = 20) -> list[SearchHit]:
        """Keyword recall over the prose, ranked.

        Every implementation also searches the other spelling of each integer in `query`
        (`core.numeral_variants`), so "200 mg" matches "two hundred milligrams".

        Recall spans the note's prose and its source card (`core.source_card`: document name,
        date and its meaning, year, authority tier), so a question can match a note by facts
        about its source."""

    def search_phrase(self, phrase: str, *, limit: int = 20) -> list[SearchHit]:
        """Keyword recall for one name: nodes holding all of `phrase`'s tokens in order, ranked.
        The query stage searches each name the question mentions this way (`question_anchors`).
        A store without phrase search falls back to `search`."""
        return self.search(phrase, limit=limit)

    def list_source_ids(self) -> list[str]:
        """Every registered document id."""
        return []

    def set_source_genre(self, doc_id: str, genre: str | None) -> None:
        """Record the genre a document was classified as, touching no other column."""

    def set_source_authority(self, doc_id: str, authority: Authority) -> None:
        """Record a document's authority tier, touching no other column. The notes' cards, which
        name the tier, are not refreshed here: `record_date_resolution` or `add_source` does it."""

    def clear_source_lineage(self) -> int:
        """Delete every recorded revision relation, so the next claims run decides them again
        (they are derived from document dates). Returns the number deleted."""
        return 0

    def delete_source_lineage(self, new_doc_id: str, old_doc_id: str) -> None:
        """Delete one recorded revision relation, refreshing both sides' cards."""

    def entity_documents(self, entity_id: str) -> set[str]:
        """The documents with at least one note mentioning this entity, plus the documents whose
        subject it is. Read by the query stage to join entities a question names together. A
        store without mention refs returns the subject documents only."""
        return set(self.documents_with_subject(entity_id))

    def claim_documents(self, node_id: str) -> list[str]:
        """The documents behind a derived node (a claim): the `doc_id` of each note its
        `derived_from` edges reach, in edge order, each once."""
        out: dict[str, None] = {}
        for e in self.get_edges(src=node_id, type=EdgeType.DERIVED_FROM):
            note = self.get_node(e.dst)
            if note is not None and note.source_provenance is not None:
                out.setdefault(note.source_provenance.doc_id)
        return list(out)

    def term_doc_freq_outside(self, term: str, phrases: list[str]) -> int | None:
        """Nodes that match `term` outside every phrase in `phrases` (each phrase contains the
        term). None when the store cannot answer, so the caller keeps the term."""
        return None

    def surfaces_with_token(self, token: str) -> list[str]:
        """The multi-word names in `entity_surfaces` that contain `token` as a word."""
        return []

    def entity_surfaces(self) -> dict[str, tuple[str, ...]]:
        """Every name the store knows an entity by, `{normalized surface: entity ids}`: the alias
        index plus each entity's canonical name. Read by the query stage to find the names a
        question mentions. A store without an alias index returns {}."""
        return {}

    @abstractmethod
    def node_count(self) -> int:
        """Total nodes in the store: the IDF denominator for query-stage retrieval ranking.
        One set-based COUNT, not a scan."""

    @abstractmethod
    def term_doc_freq(self, term: str) -> int:
        """Number of nodes whose prose matches `term` (one FTS COUNT, no node hydration): the
        document frequency for IDF ranking. Returns 0 if the term can't be matched."""

    # --- self-healing re-entry ---
    def set_source_metadata(self, doc_id: str, metadata, stamp, status) -> None:
        raise NotImplementedError

    # The name inventory (`ekg/names/`). Only `SqliteStore` keeps one.
    def set_inventory(self, doc_id: str, **kw) -> None:
        raise NotImplementedError

    def inventory_row(self, doc_id: str) -> dict | None:
        raise NotImplementedError

    def inventory_mentions(self, doc_id: str) -> list[dict]:
        raise NotImplementedError

    def prune_inventory(self) -> int:
        raise NotImplementedError

    def alias_keys_without_spaces(self, entity_type: str) -> set[str]:
        return set()

    # Slide titles on notes (`ekg/decode/sections.py`). Only `SqliteStore` keeps them.
    def note_sections(self, doc_id: str) -> list:
        raise NotImplementedError

    def set_note_sections(self, doc_id: str, sections: dict) -> None:
        raise NotImplementedError

    # What `query` reads of the names and metadata. A store without them finds nothing.
    def missing_inventory_keys(self) -> int:
        return 0

    def fill_inventory_keys(self) -> int:
        return 0

    def named_documents(self, key: str, *, year: int | None = None) -> list[dict]:
        return []

    def stale_doc_fts(self) -> int:
        return 0

    def rebuild_doc_fts(self) -> int:
        return 0

    def metadata_documents(self, phrase: str, *, limit: int = 50) -> list[str]:
        return []

    def doc_fts_count(self) -> int:
        return 0

    def first_notes(self, doc_ids: list[str], terms: list[str]) -> dict[str, str]:
        return {}

    @abstractmethod
    def delete_doc(self, doc_id: str) -> None:
        """Delete all primary output for a document (its notes, refs, edges)."""

    @abstractmethod
    def delete_node(self, node_id: str) -> None:
        """Delete a single node and everything attached to it (derived regeneration)."""

    @abstractmethod
    def doc_note_refs(self, doc_id: str) -> tuple[int, set[str]]:
        """How many notes the document has, and the entity ids those notes refer to."""

    @abstractmethod
    def purge_source(self, doc_id: str) -> dict[str, int]:
        """Remove a document from the KB: what `delete_doc` removes, then its `sources` row, its
        journal rows, and the lineage and rebind rows it takes part in (refreshing the other side's
        cards). Inbound `derived_from` edges are kept, as `delete_node` keeps them, so claims and
        pages built on its notes go stale. Returns the rows deleted, by kind."""

    # --- stage rebuild (`--rebuild`; see `orchestrate/rebuild.py`) ---
    @abstractmethod
    def reset_claims(self) -> dict[str, int]:
        """Delete everything the claims stage wrote and decided: claim nodes with their refs,
        vectors and edges (inbound `derived_from` edges are kept, as `delete_node` keeps them, so
        dependents see the deletion), the consumed-input records, the claims journal and the
        source lineage. Returns the rows deleted, by kind."""

    @abstractmethod
    def reset_decode(self, doc_ids: Iterable[str] | None = None) -> dict[str, int]:
        """Clear decode's record for every document in `doc_ids` (all when None): the decode
        stamp and text hash on its `sources` row, and its decode, dump_text and GIGO journal rows,
        reviewed GIGO rulings included. The row itself stays, since ingest also writes it.
        Returns the rows changed, by kind."""

    @abstractmethod
    def reset_ingest(self, doc_ids: Iterable[str] | None = None) -> dict[str, int]:
        """What `delete_doc` deletes, for every document in `doc_ids` (all when None) in one
        pass: their notes with refs, entity links, vectors and edges, their date candidates and
        resolutions, and their classify/extract/ingest/load journal rows. GIGO verdicts belong to
        decode and are kept. Returns the rows deleted, by kind."""

    @abstractmethod
    def reset_resolve(self) -> dict[str, int]:
        """Delete everything the resolve stage wrote: every mention's entity link, every entity
        and alias, and the resolve journal. Notes and their mentions (`node_refs`) stay, so every
        mention is unresolved again. Harmonize's cached decisions are downstream and stay.
        Returns the rows deleted, by kind."""

    @abstractmethod
    def clear_entity_links(self, entity_ids: list[str]) -> dict[str, int]:
        """Make the mentions linked to `entity_ids` unresolved again, in one transaction: their
        links on primary notes (claims and pages keep theirs), every alias row of the ids, every
        alias row under the cleared mentions' (type, alias key) whichever entity it names, and the
        entity rows. Returns the rows deleted, by kind."""

    @abstractmethod
    def undo_merges(self) -> int:
        """Undo every merge recorded in `entity_merges`, newest first, restoring the entities,
        mention links and alias rows as resolve left them. Returns the merges undone."""

    @abstractmethod
    def reset_harmonize(self) -> dict[str, int]:
        """Undo every recorded merge, then delete every harmonize decision (human approvals and
        rejections included) and the harmonize journal. Raises ValueError, changing nothing,
        when a merge predates the merge record (`unrecorded_merges`), since it cannot be undone.
        Returns the rows changed, by kind."""

    @abstractmethod
    def reset_generate(self) -> dict[str, int]:
        """Delete everything the generate stage wrote: entity pages (`page_*`, not query answers)
        with their refs, vectors and edges (inbound `derived_from` edges kept, so an answer built
        on a page sees it go) and the generate journal. Returns the rows deleted, by kind."""

    # --- journal (audit log; the store remains the resume authority) ---
    @abstractmethod
    def set_journal(
        self,
        doc_id: str,
        stage: str,
        status: JournalStatus,
        *,
        reason: str | None = None,
        error: str | None = None,
        duration_ms: int | None = None,
    ) -> None: ...

    @abstractmethod
    def get_journal(self, doc_id: str, stage: str) -> JournalEntry | None: ...

    @abstractmethod
    def delete_journal(self, doc_id: str, stage: str) -> None: ...

    @abstractmethod
    def clear_decode_stamp(self, doc_id: str) -> None:
        """Forget which decoder produced this doc's text, so the next decode pass redoes it."""

    @abstractmethod
    def list_journal(self, *, status: JournalStatus | None = None) -> list[JournalEntry]: ...

    # --- LLM/token accounting (operational telemetry; not in the JSONL dump) ---
    @abstractmethod
    def begin_run(self, run_label: str, *, command: str | None = None,
                  git_sha: str | None = None, log_file: str | None = None) -> None:
        """Record (or refresh) a pass's start row. Idempotent on `run_label` so a
        resume reuses the same pass rather than starting a new one."""

    @abstractmethod
    def finish_run(self, run_label: str) -> None:
        """Stamp the pass's `ended_at` (best-effort; absence just means 'unfinished')."""

    @abstractmethod
    def record_llm_usage(self, run_label: str, stage: str, unit_type: str,
                         unit_id: str, totals: UsageTotals) -> None:
        """Persist one unit's LLM usage under a pass. Upserts on
        (run_label, stage, unit_type, unit_id); a no-op if `totals.n_calls == 0`."""

    @abstractmethod
    def llm_usage_rollup(self, *, run_label: str | None = None) -> list[dict]:
        """Per-stage token totals (optionally scoped to one pass), for reporting."""

    # --- the profile a pass ran under (operational; not in the JSONL dump) ---
    @abstractmethod
    def stamp_profile(self, run_label: str, *, name: str, version: str,
                      content_digest: str, bound_from: str | None = None) -> None:
        """Append the identity of the profile this pass is running under. Idempotent on
        the whole identity, so a resume re-stamps the same row and a pass that saw two
        different profiles keeps both."""

    @abstractmethod
    def list_profile_stamps(self, *, run_label: str | None = None) -> list[ProfileStamp]:
        """Every stamp, oldest first (optionally scoped to one pass), so a reader can see
        each profile version a store was built under."""

    # --- portability seam ---
    @abstractmethod
    def dump(self, fp: IO[str]) -> int:
        """Serialize the whole graph to backend-neutral JSONL. Returns count."""

    @abstractmethod
    def load(self, fp: IO[str]) -> int:
        """Rebuild the graph from JSONL. Returns count."""

    def transaction_open(self) -> bool:
        """Whether a `transaction()` block's write unit is still open. A store whose database can
        end a transaction on its own (SQLite rolls back on a full disk or an I/O error) says so
        here, so a caller holding a long unit can stop instead of writing outside it."""
        return True

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Group several write calls into one atomic unit (the writer-actor seam).

        Inside the block the individual write methods must not commit on their own; the
        unit commits on clean exit and rolls back on any exception. The default is a no-op
        passthrough (each call self-commits).
        """
        yield

    def close(self) -> None:  # optional override
        pass
