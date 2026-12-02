"""Lint / sleep: the knowledge-graph health check over the whole current graph (`docs/lint.md`).

Three layers:

  1. Deterministic sweep (no LLM): pages whose `derived_from` set no longer
     matches the entity's current claims (stale -> regen); claims whose evidence
     notes changed (-> recompute confidence); orphan entities and claimless pages;
     dangling links; duplicate-candidate entities.
  2. Targeted LLM pass over what the sweep flags (contradictions, supersedence,
     dedup, gaps), via the injected `LintLLM` seam; off by default.
  3. Act: recompute claims for affected entities, purge stale derived knowledge,
     regenerate pages, and heal dangling edges.

`run_lint` (CLI `sagekg lint`, `sagekg run --through lint`) sweeps, acts, and fills any node
vector that is missing or from another embedding model (`ekg.embed`). `fix=False` is a
report-only sweep for Python callers.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from pydantic import BaseModel, Field

from ..claims import ClaimJudge, ClaimsStage, claims_stale_for_entity
from ..core import DomainProfile, EdgeType, Tier, normalize_surface
from ..decode import artefact
from ..embed import Embedder, embed_texts, get_embedder, node_text, record_embed_usage
from ..generate import PageGenerator, PageLLM
from ..generate.generator import is_broken_page
from ..store import KnowledgeStore, NodeVectors
from .coverage import SourceCoverage, log_source_coverage, measure_source_coverage

_log = logging.getLogger(__name__)


class DanglingLink(BaseModel):
    src: str
    dst: str
    type: str


def dangling_links(store: KnowledgeStore) -> list[DanglingLink]:
    """`derived_from` edges whose endpoint node is missing (broken provenance).

    Delegates to the store's set-based `dangling_edges` (one query) rather than a
    per-edge `get_node` scan, which is O(edges) round-trips."""
    links = [
        DanglingLink(src=e.src, dst=e.dst, type=e.type.value)
        for e in store.dangling_edges(type=EdgeType.DERIVED_FROM)
    ]
    # Log each one so an operator can see which provenance edge lost its endpoint.
    for d in links:
        _log.info("lint: dangling %s -> %s (%s)", d.src, d.dst, d.type)
    return links


class LintFindings(BaseModel):
    stale_claim_entities: list[str] = Field(default_factory=list)  # notes changed -> recompute
    stale_pages: list[str] = Field(default_factory=list)
    broken_pages: list[str] = Field(default_factory=list)  # body is a cut-off CLI reply, not text
    orphan_entities: list[str] = Field(default_factory=list)
    claimless_pages: list[str] = Field(default_factory=list)
    stale_answers: list[str] = Field(default_factory=list)  # filed answers whose evidence changed
    dangling: list[DanglingLink] = Field(default_factory=list)
    duplicate_candidates: list[list[str]] = Field(default_factory=list)
    #: nodes with no vector in the configured embedding model's space at their current version
    #: (never embedded, the embed call failed, or another model). 0 when embedding is off.
    missing_vectors: int = 0
    #: documents with no names read from their current bytes and text (`ekg/names/`): never
    #: read, or the read failed.
    missing_names: int = 0
    #: tabular documents whose metadata does not match the profile's `source_metadata_fields` and
    #: their text (`ekg/metadata.py`); 0 when the profile names none.
    missing_metadata: int = 0
    #: stored names `query` cannot look up yet: stored names without lookup keys, or a store
    #: without the key indexes (`SqliteStore.fill_inventory_keys`).
    missing_inventory_keys: int = 0
    #: deck notes whose slide title (`SourceLocus.section`) is missing or differs from their
    #: decoded text (`ekg/decode/sections.py`).
    missing_sections: int = 0
    #: documents whose metadata `query`'s search index (`doc_fts`) misses or holds wrongly.
    missing_doc_fts: int = 0
    #: files stored more than once (`Source.work_id`): the files, their copies, and the files whose
    #: copies disagree on date, genre or authority. Reported only; nothing is changed.
    duplicate_files: int = 0
    duplicate_copies: int = 0
    duplicate_disagree: int = 0


class LintReport(BaseModel):
    findings: LintFindings
    #: how much of each decoded document is represented by its notes (`coverage.py`). A
    #: measurement, never a pass/fail. `None` when there was no decoded text to measure against.
    source_coverage: SourceCoverage | None = None
    claims_recomputed: int = 0
    pages_regenerated: int = 0
    pages_purged: int = 0
    danglers_healed: int = 0      # dangling derived_from edges cleared by the heal pass
    danglers_remaining: int = 0   # danglers still present after the heal (should be 0; logged if not)
    failed: int = 0               # per-entity recompute failures; skipped, not fatal
    vectors_filled: int = 0       # node vectors written by the fill pass (fix mode, embedding on)
    names_filled: int = 0         # documents whose names the fill pass read (fix mode)
    metadata_filled: int = 0      # documents whose metadata the fill read or cleared (fix mode)
    sections_filled: int = 0      # deck notes given their slide title (fix mode)

    def coverage(self) -> str:
        """One-line stage summary, in the same style as the other stages'."""
        f = self.findings
        return (f"recomputed {self.claims_recomputed} / regenerated {self.pages_regenerated} / "
                f"purged {self.pages_purged} / dangling healed {self.danglers_healed}, left "
                f"{self.danglers_remaining} / vectors {self.vectors_filled} / names {self.names_filled}"
                f" / metadata {self.metadata_filled} / slide titles {self.sections_filled}"
                f" / failed {self.failed}"
                f" · orphans {len(f.orphan_entities)} / duplicate candidates {len(f.duplicate_candidates)}"
                f" / stale answers {len(f.stale_answers)}")


class LintLLM(Protocol):
    """Targeted adjudication over flagged items (contradictions, dedup, gaps)."""

    def adjudicate(self, findings: LintFindings) -> None: ...


def _anchor_id(node) -> str | None:
    for r in node.entity_refs:
        if r.entity_id is not None:
            return r.entity_id
    return None


def _entity_id_of_page(page) -> str | None:
    return _anchor_id(page)


def sweep(store: KnowledgeStore, profile: DomainProfile) -> LintFindings:
    """The deterministic graph health sweep: exact checks, no LLM."""
    f = LintFindings(dangling=dangling_links(store))
    generator = PageGenerator(store, profile)

    entities = store.list_entities()
    by_name: dict[tuple[str, str], list[str]] = {}
    for ent in entities:
        # orphan: nothing references it.
        refs = store.get_nodes_for_entity(ent.entity_id)
        if not refs:
            f.orphan_entities.append(ent.entity_id)
            continue
        by_name.setdefault((ent.type, normalize_surface(ent.canonical_name)), []).append(ent.entity_id)

        # claims out of date wrt the entity's current primary notes.
        if _claims_stale(store, ent.entity_id):
            f.stale_claim_entities.append(ent.entity_id)

    f.duplicate_candidates = [ids for ids in by_name.values() if len(ids) > 1]
    emb = get_embedder()
    if emb is not None:
        f.missing_vectors = len(store.missing_vector_ids(emb.model_id))
    from ..names.fill import missing_names

    f.missing_names = len(missing_names(store))
    from ..metadata import stale_documents

    f.missing_metadata = len(stale_documents(store, profile.source_metadata_fields))
    f.missing_inventory_keys = store.missing_inventory_keys()
    f.missing_doc_fts = store.stale_doc_fts()
    f.duplicate_files, f.duplicate_copies, f.duplicate_disagree = _duplicate_sources(store)

    from ..query.query import is_answer_stale

    for page in store.query(tier=Tier.DERIVED.value, type="page"):
        eid = _entity_id_of_page(page)
        if is_broken_page(page):   # regenerated if anchored, purged if a filed answer
            f.broken_pages.append(page.node_id)
            continue
        if eid is None:  # an anchorless derived page = a filed answer (compounding tier)
            if is_answer_stale(store, page):
                f.stale_answers.append(page.node_id)
            continue
        claims = store.get_nodes_for_entity(eid, tier=Tier.DERIVED.value, type="claim")
        if not claims:
            f.claimless_pages.append(page.node_id)
        elif generator.is_stale(eid, page):
            f.stale_pages.append(page.node_id)
    return f


def _duplicate_sources(store) -> tuple[int, int, int]:
    """Files stored more than once (`Source.work_id`), their copies, and how many of those files
    have copies that disagree on date, genre or authority. (0, 0, 0) for a store without works."""
    conn = getattr(store, "_conn", None)
    if conn is None or "work_id" not in {r[1] for r in conn.execute("PRAGMA table_info(sources)")}:
        return 0, 0, 0
    row = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(n), 0), COALESCE(SUM(d), 0) FROM ("
        " SELECT COUNT(*) n, (COUNT(DISTINCT COALESCE(valid_time, '')) > 1"
        "  OR COUNT(DISTINCT COALESCE(genre, '')) > 1 OR COUNT(DISTINCT authority) > 1) d"
        " FROM sources WHERE work_id IS NOT NULL GROUP BY work_id HAVING COUNT(*) > 1)").fetchone()
    return int(row[0]), int(row[1]), int(row[2])


def _claims_stale(store: KnowledgeStore, entity_id: str) -> bool:
    """True if the entity's claims' evidence set != its current anchored notes.

    Alias of `claims.claims_stale_for_entity`, shared with the driver's incremental work set."""
    return claims_stale_for_entity(store, entity_id)


def _recompute_claims(claims_stage: ClaimsStage, entity_ids, report: LintReport, *,
                      workers: int = 1) -> set[str]:
    """Recompute claims for `entity_ids` via the stage's guarded batch, `workers` calls at a time,
    and fold its counts into the lint report. `ClaimsStage.run` already turns a per-entity failure
    into a recorded skip. Returns the entities that were recomputed successfully (for page regen)."""
    ids = sorted(set(entity_ids))
    if not ids:
        return set()
    crep = claims_stage.run(ids, workers=workers)
    report.claims_recomputed += crep.entities_processed
    report.failed += crep.failed
    return set(ids) - set(crep.failed_ids)


def _text_root(project, store):
    """Where `decode` committed the text, or None when nothing can say where it is.

    Asks the store first, since `decode --out` may have written the text outside
    `<data_dir>/decoded_text/`. Duck-typed on `data_dir` so a stub project works."""
    return artefact.recorded_text_root(store, getattr(project, "data_dir", None))


def run_lint(
    project,
    *,
    store: KnowledgeStore | None = None,
    judge: ClaimJudge | None = None,
    page_llm: PageLLM | None = None,
    llm: LintLLM | None = None,
    fix: bool = True,
    workers: int = 1,
    run_label: str | None = None,
    names_llm=None,
) -> LintReport:
    """Sweep -> (optional targeted LLM) -> act. Per project.

    `fix=False` stops after the sweep and the coverage measurement: a report, no writes. With
    `fix`, the pass is recorded in `runs` under `run_label` (command `lint`), as every build stage
    records its own.
    `workers` = how many model calls run at once when claims and pages are rebuilt (and the source
    lineage and revision sweep those rebuilds include), and the parallel embedding requests of the
    vector fill. `run_label` records the
    fill's embedding tokens (stage `embed`). Lint's claim/page rebuilds record none: under a
    `run` label their rows would overwrite the claims/generate stages' rows for the same entity."""
    store = store or project.open_store()
    profile = project.profile
    findings = sweep(store, profile)
    from ..decode import sections

    titles = sections.scan(store, project.data_dir)
    findings.missing_sections = titles.notes
    if titles.text_missing:
        _log.info("lint: %d deck(s) have no decoded text to read slide titles from", titles.text_missing)
    if llm is not None:
        llm.adjudicate(findings)

    report = LintReport(findings=findings)
    if findings.duplicate_files:
        _log.info("lint: %d file(s) are stored more than once (%d copies); %d of them have copies "
                  "that disagree on date, genre or authority", findings.duplicate_files,
                  findings.duplicate_copies, findings.duplicate_disagree)
    _log.info("lint: swept — %d stale claim entity(s), %d stale page(s), %d broken page(s), "
              "%d claimless page(s), %d stale answer(s), %d dangling link(s)",
              len(findings.stale_claim_entities), len(findings.stale_pages),
              len(findings.broken_pages), len(findings.claimless_pages),
              len(findings.stale_answers), len(findings.dangling))

    # Measured before any acting, so the number describes the store the run was handed rather than
    # the store this run leaves behind. Read-only and non-fatal; see `coverage.py`.
    report.source_coverage = measure_source_coverage(store, _text_root(project, store))
    log_source_coverage(report.source_coverage)
    if not fix:
        return report
    from ..orchestrate.drivers import _begin_pass, _default_run_label

    pass_label = run_label or _default_run_label()
    _begin_pass(store, project, pass_label, "lint")
    claims_stage = ClaimsStage(store, profile, judge=judge, sources_dir=getattr(project, "sources_dir", None))
    generator = PageGenerator(store, profile, llm=page_llm)
    from ..generate.generator import GenerateReport

    gen_report = GenerateReport()

    dangling_before = len(findings.dangling)   # snapshot for the danglers_healed count
    done_entities: set[str] = set()             # entities already recomputed this run (avoid double LLM)

    # Recompute confidence where evidence changed, through the stages' guarded batches
    # (`ClaimsStage.run` / `PageGenerator.generate`), so one entity's failure is a recorded
    # skip, never a lint abort.
    done_entities |= _recompute_claims(claims_stage, findings.stale_claim_entities, report,
                                       workers=workers)

    # Purge claimless pages, stale filed answers and broken filed answers; they are rebuilt on
    # the next ask / generate.
    broken_answers = [p for p in findings.broken_pages
                      if (n := store.get_node(p)) is not None and _entity_id_of_page(n) is None]
    for page_id in (*findings.claimless_pages, *findings.stale_answers, *broken_answers):
        _log.info("lint: purging %s — derived knowledge with nothing behind it", page_id)
        store.delete_node(page_id)
        report.pages_purged += 1

    # Regenerate pages: those flagged stale + those whose claims we just recomputed.
    to_regen = set(findings.stale_claim_entities)
    for page_id in (*findings.stale_pages, *findings.broken_pages):
        page = store.get_node(page_id)
        if page is not None and (eid := _entity_id_of_page(page)):
            to_regen.add(eid)
    # A guarded batch (`_safe_build`).
    generator.generate(sorted(to_regen), report=gen_report, workers=workers)

    # Heal every remaining dangling derived_from edge by its source, whatever the cause (for
    # example an entity re-canonicalized to a new id leaves an orphan `page_<old_id>`):
    #   * src is a page/claim keyed to a live anchor -> regen (rewrites its edges),
    #   * otherwise -> purge the src; `delete_node(src)` also clears edges of an absent src.
    # Post-condition: no danglers remain unless a recompute failed.
    _heal_danglers(store, profile, generator, claims_stage, gen_report, report, done_entities,
                   workers=workers)

    # Page-regen accounting, once, from the cumulative gen_report (both generate() batches share it).
    report.pages_regenerated = gen_report.generated
    report.failed += gen_report.failed

    remaining = dangling_links(store)
    report.danglers_remaining = len(remaining)
    report.danglers_healed = dangling_before - len(remaining)   # actually cleared, not merely seen
    if remaining:
        # Expected when a recompute failed (a later pass reclaims those); with failed == 0 it is
        # an invariant breach.
        level = logging.WARNING if report.failed == 0 else logging.INFO
        _log.log(level, "lint: %d dangling links remain after heal (failed=%d; a later pass reclaims): %s",
                 len(remaining), report.failed, [f"{d.src}->{d.dst}" for d in remaining[:5]])

    # Last, so the pages and claims rebuilt above (already embedded by their producers) are not
    # embedded twice.
    emb = get_embedder()
    if emb is not None:
        report.vectors_filled = fill_vectors(store, emb, workers=workers, run_label=run_label)
    # Documents with no names read (`missing_names`), read with ingest's model.
    if names_llm is not None and findings.missing_names:
        from ..names.fill import fill_names

        filled = fill_names(store, project, names_llm, workers=workers, run_label=run_label)
        report.names_filled = filled.filled
        report.failed += filled.failed
    # Document metadata (`ekg/metadata.py`): no model, decoded text only.
    _fill_metadata(store, project, report)
    # Slide titles (`ekg/decode/sections.py`): no model, decoded text only.
    if titles.notes:
        report.sections_filled = sections.fill(store, titles)
    # What `query` reads of them: the names' lookup keys and the metadata search index.
    if store.missing_inventory_keys():
        _log.info("lint: lookup keys written for %d name(s)", store.fill_inventory_keys())
    if store.stale_doc_fts():
        _log.info("lint: metadata search index rebuilt (%d document(s))", store.rebuild_doc_fts())
    store.finish_run(pass_label)
    return report


def _fill_metadata(store, project, report: LintReport) -> None:
    """Read the metadata of tabular documents whose stamp is stale, or clear it when the profile's
    mapping is empty; say so when the profile names no fields but documents still hold some."""
    from ..decode import artefact
    from ..metadata import fill, orphaned_count, stale_documents

    fields = project.profile.source_metadata_fields
    orphans = orphaned_count(store, fields)
    if orphans:
        _log.warning("lint: %d document(s) hold metadata from a mapping the bound profile lacks; "
                     "left as they are (set `source_metadata_fields` to {} to clear them)", orphans)
    todo = stale_documents(store, fields)
    if todo:
        root = artefact.recorded_text_root(store, project.data_dir)
        report.metadata_filled = fill(store, root, fields, todo)


_FILL_CHUNK = 256  # nodes per embedding job in the fill pass (the embedder batches within it)


def fill_vectors(store: KnowledgeStore, emb: Embedder, *, workers: int = 1,
                 run_label: str | None = None) -> int:
    """Embed every node missing a current vector in `emb`'s space. Embedding runs on `workers`
    threads; every write stays on this thread. A chunk whose embed fails is logged and left for
    the next pass. Returns vectors written."""
    ids = store.missing_vector_ids(emb.model_id)
    if not ids:
        return 0
    _log.info("lint: embedding %d node(s) missing a %s vector (workers=%d)",
              len(ids), emb.model_id, workers)
    chunks = [ids[i:i + _FILL_CHUNK] for i in range(0, len(ids), _FILL_CHUNK)]

    def texts_of(chunk: list[str]) -> list[tuple[str, str]]:
        out = []
        for nid in chunk:
            node = store.get_node(nid)
            if node is not None and (t := node_text(node)):
                out.append((nid, t))
        return out

    def embed(pairs: list[tuple[str, str]]):
        return embed_texts(emb, [t for _i, t in pairs])

    written = done = failed = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        inflight: list = []
        nxt = 0
        while nxt < len(chunks) or inflight:
            while nxt < len(chunks) and len(inflight) < 2 * max(1, workers):
                pairs = texts_of(chunks[nxt])        # store reads stay on this thread
                inflight.append((pairs, pool.submit(embed, pairs)))  # (sqlite is thread-confined)
                nxt += 1
            pairs, fut = inflight.pop(0)
            done += 1
            try:
                vecs, (tokens, calls, ms) = fut.result()
            except Exception as e:  # noqa: BLE001 — one chunk's failure is left for the next pass
                failed += len(pairs)
                _log.warning("lint: %d node(s) not embedded (%s: %s)", len(pairs),
                             type(e).__name__, str(e)[:200])
                continue
            if pairs:
                nv = NodeVectors(model=emb.model_id, dim=emb.dim,
                                 by_node={i: v for (i, _t), v in zip(pairs, vecs, strict=True)},
                                 tokens=tokens, n_calls=calls, duration_api_ms=ms)
                written += store.put_vectors(nv)
                record_embed_usage(store, run_label, "lint_chunk", pairs[0][0], nv)
            store.set_stage_progress("lint", done, len(chunks), "vectors")
            if done % 20 == 0 or done == len(chunks):
                _log.info("lint: vectors %d/%d chunk(s), %d written, %d failed",
                          done, len(chunks), written, failed)
    return written


def _heal_danglers(store, profile, generator, claims_stage, gen_report, report,
                   done_entities: set[str] | None = None, *, workers: int = 1) -> None:
    """Clear every dangling `derived_from` edge by acting on its source node.

    Two passes, so a claim rebuild (which mints new claim ids) is followed by the page rebuild in
    the same run: (1) regenerate claims then page for each recoverable anchor; (2) purge every
    other dangling source (orphans of a re-id, or sources with no live evidence). Idempotent.

    `done_entities` are anchors already recomputed earlier in this run; their claims are not
    recomputed again."""
    done_entities = done_entities or set()
    danglers = dangling_links(store)
    if not danglers:
        return

    regen_entities: set[str] = set()   # anchors whose page/claims we can rebuild (rewrites edges)
    purge_srcs: set[str] = set()       # dangler sources to delete (clears edges WHERE src=?)

    for d in danglers:
        src = store.get_node(d.src)
        if src is None:
            purge_srcs.add(d.src)                       # src already gone -> drop the orphan edge
            continue
        anchor = _anchor_id(src)
        # Live: the node still keys to its current anchor and that anchor has claims, so regen
        # rewrites this node's edges.
        canonical_id = f"page_{anchor}" if src.type == "page" else None
        live = (
            anchor is not None
            and bool(store.get_nodes_for_entity(anchor, tier=Tier.DERIVED.value, type="claim"))
            and (src.type != "page" or src.node_id == canonical_id)
        )
        if live:
            regen_entities.add(anchor)
        else:
            purge_srcs.add(src.node_id)

    # Pass 1: claims first (rewrites claim->note), then the page only for anchors whose claims
    # succeeded (rewrites page->claim to the fresh ids). A failed anchor stays stale and its
    # dangler survives for a later pass.
    to_recompute = regen_entities - done_entities
    recomputed = _recompute_claims(claims_stage, to_recompute, report, workers=workers)
    # Regen pages for the recomputed anchors and any already-done ones whose page still dangles.
    generator.generate(sorted(recomputed | (regen_entities & done_entities)), report=gen_report,
                       workers=workers)

    # Pass 2: purge the rest. delete_node clears edges WHERE src=?.
    for nid in purge_srcs:
        store.delete_node(nid)
        report.pages_purged += 1
    # report.danglers_healed is set in run_lint from before/after counts, so a failed regen is
    # not counted as healed.
