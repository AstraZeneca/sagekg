"""Sharded page generation: one persisted prose page per entity.

For each entity, gather its claims and synthesize a cited prose page stored as a
derived Node, linked by `derived_from` edges (each recording the claim's `version`)
plus the prompt and profile version. Skip-or-regenerate is set-equality, not a file
timestamp: the page is rebuilt only when the set of (claim, version) changed or the
prompt/profile version moved. Each entity has exactly one writer; its page is
regenerated whole and atomically replaced.

Large entities tree-reduce (claims -> sub-summaries -> page) so the page stays
bounded. Pages are always persisted.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Full, Queue
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel

from ..core import (
    DomainProfile,
    Edge,
    EdgeType,
    EntityRef,
    FailureBreaker,
    Node,
    Ordinal,
    Strength,
    Tier,
)
from ..core.models import STATE_SUPERSEDED_BY
from ..core.enums import JournalStatus, ResolutionMethod
from ..embed import embed_nodes, record_embed_usage
from ..core.progress import heartbeat, one_line
from ..llm import (REFUSAL_REASON, ClaudeError, ClaudeOutputOverflow, ClaudePromptTooLong, call_claude,
                   collect_usage, drain_usage, failure_kinds, failure_reason, replay_usage, reset_usage)
from ..prompts_dir import prompts_dir
from ..store import KnowledgeStore

if TYPE_CHECKING:
    from ..query.last_seen import LastSeen

_log = logging.getLogger(__name__)

_PROMPT = (prompts_dir() / "generate" / "page.md").read_text(encoding="utf-8").strip()
# Bump when the page prompt/format changes -> set-equality forces regeneration.
PROMPT_VERSION = "page@3"
MEGA_THRESHOLD = 200  # claims above this tree-reduce
_GEN_POLL_S = 5.0  # worker<->writer queue poll (matches claims)



#: How a page stored from a cut-off CLI reply begins: the CLI's JSON envelope, not page text.
_ENVELOPE_START = '{"type":"result"'


def is_broken_page(page: Node) -> bool:
    """True iff the page body is a CLI reply envelope rather than page text: a reply cut off part
    way and stored as a page. `is_stale` treats such a page as stale, and lint reports it."""
    return (page.body or "").lstrip().startswith(_ENVELOPE_START)

class GenerateReport(BaseModel):
    generated: int = 0
    skipped: int = 0
    failed: int = 0                     # entities whose page build failed
    refused: int = 0                    # of those, the model declined (`model_refusal`)
    failed_ids: list[str] = []          # which entities failed, for a re-run
    aborted: bool = False               # breaker tripped (systemic) -> early completion

    def coverage(self) -> str:
        """One-line stage summary in the same style as ingest's."""
        line = f"generated {self.generated} / skipped {self.skipped} / failed {self.failed}"
        line += failure_kinds(self.failed, self.refused)
        if self.aborted:
            line += " [ABORTED: systemic failure — re-run when healthy]"
        return line


@dataclass
class _PageResult:
    """Output of building one entity's page: everything the writer needs, computed without
    store writes (safe on a worker thread). Mirrors claims' `_EntityResult`."""
    entity_id: str
    page: object = None
    edges: list = field(default_factory=list)
    usage: object = None
    vectors: object = None      # the page's NodeVectors (ekg.embed); None = keyword-only
    skipped: bool = False       # page already fresh -> nothing to write
    existing: object = None     # the fresh page (when skipped)
    error: str | None = None    # build failed for this entity -> skip and record
    reason: str = "llm_error"   # journal reason when error is set: llm_error | internal_error


class PageLLM(Protocol):
    """Synthesize bounded prose from labelled claim pieces (one entity)."""

    def synthesize(self, entity_name: str, pieces: list[str]) -> str: ...


class SimplePageLLM:
    """A deterministic synthesizer (no LLM) producing bounded prose, for tests and offline use."""

    def __init__(self, max_pieces: int = 50) -> None:
        self._max = max_pieces

    def synthesize(self, entity_name: str, pieces: list[str]) -> str:
        # One line per piece, so reducing a level of multi-line sub-summaries stays bounded.
        flat = [" ".join(p.split()) for p in pieces]
        shown = flat[: self._max]
        lines = [f"## {entity_name}", ""]
        lines += [f"- {p}" for p in shown]
        if len(flat) > self._max:
            lines.append(f"- …and {len(flat) - self._max} further points.")
        return "\n".join(lines)


class ClaudePageLLM:
    """The production GENERATE-tier synthesizer via the `claude` CLI."""

    def __init__(self, *, settings: str | None = None) -> None:
        self._settings = settings

    def synthesize(self, entity_name: str, pieces: list[str]) -> str:
        body = "\n".join(f"- {p}" for p in pieces)
        return call_claude(
            f"Entity: {entity_name}\n\nClaims:\n{body}",
            tier="GENERATE",
            system=_PROMPT,
            settings=self._settings,
            cut_off_raises=True,    # a reply cut off at the output limit is split, not used
        )


def _claim_docs(store: KnowledgeStore, claim: Node, sources: dict) -> list:
    """The distinct source documents behind a claim, as `Source`s (cached in `sources`)."""
    out = []
    for doc in store.claim_documents(claim.node_id):
        if doc not in sources:
            sources[doc] = store.get_source(doc)
        out.append(sources[doc] if sources[doc] is not None else doc)
    return out


def _latest(docs: list):
    days = [d.valid_time.start for d in docs if not isinstance(d, str) and d.valid_time is not None
            and d.valid_time.known and d.valid_time.start is not None]
    return max(days) if days else None


def _revision_chains(store: KnowledgeStore) -> dict[str, int]:
    """`doc_id -> chain` for documents linked as revisions of one artifact (`source_lineage`), so
    a statement restated across a record's revisions is counted as one record, not N documents."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for l in store.list_source_lineage():
        a, b = find(l.new_doc_id), find(l.old_doc_id)
        if a != b:
            parent[a] = b
    roots: dict[str, int] = {}
    return {d: roots.setdefault(find(d), len(roots)) for d in parent}


def _evidence(store: KnowledgeStore, claim: Node, sources: dict, chains: dict | None = None) -> str:
    """What stands behind a claim, from the store: its confidence, whether it is contested, what
    it replaced or what replaced it (with dates), and how many sources state it, with their years
    and the latest date. Revisions of one record count as one record. `sources` caches
    `doc_id -> Source` across one page's claims."""
    docs = _claim_docs(store, claim, sources)
    years = sorted({d.valid_time.start.year for d in docs if not isinstance(d, str) and d.valid_time
                    is not None and d.valid_time.known and d.valid_time.start is not None})
    parts = [f"{claim.confidence.value if claim.confidence else '?'} confidence"]
    if claim.contested:
        parts.append("contested")
    for e in store.get_edges(dst=claim.node_id, type=EdgeType.SUPERSEDES):
        newer = store.get_node(e.src)
        if newer is not None:
            when = _latest(_claim_docs(store, newer, sources))
            parts.append(f"superseded by \"{newer.proposition or newer.body}\""
                         + (f" (stated {when.isoformat()})" if when else ""))
            break
    for e in store.get_edges(src=claim.node_id, type=EdgeType.SUPERSEDES):
        older = store.get_node(e.dst)
        if older is not None:
            when = _latest(_claim_docs(store, older, sources))
            parts.append(f"replaced \"{older.proposition or older.body}\""
                         + (f" (stated {when.isoformat()})" if when else ""))
            break
    if docs:
        chains = chains or {}
        # A record's revisions count once, and so do a file's copies (`Source.work_id`).
        units = {("c", chains[d.doc_id]) if (not isinstance(d, str) and d.doc_id in chains)
                 else ("w", d.work_id) if (not isinstance(d, str) and d.work_id)
                 else ("d", getattr(d, "doc_id", d)) for d in docs}
        revised = len(docs) - len(units)
        when = "" if not years else (f", {years[0]}" if years[0] == years[-1] else f", {years[0]}–{years[-1]}")
        latest = _latest(docs)
        parts.append(f"{len(units)} source document{'s' if len(units) > 1 else ''}"
                     + (f" ({len(docs)} counting each revision or copy of one record)" if revised else "")
                     + when + (f", latest {latest.isoformat()}" if latest else ""))
    return "; ".join(parts)


def _current_first(claims: list[Node], store: KnowledgeStore, sources: dict) -> list[Node]:
    """Claims in the order a page should state them: not superseded before superseded, then
    higher confidence, then the more recent sources."""
    rank = {Ordinal.HIGH: 0, Ordinal.MEDIUM: 1, Ordinal.LOW: 2}

    def key(c: Node):
        superseded = 1 if store.get_edges(dst=c.node_id, type=EdgeType.SUPERSEDES) else 0
        latest = _latest(_claim_docs(store, c, sources))
        return (superseded, rank.get(c.confidence, 3), -(latest.toordinal() if latest else 0), c.node_id)

    return sorted(claims, key=key)


def _piece(claim: Node, evidence: str) -> str:
    return f"[{evidence}] {claim.proposition or claim.body}"


def _single_claim_page(claim: Node, evidence: str) -> str:
    """The page of an entity with one claim: the claim and what stands behind it. One sentence
    gives a model nothing to synthesize, only room to add what the claim does not say."""
    return f"{claim.proposition or claim.body}\n\nEvidence: {evidence}."


def _last_seen_section(claims: list[Node], seen: dict[str, LastSeen]) -> str:
    """The claims no current document states, each with the document that last stated it.
    Written by code, so the model never reads them as current."""
    lines = []
    for c in claims:
        if c.node_id in seen:
            lines.append(f"- {seen[c.node_id]}: {c.proposition or c.body}")
    return "## Last seen\n\n" + "\n".join(lines)


def _claim_states(store: KnowledgeStore, claims: list[Node], seen: dict[str, LastSeen]) -> dict[str, str | None]:
    """`claim_id -> state` a page records on its edge to the claim: what superseded it, or where
    it was last seen, or None. A supersession or a declaration changes no claim's version, so
    without this a page would not go stale when one lands."""
    out: dict[str, str | None] = {}
    for c in claims:
        by = sorted(e.src for e in store.get_edges(dst=c.node_id, type=EdgeType.SUPERSEDES))
        out[c.node_id] = (STATE_SUPERSEDED_BY + ",".join(by) if by
                          else seen[c.node_id].marker() if c.node_id in seen else None)
    return out


class _NotAsked(Exception):
    """A call not made because another call of its entity failed first."""


def _tree_calls(n: int, mega: int) -> int:
    """The model calls a page of `n` pieces needs: each level's chunks, then the last call."""
    calls = 0
    while n > mega:
        n = -(-n // mega)
        calls += n
    return calls + 1


#: A page that needs more model calls than this logs where it is (`_PageProgress`).
PROGRESS_MIN_CALLS = 50
#: Shortest gap between two progress lines of one page, and the longest while calls finish.
PROGRESS_MIN_GAP_S = 600
PROGRESS_MAX_GAP_S = 1800


class _PageProgress:
    """Where a big entity's page is, logged as it goes: a line when it starts, then one at each
    new 5% of its calls, no closer than `PROGRESS_MIN_GAP_S` apart and at least every
    `PROGRESS_MAX_GAP_S` while calls finish. Shared by the pool threads of one page; it only logs."""

    def __init__(self, entity: str, total: int) -> None:
        self.entity, self.total, self.enabled = entity, total, total > PROGRESS_MIN_CALLS
        self._lock = threading.Lock()
        self._done, self._last_pct = 0, 0
        self._started = self._last = time.monotonic()
        if self.enabled:
            _log.info("generate: %s — %d calls for its page", entity, total)

    def step(self) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        with self._lock:
            self._done += 1
            pct = (100 * self._done // max(self.total, self._done)) // 5 * 5
            gap = now - self._last
            due = gap >= PROGRESS_MIN_GAP_S and (pct > self._last_pct or gap >= PROGRESS_MAX_GAP_S)
            if due:
                self._last, self._last_pct = now, pct
            done = self._done
        if due:
            _log.info("generate: %s — %d/%d calls, %.1f h", self.entity, done, self.total,
                      (now - self._started) / 3600)


def _shrank(name: str, before: list[str], after: list[str]) -> None:
    """A level of the page's tree must give fewer pieces than it got; when no two pieces fit one
    call, splitting gives back as many as it took and the reduce would never end, so the page
    fails instead."""
    if len(after) >= len(before):
        raise ClaudePromptTooLong(f"generate: {name} — {len(before)} piece(s) gave {len(after)}: "
                                  "no two of them fit one call")


class PageGenerator:
    def __init__(
        self,
        store: KnowledgeStore,
        profile: DomainProfile,
        *,
        llm: PageLLM | None = None,
        mega_threshold: int = MEGA_THRESHOLD,
        run_label: str | None = None,
        force: bool = False,
    ) -> None:
        self._store = store
        self._profile = profile
        self._llm = llm or SimplePageLLM()
        self._mega = mega_threshold
        self._run_label = run_label
        self._force = force  # write every requested page, fresh or not (named entities)
        self._chains: dict[str, int] | None = None  # revision chains, read once (`_revision_chains`)
        # The stage's model slots, shared by every entity (`generate` sizes them to `workers`), and
        # the pool a big entity's calls of one level run on; none at one worker.
        self._slots = threading.BoundedSemaphore(1)
        self._pool: ThreadPoolExecutor | None = None
        self._replaced: dict | None = None  # declared replacements, read once (`_declared`)

    def _declared(self, store: KnowledgeStore) -> dict:
        """The declared replacements (`last_seen.declared_replacements`), read once per generator."""
        from ..query.last_seen import declared_replacements  # ekg.query imports orchestrate, which imports this module

        if self._replaced is None:
            self._replaced = declared_replacements(store)
        return self._replaced

    def _seen_and_states(self, claims: list[Node], store: KnowledgeStore) -> tuple[dict, dict[str, str | None]]:
        """The entity's last-seen claims and each claim's state (`_claim_states`)."""
        from ..query.last_seen import last_seen  # ekg.query imports orchestrate, which imports this module

        seen = last_seen(store, claims, replaced=self._declared(store))
        return seen, _claim_states(store, claims, seen)

    # ---- skip-or-regenerate (set-equality, not a file) ----
    def _stale(self, page: Node, claims: list[Node], states: dict[str, str | None], store: KnowledgeStore) -> bool:
        if is_broken_page(page):
            return True
        if page.prompt_version != PROMPT_VERSION or page.profile_version != self._profile.version:
            return True
        recorded = {
            e.dst: (e.consumed_version, e.provenance)
            for e in store.get_edges(src=page.node_id, type=EdgeType.DERIVED_FROM)
        }
        return recorded != {c.node_id: (c.version, states[c.node_id]) for c in claims}

    def is_stale(self, entity_id: str, page: Node, store: KnowledgeStore | None = None) -> bool:
        """The page is stale when its prompt or profile moved, or the set of (claim, version,
        state) it was built from differs from the entity's now (`_claim_states`)."""
        s = store or self._store
        if page.prompt_version != PROMPT_VERSION or page.profile_version != self._profile.version:
            return True
        claims = s.get_nodes_for_entity(entity_id, tier=Tier.DERIVED.value, type="claim")
        return self._stale(page, claims, self._seen_and_states(claims, s)[1], s)

    # ---- generation ----
    def generate_for_entity(self, entity_id: str, report: GenerateReport | None = None) -> Node | None:
        """Serial path: build (compute) then apply (write) for one entity. Same split as the
        parallel path, so both produce identical store state."""
        report = report or GenerateReport()
        built = self._safe_build(entity_id)
        self._apply_built(built, report)
        return None if built is None or built.skipped or built.error else built.page

    def _safe_build(self, entity_id: str, store: KnowledgeStore | None = None) -> "_PageResult | None":
        """`_build_page` wrapped so a build failure for one entity becomes a recorded skip, not
        a stage abort. The previous page (if any) is left in place, the entity stays stale, and
        the next run rebuilds it.

        Failures are tagged by reason:
        - ClaudeError (LLM failure after `call_claude`'s own retries) -> `llm_error`, or `model_refusal` when the model declined.
        - any other Exception (a code bug) -> `internal_error`; a run of them trips the
          FailureBreaker.
        Only a BaseException (KeyboardInterrupt, MemoryError, SystemExit) propagates."""
        try:
            return self._build_page(entity_id, store)
        except ClaudeError as exc:
            return _PageResult(entity_id=entity_id, error=str(exc), reason=failure_reason(exc))
        except Exception as exc:  # noqa: BLE001 — recorded skip, not a stage abort
            return _PageResult(entity_id=entity_id, error=str(exc), reason="internal_error")

    def _build_page(self, entity_id: str, store: KnowledgeStore | None = None) -> "_PageResult | None":
        """Pure compute (reads and LLM synthesis, no store writes), safe on a worker thread.
        `store` lets a worker pass its own read connection. Returns None when the entity has no
        claims; a fresh page returns a skip result."""
        s = store or self._store
        page_id = f"page_{entity_id}"
        existing = s.get_node(page_id)
        claims = s.get_nodes_for_entity(entity_id, tier=Tier.DERIVED.value, type="claim")
        seen, states = self._seen_and_states(claims, s)  # once per page: the freshness check and the build
        if existing is not None and not self._force and not self._stale(existing, claims, states, s):
            return _PageResult(entity_id=entity_id, skipped=True, existing=existing)
        if not claims:
            return None

        entity = s.get_entity(entity_id)
        name = entity.canonical_name if entity else entity_id
        sources: dict = {}
        if self._chains is None:
            self._chains = _revision_chains(s)
        claims = _current_first(claims, s, sources)
        current = [c for c in claims if c.node_id not in seen]
        evidence = [_evidence(s, c, sources, self._chains) for c in current]
        reset_usage()  # thread-local: brackets this page's synthesis on its worker thread
        if not current:
            body = ""
        elif len(current) == 1:
            body = _single_claim_page(current[0], evidence[0])
        else:
            body = self._synthesize(name, [_piece(c, ev) for c, ev in zip(current, evidence)], entity_id)
        usage = collect_usage()
        if seen:
            body = (body + "\n\n" if body else "") + _last_seen_section(claims, seen)
        lead = (current or claims)[0]
        summary = lead.proposition or lead.body
        if not current:  # every claim is last seen: the summary must not read as current
            summary = f"{seen[lead.node_id]}: {summary}"
        page = Node(
            node_id=page_id, tier=Tier.DERIVED, type="page", title=name,
            summary=summary[:200],
            keywords=sorted({k for c in claims for k in c.keywords}),
            body=body,
            entity_refs=[EntityRef(surface=name, entity_type=entity.type if entity else "",
                                   entity_id=entity_id, resolution=ResolutionMethod.ALIAS)],
            prompt_version=PROMPT_VERSION, profile_version=self._profile.version,
            updated_at=datetime.now(timezone.utc),
        )
        edges = [Edge(type=EdgeType.DERIVED_FROM, src=page_id, dst=c.node_id, strength=Strength.MEDIUM,
                      consumed_version=c.version, provenance=states[c.node_id]) for c in claims]
        return _PageResult(entity_id=entity_id, page=page, edges=edges, usage=usage,
                           vectors=embed_nodes([page]))

    def _apply_page(self, store: KnowledgeStore, res: "_PageResult", report: GenerateReport) -> None:
        """Writer-side persist for one page; the only mutating path. Idempotent whole replace
        (delete then add), so re-entry is safe and serial and parallel runs give identical state."""
        store.delete_node(res.page.node_id)  # atomic whole replace
        store.add_nodes([res.page], vectors=res.vectors)
        store.add_edges(res.edges)
        # Clear any quarantined generate row from a prior failed attempt, so a now-succeeding
        # entity is no longer counted as failed.
        store.delete_journal(res.entity_id, "generate")
        if self._run_label and res.usage is not None and getattr(res.usage, "n_calls", 0):
            store.record_llm_usage(self._run_label, "generate", "page", res.page.node_id, res.usage)
        record_embed_usage(store, self._run_label, "page", res.page.node_id, res.vectors)
        report.generated += 1

    def _synthesize(self, name: str, pieces: list[str], entity_id: str = "") -> str:
        """Tree-reduce level by level until the input fits one call, so the final synthesis is
        bounded for any number of claims. A level's calls are asked at once when the stage has
        more than one model slot; the next level gets their summaries in chunk order, as when they
        were asked one after another."""
        progress = _PageProgress(entity_id or name, _tree_calls(len(pieces), self._mega))
        while len(pieces) > self._mega:
            nxt = self._ask_level(name, [pieces[i: i + self._mega]
                                         for i in range(0, len(pieces), self._mega)], progress)
            _shrank(name, pieces, nxt)
            pieces = nxt
        parts = self._ask(name, pieces)
        progress.step()
        # A last level split (`_ask`) is merged again, split again if it must, until one piece.
        while len(parts) > 1:
            nxt = self._ask(name, parts)
            _shrank(name, parts, nxt)
            parts = nxt
        return parts[0]

    def _call(self, name: str, pieces: list[str], failed: threading.Event | None = None) -> str:
        """One model call, holding one of the stage's slots. A call whose entity already failed
        (`failed`, checked once the slot is held) is not made."""
        with self._slots:
            if failed is not None and failed.is_set():
                raise _NotAsked()
            return self._llm.synthesize(name, pieces)

    def _ask(self, name: str, pieces: list[str], failed: threading.Event | None = None) -> list[str]:
        """The summary of `pieces`, as one piece; a reply past the output limit, or a prompt past
        the input limit, is asked again as its two halves (outside the slot), giving two pieces.
        A single piece that still does not fit raises."""
        try:
            return [self._call(name, pieces, failed)]
        except (ClaudeOutputOverflow, ClaudePromptTooLong):
            if len(pieces) < 2:
                raise
        _log.warning("generate: %s — a summary of %d piece(s) did not fit one call; asking the two "
                     "halves", name, len(pieces))
        mid = len(pieces) // 2
        return self._ask(name, pieces[:mid], failed) + self._ask(name, pieces[mid:], failed)

    def _ask_level(self, name: str, chunks: list[list[str]], progress: "_PageProgress") -> list[str]:
        """Every chunk's summary pieces, in chunk order. With a pool, the chunks are asked at once;
        each call's usage is replayed onto this thread in chunk order, and the first failing
        chunk's error is raised, as when they were asked one after another."""
        if self._pool is None or len(chunks) <= 1:
            out: list[str] = []
            for c in chunks:
                out += self._ask(name, c)
                progress.step()
            return out
        failed = threading.Event()

        def one(chunk: list[str]):
            reset_usage()
            try:
                parts = self._ask(name, chunk, failed)
                progress.step()
                return parts, drain_usage(), None
            except BaseException as exc:  # noqa: BLE001 — re-raised below, in chunk order
                failed.set()
                return None, drain_usage(), exc

        futures = [self._pool.submit(one, c) for c in chunks]
        out, first = [], None
        try:
            for f in futures:
                parts, usage, exc = f.result()
                replay_usage(usage)
                if exc is not None:
                    if first is None and not isinstance(exc, _NotAsked):
                        first = exc
                    continue
                out += parts
        finally:
            for f in futures:
                f.cancel()
        if first is not None:
            raise first
        return out

    def generate(
        self, entity_ids: list[str], *, report: GenerateReport | None = None, workers: int = 1
    ) -> GenerateReport:
        report = report or GenerateReport()
        _log.info("generate: %d entity page(s) to consider, %d worker(s)", len(entity_ids), workers)
        self._total = len(entity_ids)
        width = max(1, workers)
        self._slots = threading.BoundedSemaphore(width)
        self._pool = ThreadPoolExecutor(max_workers=width, thread_name_prefix="ekg-page-call") if width > 1 else None
        try:
            return self._generate(entity_ids, report, workers)
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
            self._slots = threading.BoundedSemaphore(1)

    def _generate(self, entity_ids: list[str], report: GenerateReport, workers: int) -> GenerateReport:
        if workers <= 1 or len(entity_ids) <= 1:
            breaker = FailureBreaker()
            for eid in entity_ids:
                self._apply_built(self._safe_build(eid), report, breaker)
                if breaker.tripped:  # systemic failure -> early-complete
                    report.aborted = True
                    break
            return report
        return self._generate_parallel(entity_ids, workers, report)

    def _generate_parallel(self, entity_ids: list[str], workers: int, report: GenerateReport) -> GenerateReport:
        """N compute workers synthesize pages (pure, own read connection); one writer persists
        them. Same worker/writer/abort topology as the parallel claims stage. Each page depends
        only on its own entity's claims, so the result is order-independent and identical to the
        serial path."""
        from ..store import SqliteStore  # only the sqlite backend is reopenable by path

        n = min(workers, max(1, len(entity_ids)))
        work: Queue = Queue()
        for eid in entity_ids:
            work.put(eid)
        result_q: Queue = Queue(maxsize=max(n * 4, 8))
        abort = threading.Event()
        failure: list[BaseException] = []

        def _worker() -> None:
            ws = SqliteStore(self._store.path)  # own read connection (thread-confined)
            try:
                while not abort.is_set():
                    try:
                        eid = work.get_nowait()
                    except Empty:
                        return
                    try:
                        # _safe_build turns any per-entity failure into an error result, so only
                        # a BaseException (interrupt, OOM, exit) reaches here; it stops the run.
                        res = self._safe_build(eid, ws)  # None => entity has no claims
                    except BaseException as exc:  # noqa: BLE001 — interrupt/OOM only: surface to writer
                        failure.append(exc)
                        abort.set()
                        return
                    while not abort.is_set():
                        try:
                            result_q.put(res, timeout=_GEN_POLL_S)
                            break
                        except Full:
                            continue
            finally:
                ws.close()

        workers_list = [threading.Thread(target=_worker, name=f"ekg-generate-{i}") for i in range(n)]
        for w in workers_list:
            w.start()

        breaker = FailureBreaker()
        collected = 0
        total = len(entity_ids)
        try:
            while collected < total:
                try:
                    res = result_q.get(timeout=_GEN_POLL_S)
                except Empty:
                    if failure or not any(w.is_alive() for w in workers_list):
                        break
                    continue
                self._apply_built(res, report, breaker)
                collected += 1
                if breaker.tripped:  # systemic failure -> stop feeding, early-complete
                    report.aborted = True
                    abort.set()
                    break
        except BaseException:
            # A stop or a write error: tell the workers, and empty the queue so one parked on a
            # full queue wakes now; they finish their current page and exit.
            abort.set()
            while True:
                try:
                    result_q.get_nowait()
                except Empty:
                    break
            raise

        abort.set()
        for w in workers_list:
            w.join()
        if not report.aborted:  # drain any results already computed (don't drop work)
            while True:
                try:
                    self._apply_built(result_q.get_nowait(), report, breaker)
                    collected += 1
                except Empty:
                    break
        if failure:
            raise failure[0]
        return report

    def _apply_built(
        self, res: "_PageResult | None", report: GenerateReport, breaker: FailureBreaker | None = None
    ) -> None:
        """Writer-side handling of one build result: no claims, failure, skip, or persist.
        A failed build records a quarantined `generate` journal row and counts toward the report
        and the breaker; a success resets the breaker's consecutive-failure run."""
        if res is None:  # entity had no claims — nothing to page
            return
        if res.error is not None:
            report.failed += 1
            report.refused += res.reason == REFUSAL_REASON
            report.failed_ids.append(res.entity_id)
            _log.warning("generate: %s SKIPPED (%s) — its previous page is left in place: %s",
                         res.entity_id, res.reason, one_line(res.error))
            self._store.set_journal(res.entity_id, "generate", JournalStatus.QUARANTINED,
                                    reason=res.reason, error=res.error)
            if breaker is not None:
                breaker.record_failure()
            return
        if breaker is not None:
            breaker.record_success()
        if res.skipped:
            report.skipped += 1
            _log.debug("generate: %s unchanged — page kept", res.entity_id)
            return
        self._apply_page(self._store, res, report)
        _log.debug("generate: %s — page written (%d claim edge(s))", res.entity_id, len(res.edges))
        heartbeat(_log, "generate", "pages", report.generated + report.skipped + report.failed,
                  getattr(self, "_total", 0), report.coverage())
