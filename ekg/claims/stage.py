"""The CLAIMS stage: claim resolution, epistemic edges and ordinal confidence.

For each anchor entity, gather its primary notes, cluster them by note-type, and
let the `ClaimJudge` partition each cluster into agreeing prose claims and flag
contradictions. The stage then, deterministically:

  * writes `supports` (note -> claim) and `derived_from` (claim -> note, recording
    the note's `version`) edges;
  * writes `contradicts` (claim <-> claim) edges and sets `contested`;
  * derives `supersedes` from valid time and authority: a newer, at-least-as
    authoritative claim supersedes an older contradicting one;
  * computes each claim's ordinal `confidence` via the profile's heuristic.

Sharded by anchor entity and idempotent: re-entry deletes the entity's prior
claims first. Incremental: the orchestrator calls it only for entities whose
evidence changed. After all shards, a revision sweep orders claims across shards
using source lineage.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from datetime import datetime, timezone
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Full, Queue

import numpy as np
from pydantic import BaseModel

from ..core import (
    ConfidenceInputs,
    DomainProfile,
    Edge,
    EdgeType,
    EntityRef,
    FailureBreaker,
    Node,
    Ordinal,
    Source,
    SourceLineage,
    Strength,
    TemporalValue,
    Tier,
    identifier_tokens,
)
from ..core.enums import ORDINAL_RANK, JournalStatus, ResolutionMethod
from ..embed import embed_nodes, record_embed_usage
from ..core.progress import heartbeat, one_line
from ..llm import (REFUSAL_REASON, ClaudeError, ClaudeOutputOverflow, collect_usage, drain_usage,
                   failure_kinds, failure_reason, is_transient, replay_usage, reset_usage, stopping)
from ..store import KnowledgeStore
from .judge import (
    DIFFERENT_ASPECT,
    REPLACES,
    SAME,
    ClaimSpec,
    ClaimJudge,
    ClusterJudgment,
    NumericClaimJudge,
    RevisionPair,
    numeric_revision_verdicts,
    revision_batches,
)
from .subject import names_only_its_kind, record_shaped, resolve_document_subjects

_log = logging.getLogger(__name__)

#: Worker<->writer queue poll interval in seconds (as ingest's _RESULT_POLL_S in drivers.py).
_CLAIMS_POLL_S = 5.0

#: Most notes (or claims) one judge call is given (`EKG_CLAIMS_CHUNK_NOTES`). A reply lists every
#: claim with the ids it rests on, so a long input outruns what one reply holds and the notes at
#: its end go uncited: they reach no claim and no page.
CHUNK_NOTES = 50
#: Above this many notes the vector walk's similarity matrix grows too large; text order is used.
_MAX_VECTOR_WALK = 4000
#: The opening of the `basis` on every edge the revision pass writes.
REVISION_BASIS = "the later revision of this document replaced the earlier statement"
#: A revision replaces one value. A document that states one note type about more than
#: `LISTED_ENTITIES` entities of one type, or more than `LISTED_STATEMENTS` times about one entity,
#: is listing (sites, events, criteria): its members are not paired as revisions of each other.
LISTED_ENTITIES = 2
LISTED_STATEMENTS = 10



def _discard(q: Queue) -> None:
    """Empty `q` without blocking."""
    while True:
        try:
            q.get_nowait()
        except Empty:
            return


def _one_unit(store: KnowledgeStore):
    """`store.transaction()`, or nothing when the store already has one open (it is not
    re-entrant)."""
    import contextlib

    if getattr(store, "_in_txn", False) or not hasattr(store, "transaction"):
        return contextlib.nullcontext()
    return store.transaction()

class ClaimsReport(BaseModel):
    entities_processed: int = 0
    claims_built: int = 0
    contradicts_edges: int = 0
    supersedes_edges: int = 0
    failed: int = 0                     # entities whose claim build raised an error
    refused: int = 0                    # of those, the model declined (`model_refusal`)
    failed_ids: list[str] = []          # which entities failed
    aborted: bool = False               # breaker tripped (systemic) -> early completion
    ids_repaired: int = 0               # cited ids the judge shortened, matched to the full id
    ids_dropped: int = 0                # cited ids that matched no input, or several
    unsupported_dropped: int = 0        # claims not stored: none of their cited ids matched
    #: entities built with some judge calls that still failed after their retries
    #: (`_ChunkFallback`); their claims are written and they stay stale, so the next run rebuilds them
    degraded: int = 0
    degraded_ids: list[str] = []

    def coverage(self) -> str:
        """One-line stage summary, in the same style as ingest's."""
        line = (f"entities {self.entities_processed} / claims {self.claims_built} / "
                f"failed {self.failed}")
        line += failure_kinds(self.failed, self.refused)
        if self.degraded:
            line += f" / degraded {self.degraded} (rebuilt next run)"
        if self.aborted:
            line += " [ABORTED: systemic failure — re-run when healthy]"
        return line


@dataclass
class _EntityResult:
    """The output of building one entity's claims: everything the writer needs to
    persist, computed with no store writes, so it is safe to produce on a worker
    thread (as ingest's `_DocResult` in drivers.py). `usage` is this entity's summed LLM
    usage, recorded as one row by the writer."""
    entity_id: str
    claim_nodes: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    contradicts_edges: int = 0
    supersedes_edges: int = 0
    usage: object = None
    consumed: set = field(default_factory=set)  # (note_id, version) fed to the judge
    #: Every claim pair already ruled to contradict, as an unordered pair of node ids. Several passes
    #: can reach the same pair; ruling twice would write a duplicate edge and count the disagreement
    #: twice against the claim's confidence.
    adjudicated: set = field(default_factory=set)
    vectors: object = None      # the claims' NodeVectors (ekg.embed); None = keyword-only
    error: str | None = None    # build failed for this entity -> skip and record
    reason: str = "llm_error"   # journal reason when error is set: llm_error | internal_error
    ids_repaired: int = 0       # see ClaimsReport
    ids_dropped: int = 0
    unsupported_dropped: int = 0
    degraded: str | None = None  # the judge calls that fell back (`_ChunkFallback.summary`)
    #: revision verdicts reached in this build, kept by the writer: (key, verdict, why, judge)
    revision_verdicts: list = field(default_factory=list)


@dataclass
class _ClaimState:
    """One built claim plus the adjudication state that decides its confidence.

    Held per entity, not per cluster, because a claim can be contradicted inside its own
    note-type cluster, by a claim of a different note-type (`_adjudicate_across_types`), and by a
    claim from a later revision of its source document (`_adjudicate_across_revisions`).
    Confidence is scored after all passes."""
    node: Node
    note_type: str
    agg: dict  # {authorities, valid_time, support}: inputs to supersedence and confidence
    live_contradictions: int = 0
    superseded: bool = False
    doc_ids: frozenset[str] = frozenset()  # source documents of its supporting notes


#: An entity whose passes make more judge calls than this logs where it is (`_EntityProgress`).
PROGRESS_MIN_CALLS = 50
#: Shortest gap between two progress lines of one entity, and the longest gap between two lines
#: while a pass is still running.
PROGRESS_MIN_GAP_S = 600
PROGRESS_MAX_GAP_S = 1800


#: Judge calls of one entity that may fall back before the entity is skipped instead: at least
#: this many, or `FALLBACK_SHARE` of its first-round chunks.
FALLBACK_MIN = 3
FALLBACK_SHARE = 0.01


class _ChunkFallback:
    """Judge calls of one entity that failed after `call_claude`'s retries and were let go, so
    one failed call does not throw away hours of the entity's other calls.

    A call may fall back only on a transient error (`llm.is_transient`: never a refusal, an
    overflow, or a stop), only after one of the entity's calls has succeeded (a gateway down from
    the start skips the entity, as any failed call does), and at most `cap` times; past that the
    error is raised and the entity is skipped. A fallen-back cluster chunk leaves its notes uncited, so
    the cluster asks them again (`_judge_cluster`); if they are all cited then, nothing was lost.
    Otherwise, as for a cross-type chunk (no contradictions found) or a revision batch (no pair
    ruled on), the entity is written with no consumed-input record, so it stays stale and the
    next run, or lint, rebuilds it. Shared by the entity's pool threads."""

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self._lock = threading.Lock()
        self._ok = 0
        self._used = 0                         # every call let go, for the cap
        self._lost: dict[str, int] = {}        # those whose answer stayed lost, by pass
        self._pending: list[frozenset[str]] = []  # cluster chunks' notes, until `settle`

    def succeeded(self) -> None:
        with self._lock:
            self._ok += 1

    def let_go(self, exc: ClaudeError, what: str, note_ids=None) -> bool:
        """True when this failed call may fall back (and is counted); False to raise it.
        `note_ids` are a cluster chunk's notes: that call is lost only if the cluster's second
        round does not cite them all (`settle`)."""
        if stopping() or not is_transient(exc):
            return False
        with self._lock:
            if self._ok == 0 or self._used >= self.cap:
                return False
            self._used += 1
            if note_ids is not None:
                self._pending.append(frozenset(note_ids))
            else:
                self._lost[what] = self._lost.get(what, 0) + 1
        _log.warning("claims: a %s call failed after its retries and fell back: %s", what,
                     one_line(str(exc))[:200])
        return True

    def settle(self, cited: set[str]) -> None:
        """End of a cluster: a fallen-back chunk whose notes the second round all cited lost
        nothing; any other is lost."""
        with self._lock:
            lost = sum(1 for ids in self._pending if not ids <= cited)
            self._pending = []
            if lost:
                self._lost["clusters"] = self._lost.get("clusters", 0) + lost

    @property
    def summary(self) -> str | None:
        """The calls whose answer stayed lost, or None: the entity is then built as usual."""
        with self._lock:
            if not self._lost:
                return None
            return ", ".join(f"{k} {v}" for k, v in self._lost.items()) + " call(s) fell back"


class _EntityProgress:
    """Where a big entity's build is, logged as it goes, so a run on a few huge entities is not
    silent for hours. Shared by the pool threads of one entity's calls; it only logs.

    A line when each pass starts, then one at each new 5% of the pass's chunks, no closer than
    `PROGRESS_MIN_GAP_S` apart, and at least every `PROGRESS_MAX_GAP_S` while chunks finish."""

    def __init__(self, entity_id: str, enabled: bool) -> None:
        self.entity_id = entity_id
        self.enabled = enabled
        self._lock = threading.Lock()
        self._pass = ""
        self._total = 0
        self._done = 0
        self._started = time.monotonic()
        self._last = 0.0
        self._last_pct = 0
        #: The entity's `_ChunkFallback`, carried with its progress to every pass; None = none.
        self.fallback: _ChunkFallback | None = None

    def start(self, name: str, total: int, what: str = "chunks") -> None:
        with self._lock:
            self._pass, self._total, self._done, self._what = name, total, 0, what
            self._last, self._last_pct = time.monotonic(), 0
        if self.enabled:
            _log.info("claims: %s — %s: %d %s", self.entity_id, name, total, what)

    def add(self, n: int) -> None:
        """More chunks joined the pass (a cluster's second round)."""
        with self._lock:
            self._total += n

    def step(self) -> None:
        """One chunk of the pass is done."""
        if not self.enabled:
            return
        now = time.monotonic()
        with self._lock:
            self._done += 1
            done, total = self._done, max(self._total, self._done)
            pct = (100 * done // total) // 5 * 5
            gap = now - self._last
            due = gap >= PROGRESS_MIN_GAP_S and (pct > self._last_pct or gap >= PROGRESS_MAX_GAP_S)
            if due:
                self._last, self._last_pct = now, pct
        if due:
            _log.info("claims: %s — %s %d/%d %s, %.1f h", self.entity_id, self._pass, done,
                      total, self._what, (now - self._started) / 3600)


def _chunk_size() -> int:
    """`EKG_CLAIMS_CHUNK_NOTES`, else `CHUNK_NOTES`; at least 2."""
    try:
        return max(2, int(os.environ.get("EKG_CLAIMS_CHUNK_NOTES") or CHUNK_NOTES))
    except ValueError:
        return CHUNK_NOTES


def _chunks(items: list, size: int) -> list[list]:
    """`items` cut, in order, into the fewest runs of at most `size`, of near-equal length."""
    if len(items) <= size:
        return [items]
    k = -(-len(items) // size)
    q, r = divmod(len(items), k)
    out, i = [], 0
    for c in range(k):
        n = q + (1 if c < r else 0)
        out.append(items[i:i + n])
        i += n
    return out


def _merge_judgments(parts: list[ClusterJudgment]) -> ClusterJudgment:
    """Judgments of consecutive parts of one note list as one: claims in order, each part's
    contradiction indices re-based onto the combined list, an out-of-range index dropped. A
    contradiction between two parts is not found."""
    claims, contradictions = [], []
    for part in parts:
        base, n = len(claims), len(part.claims)
        claims.extend(part.claims)
        contradictions.extend((base + i, base + j) for i, j in part.contradictions
                              if 0 <= i < n and 0 <= j < n)
    return ClusterJudgment(claims=claims, contradictions=contradictions)


def _text_key(node: Node) -> tuple[str, str]:
    return re.sub(r"\W+", " ", (node.proposition or node.body).lower()).strip(), node.node_id


def _similarity_order(nodes: list[Node], store: KnowledgeStore) -> list[Node]:
    """`nodes` ordered so that statements of one proposition sit next to each other, which keeps
    them in one chunk: a nearest-neighbour walk over their vectors, starting from the first in text
    order. Text order when a node has no vector, the vectors span two spaces, or there are more than
    `_MAX_VECTOR_WALK` nodes."""
    base = sorted(nodes, key=_text_key)
    if len(base) > _MAX_VECTOR_WALK:
        return base
    vecs = store.get_vectors([n.node_id for n in base])
    if len(vecs) != len(base) or len({model for model, _ in vecs.values()}) != 1:
        return base
    v = np.stack([vecs[n.node_id][1] for n in base]).astype(np.float32)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    sim = v @ v.T
    seen = np.zeros(len(base), dtype=bool)
    cur, order = 0, [0]
    seen[0] = True
    for _ in range(len(base) - 1):
        row = np.where(seen, -np.inf, sim[cur])
        cur = int(np.argmax(row))
        seen[cur] = True
        order.append(cur)
    return [base[i] for i in order]


def _match_ids(cited: list, known) -> tuple[list[str], int, int]:
    """The ids a judge cited, mapped onto the ids it was given (`known`), in order and without
    repeats. Returns (ids, repaired, dropped).

    A model sometimes cites an id shortened (`n15` for `d_<hash>:n15`). An id that is
    not exact matches the one known id that ends with it right after a non-alphanumeric
    separator; an id that matches none, or several, is dropped."""
    out: list[str] = []
    repaired = dropped = 0
    for raw in cited:
        rid = str(raw).strip()
        hit = rid if rid in known else None
        if hit is None and rid:
            ends = [k for k in known
                    if len(k) > len(rid) and k.endswith(rid) and not k[-len(rid) - 1].isalnum()]
            if len(ends) == 1:
                hit, repaired = ends[0], repaired + 1
        if hit is None:
            dropped += 1
        elif hit not in out:
            out.append(hit)
    return out, repaired, dropped


_VALUE = re.compile(r"\d+(?:\.\d+)?")


def _figures(text: str) -> list[str]:
    """The numbers a statement states, leaving out the digits of identifiers ("VOL-301")."""
    words = [w for w in re.findall(r"[\w.-]+", text) if not identifier_tokens(w)]
    return sorted(_VALUE.findall(" ".join(words)))


#: Content-word overlap (Jaccard) at which two statements with the same figures are a
#: restatement (see `_same_values`).
_RESTATED_WORDS = 0.8


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 3}


def _same_values(a: str, b: str) -> bool:
    """Whether a later statement restates an earlier one unchanged: the same figures and dates
    (numbers outside identifiers, both non-empty) in nearly the same words (content-word overlap
    at least `_RESTATED_WORDS`). Equal figures alone are not enough, since the value that changed
    may be a word ("weekly" for "daily")."""
    va, vb = _figures(a), _figures(b)
    if not va or va != vb:
        return False
    return _restated_words(_content_words(a), _content_words(b))


def _restated_words(wa: set[str], wb: set[str]) -> bool:
    """`_same_values`'s word test, for two statements already known to share their figures."""
    return bool(wa | wb) and len(wa & wb) / len(wa | wb) >= _RESTATED_WORDS


def _different_subjects(a: str, b: str) -> bool:
    """Whether two statements name disjoint identifiers (each names one the other does not), so
    they are about different things of a kind (two compounds, two cohorts) and one cannot replace
    the other."""
    ia, ib = identifier_tokens(a), identifier_tokens(b)
    return bool(ia - ib) and bool(ib - ia) and not (ia & ib)


def _merge_restated(judgment: ClusterJudgment) -> ClusterJudgment:
    """Merge claims that restate one another (`_same_values`): their support is pooled under the
    first, and contradictions are re-pointed, dropping any between merged claims."""
    claims = list(judgment.claims)
    into = list(range(len(claims)))
    # `_same_values` needs equal, non-empty figures, so a claim is compared only with the earlier
    # unmerged claims of its figures; each bucket lists them in claim order, so the first match is
    # the one an all-pairs scan finds.
    canon: dict[tuple[str, ...], list[tuple[int, set[str]]]] = {}
    for j, c in enumerate(claims):
        figures = tuple(_figures(c.proposition))
        if not figures:
            continue
        words = _content_words(c.proposition)
        bucket = canon.setdefault(figures, [])
        for i, earlier in bucket:
            if _restated_words(earlier, words):
                into[j] = i
                break
        else:
            bucket.append((j, words))
    if all(into[k] == k for k in range(len(claims))):
        return judgment
    support: dict[int, list[str]] = {}
    seen: dict[int, set[str]] = {}
    for k, c in enumerate(claims):
        dst, have = support.setdefault(into[k], []), seen.setdefault(into[k], set())
        for x in c.support_note_ids:
            if x not in have:
                have.add(x)
                dst.append(x)
    keep = sorted(support)
    pos = {old: new for new, old in enumerate(keep)}
    merged = [ClaimSpec(proposition=claims[k].proposition, support_note_ids=support[k]) for k in keep]
    pairs = set()
    for i, j in judgment.contradictions:
        if not (0 <= i < len(claims) and 0 <= j < len(claims)):
            continue
        a, b = pos[into[i]], pos[into[j]]
        if a != b:
            pairs.add((min(a, b), max(a, b)))
    return ClusterJudgment(claims=merged, contradictions=sorted(pairs))


def _carries_record_id(ref: EntityRef) -> bool:
    """Whether a mention's surface or its entity's id carries a record-shaped identifier (the
    mark of a record entity, `claims.subject.record_shaped`), as opposed to a name minted from a
    title, a sponsor or a back-reference."""
    words = re.findall(r"[\w-]+", f"{ref.surface or ''} {ref.entity_id or ''}")
    return any(record_shaped(w) for w in words)


def _subject_of(note: Node, subjects: dict | None) -> tuple[str, str, str] | None:
    doc_id = note.source_provenance.doc_id if note.source_provenance else None
    return (subjects or {}).get(doc_id) if doc_id else None


def _stands_for_subject(ref: EntityRef, subject: tuple[str, str, str]) -> bool:
    """Whether a first mention of the subject's own type, in a document whose subject is named by
    its identifier, is a stand-in for that subject rather than another thing of its kind: an entity
    minted from an alias that carries no record identifier ("the study", the record's title, a
    sponsor-named variant). A mention resolved to a vocabulary, or carrying an identifier of its
    own, is another entity and keeps its anchor."""
    entity_id, _name, entity_type = subject
    return (ref.entity_type == entity_type and ref.entity_id != entity_id
            and ref.resolution in (None, ResolutionMethod.ALIAS) and not _carries_record_id(ref))


def _anchor(note: Node, subjects: dict | None = None) -> EntityRef | None:
    """The entity a note's claims are built under: its first resolved mention, unless that mention
    only names its own kind ("the trial"), stands for the document's subject
    (`_stands_for_subject`), or the note names nothing, in which case its document's subject
    (`claims.subject`), when the document has one. Failing both, the first resolved mention that
    is a name, else the first resolved mention."""
    resolved = [r for r in note.entity_refs if r.entity_id is not None]
    subject = _subject_of(note, subjects)
    if resolved and not names_only_its_kind(resolved[0].surface, resolved[0].entity_type) \
            and not (subject is not None and _stands_for_subject(resolved[0], subject)):
        return resolved[0]
    if subject is not None:
        entity_id, name, entity_type = subject
        return EntityRef(surface=name, entity_type=entity_type, entity_id=entity_id,
                         role="document_subject")
    named = next((r for r in resolved if not names_only_its_kind(r.surface, r.entity_type)), None)
    return named or (resolved[0] if resolved else None)


def _also_on_subject(note: Node, subjects: dict | None) -> str | None:
    """The document subject a note is ALSO filed under: when its anchor is an entity of another
    type (the record's sponsor, an outcome measure, a drug it tests), the statement is also a fact
    about the record, so the record's claims carry it too. None otherwise."""
    subject = _subject_of(note, subjects)
    if subject is None:
        return None
    a = _anchor(note, subjects)
    if a is None or a.entity_id == subject[0] or a.entity_type == subject[2]:
        return None
    return subject[0]


def _anchored_on(note: Node, entity_id: str, subjects: dict | None = None) -> bool:
    a = _anchor(note, subjects)
    return (a is not None and a.entity_id == entity_id) or _also_on_subject(note, subjects) == entity_id


def _entity_notes(store: KnowledgeStore, entity_id: str, subjects: dict | None = None) -> list[Node]:
    """The primary notes anchored on the entity: those that mention it, and the notes of the
    documents whose subject it is (including those also filed under it, `_also_on_subject`)."""
    subjects = store.document_subjects() if subjects is None else subjects
    notes = {n.node_id: n for n in store.get_nodes_for_entity(entity_id, tier=Tier.PRIMARY.value)}
    docs = store.documents_with_subject(entity_id) if subjects else []
    for n in store.get_nodes_for_docs(docs, tier=Tier.PRIMARY.value) if docs else []:
        notes.setdefault(n.node_id, n)
    return [n for n in notes.values() if _anchored_on(n, entity_id, subjects)]


def _entity_evidence(store: KnowledgeStore, entity_id: str) -> set[tuple[str, str]]:
    """The (node_id, version) set of the entity's currently-anchored primary notes."""
    return {(n.node_id, n.version) for n in _entity_notes(store, entity_id)}


def entity_has_notes(store: KnowledgeStore, entity_id: str) -> bool:
    """True if any primary note is anchored on the entity: something its claims can rest on."""
    return bool(_entity_evidence(store, entity_id))


def _recorded_evidence(store: KnowledgeStore, entity_id: str) -> set[tuple[str, str]]:
    """The (note_id, version) set the last claims build consumed for this entity.

    This is the persisted input set (all anchored notes fed to the judge), not the cited
    `derived_from` set: claims may cite only a subset of their input notes, and comparing
    against citations would leave such an entity stale on every run."""
    return store.get_claims_input(entity_id)


def claims_stale_for_entity(store: KnowledgeStore, entity_id: str) -> bool:
    """True iff the entity's claim evidence is out of date wrt its current notes.

    Set-equality over (note, version): a new/removed/corrected note mismatches. Compares the
    current anchored notes to what the last build consumed. Used by the driver
    (incrementality) and by lint (the stale sweep)."""
    current = _entity_evidence(store, entity_id)
    if not current:
        return False  # nothing to claim
    return current != _recorded_evidence(store, entity_id)


def entities_with_changed_evidence(store: KnowledgeStore) -> list[str]:
    """Entities whose claims need recomputing: the incremental work set.

    On a first run every entity with notes is returned; on a no-op re-run, none."""
    return [e.entity_id for e in store.list_entities() if claims_stale_for_entity(store, e.entity_id)]


def _copies_once(support: int, per_doc: Counter, work_of: dict[str, str]) -> int:
    """A claim's support with each work's copies counted once: of the documents that are copies of
    one work, only the one citing the most notes counts. Unchanged when no two cited documents are
    copies of one work (a note with no document, or a document with no work, counts as itself)."""
    best: dict[str, int] = {}
    dropped = 0
    for doc, k in per_doc.items():
        w = work_of.get(doc)
        if not w:
            continue
        if w in best:
            dropped += min(best[w], k)
            best[w] = max(best[w], k)
        else:
            best[w] = k
    return support - dropped


class ClaimsStage:
    def __init__(
        self,
        store: KnowledgeStore,
        profile: DomainProfile,
        *,
        judge: ClaimJudge | None = None,
        run_label: str | None = None,
        lineage: dict[tuple[str, str], SourceLineage] | None = None,
        sources_dir: str | Path | None = None,
    ) -> None:
        self._store = store
        self._profile = profile
        self._judge = judge or NumericClaimJudge()
        self._run_label = run_label
        # `(newer_doc_id, older_doc_id) -> relation`. Empty by default (no revision pass for a
        # direct `run_for_entity` call); `run()` fills it.
        self._lineage: dict[tuple[str, str], SourceLineage] = lineage or {}
        #: The corpus whose lineage manifest declares replacements; None reads no manifest.
        self._sources_dir = sources_dir
        #: `{doc_id: (entity_id, name, type)}`: the last run's, until `run` recomputes them
        self._subjects: dict[str, tuple[str, str, str]] = store.document_subjects()
        #: `{doc_id: (chain, rank)}` for every document in a revision chain (`_build_chains`)
        self._chains: dict[str, tuple[int, object]] | None = None
        #: How many judge calls may run at once across the stage, and so how many chunks of one
        #: cluster are asked at once (`_judge_in_chunks`). `run` sets it to its `workers`.
        self._judge_slots = threading.BoundedSemaphore(1)
        self._judge_width = 1

    def run(self, entity_ids: list[str] | None = None, *, workers: int = 1) -> ClaimsReport:
        report = ClaimsReport()
        self._judge_width = max(1, workers)
        self._judge_slots = threading.BoundedSemaphore(self._judge_width)
        self._resolve_lineage_once(workers)
        self._build_chains()
        self._resolve_subjects()
        if entity_ids is None:
            entity_ids = self._all_anchor_entities()
        _log.info("claims: %d entity shard(s) to build, %d worker(s)", len(entity_ids), workers)
        self._total = len(entity_ids)
        if workers <= 1 or len(entity_ids) <= 1:
            breaker = FailureBreaker()
            for eid in entity_ids:
                self._apply_entity_result(self._store, self._safe_build(eid), report, breaker)
                if breaker.tripped:  # systemic failure -> early completion
                    report.aborted = True
                    break
        else:
            report = self._run_parallel(entity_ids, workers, report)
        # After every shard: the revision pass across shards (see its docstring). Skipped on an
        # aborted run, since a sweep over half-built claims could order the wrong pair.
        if not report.aborted:
            self._revision_sweep(report, workers)
        if report.ids_repaired or report.ids_dropped or report.unsupported_dropped:
            _log.info("claims: cited note ids — %d shortened and matched, %d matched nothing; "
                      "%d claim(s) citing no matching note not stored", report.ids_repaired,
                      report.ids_dropped, report.unsupported_dropped)
        return report

    def _resolve_subjects(self) -> None:
        """Find each document's subject before any sharding and share it with the workers.
        `EKG_DOCUMENT_SUBJECTS=0` records none, so notes keep only their own anchors.

        Never fatal: on failure no subjects are used and claims are built without them."""
        try:
            if os.environ.get("EKG_DOCUMENT_SUBJECTS", "1") == "0":
                self._store.set_document_subjects({})
            else:
                resolve_document_subjects(self._store)
            self._subjects = self._store.document_subjects()
        except Exception as exc:  # noqa: BLE001 — see docstring
            _log.warning("claims: document subjects unavailable, using notes' own anchors (%s)", exc)
            self._subjects = {}

    def _resolve_lineage_once(self, workers: int = 1) -> None:
        """Resolve source lineage once, before any sharding.

        Lineage is corpus-global while an entity shard sees only its own notes, so it is resolved
        on the single-threaded entry point and shared with workers as a read-only dict. Its
        adjudicator calls run `workers` at a time.

        Never fatal: on failure the revision pass is skipped and claims are built as usual."""
        if self._lineage:
            return
        try:
            from ..lineage import resolve_lineage, revision_order

            event_roles = frozenset(r.value for r in self._profile.effective_date_rules().event_roles)
            self._lineage = revision_order(resolve_lineage(self._store, workers=workers,
                                                           run_label=self._run_label,
                                                           event_roles=event_roles,
                                                           sources_dir=self._sources_dir))
        except Exception as exc:  # noqa: BLE001 — see docstring: degrade, never abort the stage
            _log.warning("claims: source lineage unavailable, skipping the revision pass (%s)", exc)
            self._lineage = {}
        _log.info("claims: %d revision relation(s) among the sources", len(self._lineage))

    def _build_chains(self) -> dict[str, tuple[int, object]]:
        """Group the revision relations into chains (documents linked, directly or through others,
        as revisions of one artifact) and rank each document in its chain by its valid time.

        Two claims resting on one chain are ordered by their newest document in it
        (`_chain_order`): a value a later revision states replaces what an earlier one stated, and
        restatements across the chain's revisions are one source (`_evidence_units`). Built once,
        on the calling thread, before any sharding."""
        if self._chains is not None:
            return self._chains
        parent: dict[str, str] = {}

        def find(x: str) -> str:
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for new, old in self._lineage:
            ra, rb = find(new), find(old)
            if ra != rb:
                parent[ra] = rb
        roots: dict[str, int] = {}
        chains: dict[str, tuple[int, object]] = {}
        for doc in parent:
            src = self._store.get_source(doc)
            vt = src.valid_time if src else None
            rank = vt.start if (vt is not None and vt.known) else None
            chains[doc] = (roots.setdefault(find(doc), len(roots)), rank)
        self._chains = chains
        return chains

    def _chain_order(self, a_docs: frozenset[str], b_docs: frozenset[str]) -> int:
        """+1 if claim `a` rests on a later revision than `b` in a chain both rest on, -1 if `b`
        does, 0 if they share no chain or their newest documents in it rank equal (or undated)."""
        chains = self._chains if self._chains is not None else self._build_chains()
        if not chains:
            return 0
        newest_a: dict[int, object] = {}
        newest_b: dict[int, object] = {}
        for docs, out in ((a_docs, newest_a), (b_docs, newest_b)):
            for d in docs:
                cr = chains.get(d)
                if cr is None or cr[1] is None:
                    continue
                c, r = cr
                if c not in out or r > out[c]:
                    out[c] = r
        for c in sorted(set(newest_a) & set(newest_b)):
            if newest_a[c] > newest_b[c]:
                return 1
            if newest_b[c] > newest_a[c]:
                return -1
        return 0

    def _evidence_units(self, doc_ids, work_of: dict | None = None) -> int:
        """Independent sources behind a claim: its documents, with every revision of one chain
        counted once, so a value restated across many revisions of one record is one source, and
        every copy of one work (`work_of`: doc_id -> work_id) counted once."""
        chains = self._chains or {}
        work_of = work_of or {}
        return len({("chain", chains[d][0]) if d in chains else
                    ("work", work_of[d]) if work_of.get(d) else ("doc", d) for d in doc_ids})

    def _safe_build(self, entity_id: str, store: KnowledgeStore | None = None) -> _EntityResult:
        """`_build_for_entity` wrapped so a build failure for one entity becomes a recorded skip,
        not a stage abort. The entity's prior claims and `claims_input` row are left untouched, so
        it stays stale and rebuilds next run.

        Failures are recorded by reason:
        - ClaudeError (LLM failure after `call_claude`'s retries) -> `llm_error`, or `model_refusal` when the model declined.
        - any other Exception -> `internal_error`; a run of them trips the FailureBreaker.
        BaseException (KeyboardInterrupt/MemoryError/SystemExit) propagates."""
        try:
            return self._build_for_entity(entity_id, store)
        except ClaudeError as exc:
            return _EntityResult(entity_id=entity_id, error=str(exc), reason=failure_reason(exc))
        except Exception as exc:  # noqa: BLE001 — recorded skip, not a stage abort
            return _EntityResult(entity_id=entity_id, error=str(exc), reason="internal_error")

    def _run_parallel(self, entity_ids: list[str], workers: int, report: ClaimsReport) -> ClaimsReport:
        """N compute workers build entities (pure, own read connection) and one writer applies
        them (the sole mutator). Same worker/writer/abort topology as ingest (drivers.py). Each
        entity is independent, so the store state matches the serial path regardless of order.

        Workers open their own read `SqliteStore` (sqlite connections are thread-confined);
        the writer keeps the stage's store. A worker that raises delivers the exception to
        the writer, which aborts the run rather than silently dropping an entity."""
        from ..store import SqliteStore  # local import: only the sqlite backend is reopenable by path

        n = min(workers, max(1, len(entity_ids)))
        work: Queue = Queue()
        for eid in entity_ids:
            work.put(eid)
        result_q: Queue = Queue(maxsize=max(n * 4, 8))  # workers -> writer (bounded backpressure)
        abort = threading.Event()
        failure: list[BaseException] = []

        def _worker() -> None:
            ws = SqliteStore(self._store.path)  # own read connection
            try:
                while not abort.is_set():
                    try:
                        eid = work.get_nowait()
                    except Empty:
                        return
                    try:
                        # _safe_build turns any per-entity Exception into an error result, so
                        # only a BaseException (KeyboardInterrupt/MemoryError/SystemExit)
                        # reaches here; it is surfaced to the writer.
                        res = self._safe_build(eid, ws)
                    except BaseException as exc:  # noqa: BLE001 — interrupt/OOM only: surface to writer
                        failure.append(exc)
                        abort.set()
                        return
                    while not abort.is_set():
                        try:
                            result_q.put(res, timeout=_CLAIMS_POLL_S)
                            break
                        except Full:
                            continue
            finally:
                ws.close()

        workers_list = [threading.Thread(target=_worker, name=f"ekg-claims-{i}") for i in range(n)]
        for w in workers_list:
            w.start()

        breaker = FailureBreaker()
        collected = 0
        total = len(entity_ids)
        try:
            while collected < total:
                try:
                    res = result_q.get(timeout=_CLAIMS_POLL_S)
                except Empty:
                    if failure or not any(w.is_alive() for w in workers_list):
                        break  # workers gone -> remaining entities can never arrive
                    continue
                self._apply_entity_result(self._store, res, report, breaker)
                collected += 1
                if breaker.tripped:  # systemic failure -> stop feeding, early completion
                    report.aborted = True
                    abort.set()
                    break
        except BaseException:
            # A stop (SIGTERM's SystemExit, Ctrl-C's KeyboardInterrupt) or a write error: tell the
            # workers, and empty the queue so one parked on a full queue wakes now. They finish
            # their current build and exit, so the process can end.
            abort.set()
            _discard(result_q)
            raise

        abort.set()  # release any worker parked on a full queue
        for w in workers_list:
            w.join()
        # Drain results that landed between the last poll and the joins (unless early-completed).
        if not report.aborted:
            while True:
                try:
                    self._apply_entity_result(self._store, result_q.get_nowait(), report, breaker)
                    collected += 1
                except Empty:
                    break
        if failure:
            raise RuntimeError(
                "claims worker thread failed — aborting the run rather than silently "
                f"dropping entities: {failure[0]!r}"
            ) from failure[0]
        return report

    def _all_anchor_entities(self) -> list[str]:
        anchors: list[str] = []
        seen: set[str] = set()
        for note in self._store.query(tier=Tier.PRIMARY.value):
            a = _anchor(note, self._subjects)
            if a and a.entity_id not in seen:
                seen.add(a.entity_id)
                anchors.append(a.entity_id)
        return anchors

    def run_for_entity(self, entity_id: str, report: ClaimsReport | None = None) -> ClaimsReport:
        """Serial path (workers=1): build one entity's claims and persist them at once.
        Kept as build-then-apply so the parallel path (which splits the two across a
        worker and the writer) produces identical store state."""
        report = report or ClaimsReport()
        result = self._build_for_entity(entity_id)
        self._apply_entity_result(self._store, result, report)
        return report

    def _build_for_entity(self, entity_id: str, store: KnowledgeStore | None = None) -> _EntityResult:
        """Pure compute (reads only, no store writes), so it is safe on a worker thread.
        `store` lets a worker pass its own read connection (sqlite is thread-confined);
        defaults to the stage's store for the serial path. Returns everything the writer
        needs; the entity's summed LLM usage is captured here and recorded once by the
        writer."""
        s = store or self._store
        result = _EntityResult(entity_id=entity_id)
        notes = _entity_notes(s, entity_id, self._subjects)
        # The consumed-input set: all anchored notes fed to the judge, cited or not. The writer
        # persists it for staleness checks. Set before any early return so a build that yields
        # no claims still records what it consumed.
        result.consumed = {(n.node_id, n.version) for n in notes}
        if not notes:
            return result

        # Cluster by note-type, then judge each cluster.
        by_type: dict[str, list[Node]] = {}
        for n in notes:
            by_type.setdefault(n.type, []).append(n)

        # The judge may fire once per cluster; usage is recorded per entity, so bracket all its
        # clusters and capture the summed usage as one row (recorded by the writer).
        reset_usage()
        size = _chunk_size()
        first_round = sum(-(-len(c) // size) for c in by_type.values())
        progress = _EntityProgress(entity_id, enabled=first_round > PROGRESS_MIN_CALLS)
        progress.start("clusters", first_round)
        progress.fallback = _ChunkFallback(max(FALLBACK_MIN, int(first_round * FALLBACK_SHARE)))
        states: list[_ClaimState] = []
        for note_type, cluster in by_type.items():
            self._build_cluster(entity_id, note_type, cluster, result, s, states, progress)
        self._adjudicate_across_types(states, result, progress)
        self._adjudicate_across_revisions(states, result, workers=self._judge_width,
                                          progress=progress, store=s)
        self._score_confidence(states)
        result.degraded = progress.fallback.summary
        result.usage = collect_usage()
        result.vectors = embed_nodes(result.claim_nodes)
        return result

    def _apply_entity_result(
        self, store: KnowledgeStore, result: _EntityResult, report: ClaimsReport,
        breaker: FailureBreaker | None = None,
    ) -> None:
        """Writer-side persist for one entity; the only mutating path. Idempotent re-entry
        (drop prior claims) happens here so the delete and the add are one serial unit, in one
        transaction: a stop during the write leaves the entity's old claims in place."""
        with _one_unit(store):
            self._persist_entity_result(store, result, report, breaker)

    def _persist_entity_result(
        self, store: KnowledgeStore, result: _EntityResult, report: ClaimsReport,
        breaker: FailureBreaker | None,
    ) -> None:
        if result.error is not None:
            # The build failed for this entity. Leave its prior claims and `claims_input` row
            # untouched so it stays stale and rebuilds next run; record and count the failure.
            report.failed += 1
            report.refused += result.reason == REFUSAL_REASON
            report.failed_ids.append(result.entity_id)
            _log.warning("claims: %s SKIPPED (%s) — prior claims left as they were: %s",
                         result.entity_id, result.reason, one_line(result.error))
            store.set_journal(result.entity_id, "claims", JournalStatus.QUARANTINED,
                              reason=result.reason, error=result.error)
            if breaker is not None:
                breaker.record_failure()
            return
        if breaker is not None:
            breaker.record_success()
        report.entities_processed += 1
        _log.debug("claims: %s — %d claim(s), %d edge(s)", result.entity_id,
                   len(result.claim_nodes), len(result.edges))
        heartbeat(_log, "claims", "entities", report.entities_processed + report.failed,
                  getattr(self, "_total", 0), report.coverage())
        for old in store.get_nodes_for_entity(result.entity_id, tier=Tier.DERIVED.value, type="claim"):
            store.delete_node(old.node_id)
        if result.claim_nodes:
            store.add_nodes(result.claim_nodes, vectors=result.vectors)
        if result.edges:
            store.add_edges(result.edges)
        if result.revision_verdicts:
            store.put_revision_verdicts(result.revision_verdicts)
        # Record the consumed-input set for staleness checks (see `_recorded_evidence`).
        # Written whenever the entity had notes to consume.
        if result.degraded:
            # Some judge calls fell back: record no consumed input, so the entity stays stale and
            # the next run (or lint) rebuilds it; the journal row says why.
            store.set_claims_input(result.entity_id, set())
            store.set_journal(result.entity_id, "claims", JournalStatus.ERROR_TRANSIENT,
                              reason="judge_fallback", error=result.degraded)
            report.degraded += 1
            report.degraded_ids.append(result.entity_id)
            _log.warning("claims: %s built with %s — claims written, rebuilt next run",
                         result.entity_id, result.degraded)
        else:
            if result.consumed:
                store.set_claims_input(result.entity_id, result.consumed)
            # Clear any stale quarantined row from a prior failed attempt, so a now-succeeding
            # entity is not counted as failed/parked.
            store.delete_journal(result.entity_id, "claims")
        report.claims_built += len(result.claim_nodes)
        report.contradicts_edges += result.contradicts_edges
        report.supersedes_edges += result.supersedes_edges
        report.ids_repaired += result.ids_repaired
        report.ids_dropped += result.ids_dropped
        report.unsupported_dropped += result.unsupported_dropped
        if self._run_label and result.usage is not None and getattr(result.usage, "n_calls", 0):
            store.record_llm_usage(
                self._run_label, "claims", "entity", result.entity_id, result.usage)
        record_embed_usage(store, self._run_label, "entity", result.entity_id, result.vectors)

    def _build_cluster(
        self, entity_id: str, note_type: str, cluster: list[Node], result: _EntityResult,
        store: KnowledgeStore, states: list[_ClaimState],
        progress: _EntityProgress | None = None,
    ) -> None:
        judgment = self._judge_cluster(cluster, store, progress)
        if not judgment.claims:
            return

        note_by_id = {n.node_id: n for n in cluster}
        anchor_ref = _anchor(cluster[0], self._subjects)
        if anchor_ref is None or anchor_ref.entity_id != entity_id:
            # A note filed here as a fact about its document's subject: the claim is the subject's.
            subject = _subject_of(cluster[0], self._subjects)
            if subject is not None and subject[0] == entity_id:
                anchor_ref = EntityRef(surface=subject[1], entity_type=subject[2],
                                       entity_id=subject[0], role="document_subject")
        claim_nodes: list[Node] = []
        agg: list[dict] = []  # per-claim aggregates (authorities, max date, support count)
        edges: list[Edge] = []

        # judge claim index -> position in claim_nodes; None for a claim not stored
        stored: list[int | None] = []
        for spec in judgment.claims:
            cited, repaired, dropped = _match_ids(spec.support_note_ids, note_by_id)
            result.ids_repaired += repaired
            result.ids_dropped += dropped
            if not cited:  # a claim with no evidence would break provenance
                result.unsupported_dropped += 1
                stored.append(None)
                continue
            stored.append(len(claim_nodes))
            claim_id = f"claim_{entity_id}_{note_type}_{len(claim_nodes)}"
            authorities: list[Ordinal] = []
            valid_time: TemporalValue | None = None  # the claim's latest supporting valid time
            support = 0  # count only support ids that are real notes in this cluster
            doc_ids: set[str] = set()  # which documents this claim rests on (the revision pass)
            per_doc: Counter = Counter()          # cited notes per document
            work_of: dict[str, str] = {}          # document -> the work it is a copy of
            for nid in cited:
                note = note_by_id[nid]
                support += 1
                if note.source_provenance is not None:
                    doc_ids.add(note.source_provenance.doc_id)
                    per_doc[note.source_provenance.doc_id] += 1
                src = self._source_of(note, store)
                if src is not None and src.work_id:
                    work_of[src.doc_id] = src.work_id
                authorities.append(src.authority if src else Ordinal.LOW)
                # Aggregate the latest supporting valid_time (interval-aware). A source with
                # no known valid_time does not advance the claim's time.
                cand = src.valid_time if src else None
                if cand is not None and cand.known:
                    if valid_time is None or cand.is_after(valid_time):
                        valid_time = cand
                edges.append(
                    Edge(type=EdgeType.SUPPORTS, src=nid, dst=claim_id,
                         strength=(src.authority if src else Ordinal.LOW))
                )
                edges.append(
                    Edge(type=EdgeType.DERIVED_FROM, src=claim_id, dst=nid,
                         strength=Strength.MEDIUM, consumed_version=note.version)
                )
            support = _copies_once(support, per_doc, work_of)
            if self._chains:
                support = min(support, self._evidence_units(doc_ids, work_of))
            agg.append({"authorities": authorities, "valid_time": valid_time, "support": support,
                        "doc_ids": frozenset(doc_ids)})
            claim_nodes.append(
                self._make_claim(claim_id, spec.proposition, entity_id, anchor_ref)
            )

        # First pass: contradictions the judge found within this note-type cluster.
        local = [_ClaimState(node=n, note_type=note_type, agg=agg[k], doc_ids=agg[k]["doc_ids"])
                 for k, n in enumerate(claim_nodes)]
        for i, j in judgment.contradictions:
            if not (0 <= i < len(stored) and 0 <= j < len(stored)):
                continue
            a, b = stored[i], stored[j]
            if a is None or b is None or a == b:
                continue
            edges.extend(self._adjudicate_pair(local[a], local[b], result))

        # Accumulate into the entity result; the writer persists it. Confidence is not scored
        # here, since later passes may still contradict these claims.
        states.extend(local)
        result.claim_nodes.extend(claim_nodes)
        result.edges.extend(edges)

    def _judge_cluster(self, notes: list[Node], store: KnowledgeStore,
                       progress: _EntityProgress | None = None) -> ClusterJudgment:
        """The cluster's claims with every note covered: `_judge_in_chunks`, then the notes no
        claim cites asked once more on their own, then any still uncited each made a claim of its
        own. Claims restating the same figures in nearly the same words (one statement split
        across chunks) are merged. A note left out of every claim would be invisible to every
        later stage."""
        judgment = self._judge_in_chunks(notes, store, progress)
        ids = {n.node_id for n in notes}
        cited = {i for c in judgment.claims for i in _match_ids(c.support_note_ids, ids)[0]}
        left = [n for n in notes if n.node_id not in cited]
        if left and len(left) < len(notes):
            if progress is not None:
                progress.add(-(-len(left) // _chunk_size()))
            again = self._judge_in_chunks(left, store, progress)
            base = len(judgment.claims)
            judgment = ClusterJudgment(
                claims=list(judgment.claims) + list(again.claims),
                contradictions=list(judgment.contradictions)
                + [(base + i, base + j) for i, j in again.contradictions])
            cited |= {i for c in again.claims for i in _match_ids(c.support_note_ids, ids)[0]}
            left = [n for n in left if n.node_id not in cited]
        if progress is not None and progress.fallback is not None:
            progress.fallback.settle(cited)
        if left:
            judgment = ClusterJudgment(
                claims=list(judgment.claims) + [ClaimSpec(proposition=n.body, support_note_ids=[n.node_id])
                                                for n in left],
                contradictions=list(judgment.contradictions))
        return _merge_restated(judgment)

    def _ask_judge(self, notes: list[Node]) -> ClusterJudgment:
        """One judge call, holding one of the stage's judge slots.

        A reply past the output-token limit (`ClaudeOutputOverflow`) is asked again as its two
        halves, one after the other, and merged as chunks are; one note that still overflows
        raises. The halves are asked outside the slot, so a stage with one slot cannot deadlock."""
        try:
            with self._judge_slots:
                return self._judge.judge(notes)
        except ClaudeOutputOverflow:
            if len(notes) < 2:
                raise
        _log.warning("claims: the judge's reply for %d note(s) ran past the output limit; asking "
                     "the two halves", len(notes))
        mid = len(notes) // 2
        return _merge_judgments([self._ask_judge(notes[:mid]), self._ask_judge(notes[mid:])])

    def _ask(self, notes: list[Node], progress: _EntityProgress | None) -> ClusterJudgment:
        """`_ask_judge`, with the entity's `_ChunkFallback`: a failed call it lets go answers
        with no claims."""
        fb = progress.fallback if progress is not None else None
        if fb is None:
            return self._ask_judge(notes)
        try:
            part = self._ask_judge(notes)
        except ClaudeError as exc:
            what = progress._pass or "judge"
            if not fb.let_go(exc, what, [n.node_id for n in notes] if what == "clusters" else None):
                raise
            return ClusterJudgment(claims=[], contradictions=[])
        fb.succeeded()
        return part

    def _judged_chunks(self, chunks: list[list[Node]],
                       progress: _EntityProgress | None = None) -> list[ClusterJudgment]:
        """The judge's answer for each chunk, in chunk order. With more than one judge slot the
        chunks are asked at once (each call still holds a slot); each call's usage is replayed
        onto this thread in chunk order, and the first failing chunk's error is raised, as when
        they were asked one after another."""
        if self._judge_width <= 1 or len(chunks) <= 1:
            parts = []
            for c in chunks:
                parts.append(self._ask(c, progress))
                if progress is not None:
                    progress.step()
            return parts

        def one(chunk: list[Node]):
            reset_usage()
            try:
                part = self._ask(chunk, progress)
                if progress is not None:
                    progress.step()
                return part, drain_usage(), None
            except BaseException as exc:  # noqa: BLE001 — re-raised below, in chunk order
                return None, drain_usage(), exc

        ex = ThreadPoolExecutor(max_workers=min(self._judge_width, len(chunks)),
                                thread_name_prefix="judge-chunk")
        try:
            futures = [ex.submit(one, c) for c in chunks]
            parts: list[ClusterJudgment] = []
            for f in futures:
                part, usage, exc = f.result()
                replay_usage(usage)
                if exc is not None:
                    raise exc
                parts.append(part)
            return parts
        finally:
            ex.shutdown(wait=True, cancel_futures=True)

    def _judge_in_chunks(self, notes: list[Node], store: KnowledgeStore,
                         progress: _EntityProgress | None = None) -> ClusterJudgment:
        """The judge's claims and contradictions for one cluster, asked in chunks of at most
        `_chunk_size()` notes, similar notes together (`_similarity_order`). A cluster that fits
        one chunk is asked as it is.

        Each chunk's contradiction indices are re-based onto the combined claim list, so a
        contradiction is found only between claims of one chunk. A statement whose notes fall in
        two chunks becomes two claims."""
        size = _chunk_size()
        if len(notes) <= size:
            judgment = self._ask(notes, progress)
            if progress is not None:
                progress.step()
            return judgment
        return _merge_judgments(self._judged_chunks(list(_chunks(_similarity_order(notes, store), size)),
                                                    progress))

    def _adjudicate_pair(self, a: _ClaimState, b: _ClaimState, result: _EntityResult,
                         *, basis: str = "", lineage_ordered: bool = False) -> list[Edge]:
        """Record one contradicting pair: always a CONTRADICTS edge, plus SUPERSEDES when the pair
        orders in time and authority. A contradiction resolved by supersedence stays live only
        against the superseded claim; the winner is not contested. Shared by all passes so they
        write the same edges under the same conditions.

        `basis` is the prose reason, recorded on both edges. `lineage_ordered` says the two claims
        come from a document and its own later revision (see `_order_supersedence`)."""
        key = frozenset((a.node.node_id, b.node.node_id))
        if key in result.adjudicated:
            return []  # an earlier pass already ruled on this pair; see `_EntityResult.adjudicated`
        result.adjudicated.add(key)
        if not lineage_ordered:
            # Two statements resting on revisions of one record: the later revision's stands.
            order = self._chain_order(a.doc_ids, b.doc_ids)
            if order:
                if order < 0:
                    a, b = b, a
                lineage_ordered = True
        edges = [Edge(type=EdgeType.CONTRADICTS, src=a.node.node_id, dst=b.node.node_id,
                      strength=Strength.MEDIUM, provenance=basis or None)]
        result.contradicts_edges += 1
        new, old = self._order_supersedence(a, b, lineage_ordered=lineage_ordered)
        if new is not None:
            old.superseded = True
            old.live_contradictions += 1  # only the loser stays contested
            edges.append(Edge(type=EdgeType.SUPERSEDES, src=new.node.node_id,
                              dst=old.node.node_id, strength=Strength.HIGH,
                              provenance=basis or None))
            result.supersedes_edges += 1
        else:  # unresolved disagreement -> both sides contested
            a.live_contradictions += 1
            b.live_contradictions += 1
        return edges

    def _revision_sweep(self, report: ClaimsReport, workers: int = 1) -> None:
        """Fourth pass, corpus scope: the revision pass again, across entity shards.

        The other passes work inside one entity shard, because a claim is built from the notes
        anchored on that entity (a note's first resolved mention, `_anchor`). When a revision
        re-describes its subject, the earlier and later statements can anchor on different
        entities and never meet in one shard (e.g. "The release date is March" anchors on the
        release, "The product's release date is ..." on the product).

        This pass keys on the lineage instead: only document pairs recorded as one artifact at two
        revisions, and inside them only claims of one note-type. It builds no claims; it only adds
        the missing edges between existing ones. Its judge calls run `workers` at a time; a batch
        whose call fails adds nothing this run and is asked again on the next.

        Each sweep first deletes the edges earlier sweeps wrote (`_forget_sweep_edges`), so the
        sweep's edges are always its latest verdicts rather than every verdict any run reached."""
        if not self._lineage:
            return
        _log.info("claims: revision sweep — reading the claims")
        self._forget_sweep_edges()
        states = self._claim_states()
        if len(states) < 2:
            return
        result = _EntityResult(entity_id="<revision-sweep>")
        # Seed `adjudicated` with pairs the shards already ruled on, so such a pair goes to
        # `_upgrade_to_ordered` (add the missing direction) instead of a second CONTRADICTS edge.
        for etype in (EdgeType.CONTRADICTS, EdgeType.SUPERSEDES):
            result.adjudicated |= {frozenset((e.src, e.dst)) for e in self._store.get_edges(type=etype)}
        self._adjudicate_across_revisions(states, result, cross_entity_only=True, workers=workers)
        if not result.edges:
            _log.info("claims: revision sweep — no cross-shard revision pair to order")
            return
        self._store.add_edges(result.edges)
        report.contradicts_edges += result.contradicts_edges
        report.supersedes_edges += result.supersedes_edges
        _log.info("claims: revision sweep — %d edge(s) across shards (%d supersedes)",
                  len(result.edges), result.supersedes_edges)
        # Confidence is not re-scored here: a rehydrated claim's `live_contradictions` starts at
        # zero, so re-scoring could clear a `contested` flag its own shard set. The SUPERSEDES edge
        # carries the ruling; the answer layer reads it to mark a claim superseded.

    def _forget_sweep_edges(self) -> None:
        """Delete the edges earlier revision sweeps wrote: the revision-basis edges
        (`REVISION_BASIS`) between claims on two different entities. No shard writes such an edge,
        since a shard's claims all sit on its own entity, so the shards' edges are kept."""
        on: dict[str, str] = {}
        for claim in self._store.query(tier=Tier.DERIVED.value, type="claim"):
            a = _anchor(claim, self._subjects)
            if a is not None and a.entity_id:
                on[claim.node_id] = a.entity_id
        old = [e for etype in (EdgeType.CONTRADICTS, EdgeType.SUPERSEDES)
               for e in self._store.get_edges(type=etype)
               if (e.provenance or "").startswith(REVISION_BASIS)
               and e.src in on and e.dst in on and on[e.src] != on[e.dst]]
        if old:
            _log.info("claims: revision sweep — %d edge(s) from earlier sweeps deleted, to be "
                      "ruled again", self._store.delete_edges(old))

    def _claim_states(self) -> list[_ClaimState]:
        """Every persisted claim, rehydrated with the state the revision pass reads.

        `note_type`, `doc_ids`, authorities and valid_time are recomputed from the notes the claim
        cites (`derived_from`), since the claim node stores only its prose. `superseded` is read
        from the edges so an already-ordered pair is not ordered twice."""
        superseded = {e.dst for e in self._store.get_edges(type=EdgeType.SUPERSEDES)}
        out: list[_ClaimState] = []
        for claim in self._store.query(tier=Tier.DERIVED.value, type="claim"):
            docs: set[str] = set()
            authorities: list[Ordinal] = []
            note_type = ""
            valid_time: TemporalValue | None = None
            support = 0
            for edge in self._store.get_edges(src=claim.node_id, type=EdgeType.DERIVED_FROM):
                note = self._store.get_node(edge.dst)
                if note is None or note.tier != Tier.PRIMARY:
                    continue
                support += 1
                note_type = note_type or note.type
                src = self._source_of(note)
                if src is None:
                    continue
                docs.add(src.doc_id)
                authorities.append(src.authority)
                vt = src.valid_time
                if vt is not None and vt.known and (valid_time is None or vt.is_after(valid_time)):
                    valid_time = vt
            if not docs:
                continue  # a claim whose provenance is gone is not evidence of an order
            if self._chains:
                support = min(support, self._evidence_units(docs))
            out.append(_ClaimState(
                node=claim, note_type=note_type,
                agg={"authorities": authorities, "valid_time": valid_time, "support": support},
                superseded=claim.node_id in superseded, doc_ids=frozenset(docs)))
        return out

    def _adjudicate_across_revisions(self, states: list[_ClaimState], result: _EntityResult,
                                     *, cross_entity_only: bool = False, workers: int = 1,
                                     progress: _EntityProgress | None = None,
                                     store: KnowledgeStore | None = None) -> None:
        """Third pass: claims from a document and that document's own later revision.

        The judge's contradiction gate (same subject, attribute, scope and conditions;
        `judge._JUDGE_SYSTEM`) refuses a pair whose values name different kinds of thing. For a
        document and its revision, replacing one measure with another is the change itself. Since
        the source lineage already fixes the candidate pairs, the judge is asked only whether two
        statements fill the same slot (`revision_verdicts`).

        Pairs are formed within one note-type; cross-type disagreement is the second pass's job.

        `cross_entity_only` is set by the corpus-scope sweep (`_revision_sweep`): pairs on the same
        entity were already offered inside that entity's shard and are skipped, and a batch whose
        judge call fails is skipped rather than failing the stage.

        A document that lists things under one note-type (`LISTED_ENTITIES`, `LISTED_STATEMENTS`)
        gives no pairs from that list: two claims on different entities pair only when neither
        document states the note-type about more than `LISTED_ENTITIES` entities of the anchor's
        type, and two on one entity only when neither document states it more than
        `LISTED_STATEMENTS` times about that entity. Otherwise every pair of members would be
        offered as a revision.

        Candidates come from the lineage, not from every pair of claims: only a claim on the later
        document of some relation can pair with a claim on its earlier one. They are visited in
        `states` order, row then column, as an all-pairs loop would visit them."""
        if not self._lineage or len(states) < 2:
            return
        by_doc: dict[str, list[int]] = {}
        for i, st in enumerate(states):
            for d in st.doc_ids:
                by_doc.setdefault(d, []).append(i)
        candidates = {(i, j) for new_doc, old_doc in self._lineage
                      for i in by_doc.get(new_doc, ()) for j in by_doc.get(old_doc, ())}
        anchors = [_anchor(st.node, self._subjects) for st in states]
        # (document, note-type, anchor type) -> the anchor entities its claims sit on, and
        # (document, note-type, entity) -> how many of its claims sit on that entity
        listed: dict[tuple[str, str, str], set[str]] = {}
        stated: dict[tuple[str, str, str], int] = {}
        for st, an in zip(states, anchors):
            if an is not None and an.entity_id:
                for d in st.doc_ids:
                    listed.setdefault((d, st.note_type, an.entity_type), set()).add(an.entity_id)
                    key = (d, st.note_type, an.entity_id)
                    stated[key] = stated.get(key, 0) + 1

        def in_a_list(st: _ClaimState, an: EntityRef) -> bool:
            return any(len(listed.get((d, st.note_type, an.entity_type), ())) > LISTED_ENTITIES
                       for d in st.doc_ids)

        def listed_about(st: _ClaimState, an: EntityRef) -> bool:
            return any(stated.get((d, st.note_type, an.entity_id), 0) > LISTED_STATEMENTS
                       for d in st.doc_ids)

        pairs: list[RevisionPair] = []
        sides: list[tuple[_ClaimState, _ClaimState, str]] = []
        unpaired_list_members = 0
        offered: set[frozenset[str]] = set()
        for i, j in sorted(candidates):
            a, b = states[i], states[j]
            if a is b or a.note_type != b.note_type:
                continue
            # Claims sharing a document are skipped: a claim resting on both documents is already
            # the merged statement.
            if a.doc_ids & b.doc_ids:
                continue
            # Which is later is decided by each claim's NEWEST document in the chain they share,
            # not by the one relation that paired them: a claim resting on v1 and v9 is not
            # replaced by one resting on v5. Equal ranks are not ordered.
            order = self._chain_order(a.doc_ids, b.doc_ids)
            if order == 0:
                # Undated or equally dated: the recorded relation alone gives the direction.
                order = (1 if self._lineage_between(a.doc_ids, b.doc_ids) else
                         -1 if self._lineage_between(b.doc_ids, a.doc_ids) else 0)
            if order == 0:
                continue
            if order < 0:
                a, b, i, j = b, a, j, i
            pair_key = frozenset((a.node.node_id, b.node.node_id))
            if pair_key in offered:
                continue
            offered.add(pair_key)
            anchor_a, anchor_b = anchors[i], anchors[j]
            if anchor_a and anchor_b and anchor_a.entity_id != anchor_b.entity_id:
                # Two entities: a revision may have moved one value to another entity (one
                # endpoint for another), but not when either document lists many entities of
                # that kind under this note-type (`LISTED_ENTITIES`).
                if in_a_list(a, anchor_a) or in_a_list(b, anchor_b):
                    unpaired_list_members += 1
                    continue
            elif anchor_a and anchor_b:
                if cross_entity_only:
                    continue  # its own shard already offered this pair
                if listed_about(a, anchor_a) or listed_about(b, anchor_b):
                    unpaired_list_members += 1
                    continue
            lin = self._lineage_between(a.doc_ids, b.doc_ids) or self._lineage_between(b.doc_ids, a.doc_ids)
            if lin is None:
                continue
            pairs.append(RevisionPair(older_id=b.node.node_id, newer_id=a.node.node_id,
                                      older=b.node.proposition or b.node.body,
                                      newer=a.node.proposition or a.node.body))
            sides.append((a, b, lin.basis))
        if not pairs:
            return
        if cross_entity_only:
            _log.info("claims: revision sweep — %d pair(s) across shards from %d claim(s); %d "
                      "pair(s) of list members not paired", len(pairs), len(states),
                      unpaired_list_members)
        judged: list[str | None] = []
        # The sweep writes kept verdicts as it goes (on this thread); an entity's build hands them
        # to the writer with the rest of its result, since a worker thread must not write.
        verdicts = self._revision_verdicts(
            pairs, workers=workers, skip_failed=cross_entity_only, progress=progress,
            store=store, keep=None if cross_entity_only else result.revision_verdicts, judged=judged)
        for (new_state, old_state, lin_basis), ruled, when in zip(sides, verdicts, judged):
            if ruled is None:
                continue  # no verdict (the call failed, or the reply never covered this pair)
            verdict, why = ruled
            if verdict != REPLACES:
                continue  # SAME (restated unchanged) and DIFFERENT_ASPECT assert no relation
            newer = new_state.node.proposition or new_state.node.body
            older = old_state.node.proposition or old_state.node.body
            if _same_values(newer, older) or _different_subjects(newer, older):
                continue  # the same figures restated, or two different things of a kind
            basis = f"{REVISION_BASIS}: {why} [{lin_basis}]".strip()
            if when:
                basis += f" [judged {when[:10]}]"
            key = frozenset((new_state.node.node_id, old_state.node.node_id))
            if key in result.adjudicated:
                self._upgrade_to_ordered(new_state, old_state, result, basis)
                continue
            result.edges.extend(self._adjudicate_pair(new_state, old_state, result, basis=basis,
                                                     lineage_ordered=True))

    def _revision_verdicts(self, pairs: list[RevisionPair], *, workers: int = 1,
                           skip_failed: bool = False, progress: _EntityProgress | None = None,
                           store: KnowledgeStore | None = None, keep: list | None = None,
                           judged: list | None = None) -> list[tuple[str, str] | None]:
        """The verdict for each pair, in order: a kept one when the judge has reached it before for
        the same two statements, else the judge's (`_ask_revisions`).

        A judge with a `revision_cache_id` (the model, prompt and reply parser) has its verdicts
        kept under sha256(judge, earlier text, later text); a change of either text or of the
        judge asks again. Kept verdicts are read from `store` (a worker's own connection, else the
        stage's) and new ones are written to the stage's store batch by batch on this thread, or
        appended to `keep` for the writer when given. `judged`, when given, gets each pair's
        verdict date (None for a pair with no verdict). A judge without an id keeps nothing."""
        judge_id = getattr(self._judge, "revision_cache_id", None)
        if not judge_id or not pairs:
            out = self._ask_revisions(pairs, workers=workers, skip_failed=skip_failed,
                                      progress=progress)
            if judged is not None:
                judged.extend(None for _ in out)
            return out
        reader = store or self._store
        keys = [hashlib.sha256(f"{judge_id}\x00{p.older}\x00{p.newer}".encode()).hexdigest()
                for p in pairs]
        kept = reader.get_revision_verdicts(set(keys))
        first: dict[str, int] = {}
        for i, k in enumerate(keys):
            if k not in kept:
                first.setdefault(k, i)
        ask = [pairs[i] for i in first.values()]
        key_of = {id(pairs[i]): k for k, i in first.items()}
        today = datetime.now(timezone.utc).isoformat()
        fresh: dict[str, tuple[str, str]] = {}

        def save(batch: list[RevisionPair], verdicts: list) -> None:
            rows = []
            for p, v in zip(batch, verdicts):
                if v is not None and v[0] in (SAME, DIFFERENT_ASPECT, REPLACES):
                    fresh[key_of[id(p)]] = v
                    rows.append((key_of[id(p)], v[0], v[1], judge_id))
            if rows:
                if keep is not None:
                    keep.extend(rows)
                else:
                    self._store.put_revision_verdicts(rows)

        self._ask_revisions(ask, workers=workers, skip_failed=skip_failed, progress=progress,
                            on_batch=save)
        if skip_failed:
            _log.info("claims: revision sweep — %d pair(s): %d kept from earlier runs, %d asked",
                      len(pairs), len(pairs) - len(ask), len(ask))
        out: list[tuple[str, str] | None] = []
        for k in keys:
            if k in kept:
                out.append(kept[k][:2])
                if judged is not None:
                    judged.append(kept[k][2])
            else:
                out.append(fresh.get(k))
                if judged is not None:
                    judged.append(today if k in fresh else None)
        if skip_failed and keep is None:
            self._store.prune_revision_verdicts(judge_id)
        return out

    def _ask_revisions(self, pairs: list[RevisionPair], *, workers: int = 1,
                       skip_failed: bool = False, progress: _EntityProgress | None = None,
                       on_batch=None) -> list[tuple[str, str] | None]:
        """The judge's verdict for each pair, in order, asked in batches that fit one call
        (`revision_batches`), `workers` batches at a time.

        With `skip_failed`, a batch whose call raises `ClaudeError` yields None for each of its
        pairs instead of raising. With more than one batch at a time, each call's usage is
        replayed onto this thread in batch order and the first failing batch's error is raised,
        as when they were asked one after another; batches not yet started are cancelled."""
        ask = getattr(self._judge, "revision_verdicts", numeric_revision_verdicts)
        batches = revision_batches(pairs)
        if progress is not None and batches:
            progress.start("revision", len(batches), "batches")

        def one(batch: list[RevisionPair]) -> list[tuple[str, str] | None]:
            fb = progress.fallback if progress is not None else None
            try:
                with self._judge_slots:
                    out = list(ask(batch))
                if len(out) != len(batch):
                    # A reply of the wrong length cannot be matched to its pairs: none counts.
                    _log.warning("claims: revision reply gave %d verdict(s) for %d pair(s); none "
                                 "used this run", len(out), len(batch))
                    out = [None] * len(batch)
                if fb is not None:
                    fb.succeeded()
            except ClaudeError as exc:
                if skip_failed:
                    _log.warning("claims: revision batch of %d pair(s) failed, skipped this run: %s",
                                 len(batch), str(exc)[:200])
                elif fb is None or not fb.let_go(exc, "revision"):
                    raise
                out = [None] * len(batch)
            if progress is not None:
                progress.step()
            return out

        if workers <= 1 or len(batches) <= 1:
            results = []
            for b in batches:
                results.append(one(b))
                if on_batch is not None:
                    on_batch(b, results[-1])
            return [v for r in results for v in r]

        def pooled(batch: list[RevisionPair]):
            reset_usage()
            try:
                return one(batch), drain_usage(), None
            except BaseException as exc:  # noqa: BLE001 — re-raised below, in batch order
                return None, drain_usage(), exc

        ex = ThreadPoolExecutor(max_workers=min(workers, len(batches)),
                                thread_name_prefix="revision")
        try:
            futures = [ex.submit(pooled, b) for b in batches]
            out: list[tuple[str, str] | None] = []
            for b, f in zip(batches, futures):
                verdicts, usage, exc = f.result()
                replay_usage(usage)
                if exc is not None:
                    raise exc
                if on_batch is not None:
                    on_batch(b, verdicts)
                out.extend(verdicts)
            return out
        finally:
            ex.shutdown(wait=True, cancel_futures=True)

    def _upgrade_to_ordered(self, new: _ClaimState, old: _ClaimState, result: _EntityResult,
                            basis: str) -> None:
        """An earlier pass saw this pair disagree but could not order it, so it left both sides
        contested and wrote no SUPERSEDES. The lineage supplies the order.

        The CONTRADICTS edge stands as written; only the SUPERSEDES direction is added."""
        if old.superseded or not self._authority_ok(new, old):
            return
        old.superseded = True
        new.live_contradictions = max(0, new.live_contradictions - 1)  # the winner is settled
        result.edges.append(Edge(type=EdgeType.SUPERSEDES, src=new.node.node_id,
                                 dst=old.node.node_id, strength=Strength.HIGH, provenance=basis))
        result.supersedes_edges += 1

    def _lineage_between(self, newer_docs: frozenset[str], older_docs: frozenset[str]):
        """The lineage saying some document in `newer_docs` revises some document in `older_docs`,
        or None. Sets rather than single ids because a claim may rest on several notes."""
        for n in newer_docs:
            for o in older_docs:
                lin = self._lineage.get((n, o))
                if lin is not None:
                    return lin
        return None

    def _adjudicate_across_types(self, states: list[_ClaimState], result: _EntityResult,
                                 progress: _EntityProgress | None = None) -> None:
        """Second pass: contradictions between claims of different note-types on the same entity.

        The first pass clusters by (entity, note-type), so a value stated under two note-type
        labels (a dose in a `dosing` note and in a `trial_result` note) is never compared there.

        Judges the propositions already built, not the notes behind them, and fires only for an
        entity with claims under two or more note-types. Pairs within one note-type are skipped;
        the first pass already ruled on them.

        More than `_chunk_size()` claims are judged in chunks, in text order (claims have no
        vectors yet), so similarly worded claims meet; a chunk holding one note-type is skipped.
        The chunks are asked at once (`_judged_chunks`) and their replies applied in chunk order,
        so the edges are those of asking them one after another."""
        if len({s.note_type for s in states}) < 2 or len(states) < 2:
            return
        by_id = {s.node.node_id: s for s in states}
        size = _chunk_size()
        nodes = [s.node for s in states]
        chunks = [nodes] if len(nodes) <= size else _chunks(sorted(nodes, key=_text_key), size)
        seen: set[frozenset[str]] = set()
        asked = [c for c in chunks if len({by_id[n.node_id].note_type for n in c}) >= 2]
        if progress is not None:
            progress.start("cross-type", len(asked))
        for chunk, judgment in zip(asked, self._judged_chunks(asked, progress)):
            # The judge may re-group the claims, so map its claim indices back via support ids.
            members: list[list[_ClaimState]] = [
                [by_id[nid] for nid in _match_ids(spec.support_note_ids, by_id)[0]]
                for spec in judgment.claims
            ]
            for i, j in judgment.contradictions:
                if i >= len(members) or j >= len(members):
                    continue
                for a in members[i]:
                    for b in members[j]:
                        if a.note_type == b.note_type or a is b:
                            continue  # the within-type pass already ruled on this pair
                        key = frozenset((a.node.node_id, b.node.node_id))
                        if key in seen:
                            continue
                        seen.add(key)
                        result.edges.extend(self._adjudicate_pair(a, b, result))

    def _score_confidence(self, states: list[_ClaimState]) -> None:
        """Confidence and contested per claim, via the profile heuristic. Runs after all
        adjudication passes, so a claim contradicted by any pass is scored as contested."""
        for s in states:
            conf = self._profile.compute_confidence(
                ConfidenceInputs(
                    support_count=s.agg["support"],
                    contradiction_count=s.live_contradictions,
                    authorities=s.agg["authorities"],
                    superseded=s.superseded,
                )
            )
            s.node.confidence = conf.confidence
            s.node.contested = conf.contested

    def _order_supersedence(self, a: _ClaimState, b: _ClaimState, *, lineage_ordered: bool = False):
        """Return (newer, older) if the newer claim confidently supersedes the
        older, else (None, None).

        SUPERSEDES fires only when: (1) one claim's valid_time is strictly after the other's
        (overlapping intervals do not order); (2) both dates clear the confidence gate; (3) the
        newer is at least as authoritative. Otherwise the contradiction stays live/contested.
        A profile can also say that two dates in some roles do not order claims on their own
        (`DateRules.no_date_order_supersedes_roles`).

        `lineage_ordered` says `a` comes from a document and `b` from that document's earlier
        version. The lineage replaces gates (1) and (2), which guard against unreliable dates;
        the authority check (3) still applies."""
        if lineage_ordered:
            new, old = a, b
            return (new, old) if self._authority_ok(new, old) else (None, None)
        a_vt, b_vt = a.agg["valid_time"], b.agg["valid_time"]
        if a_vt is None or b_vt is None:
            return None, None  # cannot order without both dates
        if a_vt.is_after(b_vt):
            new, old = a, b
        elif b_vt.is_after(a_vt):
            new, old = b, a
        else:
            return None, None  # overlap / not strictly ordered -> no supersession
        no_order = self._profile.effective_date_rules().no_date_order_supersedes_roles
        if new.agg["valid_time"].role in no_order and old.agg["valid_time"].role in no_order:
            return None, None  # the profile says these dates do not order claims on their own
        if not (self._date_gate_ok(new.agg["valid_time"]) and self._date_gate_ok(old.agg["valid_time"])):
            return None, None  # dates too weak to drive a hard edge
        if self._authority_ok(new, old):  # newer and at least as authoritative supersedes
            return new, old
        return None, None

    @staticmethod
    def _authority_ok(new: _ClaimState, old: _ClaimState) -> bool:
        """The newer claim must be at least as authoritative as the one it would displace. Shared
        by date-ordered and lineage-ordered supersession."""
        new_auth = max((ORDINAL_RANK[x] for x in new.agg["authorities"]), default=0)
        old_auth = max((ORDINAL_RANK[x] for x in old.agg["authorities"]), default=0)
        return new_auth >= old_auth

    @staticmethod
    def _date_gate_ok(vt: TemporalValue) -> bool:
        """The confidence/precision gate for a hard temporal edge: a low-confidence
        date (e.g. the metadata floor) is too weak to justify SUPERSEDES. Precision
        is already handled by interval overlap (a coarse date overlaps and so won't
        be `is_after` another in range), so the gate here is on confidence."""
        return ORDINAL_RANK[vt.confidence] >= ORDINAL_RANK[Ordinal.MEDIUM]

    def _make_claim(self, claim_id: str, proposition: str, entity_id: str, anchor_ref) -> Node:
        refs = []
        if anchor_ref is not None:
            refs = [
                EntityRef(
                    surface=anchor_ref.surface,
                    entity_type=anchor_ref.entity_type,
                    entity_id=entity_id,
                    resolution=anchor_ref.resolution or ResolutionMethod.ALIAS,
                )
            ]
        return Node(
            node_id=claim_id,
            tier=Tier.DERIVED,
            type="claim",
            title=proposition[:60],
            body=proposition,
            proposition=proposition,
            entity_refs=refs,
        )

    def _source_of(self, note: Node, store: KnowledgeStore | None = None) -> Source | None:
        if note.source_provenance is None:
            return None
        return (store or self._store).get_source(note.source_provenance.doc_id)
