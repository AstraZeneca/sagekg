"""Query and the compounding loop.

Retrieval is FTS5 keyword search over the prose `body` of stored nodes plus
structured store queries — never a raw-document re-read or an analytics query
(the numbers are in the prose the agent reads). When the store holds node vectors
(`ekg.embed`, `EKG_EMBED_MODEL`), retrieval is hybrid: keyword and vector
rankings are fused by reciprocal rank (RRF). Without vectors or an embedder it is
keyword-only.

A synthesized answer can be filed back as derived knowledge, in the same tier as
pages, with provenance = the nodes it used (`derived_from` edges).
When those underlying nodes change, the answer is invalidated (`is_answer_stale`)
and recomputed. Corrections flow into the store and persist across regeneration.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, Protocol

import numpy as np

from ..core import (
    LINEAGE_DECLARED,
    Edge,
    EdgeType,
    Node,
    SourceLineage,
    Strength,
    Tier,
    content_version,
    note_card,
    source_card,
)
from ..embed import embed_nodes, embed_query
from ..llm import call_claude
from ..store import KnowledgeStore, SearchHit
from . import guardrails as gr
from .documents import document_anchor, document_notes
from .last_seen import declared_replacements, last_seen

ANSWER_PROMPT_VERSION = "answer@1"


@dataclass
class GuardConfig:
    """Toggle and tune the query-stage hallucination guardrails.

    `enabled=True` by default; an unguarded answer is opted into with CLI `--no-guard` or
    `GuardConfig(enabled=False)`. Each layer is independently switchable.

      L0 retrieval hygiene   — rank query terms by corpus IDF; search on the informative ones only
      L1 context gate        — refuse pre-LLM if no informative term appears in the retrieved context
                               and (with vectors) no node's cosine stands out from the store's
      L2 grounded prompt     — the GroundedAnswerLLM (provenance-bounded, numbered-context prompt)
      L3 grounding verify    — GroundingVerifier decomposes+checks each claim's entailment
      L4 citation binding    — deterministic number-in-cited-body check; footer = only used nodes
      policy: refuse the whole answer if faithfulness < `min_faithfulness`; else caveat/strip.

    `record_state` (off by default) adds, for each identifier the question names, that record's
    current claims from its most recent document (`_record_state_claims`), so a question about a
    named record sees what its latest version states.
    """

    enabled: bool = True
    l0_retrieval_hygiene: bool = True
    l1_context_gate: bool = True
    l2_grounded_prompt: bool = True
    l3_verify: bool = True
    l4_citation_binding: bool = True
    record_state: bool = False     # add each named record's claims from its latest document (`_record_state_claims`)
    min_faithfulness: float = 0.5  # below this → replace with a grounded refusal
    df_ratio_max: float = 0.30     # L0: drop tokens appearing in >30% of nodes
    settings: str | None = None    # CLAUDE_SETTINGS path for the verifier's call


class AnswerLLM(Protocol):
    def synthesize(self, question: str, contexts: list[str]) -> str: ...


class SimpleAnswerLLM:
    """A real deterministic synthesizer (no LLM) for offline/tests."""

    def synthesize(self, question: str, contexts: list[str]) -> str:
        body = "\n".join(f"- {c}" for c in contexts)
        return f"## {question}\n\nBased on the wiki:\n{body}"


class ClaudeAnswerLLM:
    """Production QUERY-tier answer synthesis via the `claude` CLI."""

    def __init__(self, *, settings: str | None = None) -> None:
        self._settings = settings

    def synthesize(self, question: str, contexts: list[str]) -> str:
        joined = "\n\n".join(contexts)
        return call_claude(
            f"Question: {question}\n\nWiki context:\n{joined}\n\n"
            "Answer in cited prose, synthesizing across the context. Numbers stay in prose.",
            tier="QUERY",
            settings=self._settings,
        )


class GroundedAnswerLLM:
    """L2 — provenance-bounded synthesis: numbered context + strict 'answer only from context, else
    say so, cite [n], no outside knowledge' instructions. Same QUERY tier as ClaudeAnswerLLM,
    different prompt. Implements the AnswerLLM Protocol."""

    def __init__(self, *, settings: str | None = None) -> None:
        self._settings = settings

    def synthesize(self, question: str, contexts: list[str]) -> str:
        return call_claude(
            gr.build_grounded_prompt(question, contexts),
            tier="QUERY",
            settings=self._settings,
        )


@dataclass
class SemanticScores:
    """The question's cosine against every vector in the store, in one model's space."""

    model: str
    node_ids: list[str]
    scores: np.ndarray     # float32, parallel to node_ids


def semantic_scores(store: KnowledgeStore, question: str) -> SemanticScores | None:
    """Embed `question` and score it against all stored vectors. None when embedding is off,
    the store has no vectors in the embedder's space, or the embed call failed."""
    q = embed_query(question)
    if q is None:
        return None
    model, vec = q
    ids, scores = store.vector_scores(model, vec)
    return SemanticScores(model=model, node_ids=ids, scores=scores) if ids else None


_RRF_K = 60  # the reciprocal-rank-fusion constant of Cormack et al. (2009); not tuned here


def retrieve(store: KnowledgeStore, question: str, *, limit: int = 8,
             semantic: "SemanticScores | None | Literal['auto']" = "auto",
             anchors: "list[str] | tuple[str, ...]" = ()) -> list[SearchHit]:
    """Keyword (BM25) retrieval over stored prose, fused with vector retrieval when the store has
    vectors and with one phrase search per anchor; pages ranked first.

    `semantic="auto"` embeds `question` itself; a caller that already has the scores (the
    guarded path embeds the raw question, while `question` here is the L0 term string) passes
    them, and `None` forces keyword-only. `anchors` are the names the question mentions
    (`guardrails.question_anchors`), each searched as a phrase, so a named entity is found even
    when rarer words in the question outrank it in the BM25 search. With more than one ranking,
    the top `limit` of each is fused by `sum 1/(60 + rank)` and cut back to `limit`; the fused
    score replaces the BM25 score."""
    hits = store.search(question, limit=limit)
    rankings: list[list[Node | None]] = [[h.node for h in hits]]
    rankings += [[h.node for h in store.search_phrase(a, limit=limit)] for a in anchors]
    sem = semantic_scores(store, question) if semantic == "auto" else semantic
    if sem is not None and sem.node_ids:
        k = min(limit, len(sem.node_ids))
        part = np.argpartition(-sem.scores, k - 1)[:k]     # top k of N without a full sort
        order = part[np.argsort(-sem.scores[part], kind="stable")]
        # A vector whose node is gone keeps its rank slot.
        rankings.append([store.get_node(sem.node_ids[int(i)]) for i in order])
    if len(rankings) > 1:
        fused: dict[str, float] = {}
        nodes: dict[str, Node] = {}
        for ranking in rankings:
            for rank, node in enumerate(ranking, 1):
                if node is None:
                    continue
                fused[node.node_id] = fused.get(node.node_id, 0.0) + 1.0 / (_RRF_K + rank)
                nodes.setdefault(node.node_id, node)
        top = sorted(fused, key=lambda nid: -fused[nid])[:limit]
        hits = [SearchHit(node=nodes[nid], score=fused[nid]) for nid in top]
    hits.sort(key=lambda h: (0 if h.node.type == "page" else 1, -h.score))
    return hits


_MAX_CONTEXT_PAGES = 5
_MAX_CONTEXT_PAGES_NAMED = 8  # the page cap when the question names or joins more entities than `_MAX_CONTEXT_PAGES`
_MIN_ENTITY_SUPPORT = 2  # a page joins context only if >= this many hits anchor on its entity
_MAX_ADJUDICATION_ADDS = 4  # cap on nodes added by the adjudication closure
_ASPECT_CLAIMS_PER_ENTITY = 3  # claims of a named entity that join context (see `_aspect_claims`)
_RECORD_STATE_CLAIMS = 4  # claims from a named record's latest document (see `_record_state_claims`)
_MAX_JOINED_ENTITIES = 3  # entities joined to a multi-name question (see `joined_entities`)


def _aspect_claims(store: KnowledgeStore, entity_id: str, words: list[str],
                   k: int = _ASPECT_CLAIMS_PER_ENTITY, *, replaced: dict | None = None) -> list[Node]:
    """The claims of a named entity that are about what the question asks: the claims its page
    was built from, ranked by how many of the question's words they contain, a current claim
    before a superseded one. Claims sharing no such word are not taken.

    Words are weighed by their IDF over this entity's own claims, not the whole store: a word in
    every one of them ("the", the entity's name) weighs nothing, while a word common across the
    store ("status") may be exactly the aspect asked about.

    A page summarizes; the claims under it carry each value with its ruling (superseded,
    contested) and the claims it replaced. Retrieval ranks by prose and rarely reaches them, so
    the named entity's relevant claims join the context directly, and the adjudication closure
    then adds what they replaced."""
    want = gr._unique([w for w in words if len(w) >= 3])
    if not want:
        return []
    claims: list[tuple[Node, set[str]]] = []
    for e in store.get_edges(src=f"page_{entity_id}", type=EdgeType.DERIVED_FROM):
        node = store.get_node(e.dst)
        if node is not None and node.type == "claim":
            claims.append((node, set(gr._tokens(f"{node.proposition or ''} {node.body}"))))
    if not claims:
        return []
    seen = last_seen(store, [node for node, _ in claims], replaced=replaced)
    n = len(claims)
    weight = {w: math.log((n + 1) / (sum(1 for _, toks in claims if w in toks) + 1)) for w in want}
    scored: list[tuple[float, int, str, Node]] = []
    for node, toks in claims:
        score = sum(weight[w] for w in want if w in toks)
        if score <= 1e-9:
            continue
        replaced = 1 if node.node_id in seen or store.get_edges(dst=node.node_id, type=EdgeType.SUPERSEDES) else 0
        scored.append((-score, replaced, node.node_id, node))
    scored.sort(key=lambda x: x[:3])
    return [n for *_, n in scored[:k]]


def _record_state_claims(store: KnowledgeStore, entity_id: str, words: list[str],
                         k: int = _RECORD_STATE_CLAIMS, *, replaced: dict | None = None) -> list[Node]:
    """The claims of a named record that rest on its most recent document and are about what is
    asked: a record's latest version states its current fields, and those claims are what the
    question about it needs.

    Retrieval ranks by prose, so among the dozens of claims a record's revisions produced (each
    estimate, each correction) the one from the latest version need not surface. This finds the
    latest document among the documents the entity's claims rest on (by valid time), keeps the
    current claims (not superseded) that rest on it, and ranks them by the question's words as
    `_aspect_claims` does. Claims sharing no such word are not taken."""
    want = gr._unique([w for w in words if len(w) >= 3])
    if not want:
        return []
    claims = [n for n in store.get_nodes_for_entity(entity_id) if n.type == "claim"]
    if not claims:
        return []
    dated: dict[str, object] = {}

    def doc_date(doc_id: str):
        if doc_id not in dated:
            src = store.get_source(doc_id)
            vt = src.valid_time if src is not None else None
            dated[doc_id] = vt.start if vt is not None and vt.start is not None else None
        return dated[doc_id]

    docs_of = {c.node_id: store.claim_documents(c.node_id) for c in claims}
    dates = [d for ds in docs_of.values() for doc in ds if (d := doc_date(doc)) is not None]
    if not dates:
        return []
    latest = max(dates)
    seen = last_seen(store, claims, docs=docs_of, replaced=replaced)
    current = [c for c in claims
               if any(doc_date(doc) == latest for doc in docs_of[c.node_id])
               and c.node_id not in seen
               and not store.get_edges(dst=c.node_id, type=EdgeType.SUPERSEDES)]
    toks = {c.node_id: set(gr._tokens(f"{c.proposition or ''} {c.body}")) for c in claims}
    n = len(claims)
    weight = {w: math.log((n + 1) / (sum(1 for t in toks.values() if w in t) + 1)) + 1e-6 for w in want}
    scored = sorted(((-sum(weight[w] for w in want if w in toks[c.node_id]), c.node_id, c)
                     for c in current), key=lambda x: x[:2])
    return [c for score, _, c in scored if score < -1e-9][:k]


def joined_entities(store: KnowledgeStore, named: list[list[str]],
                    k: int = _MAX_JOINED_ENTITIES) -> list[str]:
    """For a question naming two or more entities: the subjects of the documents that mention
    all of them, most shared documents first. `named` holds each anchor's entity ids (one
    anchor can resolve to several).

    A question about a drug in a condition is about the records that involve both; those records
    name neither in their own title, so retrieval on the two names misses them."""
    groups = [g for g in named if g]
    if len(groups) < 2:
        return []
    doc_sets = []
    for g in groups:
        docs: set[str] = set()
        for eid in g:
            docs |= store.entity_documents(eid)
        doc_sets.append(docs)
    shared = set.intersection(*doc_sets)
    if not shared:
        return []
    subjects = store.document_subjects()
    own = {eid for g in groups for eid in g}
    count: dict[str, int] = {}
    for d in shared:
        s = subjects.get(d)
        if s and s[0] not in own:
            count[s[0]] = count.get(s[0], 0) + 1
    return sorted(count, key=lambda e: (-count[e], e))[:k]


def _adjudication_nodes(store: KnowledgeStore, nodes: list[Node],
                        first: "list[Node] | tuple[Node, ...]" = ()) -> list[Node]:
    """The counterpart of every `supersedes`/`contradicts` edge touching a context node.

    Retrieval ranks by prose similarity and cannot see a ruling, so it often returns only one
    side of a superseded or contradicted pair. This closure adds the other side so the model
    sees the pair.

    Each context node is first lifted to its claim rung (`supports` up from a note,
    `derived_from` down from a page), since `supersedes`/`contradicts` edges join claims. Both
    edge types are then followed in both directions, and both endpoints are added. Labelling
    happens in `_carded_contexts`, not here.

    Returns nodes for the caller to append, so existing context items keep their bracket index.
    Capped at `_MAX_ADJUDICATION_ADDS`. The nodes in `first` are walked before the rest, so the
    cap is spent on the counterparts of the claims the question is about, not on whichever claims
    a page happens to be built from."""
    have = {n.node_id for n in nodes}
    frontier: list[str] = [n.node_id for n in first]
    for n in nodes:
        frontier.append(n.node_id)
        # lift to the claim rung: up from a note's `supports`, down from a page's `derived_from`.
        lift = (EdgeType.SUPPORTS if n.tier is Tier.PRIMARY else EdgeType.DERIVED_FROM)
        frontier.extend(e.dst for e in store.get_edges(src=n.node_id, type=lift))
    out: list[Node] = []
    seen_frontier: set[str] = set()
    for nid in frontier:
        if nid in seen_frontier:
            continue
        seen_frontier.add(nid)
        for etype in (EdgeType.SUPERSEDES, EdgeType.CONTRADICTS):
            edges = (store.get_edges(src=nid, type=etype)
                     + store.get_edges(dst=nid, type=etype))
            for e in edges:
                for other in (e.src, e.dst):
                    if other in have or len(out) >= _MAX_ADJUDICATION_ADDS:
                        continue
                    node = store.get_node(other)
                    if node is None:
                        continue  # dangling edge — `lint`'s problem, not the answer's
                    have.add(other)
                    out.append(node)
    return out


def _context_nodes(store: KnowledgeStore, hits: list[SearchHit],
                   anchored: "list[str] | tuple[str, ...]" = (),
                   aspect: "list[Node] | tuple[Node, ...]" = (),
                   documents: "list[Node] | tuple[Node, ...]" = ()) -> list[Node]:
    """Assemble the LLM context from retrieval hits, page-primary.

    Keeps every retrieved node and adds the entity page each hit is about (deduped), so context
    is a superset of the raw hits. On a store without pages this adds nothing.

    A page is promoted only if its anchor entity (`entity_refs[0]`) is supported by at least
    `_MIN_ENTITY_SUPPORT` hits. Consensus is used instead of a BM25 score threshold because
    scores are not comparable across queries. `_MAX_CONTEXT_PAGES` caps the pages added.

    The pages of `anchored` entities (the ones the question names, `guardrails.question_anchors`,
    and the ones joined to them, `joined_entities`) join first and need no consensus: the question
    asked about them. When there are more of them than `_MAX_CONTEXT_PAGES`, the cap rises to one
    page per such entity, up to `_MAX_CONTEXT_PAGES_NAMED`. `aspect` are those entities' claims
    about what is asked (`_aspect_claims`).

    `documents` are the notes a document anchor adds (`documents.document_notes`); one that is
    also a raw hit keeps its raw-hit place.

    Order: pages first (anchored, then rank order), then the aspect claims, then the document
    anchor's notes, then the raw hits,
    then the adjudication closure (`_adjudication_nodes`, walked from the aspect claims first)
    — each node once."""
    support: dict[str, int] = {}
    for h in hits:
        if h.node.entity_refs and h.node.entity_refs[0].entity_id:
            e = h.node.entity_refs[0].entity_id
            support[e] = support.get(e, 0) + 1
    out: list[Node] = []
    seen: set[str] = set()
    seen_entities: set[str] = set()
    pages: list[Node] = []
    cap = max(_MAX_CONTEXT_PAGES, min(len(anchored), _MAX_CONTEXT_PAGES_NAMED))
    for eid in anchored:
        if len(pages) >= cap:
            break
        pg = store.get_node(f"page_{eid}")
        if eid not in seen_entities and pg is not None and pg.type == "page":
            seen_entities.add(eid)
            seen.add(pg.node_id)
            pages.append(pg)
    for h in hits:  # rank order → most-relevant entity's page promoted first
        if len(pages) >= cap:
            break
        ref = h.node.entity_refs[0] if h.node.entity_refs else None
        if ref is None or not ref.entity_id or ref.entity_id in seen_entities:
            continue
        seen_entities.add(ref.entity_id)
        if support.get(ref.entity_id, 0) < _MIN_ENTITY_SUPPORT:
            continue  # weak/scattered match — no consensus, don't inject a whole page
        # Direct lookup by the generator's deterministic id (`page_<entity_id>`), rather than
        # get_nodes_for_entity, which hydrates every node of the entity.
        pg = store.get_node(f"page_{ref.entity_id}")
        if pg is not None and pg.type == "page" and pg.node_id not in seen:
            seen.add(pg.node_id)
            pages.append(pg)
    out.extend(pages)
    for n in aspect:
        if n.node_id not in seen:
            seen.add(n.node_id)
            out.append(n)
    hit_ids = {h.node.node_id for h in hits}
    for n in documents:
        if n.node_id not in seen and n.node_id not in hit_ids:
            seen.add(n.node_id)
            out.append(n)
    for h in hits:  # then the raw hits, skipping any page already added
        if h.node.node_id not in seen:
            seen.add(h.node.node_id)
            out.append(h.node)
    # Last, so every item above keeps its index: the other side of any ruled disagreement.
    out.extend(_adjudication_nodes(store, out, first=aspect))
    return out


def _note_closure(store: KnowledgeStore, node: Node) -> list[Node]:
    """The primary notes a derived node was built from — walk `derived_from` down to
    tier=primary (page -> claims -> notes). The exact provenance basis, not the entity-wide
    note set. A primary node is its own closure."""
    if node.tier is Tier.PRIMARY:
        return [node]
    out: dict[str, Node] = {}
    frontier = [node.node_id]
    seen: set[str] = set()
    while frontier:
        nid = frontier.pop()
        if nid in seen:
            continue
        seen.add(nid)
        for e in store.get_edges(src=nid, type=EdgeType.DERIVED_FROM):
            dst = store.get_node(e.dst)
            if dst is None:
                continue
            if dst.tier is Tier.PRIMARY:
                out[dst.node_id] = dst
            else:
                frontier.append(dst.node_id)
    return list(out.values())


def _provenance_notes(store: KnowledgeStore, context: list[Node]) -> list[Node]:
    """The primary notes the answer was built from: the `derived_from` note-closure of each
    node in the LLM context. A page contributes only the notes it was synthesized from; a
    primary note contributes itself. Used for the Sources footer and as the staleness basis,
    so a change to any of these notes makes `is_answer_stale` fire without a page regen."""
    notes: dict[str, Node] = {}
    for node in context:
        for n in _note_closure(store, node):
            notes[n.node_id] = n
    return list(notes.values())


def answer_node_id(question: str) -> str:
    return "answer_" + hashlib.sha1(question.strip().lower().encode("utf-8")).hexdigest()[:12]


def file_answer(
    store: KnowledgeStore,
    profile_version: str | None,
    question: str,
    answer_text: str,
    used: list[Node],
) -> Node:
    """Persist an answer as a derived node + provenance edges (the compounding tier)."""
    nid = answer_node_id(question)
    node = Node(
        node_id=nid,
        tier=Tier.DERIVED,
        type="page",
        title=question,
        summary=answer_text[:200],
        body=answer_text,
        entity_refs=[],  # anchorless -> not an entity page; invalidated by endpoint versions
        prompt_version=ANSWER_PROMPT_VERSION,
        profile_version=profile_version,
        updated_at=datetime.now(timezone.utc),
    )
    store.delete_node(nid)
    store.add_nodes([node], vectors=embed_nodes([node]))
    store.add_edges(
        [
            Edge(
                type=EdgeType.DERIVED_FROM,
                src=nid,
                dst=u.node_id,
                strength=Strength.MEDIUM,
                consumed_version=u.version,
            )
            for u in used
        ]
    )
    return node


def is_answer_stale(store: KnowledgeStore, node: Node) -> bool:
    """A derived answer is stale if any node it was built from changed or vanished."""
    for e in store.get_edges(src=node.node_id, type=EdgeType.DERIVED_FROM):
        endpoint = store.get_node(e.dst)
        if endpoint is None or endpoint.version != e.consumed_version:
            return True
    return False


_CITE = re.compile(r"\[(\d+)\]")


def _cited(text: str, n: int) -> list[int]:
    """The context items the answer cites (`[k]`), in order of first use, within 1..n."""
    out: list[int] = []
    for m in _CITE.finditer(text):
        k = int(m.group(1))
        if 1 <= k <= n and k not in out:
            out.append(k)
    return out


def _doc_line(store: KnowledgeStore, doc_id: str, pages: set, indent: str) -> str:
    """One document as a footer line: name, pages, link, and how many copies of it there are."""
    src = store.get_source(doc_id)
    name = src.filename if src else doc_id
    pg = f" (p. {', '.join(str(p) for p in sorted(pages))})" if pages else ""
    link = f" <{src.source_url}>" if src and src.source_url else ""
    copies = store.copies_of(src.work_id) if src and src.work_id else []
    return f"{indent}- {name} [{doc_id}]{pg}{link}" + (f" · {len(copies)} copies" if len(copies) > 1 else "")


def _cited_footer(store: KnowledgeStore, cited: list[tuple[int, Node]], used: list[Node],
                  flagged: set[int]) -> str:
    """The Sources footer for a cited answer: one entry per citation `[k]`, in the answer's order.
    A cited note gives its document and page; a cited claim or page gives the documents it was
    built from that its SOURCE line named (`_MAX_DERIVED_CARDS`), with how many there are in all.
    A citation whose figures the number check could not find in its source is marked. One last
    line counts everything the answer rests on (`used`, the staleness basis)."""
    lines = ["\n\nSources (cited):"]
    for k, node in cited:
        if node.tier is Tier.PRIMARY:
            prov = node.source_provenance
            if prov is None:
                continue
            line = _doc_line(store, prov.doc_id, {prov.page} if prov.page is not None else set(), "")
            lines.append(f"  [{k}] note {line[2:]}")
        else:
            notes = _note_closure(store, node)
            by_doc: dict[str, set] = {}
            for nt in notes:
                pv = nt.source_provenance
                if pv is None:
                    continue
                by_doc.setdefault(pv.doc_id, set())
                if pv.page is not None:
                    by_doc[pv.doc_id].add(pv.page)
            label = " ".join((node.proposition or node.title or node.body or "").split())[:90]
            shown = list(by_doc)[:_MAX_DERIVED_CARDS]
            lines.append(f"  [{k}] {node.type} \"{label}\" · {len(shown)} of {len(by_doc)} supporting "
                         f"document(s):")
            lines.extend(_doc_line(store, d, by_doc[d], "      ") for d in shown)
        if k in flagged:
            lines.append(f"      ⚠ figures not found in its source")
    docs = {n.source_provenance.doc_id for n in used if n.source_provenance}
    lines.append(f"  Context: the answer rests on {len(used)} note(s) from {len(docs)} document(s).")
    return "\n".join(lines)


#: How many other locations of one file the footer links before saying how many more there are.
_MAX_OTHER_LOCATIONS = 3


def _sources_footer(store: KnowledgeStore, used: list[Node]) -> str:
    """A 'Sources' footer listing the distinct documents the answer was built from.
    Maps each used note's `source_provenance.doc_id` -> the Source's filename, groups pages per
    doc, and gives the document's web link when it has one (`Source.source_url`). Copies of one
    file (`Source.work_id`) are one line: the cited copy, how many copies there are, and the
    other copies' links."""
    by_doc: dict[str, set] = {}
    for n in used:
        prov = n.source_provenance
        if prov is None:
            continue
        by_doc.setdefault(prov.doc_id, set())
        if prov.page is not None:
            by_doc[prov.doc_id].add(prov.page)
    if not by_doc:
        return ""
    srcs = {d: store.get_source(d) for d in by_doc}
    groups: dict[str, list[str]] = {}
    for d in sorted(by_doc):
        w = srcs[d].work_id if srcs[d] and srcs[d].work_id else f"doc:{d}"
        groups.setdefault(w, []).append(d)
    lines = [f"\n\nSources ({len(used)} notes from {len(groups)} document(s)):"]
    for key, docs in sorted(groups.items(), key=lambda kv: kv[1][0]):
        doc_id = docs[0]
        src = srcs[doc_id]
        name = src.filename if src else doc_id
        pages = set().union(*(by_doc[d] for d in docs))
        pg = f" (p. {', '.join(str(p) for p in sorted(pages))})" if pages else ""
        link = f" <{src.source_url}>" if src and src.source_url else ""
        copies = store.copies_of(src.work_id) if src and src.work_id else []
        more = f" · {len(copies)} copies" if len(copies) > 1 else ""
        lines.append(f"  - {name} [{doc_id}]{pg}{link}{more}")
        others = [d for d in copies if d != doc_id]
        urls: list[str] = []
        for d in others:                       # a file can have hundreds of copies: read a few
            o = store.get_source(d)
            if o and o.source_url:
                urls.append(o.source_url)
            if len(urls) == _MAX_OTHER_LOCATIONS:
                break
        if urls:
            rest = len(others) - len(urls)
            lines.append("    also at " + ", ".join(f"<{u}>" for u in urls)
                         + (f" and {rest} more" if rest > 0 else ""))
    return "\n".join(lines)


_REFUSAL = "The SAGE knowledge base contains no evidence to answer this."

#: How many source cards a derived node's SOURCE line names before summarizing the rest. The
#: total document count is always stated.
_MAX_DERIVED_CARDS = 4


def _derived_card(store: KnowledgeStore, node: Node) -> str:
    """The SOURCE line for a derived node (claim, page): the documents its `derived_from` closure
    rests on, carded by the same `core.source_card` a primary note gets.

    A derived node has no `source_provenance`; this gives the model the documents behind it so
    it can attribute the statement. The closure is `_note_closure`, the same basis the Sources
    footer and staleness use. Cards are joined by `; ` and the note/document counts are stated,
    which marks the statement as cross-source. Returns "" when the closure reaches no source
    (e.g. an answer node filed back by `file_answer`)."""
    notes = _note_closure(store, node)
    doc_ids: list[str] = []
    seen: set[str] = set()
    for n in notes:
        d = n.source_provenance.doc_id if n.source_provenance else None
        if d and d not in seen:
            seen.add(d)
            doc_ids.append(d)
    cards = [c for c in (source_card(store.get_source(d)) for d in doc_ids) if c]
    if not cards:
        return ""
    shown = cards[:_MAX_DERIVED_CARDS]
    more = len(cards) - len(shown)
    tail = f"; and {more} further document(s)" if more else ""
    return (f"synthesized from {len(notes)} note(s) in {len(cards)} document(s): "
            + "; ".join(shown) + tail)


def _carded_contexts(store: KnowledgeStore, nodes: list[Node], *, replaced: dict | None = None,
                     lines: dict[str, str] | None = None) -> list[str]:
    """Each context item as `SOURCE: <card>` + the node's prose, prefixed by its adjudicated STATUS.

    The card tells the model which document a value came from, when, and with what authority,
    so it can weigh disagreeing values. It is the same string the store indexes
    (`core.source_card`). A derived node (claim, page) is carded from its `derived_from`
    closure — see `_derived_card`.

    STATUS carries rulings already in the store: superseded (a `supersedes` edge and its basis),
    not in the latest document (only documents declared replaced state the claim, `last_seen`),
    revised (the source document has a later revision), or contested. All are computed
    upstream; no judgment is made here.

    `lines` (node_id -> line) are put first in their node's item: why a document anchor's note
    is there (`documents.document_notes`)."""
    superseded = _superseded_ids(store, nodes)
    gone = last_seen(store, [n for n in nodes if n.type == "claim"], replaced=replaced)
    revised = _revised_docs(store, nodes)
    out: list[str] = []
    for n in nodes:
        card = (note_card(source_card(store.get_source(n.source_provenance.doc_id)),
                          n.source_provenance.section)
                if n.source_provenance else _derived_card(store, n))
        parts = [lines[n.node_id]] if lines and n.node_id in lines else []
        # Labels come from `guardrails.STATUS_LABELS` so L3 recognizes claims about them
        # ("none of the items are marked SUPERSEDED") using the same spelling.
        sup, last, rev, con = gr.STATUS_LABELS
        if n.node_id in superseded:
            parts.append(f"STATUS: {sup} — {superseded[n.node_id]}")
        elif n.node_id in gone:
            ls = gone[n.node_id]
            parts.append(f"STATUS: {last} — {ls}; {ls.replaced_by_filename} replaces that document "
                         "and does not state it")
        elif n.node_id in revised:
            parts.append(f"STATUS: {rev} — {revised[n.node_id]}")
        elif n.contested:
            parts.append(f"STATUS: {con} — the knowledge base holds an unresolved disagreement "
                         "on this point")
        if card:
            parts.append(f"SOURCE: {card}")
        parts.append(n.body)
        if n.type == "claim":
            evidence = _claim_evidence(store, n)
            if evidence:
                parts.append("EVIDENCE (the claim's notes, newest document first):\n" + "\n".join(evidence))
        out.append("\n".join(parts))
    return out


#: How many of a claim's supporting notes its context item quotes (see `_claim_evidence`).
_MAX_CLAIM_EVIDENCE = 3


def _claim_evidence(store: KnowledgeStore, claim: Node, k: int = _MAX_CLAIM_EVIDENCE) -> list[str]:
    """Lines quoting a claim's own notes, newest document first: `- <document>, <date>: <note>`.

    A claim states one proposition; its notes are what each source actually said, with the
    source's date. Quoting them inside the claim's own item lets the model see the values behind
    a ruling without adding context items, so item indices (which L3/L4 bind to) do not move.
    Identical note texts are quoted once."""
    rows = []
    for e in store.get_edges(src=claim.node_id, type=EdgeType.DERIVED_FROM):
        note = store.get_node(e.dst)
        if note is None or note.tier is not Tier.PRIMARY or note.source_provenance is None:
            continue
        src = store.get_source(note.source_provenance.doc_id)
        vt = src.valid_time if src else None
        day = vt.start if (vt and vt.start) else (src.doc_date if src else None)
        rows.append((day.isoformat() if day else "", src.filename if src else note.source_provenance.doc_id,
                     note.body))
    rows.sort(key=lambda r: r[0], reverse=True)
    out, seen = [], set()
    for day, name, body in rows:
        if body in seen:
            continue
        seen.add(body)
        out.append(f"- {name}{', ' + day if day else ''}: {body}")
        if len(out) >= k:
            break
    return out


def _revised_docs(store: KnowledgeStore, nodes: list[Node]) -> dict[str, str]:
    """`node_id -> the document was revised`, for context items read off a superseded revision.

    The document-level counterpart of `_superseded_ids`. `supersedes` edges join claims, so a
    note that never became a claim (e.g. one naming no entity) carries no claim status; this
    marks every node from a document that `source_lineage` records as revised.

    Worded more weakly than the claim-level marker: a revision does not change every statement
    in what it revises, so it says the value may have changed, not that it was replaced. A
    document the corpus's producer declared replaced is worded more strongly: what it states and
    its replacement does not is no longer current. When a document is the older side of several
    relations, a declared one wins over one the engine inferred, then the newest."""
    lineage: dict[str, SourceLineage] = {}
    for l in sorted(store.list_source_lineage(), key=lambda x: x.decided_at):
        have = lineage.get(l.old_doc_id)
        if have is None or have.method != LINEAGE_DECLARED or l.method == LINEAGE_DECLARED:
            lineage[l.old_doc_id] = l
    out: dict[str, str] = {}
    for n in nodes:
        doc_id = n.source_provenance.doc_id if n.source_provenance else None
        rel = lineage.get(doc_id) if doc_id else None
        if rel is None:
            continue
        newer = store.get_source(rel.new_doc_id)
        name = newer.filename if newer else rel.new_doc_id
        if rel.method == LINEAGE_DECLARED:
            out[n.node_id] = (f"this document was replaced; {name} replaces it, so a value stated here "
                              f"and not in {name} is no longer current")
            continue
        out[n.node_id] = (f"this document is an earlier revision; {name} is a later revision of it, "
                          f"so any value here may have been changed by that later revision"
                          + (f" ({rel.basis})" if rel.basis else ""))
    return out


def _superseded_ids(store: KnowledgeStore, nodes: list[Node]) -> dict[str, str]:
    """`node_id -> why it was superseded`, for the context nodes that a later statement replaced.

    Keyed on `dst` because that is what `supersedes` means (src replaced dst). The reason is the
    edge's `provenance` when the deciding stage wrote one; a bare edge falls back to a plain
    statement of the relation."""
    out: dict[str, str] = {}
    for n in nodes:
        for e in store.get_edges(dst=n.node_id, type=EdgeType.SUPERSEDES):
            out[n.node_id] = e.provenance or "a later statement in the knowledge base replaced this"
            break
    return out


def answer(
    project,
    question: str,
    *,
    store: KnowledgeStore | None = None,
    llm: AnswerLLM | None = None,
    file_back: bool = False,
    limit: int = 8,
    guard: "GuardConfig | None" = None,
    trace: dict | None = None,
) -> str:
    """Answer a question over the project's wiki; optionally file it back.

    Read-only unless `file_back` (which persists the answer as derived knowledge).
    Does not record token usage; accounting is scoped to the build stages
    (ingest→resolve→harmonize→claims→generate), so a query never mutates the store.

    Always appends a Sources footer naming the documents the answer's evidence notes
    came from. `file_answer` persists the raw answer text; the footer is appended
    afterwards, so it never enters the stored body or its version hash.

    `guard` (a GuardConfig; None means unguarded) enables the hallucination guardrails:
    retrieval hygiene (L0), a pre-LLM context gate (L1), a provenance-bounded prompt (L2),
    post-generation grounding verification (L3), and citation binding (L4). An answer
    whose faithfulness falls below `guard.min_faithfulness` is replaced by a grounded
    refusal, and the Sources footer is narrowed to the nodes the answer used.

    `trace`, when a dict is passed in, is filled with what each guard layer decided — the
    informative terms, the retrieval query, the context node ids, the gate, and every claim
    verdict with the verifier's raw reply — for diagnosing refusals. It never affects the
    answer."""
    store = store or project.open_store()
    g = guard if (guard and guard.enabled) else None
    tr = trace if trace is not None else None

    # L0 — retrieve on the query's informative (high-IDF) terms, and on the names it mentions
    # (anchors). An anchor's tokens always stay in the term list, whatever their IDF.
    doc_anchor = None
    if g and g.l0_retrieval_hygiene:
        anchors = gr.question_anchors(store, question)
        # A name or metadata value only documents carry, in the words the entity anchors left.
        if len(anchors) < gr.MAX_ANCHORS:
            doc_anchor = document_anchor(store, question, anchors)
        terms = gr.informative_terms(store, question, df_ratio_max=g.df_ratio_max)
        lead = gr._unique([t for a in anchors for t in gr._tokens(a.surface)]
                          + (gr._tokens(doc_anchor.surface) if doc_anchor else []))
        # A term the store holds only inside a longer name the question does not use retrieves
        # that name, not the question's subject.
        fragments = set(gr.name_fragments(store, question, [t for t in terms if t not in lead]))
        terms = lead + [t for t in terms if t not in lead and t not in fragments]
        retrieval_q = " ".join(terms) if terms else question
    else:
        anchors, terms, retrieval_q, lead, fragments = [], [], question, [], set()
    named = gr._unique([e for a in anchors for e in a.entity_ids])
    joined = joined_entities(store, [list(a.entity_ids) for a in anchors]) if anchors else []
    # The vector side embeds the question as asked: L0's term string suits BM25, not a model
    # that reads sentences. Computed once; retrieval and the L1 gate share it.
    sem = semantic_scores(store, question)
    hits = retrieve(store, retrieval_q, limit=limit, semantic=sem, anchors=[a.surface for a in anchors])
    # The named and joined entities' claims about what is asked (not the name itself).
    asked = [t for t in gr._tokens(question) if t not in lead]
    replaced = declared_replacements(store)   # read once per question, for every last-seen check
    aspect = [c for eid in named + joined for c in _aspect_claims(store, eid, asked, replaced=replaced)]
    state: list[Node] = []
    if g and g.record_state:
        # A named record's latest version: its current claims, before the general aspect claims.
        ided = gr._unique([e for a in anchors if a.identifier for e in a.entity_ids])
        state = [c for eid in ided for c in _record_state_claims(store, eid, asked, replaced=replaced)]
        aspect = state + [c for c in aspect if c.node_id not in {s.node_id for s in state}]
    doc_words = set(gr._tokens(doc_anchor.surface)) if doc_anchor else set()
    doc_nodes, doc_lines = document_notes(store, doc_anchor, [t for t in terms if t not in doc_words])
    # page-primary: add each entity's whole page, the named ones first
    ctx_nodes = _context_nodes(store, hits, anchored=named + joined, aspect=aspect, documents=doc_nodes)
    # each item carries its source's identity
    contexts = _carded_contexts(store, ctx_nodes, replaced=replaced, lines=doc_lines)
    if tr is not None:
        tr.update({
            "anchors": [a.as_dict() for a in anchors],
            "document_anchor": doc_anchor.as_dict() if doc_anchor else None,
            "name_fragments": sorted(fragments), "joined_entities": joined,
            "aspect_claims": [c.node_id for c in aspect],
            "record_state_claims": [c.node_id for c in state],
            "informative_terms": terms, "retrieval_query": retrieval_q,
            "hits": [{"node_id": h.node.node_id, "type": h.node.type, "score": h.score} for h in hits],
            "context_node_ids": [n.node_id for n in ctx_nodes],
            "contexts": contexts,
        })

    # L1 — refuse before the LLM if no informative term is present in the retrieved context and
    # (with vectors) no node stands out semantically.
    if g and g.l1_context_gate:
        gate = gr.context_gate(terms, contexts,
                               semantic=gr.standout(sem.scores) if sem is not None else None)
        if tr is not None:
            tr["gate"] = {"grounded": gate.grounded, "covered": gate.covered,
                          "missing": gate.missing, "reason": gate.reason, "arm": gate.arm,
                          "semantic": gate.semantic.as_dict() if gate.semantic else None}
        if not gate.grounded:
            if tr is not None:
                tr["refused_at"] = "L1"
            return f"{_REFUSAL} ({gate.reason})"

    # L2 — the answer synthesizer. A caller-injected llm always wins; otherwise pick grounded
    # (provenance-bounded) under an active guard, else the plain default.
    text = (llm or _default_answer_llm(g)).synthesize(question, contexts)
    if tr is not None:
        tr["draft"] = text

    # A grounded refusal (L2's "no evidence" output) has no sources, so no footer.
    if g and gr._is_abstention(text):
        if tr is not None:
            tr["refused_at"] = "L2"
        return text

    # L3 — verify each claim is entailed by the same context. L4 — bind each claim's numbers to
    # its own cited node(s), flagging figures not found in their source.
    caveat = ""
    flagged: set[int] = set()      # citations whose figures the number check did not find
    if g and g.l3_verify:
        report = gr.GroundingVerifier(settings=g.settings).verify(text, contexts)
        if tr is not None:
            tr["verification"] = {
                "faithfulness": report.faithfulness, "parse_ok": report.parse_ok,
                "raw": report.raw, "used_indices": report.used_indices,
                "claims": [{"claim": c.claim, "verdict": c.verdict.value,
                            "support": c.support, "note": c.note} for c in report.claims],
            }
        if report.faithfulness < g.min_faithfulness:
            # too little of the answer is grounded → refuse rather than emit unfaithful prose
            if tr is not None:
                tr["refused_at"] = "L3"
            return f"{_REFUSAL} (verification: {report.faithfulness:.0%} of claims grounded)"
        if g.l4_citation_binding:
            # L4: per-claim number-in-cited-node check. The footer uses only claims whose figures
            # bound to their source; a caveat flags the rest.
            binding = gr.apply_citation_binding(report, contexts)
            idx = binding.used_indices or report.used_indices
            caveat = binding.caveat
            if binding.used_indices:
                flagged = set(report.used_indices) - set(binding.used_indices)
            used_nodes = [ctx_nodes[i - 1] for i in idx if 1 <= i <= len(ctx_nodes)]
            used = _provenance_notes(store, used_nodes)
        elif report.used_indices:
            used_nodes = [ctx_nodes[i - 1] for i in report.used_indices if 1 <= i <= len(ctx_nodes)]
            used = _provenance_notes(store, used_nodes)
        else:
            used = _provenance_notes(store, ctx_nodes)
    else:
        used = _provenance_notes(store, ctx_nodes)  # exact derived_from closure

    if file_back:
        file_answer(store, _built_profile_version(store), question, text, used)  # RAW text (no footer/caveat)
    cited = _cited(text, len(ctx_nodes))
    if not cited:                  # no [k] markers (an unguarded answer): every note it rests on
        return text + caveat + _sources_footer(store, used)
    return text + caveat + _cited_footer(store, [(k, ctx_nodes[k - 1]) for k in cited], used, flagged)


def _built_profile_version(store) -> str | None:
    """The version of the profile the store was last built with: a query reads the store, not a
    profile. `None` for a store that records none."""
    try:
        stamps = store.list_profile_stamps()
    except Exception:            # a store from before profile stamps
        return None
    return stamps[-1].version if stamps else None


def _default_answer_llm(g: "GuardConfig | None") -> "AnswerLLM":
    """The synthesizer to use when the caller injected none: grounded (L2) under an active guard
    with l2 on, else the deterministic SimpleAnswerLLM."""
    if g and g.l2_grounded_prompt:
        return GroundedAnswerLLM(settings=g.settings)
    return SimpleAnswerLLM()


def apply_correction(store: KnowledgeStore, node_id: str, new_body: str) -> Node | None:
    """Write a correction into the store: rewrite a node's prose; the version bump drives
    downstream invalidation (lint regenerates), so the fix persists across regen."""
    node = store.get_node(node_id)
    if node is None:
        return None
    new_version = content_version(new_body, node.entity_refs, node.source_provenance)
    corrected = node.model_copy(
        update={
            "body": new_body,
            "version": new_version,
            "updated_at": datetime.now(timezone.utc),
        }
    )
    store.add_nodes([corrected], vectors=embed_nodes([corrected]))
    return corrected
