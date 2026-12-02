"""Last seen: a claim that only documents the corpus's producer declared replaced still carry.

A producer can declare that one document replaces another (`ekg/lineage/manifest.py`), as a
monthly issue replaces last month's. A fact the new issue repeats or changes is ordered by the
claims stage as usual. A fact only the old issue carried has no counterpart to supersede it, so
it would read as current; this module finds such claims, at read time, from the store alone.

A claim is last seen when every document behind it is the older side of a declared relation and
no `supersedes` edge points at it (superseded wins). It was last seen in the document behind it
that no other one of them replaces along the chain; the date only breaks a tie between unrelated
documents. A relation the engine inferred
(`revises`) retires nothing. Reads `ekg.core` and `ekg.store` only.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ..core import LINEAGE_DECLARED, EdgeType, Node, SourceLineage
from ..core.models import STATE_LAST_SEEN
from ..store import KnowledgeStore


@dataclass(frozen=True)
class LastSeen:
    """Where a last-seen claim was last stated, and the document that replaced that one."""

    doc_id: str                 # the newest document behind the claim
    filename: str
    when: date | None           # that document's date, when known
    replaced_by: str            # the document declared to replace it
    replaced_by_filename: str

    def marker(self) -> str:
        """A short stable string for this state, recorded on a page's edge to the claim so the
        page goes stale when the state changes."""
        return f"{STATE_LAST_SEEN}{self.doc_id}>{self.replaced_by}"

    def __str__(self) -> str:
        """`Last seen in <file>, <date>`: the one wording, on pages and in query context."""
        when = f", {self.when.isoformat()}" if self.when else ""
        return f"Last seen in {self.filename}{when}"


def _day(src) -> date | None:
    vt = src.valid_time if src is not None else None
    if vt is not None and vt.known and vt.start is not None:
        return vt.start
    return src.doc_date if src is not None else None


def _chain_ends(docs: list[str], replaced: dict[str, SourceLineage]) -> list[str]:
    """The documents of `docs` that no other one of them replaces, along the declared chain: of
    A, B and C where B replaces A, A goes even when B has no date or the same date. Empty when
    the declarations form a cycle."""
    within = set(docs)
    ends = []
    for d in docs:
        seen, cur = {d}, d
        while cur in replaced and (cur := replaced[cur].new_doc_id) not in seen:
            if cur in within:
                break
            seen.add(cur)
        else:
            ends.append(d)
    return ends


def declared_replacements(store: KnowledgeStore) -> dict[str, SourceLineage]:
    """`old_doc_id -> the declared relation that replaces it`; the newest declaration wins."""
    out: dict[str, SourceLineage] = {}
    # By the parsed time, not the stored text: two offsets of one instant sort apart as text.
    for l in sorted(store.list_source_lineage(), key=lambda x: x.decided_at):
        if l.method == LINEAGE_DECLARED:
            out[l.old_doc_id] = l
    return out


def last_seen(store: KnowledgeStore, claims: list[Node], *,
              docs: dict[str, list[str]] | None = None,
              replaced: dict[str, SourceLineage] | None = None) -> dict[str, LastSeen]:
    """`claim_id -> LastSeen` for each of `claims` that is last seen; the others are absent.
    `docs` gives the documents behind each claim (`claim_documents`) and `replaced` the declared
    replacements (`declared_replacements`), when the caller has them; otherwise they are read."""
    if replaced is None:
        replaced = declared_replacements(store)
    if not replaced:
        return {}
    out: dict[str, LastSeen] = {}
    for claim in claims:
        if store.get_edges(dst=claim.node_id, type=EdgeType.SUPERSEDES):
            continue
        behind = docs[claim.node_id] if docs is not None else store.claim_documents(claim.node_id)
        if not behind or any(d not in replaced for d in behind):
            continue
        sources = {d: store.get_source(d) for d in behind}
        newest = max(_chain_ends(behind, replaced) or behind,
                     key=lambda d: (_day(sources[d]) or date.min, d))
        by = replaced[newest].new_doc_id
        newer = store.get_source(by)
        src = sources[newest]
        out[claim.node_id] = LastSeen(
            doc_id=newest, filename=src.filename if src else newest,
            when=_day(src), replaced_by=by, replaced_by_filename=newer.filename if newer else by)
    return out
