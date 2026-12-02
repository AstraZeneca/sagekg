"""Review surface over the persisted harmonize decisions.

The stage persists every cluster decision in `harmonize_decisions` (the raw adjudicator
verdict and a lifecycle status). This module reads that table back as a review queue,
exports it to an editable TSV, and applies human approve/reject decisions.

A review item is a single proposed merge that was not auto-applied: the LLM's confidence
was below high, or the guard vetoed a pair it would fuse. The stored verdict is the raw
adjudicator JSON, so the auto-apply gate is recomputed as the stage does it (`_decide` and
the guard on the current members). The unit is the merge, carrying its cluster key and
member names for display.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..resolve.identity import GroundingIdentity
from ..store import KnowledgeStore
from .guard import cluster_veto
from .stage import _decide


#: Recommendation sort order for the review queue (most decision-worthy first).
_REC_RANK = {"needs-judgment": 0, "approve-lean": 1, "uncertain": 2}


def _recommend(confidence: str, blocked_by_guard: list[str]) -> tuple[str, str]:
    """Derive a human-readable recommendation from confidence and guard vetoes, at read time.

    A guard veto takes precedence: the item needs human judgment regardless of the LLM's
    confidence. Otherwise confidence ranks it. Returns (token, one-line note)."""
    conf = (confidence or "low").lower()
    if blocked_by_guard:
        rules = ", ".join(blocked_by_guard)
        return ("needs-judgment",
                f"AI is confident, but the '{rules}' safety rule flagged a possible real "
                f"difference — you decide.")
    if conf == "medium":
        return ("approve-lean", "AI leans toward merging (medium confidence); quick verify.")
    return ("uncertain", "AI isn't sure (low confidence); inspect before deciding.")


class ReviewItem(BaseModel):
    """One deferred merge awaiting optional human review."""

    cluster_key: str
    entity_type: str
    survivor_id: str
    survivor_name: str
    merge_ids: list[str]
    merge_names: list[str] = Field(default_factory=list)
    confidence: str = "low"
    reason: str = ""
    blocked_by_guard: list[str] = Field(default_factory=list)  # guard veto reasons, if any
    status: str = "pending"
    recommendation: str = "uncertain"       # derived: needs-judgment | approve-lean | uncertain
    recommendation_note: str = ""           # one-line plain-English gloss

    @property
    def _rank(self) -> int:
        return _REC_RANK.get(self.recommendation, 9)


def _members_of(store: KnowledgeStore, member_ids: list[str],
                identity: GroundingIdentity | None = None) -> list[dict]:
    """Reconstruct the blocking-fact dicts for a decision's members (for guard recompute), with
    the `grounding` a harmonize run computes for the same `identity`. An id that no longer
    resolves (merged away since) is skipped."""
    from .blocking import facts_grounding

    out: list[dict] = []
    for eid in member_ids:
        ent = store.get_entity(eid)
        if ent is None:
            continue
        out.append({
            "id": ent.entity_id, "type": ent.type, "name": ent.canonical_name,
            "aliases": list(ent.aliases),
            "grounding": facts_grounding(ent.type, ent.entity_id, ent.resolver_provenance, identity),
        })
    return out


def _name_of(store: KnowledgeStore, entity_id: str) -> str:
    ent = store.get_entity(entity_id)
    return ent.canonical_name if ent is not None else entity_id


def list_review_items(store: KnowledgeStore, *, status: str = "pending",
                      guard_token_pairs: tuple[tuple[str, str], ...] = (),
                      identity: GroundingIdentity | None = None) -> list[ReviewItem]:
    """Every deferred merge at the given lifecycle status (default 'pending' = the queue).

    Recomputes each cached cluster's decision (via `_decide` + the guard on the current
    members, with the profile's `guard_token_pairs` as in a harmonize run) and emits one
    ReviewItem per merge that is not auto-applied, resolving entity
    ids to names for display. A merge whose members were themselves merged away
    since falls back to the raw id. `identity` must be the one the harmonize run used
    (`run_harmonize`), or vetoes on vocabulary ids differ from the run's."""
    items: list[ReviewItem] = []
    for d in store.list_harmonize_decisions(status=status):
        members = _members_of(store, d.member_ids, identity)
        vetoes = cluster_veto(members, guard_token_pairs=guard_token_pairs) if members else {}
        result = _decide(d.verdict, vetoes, d.entity_type, d.member_ids)
        for m in result.merges:
            if m.auto_apply:
                continue  # applied (or would-apply) merges are not review items
            if status == "pending" and (store.get_entity(m.survivor_id) is None or not any(
                    store.get_entity(x) is not None for x in m.merge_ids)):
                continue  # already merged, or a member merged away: nothing left to decide
            rec, note = _recommend(m.confidence, m.blocked_by_guard)
            items.append(ReviewItem(
                cluster_key=d.cluster_key,
                entity_type=d.entity_type,
                survivor_id=m.survivor_id,
                survivor_name=_name_of(store, m.survivor_id),
                merge_ids=m.merge_ids,
                merge_names=[_name_of(store, x) for x in m.merge_ids],
                confidence=m.confidence,
                reason=m.reason,
                blocked_by_guard=m.blocked_by_guard,
                status=d.status,
                recommendation=rec,
                recommendation_note=note,
            ))
    # most-decision-worthy first: needs-judgment -> approve-lean -> uncertain, then by type/key
    items.sort(key=lambda it: (it._rank, it.entity_type, it.cluster_key))
    return items


def approve_review(store: KnowledgeStore, cluster_key: str, *,
                   guard_token_pairs: tuple[tuple[str, str], ...] = (),
                   identity: GroundingIdentity | None = None) -> int:
    """Human approval of a deferred cluster. Applies its proposed merges via `merge_entity`
    (provenance marks them human-approved) and sets the decision status to 'approved'.
    Returns the number of merges applied.

    This does not run claims or generate. The merge changes the survivor's note set, which
    makes it `claims_stale_for_entity`, so the next `sagekg claims`/`sagekg lint` recomputes that
    survivor. Merges whose members no longer resolve are ignored. No-op if the key is unknown."""
    d = store.get_harmonize_decision(cluster_key)
    if d is None:
        return 0
    members = _members_of(store, d.member_ids, identity)
    vetoes = cluster_veto(members, guard_token_pairs=guard_token_pairs) if members else {}
    result = _decide(d.verdict, vetoes, d.entity_type, d.member_ids)
    applied = 0
    for m in result.merges:
        if m.auto_apply:
            continue  # this one wasn't a review item; leave it
        for loser in m.merge_ids:
            if store.get_entity(loser) is None or store.get_entity(m.survivor_id) is None:
                continue
            store.merge_entity(loser, m.survivor_id,
                               provenance=f"harmonize:human-approved:{m.reason[:60]}",
                               cluster_key=cluster_key)
            applied += 1
    d.status = "approved"
    store.put_harmonize_decision(d)
    return applied


def reject_review(store: KnowledgeStore, cluster_key: str) -> bool:
    """Human rejection of a deferred cluster. Sets status to 'rejected'; no other store
    mutation. Future runs treat this cluster_key as "keep separate" without re-asking; a
    change in the cluster's content produces a new key and is re-adjudicated. Returns False
    if the key is unknown."""
    d = store.get_harmonize_decision(cluster_key)
    if d is None:
        return False
    d.status = "rejected"
    store.put_harmonize_decision(d)
    return True


# --- batch review: export the queue to an editable TSV, apply the edited file back ---
# TSV, not CSV: entity names often contain commas ("…Co., Ltd.") but never tabs, so no quoting
# is needed. The edited file is the reviewer's audit trail.
_EXPORT_COLS = [
    "cluster_key", "entity_type", "survivor", "merge", "confidence", "guard",
    "recommendation", "decision", "note", "reason", "survivor_id", "merge_ids",
]
#: Pre-filled `decision` per derived recommendation; a suggestion the reviewer confirms or overrides.
_DECISION_DEFAULT = {"approve-lean": "approve", "needs-judgment": "review", "uncertain": "review"}


def _tsv_clean(s: str) -> str:
    """Strip tabs/newlines from a cell so the TSV stays one-row-per-item, unambiguous."""
    return (s or "").replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()


def export_reviews(store: KnowledgeStore, path: str, *,
                   guard_token_pairs: tuple[tuple[str, str], ...] = (),
                   identity: GroundingIdentity | None = None) -> int:
    """Write the pending review queue to an editable TSV at `path` (one row per deferred
    merge). The `decision` column is pre-filled with the derived recommendation's suggestion
    (approve-lean->approve, else review); the reviewer edits it to approve|reject|skip and fills the
    `note`. Returns the number of rows written. Read-only on the store."""
    items = list_review_items(store, status="pending", guard_token_pairs=guard_token_pairs,
                              identity=identity)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(_EXPORT_COLS) + "\n")
        for it in items:
            row = {
                "cluster_key": it.cluster_key,
                "entity_type": it.entity_type,
                "survivor": it.survivor_name,
                "merge": " + ".join(it.merge_names),
                "confidence": it.confidence,
                "guard": ",".join(it.blocked_by_guard),
                "recommendation": it.recommendation,
                "decision": _DECISION_DEFAULT.get(it.recommendation, "review"),
                "note": "",
                "reason": it.reason,
                "survivor_id": it.survivor_id,
                "merge_ids": ",".join(it.merge_ids),
            }
            f.write("\t".join(_tsv_clean(str(row[c])) for c in _EXPORT_COLS) + "\n")
    return len(items)


class ApplyReport(BaseModel):
    approved: int = 0        # rows ruled 'approve' that actually merged >=1 entity
    merged: int = 0          # entities actually merged (>= approved; a cluster may merge >1)
    already_applied: int = 0  # approve rows whose cluster was already merged by a sibling row
                              # (multi-merge cluster: the queue lists one row per merge, one cluster_key)
    rejected: int = 0
    skipped: int = 0         # skip / review / blank -> left pending
    # A cluster whose rows were decided differently: only its approved rows merged, each its own
    # merge; its rejected and skipped rows stay pending (a rejection is recorded per cluster).
    partial_clusters: int = 0
    pending_in_partial: int = 0
    warnings: list[str] = Field(default_factory=list)  # unknown key or bad decision only


def apply_reviews(store: KnowledgeStore, path: str, *,
                  guard_token_pairs: tuple[tuple[str, str], ...] = (),
                  identity: GroundingIdentity | None = None) -> ApplyReport:
    """Apply an edited review TSV, one cluster at a time. A cluster whose rows are all
    `approve` is approved (`approve_review`: every deferred merge, status approved); all
    `reject`, rejected (`reject_review`); all skip/review/blank, left pending. A cluster whose
    rows differ applies each approved row's own merge (its `survivor_id` and `merge_ids`) and
    leaves the cluster pending, so a rejected or skipped row's merge is never made by a
    neighbor's approval. Such a cluster needs the id columns; without them it is left
    untouched with a warning. Idempotent; only an unknown cluster_key warns."""
    rep = ApplyReport()
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        try:
            ki, di = header.index("cluster_key"), header.index("decision")
            header.index("note")
        except ValueError:
            rep.warnings.append("missing required column (cluster_key/decision/note); is this an export TSV?")
            return rep
        si = header.index("survivor_id") if "survivor_id" in header else None
        mi = header.index("merge_ids") if "merge_ids" in header else None
        clusters: dict[str, list[tuple[int, str, str, list[str]]]] = {}
        for lineno, line in enumerate(f, start=2):
            if not line.strip():
                continue
            cells = line.rstrip("\n").split("\t")
            cell = lambda i: cells[i].strip() if i is not None and i < len(cells) else ""
            key, decision = cell(ki), cell(di).lower()
            if not key:
                continue
            if decision not in ("approve", "reject", "skip", "review", ""):
                rep.warnings.append(f"line {lineno}: unknown decision {decision!r} (approve|reject|skip) — skipped")
                decision = "skip"
            if decision == "review":
                decision = "skip"
            clusters.setdefault(key, []).append(
                (lineno, decision or "skip", cell(si), [x for x in cell(mi).split(",") if x]))
    for key, rows in clusters.items():
        decisions = {d for _, d, _, _ in rows}
        first = rows[0][0]
        if store.get_harmonize_decision(key) is None:
            if decisions != {"skip"}:
                rep.warnings.append(f"line {first}: decision on UNKNOWN cluster_key (typo or wrong file?): {key}")
            rep.skipped += sum(1 for _, d, _, _ in rows if d == "skip")
            continue
        if decisions == {"approve"}:
            n = approve_review(store, key, guard_token_pairs=guard_token_pairs, identity=identity)
            rep.approved += len(rows) if n else 0
            rep.merged += n
            rep.already_applied += 0 if n else len(rows)
            continue
        if decisions == {"reject"}:
            reject_review(store, key)
            rep.rejected += len(rows)
            continue
        if decisions == {"skip"}:
            rep.skipped += len(rows)
            continue
        # Rows decided differently: each approved row merges only what it names.
        approved = [r for r in rows if r[1] == "approve"]
        if any(not sid or not mids for _, _, sid, mids in approved):
            rep.warnings.append(
                f"line {first}: cluster {key} has rows decided differently but no survivor_id/merge_ids "
                "columns; left untouched (export the queue again to get them)")
            rep.skipped += len(rows)
            continue
        rep.partial_clusters += 1
        for _, _, sid, mids in approved:
            n = 0
            for loser in mids:
                if store.get_entity(loser) is None or store.get_entity(sid) is None:
                    continue
                store.merge_entity(loser, sid, provenance="harmonize:human-approved:row",
                                   cluster_key=key)
                n += 1
            rep.approved += 1 if n else 0
            rep.already_applied += 0 if n else 1
            rep.merged += n
        rep.pending_in_partial += len(rows) - len(approved)
    return rep
