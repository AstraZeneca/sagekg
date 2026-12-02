"""Manual merges: a person names entities that are one thing, and they merge.

Harmonize merges only what it proposed itself. A duplicate that blocking never put in one
cluster (a short form with a letter its long name lacks, such as "GLB" for "Globex") has no other
way in. A manual merge goes through `merge_entity`, as every harmonize merge does, so it is recorded in
`entity_merges` and undone by `undo_merges` and `harmonize --rebuild`. Its provenance starts
`harmonize:manual:`.

Two steps, as for the review TSV: `plan_manual_merges` reads the store and says what each row
would do or why it is refused, changing nothing; `apply_manual_merges` merges the planned rows.
The guard checks each pair as on the review path, with the same `guard_token_pairs` and
`identity`; a vetoed pair merges only when its row overrides the veto, and the veto is then
written into the provenance.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..resolve.identity import GroundingIdentity
from ..store import KnowledgeStore
from .guard import veto_reason
from .review import _members_of

#: The columns a merge file must have; `override_veto` is optional.
_MERGE_COLS = ("keep", "merge", "reason")
_OVERRIDE_COL = "override_veto"


class ManualMerge(BaseModel):
    """One requested merge: `merge_id` folds into `keep_id`."""

    line: int = 0             # the file line it came from; 0 for one given on the command line
    keep_id: str
    merge_id: str
    reason: str = ""
    override_veto: bool = False
    error: str = ""           # what is wrong with the row as written; the row is refused


class MergePlan(BaseModel):
    """What one requested merge would do, or why it is refused."""

    request: ManualMerge
    keep_name: str = ""
    keep_type: str = ""
    merge_name: str = ""
    merge_type: str = ""
    mentions: int = 0                                     # mentions that move to the keep
    added_aliases: list[str] = Field(default_factory=list)  # names new on the keep
    removed_pages: list[str] = Field(default_factory=list)  # the merge id's pages, deleted with it
    veto: str | None = None                               # the guard's veto, if any
    already_merged: bool = False                          # merge_id was already merged into keep_id
    refusal: str | None = None                            # why it is not merged; None = it merges

    @property
    def merges(self) -> bool:
        return self.refusal is None and not self.already_merged


class ManualMergeReport(BaseModel):
    plans: list[MergePlan] = Field(default_factory=list)
    merged: int = 0           # entities merged (on apply) or that would merge (dry run)
    already_merged: int = 0
    refused: int = 0
    survivors: list[str] = Field(default_factory=list)  # the keep ids that gained a merge


def read_merge_file(path: str) -> list[ManualMerge]:
    """The requests of a merge TSV: columns `keep`, `merge`, `reason` and optionally
    `override_veto` (`yes` or blank); other columns are ignored. `merge` may hold several ids
    separated by `,`, one request each. Raises ValueError when a required column is missing."""
    out: list[ManualMerge] = []
    with open(path, encoding="utf-8") as f:
        header = [c.strip().lower() for c in f.readline().rstrip("\n").split("\t")]
        missing = [c for c in _MERGE_COLS if c not in header]
        if missing:
            raise ValueError(f"{path}: missing column(s) {', '.join(missing)}; a merge file has "
                             f"the columns {', '.join(_MERGE_COLS)} and optionally {_OVERRIDE_COL}")
        ki, mi, ri = (header.index(c) for c in _MERGE_COLS)
        oi = header.index(_OVERRIDE_COL) if _OVERRIDE_COL in header else None
        for lineno, line in enumerate(f, start=2):
            if not line.strip():
                continue
            cells = line.rstrip("\n").split("\t")
            cell = lambda i: cells[i].strip() if i is not None and i < len(cells) else ""
            override = cell(oi).lower()
            error = "" if override in ("", "yes") else f"override_veto is {cell(oi)!r}, not 'yes' or blank"
            losers = [m.strip() for m in cell(mi).split(",") if m.strip()] or [""]
            for loser in losers:
                out.append(ManualMerge(line=lineno, keep_id=cell(ki), merge_id=loser, reason=cell(ri),
                                       override_veto=override == "yes", error=error))
    return out


def _plan_one(store: KnowledgeStore, req: ManualMerge, *,
              guard_token_pairs: tuple[tuple[str, str], ...],
              identity: GroundingIdentity | None) -> MergePlan:
    plan = MergePlan(request=req)
    if req.error:
        plan.refusal = req.error
        return plan
    if not req.keep_id or not req.merge_id:
        plan.refusal = "the row names no keep id or no merge id"
        return plan
    if req.keep_id == req.merge_id:
        plan.refusal = "keep and merge are the same id"
        return plan
    keep, loser = store.get_entity(req.keep_id), store.get_entity(req.merge_id)
    if keep is None:
        into = store.merged_into(req.keep_id)
        plan.refusal = (f"keep {req.keep_id} was already merged into {into}; keep that id instead"
                        if into else f"keep {req.keep_id} does not exist")
        return plan
    plan.keep_name, plan.keep_type = keep.canonical_name, keep.type
    if loser is None:
        into = store.merged_into(req.merge_id)
        if into == req.keep_id:
            plan.already_merged = True
        else:
            plan.refusal = (f"merge {req.merge_id} was already merged into {into}" if into
                            else f"merge {req.merge_id} does not exist")
        return plan
    plan.merge_name, plan.merge_type = loser.canonical_name, loser.type
    if keep.type != loser.type:
        plan.refusal = f"the types differ ({loser.type} vs {keep.type})"
        return plan
    a, b = _members_of(store, [req.keep_id, req.merge_id], identity)
    plan.veto = veto_reason(a["name"], a["grounding"], b["name"], b["grounding"],
                            guard_token_pairs=guard_token_pairs)
    if plan.veto and not req.override_veto:
        plan.refusal = f"the guard vetoes it ({plan.veto}); set override_veto to merge anyway"
        return plan
    if not req.reason:
        plan.refusal = "no reason given"
        return plan
    plan.removed_pages = store.pages_of(req.merge_id)
    plan.mentions = store.mention_count(req.merge_id)
    # The names `merge_entity` adds to the keep's aliases.
    plan.added_aliases = [a for a in dict.fromkeys([*loser.aliases, loser.canonical_name])
                          if a not in keep.aliases]
    return plan


def plan_manual_merges(store: KnowledgeStore, requests: list[ManualMerge], *,
                       guard_token_pairs: tuple[tuple[str, str], ...] = (),
                       identity: GroundingIdentity | None = None) -> ManualMergeReport:
    """What each request would do, in order, or why it is refused. Read-only on the store.

    An id merged away by an earlier row cannot be named again, and an id one row keeps cannot be
    merged away by another: each row is planned against the store as it stands, so a chain inside
    one file would show the wrong mentions. A request already applied (its merge id was merged
    into its keep id) counts as `already_merged`, so applying a file twice changes nothing."""
    rep = ManualMergeReport()
    merged_by: dict[str, int] = {}
    kept_by: dict[str, int] = {}
    for req in requests:
        plan = _plan_one(store, req, guard_token_pairs=guard_token_pairs, identity=identity)
        if plan.merges:
            if req.merge_id in merged_by or req.keep_id in merged_by:
                taken = req.merge_id if req.merge_id in merged_by else req.keep_id
                plan.refusal = f"line {merged_by[taken]} already merges {taken} away"
            elif req.merge_id in kept_by:
                plan.refusal = (f"line {kept_by[req.merge_id]} keeps {req.merge_id}; "
                                f"merge into that row's keep instead")
            else:
                merged_by[req.merge_id] = req.line
                kept_by.setdefault(req.keep_id, req.line)
        rep.plans.append(plan)
    rep.merged = sum(p.merges for p in rep.plans)
    rep.already_merged = sum(p.already_merged for p in rep.plans)
    rep.refused = sum(p.refusal is not None for p in rep.plans)
    rep.survivors = list(dict.fromkeys(p.request.keep_id for p in rep.plans if p.merges))
    return rep


def _provenance(plan: MergePlan) -> str:
    """`harmonize:manual:<reason>`, with the overridden veto first when there is one. A `|` in
    the reason would split the provenance into segments (`unrecorded_merges`), so it is replaced."""
    reason = plan.request.reason.replace("|", "/")
    if plan.veto:
        return f"harmonize:manual:override-veto={plan.veto}:{reason}"
    return f"harmonize:manual:{reason}"


def apply_manual_merges(store: KnowledgeStore, report: ManualMergeReport, *,
                        run_label: str | None = None) -> int:
    """Merge every planned row of `report` via `merge_entity`, each in its own transaction.
    Refused and already-merged rows are skipped. Returns the entities merged.

    This does not run claims or generate, as `approve_review` does not: run them for
    `report.survivors` afterwards."""
    n = 0
    for plan in report.plans:
        if not plan.merges:
            continue
        with store.transaction():
            store.merge_entity(plan.request.merge_id, plan.request.keep_id,
                               provenance=_provenance(plan), run_label=run_label)
        n += 1
    return n
