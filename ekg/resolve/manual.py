"""Manual answers: a person names the entity a surface's mentions belong to, and they are linked.

After a review of a built store finds mentions resolve linked to the wrong entity, or left
unlinked, a person writes the answers in a file and applies it once. Each row moves the matching
mentions on primary notes and writes the alias row that sends later mentions of the surface the
same way, so no later run needs the file. `resolve --rebuild` deletes these links and aliases with
every other; apply the file again after one.

Two steps, as for harmonize's manual merges (`ekg.harmonize.manual`): `plan_answers` reads the
store and says what each row would do or why it is refused, changing nothing; `apply_answers`
applies the planned rows, each in its own transaction. Links are method `alias` with provenance
`resolve:manual:<reason>`.
"""

from __future__ import annotations

from typing import Callable

from pydantic import BaseModel, Field

from ..core import AliasEntry, Entity, alias_key
from ..core.enums import ResolutionMethod
from ..store import KnowledgeStore
from .alias import _marks, _slug
from .strategy import Strategy

#: The columns an answer file must have.
_ANSWER_COLS = ("entity_type", "surface", "to_id", "from_id", "reason")
#: `to_id`: the surface gets its own name-only entity, as resolve mints for a name no vocabulary has.
NEW = "new"
#: `from_id`: the surface's mentions that have no link.
UNLINKED = "NA"


class Answer(BaseModel):
    """One row: the mentions of `surface` (of `entity_type`) on `from_id` go to `to_id`."""

    line: int = 0
    entity_type: str
    surface: str
    to_id: str
    from_id: str
    reason: str = ""


class AnswerPlan(BaseModel):
    """What one row would do, or why it is refused."""

    request: Answer
    target_id: str = ""                    # the entity the mentions go to (`new` resolved to an id)
    target_name: str = ""
    creates: bool = False                  # the target is not an entity yet (a vocabulary term or `new`)
    term_synonyms: list[str] = Field(default_factory=list)
    refs: list[tuple[str, int]] = Field(default_factory=list)   # (node_id, ref_index) that move
    documents: int = 0
    refusal: str | None = None

    @property
    def applies(self) -> bool:
        return self.refusal is None


class AnswerReport(BaseModel):
    plans: list[AnswerPlan] = Field(default_factory=list)
    applied: int = 0          # rows applied (on apply) or that would apply (dry run)
    mentions: int = 0         # mentions that move
    refused: int = 0
    targets: list[str] = Field(default_factory=list)   # entities that gained mentions
    sources: list[str] = Field(default_factory=list)   # `from_id`s that lost mentions


def read_answer_file(path: str) -> list[Answer]:
    """The rows of an answer TSV: columns `entity_type`, `surface`, `to_id`, `from_id`, `reason`;
    other columns are ignored. Raises ValueError when a required column is missing."""
    out: list[Answer] = []
    with open(path, encoding="utf-8") as f:
        header = [c.strip().lower() for c in f.readline().rstrip("\n").split("\t")]
        missing = [c for c in _ANSWER_COLS if c not in header]
        if missing:
            raise ValueError(f"{path}: missing column(s) {', '.join(missing)}; an answer file has "
                             f"the columns {', '.join(_ANSWER_COLS)}")
        idx = [header.index(c) for c in _ANSWER_COLS]
        for lineno, line in enumerate(f, start=2):
            if not line.strip():
                continue
            cells = line.rstrip("\n").split("\t")
            cell = [cells[i].strip() if i < len(cells) else "" for i in idx]
            out.append(Answer(line=lineno, entity_type=cell[0], surface=cell[1], to_id=cell[2],
                              from_id=cell[3], reason=cell[4]))
    return out


def _live(store: KnowledgeStore, entity_id: str, role: str) -> tuple[object | None, str | None]:
    """The entity, or why the id cannot be used (merged away, or unknown)."""
    entity = store.get_entity(entity_id)
    if entity is not None:
        return entity, None
    into = store.merged_into(entity_id)
    if into:
        return None, f"{role} {entity_id} was merged into {into}; name that id instead"
    return None, None


def _plan_one(store: KnowledgeStore, req: Answer, entity_types: set[str],
              vocabulary: Callable[[str], Strategy | None]) -> AnswerPlan:
    plan = AnswerPlan(request=req)
    if not (req.entity_type and req.surface and req.to_id and req.from_id):
        plan.refusal = "the row leaves entity_type, surface, to_id or from_id blank"
        return plan
    if req.entity_type not in entity_types:
        plan.refusal = f"{req.entity_type} is not an entity type of this profile"
        return plan
    if not req.reason:
        plan.refusal = "no reason given"
        return plan
    if req.to_id == req.from_id:
        plan.refusal = "to_id and from_id are the same id"
        return plan
    if req.from_id != UNLINKED:
        source, why = _live(store, req.from_id, "from_id")
        if source is None:
            plan.refusal = why or f"from_id {req.from_id} is not an entity in this KB"
            return plan
        if source.type != req.entity_type:
            plan.refusal = f"from_id {req.from_id} is a {source.type}, not a {req.entity_type}"
            return plan
    if req.to_id == NEW:
        plan.target_id = _slug(req.entity_type, req.surface)
        existing = store.get_entity(plan.target_id)
        if existing is not None and _marks(existing.canonical_name) != _marks(req.surface):
            plan.refusal = (f"{plan.target_id} already names {existing.canonical_name!r}, whose "
                            "signs or comparison marks differ")
            return plan
        plan.target_name = existing.canonical_name if existing else req.surface
        plan.creates = existing is None
    else:
        target, why = _live(store, req.to_id, "to_id")
        if why:
            plan.refusal = why
            return plan
        plan.target_id = req.to_id
        if target is not None:
            if target.type != req.entity_type:
                plan.refusal = f"to_id {req.to_id} is a {target.type}, not a {req.entity_type}"
                return plan
            plan.target_name = target.canonical_name
        else:
            voc = vocabulary(req.entity_type)
            term = voc.lookup(req.to_id) if voc is not None else None
            if term is None:
                where = f"a term of {voc.info().name}" if voc is not None else "a vocabulary term"
                plan.refusal = f"to_id {req.to_id} is neither an entity in this KB nor {where}"
                return plan
            plan.target_name, plan.term_synonyms, plan.creates = term.label, list(term.synonyms), True
    if plan.target_id == req.from_id:
        plan.refusal = f"to_id {req.to_id} is {req.from_id}, the entity the mentions are on"
        return plan
    key = alias_key(req.surface)
    if req.from_id == UNLINKED:
        refs = [(r.node_id, r.ref_index) for r in store.get_unresolved_refs()
                if r.entity_type == req.entity_type and alias_key(r.surface) == key]
        docs = set()
        for node_id, _ in refs:
            node = store.get_node(node_id)
            if node is not None and node.source_provenance is not None:
                docs.add(node.source_provenance.doc_id)
    else:
        found = [m for m in store.primary_mentions_of(req.from_id)
                 if m[3] == req.entity_type and alias_key(m[2]) == key]
        refs, docs = [(m[0], m[1]) for m in found], {m[4] for m in found}
    plan.refs, plan.documents = refs, len(docs)
    return plan


def plan_answers(store: KnowledgeStore, requests: list[Answer], *, entity_types: set[str],
                 vocabulary: Callable[[str], Strategy | None] = lambda _: None) -> AnswerReport:
    """What each row would do, in order, or why it is refused. Read-only on the store.

    `vocabulary(entity_type)` gives the type's vocabulary, for a `to_id` that is a term not yet
    an entity. Two rows for one (entity_type, surface, from_id) that name different targets: the
    later one is refused."""
    rep = AnswerReport()
    answered: dict[tuple[str, str, str], tuple[int, str]] = {}
    for req in requests:
        plan = _plan_one(store, req, entity_types, vocabulary)
        if plan.applies:
            key = (req.entity_type, alias_key(req.surface), req.from_id)
            if key in answered and answered[key][1] != plan.target_id:
                plan.refusal = f"line {answered[key][0]} sends these mentions to {answered[key][1]}"
            else:
                answered.setdefault(key, (req.line, plan.target_id))
        rep.plans.append(plan)
    ok = [p for p in rep.plans if p.applies]
    rep.applied, rep.mentions = len(ok), sum(len(p.refs) for p in ok)
    rep.refused = len(rep.plans) - len(ok)
    rep.targets = list(dict.fromkeys(p.target_id for p in ok if p.refs))
    rep.sources = list(dict.fromkeys(p.request.from_id for p in ok
                                     if p.refs and p.request.from_id != UNLINKED))
    return rep


def _provenance(plan: AnswerPlan) -> str:
    """`resolve:manual:<reason>`; a `|` would split the provenance into segments, so it is replaced."""
    return f"resolve:manual:{plan.request.reason.replace('|', '/')}"


def apply_answers(store: KnowledgeStore, report: AnswerReport) -> int:
    """Apply every planned row of `report`, each in its own transaction: create the target entity
    if needed, move the mentions, write the surface's alias row to the target and delete its row
    to `from_id`. Refused rows are skipped. Returns the rows applied.

    This does not run claims or generate, and does not remove what `from_id` keeps when it is
    left with no notes: the caller does (`sagekg resolve --answers --apply` sweeps)."""
    n = 0
    for plan in report.plans:
        if not plan.applies:
            continue
        req, prov = plan.request, _provenance(plan)
        with store.transaction():
            if plan.creates and store.get_entity(plan.target_id) is None:
                store.upsert_entity(Entity(
                    entity_id=plan.target_id, type=req.entity_type, canonical_name=plan.target_name,
                    aliases=plan.term_synonyms or [req.surface], resolver_provenance=prov))
            for node_id, ref_index in plan.refs:
                store.set_entity_ref(node_id, ref_index, plan.target_id, ResolutionMethod.ALIAS, prov)
            if req.from_id != UNLINKED:
                store.delete_alias(req.entity_type, alias_key(req.surface), req.from_id)
            store.upsert_alias(AliasEntry(entity_type=req.entity_type,
                                          normalized_surface=alias_key(req.surface),
                                          entity_id=plan.target_id, provenance=prov))
        n += 1
    return n
