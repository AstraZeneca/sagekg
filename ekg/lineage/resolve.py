"""Source-lineage resolution: propose, veto, adjudicate, persist.

Follows `harmonize`'s propose/veto/adjudicate pattern, applied to pairs of documents rather
than pairs of names. A recorded relation lets downstream stages order two statements of the
same fact from a document and its revision.

Corpus-global: it runs once and its result is read-only downstream. Only the model calls run on
worker threads; every store write happens on the calling thread, in proposal order.
Idempotent: an already-recorded pair is not re-adjudicated.
"""

from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from ..classify.classify import strip_decoder_annotations
from ..core import LINEAGE_DECLARED as DECLARED, DateRole, JournalStatus, SourceLineage, Tier, source_card
from ..decode import artefact
from ..llm import collect_usage, reset_usage
from ..store import KnowledgeStore
from . import adjudicate as adj
from .guard import veto
from .manifest import DeclaredReplacement, load_declared
from .manifest import readable as manifest_readable
from .signals import SourceView, identifier_tokens, propose, tokenize, two_separate_events

_log = logging.getLogger(__name__)

#: Date roles that mean "this document has versions": `UPDATED_AT` (explicit revision/version
#: date) and `EXPIRES_AT` (superseded by its own terms). Both are engine roles, not profile ones.
REVISION_ROLES = frozenset({DateRole.UPDATED_AT.value, DateRole.EXPIRES_AT.value})



#: Characters of a document's decoded text kept as its opening, before the adjudicator trims it.
_OPENING_CHARS = 1000


def _opening(text_root, doc_id: str) -> str:
    """How the document's decoded text opens, without the decoders' own annotations; "" when the
    text cannot be read."""
    if text_root is None:
        return ""
    try:
        text = artefact.read_txt(text_root, doc_id)
    except (artefact.ArtefactMissing, OSError, UnicodeDecodeError):
        return ""
    return re.sub(r"\s+", " ", strip_decoder_annotations(text[: _OPENING_CHARS * 4])).strip()[:_OPENING_CHARS]


def build_views(store: KnowledgeStore) -> list[SourceView]:
    """One `SourceView` per source that has notes, assembled from the store.

    Sources are enumerated through their notes, because every signal reads the extracted facts,
    so a source with no notes cannot participate. A view's `head` is how the document's decoded
    text opens, which usually names the artifact; without the text it is the document's first
    note, since extraction numbers notes in reading order."""
    text_root = artefact.recorded_text_root(store, None)
    per_doc: dict[str, dict] = {}
    for note in store.query(tier=Tier.PRIMARY.value):
        doc_id = note.source_provenance.doc_id if note.source_provenance else None
        if not doc_id:
            continue
        acc = per_doc.setdefault(doc_id, {"tokens": set(), "ids": set(), "ents": set(), "titles": [],
                                          "head": None})
        if acc["head"] is None or note.node_id < acc["head"][0]:
            acc["head"] = (note.node_id, f"{note.title}: {note.body}".strip(": "))
        text = f"{note.title}\n{note.body}"
        acc["tokens"] |= tokenize(text)
        acc["ids"] |= identifier_tokens(text)
        acc["ents"] |= {r.entity_id for r in note.entity_refs if r.entity_id}
        if note.title:
            acc["titles"].append(note.title)

    views: list[SourceView] = []
    for doc_id, acc in per_doc.items():
        src = store.get_source(doc_id)
        if src is None:
            continue
        vt = src.valid_time
        views.append(SourceView(
            doc_id=doc_id, filename=src.filename, content_hash=src.content_hash,
            valid_time=vt, date_role=(vt.role.value if vt and vt.role else ""),
            tokens=acc["tokens"], ids=acc["ids"], entity_ids=acc["ents"],
            note_titles=sorted(set(acc["titles"])),
            head=_opening(text_root, doc_id) or (acc["head"][1] if acc["head"] else ""),
        ))
    return views


def _verdicts(todo, cards: dict[str, str], settings: str | None, workers: int):
    """Each pair's adjudicator `(verdict, basis, usage)`, yielded in `todo` order as it becomes
    ready; `usage` sums the pair's model calls, collected on the thread that made them.

    With `workers > 1` the calls run concurrently. If the consumer stops early, pending calls
    are cancelled, so an aborted pass does not keep spending on pairs nobody will read."""
    def ask(cand):
        return adj.adjudicate(cand, settings=settings,
                              new_card=cards.get(cand.new.doc_id, ""),
                              old_card=cards.get(cand.old.doc_id, ""))

    def one(cand):
        reset_usage()
        verdict, basis = _confirmed(cand)
        return verdict, basis, collect_usage()

    def _confirmed(cand):
        # The verdict on a borderline pair varies between calls, and only REVISION is recorded,
        # so a single REVISION would let each run add pairs. A REVISION stands only when a
        # second, independent call agrees; EKG_LINEAGE_CONFIRM=0 turns the second call off.
        verdict, basis = ask(cand)
        if verdict == adj.REVISION and os.environ.get("EKG_LINEAGE_CONFIRM", "1") != "0":
            again, _ = ask(cand)
            if again != adj.REVISION:
                return adj.UNCONFIRMED, basis
        return verdict, basis

    if workers <= 1:
        yield from map(one, todo)
        return
    ex = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lineage")
    try:
        yield from ex.map(one, todo)
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def _drop_vetoed(store: KnowledgeStore, views: list[SourceView], event_roles: frozenset[str]) -> None:
    """Delete each stored relation between two separate events (`event_roles`, the profile's), so
    a relation recorded before the profile named its event roles does not stand. This is the only
    check re-run on stored relations: with no event roles nothing is removed. A relation whose
    documents have no notes is kept: there is nothing to judge it on."""
    if not event_roles:
        return
    by_id = {v.doc_id: v for v in views}
    dropped = 0
    for l in store.list_source_lineage():
        if l.method == DECLARED:  # the producer said so; the guard does not overrule it
            continue
        new, old = by_id.get(l.new_doc_id), by_id.get(l.old_doc_id)
        if new is None or old is None or not two_separate_events(new, old, event_roles):
            continue
        store.delete_source_lineage(l.new_doc_id, l.old_doc_id)
        dropped += 1
        _log.info("lineage: stored relation %s REVISES %s removed — records of two separate events "
                  "(dated %s and %s, at different times)", new.filename, old.filename, new.date_role,
                  old.date_role)
    if dropped:
        _log.info("lineage: %d stored relation(s) between two separate events removed", dropped)


def _doc_for_path(rel_path: str, by_path: dict[str, str], moved: dict[str, str]) -> str | None:
    """The registered doc_id now at `rel_path`, following done rebinds from the path it had."""
    seen: set[str] = set()
    while rel_path not in by_path and rel_path in moved and rel_path not in seen:
        seen.add(rel_path)
        rel_path = moved[rel_path]
    return by_path.get(rel_path)


def _reconcile_declared(store: KnowledgeStore, sources_dir: str | Path) -> set[tuple[str, str]]:
    """Make the stored declared relations match the corpus's lineage manifest; return the pairs it
    refused, which are no more the model's to decide than the stored ones.

    A pair is stored only when both documents are registered and the new one has notes, so a
    failed or pending ingest never retires what the old one says; until then it waits, with a
    warning. A pair whose two paths name one document (after rebinds), and every pair of a cycle,
    is not stored, with a warning. A declared pair replaces a relation the model decided for the
    same two documents, either way round. A declared row whose line is gone, or whose pair now
    waits or is refused, is removed. A manifest that cannot be read changes nothing: the stored
    declared relations stay as they are this run, and so does a remote corpus without
    `EKG_CORPUS_LINEAGE`, whose manifest cannot be read."""
    if not manifest_readable(sources_dir):
        _log.warning("lineage: the corpus is not a local folder, so its lineage manifest is not read "
                     "(set EKG_CORPUS_LINEAGE to a copy); the stored declared relations are kept")
        return set()
    try:
        declared = load_declared(sources_dir)
    except OSError as exc:
        _log.warning("lineage: the lineage manifest cannot be read (%s); the stored declared relations "
                     "are kept and not checked against it this run", exc)
        return set()
    index = store.sources_index()
    by_path = {rel: doc_id for doc_id, (_, rel) in index.items()}
    moved = {r.old_rel_path: r.new_rel_path for r in store.list_rebinds(status="done")}
    wanted: dict[tuple[str, str], DeclaredReplacement] = {}
    refused: set[tuple[str, str]] = set()
    for pair in declared:
        new_id = _doc_for_path(pair.new_rel_path, by_path, moved)
        old_id = _doc_for_path(pair.old_rel_path, by_path, moved)
        if new_id is None or old_id is None:
            _log.warning("lineage: declared %s waits: %s is not a document in this KB yet", pair,
                         pair.new_rel_path if new_id is None else pair.old_rel_path)
            continue
        if new_id == old_id:
            _log.warning("lineage: declared %s is not stored: both paths are the one document %s", pair, new_id)
            refused.add((new_id, old_id))
            continue
        if not store.has_notes_for_doc(new_id):
            _log.warning("lineage: declared %s waits: %s has no notes yet", pair, pair.new_rel_path)
            continue
        new_vt, old_vt = store.get_source(new_id).valid_time, store.get_source(old_id).valid_time
        if new_vt and old_vt and new_vt.known and old_vt.known and new_vt.start < old_vt.start:
            _log.warning("lineage: declared %s, but the new document is dated earlier (%s) than the "
                         "old one (%s); claims are still ordered by their documents' dates", pair,
                         new_vt.start, old_vt.start)
        wanted[(new_id, old_id)] = pair
    replaces: dict[str, set[str]] = {}
    for new_id, old_id in wanted:
        replaces.setdefault(new_id, set()).add(old_id)

    def reaches(start: str, goal: str) -> bool:
        todo, reached = [start], set()
        while todo:
            doc = todo.pop()
            if doc == goal:
                return True
            if doc not in reached:
                reached.add(doc)
                todo.extend(replaces.get(doc, ()))
        return False

    cycle = [k for k in wanted if reaches(k[1], k[0])]
    if cycle:
        _log.warning("lineage: %d declared pair(s) form a cycle and none is stored: %s", len(cycle),
                     "; ".join(str(wanted[k]) for k in cycle))
        for k in cycle:
            del wanted[k]
        refused |= set(cycle)
    stored = {(l.new_doc_id, l.old_doc_id): l for l in store.list_source_lineage()}
    for (new_id, old_id), l in stored.items():
        if l.method == DECLARED:
            gone = (new_id, old_id) not in wanted
        else:
            gone = (new_id, old_id) in wanted or (old_id, new_id) in wanted
        if gone:
            store.delete_source_lineage(new_id, old_id)
    for (new_id, old_id), pair in wanted.items():
        have = stored.get((new_id, old_id))
        if have is not None and have.method == DECLARED and have.decided_at == pair.declared_at:
            continue
        new_name, old_name = store.get_source(new_id).filename, store.get_source(old_id).filename
        store.put_source_lineage(SourceLineage(
            new_doc_id=new_id, old_doc_id=old_id, method=DECLARED,
            basis=f"the corpus's lineage manifest declares that {new_name} replaces {old_name}",
            decided_at=pair.declared_at))
        _log.info("lineage: %s REPLACES %s [declared]", new_name, old_name)
    return refused


def resolve_lineage(store: KnowledgeStore, *, use_llm: bool = True,
                    settings: str | None = None, workers: int = 1,
                    run_label: str | None = None,
                    event_roles: frozenset[str] = frozenset(),
                    sources_dir: str | Path | None = None) -> list[SourceLineage]:
    """Detect and persist every revision relation in the corpus; return what was recorded.

    `workers` is how many adjudicator calls run at once; the result does not depend on it.
    `event_roles` are the profile's event date roles, passed to the guard (`veto_reason`).
    With `run_label`, each adjudicated pair's model usage is recorded under it (stage `lineage`).
    With `sources_dir`, the corpus's lineage manifest (`manifest.py`) is loaded first: its pairs
    are stored as declared and never proposed, vetoed or adjudicated.

    Returns the full set in the store, not just the newly-decided ones, so a caller can use the
    return value as the corpus's lineage regardless of how much of it this call had to decide."""
    refused = _reconcile_declared(store, sources_dir) if sources_dir is not None else set()
    views = build_views(store)
    if len(views) < 2:
        return store.list_source_lineage()
    _drop_vetoed(store, views, event_roles)
    stored = store.list_source_lineage()
    # A declared pair, stored or refused, is decided either way round: the model is never asked.
    existing = {(l.new_doc_id, l.old_doc_id) for l in stored}
    existing |= {(l.old_doc_id, l.new_doc_id) for l in stored if l.method == DECLARED}
    existing |= refused | {(old, new) for new, old in refused}

    cands = propose(views, revision_roles=REVISION_ROLES, event_roles=event_roles)
    survivors, blocked = veto(cands, event_roles=event_roles)
    for (new_id, old_id), reason in blocked.items():
        _log.debug("lineage: NOT a revision pair — %s", reason)
    _log.info("lineage: %d source(s), %d proposal(s), %d survived the guard, %d already decided",
              len(views), len(cands), len(survivors), len(existing))

    cards = {v.doc_id: source_card(store.get_source(v.doc_id)) for v in views}
    todo = [c for c in survivors if (c.new.doc_id, c.old.doc_id) not in existing]
    if use_llm and todo:
        _log.info("lineage: adjudicating %d pair(s), %d at a time", len(todo), max(1, workers))
    # A pair the model could not judge gets a journal row (stage `lineage`, keyed `new|old`), so
    # the report counts it; the row goes once a later run judges the pair.
    unjudged = {j.doc_id for j in store.list_journal(status=JournalStatus.QUARANTINED)
                if j.stage == "lineage"}
    # Closed on any exit, so an exception here cancels the calls still queued.
    ruled = _verdicts(todo, cards, settings, workers) if use_llm else (None for _ in todo)
    with closing(ruled):
        for cand, outcome in zip(todo, ruled):
            if use_llm:
                verdict, basis, usage = outcome
                pair = f"{cand.new.doc_id}|{cand.old.doc_id}"
                if verdict == adj.UNREACHED:
                    store.set_journal(pair, "lineage", JournalStatus.QUARANTINED,
                                      reason=basis or "llm_error",
                                      error=f"{cand.new.filename} vs {cand.old.filename}")
                    basis = ""
                elif pair in unjudged:
                    store.delete_journal(pair, "lineage")
                if run_label and usage.n_calls:
                    store.record_llm_usage(run_label, "lineage", "pair",
                                           f"{cand.new.doc_id}|{cand.old.doc_id}", usage)
                method = "llm_adjudicated"
                if verdict == adj.UNSURE and adj.signals_unanimous(cand):
                    # UNSURE is not DISTINCT. When every signal that could fire did, fall back to
                    # the rule the no-LLM path uses: the model can veto such a pair (DISTINCT) but
                    # not abstain it out of the store. `method` records which route decided.
                    _log.info("lineage: adjudicator UNSURE for %s vs %s — every detector that "
                              "could fire did, falling back to the deterministic rule",
                              cand.new.filename, cand.old.filename)
                    verdict, method = adj.REVISION, "signals_unanimous_after_unsure"
                    basis = basis or ("the detectors agreed (near-identical wording, a "
                                      "revision-meaning date role, and no competing identifiers) "
                                      "and the adjudicator could not tell the two documents apart")
            else:
                verdict = adj.REVISION if adj.signals_unanimous(cand) else adj.DISTINCT
                basis = ""
                method = "signals_unanimous"
            if verdict != adj.REVISION:
                _log.info("lineage: %s vs %s -> %s (not recorded)",
                          cand.new.filename, cand.old.filename, verdict)
                continue
            lineage = adj.lineage_from(cand, method=method, basis=basis)
            store.put_source_lineage(lineage)
            _log.info("lineage: %s REVISES %s [%s] — %s", cand.new.filename, cand.old.filename,
                      ",".join(cand.signals), lineage.basis[:120])
    return store.list_source_lineage()


def lineage_index(lineages: list[SourceLineage]) -> dict[str, SourceLineage]:
    """`doc_id -> the lineage it participates in` for both sides, so a lookup by either document
    finds the relation. A document revised more than once keeps the newest relation, which is the
    one that decides whether it is current."""
    out: dict[str, SourceLineage] = {}
    for l in sorted(lineages, key=lambda x: x.decided_at):
        out[l.new_doc_id] = l
        out[l.old_doc_id] = l
    return out


def revision_order(lineages: list[SourceLineage]) -> dict[tuple[str, str], SourceLineage]:
    """`(newer_doc_id, older_doc_id) -> lineage`, the form the claims stage pairs on."""
    return {(l.new_doc_id, l.old_doc_id): l for l in lineages}
