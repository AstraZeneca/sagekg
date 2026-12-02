"""`sagekg purge`: remove documents from the KB, with the knowledge that rested only on them.

A purged document loses everything decode and ingest recorded for it (`purge_source`) and its
decoded text file. Each entity its notes referred to then falls in one of two groups:

  * notes left from other documents: its claims and page stay and go stale, and the next `claims`
    and `generate` rebuild them from what is left;
  * no notes left: its claims and page are removed at once, since nothing remains to rebuild them
    from. The entity row stays, so a later document that names it gets the same id.

No model call. `plan_*` only reads; `apply_purge` writes, one transaction per document.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel, Field

from .claims.stage import entity_has_notes
from .core import Tier
from .decode import artefact
from .decode.provider import provider_for
from .orchestrate.errors import ConfigurationError
from .rebind import plan_rebinds

_log = logging.getLogger(__name__)


class PurgeTarget(BaseModel):
    doc_id: str
    rel_path: str
    notes: int = 0
    file_present: bool = False     # the file is still in the corpus folder


class PurgePlan(BaseModel):
    targets: list[PurgeTarget] = Field(default_factory=list)
    registered: int = 0            # documents in the KB before the purge
    entities: list[str] = Field(default_factory=list)  # entities the targets' notes refer to


class PurgeReport(BaseModel):
    documents: int = 0
    notes: int = 0
    emptied: list[str] = Field(default_factory=list)   # no notes left: claims and page removed
    stale: list[str] = Field(default_factory=list)     # notes left: claims and page now stale
    claims_removed: int = 0
    pages_removed: int = 0


def _plan(store, doc_ids: list[str], sources_dir: Path | str) -> PurgePlan:
    index = store.sources_index()
    provider = provider_for(sources_dir)
    plan = PurgePlan(registered=len(index))
    entities: set[str] = set()
    for doc_id in doc_ids:
        rel = index[doc_id][1]
        notes, refs = store.doc_note_refs(doc_id)
        entities |= refs
        plan.targets.append(PurgeTarget(doc_id=doc_id, rel_path=rel, notes=notes,
                                        file_present=provider.exists(rel)))
    plan.entities = sorted(entities)
    return plan


def plan_vanished(store, paths: list[Path], sources_dir: Path | str) -> PurgePlan:
    """The documents whose file is gone and that no file in `paths` claims as a move (the rebind
    rule, `rebind.plan_rebinds`). A moved file is never a target; `sagekg rebind` carries it over."""
    return _plan(store, plan_rebinds(store, paths, sources_dir).vanished_ids, sources_dir)


def named_docs(index: dict[str, tuple[str, str]], names: list[str]) -> tuple[list[str], list[str]]:
    """`(doc_ids, unknown)`: the doc_id each name gives, as a doc_id or a path relative to the
    corpus folder, in order; and the names that are neither. `index` is `store.sources_index()`."""
    by_path = {rel: doc_id for doc_id, (_, rel) in index.items()}
    doc_ids, unknown = [], []
    for name in names:
        doc_id = name if name in index else by_path.get(name)
        (doc_ids if doc_id else unknown).append(doc_id or name)
    return doc_ids, unknown


def plan_named(store, names: list[str], sources_dir: Path | str) -> PurgePlan:
    """The named documents, each by doc_id or by its path relative to the corpus folder. A name
    the KB does not hold is a `ConfigurationError`, before anything is purged."""
    doc_ids, unknown = named_docs(store.sources_index(), names)
    if unknown:
        raise ConfigurationError(f"purge: {len(unknown)} name(s) are not documents in this KB: "
                                 f"{', '.join(unknown[:5])}{' …' if len(unknown) > 5 else ''}. "
                                 "Nothing was purged")
    return _plan(store, list(dict.fromkeys(doc_ids)), sources_dir)


def mass_purge(plan: PurgePlan) -> bool:
    """True when the plan removes more than half the KB's documents."""
    return len(plan.targets) > plan.registered / 2


def remove_entity_knowledge(store, entity_id: str, report: PurgeReport) -> None:
    """Delete what `claims` and `generate` wrote for an entity with no notes left, as a claims
    build over no notes would: its claims, its page, its consumed-input record and journal rows."""
    for claim in store.get_nodes_for_entity(entity_id, tier=Tier.DERIVED.value, type="claim"):
        store.delete_node(claim.node_id)
        report.claims_removed += 1
    if store.get_node(f"page_{entity_id}") is not None:
        store.delete_node(f"page_{entity_id}")
        report.pages_removed += 1
    store.set_claims_input(entity_id, set())
    store.delete_journal(entity_id, "claims")
    store.delete_journal(entity_id, "generate")


def apply_purge(store, plan: PurgePlan, *, text_root: Path | str | None = None) -> PurgeReport:
    """Purge every target, one transaction per document, so a stop leaves each document either
    fully purged or untouched; running the purge again finishes the rest."""
    report = PurgeReport()
    emptied: set[str] = set()
    touched: set[str] = set()
    for target in plan.targets:
        with store.transaction():
            _, refs = store.doc_note_refs(target.doc_id)
            report.notes += store.purge_source(target.doc_id)["notes"]
            for entity_id in sorted(refs - emptied):
                touched.add(entity_id)
                if not entity_has_notes(store, entity_id):
                    remove_entity_knowledge(store, entity_id, report)
                    emptied.add(entity_id)
        if text_root is not None:
            path = artefact.doc_path(text_root, target.doc_id)
            if path.is_file():
                path.unlink()
        report.documents += 1
        _log.info("purge: %s (%s, %d notes)", target.rel_path, target.doc_id, target.notes)
    report.emptied = sorted(emptied)
    report.stale = sorted(touched - emptied)
    return report
