"""CLAIMS parallelism: workers>1 produces the same store state as the serial path.

Uses a file-backed store so workers can open their own read connections (an in-memory store
cannot be reopened by path)."""

from __future__ import annotations

from datetime import date

import pytest

from ekg.claims import ClaimsStage, NumericClaimJudge
from ekg.core import (
    Authority,
    DocFormat,
    Entity,
    EntityRef,
    JournalStatus,
    Node,
    ResolutionMethod,
    Source,
    SourceLocus,
    Tier,
)
from ekg.store import SqliteStore


def _fresh_store(path):
    s = SqliteStore(str(path))
    return s


def _seed(store, n_entities: int, notes_per: int) -> list[str]:
    """n_entities independent trial entities, each with `notes_per` agreeing + one
    conflicting note (so every entity yields claims + a contradiction to build)."""
    eids = []
    for e in range(n_entities):
        eid = f"e{e}"
        eids.append(eid)
        store.upsert_entity(Entity(entity_id=eid, type="trial", canonical_name=f"TRIAL-{e}"))
        for k in range(notes_per):
            doc = f"d_{e}_{k}"
            store.add_source(Source(doc_id=doc, filename=doc, rel_path=doc, content_hash=doc,
                                    format=DocFormat.PDF, doc_date=date(2025, 1, 1 + k),
                                    authority=Authority.MEDIUM))
            body = f"TRIAL-{e} OS HR 0.5{k % 3}."  # some agree, some differ -> claims + contradictions
            store.add_nodes([Node(node_id=f"n_{e}_{k}", tier=Tier.PRIMARY, type="trial_result",
                                  body=body,
                                  entity_refs=[EntityRef(surface=f"TRIAL-{e}", entity_type="trial",
                                                         entity_id=eid,
                                                         resolution=ResolutionMethod.ALIAS)],
                                  source_provenance=SourceLocus(doc_id=doc, page=1))])
    return eids


def _snapshot(store, eids):
    """A comparable snapshot of what claims produced across all entities: per entity,
    the sorted claim (id, proposition, confidence, contested) + sorted edge tuples."""
    snap = {}
    for eid in eids:
        claims = store.get_nodes_for_entity(eid, tier="derived", type="claim")
        snap[eid] = {
            "claims": sorted((c.node_id, c.proposition, c.confidence.value, bool(c.contested))
                             for c in claims),
        }
    return snap


def test_parallel_claims_identical_to_serial(tmp_path, oncology):
    """workers=1 and workers=4 yield identical claim nodes, confidence and contested flags."""
    serial = _fresh_store(tmp_path / "serial.sqlite")
    par = _fresh_store(tmp_path / "parallel.sqlite")
    eids_s = _seed(serial, n_entities=8, notes_per=4)
    eids_p = _seed(par, n_entities=8, notes_per=4)

    rep_s = ClaimsStage(serial, oncology, judge=NumericClaimJudge()).run(eids_s, workers=1)
    rep_p = ClaimsStage(par, oncology, judge=NumericClaimJudge()).run(eids_p, workers=4)

    assert _snapshot(serial, eids_s) == _snapshot(par, eids_p)
    assert rep_s.claims_built == rep_p.claims_built
    assert rep_s.contradicts_edges == rep_p.contradicts_edges
    assert rep_s.supersedes_edges == rep_p.supersedes_edges
    assert rep_s.entities_processed == rep_p.entities_processed == 8


def test_parallel_worker_bug_is_skipped_not_abort(tmp_path, oncology):
    """A judge that raises RuntimeError yields a journaled `internal_error` skip per entity, not
    a run abort."""
    par = _fresh_store(tmp_path / "boom.sqlite")
    eids = _seed(par, n_entities=6, notes_per=3)

    class BoomJudge(NumericClaimJudge):
        def judge(self, cluster):
            raise RuntimeError("judge boom")

    rep = ClaimsStage(par, oncology, judge=BoomJudge()).run(eids, workers=4)
    assert rep.failed == 6 and not rep.aborted
    q = [j for j in par.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "claims"]
    assert len(q) == 6 and all(j.reason == "internal_error" for j in q)


def test_parallel_reentry_is_idempotent(tmp_path, oncology):
    """Running claims twice at workers>1 yields the same claims; the writer drops each entity's
    prior claims before adding."""
    par = _fresh_store(tmp_path / "idem.sqlite")
    eids = _seed(par, n_entities=5, notes_per=4)
    ClaimsStage(par, oncology, judge=NumericClaimJudge()).run(eids, workers=4)
    snap1 = _snapshot(par, eids)
    ClaimsStage(par, oncology, judge=NumericClaimJudge()).run(eids, workers=4)
    snap2 = _snapshot(par, eids)
    assert snap1 == snap2
