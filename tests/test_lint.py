"""Lint: the sweep flags a stale page (evidence changed) and an orphan; the act step
regenerates the page and recomputes the affected claim."""

from __future__ import annotations

from datetime import date

from ekg.claims import ClaimsStage
from ekg.core import (
    Authority,
    DocFormat,
    Entity,
    EntityRef,
    Node,
    ResolutionMethod,
    Source,
    SourceLocus,
    Tier,
)
from ekg.core import Edge, EdgeType
from ekg.generate import PageGenerator
from ekg.lint import dangling_links
from ekg.lint import run_lint, sweep


def _note(store, nid, doc, body, ddate, authority=Authority.LOW):
    store.add_source(Source(doc_id=doc, filename=doc, rel_path=doc, content_hash=doc,
                            format=DocFormat.PDF, doc_date=ddate, authority=authority))
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", body=body,
                          entity_refs=[EntityRef(surface="TRIAL-1", entity_type="trial",
                                                 entity_id="e1", resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id=doc, page=1))])


def test_sweep_flags_and_act_regenerates(store, oncology, project):
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    _note(store, "N1", "A", "TRIAL-1 OS HR 0.58.", date(2024, 1, 1))
    ClaimsStage(store, oncology).run(["e1"])
    PageGenerator(store, oncology).generate(["e1"])

    # introduce a contradicting note (evidence changed) + an orphan entity
    _note(store, "N2", "B", "2026 journal: TRIAL-1 OS HR 0.71.", date(2026, 1, 1), Authority.HIGH)
    store.upsert_entity(Entity(entity_id="e_orphan", type="asset", canonical_name="Orphan"))

    findings = sweep(store, oncology)
    assert "e1" in findings.stale_claim_entities  # claims out of date wrt notes
    assert "e_orphan" in findings.orphan_entities  # orphan flagged

    report = run_lint(project, store=store, run_label="lint-1")
    assert report.claims_recomputed == 1 and report.pages_regenerated == 1
    row = store._conn.execute("SELECT command, ended_at FROM runs WHERE run_label='lint-1'").fetchone()
    assert row["command"] == "lint" and row["ended_at"], "a lint pass is recorded like any stage"
    claims = store.get_nodes_for_entity("e1", tier="derived", type="claim")
    assert any(c.contested for c in claims)  # confidence recomputed under contradiction
    assert "0.71" in store.get_node("page_e1").body  # page regenerated

    # idempotent: a now-consistent graph lints to a no-op
    report2 = run_lint(project, store=store)
    assert report2.claims_recomputed == 0 and report2.pages_regenerated == 0


def test_lint_heals_orphan_page_dangler(store, oncology, project):
    """An entity re-canonicalized to a new id leaves an orphan `page_<old_id>` with dangling
    derived_from edges; lint purges it and leaves the current page untouched."""
    # Correct, current entity + its page (the "post-re-id" survivor).
    store.upsert_entity(Entity(entity_id="e_new", type="trial", canonical_name="TRIAL-1"))
    _note(store, "N1", "A", "TRIAL-1 OS HR 0.58.", date(2024, 1, 1))
    # rewrite N1's ref onto the new entity id
    store.set_entity_ref("N1", 0, "e_new", ResolutionMethod.ALIAS)
    ClaimsStage(store, oncology).run(["e_new"])
    PageGenerator(store, oncology).generate(["e_new"])
    assert store.get_node("page_e_new") is not None
    assert not dangling_links(store)  # the correct page is clean

    # Simulate the orphan left by the re-id: a `page_e_old` node anchored to e_new but keyed by the
    # old id, with a derived_from edge to a claim that no longer exists.
    store.add_nodes([Node(node_id="page_e_old", tier=Tier.DERIVED, type="page", title="TRIAL-1",
                          body="stale prose", entity_refs=[EntityRef(
                              surface="TRIAL-1", entity_type="trial", entity_id="e_new",
                              resolution=ResolutionMethod.ALIAS)])])
    store.add_edges([Edge(type=EdgeType.DERIVED_FROM, src="page_e_old", dst="claim_e_old_gone")])
    assert len(dangling_links(store)) == 1  # the orphan dangles

    report = run_lint(project, store=store)
    assert report.danglers_healed >= 1
    assert report.danglers_remaining == 0
    assert not dangling_links(store)                 # healed
    assert store.get_node("page_e_old") is None      # orphan purged
    assert store.get_node("page_e_new") is not None  # correct page untouched

    # idempotent: nothing left to heal
    report2 = run_lint(project, store=store)
    assert report2.danglers_healed == 0 and report2.danglers_remaining == 0


def test_lint_recompute_llm_error_does_not_abort(store, oncology, project):
    """A ClaudeError during a stale entity's claim recompute is counted in `report.failed` and
    leaves the entity stale; the lint pass completes."""
    from ekg.llm import ClaudeError

    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    _note(store, "N1", "A", "TRIAL-1 OS HR 0.58.", date(2024, 1, 1))
    ClaimsStage(store, oncology).run(["e1"])
    PageGenerator(store, oncology).generate(["e1"])
    # evidence changes -> e1 is now stale-claims -> lint will try to recompute it
    _note(store, "N2", "B", "2026 journal: TRIAL-1 OS HR 0.71.", date(2026, 1, 1), Authority.HIGH)
    assert "e1" in sweep(store, oncology).stale_claim_entities

    class _ExplodingJudge:
        def judge(self, notes):
            raise ClaudeError("claude exited 1 (model=sonnet): simulated")

    # completes without raising despite the judge failing on the stale entity
    report = run_lint(project, store=store, judge=_ExplodingJudge())
    assert report.failed >= 1              # recorded the failure
    assert report.claims_recomputed == 0   # nothing succeeded
    # the entity stays stale for a later pass — the store is intact, run didn't abort
    assert store.get_node("page_e1") is not None


def _two_stale_entities(path, oncology):
    """A file store (parallel rebuilds read through their own connections) with two entities whose
    evidence changed after their claims and pages were built."""
    from ekg.store.sqlite_store import SqliteStore
    s = SqliteStore(path)
    for eid, name in (("e1", "TRIAL-1"), ("e2", "TRIAL-2")):
        s.upsert_entity(Entity(entity_id=eid, type="trial", canonical_name=name))
        s.add_source(Source(doc_id=f"A{eid}", filename=f"A{eid}", rel_path=f"A{eid}", content_hash=f"A{eid}",
                            format=DocFormat.PDF, doc_date=date(2024, 1, 1), authority=Authority.LOW))
        s.add_nodes([Node(node_id=f"N1{eid}", tier=Tier.PRIMARY, type="trial_result", body=f"{name} OS HR 0.58.",
                          entity_refs=[EntityRef(surface=name, entity_type="trial", entity_id=eid,
                                                 resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id=f"A{eid}", page=1))])
    ClaimsStage(s, oncology).run(["e1", "e2"])
    PageGenerator(s, oncology).generate(["e1", "e2"])
    for eid, name in (("e1", "TRIAL-1"), ("e2", "TRIAL-2")):
        s.add_source(Source(doc_id=f"B{eid}", filename=f"B{eid}", rel_path=f"B{eid}", content_hash=f"B{eid}",
                            format=DocFormat.PDF, doc_date=date(2026, 1, 1), authority=Authority.HIGH))
        s.add_nodes([Node(node_id=f"N2{eid}", tier=Tier.PRIMARY, type="trial_result",
                          body=f"2026 journal: {name} OS HR 0.71.",
                          entity_refs=[EntityRef(surface=name, entity_type="trial", entity_id=eid,
                                                 resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id=f"B{eid}", page=1))])
    return s


def test_lint_rebuilds_claims_and_pages_on_its_workers_with_the_serial_result(tmp_path, oncology, project,
                                                                              monkeypatch):
    """`run_lint(workers=N)` runs its claims and page rebuilds N calls at a time, and they end where a
    serial lint ends."""
    seen = {"claims": [], "generate": []}
    real_run, real_generate = ClaimsStage.run, PageGenerator.generate

    def run_spy(self, entity_ids=None, *, workers=1):
        seen["claims"].append(workers)
        return real_run(self, entity_ids, workers=workers)

    def generate_spy(self, entity_ids, *, report=None, workers=1):
        seen["generate"].append(workers)
        return real_generate(self, entity_ids, report=report, workers=workers)

    monkeypatch.setattr(ClaimsStage, "run", run_spy)
    monkeypatch.setattr(PageGenerator, "generate", generate_spy)

    def state(s):
        claims = sorted((c.node_id, c.proposition, c.confidence, c.contested)
                        for c in s.query(tier=Tier.DERIVED.value, type="claim"))
        pages = sorted((p.node_id, p.body) for p in s.query(tier=Tier.DERIVED.value, type="page"))
        return claims, pages

    serial = _two_stale_entities(tmp_path / "serial.sqlite", oncology)
    run_lint(project, store=serial, workers=1)
    parallel = _two_stale_entities(tmp_path / "parallel.sqlite", oncology)
    seen = {"claims": [], "generate": []}
    report = run_lint(project, store=parallel, workers=3)
    assert seen["claims"] == [3] and seen["generate"] == [3]
    assert report.claims_recomputed == 2 and report.pages_regenerated == 2
    assert state(parallel) == state(serial)


def test_a_page_stored_from_a_cut_off_reply_is_found_and_rebuilt(store, oncology, project):
    """A page whose body is a CLI reply envelope is its own lint finding and is regenerated, even
    though its versions and claims are current; plain generate also rebuilds it."""
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    _note(store, "N1", "A", "TRIAL-1 OS HR 0.58.", date(2024, 1, 1))
    ClaimsStage(store, oncology).run(["e1"])
    gen = PageGenerator(store, oncology)
    gen.generate(["e1"])
    page = store.get_node("page_e1")
    broken = '{"type":"result","subtype":"success","is_error":false,"result":"# TRIAL-1\\n\\nTRIAL-1 OS'
    store.add_nodes([page.model_copy(update={"body": broken})])
    assert gen.is_stale("e1", store.get_node("page_e1"))

    findings = sweep(store, oncology)
    assert findings.broken_pages == ["page_e1"] and "page_e1" not in findings.stale_pages
    report = run_lint(project, store=store)
    assert report.pages_regenerated == 1
    assert not store.get_node("page_e1").body.startswith('{"type":"result"')
    assert sweep(store, oncology).broken_pages == []
