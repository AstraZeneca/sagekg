"""Generate on a per-entity failure: the failed entity is recorded and skipped, the run continues.

The failed entity's page stays absent, so the next run rebuilds it. A systemic run of failures
trips the breaker; a repeatedly failing entity parks out of the worklist.
"""

from __future__ import annotations

import pytest

from ekg.core import Confidence, Entity, EntityRef, JournalStatus, Node, ResolutionMethod, Tier
from ekg.generate import PageGenerator
from ekg.generate.generator import SimplePageLLM
from ekg.llm import ClaudeError


def _claim(store, cid, eid, prop):
    store.add_nodes([Node(node_id=cid, tier=Tier.DERIVED, type="claim", proposition=prop, body=prop,
                          confidence=Confidence.MEDIUM,
                          entity_refs=[EntityRef(surface="x", entity_type="trial", entity_id=eid,
                                                 resolution=ResolutionMethod.ALIAS)])])


def _seed(store, n):
    # Two claims per entity: a one-claim page is written without a model call.
    for i in range(n):
        store.upsert_entity(Entity(entity_id=f"e{i}", type="trial", canonical_name=f"TRIAL-{i}"))
        _claim(store, f"c{i}", f"e{i}", f"TRIAL-{i} OS HR 0.5{i}.")
        _claim(store, f"c{i}b", f"e{i}", f"TRIAL-{i} PFS {i}.0 mo.")


class _FailSomeLLM:
    """Synthesizer that raises a non-transient ClaudeError for entities named in `fail_names`,
    else delegates to the deterministic synthesizer."""

    def __init__(self, fail_names: set[str]) -> None:
        self._fail = fail_names
        self._ok = SimplePageLLM()

    def synthesize(self, entity_name: str, pieces: list[str]) -> str:
        if entity_name in self._fail:
            raise ClaudeError(f"claude exited 1 (model=x): overloaded (exhausted) for {entity_name}")
        return self._ok.synthesize(entity_name, pieces)


class _BuggyLLM:
    """Raises a non-ClaudeError, standing in for a code bug."""

    def synthesize(self, entity_name: str, pieces: list[str]) -> str:
        raise KeyError("a genuine bug, not a gateway blip")


def test_one_failed_entity_skips_others_succeed_serial(store, oncology):
    _seed(store, 4)
    gen = PageGenerator(store, oncology, llm=_FailSomeLLM({"TRIAL-2"}), run_label="r")
    rep = gen.generate([f"e{i}" for i in range(4)], workers=1)

    assert rep.generated == 3 and rep.failed == 1
    assert rep.failed_ids == ["e2"]
    assert store.get_node("page_e2") is None          # failed entity: no page (stays not-done)
    assert store.get_node("page_e0") is not None       # siblings unaffected
    q = [j for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "generate"]
    assert len(q) == 1 and q[0].doc_id == "e2" and q[0].reason == "llm_error"
    assert "failed 1 (llm_error=1)" in rep.coverage()


def test_one_failed_entity_skips_others_succeed_parallel(tmp_path, oncology):
    from ekg.store import SqliteStore

    s = SqliteStore(str(tmp_path / "g.sqlite"))
    _seed(s, 6)
    gen = PageGenerator(s, oncology, llm=_FailSomeLLM({"TRIAL-3"}), run_label="r")
    rep = gen.generate([f"e{i}" for i in range(6)], workers=4)

    assert rep.generated == 5 and rep.failed == 1 and rep.failed_ids == ["e3"]
    assert s.get_node("page_e3") is None
    assert sum(s.get_node(f"page_e{i}") is not None for i in range(6)) == 5


def test_genuine_bug_is_skipped_not_abort(store, oncology):
    """A code bug (KeyError) is a recorded skip, journaled as `internal_error` (distinct from
    `llm_error`), and the run completes."""
    _seed(store, 3)
    gen = PageGenerator(store, oncology, llm=_BuggyLLM(), run_label="r")
    rep = gen.generate(["e0", "e1", "e2"], workers=1)
    assert rep.failed == 3 and not rep.aborted
    q = [j for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "generate"]
    assert len(q) == 3 and all(j.reason == "internal_error" for j in q)


def test_failed_then_recovered_yields_identical_kb(store, oncology):
    """An entity that fails on run 1 and succeeds on run 2 gets the same page as a first-time
    success."""
    _seed(store, 1)  # single entity e0 / TRIAL-0

    # Reference: a clean first-time success in a separate store-equivalent build.
    ref = PageGenerator(store, oncology, llm=SimplePageLLM(), run_label="r")
    # (compute the reference body without persisting a competing page)
    ref_body = SimplePageLLM().synthesize("TRIAL-0", ["[medium confidence] TRIAL-0 OS HR 0.50.",
                                                      "[medium confidence] TRIAL-0 PFS 0.0 mo."])

    # Run 1: fails -> no page, recorded.
    fail_gen = PageGenerator(store, oncology, llm=_FailSomeLLM({"TRIAL-0"}), run_label="r")
    r1 = fail_gen.generate(["e0"], workers=1)
    assert r1.failed == 1 and store.get_node("page_e0") is None

    # Run 2: same entity now succeeds -> page built, stale quarantine row cleared.
    ok_gen = PageGenerator(store, oncology, llm=SimplePageLLM(), run_label="r")
    r2 = ok_gen.generate(["e0"], workers=1)
    assert r2.generated == 1 and r2.failed == 0
    page = store.get_node("page_e0")
    assert page is not None and page.body == ref_body       # identical to first-time success
    gen_q = [j for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "generate"]
    assert gen_q == []                                       # stale failure row cleared


def test_repeatedly_failing_entity_parks_out_of_worklist(store, oncology, monkeypatch):
    """After `max_unit_attempts` failures an entity parks: it drops out of the worklist and is
    surfaced for review."""
    from ekg.orchestrate.drivers import parked_units

    monkeypatch.setenv("EKG_MAX_UNIT_ATTEMPTS", "3")
    _seed(store, 1)
    gen = PageGenerator(store, oncology, llm=_FailSomeLLM({"TRIAL-0"}), run_label="r")

    # 3 runs each fail e0 -> attempts reaches the ceiling.
    for _ in range(3):
        gen.generate(["e0"], workers=1)
    j = [x for x in store.list_journal(status=JournalStatus.QUARANTINED) if x.stage == "generate"][0]
    assert j.doc_id == "e0" and j.attempts >= 3
    assert parked_units(store, "generate") == {"e0"}   # now excluded from the worklist


def test_systemic_failure_trips_breaker_early_completion(store, oncology, monkeypatch):
    """Consecutive failures past the threshold stop the stage early and report `aborted`."""
    monkeypatch.setenv("EKG_STAGE_FAIL_ABORT_CONSEC", "3")
    _seed(store, 20)
    # every entity fails -> a systemic outage
    allnames = {f"TRIAL-{i}" for i in range(20)}
    gen = PageGenerator(store, oncology, llm=_FailSomeLLM(allnames), run_label="r")
    rep = gen.generate([f"e{i}" for i in range(20)], workers=1)

    assert rep.aborted is True
    assert rep.failed == 3          # stopped at the breaker threshold, didn't burn all 20
    assert "ABORTED" in rep.coverage()
