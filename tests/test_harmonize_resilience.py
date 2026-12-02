"""Harmonize on a per-cluster LLM failure: the cluster is not merged, and the failure is
reported (`report.failed`, `coverage()`, a journal row keyed on cluster_key).

An error verdict is not written to the decision cache, so the cluster is re-adjudicated on the
next run. Systemic failures trip the breaker.
"""

from __future__ import annotations

from ekg.core import DomainProfile, Entity, EntityRef, JournalStatus, Node, SourceLocus, Tier
from ekg.harmonize import run_harmonize
from ekg.llm import ClaudeError


def _profile():
    return DomainProfile(name="t", version="1", entity_types=("asset", "indication", "trial"))


def _ent(store, eid, name, typ="asset", aliases=None):
    store.upsert_entity(Entity(entity_id=eid, type=typ, canonical_name=name, aliases=aliases or []))


def _note(store, nid, surface, eid, typ="asset", doc="d1"):
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="note", body="x",
                          entity_refs=[EntityRef(surface=surface, entity_type=typ, entity_id=eid)],
                          source_provenance=SourceLocus(doc_id=doc))])


def _cluster(store, tag, n=2):
    """n entities sharing an alias -> they block into one cluster (needs the LLM to adjudicate)."""
    for i in range(n):
        _ent(store, f"{tag}{i}", f"{tag} drug", aliases=[f"{tag}-alias"])
        _note(store, f"n_{tag}{i}", f"{tag} drug", f"{tag}{i}")


class _FailingLLM:
    """adjudicate_cluster raises an exhausted ClaudeError for clusters whose first member id
    starts with a failing tag; else proposes a merge."""

    def __init__(self, fail_tags):
        self._fail = tuple(fail_tags)

    def adjudicate_cluster(self, members, vetoes):
        ids = [m["id"] for m in members]
        if ids[0].startswith(self._fail):
            raise ClaudeError("claude exited 1 (model=x): overloaded (exhausted)")
        return {"merges": [{"survivor_id": ids[0], "merge_ids": ids[1:],
                            "reason": "ok", "confidence": "high"}],
                "keep_separate": [], "flags": []}


def test_failed_cluster_no_merge_recorded_others_succeed(store):
    _cluster(store, "aaa")   # will fail
    _cluster(store, "bbb")   # will succeed
    rep = run_harmonize(store, _profile(), llm=_FailingLLM(["aaa"]), apply=True, run_label="r")

    assert rep.failed == 1
    assert rep.applied_merges == 1   # the good cluster merged; the failed one did not
    q = [j for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "harmonize"]
    assert len(q) == 1 and q[0].reason == "llm_error"
    assert "failed 1" in rep.coverage() and "(llm_error=1)" in rep.coverage()


def test_error_verdict_is_not_cached_reasks_next_run(store):
    """A failed cluster is not cached, so the next run re-adjudicates it."""
    _cluster(store, "aaa")

    # run 1: adjudication fails -> no decision cached
    r1 = run_harmonize(store, _profile(), llm=_FailingLLM(["aaa"]), apply=True, run_label="r")
    assert r1.failed == 1 and r1.applied_merges == 0
    assert store.list_harmonize_decisions() == []       # not cached

    # run 2: LLM now works -> the cluster is re-adjudicated and merges
    r2 = run_harmonize(store, _profile(), llm=_FailingLLM([]), apply=True, run_label="r")
    assert r2.failed == 0 and r2.applied_merges == 1
    assert store.list_harmonize_decisions()             # now cached
    # stale failure row cleared
    assert [j for j in store.list_journal(status=JournalStatus.QUARANTINED)
            if j.stage == "harmonize"] == []


def test_systemic_failure_trips_breaker(store, monkeypatch):
    monkeypatch.setenv("EKG_STAGE_FAIL_ABORT_CONSEC", "3")
    for i in range(10):
        _cluster(store, f"c{i}")   # 10 clusters, all fail
    rep = run_harmonize(store, _profile(), llm=_FailingLLM(["c"]), apply=True, run_label="r")
    assert rep.aborted is True and rep.failed == 3
    assert "ABORTED" in rep.coverage()


# --- usage monitoring: llm_usage rows stream during the batch ---
def test_harmonize_streams_usage_during_batch_not_after(store, monkeypatch):
    """Each cluster's llm_usage row is recorded as its adjudication finishes, so the writes
    spread across the batch rather than landing together at the end."""
    import time
    from ekg.harmonize import run_harmonize
    from ekg import llm as _llm

    for tag in range(6):
        _ent(store, f"{tag}a", f"{tag} drug", aliases=[f"{tag}-x"])
        _ent(store, f"{tag}b", f"{tag} drug", aliases=[f"{tag}-x"])
        _note(store, f"n{tag}a", f"{tag} drug", f"{tag}a")
        _note(store, f"n{tag}b", f"{tag} drug", f"{tag}b")

    class _SlowLLM:
        def adjudicate_cluster(self, members, vetoes):
            time.sleep(0.1)
            # emit a real usage record so record_llm_usage fires (mimics call_claude)
            _llm._record_usage({"input_tokens": 1, "output_tokens": 1}, "opus", 100)
            return {"merges": [], "keep_separate": [], "flags": []}

    t0 = time.monotonic()
    record_times = []
    orig = store.record_llm_usage
    def spy(*a, **k):
        record_times.append(time.monotonic() - t0)
        return orig(*a, **k)
    monkeypatch.setattr(store, "record_llm_usage", spy)

    rep = run_harmonize(store, _profile(), llm=_SlowLLM(), workers=3, run_label="r")

    assert rep.adjudicated == 6                         # results unchanged: all 6 clusters judged
    assert len(record_times) == 6                       # one usage row per cluster
    # writes spread across the batch, not bunched at the end
    spread = record_times[-1] - record_times[0]
    assert spread > 0.05, f"usage writes should stream across the batch, got spread={spread:.3f}s"


def test_a_failure_of_a_cluster_that_no_longer_exists_is_cleared(store):
    """A failure row keyed on a cluster_key that no longer exists (membership changed) is
    cleared; a cluster that still exists and fails again keeps its row."""
    _cluster(store, "aaa")
    _cluster(store, "ccc")
    run_harmonize(store, _profile(), llm=_FailingLLM(["aaa", "ccc"]), apply=True, run_label="r")
    fails = {j.doc_id for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "harmonize"}
    assert len(fails) == 2
    _ent(store, "aaa2", "aaa drug", aliases=["aaa-alias"])     # aaa's cluster changes membership
    _note(store, "n_aaa2", "aaa drug", "aaa2")
    run_harmonize(store, _profile(), llm=_FailingLLM(["ccc"]), apply=True, run_label="r")
    after = {j.doc_id for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "harmonize"}
    assert len(after) == 1 and after < fails          # aaa's old row gone; ccc still failing, still listed
