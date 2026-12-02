"""A big entity's claims passes ask their calls at once, an overlong reply is split, and a big
entity says where it is; the result is what asking one call after another gave."""

from __future__ import annotations

import json
import logging
import random
import subprocess
import threading
import time

import pytest

import ekg.claims.stage as CS
import ekg.llm as llm
from ekg.claims import ClaimsStage
from ekg.claims import judge as judge_mod
from ekg.claims.judge import ClaimSpec, ClaudeClaimJudge, ClusterJudgment, RevisionPair
from ekg.claims.stage import _ClaimState, _EntityProgress, _EntityResult
from ekg.core import DomainProfile, Node, SourceLocus, Tier
from ekg.llm import (ClaudeError, ClaudeOutputOverflow, ClaudeRefusal, drain_usage, failure_reason,
                     is_transient, reset_usage)

PROFILE = DomainProfile(name="t", version="v1", entity_types=("trial",))


def _stage(store, judge, width):
    stage = ClaimsStage(store, PROFILE, judge=judge)
    stage._judge_width = width
    stage._judge_slots = threading.BoundedSemaphore(width)
    return stage


# ------------------------------------------------------------------ the cross-type pass

class _CrossJudge:
    """Groups each chunk's claims in pairs and says the first and last disagree; records a usage
    row per call; finishes out of order; fails on chunks holding a claim in `fail_on`."""

    def __init__(self, fail_on=(), refuse=False, delay=0.01):
        self.fail_on, self.refuse, self.delay = set(fail_on), refuse, delay

    def judge(self, notes):
        time.sleep(random.uniform(0, self.delay))
        llm._record_usage({"input_tokens": len(notes), "output_tokens": 1}, "fake", 5)
        hit = self.fail_on & {n.node_id for n in notes}
        if hit:
            raise (ClaudeRefusal if self.refuse else ClaudeError)(f"failed on {sorted(hit)[0]}")
        claims = [ClaimSpec(proposition="p", support_note_ids=[n.node_id for n in notes[k:k + 2]])
                  for k in range(0, len(notes), 2)]
        return ClusterJudgment(claims=claims, contradictions=[(0, len(claims) - 1)])


def _states(n):
    return [_ClaimState(node=Node(node_id=f"C{k:04d}", tier=Tier.DERIVED, type="claim",
                                  title="t", body=f"claim {k}"),
                        note_type="ab"[k % 2], agg={"authorities": [], "valid_time": None,
                                                    "support": 1},
                        doc_ids=frozenset({f"d{k}"}))
            for k in range(n)]


def _cross(store, judge, width, n, monkeypatch):
    monkeypatch.setenv("EKG_CLAIMS_CHUNK_NOTES", "10")
    stage = _stage(store, judge, width)
    result, states = _EntityResult(entity_id="x"), _states(n)
    reset_usage()
    stage._adjudicate_across_types(states, result)
    return result, states, drain_usage()


def test_the_cross_type_pass_asked_at_once_gives_the_serial_edges(store, monkeypatch):
    serial, s1, u1 = _cross(store, _CrossJudge(), 1, 137, monkeypatch)
    parallel, s2, u2 = _cross(store, _CrossJudge(), 8, 137, monkeypatch)
    def key(e):
        return e.model_dump(exclude={"created_at"})

    assert [key(e) for e in parallel.edges] == [key(e) for e in serial.edges]
    assert parallel.adjudicated == serial.adjudicated and parallel.contradicts_edges > 0
    assert [(s.live_contradictions, s.superseded) for s in s2] == \
           [(s.live_contradictions, s.superseded) for s in s1]
    assert u1 == u2 and len(u1) == 14


@pytest.mark.parametrize("refuse", [False, True])
def test_the_first_failing_cross_type_chunk_raises_as_before(store, monkeypatch, refuse):
    raised = []
    for width in (1, 6):
        with pytest.raises(ClaudeError) as exc:
            _cross(store, _CrossJudge(fail_on={"C0035", "C0101"}, refuse=refuse), width, 137,
                   monkeypatch)
        raised.append(exc.value)
    # The pass orders claims by text ("claim 101" before "claim 35"); both widths fail on the
    # first failing chunk in that order.
    assert str(raised[0]) == str(raised[1]) == "failed on C0101"
    assert {failure_reason(e) for e in raised} == {"model_refusal" if refuse else "llm_error"}


# ------------------------------------------------------------------ the revision pass

def _pair(i):
    return RevisionPair(older_id=f"o{i}", newer_id=f"n{i}", older="old", newer="new")


class _RevJudge:
    def __init__(self, fail_from=None):
        self.fail_from = fail_from

    def revision_verdicts(self, pairs):
        time.sleep(random.uniform(0, 0.01))
        llm._record_usage({"input_tokens": len(pairs), "output_tokens": 1}, "fake", 5)
        if self.fail_from is not None and int(pairs[0].older_id[1:]) >= self.fail_from:
            raise ClaudeError(f"failed at {pairs[0].older_id}")
        return [("REPLACES", p.older_id) for p in pairs]


def test_pooled_revision_batches_keep_their_usage_and_order(store, monkeypatch):
    monkeypatch.setattr(judge_mod, "REVISION_BATCH_PAIRS", 4)
    pairs = [_pair(i) for i in range(30)]
    stage = _stage(store, _RevJudge(), 6)
    reset_usage()
    serial = stage._revision_verdicts(pairs, workers=1)
    u1 = drain_usage()
    parallel = stage._revision_verdicts(pairs, workers=6)
    u2 = drain_usage()
    assert parallel == serial and u1 == u2 and len(u1) == 8


def test_a_failing_pooled_revision_batch_raises_the_first_error(store, monkeypatch):
    monkeypatch.setattr(judge_mod, "REVISION_BATCH_PAIRS", 4)
    pairs = [_pair(i) for i in range(30)]
    for width in (1, 6):
        with pytest.raises(ClaudeError, match="failed at o12"):
            _stage(store, _RevJudge(fail_from=12), width)._revision_verdicts(pairs, workers=width)
    got = _stage(store, _RevJudge(fail_from=12), 6)._revision_verdicts(pairs, workers=6,
                                                                       skip_failed=True)
    assert got[:12] == [("REPLACES", f"o{i}") for i in range(12)] and got[12:] == [None] * 18


# ------------------------------------------------------------------ an overlong reply is split

class _OverflowJudge:
    """Overflows on more than `limit` notes; otherwise one claim per note."""

    def __init__(self, limit):
        self.limit, self.calls = limit, 0

    def judge(self, notes):
        self.calls += 1
        if len(notes) > self.limit:
            raise ClaudeOutputOverflow("claude exited 1: exceeded the 32000 output token maximum")
        return ClusterJudgment(claims=[ClaimSpec(proposition=n.body, support_note_ids=[n.node_id])
                                       for n in notes], contradictions=[(0, len(notes) - 1)])


def _notes(n):
    return [Node(node_id=f"N{k:04d}", tier=Tier.PRIMARY, type="t", body=f"note {k}",
                 source_provenance=SourceLocus(doc_id="d")) for k in range(n)]


@pytest.mark.parametrize("width", [1, 4])
def test_an_overlong_reply_is_asked_as_two_halves(store, monkeypatch, width):
    monkeypatch.setattr(CS, "_similarity_order", lambda ns, st: list(ns))
    judge = _OverflowJudge(limit=6)
    out = _stage(store, judge, width)._judge_in_chunks(_notes(20), store)
    assert [c.support_note_ids[0] for c in out.claims] == [f"N{k:04d}" for k in range(20)]
    assert all(0 <= i < 20 and 0 <= j < 20 for i, j in out.contradictions)
    assert judge.calls == 7     # 20 → 10+10 → 5+5+5+5


def test_one_note_that_still_overflows_fails_as_before(store):
    with pytest.raises(ClaudeOutputOverflow):
        _stage(store, _OverflowJudge(limit=0), 1)._ask_judge(_notes(1))


def test_an_overlong_revision_reply_is_asked_again_in_halves(monkeypatch):
    def fake(prompt, **kw):
        assert kw.get("cut_off_raises") is True
        n = prompt.count("PAIR ")
        if n > 2:
            raise ClaudeOutputOverflow("exceeded the 32000 output token maximum")
        lines = [p for p in prompt.splitlines() if p.startswith("PAIR ")]
        return json.dumps([{"pair": k + 1, "verdict": "SAME", "basis": "b"} for k in range(len(lines))])

    monkeypatch.setattr(judge_mod, "call_claude", fake)
    got = ClaudeClaimJudge().revision_verdicts([_pair(i) for i in range(5)])
    assert [v[0] if v else None for v in got] == ["SAME"] * 5


def test_one_overlong_revision_pair_gets_no_verdict(monkeypatch):
    def fake(prompt, **kw):
        raise ClaudeOutputOverflow("exceeded the 32000 output token maximum")

    monkeypatch.setattr(judge_mod, "call_claude", fake)
    assert ClaudeClaimJudge().revision_verdicts([_pair(0)]) == [None]


# ------------------------------------------------------------------ detecting the overflow

def _cli(monkeypatch, returncode, stdout="", stderr=""):
    monkeypatch.setattr(llm, "_run_cli", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, returncode, stdout=stdout, stderr=stderr))
    monkeypatch.setenv("EKG_MODEL_CLAIMS", "m")


def test_a_non_zero_exit_naming_the_output_maximum_is_an_overflow(monkeypatch):
    _cli(monkeypatch, 1, stdout=json.dumps({"usage": {"output_tokens": 32000}}),
         stderr="API Error: Claude's response exceeded the 32000 output token maximum.")
    reset_usage()
    with pytest.raises(ClaudeOutputOverflow) as exc:
        llm.call_claude_once("p", tier="CLAIMS")
    assert not is_transient(exc.value) and failure_reason(exc.value) == "llm_error"
    assert drain_usage()[0]["output_tokens"] == 32000     # spent and not retried, so counted


def test_an_is_error_result_naming_the_output_maximum_is_an_overflow(monkeypatch):
    _cli(monkeypatch, 0, stdout=json.dumps({"is_error": True, "usage": {"output_tokens": 9},
                                            "result": "exceeded the 32000 output token maximum"}))
    with pytest.raises(ClaudeOutputOverflow):
        llm.call_claude_once("p", tier="CLAIMS")


def test_a_cut_off_reply_raises_only_for_a_caller_that_asks(monkeypatch):
    _cli(monkeypatch, 0, stdout=json.dumps({"result": "partial", "stop_reason": "max_tokens",
                                            "usage": {"output_tokens": 5}}))
    assert llm.call_claude_once("p", tier="CLAIMS") == "partial"
    with pytest.raises(ClaudeOutputOverflow):
        llm.call_claude_once("p", tier="CLAIMS", cut_off_raises=True)


def test_an_overflow_is_not_retried(monkeypatch):
    calls = []

    def once(*a, **kw):
        calls.append(1)
        raise ClaudeOutputOverflow("exceeded the 32000 output token maximum (timeout)")

    monkeypatch.setattr(llm, "call_claude_once", once)
    with pytest.raises(ClaudeOutputOverflow):
        llm.call_claude("p", tier="CLAIMS")
    assert len(calls) == 1


def test_the_wait_before_a_retry_ends_on_a_stop(monkeypatch):
    monkeypatch.setattr(llm, "call_claude_once",
                        lambda *a, **kw: (_ for _ in ()).throw(ClaudeError("429 throttled")))
    monkeypatch.setattr(llm, "retry_delay", lambda attempt, base=None: 60.0)
    threading.Timer(0.2, llm._stopping.set).start()
    t = time.monotonic()
    try:
        with pytest.raises(ClaudeError):
            llm.call_claude("p", tier="CLAIMS")
        assert time.monotonic() - t < 5
    finally:
        llm._stopping.clear()


# ------------------------------------------------------------------ progress you can see

def test_a_big_entity_logs_its_passes_and_a_small_one_logs_nothing(caplog, monkeypatch):
    monkeypatch.setattr(CS, "PROGRESS_MIN_GAP_S", 0)
    with caplog.at_level(logging.INFO, logger="ekg.claims.stage"):
        big = _EntityProgress("e_big", enabled=True)
        big.start("cross-type", 100)
        for _ in range(100):
            big.step()
        small = _EntityProgress("e_small", enabled=False)
        small.start("clusters", 3)
        small.step()
    lines = [r.getMessage() for r in caplog.records]
    assert "claims: e_big — cross-type: 100 chunks" in lines
    assert any(m.startswith("claims: e_big — cross-type 100/100 chunks") for m in lines)
    assert sum(m.startswith("claims: e_big — cross-type ") and "/" in m for m in lines) == 20
    assert not any("e_small" in m for m in lines)


def test_each_progress_count_is_logged_at_most_once_under_concurrency(caplog, monkeypatch):
    monkeypatch.setattr(CS, "PROGRESS_MIN_GAP_S", 0)
    p = _EntityProgress("e", enabled=True)
    p.start("clusters", 400)
    with caplog.at_level(logging.INFO, logger="ekg.claims.stage"):
        threads = [threading.Thread(target=lambda: [p.step() for _ in range(50)]) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    counts = [m.split()[4] for m in (r.getMessage() for r in caplog.records) if "/400" in m]
    assert len(counts) == len(set(counts)) and "400/400" in counts
