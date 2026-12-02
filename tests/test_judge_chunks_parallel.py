"""A cluster's chunks asked at once give what asking them one after another gave."""

from __future__ import annotations

import threading
import time

import pytest

import ekg.claims.stage as CS
import ekg.llm as llm
from ekg.claims import ClaimsStage
from ekg.claims.judge import ClaimSpec, ClusterJudgment
from ekg.core import Node, SourceLocus, Tier
from ekg.llm import ClaudeError, collect_usage, drain_usage, reset_usage


class _Judge:
    """Deterministic: one claim per note pair, a contradiction inside each chunk, a recorded
    usage row per call. Fails on chunks that contain a note listed in `fail_on`."""

    def __init__(self, fail_on=(), delay=0.0):
        self.fail_on, self.delay = set(fail_on), delay
        self.live = self.peak = 0
        self.lock = threading.Lock()

    def judge(self, notes):
        with self.lock:
            self.live += 1
            self.peak = max(self.peak, self.live)
        try:
            time.sleep(self.delay)
            llm._record_usage({"input_tokens": len(notes), "output_tokens": 1}, "fake", 5)
            if self.fail_on & {n.node_id for n in notes}:
                raise ClaudeError(f"failed on {sorted(self.fail_on & {n.node_id for n in notes})[0]}")
            claims = [ClaimSpec(proposition=f"claim {notes[k].node_id}",
                                support_note_ids=[n.node_id for n in notes[k:k + 2]])
                      for k in range(0, len(notes), 2)]
            return ClusterJudgment(claims=claims, contradictions=[(0, len(claims) - 1), (0, 99)])
        finally:
            with self.lock:
                self.live -= 1


def _notes(n):
    return [Node(node_id=f"N{k:04d}", tier=Tier.PRIMARY, type="t", body=f"note {k}",
                 source_provenance=SourceLocus(doc_id="d")) for k in range(n)]


def _ask(store, oncology, judge, width, notes, monkeypatch):
    monkeypatch.setattr(CS, "_similarity_order", lambda ns, st: list(ns))
    monkeypatch.setenv("EKG_CLAIMS_CHUNK_NOTES", "10")
    stage = ClaimsStage(store, oncology, judge=judge)
    stage._judge_width = width
    stage._judge_slots = threading.BoundedSemaphore(width)
    reset_usage()
    out = stage._judge_in_chunks(notes, store)
    return out, drain_usage()


def test_parallel_chunks_equal_serial_chunks(store, oncology, monkeypatch):
    notes = _notes(237)
    serial, u1 = _ask(store, oncology, _Judge(), 1, notes, monkeypatch)
    judge = _Judge(delay=0.02)
    parallel, u2 = _ask(store, oncology, judge, 8, notes, monkeypatch)
    assert parallel == serial
    assert u1 == u2 and len(u1) == 24  # same usage rows, in chunk order
    assert 1 < judge.peak <= 8         # asked at once, never above the slots


def test_the_first_failing_chunk_raises_as_before(store, oncology, monkeypatch):
    notes = _notes(120)
    with pytest.raises(ClaudeError) as serial:
        _ask(store, oncology, _Judge(fail_on={"N0035", "N0101"}), 1, notes, monkeypatch)
    with pytest.raises(ClaudeError) as parallel:
        _ask(store, oncology, _Judge(fail_on={"N0035", "N0101"}), 6, notes, monkeypatch)
    assert str(parallel.value) == str(serial.value) == "failed on N0035"


def test_stage_slots_bound_concurrent_calls(store, oncology, monkeypatch):
    judge = _Judge(delay=0.01)
    stage = ClaimsStage(store, oncology, judge=judge)
    stage._judge_width = 4
    stage._judge_slots = threading.BoundedSemaphore(3)  # fewer slots than the pool width
    monkeypatch.setattr(CS, "_similarity_order", lambda ns, st: list(ns))
    monkeypatch.setenv("EKG_CLAIMS_CHUNK_NOTES", "5")
    stage._judge_in_chunks(_notes(80), store)
    assert judge.peak <= 3
