"""A big entity's page: the summary calls of one tree level are asked at once through the stage's
shared slots, in chunk order; a summary that does not fit one call is asked as its two halves; and
a page of many calls logs where it is."""

from __future__ import annotations

import logging
import random
import threading
import time

import pytest

from ekg.core import Confidence, Entity, EntityRef, Node, ResolutionMethod, Tier
from ekg.generate import PageGenerator
from ekg.generate import generator as G
from ekg.llm import ClaudeError, ClaudeOutputOverflow, ClaudePromptTooLong, ClaudeRefusal


class _Summarizer:
    """A deterministic summariser that sleeps a random moment per call and records calls and the
    peak number running at once."""

    def __init__(self, fail_on: str | None = None, error=ClaudeError, too_long: int | None = None):
        self._lock = threading.Lock()
        self.calls: list[tuple[str, ...]] = []
        self.live = self.peak = 0
        self._fail_on, self._error, self._too_long = fail_on, error, too_long

    def synthesize(self, entity_name, pieces):
        with self._lock:
            self.live += 1
            self.peak = max(self.peak, self.live)
            self.calls.append(tuple(pieces))
        try:
            time.sleep(random.random() * 0.002)
            if self._fail_on and any(self._fail_on in p for p in pieces):
                raise self._error(f"failed on {self._fail_on}")
            if self._too_long and len(pieces) > self._too_long:
                raise ClaudeOutputOverflow("reply past the output limit")
            return "[" + "|".join(p.split()[0] for p in pieces) + "]"
        finally:
            with self._lock:
                self.live -= 1


def _seed(store, eid="e_big", n=50):
    store.upsert_entity(Entity(entity_id=eid, type="trial", canonical_name=eid.upper()))
    store.add_nodes([Node(node_id=f"{eid}_c{i:03d}", tier=Tier.DERIVED, type="claim",
                          proposition=f"p{i:03d} value", body=f"p{i:03d} value",
                          confidence=Confidence.MEDIUM,
                          entity_refs=[EntityRef(surface="x", entity_type="trial", entity_id=eid,
                                                 resolution=ResolutionMethod.ALIAS)])
                     for i in range(n)])


def _page(tmp_path, oncology, workers, llm, eids=("e_big",), n=50):
    from ekg.store import SqliteStore
    s = SqliteStore(str(tmp_path / f"w{workers}.sqlite"))
    for e in eids:
        _seed(s, e, n)
    report = PageGenerator(s, oncology, llm=llm, mega_threshold=4, run_label="r").generate(list(eids), workers=workers)
    bodies = {e: (s.get_node(f"page_{e}").body if s.get_node(f"page_{e}") else None) for e in eids}
    usage = {r["unit_id"]: r["n_calls"] for r in s._conn.execute(
        "SELECT unit_id, n_calls FROM llm_usage WHERE stage='generate'")}
    s.close()
    return report, bodies, usage


def test_a_big_entitys_page_is_the_same_asked_at_once_or_one_by_one(tmp_path, oncology):
    one, many = _Summarizer(), _Summarizer()
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _r1, b1, _ = _page(tmp_path / "a", oncology, 1, one)
    _r8, b8, _ = _page(tmp_path / "b", oncology, 8, many)
    assert b1 == b8 and b1["e_big"]                       # same pieces, same order, every level
    assert sorted(one.calls) == sorted(many.calls)
    assert many.peak > 1                                  # a single named entity still runs at once


def test_the_stage_never_runs_more_calls_than_its_workers(tmp_path, oncology):
    llm = _Summarizer()
    _page(tmp_path, oncology, 3, llm, eids=("e1", "e2", "e3", "e4"))
    assert 1 < llm.peak <= 3


class _Recorded(_Summarizer):
    """Records one call's usage as `call_claude` does, on the calling thread."""

    def synthesize(self, entity_name, pieces):
        from ekg import llm as L
        L._record_usage({"input_tokens": 1, "output_tokens": 1}, "m", None)
        return super().synthesize(entity_name, pieces)


def test_every_call_of_a_page_is_in_its_usage(tmp_path, oncology):
    llm = _Recorded()
    _r, _b, usage = _page(tmp_path, oncology, 8, llm)
    assert usage == {"page_e_big": len(llm.calls)}       # calls on the pool threads included


@pytest.mark.parametrize("error, reason", [(ClaudeError, "llm_error"), (ClaudeRefusal, "model_refusal")])
def test_a_failed_call_fails_the_page_with_its_reason_and_stops_its_other_calls(tmp_path, oncology, error,
                                                                                  reason):
    from ekg.store import SqliteStore
    llm = _Summarizer(fail_on="p001", error=error)
    report, bodies, _ = _page(tmp_path, oncology, 4, llm)
    assert bodies["e_big"] is None and report.failed == 1
    s = SqliteStore(str(tmp_path / "w4.sqlite"))
    (row,) = [j for j in s.list_journal() if j.stage == "generate"]
    assert row.reason == reason
    s.close()
    assert len(llm.calls) < G._tree_calls(50, 4)          # not every call was made


def test_a_reply_past_the_output_limit_is_asked_as_two_halves(tmp_path, oncology):
    llm = _Summarizer(too_long=3)                         # a call of 4 pieces overflows
    report, bodies, _ = _page(tmp_path, oncology, 4, llm)
    assert report.failed == 0 and bodies["e_big"]
    assert max(len(c) for c in llm.calls) == 4            # tried whole once, then halves


def test_a_single_piece_that_does_not_fit_fails_the_page(store, oncology):
    class _Never:
        def synthesize(self, entity_name, pieces):
            raise ClaudePromptTooLong("prompt is too long")
    _seed(store, n=10)
    report = PageGenerator(store, oncology, llm=_Never(), mega_threshold=4).generate(["e_big"])
    assert report.failed == 1


def test_no_page_call_thread_is_left_behind(tmp_path, oncology):
    before = threading.active_count()
    _page(tmp_path, oncology, 6, _Summarizer(fail_on="p030"))
    time.sleep(0.05)
    assert threading.active_count() <= before


def test_a_page_of_many_calls_logs_where_it_is(tmp_path, oncology, monkeypatch, caplog):
    monkeypatch.setattr(G, "PROGRESS_MIN_CALLS", 5)
    monkeypatch.setattr(G, "PROGRESS_MIN_GAP_S", 0)
    with caplog.at_level(logging.INFO, logger="ekg.generate.generator"):
        _page(tmp_path, oncology, 4, _Summarizer())
    lines = [r.getMessage() for r in caplog.records if "calls" in r.getMessage()]
    assert any("calls for its page" in m for m in lines) and any("/" in m and " h" in m for m in lines)


class _TooLongAbove(_Summarizer):
    """Raises a prompt too long for any call of more than `limit` pieces."""

    def __init__(self, limit: int):
        super().__init__()
        self._limit = limit

    def synthesize(self, entity_name, pieces):
        if len(pieces) > self._limit:
            with self._lock:
                self.calls.append(tuple(pieces))
            raise ClaudePromptTooLong("400: Prompt is too long")
        return super().synthesize(entity_name, pieces)


def test_a_prompt_too_long_is_asked_as_halves_and_the_page_builds(tmp_path, oncology):
    llm = _TooLongAbove(limit=2)                          # 4-piece chunks never fit; halves do
    report, bodies, _ = _page(tmp_path, oncology, 4, llm)
    assert report.failed == 0 and bodies["e_big"]


def test_a_page_whose_pieces_never_fit_two_to_a_call_fails_and_does_not_loop(tmp_path, oncology):
    llm = _TooLongAbove(limit=1)                          # no two pieces ever fit one call
    report, bodies, _ = _page(tmp_path, oncology, 4, llm)
    assert report.failed == 1 and bodies["e_big"] is None
    assert len(llm.calls) < 10 * G._tree_calls(50, 4)     # it stopped, it did not reduce forever
