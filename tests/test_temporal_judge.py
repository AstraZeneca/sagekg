"""The judge is asked only about flagged documents, points to an existing candidate, and degrades."""

from __future__ import annotations

from datetime import date

from ekg.core import DatePattern, DatePrecision, DateRole, DateRules, DateSource, Ordinal
from ekg.core.models import TemporalValue
from ekg.temporal import judge as J
from ekg.temporal.judge import JudgeDecision, LlmDateJudge
from ekg.temporal.resolve import resolve_valid_time

RUN = date(2026, 11, 18)
_RULES = DateRules(role_priority=(DateRole.EFFECTIVE_AT, DateRole.PUBLISHED_AT, DateRole.UPDATED_AT))


def _c(d, role=DateRole.UPDATED_AT, quote=None, conf=Ordinal.HIGH):
    return TemporalValue(start=d, precision=DatePrecision.DAY, role=role, source=DateSource.LLM,
                         confidence=conf, evidence_quote=quote or d.isoformat(), display=d.isoformat())


class _Judge:
    def __init__(self, decision=None, raises=None):
        self.decision, self.raises, self.calls = decision, raises, 0

    def choose(self, candidates, text, *, filename, roles):
        self.calls += 1
        self.seen = candidates
        if self.raises:
            raise self.raises
        return self.decision


def _resolve(cands, judge, text="", rules=_RULES):
    return resolve_valid_time(rel_path="x.pdf", filename="x.pdf", rules=rules, text=text,
                              extra_candidates=cands, judge=judge, run_date=RUN)[1]


def test_an_unflagged_document_never_asks():
    j = _Judge(JudgeDecision(0, "updated_at", "x"))
    res = _resolve([_c(date(2023, 6, 16)), _c(date(2022, 1, 1))], j)
    assert j.calls == 0 and res.valid_time.start == date(2023, 6, 16)


def test_a_future_winner_is_judged_and_the_pick_is_capped_at_medium():
    j = _Judge(JudgeDecision(0, "updated_at", "the revision date"))
    res = _resolve([_c(date(2073, 6, 16)), _c(date(2023, 6, 16))], j)
    assert j.calls == 1 and [c.start for c in j.seen] == [date(2023, 6, 16)]  # the future date is not shown
    assert res.valid_time.start == date(2023, 6, 16) and res.valid_time.confidence is Ordinal.MEDIUM
    assert not res.needs_review and res.reason.startswith("model pick 1/1")


def test_none_disagreement_or_failure_keep_the_rules_pick_for_review():
    cands = [_c(date(2073, 6, 16)), _c(date(2023, 6, 16))]
    for j in (_Judge(JudgeDecision(None, None, "none")), _Judge(raises=RuntimeError("boom"))):
        res = _resolve(cands, j)
        assert res.valid_time.start == date(2073, 6, 16)
        assert res.valid_time.confidence is Ordinal.LOW and res.needs_review and "flagged: future" in res.reason


def test_an_undecided_day_month_winner_is_judged():
    rules = DateRules(role_priority=(DateRole.EFFECTIVE_AT,), content_patterns=(DatePattern(
        regex=r"Effective (?P<month>\d{2})/(?P<day>\d{2})/(?P<year>\d{4})", role=DateRole.EFFECTIVE_AT,
        precision=DatePrecision.DAY, confidence=Ordinal.HIGH),))
    j = _Judge(JudgeDecision(None, None, "cannot tell"))
    res = _resolve([], j, text="Effective 05/03/2024", rules=rules)
    assert j.calls == 1 and "day/month order" in res.reason


def test_without_a_judge_the_result_is_todays():
    res = resolve_valid_time(rel_path="x.pdf", filename="x.pdf", rules=_RULES, text="",
                             extra_candidates=[_c(date(2073, 6, 16)), _c(date(2023, 6, 16))])[1]
    assert res.valid_time.start == date(2073, 6, 16) and res.valid_time.confidence is Ordinal.HIGH
    assert not res.needs_review


def test_the_llm_judge_needs_both_orders_to_agree(monkeypatch):
    cands = [_c(date(2023, 6, 16), quote="Rev 16 Jun 2023"), _c(date(2022, 2, 25), quote="Ref 25 Feb 2022")]
    replies = iter(['{"choice": 1, "role": "updated_at", "reason": "revision line"}',
                    '{"choice": 2, "role": "updated_at", "reason": "revision line"}'])
    monkeypatch.setattr(J, "call_claude", lambda *a, **k: next(replies))
    d = LlmDateJudge().choose(cands, "Rev 16 Jun 2023 ... Ref 25 Feb 2022", filename="f", roles=["updated_at"])
    assert d.index == 0 and d.role == "updated_at"
    replies2 = iter(['{"choice": 1, "role": "updated_at", "reason": "a"}', '{"choice": 1, "role": "updated_at", "reason": "b"}'])
    monkeypatch.setattr(J, "call_claude", lambda *a, **k: next(replies2))
    assert LlmDateJudge().choose(cands, "", filename="f", roles=["updated_at"]).index is None


def test_an_out_of_range_reply_is_a_failure(monkeypatch):
    monkeypatch.setattr(J, "call_claude", lambda *a, **k: '{"choice": 7, "role": "updated_at"}')
    import pytest
    with pytest.raises(ValueError):
        LlmDateJudge().choose([_c(date(2023, 6, 16))], "", filename="f", roles=["updated_at"])
