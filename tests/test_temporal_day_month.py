"""Numeric day/month dates follow the order the same document writes its other dates in."""

from __future__ import annotations

from datetime import date

from ekg.core import DatePattern, DatePrecision, DateRules, Ordinal
from ekg.temporal.generators import candidates_from_content

_MDY = DateRules(content_patterns=(DatePattern(
    regex=r"(?P<month>\d{2})/(?P<day>\d{2})/(?P<year>\d{4})", precision=DatePrecision.DAY,
    confidence=Ordinal.HIGH),))
_DMY_DOT = DateRules(content_patterns=(DatePattern(
    regex=r"(?P<day>\d{2})\.(?P<month>\d{2})\.(?P<year>\d{4})", precision=DatePrecision.DAY,
    confidence=Ordinal.HIGH),))


def _got(text, rules=_MDY):
    return [(c.start, c.order_undecided) for c in candidates_from_content(text, rules)]


def test_two_day_first_dates_settle_an_ambiguous_one():
    got = _got("Signed 02/04/2022. Reviewed 30/03/2022 and 25/03/2022.")
    assert (date(2022, 4, 2), False) in got
    assert (date(2022, 3, 30), False) in got and (date(2022, 3, 25), False) in got


def test_month_first_evidence_keeps_the_pattern_reading():
    assert _got("02/04/2022, 03/25/2022, 03/30/2022")[0] == (date(2022, 2, 4), False)


def test_a_lone_ambiguous_date_reads_as_before_and_is_marked():
    assert _got("Signed 02/04/2022 only.") == [(date(2022, 2, 4), True)]


def test_one_vote_or_conflicting_votes_do_not_settle():
    assert _got("02/04/2022 and 30/03/2022")[0] == (date(2022, 2, 4), True)
    assert _got("02/04/2022, 30/03/2022, 03/25/2022")[0] == (date(2022, 2, 4), True)


def test_a_repeated_date_votes_once():
    assert _got("02/04/2022, 30/03/2022, 30/03/2022")[0] == (date(2022, 2, 4), True)


def test_only_the_same_separator_votes():
    assert _got("02/04/2022 then 30.03.2022 and 25.03.2022")[0] == (date(2022, 2, 4), True)


def test_equal_fields_are_not_ambiguous():
    assert _got("05/05/2022") == [(date(2022, 5, 5), False)]


def test_a_day_first_pattern_is_compared_in_its_own_order():
    assert _got("Released 04.02.2022; tested 25.01.2022 and 30.01.2022", _DMY_DOT)[0] == (date(2022, 2, 4), False)
    got = _got("Released 04.02.2022; tested 01.25.2022 and 01.30.2022", _DMY_DOT)
    assert got[0] == (date(2022, 4, 2), False)


def test_an_ambiguous_date_with_a_year_out_of_bounds_gives_none():
    assert _got("Ref 05/06/0100 issued 02/04/2022.") == [(date(2022, 2, 4), True)]
    assert _got("05/06/0100. Reviewed 30/03/2022 and 25/03/2022.") == [
        (date(2022, 3, 30), False), (date(2022, 3, 25), False)]
