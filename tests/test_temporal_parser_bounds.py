"""Pattern dates: identifiers and impossible years are not dates; real dates parse as before."""

from __future__ import annotations

from datetime import date

from ekg.core import DatePattern, DatePrecision, DateSource, Ordinal
from ekg.core.models import TemporalValue
from ekg.temporal import generators as G
from ekg.temporal.redate import _latest_candidates, _version_key

_DMY_NAME = DatePattern(regex=r"(?P<day>\d{2})-(?P<month>[A-Z][a-z]{2})-(?P<year>\d{4})",
                        precision=DatePrecision.DAY, confidence=Ordinal.HIGH)
_MDY = DatePattern(regex=r"(?P<month>\d{2})/(?P<day>\d{2})/(?P<year>\d{4})",
                   precision=DatePrecision.DAY, confidence=Ordinal.HIGH)
_YM = DatePattern(regex=r"(?P<month>\d{1,2})/(?P<year>\d{4})", confidence=Ordinal.HIGH)
_NAMED = DatePattern(regex=r"(?P<day>\d{1,2}) (?P<month>[a-z]+)\.? (?P<year>\d{2,4})",
                     confidence=Ordinal.HIGH)


def _dates(text, *pats):
    return [(v.start, v.precision) for v in G._apply_patterns(text, pats, DateSource.CONTENT)]


def test_identifiers_are_not_dates():
    for s in ("Ref 01-SPC-0100", "Lot 02-FDP-2201", "Doc 01-SPR-0076", "03-BDS-2023"):
        assert _dates(s, _DMY_NAME) == [], s


def test_years_outside_the_bounds_are_not_dates():
    assert _dates("24-Jun-2822", _DMY_NAME) == []
    assert _dates("11/19/6933", _MDY) == []
    assert _dates("04/10/0002", _MDY) == []
    assert _dates("01/01/1899", _MDY) == [] and _dates("01/01/1900", _MDY)
    assert _dates("12/31/2100", _MDY) and _dates("01/01/2101", _MDY) == []


def test_a_month_above_twelve_is_not_a_date():
    assert _dates("13/2024", _YM) == []


def test_real_dates_parse_as_before():
    assert _dates("06-Oct-2021", _DMY_NAME) == [(date(2021, 10, 6), DatePrecision.DAY)]
    assert _dates("27 Feb 24", _NAMED) == [(date(2024, 2, 27), DatePrecision.DAY)]
    assert _dates("10/06/2021", _MDY) == [(date(2021, 10, 6), DatePrecision.DAY)]


def test_german_and_french_month_names():
    assert _dates("01-Dez-2023", _DMY_NAME) == [(date(2023, 12, 1), DatePrecision.DAY)]
    assert _dates("12 Mai 2024", _NAMED) == [(date(2024, 5, 12), DatePrecision.DAY)]
    assert _dates("3 avr. 2022", _NAMED) == [(date(2022, 4, 3), DatePrecision.DAY)]


def test_declared_precision_does_not_exceed_the_match():
    year_only = DatePattern(regex=r"FY(?P<year>\d{4})", precision=DatePrecision.DAY, confidence=Ordinal.HIGH)
    assert _dates("FY2024", year_only) == [(date(2024, 1, 1), DatePrecision.YEAR)]


def test_resolver_versions_order_by_number():
    assert sorted(["adj-10", "adj-2", "adj-3"], key=_version_key) == ["adj-2", "adj-3", "adj-10"]

    def cand(v):
        return TemporalValue(start=date(2024, 1, 1), precision=DatePrecision.DAY,
                             source=DateSource.CONTENT, resolver_version=v)
    assert {c.resolver_version for c in _latest_candidates([cand("adj-2"), cand("adj-10"), cand(None)])} == {"adj-10"}
