"""A profile date pattern may capture a month name in `month`, and a two-digit year."""
import re
from datetime import date

from ekg.core.enums import DateRole, DateSource, Ordinal
from ekg.temporal.generators import _from_match


def _tv(regex, text):
    m = re.search(regex, text, re.IGNORECASE)
    return _from_match(m, role=DateRole.EFFECTIVE_AT, source=DateSource.CONTENT,
                       confidence=Ordinal.HIGH)


def test_a_month_name_in_the_month_group_keeps_day_precision():
    tv = _tv(r"(?P<day>\d{2})-(?P<month>[a-z]{3})-(?P<year>\d{4})", "Effective Date: 06-Oct-2021")
    assert tv.start == date(2021, 10, 6)


def test_a_two_digit_year_is_this_century():
    tv = _tv(r"(?P<day>\d{1,2}) (?P<mon1>[a-z]{3}) (?P<year>\d{2})\b", "Effective Date:27 Feb 24")
    assert tv.start == date(2024, 2, 27)
