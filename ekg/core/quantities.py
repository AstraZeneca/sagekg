"""Numeral surface forms — one quantity, two spellings.

A document may write `200 mg` while a note says "two hundred milligrams". FTS5 matches tokens
literally, so `200`, `two` and `hundred` are unrelated terms and a query using one spelling
cannot reach a body using the other.

`EXTRACT` asks the model to keep the document's own surface form. This module covers the query
side: given a query's text, it returns the alternative spellings of the integers in it, so
retrieval can search for both. The expansion happens at query time, so no re-index is needed.

Scope:

- **Integers only.** A decimal has too many spoken forms ("nought point five", "half a
  milligram") to enumerate reliably.
- **No units.** The number is what discriminates a quantity, and a unit lexicon is domain
  vocabulary, which the engine does not hold.
- **0 and 1 are not expanded.** Their word forms are ordinary function words ("one of the
  arms") and would add a term to almost every query.
"""

from __future__ import annotations

import re

_ONES: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
_TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}
#: Word forms that only ever multiply what precedes them.
_MULTIPLIERS: dict[str, int] = {"hundred": 100, "thousand": 1000}
#: Read as part of a number when it joins one ("two hundred and fifty"), ignored elsewhere.
_JOINER = "and"

_NUMBER_WORDS = frozenset(_ONES) | frozenset(_TENS) | frozenset(_MULTIPLIERS)

_ONE_WORD = {v: k for k, v in _ONES.items()}
_TEN_WORD = {v: k for k, v in _TENS.items()}

#: Below this, a number is not expanded in either direction (see the module docstring).
_MIN = 2
#: Above this, `int_to_words` declines: past a million the word form is not what prose uses.
_MAX = 999_999
#: A ceiling on how much one query may grow. A document quoting a table of figures would
#: otherwise turn one question into a hundred-term disjunction.
_MAX_GROUPS = 8

_TOKEN = re.compile(r"\w+")


def _under_hundred(n: int) -> str:
    if n < 20:
        return _ONE_WORD[n]
    tens, rest = divmod(n, 10)
    return _TEN_WORD[tens * 10] + ("" if rest == 0 else " " + _ONE_WORD[rest])


def _under_thousand(n: int) -> str:
    if n < 100:
        return _under_hundred(n)
    hundreds, rest = divmod(n, 100)
    head = _ONE_WORD[hundreds] + " hundred"
    return head if rest == 0 else head + " " + _under_hundred(rest)


def int_to_words(n: int) -> str | None:
    """`250` -> `"two hundred fifty"`. None when out of range.

    No `"and"`: callers match the words as a conjunction rather than a phrase, so
    "two hundred and fifty" still matches.
    """
    if not _MIN <= n <= _MAX:
        return None
    if n < 1000:
        return _under_thousand(n)
    thousands, rest = divmod(n, 1000)
    head = _under_thousand(thousands) + " thousand"
    return head if rest == 0 else head + " " + _under_thousand(rest)


def words_to_int(words: list[str]) -> int | None:
    """`["two", "hundred", "fifty"]` -> `250`. None when the run is not a readable number.

    A multiplier with nothing in front of it (`["hundred"]`) returns None rather than 100, since
    it is usually loose usage ("hundreds of sites").
    """
    total = current = 0
    seen = False
    for w in words:
        if w in _ONES:
            current += _ONES[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w in _MULTIPLIERS:
            if current == 0:
                return None
            if _MULTIPLIERS[w] == 1000:
                total += current * 1000
                current = 0
            else:
                current *= 100
        else:
            return None
        seen = True
    return total + current if seen else None


def _word_runs(tokens: list[str]) -> list[list[str]]:
    """Maximal runs of number words, with `and` kept only between two of them."""
    runs: list[list[str]] = []
    run: list[str] = []
    for tok in tokens:
        if tok in _NUMBER_WORDS:
            run.append(tok)
        elif tok == _JOINER and run:
            run.append(tok)
        else:
            if run:
                runs.append(run)
            run = []
    if run:
        runs.append(run)
    return [[w for w in r if w != _JOINER] for r in runs]


def numeral_variants(text: str) -> list[list[str]]:
    """The other spellings of the integers in `text`, as term GROUPS.

    Each group is the tokens of one alternative spelling, all of which must be present for it to
    match — `["two", "hundred"]` rather than the phrase `"two hundred"`, so "two hundred and
    fifty" still matches.

    Expands in both directions:

        >>> numeral_variants("volnaratinib 200 mg once daily")
        [['two', 'hundred']]
        >>> numeral_variants("two hundred milligrams once daily")
        [['200']]

    Returns [] when there is nothing to add, which is the common case.
    """
    tokens = [t.lower() for t in _TOKEN.findall(text)]
    groups: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    def add(group: list[str]) -> None:
        key = tuple(group)
        if key not in seen and not set(group) <= set(tokens):
            seen.add(key)
            groups.append(group)

    for tok in tokens:
        if tok.isdigit():
            words = int_to_words(int(tok))
            if words:
                add(words.split())
    for run in _word_runs(tokens):
        n = words_to_int(run)
        if n is not None and _MIN <= n <= _MAX:
            add([str(n)])
    return groups[:_MAX_GROUPS]
