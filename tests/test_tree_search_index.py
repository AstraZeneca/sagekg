"""The indexed `tree`/`enum` search returns exactly what the linear reference search returns."""

from __future__ import annotations

import random
import threading
from difflib import SequenceMatcher

import pytest

from ekg.resolve import backends
from ekg.resolve.backends import StrategyEnum, StrategyTree
from ekg.resolve.models import VocabularyTerm

_ALPH = "abcdefghijklmnopqrstuvwxyz0123456789 -éüß"


def _word(rng, lo=2, hi=12):
    return "".join(rng.choice(_ALPH) for _ in range(rng.randint(lo, hi))).strip() or "x"


def _vocab(rng, n=600):
    terms = []
    for i in range(n):
        label = " ".join(_word(rng) for _ in range(rng.randint(1, 4)))
        syns = [" ".join(_word(rng) for _ in range(rng.randint(1, 3))) for _ in range(rng.randint(0, 4))]
        if rng.random() < 0.05:
            syns.append(syns[0] if syns else label)            # the same surface twice in one term
        terms.append(VocabularyTerm(id=f"T{i}", label=label, synonyms=syns))
    for i in range(0, 60, 3):                                    # homonyms: one surface, several terms
        terms[i + 1].synonyms.append(terms[i].label)
    terms.append(VocabularyTerm(id="T_dup", label=terms[0].label.upper(), synonyms=["Abcxy"]))
    return terms


def _queries(rng, terms, k=200):
    surfaces = [s for t in terms for s in (t.label, *t.synonyms)]
    out = ["", "a", "zz", "abcde", "x" * 250, "é", "ab cd"]
    for _ in range(k):
        s = rng.choice(surfaces)
        op = rng.random()
        if op < 0.3:                                             # typo
            i = rng.randrange(len(s))
            s = s[:i] + rng.choice(_ALPH) + s[i + 1:]
        elif op < 0.5:                                           # truncation
            s = s[: max(1, len(s) * 2 // 3)]
        elif op < 0.65:                                          # a piece of a surface
            i = rng.randrange(len(s))
            s = s[i: i + rng.randint(3, 8)]
        elif op < 0.8:
            s = _word(rng, 3, 20)
        out.append(s.upper() if rng.random() < 0.2 else s)
    return out


@pytest.mark.parametrize("cls", [StrategyTree, StrategyEnum])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_indexed_search_equals_the_linear_reference(cls, seed):
    rng = random.Random(seed)
    terms = _vocab(rng)
    voc = cls("v", terms)
    for q in _queries(rng, terms):
        for n in (1, 5, 10, 50):
            assert [t.id for t in voc.search(q, n)] == [t.id for t in voc._search_linear(q, n)], (q, n)


def test_a_score_exactly_at_the_cutoff_is_kept():
    assert SequenceMatcher(None, "abcxy", "abcde").ratio() == 0.6
    voc = StrategyTree("v", [VocabularyTerm(id="A", label="abcxy"), VocabularyTerm(id="B", label="qqqqqqqq")])
    assert [t.id for t in voc.search("abcde", 5)] == [t.id for t in voc._search_linear("abcde", 5)] == ["A"]


def test_max_results_zero_or_less_behaves_as_the_reference():
    voc = StrategyTree("v", [VocabularyTerm(id="A", label="alpha beta")])
    assert voc.search("alpha", 0) == voc._search_linear("alpha", 0)
    with pytest.raises(ValueError):
        voc._search_linear("zzzzzz", 0)
    with pytest.raises(ValueError):
        voc.search("zzzzzz", 0)


def test_the_index_is_built_once_under_concurrent_searches(monkeypatch):
    built = []
    real = backends._SearchIndex

    class Counting(real):
        def __init__(self, *a, **k):
            built.append(1)
            super().__init__(*a, **k)

    monkeypatch.setattr(backends, "_SearchIndex", Counting)
    rng = random.Random(7)
    voc = StrategyTree("v", _vocab(rng, 400))
    barrier = threading.Barrier(8)

    def go():
        barrier.wait()
        voc.search("qwertyuiop", 5)

    threads = [threading.Thread(target=go) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(built) == 1
