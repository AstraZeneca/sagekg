"""`_merge_restated` gives what the all-pairs scan it replaced gave."""

from __future__ import annotations

import random

from ekg.claims.stage import (
    ClaimSpec,
    ClusterJudgment,
    _merge_restated,
    _same_values,
)


def _all_pairs(judgment: ClusterJudgment) -> ClusterJudgment:
    """The previous implementation, kept as the oracle."""
    claims = list(judgment.claims)
    into = list(range(len(claims)))
    for j in range(len(claims)):
        for i in range(j):
            if into[i] == i and _same_values(claims[i].proposition, claims[j].proposition):
                into[j] = i
                break
    if all(into[k] == k for k in range(len(claims))):
        return judgment
    support: dict[int, list[str]] = {}
    for k, c in enumerate(claims):
        dst = support.setdefault(into[k], [])
        dst.extend(x for x in c.support_note_ids if x not in dst)
    keep = sorted(support)
    pos = {old: new for new, old in enumerate(keep)}
    merged = [ClaimSpec(proposition=claims[k].proposition, support_note_ids=support[k]) for k in keep]
    pairs = set()
    for i, j in judgment.contradictions:
        if not (0 <= i < len(claims) and 0 <= j < len(claims)):
            continue
        a, b = pos[into[i]], pos[into[j]]
        if a != b:
            pairs.add((min(a, b), max(a, b)))
    return ClusterJudgment(claims=merged, contradictions=sorted(pairs))


_WORDS = ("overall survival", "progression free survival", "objective response rate",
          "median duration", "hazard ratio", "patients enrolled", "grade three events",
          "primary endpoint", "confirmed responses", "treatment arm")


def _random_judgment(rng: random.Random, n: int) -> ClusterJudgment:
    figures = [f"{rng.choice([0.58, 0.71, 12, 24, 30.5, 100])}" for _ in range(6)] + [""]
    claims = []
    for k in range(n):
        words = rng.sample(_WORDS, rng.choice([2, 3, 4]))
        fig = rng.choice(figures)
        extra = rng.choice(["", " in VOL-301", " at week 24", " (n=120)"])
        claims.append(ClaimSpec(proposition=f"The {' and '.join(words)} was {fig}{extra}.",
                                support_note_ids=[f"N{rng.randrange(n * 2)}" for _ in range(rng.randrange(1, 4))]))
    contradictions = [(rng.randrange(n + 2), rng.randrange(n + 2)) for _ in range(n // 3)]
    return ClusterJudgment(claims=claims, contradictions=contradictions)


def test_merge_matches_the_all_pairs_scan():
    rng = random.Random(7)
    for n in (0, 1, 2, 5, 40, 250):
        for _ in range(5):
            j = _random_judgment(rng, n)
            assert _merge_restated(j) == _all_pairs(j)


def test_claims_without_figures_never_merge():
    j = ClusterJudgment(claims=[ClaimSpec(proposition="Overall survival improved markedly.", support_note_ids=["a"]),
                                ClaimSpec(proposition="Overall survival improved markedly.", support_note_ids=["b"])],
                        contradictions=[])
    assert _merge_restated(j) == _all_pairs(j) == j
