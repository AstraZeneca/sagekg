"""Harmonize blocking clusters exactly as the all-pairs name comparison it replaced."""

from __future__ import annotations

import random
import string
from difflib import SequenceMatcher

import ekg.harmonize.blocking as B


def _all_pairs(ents, uf, on_row=None):
    """The previous comparison loop, kept as the oracle."""
    for i in range(len(ents)):
        for j in range(i + 1, len(ents)):
            if uf.find(ents[i]["id"]) != uf.find(ents[j]["id"]) and B._name_similar(
                    ents[i]["name"], ents[j]["name"]):
                uf.union(ents[i]["id"], ents[j]["id"])
        if on_row is not None:
            on_row(i)


def _names(rng: random.Random, n: int) -> list[str]:
    base = ["pembrolizumab", "nivolumab", "hek293 vrc master cell bank", "ology bioservices",
            "residual host cell dna", "bulk drug substance lot", "adeno associated virus",
            "x" * 210, "infectious titer assay by tcid50"]
    out = []
    for _ in range(n):
        w = list(rng.choice(base) if rng.random() < 0.7 else
                 "".join(rng.choice(string.ascii_lowercase + " ") for _ in range(rng.randrange(3, 40))))
        for _ in range(rng.choice([0, 0, 1, 2, 3])):  # small edits
            k = rng.randrange(len(w))
            op = rng.random()
            if op < 0.4:
                w[k] = rng.choice(string.ascii_lowercase)
            elif op < 0.7:
                del w[k]
            else:
                w.insert(k, rng.choice(string.ascii_lowercase))
        out.append("".join(w) or "a")
    return out


def _facts(rng: random.Random, n: int) -> list[dict]:
    return [{"id": f"e{k}", "type": rng.choice(["drug", "organization"]), "name": nm, "aliases": [],
             "grounding": None, "docs": set(), "provenance": None}
            for k, nm in enumerate(_names(rng, n))]


def test_blocking_matches_the_all_pairs_loop(monkeypatch):
    rng = random.Random(3)
    for n in (0, 1, 2, 30, 300):
        facts = _facts(rng, n)
        calls_new, calls_old = [], []
        new = B.block(facts, progress=lambda d, t: calls_new.append((d, t)))
        monkeypatch.setattr(B, "_union_similar_names", _all_pairs)
        old = B.block(facts, progress=lambda d, t: calls_old.append((d, t)))
        monkeypatch.undo()
        assert [[e["id"] for e in c] for c in new] == [[e["id"] for e in c] for c in old]
        assert calls_new == calls_old


def test_the_bounds_never_reject_a_similar_pair():
    rng = random.Random(5)
    names = [B.normalize_surface(x) for x in _names(rng, 400)]
    for a in names[:120]:
        for b in names:
            if len(a) < B._NAME_SIM_MIN_LEN or len(b) < B._NAME_SIM_MIN_LEN:
                continue
            if SequenceMatcher(None, a, b).ratio() >= B._NAME_SIM_CUTOFF:
                assert B._ratio_bound(min(len(a), len(b)), len(a) + len(b)) >= B._NAME_SIM_CUTOFF
                assert SequenceMatcher(None, a, b).quick_ratio() >= B._NAME_SIM_CUTOFF
