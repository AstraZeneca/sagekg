"""Cue-level audit: what every genre cue fires on, and where it leaks.

Pure: no ekg imports, no filesystem. An accumulator consumes `(DocRecord, text)` pairs, so it
is testable on a handful of synthetic documents.

The table `term -> genre -> n_docs_containing` answers two questions:

  1. Candidate screening. For a proposed cue: does it fire in its target genre, and does it
     fire in any other? A candidate firing in another genre is a defect.
  2. Current-profile audit. For an in-use cue: is it dead (fires nowhere), is it doing the
     work (own-genre rate), and is it leaking into a genre it does not belong to?

Hit counts need no labels; labels are needed only to group by genre, so on an unlabelled
corpus the output is hit counts with no leak verdict.

A leak matters by rate in the genre it leaked into, not by count: three hits in a few hundred
documents is noise, three in ten would move a routing decision. Denominators are per-genre totals.

Matching semantics are the engine's: lowercase plain substring over the first
`cue_scan_chars` characters (`_signal_scores` does `c in decoded.text[:_CUE_SCAN_CHARS].lower()`).
Not tokenised, not word-bounded, not stemmed. The window arrives via
`ProfileSnapshot.cue_scan_chars`, imported from engine source by the port.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..contract import CorpusSnapshot, DocRecord, ProfileSnapshot

#: A leak at or above this rate in any other genre rejects the cue.
REJECT_LEAK_RATE = 0.05

#: Minimum documents in a genre before its leak rate counts as evidence rather than noise. In a
#: small genre a single document can exceed the reject rate. 30 ensures one document cannot
#: exceed REJECT_LEAK_RATE (1/30 = 3.3%).
#:
#: Coupled to REJECT_LEAK_RATE = 0.05: the general rule is `n > 1/rate`
#: (`min_support_for_rate`, 21 at 5%), and 30 rounds that up for headroom. A caller who changes
#: the rate must change this too; both are arguments and both are stamped into the artefact.
MIN_LEAK_SUPPORT = 30


def min_support_for_rate(rate: float) -> int:
    """Smallest genre size at which one document no longer clears `rate`.

    The scale-free form of MIN_LEAK_SUPPORT; use it when the reject rate is not 5%."""
    if rate <= 0:
        raise ValueError("reject rate must be positive")
    from math import floor
    return floor(1.0 / rate) + 1

_VERDICT_ORDER = {"REJECT": 0, "watch": 1, "clean": 2}


def classifier_window(text: str, scan_chars: int) -> str:
    """The exact string the engine's classifier matches cues against.

    The single definition, used by `CueHitTable.observe` and by every miner via
    `corpus.CorpusView.window`, so proposed strings can always be confirmed by the measurer.
    `tests/` asserts the two paths agree.
    """
    if scan_chars <= 0:
        raise ValueError("scan_chars must be the engine's cue window, never a literal 0")
    return text[:scan_chars].lower()


def wilson_lcb(k: int, n: int, z: float = 1.96) -> float:
    """Wilson score-interval lower bound for k successes in n trials.

    A leak rate from a small sample compared against a fixed threshold is unreliable, so the
    reject rule uses the lower bound. Wilson rather than the normal approximation because it
    stays well-behaved at k = 0 and small n.

    The lower bound is used both for leaks (do not condemn a cue on noise) and for own-genre
    rates (do not credit a cue on noise).
    """
    if n <= 0:
        return 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = p + z2 / (2 * n)
    margin = z * ((p * (1 - p) / n + z2 / (4 * n * n)) ** 0.5)
    return max(0.0, (centre - margin) / denom)


@dataclass
class CueHitTable:
    """Streaming accumulator: for each term, how many docs of each genre contain it.

    Counts documents, not occurrences: the classifier scores `1.0` per matching cue however
    often it appears.

    Optionally also counts, per document, whether a proposer could have produced the string
    (see `reachable_probe`).
    """

    terms: tuple[str, ...]
    #: term -> genre -> n docs
    hits: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    #: term -> genre -> n docs where the term occurs in a form an enumerator could have produced.
    #: Empty unless `reachable_probe` is supplied.
    reachable_hits: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    #: genre -> n docs seen (readable). Distinct from label totals; see `own_rate`.
    seen: Counter = field(default_factory=Counter)
    n_docs: int = 0
    n_unlabelled: int = 0
    #: Docs whose text was shorter than the scan window; a corpus of stubs makes every cue
    #: look dead for reasons unrelated to the cue.
    n_short: int = 0
    #: The engine's cue window, from `ProfileSnapshot.cue_scan_chars`. The default 0 is
    #: rejected, so a caller must pass the engine's value.
    scan_chars: int = 0
    #: Optional `(window, term) -> bool`: could an enumerator have emitted this exact string
    #: from this window. `hits` counts what the classifier can match; `reachable_hits` counts
    #: what a token-bounded enumerator could have proposed (e.g. `payment terms` inside
    #: `<p>payment terms:</p>` matches but may not be cut out as a token run). Injected so
    #: this module depends on no enumerator; the four stages leave it None.
    reachable_probe: object = None

    def __post_init__(self) -> None:
        if self.scan_chars <= 0:
            raise ValueError(
                "scan_chars must be the engine's cue window (ProfileSnapshot.cue_scan_chars, "
                "imported from ekg.classify.classify._CUE_SCAN_CHARS) — never a literal"
            )
        # Pre-lowered once: |terms| substring searches per document is the assay's hot loop.
        self._terms = tuple(t.lower() for t in self.terms)

    def observe(self, doc: DocRecord, text: str, genre: str | None) -> None:
        window = classifier_window(text, self.scan_chars)
        self.n_docs += 1
        if len(text) < self.scan_chars:
            self.n_short += 1
        key = genre if genre is not None else "?"
        if genre is None:
            self.n_unlabelled += 1
        self.seen[key] += 1
        probe = self.reachable_probe
        for term in self._terms:
            if term in window:
                self.hits[term][key] += 1
                # Only hitting terms are probed; a term absent from the window cannot occur
                # token-aligned either.
                if probe is not None and probe(window, term):
                    self.reachable_hits[term][key] += 1

    def total(self, term: str) -> int:
        return sum(self.hits.get(term, Counter()).values())

    def reachable_total(self, term: str) -> int:
        return sum(self.reachable_hits.get(term, Counter()).values())


def score_term(table: CueHitTable, term: str, target: str,
               genre_totals: dict[str, int], *,
               reject_leak_rate: float = REJECT_LEAK_RATE,
               min_leak_support: int = MIN_LEAK_SUPPORT) -> dict:
    """Own-genre rate, per-genre leak rates and a verdict for one term.

    `genre_totals` is passed in rather than taken from `table.seen`: the denominator is the
    number of labelled documents per genre, including unreadable ones, so rates do not shift
    with the unreadable fraction.
    """
    h = table.hits.get(term, Counter())
    own = h.get(target, 0)
    own_total = genre_totals.get(target, 0)
    own_rate = (own / own_total) if own_total else 0.0

    leaks = {}
    for genre, n in h.items():
        if genre == target:
            continue
        denom = genre_totals.get(genre, 0)
        leaks[genre] = {
            "n": n,
            "rate": (n / denom) if denom else 0.0,
            "denom": denom,
            "rate_lcb": wilson_lcb(n, denom),
            "underpowered": denom < min_leak_support,
        }

    worst = max((v["rate"] for v in leaks.values()), default=0.0)
    # Point-estimate verdict against a fixed threshold, reported for reference. `verdict_lcb`
    # is the one to act on.
    verdict = "REJECT" if worst >= reject_leak_rate else ("watch" if worst > 0.0 else "clean")

    # Interval verdict: compares the Wilson lower bound (a cue is condemned only when the leak
    # is real at 95%), and excludes genres below min_leak_support from the reject decision
    # while still reporting them, so the smallest stratum cannot govern the vocabulary.
    powered = {g: v for g, v in leaks.items() if not v["underpowered"]}
    worst_lcb = max((v["rate_lcb"] for v in powered.values()), default=0.0)
    verdict_lcb = (
        "REJECT" if worst_lcb >= reject_leak_rate
        else ("watch" if any(v["n"] for v in powered.values()) else "clean")
    )
    return {
        "term": term, "target": target,
        # Stamped on every row: a verdict is meaningless without its thresholds.
        "rule": {"reject_leak_rate": reject_leak_rate, "min_leak_support": min_leak_support},
        "own": own, "own_total": own_total, "own_rate": own_rate,
        "own_rate_lcb": wilson_lcb(own, own_total),
        "leaks": leaks, "worst_leak_rate": worst, "verdict": verdict,
        "worst_leak_rate_lcb": worst_lcb, "verdict_lcb": verdict_lcb,
        "underpowered_genres": sorted(g for g, v in leaks.items() if v["underpowered"]),
        "verdict_differs": verdict != verdict_lcb,
        "total_hits": sum(h.values()),
    }


def worst_verdict(verdicts) -> str:
    """Worst verdict across slices: a cue that leaks in any corpus is rejected."""
    vs = [v for v in verdicts if v in _VERDICT_ORDER]
    return min(vs, key=lambda v: _VERDICT_ORDER[v]) if vs else "clean"


def genre_totals(corpus: CorpusSnapshot) -> dict[str, int]:
    """Labelled documents per mapped genre, over the whole snapshot (readable or not)."""
    c: Counter = Counter()
    for doc in corpus.docs:
        g = corpus.mapped_label(doc)
        if g is not None:
            c[g] += 1
    return dict(c)


# ------------------------------------------------------------------ profile-cue audit


def profile_cue_terms(profile: ProfileSnapshot) -> list[tuple[str, str]]:
    """(cue, owning genre) for every effective cue in the profile.

    Effective means post-union with the engine's built-in library. A cue shared by two genres
    appears twice, since its leak profile is measured per owner.
    """
    return [(cue, g.name) for g in profile.genres for cue in g.cues]


def cue_audit(table: CueHitTable, profile: ProfileSnapshot,
              totals: dict[str, int], *,
              reject_leak_rate: float = REJECT_LEAK_RATE,
              min_leak_support: int = MIN_LEAK_SUPPORT) -> dict:
    """Cue scorecard for the profile currently in force.

    Buckets that drive action, in the order a reviewer should read them:

      * `dead`     fires on nothing. Removing it cannot change routing on this corpus, but a
                   cue written for vocabulary absent here is expected to be dead, so this
                   bucket is a question, not a verdict.
      * `leaking`  fires >= the reject rate in a genre that does not own it; it can mis-route.
      * `carrying` fires in its own genre and below the reject rate elsewhere.
      * `own_zero_other_nonzero` fires only outside its own genre; it can only push the wrong
                   genre up.
    """
    rows = [
        score_term(table, cue, owner, totals,
                   reject_leak_rate=reject_leak_rate, min_leak_support=min_leak_support)
        for cue, owner in profile_cue_terms(profile)
    ]
    declared = {(c, g.name) for g in profile.genres for c in g.declared_cues}
    for r in rows:
        # A cue the profile never declared comes from the engine's built-in library.
        r["origin"] = "profile" if (r["term"], r["target"]) in declared else "engine_builtin"

    dead = [r for r in rows if r["total_hits"] == 0]
    only_other = [r for r in rows if r["own"] == 0 and r["total_hits"] > 0]
    leaking = [r for r in rows if r["worst_leak_rate"] >= reject_leak_rate]
    leaking_lcb = [r for r in rows if r["verdict_lcb"] == "REJECT"]
    carrying = [r for r in rows if r["own"] > 0 and r["worst_leak_rate"] < reject_leak_rate]
    return {
        "n_cues": len(rows),
        "counts": {
            "dead": len(dead), "leaking": len(leaking), "carrying": len(carrying),
            "own_zero_other_nonzero": len(only_other),
            # Both reported; the gap shows how much of the point-estimate alarm comes from
            # strata too small to carry a rate.
            "leaking_point_estimate": len(leaking),
            "leaking_interval_lower_bound": len(leaking_lcb),
            "flagged_only_by_point_estimate": len(
                {r["term"] for r in leaking} - {r["term"] for r in leaking_lcb}
            ),
        },
        "underpowered_genres": sorted(
            {g for r in rows for g in r["underpowered_genres"]}
        ),
        "min_leak_support": min_leak_support,
        "reject_leak_rate": reject_leak_rate,
        #: The support the coupling rule implies for this rate, shown beside the value in force.
        "min_support_implied_by_rate": min_support_for_rate(reject_leak_rate),
        "leaking_lcb": sorted(
            ((r["term"], r["target"], r["origin"], round(r["worst_leak_rate_lcb"], 4))
             for r in leaking_lcb), key=lambda t: -t[3]
        ),
        "dead": sorted((r["term"], r["target"], r["origin"]) for r in dead),
        "own_zero_other_nonzero": sorted(
            (r["term"], r["target"], r["origin"], r["total_hits"]) for r in only_other
        ),
        "leaking": sorted(
            ((r["term"], r["target"], r["origin"], round(r["worst_leak_rate"], 4))
             for r in leaking), key=lambda t: -t[3]
        ),
        "rows": rows,
    }
