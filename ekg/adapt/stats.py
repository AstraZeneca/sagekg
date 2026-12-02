"""Null distributions, effect sizes and intervals for the miner.

At small denominators (a group of 10 documents) a rate moves ten points per document, so the
miner ranks by statistics with a known null rather than by raw rates. This module supplies:

1. An exact permutation null. Under label exchangeability, with the phrase's document
   frequency *k* fixed, the own-group count is Hypergeometric(N, k, n_g), so the one-sided tail
   is the permutation p-value in closed form (Fisher's exact test). No sampling or seed.
2. An effect size that stays finite when a cell is zero: log-odds with an informative
   Dirichlet prior (Monroe, Colaresi & Quinn 2008), prior shape from the phrase's corpus-wide
   rate. The z-score is scale-free, so one cutoff means the same on any corpus size.
3. Multiplicity control: Benjamini-Hochberg over the exact p-values.
4. Intervals resampled over near-duplicate families, not documents, since documents in one
   family are not independent. `wilson_lcb` (`audit/cues.py`) is the document-level version;
   the design effect is reported so the two can be compared.

The module makes no decisions. It returns p, q, delta, z and intervals; decision rules live in
`audit/cues.py` (cue leak) and `accept.py` (candidate admission).

The null assumes exchangeability within the strata conditioned on. Where groups come from
folder paths, same-folder documents are also near-duplicates and the unconditional null is
anti-conservative; use `mantel_haenszel_greater` (stratified) and the family bootstrap there.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from .knobs import KNOBS

# --------------------------------------------------------------------------------------------
# Knobs. Two are binding: they decide whether a candidate is reported at all.
# --------------------------------------------------------------------------------------------

KNOBS.add(
    "stats.fdr_q", unit="expected false discovery proportion", default=0.01, kind="prereg",
    binding=True, tuned_on="none",
    failure_low="too strict: real cues in small genres (n=10) never clear the bar, and the "
                "miner reports only the boilerplate of the largest genre",
    failure_high="too loose: the reported pool contains a predictable fraction of phrases "
                 "that concentrate by chance, and set-level selection optimises against noise",
    help="Benjamini-Hochberg level applied across the whole candidate pool of one run.",
)
KNOBS.add(
    "stats.min_support_docs", unit="documents", default=5, kind="prereg", binding=True,
    tuned_on="none",
    failure_low="a phrase seen in 1-2 documents can reach q<0.01 in a tiny group; the "
                "statistic is right and the phrase is still an accident of two files",
    failure_high="genres with few documents (regulatory_other, n=10) become unmineable, so "
                 "the miner silently only works for the majority genres",
    help="Absolute floor on own-group document count. A support floor, NEVER a primary "
         "criterion (plan §15.5: no absolute rate constant may decide a verdict).",
)
KNOBS.add(
    "stats.prior_strength", unit="pseudo-documents", default=1.0, kind="prereg",
    tuned_on="none",
    failure_low="approaches the unsmoothed log-odds: zero cells blow up and the ranking is "
                "led by phrases seen in one document",
    failure_high="over-shrinks toward the corpus rate; genuine genre markers in small groups "
                 "are pulled to delta~0 and rank below high-frequency boilerplate",
    help="alpha_0 of the informative Dirichlet prior, in pseudo-documents. The prior's SHAPE "
         "is calibrated (the phrase's corpus-wide rate); only its weight is chosen.",
)
KNOBS.add(
    "stats.bootstrap_iters", unit="resamples", default=2000, kind="prereg", tuned_on="none",
    failure_low="Monte-Carlo error in the interval endpoints becomes comparable to the "
                "interval width, so CIs move between runs of identical data",
    failure_high="cost only; 20k resamples over 1.7k families is seconds, but per candidate "
                 "across a 5k pool it is the dominant term",
    help="Family-level bootstrap resamples. Only the exact null is assumption-free; this "
         "interval is a resampling estimate and its seed is recorded.",
)
KNOBS.add(
    "stats.bootstrap_seed", unit="PRNG seed", default=20260822, kind="structural",
    help="Fixed so intervals are reproducible. Any seed is as good as any other; the value "
         "is recorded in the artefact so a rerun can be shown to be identical.",
)

# --------------------------------------------------------------------------------------------
# 1. The exact conditional (permutation) null
# --------------------------------------------------------------------------------------------

_LOG_TOL = math.log(1e-17)


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -math.inf
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1))


def hypergeom_logpmf(i: int, N: int, k: int, n: int) -> float:
    """log P(X = i) for X ~ Hypergeometric(population N, successes k, draws n)."""
    return _log_comb(k, i) + _log_comb(N - k, n - i) - _log_comb(N, n)


def hypergeom_sf(a: int, N: int, k: int, n: int) -> float:
    """P(X >= a) exactly — the one-sided label-permutation p-value for over-representation.

    Read the arguments as: of `N` documents, `k` contain the phrase and `n` are in the group;
    `a` of the group's documents contain it. Under exchangeable labels that is a hypergeometric
    draw, so this tail is the permutation p-value with no simulation.

    Summed in log space from `a` upward with a term recurrence, and truncated only when the
    provable remaining mass is below relative 1e-17. Exact at small n, where normal
    approximations fail.
    """
    if N <= 0 or n <= 0 or k <= 0:
        return 1.0
    if not (0 <= n <= N and 0 <= k <= N):
        raise ValueError(f"hypergeom_sf: bad table N={N} k={k} n={n}")
    lo = max(0, n - (N - k))
    hi = min(k, n)
    if a <= lo:
        return 1.0
    if a > hi:
        return 0.0
    log_term = hypergeom_logpmf(a, N, k, n)
    acc = log_term
    for i in range(a, hi):
        # pmf(i+1)/pmf(i) = ((k-i)/(i+1)) * ((n-i)/(N-k-n+i+1))
        num = (k - i) * (n - i)
        den = (i + 1) * (N - k - n + i + 1)
        if num <= 0 or den <= 0:
            break
        log_term += math.log(num) - math.log(den)
        acc = _logaddexp(acc, log_term)
        if num < den:  # past the mode: bound the geometric remainder and stop early
            ratio = num / den
            if log_term + math.log(ratio / (1.0 - ratio)) - acc < _LOG_TOL:
                break
    return min(1.0, math.exp(acc))


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    hi, lo = (a, b) if a > b else (b, a)
    return hi + math.log1p(math.exp(lo - hi))


def fisher_greater(a: int, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact p for the 2x2 table [[a, b], [c, d]] (rows: in group / not).

    Same computation as `hypergeom_sf`, provided under its usual name.
    """
    return hypergeom_sf(a, a + b + c + d, a + c, a + b)


def null_rate(k: int, N: int) -> float:
    """The rate a phrase would show in any group if its incidence were independent of grouping.

    Reported per candidate as a descriptive baseline. It is not the denominator of
    `Effect.lift`: `k` is corpus-wide and includes the group's own hits, so `own_rate / (k/N)`
    is capped at `1/prevalence` regardless of the cue.
    """
    return (k / N) if N else 0.0


def mantel_haenszel_greater(tables: Sequence[tuple[int, int, int, int]]) -> dict:
    """Stratified one-sided test over per-stratum 2x2 tables `(a, b, c, d)`.

    For groupings where documents are exchangeable only within a stratum (e.g. a folder-path
    grouping, where same-folder documents are also near-duplicates), the unconditional
    permutation null is anti-conservative. This conditions on the stratum margins.

    Normal approximation on the sum of hypergeometric cells (exact per-stratum enumeration
    across strata is a convolution and not worth it here); the continuity correction is
    included, and `n_strata` plus the total expected count are returned so a caller can see
    when the approximation is being pushed.
    """
    obs = exp = var = 0.0
    used = 0
    for a, b, c, d in tables:
        n1, n2 = a + b, c + d
        m1, N = a + c, a + b + c + d
        if N < 2 or n1 == 0 or n2 == 0 or m1 == 0 or m1 == N:
            continue
        used += 1
        obs += a
        exp += n1 * m1 / N
        var += n1 * n2 * m1 * (N - m1) / (N * N * (N - 1))
    if used == 0 or var <= 0:
        return {"p": 1.0, "n_strata_used": used, "observed": obs, "expected": exp}
    z = (obs - exp - 0.5) / math.sqrt(var)
    p = 0.5 * math.erfc(z / math.sqrt(2.0))
    return {"p": min(1.0, max(0.0, p)), "z": z, "n_strata_used": used,
            "observed": obs, "expected": exp,
            "approximation": "normal on sum of hypergeometric cells; trust it when "
                             "expected >= 5 and n_strata_used >= 2"}


# --------------------------------------------------------------------------------------------
# 2. Effect size
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Effect:
    """A signed, scale-free measure of concentration, plus its own standard error."""

    delta: float          # log-odds difference, own vs rest, Dirichlet-smoothed
    se: float
    z: float
    own_rate: float
    other_rate: float
    lift: float           # smoothed own_rate / other_rate — concentration against the complement
    n_own: int
    n_other: int
    k_own: int
    k_other: int

    def as_dict(self) -> dict:
        return {
            "delta": round(self.delta, 4), "se": round(self.se, 4), "z": round(self.z, 3),
            "own_rate": round(self.own_rate, 5), "other_rate": round(self.other_rate, 5),
            "lift": round(self.lift, 3), "n_own": self.n_own, "n_other": self.n_other,
            "k_own": self.k_own, "k_other": self.k_other,
        }


def log_odds_effect(k_own: int, n_own: int, k_other: int, n_other: int,
                    *, prior_strength: float = 1.0) -> Effect:
    """Monroe et al. log-odds-ratio with an informative Dirichlet prior, on document incidence.

    The prior's shape is the phrase's corpus-wide incidence rate; only its weight
    (`prior_strength`, in pseudo-documents) is a knob. Document incidence, not token frequency,
    is used because the classifier asks a yes/no question per document, and token counts would
    reward a phrase repeated many times in one file.

    `lift` is the incidence rate ratio against the complement (not the corpus), with half a
    document added to each cell (Haldane-Anscombe). A corpus-wide denominator includes the
    group's own hits, capping lift at `1/prevalence` and making the same threshold mean
    different things for groups of different size. The correction avoids division by zero for
    a cue that never leaks. The fixed half-document is used instead of the `prior_strength`
    prior because that prior scales with the corpus-wide rate, which would make rare phrases
    explode and reintroduce corpus-composition dependence. `lift` is thus a function of
    `(k_own, n_own, k_other, n_other)` only, all emitted by `as_dict`.

    With no leaks the ratio is `own_sm * 2 * (n_other + 1)`, so it grows with the complement
    size. Under independence `lift` is exactly 1.0.
    """
    n_all = n_own + n_other
    pi = ((k_own + k_other) / n_all) if n_all else 0.0
    a0 = max(0.0, float(prior_strength))
    ap, aq = a0 * pi, a0 * (1.0 - pi)
    own_p, own_q = k_own + ap, (n_own - k_own) + aq
    oth_p, oth_q = k_other + ap, (n_other - k_other) + aq
    if min(own_p, own_q, oth_p, oth_q) <= 0:      # a0 == 0 and an empty cell
        own_p, own_q = own_p + 0.5, own_q + 0.5
        oth_p, oth_q = oth_p + 0.5, oth_q + 0.5
    delta = math.log(own_p / own_q) - math.log(oth_p / oth_q)
    var = 1.0 / own_p + 1.0 / own_q + 1.0 / oth_p + 1.0 / oth_q
    se = math.sqrt(var)
    own_rate = (k_own / n_own) if n_own else 0.0
    oth_rate = (k_other / n_other) if n_other else 0.0
    # Haldane-Anscombe: half a document in each cell, not the `prior_strength` prior (see the
    # docstring). `oth_sm > 0` unconditionally.
    own_sm = (k_own + 0.5) / (n_own + 1.0)
    oth_sm = (k_other + 0.5) / (n_other + 1.0)
    return Effect(delta=delta, se=se, z=(delta / se if se else 0.0), own_rate=own_rate,
                  other_rate=oth_rate, lift=(own_sm / oth_sm if oth_sm > 0 else 0.0),
                  n_own=n_own, n_other=n_other, k_own=k_own, k_other=k_other)


# --------------------------------------------------------------------------------------------
# 3. Multiplicity
# --------------------------------------------------------------------------------------------

def bh_fdr(pvalues: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg step-up q-values, returned in the caller's input order.

    Monotone by construction (the running minimum from the largest p downward), so a candidate
    can never have a smaller q than one with a smaller p. Ties in p get the same q.
    """
    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvalues[i])
    q = [1.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, pvalues[i] * m / rank)
        q[i] = min(1.0, running)
    return q


def bh_threshold(pvalues: Sequence[float], q_level: float) -> float:
    """The largest p that BH admits at `q_level`, or 0.0 if nothing is admitted.

    Reported alongside the pool as the corpus-calibrated threshold.
    """
    m = len(pvalues)
    if m == 0:
        return 0.0
    ordered = sorted(pvalues)
    cut = 0.0
    for rank, p in enumerate(ordered, start=1):
        if p <= q_level * rank / m:
            cut = p
    return cut


# --------------------------------------------------------------------------------------------
# 4. Clustered intervals — families are the resampling unit
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ClusteredRate:
    rate: float
    lo: float
    hi: float
    n_docs: int
    n_clusters: int
    duplication_factor: float
    design_effect: float
    method: str

    def as_dict(self) -> dict:
        return {
            "rate": round(self.rate, 5), "ci_lo": round(self.lo, 5), "ci_hi": round(self.hi, 5),
            "n_docs": self.n_docs, "n_clusters": self.n_clusters,
            "duplication_factor": round(self.duplication_factor, 3),
            "design_effect": round(self.design_effect, 3), "method": self.method,
        }


def cluster_design_effect(clusters: Sequence[tuple[int, int]]) -> tuple[float, float]:
    """(design effect, intra-cluster correlation) for a binary rate over clusters `(hits, n)`.

    The ANOVA/moment estimator of rho, then deff = 1 + (m_bar - 1) * rho. This is the analytic
    cross-check on the bootstrap: the bootstrap interval should be about sqrt(deff) times
    wider than the naive Wilson interval.
    """
    n_c = len(clusters)
    n_docs = sum(n for _, n in clusters)
    if n_c < 2 or n_docs == 0:
        return 1.0, 0.0
    p = sum(h for h, _ in clusters) / n_docs
    if p in (0.0, 1.0):
        return 1.0, 0.0
    m_bar = n_docs / n_c
    msb = sum(n * ((h / n) - p) ** 2 for h, n in clusters if n) / (n_c - 1)
    msw = p * (1.0 - p)
    rho = 0.0 if msw <= 0 else max(0.0, min(1.0, (msb - msw) / (msw * (m_bar - 1)))) \
        if m_bar > 1 else 0.0
    return 1.0 + (m_bar - 1.0) * rho, rho


def family_bootstrap(clusters: Sequence[tuple[int, int]], *, iters: int = 2000,
                     seed: int = 20260822, alpha: float = 0.05) -> ClusteredRate:
    """Percentile CI for a rate, resampling CLUSTERS (families) with replacement.

    `clusters` is one `(hits, n_docs)` pair per family present in the group — including
    families with zero hits, because dropping them makes the interval falsely tight.
    A family of 40 near-identical documents contributes one draw, not forty.
    """
    n_c = len(clusters)
    n_docs = sum(n for _, n in clusters)
    if n_docs == 0:
        return ClusteredRate(0.0, 0.0, 0.0, 0, n_c, 0.0, 1.0, "empty")
    rate = sum(h for h, _ in clusters) / n_docs
    deff, _rho = cluster_design_effect(clusters)
    dup = n_docs / n_c if n_c else 0.0
    if n_c < 2 or iters <= 0:
        return ClusteredRate(rate, 0.0, 1.0, n_docs, n_c, dup, deff,
                             "no interval: fewer than 2 clusters")
    rng = random.Random(seed)
    draws = []
    for _ in range(iters):
        h = d = 0
        for _ in range(n_c):
            hi_, di_ = clusters[rng.randrange(n_c)]
            h += hi_
            d += di_
        draws.append(h / d if d else 0.0)
    draws.sort()
    lo = draws[max(0, int(math.floor((alpha / 2) * iters)))]
    hi = draws[min(iters - 1, int(math.ceil((1 - alpha / 2) * iters)) - 1)]
    return ClusteredRate(rate, lo, hi, n_docs, n_c, dup, deff,
                         f"family bootstrap, {iters} resamples, seed {seed}")


# --------------------------------------------------------------------------------------------
# 5. Partition agreement — for choosing and reporting on groupings
# --------------------------------------------------------------------------------------------

def _contingency(a: Mapping[str, str], b: Mapping[str, str]) -> tuple[dict, dict, dict, int]:
    keys = [k for k in a if k in b]
    cont: dict[tuple[str, str], int] = {}
    ra: dict[str, int] = {}
    rb: dict[str, int] = {}
    for k in keys:
        x, y = a[k], b[k]
        cont[(x, y)] = cont.get((x, y), 0) + 1
        ra[x] = ra.get(x, 0) + 1
        rb[y] = rb.get(y, 0) + 1
    return cont, ra, rb, len(keys)


def nmi(a: Mapping[str, str], b: Mapping[str, str]) -> float:
    """Normalised mutual information (nats, mean-entropy normalisation) over shared keys.

    Used as a diagnostic, not a selection criterion: NMI rises mechanically as a partition gets
    finer, so comparing a depth-1 path grouping against a depth-4 one on NMI would always pick
    depth 4. `ari` is the chance-corrected companion and is what selection uses.
    """
    cont, ra, rb, n = _contingency(a, b)
    if n == 0:
        return 0.0
    def H(counts: Mapping[str, int]) -> float:
        return -sum((c / n) * math.log(c / n) for c in counts.values() if c)
    ha, hb = H(ra), H(rb)
    if ha <= 0 or hb <= 0:
        return 0.0
    mi = 0.0
    for (x, y), c in cont.items():
        pxy = c / n
        mi += pxy * math.log(pxy / ((ra[x] / n) * (rb[y] / n)))
    return max(0.0, min(1.0, mi / ((ha + hb) / 2)))


def ari(a: Mapping[str, str], b: Mapping[str, str]) -> float:
    """Adjusted Rand index over shared keys — chance-corrected, so cluster counts may differ.

    Used to select a path grouping's depth without labels: pick the depth whose partition best
    agrees with the content-derived near-duplicate family partition. Zero means no better than a
    random partition with the same margins (e.g. filenames that are content hashes).
    """
    cont, ra, rb, n = _contingency(a, b)
    if n < 2:
        return 0.0
    c2 = lambda v: v * (v - 1) / 2.0                                    # noqa: E731
    idx = sum(c2(c) for c in cont.values())
    ea = sum(c2(c) for c in ra.values())
    eb = sum(c2(c) for c in rb.values())
    total = c2(n)
    expected = ea * eb / total if total else 0.0
    maximum = (ea + eb) / 2.0
    return 0.0 if maximum == expected else (idx - expected) / (maximum - expected)


def entropy_bits(counts: Iterable[int]) -> float:
    """Shannon entropy in bits of a partition's size vector — reported for group balance.

    Entropy far below log2(n_groups) means one group dominates, so the miner's leak
    denominator is mostly one genre's boilerplate.
    """
    cs = [c for c in counts if c > 0]
    n = sum(cs)
    if not cs or n == 0:
        return 0.0
    return -sum((c / n) * math.log2(c / n) for c in cs)


# --------------------------------------------------------------------------------------------
# Incidence-based coverage
# --------------------------------------------------------------------------------------------

def chao2(incidence: Sequence[int], n_samples: int) -> dict:
    """Chao2 richness with a log-transformed CI, plus the marginal new-information rate.

    `incidence[i]` is the number of sampling units in which candidate *i* was observed;
    `n_samples` is how many units were examined. The unit is the document family, not the
    document: counting near-duplicate documents separately inflates the doubletons and
    overstates coverage.

    Chao2 estimates the number of candidates that exist but were not seen, from singletons and
    doubletons, at no model cost since the incidence counts come from the measurement pass.

    `expected_new_per_additional_sample` is the Chao & Jost (2012) extrapolation one unit
    ahead: the expected number of new candidates from reading one more family. A stopping rule
    tests against this rate.

    The estimate depends on the candidate definition (normalisation decides whether two
    phrasings are one candidate), so it must be recomputed whenever that definition changes.
    """
    counts = [int(c) for c in incidence if int(c) > 0]
    s_obs = len(counts)
    q1 = sum(1 for c in counts if c == 1)
    q2 = sum(1 for c in counts if c == 2)
    m = int(n_samples)
    out: dict = {"s_obs": s_obs, "q1_singletons": q1, "q2_doubletons": q2, "n_samples": m,
                 "sampling_unit": "document family (A3: not the document — duplication factor "
                                  "4.86-5.71 on the frozen slices)"}
    if s_obs == 0 or m < 2:
        return {**out, "s_est": float(s_obs), "f0_unseen": 0.0, "coverage": None,
                "ci95": None, "expected_new_per_additional_sample": None,
                "why_undefined": "fewer than two sampling units, or nothing observed — Chao2 needs "
                                 "singletons and doubletons across units to estimate the unseen"}
    k = (m - 1) / m
    if q2 > 0:
        f0 = max(0.0, k * q1 * q1 / (2.0 * q2))
        r = q1 / q2
        var_f0 = q2 * (0.5 * k * r ** 2 + k * k * r ** 3 + 0.25 * k * k * r ** 4)
        estimator = "classic Chao2 (Q2 > 0)"
    else:
        f0 = max(0.0, k * q1 * (q1 - 1) / 2.0)
        s_est_tmp = s_obs + f0
        var_f0 = (k * q1 * (q1 - 1) / 2.0 + k * k * q1 * (2 * q1 - 1) ** 2 / 4.0
                  - (k * k * q1 ** 4) / (4.0 * s_est_tmp) if s_est_tmp else 0.0)
        estimator = "bias-corrected Chao2 (Q2 = 0)"
    s_est = s_obs + f0
    ci = None
    if f0 > 0 and var_f0 > 0:
        # Log transform: the unseen mass is right-skewed, and a symmetric interval can fall
        # below the number of candidates already observed.
        rr = math.exp(1.96 * math.sqrt(math.log(1.0 + var_f0 / (f0 * f0))))
        ci = [round(s_obs + f0 / rr, 3), round(s_obs + f0 * rr, 3)]
    # Extrapolation one unit ahead: q1/m * (1 - q1/(m*f0 + q1)) ** 1, the m*=1 case of
    # S(m + m*) = S_obs + f0 * [1 - (1 - q1/(m*f0 + q1)) ** m*].
    denom = m * f0 + q1
    new_next = f0 * (q1 / denom) if denom > 0 else 0.0
    return {**out, "estimator": estimator,
            "s_est": round(s_est, 3), "f0_unseen": round(f0, 3),
            "coverage": round(s_obs / s_est, 5) if s_est else None,
            "se_f0": round(math.sqrt(var_f0), 3) if var_f0 > 0 else 0.0,
            "ci95": ci,
            "expected_new_per_additional_sample": round(new_next, 4),
            "reading": "coverage is the estimated share of the candidate space observed. f0_unseen "
                       "is what we did not find, and the CI is on the total. The rate is the "
                       "expected number of NEW candidates from one more family."}
