"""Tests for `stats.py` and `knobs.py`.

`adapt/checks.py` uses `bh_fdr`, `chao2`, `entropy_bits`, `fisher_greater`, `log_odds_effect`,
`nmi` and `ari` on the verification path; `Knobs` is how every stage reads a knob and reports its
provenance.
"""
from __future__ import annotations

import subprocess

import sys

import unittest

from pathlib import Path

from ekg.adapt.audit import cues as C                                   # noqa: E402

from ekg.adapt.contract import GenreSnapshot, ProfileSnapshot           # noqa: E402

from ekg.adapt.corpus import FolderView, MemoryView                     # noqa: E402


from ekg.adapt.knobs import KNOBS, KnobSpec, Knobs                     # noqa: E402


from ekg.adapt.stats import (                                           # noqa: E402
    ari, bh_fdr, bh_threshold, cluster_design_effect, family_bootstrap, fisher_greater,
    hypergeom_sf, log_odds_effect, nmi, null_rate,
)


def _cfg(**over) -> Knobs:
    """Knobs sized for a nine-document fixture, with every binding knob passed explicitly so the
    tests exercise the `override` path."""
    base = {
        "stats.fdr_q": 0.05,
        "stats.min_support_docs": 3,
    }
    base.update(over)
    return Knobs(KNOBS, overrides=base)


class TestStats(unittest.TestCase):
    def test_permutation_null_is_fisher_exact(self):
        """The hypergeometric tail equals the one-sided Fisher exact p-value to 12 places."""
        for a, b, c, d in ((5, 0, 0, 4), (3, 2, 1, 3), (10, 90, 5, 895), (0, 5, 5, 0)):
            n_own, k_all, N = a + b, a + c, a + b + c + d
            self.assertAlmostEqual(hypergeom_sf(a, N, k_all, n_own),
                                   fisher_greater(a, b, c, d), places=12)

    def test_a_phrase_in_no_document_of_its_group_has_p_one(self):
        self.assertAlmostEqual(hypergeom_sf(0, 100, 20, 10), 1.0, places=12)

    def test_full_concentration_at_n_ten_is_significant(self):
        """Full concentration at n=10, where a normal approximation would mislead, is significant."""
        p = hypergeom_sf(10, 1000, 10, 10)
        self.assertLess(p, 1e-20)

    def test_p_falls_as_concentration_rises(self):
        ps = [hypergeom_sf(a, 200, 40, 50) for a in (10, 20, 30, 40)]
        self.assertEqual(ps, sorted(ps, reverse=True))

    def test_null_rate_is_the_corpus_wide_rate(self):
        self.assertAlmostEqual(null_rate(40, 200), 0.2)

    def test_log_odds_sign_and_lift(self):
        e = log_odds_effect(40, 50, 5, 150, prior_strength=1.0)
        self.assertGreater(e.delta, 0)
        self.assertGreater(e.lift, 1.0)
        self.assertAlmostEqual(e.own_rate, 0.8)
        flipped = log_odds_effect(5, 150, 40, 50, prior_strength=1.0)
        self.assertLess(flipped.delta, 0)

    # `lift` is measured against the complement, not the corpus-wide rate, so it is not capped
    # at `1 / prevalence`. See `stats.log_odds_effect`.

    def test_lift_is_measured_against_the_complement_not_the_corpus(self):
        """A cue in 100% of a group and 0% elsewhere scores a high lift even when the group is
        80% of the corpus; a corpus-wide denominator would cap it at 1.25x."""
        e = log_odds_effect(8000, 8000, 0, 2000)
        self.assertGreater(e.lift, 100.0)
        self.assertAlmostEqual(e.own_rate, 1.0)
        self.assertAlmostEqual(e.other_rate, 0.0)

    def test_lift_does_not_depend_on_the_groups_share_of_the_corpus(self):
        """With own rate 80% and leak rate 5% fixed, `lift` agrees within 2% across three
        group prevalences, so it describes the cue rather than the corpus mix."""
        lifts = [log_odds_effect(int(0.8 * n_own), n_own, int(0.05 * n_oth), n_oth).lift
                 for n_own, n_oth in ((9000, 1000), (5000, 5000), (1000, 9000))]
        self.assertLess(max(lifts) / min(lifts), 1.02, f"lift moved with prevalence: {lifts}")

    def test_lift_is_exactly_one_under_independence(self):
        """Lift is 1.0 under independence; `prereg` knobs such as `min_lift=1.5` rely on that
        null point."""
        self.assertAlmostEqual(log_odds_effect(1000, 5000, 1000, 5000).lift, 1.0, places=6)

    def test_a_cue_that_leaks_nowhere_scores_high_and_not_zero(self):
        """A cue with zero hits outside its group gets a high lift, not a division by zero or 0.0."""
        e = log_odds_effect(50, 100, 0, 400)
        self.assertEqual(e.other_rate, 0.0)
        self.assertGreater(e.lift, 10.0)

    def test_lift_ignores_prior_strength_but_delta_does_not(self):
        """`lift` uses a fixed half-document smoothing and ignores `prior_strength`; `delta` uses it.

        The `stats.prior_strength` prior scales with the phrase's corpus rate, which would put
        corpus composition back into lift.
        """
        lifts = {log_odds_effect(3, 270, 0, 8104, prior_strength=a).lift for a in (0.0, 1.0, 50.0)}
        self.assertEqual(len(lifts), 1, f"lift moved with prior_strength: {lifts}")
        self.assertLess(lifts.pop(), 1000.0)
        deltas = {log_odds_effect(3, 270, 0, 8104, prior_strength=a).delta for a in (0.0, 1.0, 50.0)}
        self.assertEqual(len(deltas), 3)

    def test_prior_shrinks_a_thin_effect_more_than_a_thick_one(self):
        thin = abs(log_odds_effect(2, 2, 0, 200, prior_strength=10.0).delta)
        thick = abs(log_odds_effect(200, 200, 0, 200, prior_strength=10.0).delta)
        self.assertLess(thin, thick)

    def test_bh_is_monotone_and_bounded(self):
        q = bh_fdr([0.001, 0.008, 0.039, 0.041, 0.042, 0.9])
        self.assertEqual(len(q), 6)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in q))
        self.assertEqual(q, sorted(q), "BH q-values must not decrease with p")

    def test_bh_threshold_is_the_calibrated_cutoff(self):
        ps = [0.001, 0.002, 0.5, 0.6]
        t = bh_threshold(ps, 0.05)
        self.assertGreaterEqual(t, 0.002)
        self.assertLess(t, 0.5)

    def test_bh_threshold_is_zero_when_nothing_survives(self):
        self.assertEqual(bh_threshold([0.4, 0.6, 0.9], 0.01), 0.0)

    def test_family_bootstrap_is_seed_deterministic(self):
        clusters = [(3, 3), (0, 4), (2, 5), (0, 2), (5, 5)]
        a = family_bootstrap(clusters, iters=200, seed=7)
        b = family_bootstrap(clusters, iters=200, seed=7)
        self.assertEqual(a.as_dict(), b.as_dict())
        self.assertLessEqual(a.lo, a.rate)
        self.assertLessEqual(a.rate, a.hi)

    def test_zero_hit_families_widen_the_interval(self):
        """Zero-hit families widen the bootstrap interval; dropping them makes it falsely tight."""
        with_zeros = family_bootstrap([(5, 5), (0, 5), (5, 5), (0, 5)], iters=400, seed=1)
        without = family_bootstrap([(5, 5), (5, 5)], iters=400, seed=1)
        self.assertGreater(with_zeros.hi - with_zeros.lo, without.hi - without.lo)

    def test_design_effect_matches_the_duplication_factor_for_identical_copies(self):
        deff, rho = cluster_design_effect([(5, 5), (0, 5), (5, 5), (0, 5)])
        self.assertAlmostEqual(rho, 1.0, places=6)
        self.assertAlmostEqual(deff, 5.0, places=6)

    def test_ari_is_chance_corrected_where_nmi_is_not(self):
        """ARI scores the one-document-per-group partition near zero; NMI credits it well above.

        This is why ARI selects the grouping: NMI rewards a finer partition for being finer.
        """
        truth = {f"d{i}": "a" if i < 6 else "b" for i in range(12)}
        singletons = {f"d{i}": f"g{i}" for i in range(12)}
        self.assertAlmostEqual(ari(truth, truth), 1.0, places=9)
        self.assertAlmostEqual(nmi(truth, truth), 1.0, places=9)
        self.assertLess(ari(singletons, truth), 0.15)
        self.assertGreater(nmi(singletons, truth), 0.4)
        self.assertGreater(nmi(singletons, truth), ari(singletons, truth) + 0.25)

    def test_ari_is_near_zero_for_a_partition_that_ignores_the_truth(self):
        truth = {f"d{i}": "a" if i < 6 else "b" for i in range(12)}
        interleaved = {f"d{i}": "x" if i % 2 == 0 else "y" for i in range(12)}
        self.assertLess(abs(ari(interleaved, truth)), 0.2)

class TestKnobs(unittest.TestCase):
    def test_a_binding_knob_nobody_supplied_is_named_in_the_report(self):
        """A binding knob left at its default resolves normally and is listed in the report's
        `binding_accepted_at_default`."""
        cfg = Knobs(KNOBS)
        cfg.f("stats.fdr_q")
        self.assertEqual(cfg.resolve("stats.fdr_q").source, "default")
        self.assertIn("stats.fdr_q", cfg.report()["binding_accepted_at_default"])

    def test_a_supplied_binding_knob_is_not_in_that_list(self):
        cfg = Knobs(KNOBS, prereg={"stats.fdr_q": 0.02})
        cfg.f("stats.fdr_q")
        self.assertEqual(cfg.report()["binding_accepted_at_default"], [])

    def test_override_beats_prereg_beats_default(self):
        cfg = Knobs(KNOBS, prereg={"stats.fdr_q": 0.02}, overrides={"stats.fdr_q": 0.03})
        self.assertAlmostEqual(cfg.f("stats.fdr_q"), 0.03)
        self.assertEqual(cfg.resolve("stats.fdr_q").source, "override")
        self.assertEqual(Knobs(KNOBS, prereg={"stats.fdr_q": 0.02}).resolve(
            "stats.fdr_q").source, "prereg")

    def test_unknown_knob_is_refused_at_construction(self):
        with self.assertRaises(KeyError):
            Knobs(KNOBS, overrides={"stats.not_a_knob": 1})

    def test_digest_moves_when_a_knob_moves(self):
        a, b = _cfg(), _cfg(**{"stats.fdr_q": 0.04})
        for c in (a, b):
            c.f("stats.fdr_q")
        self.assertNotEqual(a.digest(), b.digest())

    def test_digest_covers_only_knobs_actually_read(self):
        cfg = _cfg()
        before = cfg.digest()
        cfg.f("stats.fdr_q")
        self.assertNotEqual(before, cfg.digest())

    def test_a_tunable_knob_must_document_both_failure_directions(self):
        with self.assertRaises(ValueError):
            KnobSpec(id="x.y", unit="things", default=1, kind="prereg", failure_low="",
                     failure_high="something")

    def test_structural_knobs_are_exempt(self):
        KnobSpec(id="x.z", unit="seed", default=1, kind="structural",
                 failure_low="", failure_high="")

if __name__ == "__main__":
    unittest.main(verbosity=2)
