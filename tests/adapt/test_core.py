"""Tests for `contract.py` and `audit/cues.py`, the pure core the four stages depend on.

`contract.py` defines the snapshots and `canonical_hash`, which digests every artefact in the
chain. `audit/cues.py` supplies `CueHitTable`, `classifier_window`, `score_term`, `wilson_lcb` and
`MIN_LEAK_SUPPORT` to `adapt/checks.py` and `adapt/stage1.py`.
"""
from __future__ import annotations

import json

import re
import subprocess

import sys

import unittest

from pathlib import Path

from ekg import adapt as _adapt                                         # noqa: E402
from ekg.adapt.audit import cues as C                                   # noqa: E402


from ekg.adapt.contract import (                                        # noqa: E402
    CorpusSnapshot, Decision, DocRecord, GenreSnapshot, ProfileSnapshot, canonical_hash,
)


def _profile() -> ProfileSnapshot:
    """A two-genre toy profile. `alpha` owns a cue that also appears in `beta` documents —
    the leak case — and a cue that appears nowhere — the dead case."""
    return ProfileSnapshot(
        name="toy",
        version="test-1",
        entity_types=("thing",),
        note_types=("fact",),
        genres=(
            GenreSnapshot(
                name="alpha", authority="high",
                cues=("alpha marker", "shared phrase", "never appears"),
                filename_tokens=(),
                declared_cues=("alpha marker", "never appears"),  # "shared phrase" = builtin
            ),
            GenreSnapshot(
                name="beta", authority="low",
                cues=("beta marker",), filename_tokens=(),
            ),
            # Declared but given no vocabulary: must show up as never-predicted.
            GenreSnapshot(name="gamma", authority="low", cues=(), filename_tokens=()),
        ),
        guard_token_pairs=(("positive", "negative"),),
        cue_scan_chars=50,
        engine_constants={"cue_score_cap": 3.0},
        source="synthetic",
    )

_TEXTS = {
    "a1": "alpha marker present here",
    "a2": "alpha marker and shared phrase both here",
    "a3": "shared phrase only",
    "a4": "x" * 60 + " alpha marker",       # cue exists but is outside the scan window
    "b1": "beta marker here",
    "b2": "beta marker plus shared phrase",  # the leak: an alpha cue in a beta document
}

def _corpus(labelled: bool = True) -> CorpusSnapshot:
    docs = []
    for doc_id in _TEXTS:
        label = ("alpha" if doc_id.startswith("a") else "beta") if labelled else None
        docs.append(DocRecord(doc_id=doc_id, text_path=f"{doc_id}.txt", genre_label=label,
                              content_hash=f"h_{doc_id}"))
    return CorpusSnapshot(corpus_id="toy", docs=tuple(docs), source="synthetic")

def run_probes(corpus, reader, probes, *, read_chars=None):
    """Feed each readable document to every probe's `observe` once.

    Returns the read-health counters the tests assert on.
    """
    probes, n_read, n_unreadable, n_empty = list(probes), 0, 0, 0
    for doc in corpus.docs:
        text = reader.read(doc, read_chars)
        if text is None:
            n_unreadable += 1
            continue
        n_read += 1
        n_empty += (not text.strip())
        for probe in probes:
            probe.observe(doc, text, corpus.mapped_label(doc))
    return {"n_docs_in_snapshot": len(corpus.docs), "n_read": n_read,
            "n_unreadable": n_unreadable, "n_empty_file": n_empty, "read_chars": read_chars}


class DictReader:
    """`TextReader` over a dict. Returns None for a missing key so the unreadable path is
    exercised without a filesystem."""

    def __init__(self, texts, missing=()):
        self.texts, self.missing = texts, set(missing)

    def read(self, doc, limit=None):
        if doc.doc_id in self.missing:
            return None
        t = self.texts.get(doc.doc_id)
        return None if t is None else (t if limit is None else t[:limit])

class FakeScorer:
    """Minimal `ScoringPort` that scores by counting each genre's cue hits, so the genre probe
    runs without the engine."""

    origin = "FakeScorer(test)"

    def __init__(self, profile, thr=0.5, empty_ids=()):
        self.profile, self.thr, self.empty_ids = profile, thr, set(empty_ids)

    def score(self, text, doc):
        w = text[: self.profile.cue_scan_chars].lower()
        return {g.name: float(sum(c in w for c in g.cues))
                for g in self.profile.genres if g.cues}

    #: Mirror the engine's `_confidence` constants, scaled to this fixture's 3-cue vocabulary.
    #: The engine takes the min of a leader term and a margin term, so an exact tie scores 0.0.
    STRONG_SIGNAL, MARGIN_SCALE = 3.0, 2.0

    def confidence(self, scores):
        if not scores:
            return 0.0
        ranked = sorted(scores.values(), reverse=True)
        leader = ranked[0]
        runner_up = ranked[1] if len(ranked) > 1 else 0.0
        return min(1.0, leader / self.STRONG_SIGNAL,
                   (leader - runner_up) / self.MARGIN_SCALE)

    def threshold(self):
        return self.thr

    def decide(self, text, doc):
        """Mirror `classify()`, including its all-zero behaviour.

        When every genre scores zero, `classify()` keeps `max()`'s pick (the first-declared genre,
        confidence 0.0) as a triage guess; this fake does the same. The no-signal judgement
        belongs to `Decision.is_no_signal` and the probe.
        """
        if doc.doc_id in self.empty_ids:
            return Decision(None, 0.0, True, "empty_text", {})
        s = self.score(text, doc)
        if not s:
            return Decision(None, 0.0, True, None, s)
        best = max(s, key=lambda g: s[g])
        conf = self.confidence(s)
        return Decision(best, conf, conf < self.thr, None, s)

#: The `ekg.adapt` package root, taken from the import system rather than a relative walk
#: from this test file.
ADAPT_ROOT = Path(_adapt.__file__).resolve().parent
REPO_ROOT = ADAPT_ROOT.parents[1]


class TestPurity(unittest.TestCase):
    """The structural rule: the core must not reach the engine."""

    def test_core_imports_no_ekg(self):
        """Importing the pure core loads no `ekg.*` module outside `ekg.adapt.*`.

        Runs in a subprocess so modules loaded by other tests do not leak in. The `ekg` and
        `ekg.adapt` package roots are admitted, and a second check asserts they stay import-free.
        """
        audit = sorted(p.stem for p in (ADAPT_ROOT / "audit").glob("*.py")
                       if not p.stem.startswith("_"))
        # `accept.py` and `versioning.py` belong to the pure core too.
        mods = ["ekg.adapt.contract", "ekg.adapt.accept", "ekg.adapt.versioning",
                *(f"ekg.adapt.audit.{m}" for m in audit)]
        probe = ("import importlib, sys, json\n"
                 f"for m in {mods!r}: importlib.import_module(m)\n"
                 "print(json.dumps(sorted(m for m in sys.modules "
                 "if m == 'ekg' or m.startswith('ekg.'))))\n")
        proc = subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT,
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0,
                         f"the pure core did not even import: {proc.stderr[-2000:]}")
        loaded = json.loads(proc.stdout.strip().splitlines()[-1])

        engine = [m for m in loaded if m != "ekg" and not m.startswith("ekg.adapt")]
        self.assertEqual(
            engine, [],
            f"importing {', '.join(mods)} reached the engine: {engine}. The core must stay "
            "runnable against nothing but itself — that is what makes the four stages a "
            "measurement of the engine rather than a part of it. Move the ekg import to ports/."
        )
        # The package roots are admitted above, so `ekg/__init__.py` and
        # `ekg/adapt/__init__.py` must stay import-free.
        for init in (REPO_ROOT / "ekg" / "__init__.py", ADAPT_ROOT / "__init__.py"):
            bad = [f"{init.name}:{i}" for i, line in
                   enumerate(init.read_text().splitlines(), 1)
                   if line.strip().startswith(("import ", "from "))
                   and "__future__" not in line]
            self.assertEqual(bad, [], f"{init} is no longer inert: {bad}. The purity test "
                                      "admits it as an empty package root.")

    def test_core_modules_declare_no_ekg_import(self):
        """No pure-core source file contains an absolute `ekg` import.

        Catches a lazy import inside a function, which the subprocess test would miss. The core
        imports its siblings relatively, so any absolute `ekg` import reaches outside it.
        """
        root = ADAPT_ROOT
        files = [root / "contract.py", root / "accept.py", root / "versioning.py",
                 *sorted((root / "audit").glob("*.py"))]
        offenders = []
        for f in files:
            for i, line in enumerate(f.read_text().splitlines(), 1):
                s = line.strip()
                if s.startswith(("import ekg", "from ekg")):
                    offenders.append(f"{f.name}:{i}")
        self.assertEqual(offenders, [], f"sagekg imported inside the pure core: {offenders}")

class TestContract(unittest.TestCase):

    def test_corpus_hash_ignores_text_path(self):
        """A corpus re-materialised at a new path hashes the same: the identity is the document
        set, and paths change between mounts."""
        a = _corpus()
        b = CorpusSnapshot(
            corpus_id="toy", docs=tuple(
                DocRecord(doc_id=d.doc_id, text_path=f"/somewhere/else/{d.doc_id}.txt",
                          genre_label=d.genre_label, content_hash=d.content_hash)
                for d in a.docs
            ), source="different mount",
        )
        self.assertEqual(a.snapshot_hash(), b.snapshot_hash())

    def test_corpus_hash_tracks_content(self):
        """Changed content changes the corpus hash, because `content_hash` is in the digest."""
        a = _corpus()
        changed = (DocRecord(doc_id="a1", text_path="a1.txt", genre_label="alpha",
                             content_hash="DIFFERENT"),) + a.docs[1:]
        b = CorpusSnapshot(corpus_id="toy", docs=changed, source="synthetic")
        self.assertNotEqual(a.snapshot_hash(), b.snapshot_hash())

    def test_corpus_hash_is_order_independent(self):
        a = _corpus()
        b = CorpusSnapshot(corpus_id="toy", docs=tuple(reversed(a.docs)), source="synthetic")
        self.assertEqual(a.snapshot_hash(), b.snapshot_hash())

    def test_profile_hash_tracks_cue_change(self):
        """Adding a cue to a genre changes the profile digest."""
        p = _profile()
        g = p.genres[0]
        mutated = ProfileSnapshot(
            **{**p.__dict__,
               "genres": (GenreSnapshot(name=g.name, authority=g.authority,
                                        cues=g.cues + ("new cue",),
                                        filename_tokens=g.filename_tokens,
                                        declared_cues=g.declared_cues),) + p.genres[1:]}
        )
        self.assertNotEqual(p.snapshot_hash(), mutated.snapshot_hash())

    def test_canonical_hash_normalises_containers(self):
        """Tuple vs list must not change a digest, or an artefact's hash would depend on
        which code path built it."""
        self.assertEqual(canonical_hash({"a": (1, 2)}), canonical_hash({"a": [1, 2]}))

    def test_mapped_label_applies_the_coarsening(self):
        c = CorpusSnapshot(
            corpus_id="x",
            docs=(DocRecord(doc_id="d", text_path="d.txt", genre_label="regulatory_summary"),),
            label_map={"regulatory_summary": "regulatory_review"},
        )
        self.assertEqual(c.mapped_label(c.docs[0]), "regulatory_review")

    def test_unlabelled_doc_maps_to_none_not_a_string(self):
        """An unlabelled document maps to `None`, not the string "None"."""
        c = _corpus(labelled=False)
        self.assertIsNone(c.mapped_label(c.docs[0]))
        self.assertEqual(c.labelled, ())

class TestWilson(unittest.TestCase):

    def test_zero_successes_gives_zero_lower_bound(self):
        self.assertEqual(C.wilson_lcb(0, 100), 0.0)

    def test_lower_bound_is_below_the_point_estimate(self):
        self.assertLess(C.wilson_lcb(5, 100), 0.05)

    def test_small_n_is_heavily_discounted(self):
        """1 of 10 is a 10% point estimate, above the 5% reject rate, but its lower bound is
        below it."""
        self.assertAlmostEqual(1 / 10, 0.10)
        self.assertLess(C.wilson_lcb(1, 10), C.REJECT_LEAK_RATE)

    def test_same_rate_at_large_n_is_not_discounted_away(self):
        """100 of 1000 is the same 10% rate, and its lower bound still exceeds the reject rate."""
        self.assertGreater(C.wilson_lcb(100, 1000), C.REJECT_LEAK_RATE)

    def test_degenerate_n(self):
        self.assertEqual(C.wilson_lcb(0, 0), 0.0)

    def test_min_leak_support_makes_one_doc_harmless(self):
        """At n = MIN_LEAK_SUPPORT a single document cannot clear the reject threshold."""
        self.assertLess(1 / C.MIN_LEAK_SUPPORT, C.REJECT_LEAK_RATE)

    def test_min_support_is_derived_from_the_rate_not_from_our_corpus(self):
        """`min_support_for_rate` returns the smallest n a single document cannot clear,
        `floor(1/rate) + 1`, checked over several rates."""
        for rate in (0.5, 0.2, 0.05, 0.01, 0.002):
            n = C.min_support_for_rate(rate)
            self.assertLess(1 / n, rate)                  # one doc cannot clear the bar
            self.assertGreaterEqual(1 / (n - 1), rate)     # and n is the SMALLEST such size
        self.assertGreaterEqual(C.MIN_LEAK_SUPPORT,
                                C.min_support_for_rate(C.REJECT_LEAK_RATE))
        with self.assertRaises(ValueError):
            C.min_support_for_rate(0.0)

    def test_the_leak_rule_is_an_argument_not_a_constant(self):
        """Both leak thresholds are arguments: an override reaches the verdict, and the row
        records the rule that produced it."""
        table = C.CueHitTable(terms=("t",), scan_chars=100)
        for i in range(100):
            table.observe(DocRecord(doc_id=f"a{i}", text_path="x"), "t", "alpha")
        for i in range(3):
            table.observe(DocRecord(doc_id=f"b{i}", text_path="x"), "t", "beta")
        totals = {"alpha": 100, "beta": 100}              # 3% leak into beta
        strict = C.score_term(table, "t", "alpha", totals, reject_leak_rate=0.01)
        loose = C.score_term(table, "t", "alpha", totals, reject_leak_rate=0.10)
        self.assertEqual(strict["verdict"], "REJECT")
        self.assertEqual(loose["verdict"], "watch")
        self.assertEqual(strict["rule"], {"reject_leak_rate": 0.01, "min_leak_support": 30})
        # At min_leak_support=200 beta is underpowered, so the interval rule does not reject.
        held = C.score_term(table, "t", "alpha", totals,
                            reject_leak_rate=0.01, min_leak_support=200)
        self.assertEqual(held["verdict_lcb"], "clean")

class TestCueHitTable(unittest.TestCase):

    def setUp(self):
        self.p = _profile()
        self.corpus = _corpus()
        self.totals = C.genre_totals(self.corpus)
        self.table = C.CueHitTable(
            terms=tuple(t for t, _ in C.profile_cue_terms(self.p)),
            scan_chars=self.p.cue_scan_chars,
        )
        self.health = run_probes(self.corpus, DictReader(_TEXTS), [self.table])

    def test_genre_totals(self):
        self.assertEqual(self.totals, {"alpha": 4, "beta": 2})

    def test_counts_documents_not_occurrences(self):
        """The engine scores 1.0 per matching cue regardless of frequency, so counting
        occurrences would measure something the classifier never uses."""
        t = C.CueHitTable(terms=("ha",), scan_chars=100)
        t.observe(DocRecord(doc_id="d", text_path="d.txt"), "ha ha ha ha", "alpha")
        self.assertEqual(t.hits["ha"]["alpha"], 1)

    def test_a_missing_scan_window_raises_instead_of_defaulting(self):
        """`CueHitTable` has no usable default scan window and raises without one.

        The window is the engine's `_CUE_SCAN_CHARS`, carried on `ProfileSnapshot`.
        """
        with self.assertRaises(ValueError):
            C.CueHitTable(terms=("t",))
        with self.assertRaises(ValueError):
            C.CueHitTable(terms=("t",), scan_chars=0)

    def test_scan_window_is_respected(self):
        """a4 has "alpha marker" at char 61, past the 50-char window, so it is not counted."""
        self.assertEqual(self.table.hits["alpha marker"]["alpha"], 2)   # a1, a2, not a4

    def test_matching_is_plain_substring_not_word_boundaried(self):
        """Matching follows the engine: `cue in text.lower()`, with no word boundaries."""
        t = C.CueHitTable(terms=("mark",), scan_chars=100)
        t.observe(DocRecord(doc_id="d", text_path="d.txt"), "BOOKMARKED", "alpha")
        self.assertEqual(t.hits["mark"]["alpha"], 1)

    def test_the_second_observable_separates_the_classifier_from_the_enumerator(self):
        """`hits` (what the classifier matches) and `reachable_hits` (what an enumerator could
        propose) are counted separately, and a term is probed only after it hits.

        The probe below is a trivial space-delimited stand-in; `observe`'s contract is under test.
        """
        def reach(window: str, term: str) -> bool:
            return f" {term} " in f" {window} "

        t = C.CueHitTable(terms=("inclusion criteria",), scan_chars=500, reachable_probe=reach)
        doc = DocRecord(doc_id="d", text_path="d.txt")
        # Substring for the classifier, glued for any enumerator: markup interior to the token.
        t.observe(doc, "eligibility <p>inclusion criteria</p> histologically", "alpha")
        t.observe(doc, "inclusion criteria listed below", "alpha")
        self.assertEqual(t.hits["inclusion criteria"]["alpha"], 2)             # classifier: both
        self.assertEqual(t.reachable_hits["inclusion criteria"]["alpha"], 1)   # enumerator: one
        self.assertEqual(t.reachable_total("inclusion criteria"), 1)
        # A term that never hits is never probed, so it cannot appear as reachable.
        self.assertEqual(t.reachable_hits.get("absent", {}), {})

    def test_the_second_observable_is_off_unless_asked_for(self):
        """Without a probe, `reachable_hits` stays empty rather than holding zeros that would read
        as 'never enumerable'."""
        t = C.CueHitTable(terms=("alpha marker",), scan_chars=100)
        t.observe(DocRecord(doc_id="d", text_path="d.txt"), "alpha marker here", "alpha")
        self.assertEqual(t.hits["alpha marker"]["alpha"], 1)
        self.assertEqual(dict(t.reachable_hits), {})

    def test_own_rate_uses_label_totals_as_denominator(self):
        """The denominator is labelled documents per genre, not readable ones, so rates do not
        move with corpus read health."""
        r = C.score_term(self.table, "alpha marker", "alpha", self.totals)
        self.assertEqual((r["own"], r["own_total"]), (2, 4))
        self.assertAlmostEqual(r["own_rate"], 0.5)

    def test_leak_is_a_rate_in_the_genre_it_leaked_into(self):
        """"shared phrase" hits a2, a3 (alpha) and b2 (beta): 1 of 2 beta docs = 50%."""
        r = C.score_term(self.table, "shared phrase", "alpha", self.totals)
        self.assertEqual(r["leaks"]["beta"]["n"], 1)
        self.assertAlmostEqual(r["leaks"]["beta"]["rate"], 0.5)
        self.assertEqual(r["verdict"], "REJECT")

    def test_dead_cue_is_clean_not_rejected(self):
        r = C.score_term(self.table, "never appears", "alpha", self.totals)
        self.assertEqual((r["total_hits"], r["verdict"]), (0, "clean"))

    def test_interval_verdict_spares_an_underpowered_genre(self):
        """On a 2-document genre the point estimate rejects "shared phrase" and the interval rule
        does not, but still reports the leak. Both verdicts are emitted."""
        r = C.score_term(self.table, "shared phrase", "alpha", self.totals)
        self.assertEqual(r["verdict"], "REJECT")
        self.assertEqual(r["verdict_lcb"], "clean")
        self.assertTrue(r["verdict_differs"])
        self.assertIn("beta", r["underpowered_genres"])
        self.assertTrue(r["leaks"]["beta"]["underpowered"])

    def test_the_point_estimate_verdict_is_unchanged_by_the_interval_rule(self):
        """The point-estimate verdict is unchanged by the interval rule, so decisions recorded in
        `pharma.py` stay reproducible."""
        for term, target in C.profile_cue_terms(self.p):
            r = C.score_term(self.table, term, target, self.totals)
            worst = max((v["rate"] for v in r["leaks"].values()), default=0.0)
            expect = ("REJECT" if worst >= C.REJECT_LEAK_RATE
                      else "watch" if worst > 0 else "clean")
            self.assertEqual(r["verdict"], expect, term)

    def test_worst_verdict_takes_the_union_of_evidence(self):
        """A cue that leaks in one slice and is clean in another is a rejected cue."""
        self.assertEqual(C.worst_verdict(["clean", "REJECT", "watch"]), "REJECT")
        self.assertEqual(C.worst_verdict(["clean", "watch"]), "watch")
        self.assertEqual(C.worst_verdict([]), "clean")

    def test_audit_attributes_a_cue_to_profile_or_engine(self):
        """A cue the profile never declared is attributed to the engine's built-in library."""
        a = C.cue_audit(self.table, self.p, self.totals)
        origin = {(r["term"], r["target"]): r["origin"] for r in a["rows"]}
        self.assertEqual(origin[("alpha marker", "alpha")], "profile")
        self.assertEqual(origin[("shared phrase", "alpha")], "engine_builtin")

    def test_audit_reports_both_leak_counts_and_the_gap(self):
        a = C.cue_audit(self.table, self.p, self.totals)["counts"]
        self.assertEqual(a["leaking_point_estimate"], 1)
        self.assertEqual(a["leaking_interval_lower_bound"], 0)
        self.assertEqual(a["flagged_only_by_point_estimate"], 1)

    def test_audit_dead_bucket(self):
        a = C.cue_audit(self.table, self.p, self.totals)
        self.assertIn(("never appears", "alpha", "profile"), a["dead"])

    def test_unlabelled_corpus_degrades_to_counts(self):
        """An unlabelled corpus yields counts and no leak verdict, without crashing."""
        corpus = _corpus(labelled=False)
        t = C.CueHitTable(terms=("alpha marker",), scan_chars=50)
        run_probes(corpus, DictReader(_TEXTS), [t])
        self.assertEqual(t.n_unlabelled, 6)
        self.assertEqual(t.hits["alpha marker"]["?"], 2)
        self.assertEqual(C.genre_totals(corpus), {})
        r = C.score_term(t, "alpha marker", "alpha", C.genre_totals(corpus))
        self.assertEqual(r["own_rate"], 0.0)     # no denominator, not a crash


if __name__ == "__main__":
    unittest.main(verbosity=2)
