"""Tests for the profile adaptation assay: the four stages and the chain between them.

    python3 -m unittest discover -s tests/adapt -v

`test_propose.py` covers the propose/review/render loop. This file covers the invariants that
fail without an error, each producing a clean-looking artefact that is wrong:

1. **Entity types are counted by instance, on held-out documents.** A type whose instances
   only appear in sampled documents is rejected with that reason, because in-sample agreement
   is not a prediction.

2. **`extra="ignore"`.** `DomainProfile.model_config` is `{}`, so pydantic drops a misspelled
   leaf and the file still validates. Stage 4's round trip therefore compares leaf by leaf and
   recomputes `version` from the file; the tests assert that a corrupted file is caught.

3. **A ruling carried onto different measurements.** Stage 2 asks a human to sign against
   specific numbers. The tests edit a measurables file and assert every downstream stage
   refuses to proceed on the stale signature.

4. **A verified pattern with a dead role.** A role absent from `role_priority` cannot win, so
   such a pattern looks active and is dead. Stage 3 stops on it rather than dropping the
   pattern, because dropping a verified pattern is a decision about what the corpus means.

5. **Two kinds of empty.** `measured_empty` (probed, the corpus did not support it) and
   `not_attempted` (never probed) are different claims; the manifest carries the distinction.

Why the model is a local double and not `FakeLLM`
-------------------------------------------------
`FakeLLM` pops a fixed queue per stage in order. Stage 1 is a fan-out (the same prompt id runs
once per genre, per round, per entity type), so a fixed queue would be coupled to the sampler.
`_ScriptedLLM` routes on `(call.stage, call.label)` instead and records anything unrouted, so
an exhausted script fails (`assertEqual(content["llm"]["failed"], 0)`) instead of emptying a
leaf.

Every scripted `evidence` names only `bol_1` and `inv_1`, so the other eight documents are
held out: `sampled` in `verify_entity_types` is the union of the proposals' evidence, and
instances found in `bol_2..5`/`inv_2..5` are confirmations the proposer could not arrange.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import inspect
import io
import json
import logging
import os
import sys
import tempfile
import threading
import time
import unittest
from functools import partial
from pathlib import Path
from unittest import mock

from ekg.adapt.stages import checks as CK                                  # noqa: E402
from ekg.adapt.stages import prompts as PR                                 # noqa: E402
from ekg.adapt.stages import leaves as LV                                  # noqa: E402
from ekg.adapt.stages import stage1 as S1                                  # noqa: E402
from ekg.adapt.stages import workers as W                                  # noqa: E402
from ekg.adapt.stages import stage2 as S2                                  # noqa: E402
from ekg.adapt.stages import stage3 as S3                                  # noqa: E402
from ekg.adapt.stages import stage4 as S4                                  # noqa: E402
from ekg.adapt.stages.artefact import (                                    # noqa: E402
    ArtefactError, content_digest, link, read_artefact, verify_chain, write_artefact,
)
from ekg.adapt import fit as FIT                                          # noqa: E402
from ekg import cli as CLI                                                 # noqa: E402
from ekg.adapt.contract import (                                          # noqa: E402
    CorpusSnapshot, Decision, DocRecord, GenreSnapshot, ProfileSnapshot,
)
from ekg.adapt.corpus import (                                             # noqa: E402
    MemoryView, corpus_generations, current_reading, view_provenance,
)
from ekg.adapt.knobs import KNOBS, Knobs                                  # noqa: E402
from ekg.adapt.ports import classifier as LC                          # noqa: E402
from ekg.adapt.ports.model import LLMResult                                 # noqa: E402
from ekg.adapt.versioning import compute_version                          # noqa: E402
from ekg.core.provenance import repo_root                                 # noqa: E402

#: Passed explicitly so Stage 1 never asks the engine for it; `CueHitTable` refuses a literal.
SCAN = 20_000

try:
    from ekg.adapt.ports.profile import registry_names
    registry_names()
    HAS_EKG = True
except Exception:                                                     # noqa: BLE001
    HAS_EKG = False

needs_ekg = unittest.skipUnless(
    HAS_EKG, "stages 2-4 read the engine's live enums and registry on purpose: a copied "
             "vocabulary would drift and the drift would only surface at Stage 4, with the "
             "human's signature already spent")


def profile_subparsers() -> dict:
    """Every `profile-*` subparser, taken from the engine's real parser (`_build_parser`)."""
    sub = [a for a in CLI._build_parser()._actions
           if isinstance(a, argparse._SubParsersAction)][0]
    return {name: p for name, p in sub.choices.items() if name.startswith("profile-")}


def profile_parser(name: str) -> argparse.ArgumentParser:
    return profile_subparsers()[name]


# =============================================================================== the corpus

def _bol(n: int, vessel: str, date: str) -> str:
    return f"""BILL OF LADING          B/L No. BOL-{4400 + n}
Issued {date}

Shipper: Meridian Exports Ltd
Consignee: Harbour Logistics Co
Notify party: Harbour Logistics Co, Attn Documentation

Vessel: {vessel}          Voyage: V-{n}
Port of loading: Rotterdam        Port of discharge: Halifax

Shipped on board in apparent good order and condition, the goods described
above. Delivery term: CIF Halifax. Freight prepaid.

Signed for the master. This document is signed and issued in three originals.
"""


def _inv(n: int, party: str, date: str) -> str:
    return f"""COMMERCIAL INVOICE        Invoice No. INV-{7700 + n}
Invoice date {date}

Bill to: {party}
Our reference: job {n}

Description                       Qty        Line total
Ocean freight, Rotterdam-Halifax    1           4,250.00
Documentation fee                   1              85.00

Amount due: 4,335.00 EUR
Payment term: net 30 days from invoice date.
Remit to: Meridian Exports Ltd, IBAN NL00MERI0000000000
"""


TEXTS = {
    "bol_1": _bol(1, "MV Northern Star", "2024-03-15"),
    "bol_2": _bol(2, "MV Northern Star", "2024-04-02"),
    "bol_3": _bol(3, "MV Northern Star", "2024-04-19"),
    "bol_4": _bol(4, "MV Coral Bay", "2024-05-08"),
    "bol_5": _bol(5, "MV Coral Bay", "2024-05-27"),
    "inv_1": _inv(1, "Acme Shipping Ltd", "2024-03-18"),
    "inv_2": _inv(2, "Acme Shipping Ltd", "2024-04-05"),
    "inv_3": _inv(3, "Acme Shipping Ltd", "2024-04-22"),
    "inv_4": _inv(4, "Baltic Freight GmbH", "2024-05-11"),
    "inv_5": _inv(5, "Baltic Freight GmbH", "2024-05-30"),
}

PATHS = {d: f"/corp/2024/{d}.txt" for d in TEXTS}
LABELS = {d: ("bill_of_lading" if d.startswith("bol") else "commercial_invoice")
          for d in TEXTS}

#: The two genre slugs `cluster_labels` derives from the P0 answers below.
BOL, INV = "bill_of_lading", "commercial_invoice"

ISO = r"(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"


def view() -> MemoryView:
    return MemoryView(TEXTS, labels=LABELS, paths=PATHS, corpus_id="freight_fixture")


def knobs(**over) -> Knobs:
    """Small M, small N, low support: the fixture is 10 documents."""
    base = {"adapt.rounds": 2, "adapt.sample_docs": 6, "adapt.grouping_docs": 10,
            "stats.min_support_docs": 2}
    base.update(over)
    return Knobs(KNOBS, overrides=base)


# =============================================================================== the model

class _ScriptedLLM:
    """Routes on `(call.stage, call.label)`. Anything unrouted is recorded, never guessed."""

    origin = "scripted:test"

    def __init__(self) -> None:
        self.calls: list = []
        self.unrouted: list[tuple[str, str]] = []

    def complete(self, call):
        self.calls.append(call)
        fn = getattr(self, f"_{call.stage.lower()}", None)
        obj = fn(call) if fn else None
        if obj is None:
            self.unrouted.append((call.stage, call.label))
            obj = {"items": [], "refused": True, "note": "not scripted"}
        obj.setdefault("refused", False)
        obj.setdefault("note", "")
        return LLMResult(text=json.dumps(obj), model="scripted")

    def n(self, stage: str) -> int:
        return sum(1 for c in self.calls if c.stage == stage)

    # -- P0: one label per document -----------------------------------------------------
    def _p0(self, call):
        kind = "bill of lading" if call.label.startswith("bol") else "commercial invoice"
        return {"items": [{"value": kind, "evidence": [kind.upper()]}]}

    # -- P0b: each label kind is its own parent, named as it was labelled ------------------
    def _p0b(self, call):
        import re
        rows = re.findall(r'^(k\d+)\t\d+ document\(s\)\t"([^"]+)"', call.prompt, re.MULTILINE)
        return {"items": [{"value": surface, "members": [kid], "reason": "one label kind"}
                          for kid, surface in rows]}

    # -- corpus-level ------------------------------------------------------------------
    def _p1(self, call):
        return {"items": [
            {"value": "vessel", "instances": ["MV Northern Star", "MV Coral Bay"],
             "evidence": ["bol_1"]},
            {"value": "counterparty", "instances": ["Acme Shipping Ltd",
                                                    "Baltic Freight GmbH"],
             "evidence": ["inv_1"]},
            # Proposed with instances that occur only in the two sampled documents, so the held-out
            # test must reject it.
            {"value": "voyage", "instances": ["V-1", "Voyage: V-1"], "evidence": ["bol_1"]},
        ]}

    def _p2(self, call):
        return {"items": [{"value": "delivery_term", "evidence": ["bol_1"]},
                          {"value": "payment_term", "evidence": ["inv_1"]}]}

    def _p6(self, call):
        return {"items": [], "refused": True,
                "note": "the paths carry a year directory and nothing finer"}

    def _p7(self, call):
        return {"items": [], "refused": True, "note": "no date in any filename"}

    def _p8(self, call):
        # `confidence` is the engine's `Ordinal`, not a probability; Stage 4 refuses a float.
        return {"items": [{"value": ISO, "role": "effective_at", "precision": "day",
                           "confidence": "high", "matched": ["2024-03-15"],
                           "evidence": ["bol_1", "inv_1"]}]}

    def _p12(self, call):
        """A refusal, which is the correct answer on this fixture.

        The two genres differ in form and function; `TestGenreMergeCandidates` scripts the positive
        answer instead.
        """
        return {"items": [], "refused": True,
                "note": "the two groups are different kinds of document"}

    def _genre_set_review(self, call):
        """No findings, which is the correct answer on this fixture.

        Each genre has its own verified cues and briefing; `TestGenreSetReview` scripts the findings
        instead.
        """
        return {"items": [], "note": "the two kinds of document are cleanly separated"}

    def _p11(self, call):
        return {"items": [{"value": ["shipper", "consignee"], "evidence": ["bol_1"]},
                          # redundant with the engine's universal non-X/X guard
                          {"value": ["signed", "non-signed"], "evidence": ["bol_1"]}]}

    # -- per-genre ---------------------------------------------------------------------
    def _p3(self, call):
        return {"items": [{"value": call.label, "coherent": True, "outliers": [],
                           "confidence": 0.9,
                           "evidence": ["bol_1" if call.label == BOL else "inv_1"]}]}

    def _p4(self, call):
        cues = (["shipped on board", "notify party"] if call.label == BOL
                else ["amount due", "remit to"])
        ev = ["bol_1"] if call.label == BOL else ["inv_1"]
        return {"items": [{"value": c, "evidence": ev} for c in cues]}

    def _p5(self, call):
        tok = "bol" if call.label == BOL else "inv"
        ev = ["bol_1"] if call.label == BOL else ["inv_1"]
        return {"items": [{"value": tok, "evidence": ev}]}

    # -- per entity type ---------------------------------------------------------------
    def _p10(self, call):
        return {"items": [{"value": "alias", "needs_resolver": True,
                           "reason": "many multi-word surfaces, no external registry implied"}]}

    # -- the two reducers --------------------------------------------------------------
    def _consolidate(self, call):
        """Identity merge, parsed back out of the listing the caller built.

        Not a fixed list: the shortlist is whatever survived the stability floor.
        """
        import re
        rows = re.findall(r"^(\d+)\.\s+(.*?)\s+\[seen in", call.prompt, re.MULTILINE)
        return {"items": [{"value": v, "merged_from": [int(i)], "uncertain": False,
                           "reason": "single wording"} for i, v in rows]}

    def _name(self, call):
        return {"items": [{"value": "freight_documents", "uncertain": False,
                           "reason": "vessels, counterparties and two transport document kinds"}]}

    def _extract_prompt(self, call):
        """The extraction-prompt leaf, once per genre. Note types are read back out of the payload.

        Which note types the profile declares depends on what survived Stage 1's floors, so a
        hard-coded identifier could name one the profile does not declare.
        """
        import re
        m = re.search(r"identifiers exactly, or none:\n\s*(.+)", call.prompt)
        types = [t.strip() for t in (m.group(1) if m else "").split(",") if t.strip()]
        kind = call.label.replace("_", " ")
        return {"items": [{
            "value": f"This is a {kind}, raised in the ordinary course of a freight movement. "
                     f"It is authoritative about the consignment it records and says nothing "
                     f"about why the shipment was ordered.",
            "note_rule": "Write one note per consignment leg: the goods and their count, the "
                         "parties at each end, the vessel and voyage, and the freight terms.",
            "tag": "Tag the vessel and the counterparty wherever either is named.",
            "note_types": [{"note_type": t, "when": f"the note turns on the {t}"}
                           for t in types[:2]],
            "convention": "The issue date and the date the cargo went on board are often days "
                          "apart, and the movement happened on the second.",
        }]}


# =============================================================================== the leaves

class TestLeafInventory(unittest.TestCase):
    """The shape of the leaf table, which defines the scope of the assay. Pure: no engine, no
    corpus."""

    def setUp(self):
        from ekg.adapt.stages import leaves as LV
        self.LV = LV

    def test_eighteen_leaves_thirteen_measurable_four_normative_one_synthesized(self):
        self.assertEqual(len(self.LV.LEAVES), 18)
        self.assertEqual(len(self.LV.MEASURABLE), 13)
        self.assertEqual(len(self.LV.NORMATIVE), 4)
        self.assertEqual(len(self.LV.SYNTHESIZED), 1)
        self.assertEqual(len(self.LV.BY_ID), 18, "leaf ids must be unique")

    def test_the_synthesized_leaf_is_a_key_in_the_profile_file_like_every_other(self):
        """The leaf is a profile key. `extra="ignore"` drops it on load, so Stage 4 reports it as
        `not_yet_carried` rather than as a failed round trip."""
        self.assertEqual(len(self.LV.IN_PROFILE_FILE), 17)
        self.assertIn("genres[].extract_prompt",
                      {lf.id for lf in self.LV.IN_PROFILE_FILE})
        lf = self.LV.leaf("genres[].extract_prompt")
        self.assertEqual((lf.stage, lf.kind, lf.fanout, lf.probe),
                         (3, "synthesized", "genre", "EXTRACT_PROMPT"))

    def test_the_merge_candidate_leaf_is_the_only_one_not_in_the_profile_file(self):
        """A candidate is a question about the genre set, so it is not published as a property of
        the emitted profile. The answer lands in `genres[].name` or nowhere."""
        in_file = {lf.id for lf in self.LV.IN_PROFILE_FILE}
        self.assertEqual({lf.id for lf in self.LV.LEAVES} - in_file,
                         {"genres[]merge_candidates"})
        lf = self.LV.leaf("genres[]merge_candidates")
        self.assertEqual((lf.stage, lf.kind, lf.fanout, lf.probe, lf.target),
                         (1, "prompt", "corpus", "P12", None))

    def test_no_leaf_is_a_resolver_leaf_and_no_probe_is_p10_or_m3(self):
        for lf in self.LV.LEAVES:
            self.assertFalse(lf.id.startswith("resolvers"), lf.id)
            self.assertNotIn(lf.probe, ("P10", "M3"), lf.id)
        self.assertNotIn("P10", self.LV.BY_PROBE)
        self.assertNotIn("M3", self.LV.BY_PROBE)

    def test_nothing_fans_out_over_entity_types_any_more(self):
        """There is no per-type probe, so the per-type term is 0."""
        counts = self.LV.fanout_count(n_genres=4, n_types=17)
        self.assertEqual(counts["entity_type_calls"], 0)
        self.assertEqual(counts["corpus_calls"], 8)      # 7 + P12
        self.assertEqual(counts["genre_calls"], 12)
        self.assertEqual(counts["total_per_round"], 20)
        # n_types is accepted and ignored: the estimate must not move with it.
        self.assertEqual(self.LV.fanout_count(n_genres=4, n_types=0), counts)


# =============================================================================== stage 1

@needs_ekg
class TestStage1(unittest.TestCase):
    """One end-to-end Stage 1 over the fixture, then assertions on the artefact content.

    Needs `ekg` because the date leaves are verified against the engine's enums.
    """

    @classmethod
    def setUpClass(cls):
        cls.llm = _ScriptedLLM()
        cls.content = S1.run_stage1(view(), cls.llm, knobs(), seed="t",
                                    scan_chars=SCAN)

    def leaf(self, leaf_id: str) -> dict:
        return self.content["leaves"][leaf_id]

    def accepted(self, leaf_id: str) -> list[dict]:
        return [e for e in self.leaf(leaf_id)["entries"] if e.get("accepted")]

    def test_no_call_failed_and_nothing_unrouted(self):
        """An exhausted script empties a leaf silently; this assertion catches it."""
        self.assertEqual(self.llm.unrouted, [])
        self.assertEqual(self.content["llm"]["failed"], 0, self.content["llm"])

    def test_p0_induced_two_genres_from_text_not_from_labels(self):
        self.assertEqual(self.content["grouping"]["source"], "induced")
        self.assertEqual(self.content["genres"], [BOL, INV])
        self.assertEqual(self.content["grouping"]["n_unassigned"], 0)
        self.assertEqual(self.llm.n("P0"), 10, "P0 is once per document")

    def test_p0_grouping_recovers_the_corpus_labels(self):
        """Check 4's diagnostic."""
        lq = self.content["checks"]["checks"]["4_agreement"]["label_quality"]
        self.assertEqual(lq["n_compared"], 10)
        self.assertEqual(lq["ari"], 1.0)

    def test_entity_types_need_held_out_instances(self):
        by_value = {e["value"]: e for e in self.leaf("entity_types")["entries"]}
        self.assertEqual(set(by_value), {"vessel", "counterparty", "voyage"})
        for name in ("vessel", "counterparty"):
            row = by_value[name]
            self.assertTrue(row["accepted"], row["reason"])
            self.assertGreater(row["n_held_out_docs"], 0)
        # A sampled-only type is rejected under its own reason.
        self.assertFalse(by_value["voyage"]["accepted"])
        self.assertIn("in-sample agreement", by_value["voyage"]["reason"])
        self.assertTrue(by_value["voyage"]["reviewable"],
                        "rejected but reviewable: the class may be real, the quotes are not")

    def test_cues_verified_against_the_induced_denominator(self):
        rows = {e["value"]: e for e in self.leaf("genres[].cues")["entries"]}
        self.assertEqual(set(rows), {"shipped on board", "notify party",
                                     "amount due", "remit to"})
        for value, group in (("shipped on board", BOL), ("amount due", INV)):
            row = rows[value]
            self.assertEqual(row["group"], group)
            self.assertEqual((row["own_docs"], row["other_docs"]), (5, 0))
            self.assertTrue(row["accepted"], row["verdict"])

    def test_filename_tokens_are_scored_on_filenames_only(self):
        rows = {e["value"]: e for e in self.leaf("genres[].filename_tokens")["entries"]}
        self.assertEqual(set(rows), {"bol", "inv"})
        self.assertTrue(all(r["accepted"] for r in rows.values()))

    def test_date_pattern_admitted_by_execution_and_the_others_are_measured_empty(self):
        content = self.leaf("date_rules.content_patterns")
        self.assertEqual([e["value"] for e in content["entries"]], [ISO])
        row = content["entries"][0]
        self.assertTrue(row["compiled"])
        self.assertEqual(row["precision"], 1.0)
        self.assertEqual(row["verdict"], "admit")
        # P6 and P7 refused, so nothing was shortlisted for them: attempted-and-nothing-found is a
        # different claim from never-probed, and both appear in the artefact under their own name.
        for leaf_id in ("date_rules.path_patterns", "date_rules.filename_patterns"):
            self.assertEqual(self.leaf(leaf_id)["outcome"], "not_attempted")
        self.assertEqual(self.leaf("date_rules.venues")["outcome"], "not_attempted",
                         "P9 is optional and was not requested")

    def test_scan_chars_measured_from_the_accepted_pattern_not_the_fallback(self):
        m = self.leaf("date_rules.content_scan_chars")["measurement"]
        self.assertFalse(m["used_generic_fallback"], m["note"])
        self.assertEqual(m["n_docs_with_date"], 10)
        self.assertGreaterEqual(m["value"], 1000)

    def test_redundant_guard_pair_rejected_with_the_engine_citation(self):
        rows = {tuple(e["value"]): e for e in self.leaf("guard_token_pairs[]candidates")["entries"]}
        self.assertTrue(rows[("shipper", "consignee")]["accepted"])
        bad = rows[("signed", "non-signed")]
        self.assertFalse(bad["accepted"])
        self.assertTrue(bad["redundant_with_engine_guard"])

    def test_no_model_call_is_spent_on_resolvers(self):
        """No P10 calls are made, and `measure_and_verify` takes no `llm` parameter.

        The absent parameter guarantees the verifier cannot reach a model.
        """
        self.assertEqual(self.llm.n("P10"), 0)
        self.assertNotIn("llm", inspect.signature(CK.measure_and_verify).parameters)
        self.assertNotIn("resolvers[].strategy", self.content["leaves"])
        self.assertNotIn("resolvers[].entity_type", self.content["leaves"])

    def test_vocabulary_advice_replaces_the_probe_and_states_no_verdict(self):
        adv = self.content["vocabulary_advice"]
        self.assertIs(adv["is_a_leaf"], False)
        self.assertEqual({s["entity_type"] for s in adv["by_entity_type"]},
                         {e["value"] for e in self.accepted("entity_types")},
                         "one row per ACCEPTED type — a type that failed verification gets none")
        # Verdict-free: the shape is reported, the binding is not recommended.
        for shape in adv["by_entity_type"]:
            self.assertEqual(set(shape) & {"vocabulary", "strategy", "needs_resolver",
                                           "recommended_vocabulary"}, set())
            self.assertGreaterEqual(shape["n_distinct_surfaces"], 0)
            self.assertLessEqual(shape["share_nested"], 1.0)
        # Sorted by fragmentation, so the reader sees where an ontology would pay first.
        counts = [s["n_distinct_surfaces"] for s in adv["by_entity_type"]]
        self.assertEqual(counts, sorted(counts, reverse=True))
        for key in ("why_this_is_not_a_ruling", "what_happens_with_no_bindings", "read_this_as"):
            self.assertIn("$EKG_VOCAB_DIR" if key == "why_this_is_not_a_ruling" else "", adv[key])
        self.assertIn("RAISES", adv["why_this_is_not_a_ruling"])

    def test_formats_are_a_cross_tab_with_no_model_call(self):
        b = self.leaf("genres[].formats")
        self.assertIn("no model call", b["verifier"])
        self.assertEqual({e["group"] for e in b["entries"]}, {BOL, INV})

    def test_every_stage_one_leaf_has_an_outcome_from_the_closed_vocabulary(self):
        from ekg.adapt.stages.leaves import BY_ID
        stage1_leaves = {lf.id for lf in BY_ID.values() if lf.stage == 1}
        self.assertEqual(set(self.content["leaves"]), stage1_leaves)
        for leaf_id, b in self.content["leaves"].items():
            self.assertIn(b["outcome"], ("measured", "measured_empty", "not_attempted"),
                          leaf_id)

    def test_the_four_required_checks_pass_on_the_fixture(self):
        checks = self.content["checks"]
        self.assertEqual(checks["failed"], [], json.dumps(checks["checks"], indent=2)[:2000])
        self.assertTrue(checks["pass"])
        self.assertEqual(checks["required"], ["1_held_out_productivity", "2_coverage",
                                              "4_agreement", "6_stability"])

    def test_stage_1_has_no_way_to_read_an_existing_profile(self):
        """Stage 1 is standalone by construction: it fails if a profile parameter, check or flag
        appears.

        A Stage-1 run that loads another profile cannot answer the contamination question.
        """
        self.assertNotIn("prior", inspect.signature(S1.run_stage1).parameters)
        self.assertNotIn("prior", inspect.signature(CK.measure_and_verify).parameters)
        self.assertNotIn("prior", inspect.signature(CK.five_checks).parameters)
        self.assertFalse(hasattr(CK, "six_checks"))
        self.assertNotIn("5_corpus_blind_diff", self.content["checks"]["checks"])

        dests = {a.dest for a in profile_parser("profile-measure")._actions}
        self.assertNotIn("compare_profile", dests)
        self.assertNotIn("profile", dests, "no flag on this stage may name a profile")
        for src in (Path(CK.__file__), Path(S1.__file__)):
            self.assertNotIn("load_profile_snapshot", src.read_text(), src.name)
        # Asserted on the function rather than the file, because `ekg/cli.py` also holds handlers
        # that bind a profile. `_profile_chain` (`sagekg run --through profile`) is the second call
        # site; it is handed a project name and a directory, never a `Project`, which carries a
        # `.profile`.
        for fn in (CLI._cmd_profile_measure, CLI._profile_chain):
            wiring = inspect.getsource(fn)
            for forbidden in ("bind_profile", "load_profile_snapshot", "snapshot_from_profile",
                              "Project.load", ".profile"):
                self.assertNotIn(forbidden, wiring,
                                 f"{fn.__name__}: stage 1 must not be able to reach a profile")
        chain = inspect.signature(CLI._profile_chain).parameters
        self.assertEqual([chain["name"].annotation, chain["data_dir"].annotation],
                         ["str", "Path"])          # strings: `cli.py` postpones its annotations


@needs_ekg
class TestStage1RejectsAProseRole(unittest.TestCase):
    """A whole Stage 1 where the model answers `role` in prose.

    `TestEnumFieldVerification` checks the helper; this checks it is wired into Stage 1. Without
    the call site the entry is published `accepted` and Stage 3 drops the field.
    """

    class _ProseRoleLLM(_ScriptedLLM):
        def _p8(self, call):
            return {"items": [{"value": ISO,
                               "role": "the date an official signed the approval letter",
                               "precision": "day", "confidence": "high",
                               "matched": ["2024-03-15"],
                               "evidence": ["bol_1", "inv_1"]}]}

    @classmethod
    def setUpClass(cls):
        cls.content = S1.run_stage1(view(), cls._ProseRoleLLM(), knobs(),
                                    seed="t", scan_chars=SCAN)

    def test_the_pattern_is_rejected_and_the_field_is_named(self):
        entries = self.content["leaves"]["date_rules.content_patterns"]["entries"]
        self.assertEqual(len(entries), 1)
        e = entries[0]
        self.assertFalse(e["accepted"])
        self.assertEqual(e["invalid_enum_fields"], ["role"])
        self.assertIn("not a value the engine has", e["reason"])

    def test_the_regex_itself_still_passes_so_the_rejection_is_about_the_role(self):
        """The artefact distinguishes this from a bad pattern."""
        e = self.content["leaves"]["date_rules.content_patterns"]["entries"][0]
        self.assertEqual(e["verdict"], "admit")
        self.assertGreater(e["n_valid"], 0)


@needs_ekg
class TestIdentifierLeavesAreNormalised(unittest.TestCase):
    """A whole Stage 1 where the model writes entity classes with spaces instead of snake_case.

    The engine matches an entity type by exact string, and note types are compared to entity types
    as exact lower-cased strings, so `clinical trial` vs `clinical_trial` would show no overlap.
    The reply carries two spellings of one class: the pool keys on the value, so unnormalised
    spellings would each need their own M rounds to survive the stability floor.
    """

    class _SpacedLLM(_ScriptedLLM):
        def _p1(self, call):
            return {"items": [
                {"value": "Vessel ", "instances": ["MV Northern Star", "MV Coral Bay"],
                 "evidence": ["bol_1"]},
                # The same class twice, spelled two ways; must pool as one proposal.
                {"value": "counter party", "instances": ["Acme Shipping Ltd"],
                 "evidence": ["inv_1"]},
                {"value": "Counter  Party", "instances": ["Baltic Freight GmbH"],
                 "evidence": ["inv_2"]},
            ]}

        def _consolidate(self, call):
            """Shortlists in its own wording, spaces included.

            Normalising in `add()` is not enough: CONSOLIDATE picks a preferred spelling for the
            merged group, and that reply reaches the profile. """
            out = super()._consolidate(call)
            for item in out["items"]:
                item["value"] = item["value"].replace("_", " ").title()
            return out

    @classmethod
    def setUpClass(cls):
        cls.content = S1.run_stage1(view(), cls._SpacedLLM(), knobs(),
                                    seed="t", scan_chars=SCAN)

    def _values(self, leaf_id: str) -> list[str]:
        return [e["value"] for e in self.content["leaves"][leaf_id]["entries"]]

    def test_no_identifier_leaf_reaches_the_artefact_with_a_space_or_a_capital(self):
        for leaf_id in sorted(S1.IDENTIFIER_LEAVES):
            for value in self._values(leaf_id):
                self.assertEqual(value, S1.normalise_identifier(value),
                                 f"{leaf_id}: {value!r} is not the shape P1/P2/P3 asked for")

    def test_the_two_spellings_pooled_into_one_proposal(self):
        ents = [p for p in self.content["proposals"]["items"] if p["leaf"] == "entity_types"]
        self.assertEqual(sorted(p["value"] for p in ents), ["counter_party", "vessel"])
        # 2 rounds x 2 spellings fold into one proposal seen in both rounds; without pooling, either
        # spelling could miss the floor.
        cp = next(p for p in ents if p["value"] == "counter_party")
        self.assertEqual(cp["m"], 2)
        self.assertEqual(cp["n_evidence"], 2)

    def test_the_models_own_wording_is_kept_not_erased(self):
        """The normalisation keeps the original spelling, so the correction can be audited."""
        cp = next(p for p in self.content["proposals"]["items"]
                  if p["leaf"] == "entity_types" and p["value"] == "counter_party")
        self.assertIn(cp["extras"]["as_written"], ("counter party", "Counter Party"))
        item = next(i for c in self.content["consolidated"] if c["leaf"] == "entity_types"
                    for i in c["items"] if i["value"] == "counter_party")
        self.assertEqual(item["as_written"], "Counter Party")

    def test_consolidate_still_finds_its_source_rows_after_normalisation(self):
        """The fallback at `consolidate_fold` matches on the value, so the value is normalised
        before the lookup; otherwise every item loses its evidence and lands unverifiable."""
        for c in self.content["consolidated"]:
            for item in c["items"]:
                self.assertTrue(item["evidence"] or item.get("n_evidence") == 0)
                self.assertGreater(item["m"], 0, f"{c['leaf']}: {item['value']} lost its rows")

    def test_check_3_now_sees_a_note_type_that_equals_an_entity_type(self):
        """Note type vs entity type comparison is separator-blind. `_p2` returns `delivery_term`, so
        nothing collides here by accident."""
        note, ent = "clinical trial", "clinical_trial"
        self.assertEqual(S1.normalise_identifier(note), S1.normalise_identifier(ent))


class TestNormaliseIdentifier(unittest.TestCase):
    """The normalisation helper, and the guard on its leaf set."""

    def test_case_and_whitespace_only(self):
        self.assertEqual(S1.normalise_identifier("  Active   Ingredient "), "active_ingredient")
        self.assertEqual(S1.normalise_identifier("clinical\ttrial"), "clinical_trial")
        self.assertEqual(S1.normalise_identifier("already_snake"), "already_snake")

    def test_it_changes_nothing_else(self):
        """Minimal by design: widening it would start deciding vocabulary."""
        for value in ("wild-type", "cyp3a4", "pk/pd", "hba1c"):
            self.assertEqual(S1.normalise_identifier(value), value)

    def test_it_does_not_merge_near_duplicates(self):
        """Two names for one class is a judgement call, handled by a Stage 2 merge question asked
        once per identifier leaf."""
        self.assertNotEqual(S1.normalise_identifier("clinical trial"),
                            S1.normalise_identifier("clinical study"))

    def test_every_prompt_that_asks_for_snake_case_has_its_leaf_normalised(self):
        """Staleness guard: a new identifier-shaped prompt must not skip the normalisation.

        `name` is exempt: `stage3.py`'s naming call normalises its own slug more strictly (hyphens
        too, because the value becomes a filename) and refuses anything `_SLUG` still rejects.
        """
        declared = {spec.leaf for spec in PR.PROMPTS.values()
                    if spec.leaf and "snake_case" in (spec.item_shape or "")}
        self.assertTrue(declared, "no prompt declares snake_case any more — has item_shape moved?")
        self.assertEqual(declared - {"name"}, set(S1.IDENTIFIER_LEAVES))


# =============================================================================== the ledger

class TestTokenLedger(unittest.TestCase):
    """`CallLog` keeps the cache split and the api time, not just a gross total.

    `tokens_in` includes prompt tokens served from the provider's cache, which are billed
    differently. These cover the split, the two caches staying distinct, and latency staying out
    of the artefact.
    """

    @staticmethod
    def _res(*, fresh=0, out=0, cache_read=0, cache_create=0, cached=False, ms=0,
             model="sonnet"):
        return LLMResult(text="x", model=model, cached=cached, latency_ms=ms,
                         usage={"input_tokens": fresh, "output_tokens": out,
                                "cache_read_input_tokens": cache_read,
                                "cache_creation_input_tokens": cache_create})

    def test_the_gross_total_still_equals_the_split(self):
        """The split sums to the folded total."""
        log = S1.CallLog()
        log.record("P0", self._res(fresh=100, out=20, cache_read=900), ok=True)
        log.record("P1", self._res(fresh=50, out=10, cache_read=0), ok=True)
        d = log.as_dict()
        self.assertEqual(d["tokens_in"], 1050)
        self.assertEqual(d["usage"]["input_tokens"] + d["usage"]["cache_read_tokens"],
                         d["tokens_in"])
        self.assertEqual((d["usage"]["input_tokens"], d["usage"]["cache_read_tokens"]),
                         (150, 900))
        self.assertEqual(d["usage"]["output_tokens"], d["tokens_out"])

    def test_the_split_is_attributable_per_probe(self):
        """The split lands in `by_probe` as well as the total, so a cost can be traced to its
        prompt."""
        log = S1.CallLog()
        log.record("P0", self._res(fresh=10, out=1, cache_read=990), ok=True)
        log.record("P4", self._res(fresh=800, out=200), ok=True)
        rows = log.as_dict()["by_probe"]
        self.assertEqual(rows["P0"]["usage"]["cache_read_tokens"], 990)
        self.assertEqual(rows["P4"]["usage"]["cache_read_tokens"], 0)
        self.assertEqual(rows["P4"]["usage"]["input_tokens"], 800)
        self.assertEqual({k: r["usage"]["n_calls"] for k, r in rows.items()}, {"P0": 1, "P4": 1})

    def test_the_two_caches_are_not_the_same_number(self):
        """`cached` counts cassette replays (calls that never left the machine); `cache_read_tokens`
        counts prompt tokens the provider served from its cache on a live call. They stay
        separate."""
        log = S1.CallLog()
        log.record("P0", self._res(fresh=5, out=5, cached=True), ok=True)          # replay
        log.record("P0", self._res(fresh=5, out=5, cache_read=95), ok=True)        # live, cached prefix
        d = log.as_dict()
        self.assertEqual(d["cached"], 1)
        self.assertEqual(d["usage"]["cache_read_tokens"], 95)
        self.assertEqual(d["usage"]["n_calls"], 2)

    def test_latency_is_measured_but_never_published(self):
        """Api time stays out of `as_dict()`, along with the model set.

        The artefact's digest covers all of `content`, so a wall-clock field would make identical
        runs disagree. The api time stays on the object for the store's `llm_usage` table.
        """
        log = S1.CallLog()
        log.record("P0", self._res(fresh=1, out=1, ms=1234), ok=True)
        self.assertEqual(log.usage.duration_api_ms, 1234)
        self.assertEqual(log.usage.models, {"sonnet"})
        d = log.as_dict()
        self.assertNotIn("duration_api_ms", d["usage"])
        self.assertNotIn("models", d["usage"])
        self.assertNotIn("duration_api_ms", d["by_probe"]["P0"]["usage"])

    def test_the_engine_field_names_are_used_verbatim(self):
        """The field names match `ekg.llm.UsageTotals`, so a ledger row can be passed to
        `record_llm_usage` without translation."""
        from dataclasses import fields

        from ekg.llm import UsageTotals
        engine = {f.name for f in fields(UsageTotals)}
        assay = {f.name for f in fields(S1.Usage)}
        self.assertTrue(assay <= engine,
                        f"the assay invented a field the engine has no column for: {assay - engine}")

    def test_a_failed_call_with_no_result_costs_nothing_but_is_still_counted(self):
        """A timeout has no tokens to attribute but still counts as an attempt in `by_probe.n`.

        `n_calls` counts results the ledger saw; `n` counts attempts.
        """
        log = S1.CallLog()
        log.record("P0", None, ok=False)
        log.record("P0", self._res(fresh=7, out=3), ok=True)
        row = log.as_dict()["by_probe"]["P0"]
        self.assertEqual((row["n"], row["failed"]), (2, 1))
        self.assertEqual(row["usage"]["n_calls"], 1)
        self.assertEqual(row["usage"]["input_tokens"], 7)


# =============================================================================== workers

class TestFanOut(unittest.TestCase):
    """`adapt/workers.fan_out`: ordering, the recorded skip, the breaker.

    Unit tests on the mechanism; `TestWorkerEquivalence` checks the artefact-level property.
    """

    @staticmethod
    def _slow(i: int, n: int, seen: list) -> tuple:
        """A thunk whose duration decreases with its index, so completions arrive in reverse order.

        With equal durations the pool would return results in roughly submission order, and a
        completion-order harvest would pass.
        """
        time.sleep(0.004 * (n - i))
        seen.append(i)
        return [{"value": i}], {}, None

    def test_results_come_back_in_submission_order_not_completion_order(self):
        """Results come back in submission order, unlike `ekg/resolve/stage.py`.

        The fold writes `Proposal.extras` with `setdefault` (first writer wins), so a
        completion-order harvest would put scheduler timing into a published field. """
        n, seen = 12, []
        out = W.fan_out([partial(self._slow, i, n, seen) for i in range(n)], workers=4)
        self.assertEqual([items[0]["value"] for items, _, _ in out], list(range(n)))
        self.assertNotEqual(seen, list(range(n)),
                            "the sleeps did not reorder completions, so this test would have "
                            "passed against a completion-order harvest too — retune them")

    def test_a_raising_thunk_becomes_an_error_triple_and_its_siblings_still_run(self):
        """A per-unit failure is a recorded skip, never a stage abort."""
        def boom():
            raise FileNotFoundError("/corp/gone.txt")

        thunks = [partial(self._slow, i, 5, []) for i in range(5)]
        thunks[2] = boom
        out = W.fan_out(thunks, workers=3)
        self.assertEqual(len(out), 5)
        items, meta, res = out[2]
        self.assertEqual(items, [])
        self.assertIsNone(res)
        self.assertIn("FileNotFoundError", meta["error"])
        self.assertIn("/corp/gone.txt", meta["error"])
        # Shaped like `ask`'s own failure return and compared against it, so the two cannot drift.
        class _Dead:
            origin = "dead"

            def complete(self, call):
                raise RuntimeError("gateway")

        self.assertEqual(set(meta), set(S1.ask(_Dead(), PR.P4, payload="x")[1]))
        self.assertEqual([o[0][0]["value"] for i, o in enumerate(out) if i != 2],
                         [0, 1, 3, 4])

    def test_keyboard_interrupt_is_not_swallowed(self):
        """A keyboard interrupt stops the run rather than counting as one failed call."""
        def interrupt():
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            W.fan_out([interrupt], workers=1)

    def test_serial_path_runs_on_the_calling_thread(self):
        """`workers <= 1` takes the serial path: no pool, no threads.

        The scripted queues in this suite depend on the serial path.
        """
        where = []
        W.fan_out([lambda: (where.append(threading.current_thread().name), ([], {}, None))[1]],
                  workers=1)
        self.assertEqual(where, [threading.main_thread().name])

    def test_progress_is_a_heartbeat_and_reports_every_call_by_the_end(self):
        msgs = []
        W.fan_out([partial(self._slow, i, 8, []) for i in range(8)], workers=4,
                  progress=msgs.append, label="P4", every=3)
        self.assertTrue(msgs)
        self.assertIn("8/8", msgs[-1], msgs)
        self.assertIn("4 workers", msgs[-1])

    def test_breaker_opens_after_consecutive_failures_and_stops_launching_calls(self):
        """Serial, because the exact short-circuit count is only deterministic serially.

        A run in which the breaker trips is the one case where worker count affects the artefact,
        so such a run reports itself as failed.
        """
        def fail():
            return W.ask_error("429 rate limit")

        breaker = W.Breaker(limit=3)
        out = W.fan_out([fail] * 10, workers=1, breaker=breaker)
        self.assertTrue(breaker.tripped)
        self.assertEqual(breaker.short_circuited, 7)
        self.assertEqual(sum(1 for _, m, _ in out if "breaker open" in m["error"]), 7)
        self.assertTrue(breaker.report()["tripped"])
        self.assertEqual(breaker.report()["limit"], 3)

    def test_the_default_limit_is_the_engines_env_tunable_threshold(self):
        """`Breaker()` with no limit uses `ekg.core.degrade.fail_abort_consec()`, so
        `EKG_STAGE_FAIL_ABORT_CONSEC` applies here as in every other stage."""
        from ekg.core.degrade import fail_abort_consec

        self.assertEqual(W.Breaker().report()["limit"], fail_abort_consec())
        with mock.patch.dict(os.environ, {"EKG_STAGE_FAIL_ABORT_CONSEC": "4"}):
            self.assertEqual(W.Breaker().report()["limit"], 4)

    def test_a_success_resets_the_run_so_a_blip_does_not_trip_the_breaker(self):
        breaker = W.Breaker(limit=3)
        pattern = [W.ask_error("boom"), W.ask_error("boom"), ([], {}, None)] * 4
        W.fan_out([partial(lambda t: t, t) for t in pattern], workers=1, breaker=breaker)
        self.assertFalse(breaker.tripped)
        self.assertEqual(breaker.short_circuited, 0)

    def test_the_breaker_also_trips_under_a_fan_out(self):
        """How many calls were spared depends on the scheduler, so only a bound is asserted."""
        breaker = W.Breaker(limit=3)
        W.fan_out([lambda: W.ask_error("503 overloaded")] * 40, workers=4, breaker=breaker)
        self.assertTrue(breaker.tripped)
        self.assertGreater(breaker.short_circuited, 20)

    def test_no_thunks_is_not_an_error(self):
        self.assertEqual(W.fan_out([], workers=8), [])


@needs_ekg  # a full Stage 1 reads the engine's enums
class TestWorkerEquivalence(unittest.TestCase):
    """`--workers N` changes the wall clock and nothing else in the artefact.

    An artefact produced at `--workers 8` must match a serial one digest for digest.
    `test_stage_3_workers_do_not_change_the_artefact` checks the same for Stage 3. The double is
    a pure function of `(stage, label)`, so a difference here means the fold depends on
    completion order.
    """

    @classmethod
    def setUpClass(cls):
        cls.serial = S1.run_stage1(view(), _ScriptedLLM(), knobs(),
                                   seed="t", scan_chars=SCAN, workers=1)
        cls.parallel = S1.run_stage1(view(), _ScriptedLLM(), knobs(),
                                     seed="t", scan_chars=SCAN, workers=4)

    def test_workers_do_not_change_the_artefact(self):
        def digest(content):
            # The same call `write_artefact` makes, so this compares the published digest.
            return content_digest(stage=1, kind="measurables", content=content)

        self.assertEqual(digest(self.serial), digest(self.parallel))

    def test_and_the_run_it_compares_actually_did_the_work(self):
        """A digest match between two empty runs would prove nothing."""
        for content in (self.serial, self.parallel):
            self.assertEqual(content["llm"]["failed"], 0, content["llm"])
            self.assertGreater(content["llm"]["calls"], 40)
            self.assertEqual(content["genres"], [BOL, INV])
            self.assertTrue(content["checks"]["pass"])

    def test_the_worker_count_is_absent_from_the_content(self):
        """Recording the worker count would make the digests differ by design."""
        self.assertNotIn("workers", json.dumps(self.parallel["config"]))
        self.assertNotIn("workers", json.dumps(self.parallel["llm"]))

    def test_a_completed_run_reports_no_breaker_at_all(self):
        """`breaker` appears only when it tripped."""
        self.assertNotIn("breaker", self.serial["llm"])
        self.assertNotIn("breaker", self.parallel["llm"])


# =============================================================================== the ekg seam

#: The checkout, as the engine reports it (see `ekg/core/provenance.py`).
_EKG_ROOT = repo_root()


@unittest.skipUnless(_EKG_ROOT.is_dir(), f"no ekg checkout at {_EKG_ROOT}")
class TestEngineAccessorsFindEkg(unittest.TestCase):
    """`engine_cue_scan_chars` resolves the engine module without the checkout on `sys.path`.

    `measure_and_verify` calls `engine_cue_scan_chars()` when `scan_chars` is None, which is what
    the CLI does; every other test passes `scan_chars=` explicitly, so this is the only coverage of
    that branch. With the checkout off `sys.path` and `ekg.classify*` evicted from `sys.modules`,
    the accessors still import, because `import_module("ekg.classify.classify")` resolves off
    `ekg.__path__`. `ekg` itself stays in `sys.modules`: a port inside the package cannot be
    reached otherwise.
    """

    def _without_ekg(self, fn):
        saved_path, saved_mods = list(sys.path), {}
        for name in [m for m in sys.modules
                     if m == "ekg.classify" or m.startswith("ekg.classify.")]:
            saved_mods[name] = sys.modules.pop(name)
        sys.path[:] = [p for p in sys.path if p != str(_EKG_ROOT)]
        try:
            self.assertNotIn(str(_EKG_ROOT), sys.path, "the checkout is on sys.path some other "
                                                       "way, so this test cannot prove anything")
            return fn()
        finally:
            sys.path[:] = saved_path
            sys.modules.update(saved_mods)

    def test_engine_accessors_work_with_ekg_off_sys_path(self):
        """Both accessors resolve the engine module."""
        self.assertGreater(self._without_ekg(LC.engine_cue_scan_chars), 0)
        self.assertGreater(self._without_ekg(LC.engine_default_threshold), 0.0)

    def test_the_ports_reach_the_engine_through_the_package_they_live_in(self):
        """`ekg.__path__` is what an `import ekg.<anything>` consults, and it is bound because this
        port is `ekg.adapt.*`, so no `sys.path` insert is needed."""
        import ekg

        self.assertEqual(LC.__name__.split(".")[0], "ekg")
        self.assertTrue(Path(ekg.__path__[0], "classify").is_dir())
        from ekg.adapt.ports import classifier

        self.assertFalse(hasattr(classifier, "ensure_ekg"), "the sys.path shim is back")

    def test_an_injected_module_still_short_circuits_the_import(self):
        """`module=` is the test seam; passing it needs no checkout."""
        class _Stub:
            _CUE_SCAN_CHARS = 4321
        self.assertEqual(LC.engine_cue_scan_chars(module=_Stub()), 4321)


class TestProfilingRoles(unittest.TestCase):
    """Which documents taught this profile, and how. A pure function, no store.

    Three roles rather than one flat set, because "the model read it" and "the model cited it as
    evidence for a value" are different claims.
    """

    class _Prop:
        def __init__(self, evidence):
            self.evidence = set(evidence)

    def roles(self):
        return S1.profiling_roles(
            groups={"a": "invoice", "b": "bol", "c": "?"},
            rounds=[{"doc_ids": ["b", "d"]}, {"doc_ids": ["d"]}],
            pool={("cues", "bol", "x"): self._Prop(["b", "e"])})

    def test_each_role_lands_on_the_right_documents(self):
        self.assertEqual(self.roles(), {
            "a": "labelled",                          # in the grouping sample, got a genre
            "b": "probe_payload+labelled+cue_evidence",  # all three
            "d": "probe_payload",                     # read by a round, never cited
            "e": "cue_evidence",                      # cited without being in a round sample
        })

    def test_an_unlabelled_document_is_not_claimed(self):
        """`?` means the grouping probe declined to label the document, so it gets no role."""
        self.assertNotIn("c", self.roles())

    def test_the_join_order_is_fixed_not_set_order(self):
        """The role string is compared between runs and corpora, so it is sorted, not
        set-ordered."""
        one = S1.profiling_roles(groups={"z": "bol"}, rounds=[{"doc_ids": ["z"]}],
                                 pool={("k", "bol", "v"): self._Prop(["z"])})
        self.assertEqual(one["z"], "+".join(S1.ROLE_ORDER))

    def test_every_role_emitted_has_a_stated_meaning(self):
        """Every role stored in a `reason` column has a definition."""
        self.assertEqual(set(S1.ROLE_ORDER), set(S1.ROLE_MEANING))

    def test_the_artefact_carries_the_vocabulary_and_the_store_keeps_the_ids(self):
        """The artefact's `profiling_documents` block: role counts and definitions, no ids.

        Ids live in the journal, because a seed-legal profile cannot carry them; the block makes the
        role vocabulary readable from the artefact alone.
        """
        block = S1.profiling_documents(self.roles())
        self.assertEqual(block["n_documents"], 4)
        self.assertEqual(block["by_role"]["probe_payload+labelled+cue_evidence"], 1)
        self.assertEqual(sum(block["by_role"].values()), block["n_documents"])
        # Both tables, so every role string in `by_role` can be decomposed and defined.
        self.assertEqual(block["role_order"], list(S1.ROLE_ORDER))
        self.assertEqual(block["role_meaning"], dict(S1.ROLE_MEANING))
        for role_string in block["by_role"]:
            for role in role_string.split("+"):
                self.assertIn(role, block["role_meaning"])
        # No ids anywhere in it; they live in the journal.
        self.assertEqual(set(block["by_role"]) & set(self.roles()), set())
        self.assertIn("journal", block["where_the_ids_are"])
        # The limit travels with the block, not only with the store port.
        self.assertIn("verification", block["limit"])


@needs_ekg
class TestStoreTelemetry(unittest.TestCase):
    """The assay's only write path into an ekg store.

    Two tables, both excluded from the portable dump. The rows are findable by the dimensions ekg
    groups on, the artefact is byte-identical with or without a store, and a failing store does
    not fail the run.
    """

    @classmethod
    def setUpClass(cls):
        from ekg.adapt.ports.store import StoreTelemetry
        cls.ST = StoreTelemetry

    def _run(self, tmp: Path):
        from ekg.store import SqliteStore
        SqliteStore(tmp / "store.sqlite").close()   # `--store` records into an existing store
        tel = self.ST(tmp / "store.sqlite", "profile-t", command="assay profile-measure")
        content = S1.run_stage1(view(), _ScriptedLLM(), knobs(),
                                seed="t", scan_chars=SCAN, workers=1, telemetry=tel)
        return content, tel, tel.flush()

    def test_probe_usage_is_findable_where_the_engine_groups_on_it(self):
        """`llm_usage_rollup()` groups by `stage`, so the probe id goes in `unit_id`, not
        `stage`."""
        from ekg.store import SqliteStore
        with tempfile.TemporaryDirectory() as td:
            _, _, report = self._run(Path(td))
            s = SqliteStore(Path(td) / "store.sqlite")
            try:
                rows = s._conn.execute(
                    "SELECT stage, unit_type, unit_id, n_calls FROM llm_usage").fetchall()
                self.assertTrue(rows, "the run spent model calls but recorded none")
                self.assertEqual({r["stage"] for r in rows}, {"profile"})
                self.assertEqual({r["unit_type"] for r in rows}, {"probe"})
                self.assertIn(PR.P0.id, {r["unit_id"] for r in rows})
                self.assertEqual(report["probes"], len(rows))
                roll = {r["stage"]: r for r in s.llm_usage_rollup(run_label="profile-t")}
                self.assertEqual(roll["profile"]["units"], len(rows))
            finally:
                s.close()

    def test_every_document_the_model_read_gets_a_journal_row_with_its_role(self):
        from ekg.core import JournalStatus
        from ekg.store import SqliteStore
        with tempfile.TemporaryDirectory() as td:
            content, tel, report = self._run(Path(td))
            s = SqliteStore(Path(td) / "store.sqlite")
            try:
                rows = [r for r in s.list_journal(status=JournalStatus.OK)
                        if r.stage == "profile"]
                self.assertEqual(len(rows), report["documents"])
                self.assertTrue(rows)
                for r in rows:
                    self.assertTrue(set(str(r.reason).split("+")) <= set(S1.ROLE_ORDER),
                                    f"unknown role in journal.reason: {r.reason!r}")
                # At least one document was cited, not merely read, so the strongest role is
                # exercised.
                self.assertTrue(any("cue_evidence" in str(r.reason) for r in rows))
            finally:
                s.close()

    def test_the_run_opens_a_pass_and_closes_it(self):
        from ekg.store import SqliteStore
        with tempfile.TemporaryDirectory() as td:
            self._run(Path(td))
            s = SqliteStore(Path(td) / "store.sqlite")
            try:
                row = s._conn.execute(
                    "SELECT command, ended_at FROM runs WHERE run_label='profile-t'").fetchone()
                self.assertIsNotNone(row)
                self.assertIn("profile-measure", row["command"])
                self.assertIsNotNone(row["ended_at"], "an unfinished pass reads as a crashed one")
            finally:
                s.close()

    def test_neither_table_travels_in_the_portable_dump(self):
        """These rows record what a build did, not what it knows, so a restored store does not carry
        them."""
        import io

        from ekg.store import SqliteStore
        with tempfile.TemporaryDirectory() as td:
            self._run(Path(td))
            s = SqliteStore(Path(td) / "store.sqlite")
            try:
                buf = io.StringIO()
                s.dump(buf)
                self.assertNotIn("llm_usage", buf.getvalue())
                self.assertNotIn("cue_evidence", buf.getvalue())
            finally:
                s.close()

    def test_flushing_the_same_label_twice_does_not_double_count(self):
        """A re-run under the same label overwrites: the keys are (run_label, stage, unit_type,
        unit_id) and (doc_id, stage)."""
        from ekg.store import SqliteStore
        with tempfile.TemporaryDirectory() as td:
            _, tel, first = self._run(Path(td))
            again = tel.flush()
            self.assertEqual((first["probes"], first["documents"]),
                             (again["probes"], again["documents"]))
            s = SqliteStore(Path(td) / "store.sqlite")
            try:
                n = s._conn.execute("SELECT COUNT(*) AS n FROM llm_usage").fetchone()["n"]
                self.assertEqual(n, first["probes"])
            finally:
                s.close()

    def test_the_artefact_is_the_same_with_and_without_a_store(self):
        """Passing `--store` does not change the artefact digest; telemetry is buffered and written
        after."""
        with tempfile.TemporaryDirectory() as td:
            withstore, _, _ = self._run(Path(td))
        without = S1.run_stage1(view(), _ScriptedLLM(), knobs(),
                                seed="t", scan_chars=SCAN, workers=1)
        self.assertEqual(content_digest(stage=1, kind="measurables", content=withstore),
                         content_digest(stage=1, kind="measurables", content=without))

    def test_an_unwritable_store_is_reported_and_not_fatal(self):
        """A store failure is reported and the command carries on; the artefact is already on
        disk."""
        from ekg.cli import _flush_profile_telemetry

        class _Boom:
            def flush(self):
                raise RuntimeError("attempt to write a readonly database")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), \
                self.assertLogs("ekg.cli", "WARNING") as log:
            _flush_profile_telemetry(_Boom())  # must not raise
        # A warning, not a print: stdout is the coverage line, and WARNING reaches an operator who
        # configured no logging.
        said = "\n".join(log.output)
        self.assertIn("store not written", said)
        self.assertIn("artefact is unaffected", said)
        self.assertEqual(buf.getvalue(), "")

    def test_a_missing_store_is_not_created(self):
        """A mistyped `--store` path is reported rather than creating a store that holds only a
        ledger."""
        with tempfile.TemporaryDirectory() as td:
            tel = self.ST(Path(td) / "typo.sqlite", "profile-t")
            tel.record(usage_by_probe={}, roles={})
            with self.assertRaises(FileNotFoundError):
                tel.flush()
            self.assertFalse((Path(td) / "typo.sqlite").exists())


# =============================================================================== verifiers

class TestDatePatternVerifier(unittest.TestCase):
    """`verify_date_pattern` executes the regex. Every rejection names a different defect."""

    def check(self, regex, surfaces=("issued 2024-03-15", "issued 2024-04-02")):
        return CK.verify_date_pattern(regex, list(surfaces), min_precision=0.8, min_support=2)

    def test_a_regex_that_will_not_compile(self):
        res = self.check(r"(?P<year>\d{4}")
        self.assertEqual(res["verdict"], "reject")
        self.assertFalse(res["compiled"])
        self.assertIn("will not compile", res["reason"])

    def test_no_named_groups_means_the_engine_cannot_build_a_date(self):
        res = self.check(r"\d{4}-\d{2}-\d{2}")
        self.assertIn("no named groups", res["reason"])

    def test_group_names_outside_year_month_day_are_unreadable(self):
        res = self.check(r"(?P<yyyy>\d{4})-(?P<mm>\d{2})")
        self.assertIn("not among", res["reason"])

    def test_a_pattern_with_no_year_cannot_be_placed_on_a_timeline(self):
        res = self.check(r"(?P<month>\d{2})/(?P<day>\d{2})", surfaces=("03/15", "04/02"))
        self.assertIn("no `year`", res["reason"])

    def test_matches_that_are_not_real_dates_fail_on_precision(self):
        res = self.check(ISO, surfaces=["2024-03-15 2024-13-45", "2024-04-02 2024-99-99",
                                        "2024-05-08 2024-88-88"])
        self.assertEqual(res["n_matches"], 6)
        self.assertEqual(res["n_valid"], 3)
        self.assertEqual(res["verdict"], "reject")
        self.assertIn("resolve to a real date", res["reason"])

    def test_too_few_valid_dates_is_reported_as_too_few_and_not_as_wrong(self):
        res = self.check(ISO, surfaces=["issued 2024-03-15"])
        self.assertEqual(res["verdict"], "reject")
        self.assertIn("not enough here to tell", res["reason"])

    def test_a_month_name_pattern_is_admitted(self):
        res = self.check(r"(?P<month>[A-Z][a-z]{2}) (?P<day>\d{1,2}), (?P<year>\d{4})",
                         surfaces=["Mar 15, 2024", "Apr 2, 2024"])
        self.assertEqual(res["verdict"], "admit")
        self.assertEqual(res["n_valid"], 2)


class TestEntityTypeVerifier(unittest.TestCase):
    """The three rejection reasons of the entity-type verifier."""

    windows = {"a": "MV Northern Star sailed", "b": "MV Northern Star again",
               "c": "MV Coral Bay arrived"}

    def run_it(self, entries, sampled):
        return CK.verify_entity_types(entries=entries, windows=self.windows,
                                      sampled=set(sampled), cfg=knobs())

    def test_no_instances_is_v1s_failure_named(self):
        row = self.run_it([{"value": "vessel", "instances": []}], [])[0]
        self.assertFalse(row["accepted"])
        self.assertFalse(row["reviewable"])
        self.assertIn("nothing to count", row["reason"])

    def test_quotes_that_are_not_in_the_corpus(self):
        row = self.run_it([{"value": "vessel",
                            "instances": ["MV Invented", "MV Also Invented"]}], [])[0]
        self.assertEqual(row["n_attested"], 0)
        self.assertIn("occur in the corpus", row["reason"])

    def test_in_sample_only_is_not_a_prediction(self):
        row = self.run_it([{"value": "vessel",
                            "instances": ["MV Northern Star", "MV Coral Bay"]}],
                          ["a", "b", "c"])[0]
        self.assertFalse(row["accepted"])
        self.assertEqual(row["n_held_out_docs"], 0)
        self.assertIn("in-sample agreement", row["reason"])

    def test_held_out_confirmation_is_accepted(self):
        row = self.run_it([{"value": "vessel",
                            "instances": ["MV Northern Star", "MV Coral Bay"]}], ["a"])[0]
        self.assertTrue(row["accepted"])
        self.assertEqual(row["n_held_out_docs"], 2)
        self.assertIn("never sampled", row["reason"])


class TestEnumFieldVerification(unittest.TestCase):
    """Stage 1 does not report `accepted` for an item Stage 3 would hollow out.

    `verify_date_pattern` judges the regex and never sees `role`, so a pattern with a prose role
    would otherwise be published `accepted` and lose the field in the emitted profile.
    """

    VOCAB = {"date_role": ["published_at", "unknown"], "date_precision": ["day"],
             "ordinal": ["medium"]}

    def test_a_prose_role_is_named_as_the_offending_field(self):
        bad = CK.offending_enum_fields(
            "date_rules.content_patterns",
            {"role": "the date an official signed the approval letter",
             "precision": "day", "confidence": "medium"}, vocab=self.VOCAB)
        self.assertEqual(bad, ["role"])

    def test_an_in_set_item_offends_nothing_and_case_does_not_matter(self):
        self.assertEqual(CK.offending_enum_fields(
            "date_rules.content_patterns",
            {"role": " Published_At ", "precision": "day", "confidence": "medium"},
            vocab=self.VOCAB), [])

    def test_an_absent_field_is_not_an_invalid_one(self):
        """Omitting a role is legal (the engine has defaults) and does not reject a good regex."""
        self.assertEqual(CK.offending_enum_fields("date_rules.content_patterns", {},
                                                  vocab=self.VOCAB), [])

    def test_every_field_that_offends_is_reported_not_just_the_first(self):
        bad = CK.offending_enum_fields(
            "date_rules.content_patterns",
            {"role": "nope", "precision": "nope", "confidence": "0.9"}, vocab=self.VOCAB)
        self.assertEqual(bad, ["role", "precision", "confidence"])

    def test_a_leaf_with_no_constrained_field_is_left_alone(self):
        """The checked fields come from the prompt registry, so a leaf whose prompt declares none
        (every cue and entity leaf) is not checked against a vocabulary."""
        self.assertEqual(CK.offending_enum_fields("genres[].cues", {"role": "nonsense"},
                                                  vocab=self.VOCAB), [])
        self.assertEqual(CK.offending_enum_fields("no.such.leaf", {"role": "nonsense"},
                                                  vocab=self.VOCAB), [])

    def test_the_venue_leaf_is_checked_too(self):
        bad = CK.offending_enum_fields("date_rules.venues",
                                       {"value": "ASCO 2024", "start": "2024-01-01",
                                        "role": "when the conference met"}, vocab=self.VOCAB)
        self.assertEqual(bad, ["role"])


class TestPromptContract(unittest.TestCase):
    """Four prompts are shown statistics rather than documents, and must not be asked to quote."""

    def test_the_evidence_free_prompts_are_the_ones_that_see_no_documents(self):
        """`requires_evidence` means the reply must quote verbatim, which only a call shown document
        text can do. P0b, P0c and the four word-named prompts see measured material instead: P0b
        sees P0's labels, P0c the parents P0b made, CONSOLIDATE and NAME see ratified leaves, EXTRACT_PROMPT sees per-genre
        summaries plus accepted cues, and GENRE_SET_REVIEW sees the assembled profile's text about
        each genre.
        """
        no_evidence = {p.id for p in PR.PROMPTS.values() if not p.requires_evidence}
        self.assertEqual(no_evidence,
                         {"P0b", "P0c", "CONSOLIDATE", "NAME", "EXTRACT_PROMPT",
                          "GENRE_SET_REVIEW"},
                         "exactly these six prompts read no document text")

    def test_p10_is_gone_and_its_id_is_not_reused(self):
        """The retired id `P10` stays unresolvable, so artefacts that record it stay readable."""
        self.assertNotIn("P10", PR.PROMPTS)
        self.assertFalse(hasattr(PR, "P10"))
        self.assertEqual([p.id for p in PR.LEAF_PROMPTS],
                         [f"P{i}" for i in range(1, 13) if i != 10])

    def test_an_evidence_free_item_is_still_dropped_where_evidence_is_required(self):
        items, meta = PR.parse_items(
            PR.P4, json.dumps({"items": [{"value": "shipped on board"}], "refused": False}))
        self.assertEqual(items, [])
        self.assertEqual(len(meta["dropped"]), 1)


class TestOurOwnTemplateEchoedBack(unittest.TestCase):
    """`render_prompt` ends every prompt with `[<shape>, ...]`, and `...` is not JSON.

    Replies sometimes copy the `...` verbatim, or close the item object and go to `"refused"`
    without closing the array. Those are complete answers, so the parser repairs them.
    """

    def test_the_output_template_still_contains_the_placeholder_these_rules_forgive(self):
        """Fails if the template stops emitting `...`, so the repair can be revisited."""
        rendered = PR.render_prompt(PR.EXTRACT_PROMPT, payload="x")
        self.assertIn(", ...]", rendered)

    def test_an_echoed_ellipsis_element_parses(self):
        reply = ('```json\n{"items": [{"value": "A letter.", "note_rule": "One note."}, ...], '
                 '"refused": false, "note": ""}\n```')
        items, meta = PR.parse_items(PR.EXTRACT_PROMPT, reply)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["value"], "A letter.")
        self.assertEqual(meta["dropped"], [])

    def test_an_items_array_the_model_left_open_parses(self):
        reply = ('{"items": [{"value": "A record.", "note_rule": "One note."}, '
                 '"refused": false, "note": ""}')
        items, _ = PR.parse_items(PR.EXTRACT_PROMPT, reply)
        self.assertEqual([i["value"] for i in items], ["A record."])

    def test_a_well_formed_reply_is_never_rewritten(self):
        """The repair candidates come last, so a well-formed reply is parsed exactly as written."""
        payload = {"items": [{"value": "kept", "note_rule": "..."},
                             {"value": "also kept"}], "refused": False, "note": "..."}
        items, _ = PR.parse_items(PR.EXTRACT_PROMPT, json.dumps(payload))
        self.assertEqual([i["value"] for i in items], ["kept", "also kept"])
        self.assertEqual(items[0]["note_rule"], "...")

    def test_a_truncated_reply_still_fails(self):
        """Truncation cuts mid-string, so `refused` never arrives and no rule matches it.

        The repair does not rescue this case: half an answer that parses looks like a complete one.
        """
        with self.assertRaises(ValueError):
            PR.extract_json('{"items": [{"value": "A letter that stops mid-sen')
        with self.assertRaises(ValueError):
            PR.extract_json('```json\n{"items": [{"value": "A letter", "note_rule": "one no')


class TestClosedValueSets(unittest.TestCase):
    """A prompt whose field the engine types as an enum names the set it may choose from.

    Without the list, the model answers in prose, `stage3.enum_or_drop` strips the field, and the
    leaf ships without it. Three tests: the prompt lists the values, the values come from the
    engine rather than a copy, and the constrained fields match what Stage 3 coerces.
    """

    #: A stand-in vocabulary, not the engine's, so the tests would fail if real values were
    #: hardcoded into the prompt. `test_the_values_are_the_engines` is the one place the real sets
    #: are used, read the same way the code reads them.
    FAKE = {"date_role": ("aardvark_at",), "date_precision": ("fortnight",),
            "ordinal": ("tepid",), "authority": ("ceremonial",), "date_source": ("smoke",)}

    def _render(self, spec):
        return PR.render_prompt(spec, payload="doc", vocab=self.FAKE)

    def test_every_constrained_field_and_its_values_reach_the_prompt(self):
        for spec in PR.PROMPTS.values():
            if not spec.enum_fields:
                continue
            text = self._render(spec)
            self.assertIn("CLOSED VALUE SETS", text, spec.id)
            for item_field, kind in spec.enum_fields:
                self.assertIn(f"  {item_field}: ", text, f"{spec.id}.{item_field}")
                for value in self.FAKE[kind]:
                    self.assertIn(value, text, f"{spec.id}.{item_field} -> {value}")

    def test_a_prompt_with_no_constrained_field_gains_no_block(self):
        """P4 has no enumerated field, so it renders without the block."""
        self.assertEqual(PR.P4.enum_fields, ())
        self.assertNotIn("CLOSED VALUE SETS", self._render(PR.P4))

    def test_the_values_appear_before_the_material(self):
        """The allowed values come before the documents, which can be long."""
        text = self._render(PR.P8)
        self.assertLess(text.index("CLOSED VALUE SETS"), text.index("MATERIAL"))

    def test_no_prompt_restates_a_closed_set_as_a_literal(self):
        """No copied literal value lists remain in the prompts."""
        for spec in PR.PROMPTS.values():
            blob = spec.item_shape + spec.task + spec.examples + spec.notes
            for literal in ("day|month|year", "low|medium|high"):
                self.assertNotIn(literal, blob, f"{spec.id} copies {literal!r}")

    def test_an_unknown_vocabulary_kind_fails_loudly(self):
        """An unknown kind raises rather than rendering a prompt without its constraint."""
        bad = PR.PromptSpec(id="X", leaf=None, fanout="corpus", task="t", item_shape="{}",
                            enum_fields=(("role", "no_such_kind"),))
        with self.assertRaises(KeyError):
            PR.render_prompt(bad, payload="p", vocab=self.FAKE)

    @needs_ekg
    def test_the_values_are_the_engines(self):
        from ekg.adapt.ports.profile import engine_vocabularies

        vocab = engine_vocabularies()
        text = PR.render_prompt(PR.P8, payload="doc")
        for value in vocab["date_role"]:
            self.assertIn(value, text, f"engine role {value} missing from P8")
        self.assertEqual(PR._engine_vocab()["date_role"],
                         tuple(sorted(vocab["date_role"])),
                         "the cassette is keyed on prompt text, so the order must be stable")

    @needs_ekg
    def test_constrained_fields_are_exactly_the_ones_stage_3_coerces(self):
        """The fields Stage 3 drops are exactly the fields the prompt constrains.

        Feeds Stage 3 an entry whose every declared field holds a value no engine enum has. A field
        Stage 3 coerces but the prompt does not constrain would ship empty; a field the prompt
        constrains but Stage 3 ignores is an invented contract.
        """
        leaves = {
            "date_rules.content_patterns": {"outcome": "measured", "entries": [{
                "value": r"(?P<year>\d{4})", "accepted": True, "role": "not-an-engine-role",
                "precision_declared": "not-a-precision", "confidence": "not-an-ordinal"}]},
            "date_rules.venues": {"outcome": "measured", "entries": [{
                "value": "ASCO 2024", "accepted": True, "start": "2024-01-01",
                "role": "not-an-engine-role", "precision": "not-a-precision"}]},
        }
        out = S3.join({"content": {"genres": [], "leaves": leaves}},
                      {"content": {"rulings": {}}})

        # `dropped_fields` records the kind (`date_role`), not the item field (`role`), so the
        # comparison is on kinds, which are unique within a prompt.
        def kinds_dropped(prefix):
            return {d["field"] for path, rec in out["provenance"].items()
                    if path.startswith(prefix) for d in rec.get("dropped_fields", ())}

        for spec, prefix in ((PR.P8, "date_rules.content_patterns["),
                             (PR.P9, "date_rules.venues[")):
            with self.subTest(spec.id):
                self.assertEqual(kinds_dropped(prefix), {k for _, k in spec.enum_fields})
        # The emitted profile keeps none of them.
        self.assertEqual(out["profile"]["date_rules"]["content_patterns"],
                         [{"regex": r"(?P<year>\d{4})"}])


# =============================================================================== the chain

class TestArtefactChain(unittest.TestCase):
    """The chain's integrity guarantee, and the two ways it can be broken."""

    def test_digest_ignores_the_wall_clock(self):
        a = content_digest(stage=1, kind="measurables", content={"x": 1})
        b = content_digest(stage=1, kind="measurables", content={"x": 1})
        self.assertEqual(a, b, "a digest that moves with the clock cannot prove two runs agreed")

    def test_a_hand_edited_artefact_is_refused_on_read(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "measurables.json"
            write_artefact(p, stage=1, content={"genres": ["a"]})
            obj = json.loads(p.read_text())
            obj["content"]["genres"] = ["b"]
            p.write_text(json.dumps(obj))
            with self.assertRaises(ArtefactError) as cm:
                read_artefact(p, expect_stage=1)
            self.assertIn("digest mismatch", str(cm.exception))

    def test_the_wrong_stage_is_refused_by_name(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rulings.json"
            write_artefact(p, stage=2, content={})
            with self.assertRaises(ArtefactError) as cm:
                read_artefact(p, expect_stage=1)
            self.assertIn("stage-2", str(cm.exception))

    def test_verify_chain_catches_a_ruling_carried_onto_other_measurements(self):
        m1 = write_artefact(Path(tempfile.mkdtemp()) / "m.json", stage=1, content={"v": 1})
        m2 = write_artefact(Path(tempfile.mkdtemp()) / "m.json", stage=1, content={"v": 2})
        rulings = write_artefact(Path(tempfile.mkdtemp()) / "r.json", stage=2, content={},
                                 inputs=[link(m1)])
        self.assertEqual(verify_chain(rulings, {"measurables": m1}), [])
        problems = verify_chain(rulings, {"measurables": m2})
        self.assertEqual(len(problems), 1)
        self.assertIn("has changed since", problems[0])


# =============================================================================== stage 2

@needs_ekg
class TestStage2(unittest.TestCase):
    """The four leaves no corpus can settle. No model calls in this stage."""

    @classmethod
    def setUpClass(cls):
        cls.llm = _ScriptedLLM()
        cls.content = S1.run_stage1(view(), cls.llm, knobs(), seed="t",
                                    scan_chars=SCAN)
        from ekg.adapt.ports.profile import (
            engine_default_role_priority, engine_vocabularies,
        )
        cls.vocab = engine_vocabularies()
        cls.questions = S2.build_questions(
            cls.content, vocab=cls.vocab,
            default_role_priority=engine_default_role_priority())
        cls.by_id = {q["id"]: q for q in cls.questions}

    def test_one_question_per_normative_decision_and_no_more(self):
        expected = {f"authority:{BOL}", f"authority:{INV}", f"genre:{BOL}", f"genre:{INV}",
                    "role_priority", "source_priority",
                    "guard_token_pairs", "merge_types:genres", "merge_types:entity_types",
                    "merge_types:note_types"}
        self.assertEqual(set(self.by_id), expected)
        for q in self.questions:
            for key in ("prompt", "why", "if_declined", "default", "evidence", "digest"):
                self.assertIn(key, q)

    def test_the_operator_is_never_asked_which_vocabulary_to_bind(self):
        """Not asked: the answer depends on `$EKG_VOCAB_DIR` on the host that runs resolve, so a
        guess here would make `run_resolve` raise."""
        self.assertEqual([q for q in self.questions if q["id"].startswith("vocabulary")], [])
        self.assertEqual([q for q in self.questions if "resolver" in q["id"]], [])
        for q in self.questions:
            self.assertFalse(str(q.get("leaf", "")).startswith("resolvers"), q["id"])

    def test_the_options_come_from_the_engines_live_enums(self):
        self.assertEqual(self.by_id[f"authority:{BOL}"]["options"], self.vocab["authority"])
        self.assertEqual(self.by_id["role_priority"]["options"], self.vocab["date_role"])
        self.assertEqual(self.by_id["source_priority"]["options"], self.vocab["date_source"])

    def test_role_priority_evidence_names_the_roles_the_patterns_produce(self):
        ev = self.by_id["role_priority"]["evidence"]
        self.assertEqual(ev["roles_your_accepted_patterns_produce"], {"effective_at": 1})
        self.assertEqual(ev["roles_produced_but_absent_from_the_default"], [])

    def test_all_three_merge_questions_have_one_shape_and_merge_nothing_by_default(self):
        """The mirror of `guard_token_pairs`: same `pairs` shape, opposite default.

        There are three merge questions, the genre one is asked whether or not a probe proposed a
        pair, and all three arrive empty. The signals are lexical, so a pre-filled merge would be
        the assay proposing a vocabulary change it cannot justify. """
        for key, leaf in (("genres", "genres[]merge_candidates"),
                          ("entity_types", "entity_types"), ("note_types", "note_types")):
            q = self.by_id[f"merge_types:{key}"]
            self.assertEqual(q["kind"], "pairs")
            self.assertEqual(q["default"], [])
            self.assertEqual(q["options"], [])
            self.assertIsNone(q["recommendation"])
            self.assertEqual(q["leaf"], leaf)
            self.assertIn("name to keep", q["prompt"])

    def test_the_merge_question_carries_the_whole_set_and_ranks_the_pairs(self):
        ent = self.by_id["merge_types:entity_types"]["evidence"]
        self.assertEqual(set(ent["names"]), {"vessel", "counterparty"})
        # `n_held_out_docs` is the entity verifier's measure, and the brief carries it.
        self.assertGreater(ent["names"]["vessel"]["n_held_out_docs"], 0)
        # No shared word, no shared surface: no pair is suggested.
        self.assertEqual(ent["pairs_worth_a_look"], [])
        self.assertEqual(ent["n_pairs_not_shown"], 0)

        note = self.by_id["merge_types:note_types"]["evidence"]
        self.assertEqual(note["pairs_worth_a_look"], [
            {"pair": ["delivery_term", "payment_term"], "signals": ["shared_word"],
             "shared_words": ["term"]}])

    def test_the_answer_template_names_the_types_a_merge_pair_may_use(self):
        """The template is answerable on its own: `--apply-reviews` reads it, not questions.json.

        Kind `pairs` has no closed option list, so the merge row restates the type names and the
        ranked shortlist without pre-filling `value`.
        """
        row = S2._template_row(self.by_id["merge_types:note_types"])
        self.assertIsNone(row["value"])                       # still merges nothing by default
        self.assertEqual(row["_default_if_declined"], [])
        self.assertEqual(row["_names"], sorted(self.by_id["merge_types:note_types"]
                                               ["evidence"]["names"]))
        self.assertEqual(row["_pairs_worth_a_look"], [["delivery_term", "payment_term"]])
        self.assertIn("NOT a recommendation", row["_note"])
        # A hint, not an input: an unedited row still ratifies.
        plain = S2._template_row(self.by_id["role_priority"])
        self.assertNotIn("_names", plain)
        self.assertNotIn("_pairs_worth_a_look", plain)

    def test_a_merge_answer_naming_an_unmeasured_type_is_caught_while_the_file_is_open(self):
        """Stage 2 rejects a merge naming an unmeasured type; Stage 3's RULE 7 checks again, because
        a rulings file can be hand-edited."""
        q = self.by_id["merge_types:entity_types"]
        self.assertEqual(S2.validate_answer(q, "vessel|counterparty", vocab=self.vocab),
                         [["vessel", "counterparty"]])
        with self.assertRaises(S2.Stage2Error) as cm:
            S2.validate_answer(q, [["vessel", "air_waybill"]], vocab=self.vocab)
        self.assertIn("air_waybill", str(cm.exception))
        with self.assertRaises(S2.Stage2Error):
            S2.validate_answer(q, [["vessel", "vessel"]], vocab=self.vocab)
        # `guard_token_pairs` is exempt: its tokens are free text, not names this run measured.
        self.assertEqual(
            S2.validate_answer(self.by_id["guard_token_pairs"], "east|west", vocab=self.vocab),
            [["east", "west"]])

    def test_guard_pair_default_is_the_verified_candidates_only(self):
        self.assertEqual(self.by_id["guard_token_pairs"]["default"],
                         [["shipper", "consignee"]])
        self.assertEqual(self.by_id["guard_token_pairs"]["evidence"]["rejected_as_redundant"],
                         [["signed", "non-signed"]])

    # -- validation --------------------------------------------------------------------

    def test_an_empty_ranking_is_refused_because_it_disables_every_role(self):
        with self.assertRaises(S2.Stage2Error) as cm:
            S2.validate_answer(self.by_id["role_priority"], [], vocab=self.vocab)
        self.assertIn("disable EVERY role", str(cm.exception))

    def test_a_role_the_engine_does_not_have_is_refused_here_not_at_stage_4(self):
        with self.assertRaises(S2.Stage2Error) as cm:
            S2.validate_answer(self.by_id["role_priority"], ["signed_at"], vocab=self.vocab)
        self.assertIn("not date roles", str(cm.exception))

    def test_a_duplicated_role_is_refused(self):
        with self.assertRaises(S2.Stage2Error):
            S2.validate_answer(self.by_id["role_priority"], ["as_of", "as_of"],
                               vocab=self.vocab)

    def test_an_authority_outside_the_enum_is_refused(self):
        with self.assertRaises(S2.Stage2Error):
            S2.validate_answer(self.by_id[f"authority:{BOL}"], "total", vocab=self.vocab)

    def test_a_source_outside_the_enum_is_refused(self):
        with self.assertRaises(S2.Stage2Error):
            S2.validate_answer(self.by_id["source_priority"], {"vibes": 9}, vocab=self.vocab)

    def test_declining_records_the_engine_default_and_says_who_declined(self):
        got = S2.apply_answers(self.questions, {}, vocab=self.vocab)
        self.assertEqual(len(got["declined"]), len(self.questions))
        for r in got["rulings"].values():
            self.assertTrue(r["declined"])
            self.assertEqual(r["source"], "engine_default")
            self.assertNotIn("decided_by", r)

    def test_an_answer_to_a_question_from_a_different_run_is_refused(self):
        with self.assertRaises(S2.Stage2Error) as cm:
            S2.apply_answers(self.questions, {"authority:invoice_v3": "high"},
                             vocab=self.vocab)
        self.assertIn("different Stage 1 run", str(cm.exception))

    def test_source_is_computed_from_the_value_and_never_asked(self):
        q = self.by_id[f"authority:{BOL}"]
        self.assertEqual(S2.classify_source(q, "low", declined=False), "engine_default")
        self.assertEqual(S2.classify_source(q, "high", declined=False), "operator")
        self.assertEqual(S2.classify_source(q, "high", declined=True), "engine_default")

    # -- the three file modes ----------------------------------------------------------

    def test_review_mode_writes_only_the_why_and_decides_nothing(self):
        """`--review` is read-only: it writes `questions.json` and not the template."""
        with tempfile.TemporaryDirectory() as td:
            art = write_artefact(Path(td) / "measurables.json", stage=1, content=self.content)
            res = S2.run_stage2(art, mode="review", out_dir=td)
            self.assertFalse((Path(td) / "rulings.json").exists())
            self.assertFalse((Path(td) / "answers.template.json").exists())
            self.assertEqual(Path(res["questions_path"]).name, "questions.json")
            self.assertEqual([q["id"] for q in res["questions"]], list(self.by_id))
            said = json.loads(Path(res["questions_path"]).read_text())
            self.assertIn("--apply-reviews", said["_is"])

    def test_export_mode_decides_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            art = write_artefact(Path(td) / "measurables.json", stage=1, content=self.content)
            res = S2.run_stage2(art, mode="export", out_dir=td,
                                reviews_path=Path(td) / "answers.template.json")
            self.assertFalse((Path(td) / "rulings.json").exists())
            self.assertFalse((Path(td) / "questions.json").exists())
            tmpl = json.loads(Path(res["template_path"]).read_text())
            self.assertEqual(set(tmpl["answers"]), set(self.by_id))
            for row in tmpl["answers"].values():
                self.assertIsNone(row["value"])
                self.assertIn("_default_if_declined", row)

    def test_apply_mode_asks_for_no_name(self):
        """An answers file without a decider applies cleanly."""
        with tempfile.TemporaryDirectory() as td:
            art = write_artefact(Path(td) / "measurables.json", stage=1, content=self.content)
            ans = Path(td) / "a.json"
            ans.write_text(json.dumps({"answers": {}}))
            res = S2.run_stage2(art, mode="apply", out_dir=td, reviews_path=ans)
            self.assertEqual(res["n_declined"], res["n_questions"])
            sig = res["artefact"]["content"]["signature"]
            self.assertNotIn("decided_by", sig)

    def test_any_other_mode_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            art = write_artefact(Path(td) / "measurables.json", stage=1, content=self.content)
            for gone in ("interactive", "brief", "answers"):     # the last two are retired names
                with self.assertRaises(S2.Stage2Error) as cm:
                    S2.run_stage2(art, mode=gone, out_dir=td)
                self.assertIn("use review, export or apply", str(cm.exception))
            for needs_a_file in ("export", "apply"):
                with self.assertRaises(S2.Stage2Error):
                    S2.run_stage2(art, mode=needs_a_file, out_dir=td)

    def test_the_signature_is_tamper_evident(self):
        got = S2.apply_answers(self.questions, {"role_priority": {"value": ["as_of"]}},
                               vocab=self.vocab)
        sig = S2.sign(rulings=got["rulings"], measurables_digest="d1")
        same = S2.sign(rulings=got["rulings"], measurables_digest="d1")
        self.assertEqual(sig["sig"], same["sig"])
        other = S2.sign(rulings=got["rulings"], measurables_digest="d2")
        self.assertNotEqual(sig["sig"], other["sig"],
                            "the same answers against different measurements must not sign "
                            "to the same value")
        tampered = copy.deepcopy(got["rulings"])
        tampered["role_priority"]["value"] = ["filed_at"]
        self.assertNotEqual(sig["sig"],
                            S2.sign(rulings=tampered,
                                    measurables_digest="d1")["sig"])


# =============================================================================== stage 3

@needs_ekg
class TestStage3(unittest.TestCase):
    """Join, reconcile, name, validate, and refuse rather than split a difference."""

    def test_a_role_absent_from_role_priority_is_a_hard_stop(self):
        """A role absent from `role_priority` cannot win, so the pattern is dead config."""
        profile = {"name": None, "entity_types": ["vessel"], "note_types": [],
                   "genres": [], "resolvers": [], "guard_token_pairs": [],
                   "date_rules": {"path_patterns": [], "filename_patterns": [],
                                  "content_patterns": [{"regex": ISO, "role": "data_cutoff"}],
                                  "venues": []}}
        rulings = {"content": {"rulings": {
            "role_priority": {"leaf": "date_rules.role_priority", "group": "",
                              "value": ["as_of", "filed_at"], "source": "operator",
                              "declined": False, "rationale": ""}}}}
        rec = S3.reconcile(profile, measurables={"content": {"leaves": {}}},
                           rulings_art=rulings, provenance={})
        self.assertEqual(len(rec["refusals"]), 1)
        r = rec["refusals"][0]
        self.assertEqual(r["rule"], "pattern_role_not_in_role_priority")
        self.assertEqual(r["role"], "data_cutoff")
        self.assertIn("look active and be dead", r["why"])
        self.assertIn("Stage 2", r["resolve_by"])
        # The pattern is still there: Stage 3 has no discretion to drop it.
        self.assertEqual(len(profile["date_rules"]["content_patterns"]), 1)

    def test_a_dropped_genre_takes_its_cues_with_it(self):
        profile = {"name": None, "entity_types": ["vessel"], "note_types": [],
                   "genres": [{"name": BOL, "cues": ["shipped on board"],
                               "filename_tokens": ["bol"], "formats": ["txt"],
                               "authority": "drop"}],
                   "resolvers": [], "guard_token_pairs": [],
                   "date_rules": {"path_patterns": [], "filename_patterns": [],
                                  "content_patterns": [], "venues": []}}
        prov = {f"genres[{BOL}].cues": {"source": "measured"}}
        rulings = {"content": {"rulings": {
            f"authority:{BOL}": {"leaf": "genres[].authority", "group": BOL, "value": "drop",
                                 "source": "operator",
                                 "declined": False, "rationale": ""}}}}
        rec = S3.reconcile(profile, measurables={"content": {"leaves": {}}},
                           rulings_art=rulings, provenance=prov)
        self.assertEqual(profile["genres"], [])
        self.assertEqual(rec["actions"][0]["rule"], "genre_dropped_sweeps_its_signals")
        self.assertEqual(rec["actions"][0]["swept"]["cues"], 1)
        self.assertNotIn(f"genres[{BOL}].cues", prov)

    def test_a_resolver_binding_for_an_undeclared_type_is_dropped(self):
        profile = {"name": None, "entity_types": ["vessel"], "note_types": [], "genres": [],
                   "resolvers": [{"entity_type": "berth", "vocabulary": "alias",
                                  "strategy": "alias"}],
                   "guard_token_pairs": [],
                   "date_rules": {"path_patterns": [], "filename_patterns": [],
                                  "content_patterns": [], "venues": []}}
        rec = S3.reconcile(profile, measurables={"content": {"leaves": {}}},
                           rulings_art={"content": {"rulings": {}}}, provenance={})
        self.assertEqual(profile["resolvers"], [])
        self.assertEqual(rec["actions"][0]["rule"], "resolver_binding_dropped")

    def test_a_redundant_guard_pair_is_dropped_with_the_engine_citation(self):
        profile = {"name": None, "entity_types": ["vessel"], "note_types": [], "genres": [],
                   "resolvers": [],
                   "guard_token_pairs": [["shipper", "consignee"], ["her2+", "her2-"],
                                         ["signed", "non-signed"]],
                   "date_rules": {"path_patterns": [], "filename_patterns": [],
                                  "content_patterns": [], "venues": []}}
        rec = S3.reconcile(profile, measurables={"content": {"leaves": {}}},
                           rulings_art={"content": {"rulings": {}}}, provenance={})
        self.assertEqual(profile["guard_token_pairs"], [["shipper", "consignee"]])
        action = [a for a in rec["actions"] if a["rule"] == "redundant_guard_pairs_dropped"][0]
        self.assertEqual(len(action["pairs"]), 2)
        self.assertIn("206-213", action["why"])

    def test_the_two_kinds_of_empty_are_kept_apart(self):
        leaves = {"date_rules.venues": {"outcome": "not_attempted", "n_tested": 0},
                  "note_types": {"outcome": "measured_empty", "n_tested": 4}}
        rulings = {"content": {"rulings": {
            "source_priority": {"leaf": "date_rules.source_priority", "group": "", "value": {},
                                "source": "engine_default",
                                "declined": True, "rationale": ""}}}}
        profile = {"name": None, "entity_types": ["vessel"], "note_types": [], "genres": [],
                   "resolvers": [], "guard_token_pairs": [],
                   "date_rules": {"path_patterns": [], "filename_patterns": [],
                                  "content_patterns": [], "venues": []}}
        rec = S3.reconcile(profile, measurables={"content": {"leaves": leaves}},
                           rulings_art=rulings, provenance={})
        self.assertEqual(rec["empties"]["date_rules.venues"]["outcome"], "not_attempted")
        self.assertEqual(rec["empties"]["note_types"]["outcome"], "measured_empty")
        self.assertEqual(rec["empties"]["date_rules.source_priority"]["outcome"], "skipped")

    def test_a_name_that_collides_with_a_registered_profile_is_a_refusal_not_a_rename(self):
        with self.assertRaises(S3.Stage3Error) as cm:
            S3.name_profile(None, {"entity_types": ["x"], "genres": [], "note_types": []},
                            taken=["pharma"], override="pharma")
        msg = str(cm.exception)
        self.assertIn("REFUSAL, not a rename", msg)
        self.assertIn("no collision guard", msg)

    def test_a_name_that_is_not_a_slug_is_refused(self):
        with self.assertRaises(S3.Stage3Error):
            S3.name_profile(None, {"entity_types": ["x"], "genres": [], "note_types": []},
                            taken=[], override="Freight Documents!")

    def test_an_operator_supplied_name_is_recorded_as_human_authored(self):
        got = S3.name_profile(None, {"entity_types": ["x"], "genres": [], "note_types": []},
                              taken=["pharma"], override="freight_docs")
        self.assertEqual(got["source"], "human_authored")
        self.assertEqual(got["collision_checked_against"], ["pharma"])

    def test_validate_cites_the_engines_non_empty_validator(self):
        problems = S3.validate({"name": "x", "entity_types": []})
        self.assertTrue(any(":217" in p for p in problems))

    def test_validate_catches_a_duplicate_genre_and_a_double_binding(self):
        problems = S3.validate({
            "name": "x", "entity_types": ["a", "a"],
            "genres": [{"name": BOL}, {"name": BOL}],
            "resolvers": [{"entity_type": "a"}, {"entity_type": "a"}],
            "guard_token_pairs": [["only"]]})
        joined = " | ".join(problems)
        self.assertIn("duplicates", joined)
        self.assertIn("duplicate genre names", joined)
        self.assertIn("two resolver bindings", joined)
        self.assertIn("is not a pair", joined)


# ================================================ the genre merge: leaf 18, then RULE 7

@needs_ekg
class TestGenreMergeCandidates(unittest.TestCase):
    """Leaf 18 end to end: measured in Stage 1, ruled in Stage 2, applied by RULE 7.

    `_ScriptedLLM._p12` refuses, which is correct for the freight fixture; this class scripts the
    positive answer.
    """

    class _Merging(_ScriptedLLM):
        def _p12(self, call):
            """Names the two groups in alphabetical order, as the prompt requires."""
            return {"items": [{"value": [BOL, INV],
                               "same_kind_because": "both record one consignment for one payer",
                               "distinction_if_any": "only one of them is signed by the master",
                               "evidence": ["bol_1", "inv_1"]}]}

    @classmethod
    def setUpClass(cls):
        from ekg.adapt.ports.profile import (
            engine_default_role_priority, engine_vocabularies,
        )
        cls.llm = cls._Merging()
        cls.content = S1.run_stage1(view(), cls.llm, knobs(), seed="t",
                                    scan_chars=SCAN)
        cls.blob = cls.content["leaves"]["genres[]merge_candidates"]
        cls.questions = S2.build_questions(
            cls.content, vocab=engine_vocabularies(),
            default_role_priority=engine_default_role_priority())

    # -- stage 1 ------------------------------------------------------------------------
    def test_the_model_signal_alone_carries_a_pair_the_corpus_is_silent_about(self):
        """The union, not the intersection: the fixture's cues do not leak, and the pair stands.

        An intersection would lose every genre that has no verified cue.
        """
        self.assertEqual(self.blob["outcome"], "measured")
        entries = [e for e in self.blob["entries"] if e.get("accepted")]
        self.assertEqual(len(entries), 1)
        row = entries[0]
        self.assertEqual(row["genres"], [BOL, INV])
        self.assertEqual(row["signals"], ["model"])
        self.assertEqual(row["stability"], 1.0, "paired in both rounds")
        self.assertEqual(row["same_kind_because"],
                         "both record one consignment for one payer")
        self.assertIn("signed by the master", row["distinction_if_any"])
        self.assertIn("read both groups", row["reason"])
        # The corpus half is silent, so the assertion above is about the union.
        collision = self.content["checks"]["checks"]["3_collision"]
        self.assertEqual(collision["n_genre_pairs_to_rule_on"], 0)
        self.assertEqual(collision["genre_vocabulary_collisions"], [])
        self.assertEqual(self.llm.n("P12"), 2, "one call per round, not one per genre")

    # -- the corpus signal, on its own -------------------------------------------------
    LEAK_ROWS = {"genres[].cues": {"entries": [
        {"group": "approval_letter", "value": "is approved", "accepted": False,
         "leak_rule": {"reject_leak_rate": 0.05, "min_leak_support": 30},
         "leak_by_genre": {
             "supplement_approval_letter": {"n": 40, "rate": 0.8, "rate_lcb": 0.66,
                                            "underpowered": False},
             # Too few documents to carry a rate: no condemnation, however high the point estimate.
             "trial_record": {"n": 4, "rate": 1.0, "rate_lcb": 0.4, "underpowered": True}}},
        {"group": "approval_letter", "value": "dear applicant", "accepted": True,
         "leak_rule": {"reject_leak_rate": 0.05},
         "leak_by_genre": {"supplement_approval_letter": {"n": 40, "rate": 0.01,
                                                          "rate_lcb": 0.0,
                                                          "underpowered": False}}},
        # No group: a corpus-level row is not a genre's vocabulary.
        {"group": "", "value": "page 1 of", "accepted": True},
    ]}}

    def test_the_corpus_signal_needs_no_model_call_and_ignores_a_genre_too_small_to_judge(self):
        """`genre_collisions` re-reads rows Stage 1 already computed; no new threshold."""
        cols = CK.genre_collisions(self.LEAK_ROWS)
        self.assertEqual(len(cols), 1)
        col = cols[0]
        self.assertEqual(col["genres"], ["approval_letter", "supplement_approval_letter"])
        self.assertEqual(col["n_terms_condemned"], 1)
        self.assertEqual(col["by_genre"]["approval_letter"]["examples"], ["is approved"])
        self.assertEqual(col["by_genre"]["approval_letter"]["n_terms_proposed"], 2)
        self.assertEqual(col["shared_name_tokens"], ["approval", "letter"])
        self.assertNotIn("trial_record", [g for c in cols for g in c["genres"]])

    def test_a_corpus_only_pair_is_recorded_with_its_evidence_but_not_put_to_the_operator(self):
        """Only a pair some round proposed reaches Stage 2; the leak arithmetic stays as evidence.

        `genre_collisions` compares proposed cue terms, so the corpus signal fires on most pairs and
        would flood Stage 2. A pair no round proposed has no m/M to report.
        """
        rows = CK.verify_merge_candidates(
            entries=[{"value": ["trial_record", "trial_registration"], "stability": 0.2},
                     {"value": ["trial_record", "air_waybill"], "stability": 1.0}],
            collisions=CK.genre_collisions(self.LEAK_ROWS),
            genres=["approval_letter", "supplement_approval_letter", "trial_record",
                    "trial_registration"],
            min_stability=0.5)
        by_pair = {tuple(r["genres"]): r for r in rows}
        corpus = by_pair[("approval_letter", "supplement_approval_letter")]
        self.assertFalse(corpus["accepted"], "a merge no probe proposed is one nobody claimed")
        self.assertIsNone(corpus["stability"], "no round proposed it, so there is no m/M for it")
        self.assertEqual(corpus["signals"], ["corpus"])
        self.assertIn("condemned by the other genre", corpus["reason"])
        self.assertIn("never paired them", corpus["reason"])
        self.assertIn("by_genre", corpus["collision"], "the evidence is kept, not dropped")
        weak = by_pair[("trial_record", "trial_registration")]
        self.assertFalse(weak["accepted"])
        self.assertIn("stability floor", weak["reason"])
        # A pair naming a group that is not an accepted genre is recorded, not dropped.
        unusable = next(r for r in rows if "air_waybill" in r["genres"])
        self.assertFalse(unusable["accepted"])
        self.assertIn("air_waybill", unusable["reason"])

    def test_check_6_exempts_an_item_no_round_proposed_instead_of_failing_it(self):
        """A `None` stability is an absence of measurement, and no check fails on an absence.

        The exemption keys off the missing measurement, not the leaf name, and the count is
        reported. """
        leaves = {
            "entity_types": {"entries": [
                {"value": "drug", "accepted": True, "stability": 1.0, "n_held_out_docs": 1}]},
            "genres[]merge_candidates": {"entries": [
                {"value": ["a", "b"], "accepted": True, "stability": None}]},
        }
        out = CK.five_checks(leaves=leaves, grouping={"source": "induced"}, groups={},
                             docs=[], m_total=5, cfg=knobs())
        six = out["checks"]["6_stability"]
        self.assertEqual((six["n_accepted"], six["n_round_measured"],
                          six["n_not_round_measured"]), (2, 1, 1))
        self.assertTrue(six["pass"], "an exempt item must not be read as a zero")
        self.assertNotIn("genres[]merge_candidates",
                         out["checks"]["4_agreement"]["mean_stability_by_leaf"],
                         "a leaf with no round-measured item has no agreement score to report")

    # -- check 3's instance-set overlap -----------------------------------------------

    @staticmethod
    def _ent_leaves(*types):
        return {"entity_types": {"entries": [
            {"value": v, "accepted": True, "stability": 1.0, "n_held_out_docs": 1,
             "attested": list(surfaces)} for v, surfaces in types]}}

    def _instance_pairs(self, *types):
        out = CK.five_checks(leaves=self._ent_leaves(*types), grouping={"source": "induced"},
                             groups={}, docs=[], m_total=5, cfg=knobs())
        return out["checks"]["3_collision"]["instance_set_collisions"]

    def test_one_shared_surface_out_of_two_is_listed(self):
        """Two 2-sets sharing one surface (Jaccard 0.333) are listed.

        For types with two surfaces each, a cutoff of `j >= 0.5` fires only on total identity.
        The pair is listed, and its weakness is reported as numbers.
        """
        pairs = self._instance_pairs(("active_ingredient", ["nivolumab", "dutasteride"]),
                                     ("biologic", ["nivolumab", "pembrolizumab"]))
        self.assertEqual(len(pairs), 1, "one shared surface must reach the operator")
        got = pairs[0]
        self.assertEqual((got["a"], got["b"]), ("active_ingredient", "biologic"))
        self.assertEqual(got["shared"], ["nivolumab"])
        self.assertEqual((got["n_shared"], got["n_surfaces_a"], got["n_surfaces_b"]), (1, 2, 2))
        self.assertLess(got["jaccard"], 0.5,
                        "one shared surface of two is below a 0.5 cutoff")

    def test_no_shared_surface_is_still_not_a_pair(self):
        """Without a cutoff, the check still does not list every pair."""
        self.assertEqual(self._instance_pairs(("sponsor", ["Aster Bank", "Volker Trading AG"]),
                                              ("drug", ["OPDIVO", "Jalyn"])), [])

    def test_the_stronger_overlap_is_ranked_first(self):
        """The order tells the operator which pair to read first."""
        pairs = self._instance_pairs(("cancer", ["melanoma", "NSCLC"]),
                                     ("disease", ["melanoma", "NSCLC"]),
                                     ("indication", ["melanoma", "plaque psoriasis"]))
        self.assertEqual([(p["a"], p["b"], p["n_shared"]) for p in pairs],
                         [("cancer", "disease", 2), ("cancer", "indication", 1),
                          ("disease", "indication", 1)])
        self.assertEqual(pairs[0]["jaccard"], 1.0)

    def test_a_wide_answer_is_not_truncated_before_the_comparison(self):
        """`attested` is stored at the scan width, so a wide pair is not cut into a miss."""
        rows = CK.verify_entity_types(
            entries=[{"value": "t", "instances": [f"inst{i}" for i in range(14)]}],
            windows={"d1": " ".join(f"inst{i}" for i in range(14))},
            sampled=set(), cfg=knobs())
        self.assertEqual(rows[0]["n_attested"], 14)
        self.assertEqual(len(rows[0]["attested"]), 14,
                         "a 10-wide store would drop 4 surfaces the comparison needs")

    def test_the_merge_leaf_stays_out_of_the_profile_and_the_probe_is_not_wasted(self):
        """It proposes a change to the genre set, so there is no profile path to write it to."""
        self.assertNotIn("genres[]merge_candidates", S3.PROFILE_KEYS)
        self.assertEqual(self.llm.unrouted, [])
        self.assertEqual(self.content["llm"]["failed"], 0)

    # -- stage 2 ------------------------------------------------------------------------
    def test_stage_2_asks_the_merge_question_first_because_the_rest_are_keyed_by_name(self):
        qids = [q["id"] for q in self.questions]
        self.assertEqual(qids[0], "merge_types:genres",
                         "an `authority:<genre>` question asked before the merge would be keyed "
                         "to a name the merge may remove")
        q = self.questions[0]
        self.assertEqual(q["kind"], "pairs", "the same shape as the two type merges")
        self.assertEqual(q["options"], [])
        self.assertEqual(q["default"], [], "nothing is merged unless the operator says so")
        self.assertIsNone(q["recommendation"], "two signals, and neither is a view")
        self.assertEqual(sorted(q["evidence"]["names"]), sorted([BOL, INV]))
        self.assertIn("does NOT bring back the cues", q["why"])

    def test_what_the_probe_measured_rides_into_the_pair_instead_of_gating_it(self):
        """No measurement is lost and none is a gate.

        The probe's reason, its stated doubt, its stability and whether Stage 1 shortlisted it are
        on the pair row as ranking signals. A pair no probe proposed is still listed. """
        ev = self.questions[0]["evidence"]
        self.assertEqual(len(ev["pairs_worth_a_look"]), 1)
        row = ev["pairs_worth_a_look"][0]
        self.assertEqual(sorted(row["pair"]), sorted([BOL, INV]))
        self.assertEqual(row["signals"], ["probe_called_them_one_class"],
                         "the corpus half is silent on this fixture, so the pair stands on the "
                         "model signal alone")
        self.assertEqual(row["the_probe_said"], "both record one consignment for one payer")
        self.assertIn("signed by the master", row["the_probe_kept_this_doubt"])
        self.assertEqual(row["probe_stability"], 1.0)
        self.assertTrue(row["shortlisted_by_stage_1"])
        self.assertIn("probe_called_them_one_class", ev["signals_mean"])
        # The support behind each name reaches the brief too, as for the type questions.
        self.assertEqual(set(ev["names"][BOL]), {"n_docs", "n_verified_cues"})

    # -- stage 3, RULE 7 ---------------------------------------------------------------
    @staticmethod
    def _profile(*names):
        return {"name": None, "entity_types": ["vessel"], "note_types": [], "resolvers": [],
                "guard_token_pairs": [],
                "genres": [{"name": n, "cues": [f"{n} cue"], "filename_tokens": [n[:3]],
                            "formats": ["txt"], "authority": "medium"} for n in names],
                "date_rules": {"path_patterns": [], "filename_patterns": [],
                               "content_patterns": [], "venues": []}}

    @staticmethod
    def _rulings(pairs, *, declined=False):
        """One `merge_types:genres` ruling holding a list of `<keep>|<drop>` pairs."""
        return {"content": {"rulings": {
            "merge_types:genres": {"leaf": "genres[]merge_candidates", "group": "",
                                   "value": [list(p) for p in pairs], "source": "operator",
                                   "declined": declined, "rationale": ""}}}}

    def _reconcile(self, profile, rulings, prov=None):
        return S3.reconcile(profile, measurables={"content": {"leaves": {}}},
                            rulings_art=rulings, provenance=prov if prov is not None else {})

    def test_three_names_ruled_pairwise_become_one_genre(self):
        """Union-find: `a|b` and `b|c` are two pairs with one class between them.

        Applied pair by pair, the second would name a genre the first had already removed.
        """
        profile = self._profile("approval_letter", "supplement_approval_letter",
                                "drug_approval_letter")
        rulings = self._rulings([["approval_letter", "supplement_approval_letter"],
                                 ["approval_letter", "drug_approval_letter"]])
        prov = {f"genres[{n}].cues": {"source": "measured"}
                for n in ("approval_letter", "supplement_approval_letter",
                          "drug_approval_letter")}
        rec = self._reconcile(profile, rulings, prov)
        self.assertEqual(rec["refusals"], [])
        self.assertEqual([g["name"] for g in profile["genres"]], ["approval_letter"])
        survivor = profile["genres"][0]
        # Nothing measured is discarded: the survivor absorbs both other genres' signals.
        self.assertEqual(survivor["cues"], ["approval_letter cue", "drug_approval_letter cue",
                                            "supplement_approval_letter cue"])
        self.assertEqual(survivor["filename_tokens"], ["app", "dru", "sup"])
        self.assertEqual(survivor["formats"], ["txt"])
        act = next(a for a in rec["actions"] if a["rule"] == "genres_merged_by_ruling")
        self.assertEqual(act["survivor"], "approval_letter")
        self.assertEqual(act["merged_away"], ["drug_approval_letter",
                                              "supplement_approval_letter"])
        self.assertIn("stay rejected", act["not_recovered"])
        # Provenance follows the genres: removed keys are gone, the survivor records the merge.
        self.assertNotIn("genres[supplement_approval_letter].cues", prov)
        self.assertEqual(prov["genres[approval_letter].cues"]["merged_from"],
                         ["drug_approval_letter", "supplement_approval_letter"])

    def test_the_middle_name_can_be_the_one_kept(self):
        """`b|a` then `b|c`: the keep side is read from the pair, not from the order written."""
        profile = self._profile("a_letter", "b_letter", "c_letter")
        rec = self._reconcile(profile, self._rulings([["b_letter", "a_letter"],
                                                     ["b_letter", "c_letter"]]))
        self.assertEqual(rec["refusals"], [])
        self.assertEqual([g["name"] for g in profile["genres"]], ["b_letter"])

    def test_an_empty_list_and_a_decline_both_leave_the_set_alone(self):
        profile = self._profile(BOL, INV)
        rec = self._reconcile(profile, self._rulings([]))
        self.assertEqual([g["name"] for g in profile["genres"]], [BOL, INV])
        self.assertEqual([a for a in rec["actions"] if a["rule"] == "genres_merged_by_ruling"],
                         [])
        profile2 = self._profile(BOL, INV)
        self._reconcile(profile2, self._rulings([[BOL, INV]], declined=True))
        self.assertEqual([g["name"] for g in profile2["genres"]], [BOL, INV],
                         "a decline is not a merge, whatever value the row carried")

    def test_a_family_with_two_survivors_named_is_refused_not_split(self):
        """Which name a merged class carries is the judgement the question asked for."""
        profile = self._profile("a_letter", "b_letter", "c_letter")
        rulings = self._rulings([["a_letter", "b_letter"], ["c_letter", "b_letter"]])
        rec = self._reconcile(profile, rulings)
        r = next(x for x in rec["refusals"] if x["rule"] == "merged_family_has_two_survivors")
        self.assertEqual(r["leaf"], "genres")
        self.assertEqual(r["names"], ["a_letter", "b_letter", "c_letter"])
        self.assertEqual(r["survivors_named"], ["a_letter", "c_letter"])
        self.assertIn("SAME name", r["resolve_by"])
        self.assertEqual(len(profile["genres"]), 3, "and nothing was merged")

    def test_a_ruling_naming_a_genre_the_profile_does_not_have_is_refused(self):
        """Only reachable from a hand-edited ruling, or one answered against another run."""
        profile = self._profile(BOL, INV)
        rec = self._reconcile(profile, self._rulings([[BOL, "air_waybill"]]))
        r = next(x for x in rec["refusals"]
                 if x["rule"] == "merge_names_something_the_profile_does_not_declare")
        self.assertEqual(r["leaf"], "genres")
        self.assertEqual(r["unknown"], ["air_waybill"])
        self.assertIn(BOL, r["resolve_by"])
        self.assertEqual(len(profile["genres"]), 2)

    def test_a_merge_runs_before_a_drop_so_the_drop_applies_to_what_survives(self):
        """RULE 7 is numbered last and runs first: the rules below it are keyed by genre name."""
        profile = self._profile(BOL, INV)
        rulings = self._rulings([[BOL, INV]])
        rulings["content"]["rulings"][f"authority:{BOL}"] = {
            "leaf": "genres[].authority", "group": BOL, "value": "drop", "source": "operator",
            "declined": False, "rationale": ""}
        rec = self._reconcile(profile, rulings)
        self.assertEqual(profile["genres"], [], "the merged survivor was then dropped")
        rules = [a["rule"] for a in rec["actions"]]
        self.assertLess(rules.index("genres_merged_by_ruling"),
                        rules.index("genre_dropped_sweeps_its_signals"))
        swept = next(a for a in rec["actions"]
                     if a["rule"] == "genre_dropped_sweeps_its_signals")
        self.assertEqual(swept["swept"]["cues"], 2, "including the cue it had absorbed")


class TestTypeMerges(unittest.TestCase):
    """RULE 7 on the two type leaves: the operator ruled that two names are one class.

    Pure: no engine, no corpus, no model. `TestStage2` covers the questions and
    `TestGenreMergeCandidates` the genre leaf; this covers what Stage 3 does with a type answer and
    what it refuses. Both classes exercise one shared mechanism.
    """

    @staticmethod
    def _profile(ents, notes=(), guards=()):
        return {"name": None, "entity_types": list(ents), "note_types": list(notes),
                "resolvers": [], "guard_token_pairs": [list(g) for g in guards], "genres": [],
                "date_rules": {"path_patterns": [], "filename_patterns": [],
                               "content_patterns": [], "venues": []}}

    @staticmethod
    def _rulings(*, entity_types=None, note_types=None, guard=None, declined=False):
        out = {}
        for leaf_id, pairs in (("entity_types", entity_types), ("note_types", note_types)):
            if pairs is None:
                continue
            out[f"merge_types:{leaf_id}"] = {
                "leaf": leaf_id, "group": "", "value": pairs, "source": "operator",
                "declined": declined, "rationale": ""}
        if guard is not None:
            out["guard_token_pairs"] = {"leaf": "guard_token_pairs", "group": "", "value": guard,
                                        "source": "operator", "declined": False, "rationale": ""}
        return {"content": {"rulings": out}}

    def _reconcile(self, profile, rulings, prov=None):
        return S3.reconcile(profile, measurables={"content": {"leaves": {}}},
                            rulings_art=rulings, provenance=prov if prov is not None else {})

    def test_three_names_ruled_pairwise_become_one_type(self):
        """`clinical trial` / `clinical study` / `study`: a chain that needs union-find.

        One ruling holds the whole list, so `a|b` and `b|c` arrive together and `study` is named in
        both. Applied pair by pair, the second would name a type the first had removed.
        """
        prov = {"entity_types": {"source": "measured", "per_item": {
            "clinical_trial": {"n_held_out_docs": 23}, "clinical_study": {"n_held_out_docs": 4},
            "study": {"n_held_out_docs": 11}}}}
        profile = self._profile(["sponsor", "clinical_trial", "clinical_study", "study"])
        rec = self._reconcile(profile, self._rulings(entity_types=[
            ["clinical_trial", "clinical_study"], ["clinical_trial", "study"]]), prov)
        self.assertEqual(rec["refusals"], [])
        self.assertEqual(profile["entity_types"], ["sponsor", "clinical_trial"])
        act = next(a for a in rec["actions"] if a["rule"] == "entity_types_merged_by_ruling")
        self.assertEqual(act["survivor"], "clinical_trial")
        self.assertEqual(act["merged_away"], ["clinical_study", "study"])
        # The measurements are recorded, not summed: Stage 1 stored per-instance doc counts and two
        # types can be attested in the same document.
        self.assertEqual(act["measurements_recorded_not_summed"],
                         {"clinical_study": {"n_held_out_docs": 4},
                          "study": {"n_held_out_docs": 11}})
        self.assertEqual(prov["entity_types"]["per_item"],
                         {"clinical_trial": {"n_held_out_docs": 23}})
        self.assertEqual(prov["entity_types"]["merged_from"],
                         {"clinical_trial": ["clinical_study", "study"]})

    def test_note_types_merge_by_the_same_rule_and_the_order_names_the_survivor(self):
        profile = self._profile(["drug"], ["safety_profile", "safety_information"])
        rec = self._reconcile(profile, self._rulings(
            note_types=[["safety_information", "safety_profile"]]))
        self.assertEqual(profile["note_types"], ["safety_information"])
        self.assertEqual(profile["entity_types"], ["drug"], "one answer, one leaf")
        self.assertEqual(next(a for a in rec["actions"]
                              if a["rule"] == "note_types_merged_by_ruling")["merged_away"],
                         ["safety_profile"])

    def test_an_empty_list_and_a_decline_both_merge_nothing(self):
        for ruling in (self._rulings(entity_types=[]),
                       self._rulings(entity_types=[["a", "b"]], declined=True)):
            profile = self._profile(["a", "b"])
            rec = self._reconcile(profile, ruling)
            self.assertEqual(profile["entity_types"], ["a", "b"])
            self.assertEqual([x for x in rec["actions"] if "merged_by_ruling" in x["rule"]], [])

    def test_a_family_with_two_names_to_keep_is_refused_not_guessed(self):
        profile = self._profile(["a", "b", "c"])
        rec = self._reconcile(profile, self._rulings(entity_types=[["a", "b"], ["c", "b"]]))
        r = next(x for x in rec["refusals"]
                 if x["rule"] == "merged_family_has_two_survivors")
        self.assertEqual(r["leaf"], "entity_types")
        self.assertEqual(r["names"], ["a", "b", "c"])
        self.assertEqual(r["survivors_named"], ["a", "c"])
        self.assertEqual(profile["entity_types"], ["a", "b", "c"], "and nothing was merged")

    def test_a_pair_naming_a_type_the_profile_does_not_declare_is_refused(self):
        profile = self._profile(["vessel", "counterparty"])
        rec = self._reconcile(profile, self._rulings(
            entity_types=[["vessel", "air_waybill"]]))
        r = next(x for x in rec["refusals"]
                 if x["rule"] == "merge_names_something_the_profile_does_not_declare")
        self.assertEqual(r["unknown"], ["air_waybill"])
        self.assertIn("vessel", r["resolve_by"])
        self.assertEqual(profile["entity_types"], ["vessel", "counterparty"])

    def test_merging_a_pair_the_operator_ratified_as_a_guard_is_refused(self):
        """Two contradicting answers in the same rulings file are refused.

        `guard_token_pairs` ratified "these two words never mean the same entity"; this answer says
        they are one class. Stage 3 has no discretion to pick which one stands.
        """
        profile = self._profile(["shipper", "consignee"], guards=[["shipper", "consignee"]])
        rec = self._reconcile(profile, self._rulings(
            entity_types=[["shipper", "consignee"]], guard=[["shipper", "consignee"]]))
        r = next(x for x in rec["refusals"]
                 if x["rule"] == "merge_contradicts_a_ratified_guard_pair")
        self.assertEqual(r["pair"], ["consignee", "shipper"])
        self.assertEqual(profile["entity_types"], ["shipper", "consignee"])

    def test_the_merge_runs_before_the_rule_keyed_by_the_declared_types(self):
        """RULE 7 is numbered last and runs first: RULE 2 is keyed by `entity_types`, and a resolver
        bound to a removed type must be caught."""
        profile = self._profile(["clinical_trial", "clinical_study"])
        profile["resolvers"] = [{"entity_type": "clinical_study", "strategy": "alias",
                                 "vocabulary": None}]
        rec = self._reconcile(profile, self._rulings(
            entity_types=[["clinical_trial", "clinical_study"]]))
        rules = [a["rule"] for a in rec["actions"]]
        self.assertIn("entity_types_merged_by_ruling", rules)
        self.assertTrue([x for x in rec["refusals"] + rec["actions"]
                         if "clinical_study" in str(x) and "resolver" in x["rule"]],
                        f"the orphaned binding was not caught: {rules}")


@needs_ekg
class TestReviewableCuesArePutToTheOperator(unittest.TestCase):
    """`genres[].cues`, the `review` verdict: asked by Stage 2, applied by RULE 9.

    A cue that cleared support and FDR and was held back only by the leak scan is marked
    `reviewable`, and Stage 2 asks the human about it. These tests check that:

      * the question is built from measured rows only, so a cue cannot be invented at Stage 2;
      * every parked row reaches the brief with where it leaks and whether that genre was
        underpowered, because `worst_leak_rate_lcb` alone cannot tell one leak from six;
      * RULE 9 runs before RULE 7, because the operator answered with a pre-merge genre name.
    """

    GENRES = ["approval_letter", "invoice", "trial_record", "trial_registration"]

    #: Shaped like `checks.verify_cue_like`'s rows. Four parked rows over three genres, three
    #: admitted rows, and two rows that must not be offered: one rejected outright and one parked
    #: for a genre this run did not group by.
    @staticmethod
    def _leak(**by_genre) -> dict:
        return {g: {"n": n, "rate": rate, "rate_lcb": lcb, "underpowered": up}
                for g, (n, rate, lcb, up) in by_genre.items()}

    @classmethod
    def _row(cls, genre, cue, *, accepted=False, reviewable=True, lift=10.0, lcb=0.02,
             leaks=None, own=9, other=4):
        return {"group": genre, "value": cue, "accepted": accepted, "reviewable": reviewable,
                "own_docs": own, "own_rate": 0.4, "other_docs": other, "other_rate": 0.04,
                "lift": lift, "q": 1e-6, "stability": 0.6, "worst_leak_rate_lcb": lcb,
                "leak_rule": {"reject_leak_rate": 0.05, "min_leak_support": 30},
                "leak_by_genre": leaks or {},
                "verdict": {"outcome": "review" if reviewable and not accepted else "admit",
                            "reviewable": reviewable,
                            "reason": ("concentration is real and there is a sub-threshold leak; "
                                       "a human decides whether the leak matters")}}

    @classmethod
    def setUpClass(cls):
        r, leak = cls._row, cls._leak
        cls.LEAVES = {"genres[].cues": {
            "outcome": "measured", "n_tested": 9, "n_accepted": 3,
            "entries": [
                # The starved genre, one narrow leak, the highest lift: first in the ranking.
                r("invoice", "marketing status", lift=27.0, lcb=0.010,
                  leaks=leak(trial_record=(2, 0.05, 0.010, False),
                             approval_letter=(0, 0.0, 0.0, False))),
                # The same phrase parked for a second genre.
                r("trial_registration", "marketing status", lift=16.0, lcb=0.020,
                  leaks=leak(trial_record=(3, 0.06, 0.020, False))),
                r("trial_record", "secondary objectives", lift=22.0, lcb=0.018,
                  leaks=leak(trial_registration=(2, 0.05, 0.018, False))),
                # Two leaks, and the worst is a small genre exempted from rejection.
                r("approval_letter", "approval letter", lift=5.9, lcb=0.036,
                  leaks=leak(invoice=(18, 1.0, 0.824, True),
                             trial_record=(4, 0.09, 0.036, False))),
                # Rejected outright: not parked, so not offered.
                r("invoice", "please remit", reviewable=False, lcb=0.9,
                  leaks=leak(trial_record=(40, 0.8, 0.66, False))),
                # Parked for a name this run did not group by.
                r("air_waybill", "master air waybill"),
                r("approval_letter", "dear applicant", accepted=True),
                r("approval_letter", "we have completed our review", accepted=True),
                r("trial_record", "protocol synopsis", accepted=True),
            ]}}
        cls.questions = cls._build(cls.LEAVES)
        cls.q = next(q for q in cls.questions if q["id"] == "admit_reviewable_cues")

    @staticmethod
    def _build(leaves):
        from ekg.adapt.ports.profile import (engine_default_role_priority, engine_vocabularies)
        return S2.build_questions({"genres": TestReviewableCuesArePutToTheOperator.GENRES,
                                   "leaves": leaves},
                                  vocab=engine_vocabularies(),
                                  default_role_priority=engine_default_role_priority())

    # -- stage 2 ------------------------------------------------------------------------
    def test_the_question_is_the_same_shape_as_the_merges_and_offers_only_measured_rows(self):
        self.assertEqual(self.q["kind"], "pairs", "a list of `<genre>|<phrase>` pairs")
        self.assertEqual(self.q["options"], [])
        self.assertEqual(self.q["default"], [], "nothing is admitted unless the operator says so")
        self.assertIsNone(self.q["recommendation"], "the arithmetic is in the row; the cost is not")
        self.assertEqual(self.q["leaf"], "genres[].cues")
        self.assertEqual(self.q["group"], "")
        offered = [tuple(r["pair"]) for r in self.q["evidence"]["cues_worth_a_look"]]
        self.assertEqual(len(offered), 4, "the four parked rows, and nothing else")
        self.assertNotIn(("invoice", "please remit"), offered,
                         "a cue REJECTED outright is not a cue a human may wave through")
        self.assertNotIn(("air_waybill", "master air waybill"), offered,
                         "a row keyed to a genre this run did not declare cannot be applied")
        self.assertNotIn(("approval_letter", "dear applicant"), offered,
                         "an already-admitted cue is not a question")

    def test_the_ranking_puts_the_genre_with_no_cues_and_the_narrowest_leak_first(self):
        """Fewest already-verified cues first, disclosed as `ranked_by`; a reading order only.

        A cue admitted for a genre that has none can change every document it holds.
        """
        self.assertEqual([r["pair"] for r in self.q["evidence"]["cues_worth_a_look"]],
                         [["invoice", "marketing status"],
                          ["trial_registration", "marketing status"],
                          ["trial_record", "secondary objectives"],
                          ["approval_letter", "approval letter"]])
        self.assertIn("fewest already-verified cues first", self.q["evidence"]["ranked_by"])
        # Every genre's count is shown, including zeros; an absent genre would read as one with
        # cues.
        self.assertEqual(self.q["evidence"]["cues_this_genre_already_has"],
                         {"approval_letter": 2, "invoice": 0, "trial_record": 1,
                          "trial_registration": 0})

    def test_where_it_leaks_reaches_the_brief_with_the_underpowered_flag_intact(self):
        """Each parked row reports how many genres it leaks into, so one leak is distinguishable
        from six."""
        rows = {tuple(r["pair"]): r for r in self.q["evidence"]["cues_worth_a_look"]}
        narrow = rows[("invoice", "marketing status")]
        self.assertEqual(narrow["n_other_genres_it_leaks_into"], 1,
                         "a genre it occurs in ZERO documents of is not a genre it leaks into")
        self.assertEqual(narrow["n_other_genres"], 3)
        self.assertEqual(list(narrow["leaks_into"]), ["trial_record"])
        wide = rows[("approval_letter", "approval letter")]
        self.assertEqual(wide["n_other_genres_it_leaks_into"], 2)
        self.assertEqual(wide["leaks_into"]["invoice"],
                         {"rate": 1.0, "rate_lcb": 0.824, "n_docs": 18, "underpowered": True},
                         "a 100% leak into a small genre is EXEMPT from rejection, not clean, and "
                         "collapsing it into `worst_leak_rate_lcb` hides the whole risk")
        self.assertEqual(wide["worst_leak_rate_lcb"], 0.036,
                         "which is the number the rule compared, and it is not the worst rate")
        self.assertIn("underpowered", self.q["evidence"]["what_the_numbers_mean"]["leaks_into"])
        self.assertEqual(self.q["evidence"]["the_rule_that_parked_them"]["reject_leak_rate"], 0.05)
        self.assertEqual(self.q["evidence"]["the_rule_that_parked_them"]["min_leak_support"], 30)
        self.assertEqual((self.q["evidence"]["n_phrases_measured"],
                          self.q["evidence"]["n_phrases_already_admitted"]), (9, 3))
        self.assertIn("merge_types:genres",
                      self.q["evidence"]["read_this_next_to_the_merge_question"])

    def test_a_phrase_parked_for_two_genres_is_named_as_such(self):
        ev = self.q["evidence"]
        self.assertEqual(ev["same_phrase_parked_for_more_than_one_genre"],
                         {"marketing status": ["invoice", "trial_registration"]})
        self.assertIn("not the two from each other", ev["and_that_matters_because"])

    def test_no_question_at_all_when_the_verifier_parked_nothing(self):
        """With no parked row there is no cue question, unlike the always-asked merges.

        An operator can name two redundant genres no measurement paired, so merges are asked blind.
        Admitting a cue rules on its measured numbers, so with no parked row there is nothing to
        rule on. """
        leaves = copy.deepcopy(self.LEAVES)
        leaves["genres[].cues"]["entries"] = [e for e in leaves["genres[].cues"]["entries"]
                                              if e["accepted"]]
        self.assertNotIn("admit_reviewable_cues",
                         [q["id"] for q in self._build(leaves)])
        self.assertIn("merge_types:genres", [q["id"] for q in self._build(leaves)],
                      "and the always-asked questions are still asked")

    def test_the_answer_template_row_carries_the_closed_set(self):
        row = S2._template_row(self.q)
        self.assertIsNone(row["value"])
        self.assertEqual(row["_default_if_declined"], [])
        self.assertEqual(row["_rows_the_verifier_parked"][0], ["invoice", "marketing status"])
        self.assertEqual(len(row["_rows_the_verifier_parked"]), 4)
        self.assertIn("CLOSED", row["_note"])
        self.assertIn("admit_reviewable_cues", " ".join(S2._TEMPLATE_HOW))

    def test_an_invented_pair_is_refused_while_the_answer_file_is_still_open(self):
        from ekg.adapt.ports.profile import engine_vocabularies
        vocab = engine_vocabularies()
        self.assertEqual(
            S2.validate_answer(self.q, [["Invoice", " Marketing Status "]], vocab=vocab),
            [["invoice", "marketing status"]], "cue rows are stored lower-case")
        self.assertEqual(S2.validate_answer(self.q, "invoice|marketing status", vocab=vocab),
                         [["invoice", "marketing status"]])
        for bad, why in ((["invoice", "please remit"], "a rejected row"),
                         (["trial_record", "marketing status"], "the right phrase, wrong genre"),
                         (["invoice", "kindly settle"], "a phrase nobody measured")):
            with self.assertRaises(S2.Stage2Error, msg=why) as caught:
                S2.validate_answer(self.q, [bad], vocab=vocab)
            self.assertIn("parked for review", str(caught.exception))

    # -- stage 3, RULE 9 ---------------------------------------------------------------
    @staticmethod
    def _profile(*names):
        return {"name": None, "entity_types": ["drug"], "note_types": [], "resolvers": [],
                "guard_token_pairs": [],
                "genres": [{"name": n, "cues": [f"{n} cue"], "filename_tokens": [n[:3]],
                            "formats": ["txt"], "authority": "medium"} for n in names],
                "date_rules": {"path_patterns": [], "filename_patterns": [],
                               "content_patterns": [], "venues": []}}

    def _reconcile(self, profile, rulings, prov=None):
        return S3.reconcile(profile, measurables={"content": {"leaves": self.LEAVES}},
                            rulings_art={"content": {"rulings": rulings}},
                            provenance=prov if prov is not None else {})

    @staticmethod
    def _ruling(pairs, *, declined=False):
        return {"admit_reviewable_cues": {"leaf": "genres[].cues", "group": "",
                                          "value": [list(p) for p in pairs],
                                          "source": "operator", "declined": declined,
                                          "rationale": ""}}

    def test_rule_9_admits_the_cue_and_records_what_the_leak_costs(self):
        profile = self._profile(*self.GENRES)
        prov = {}
        rec = self._reconcile(profile, self._ruling([["invoice", "marketing status"]]), prov)
        self.assertEqual(rec["refusals"], [])
        inv = next(g for g in profile["genres"] if g["name"] == "invoice")
        self.assertEqual(inv["cues"], ["invoice cue", "marketing status"])
        act = next(a for a in rec["actions"]
                   if a["rule"] == "reviewable_cues_admitted_by_ruling")
        self.assertEqual(act["genre"], "invoice")
        self.assertEqual(act["n_admitted"], 1)
        self.assertEqual(act["n_cues_now"], 2)
        self.assertEqual(act["admitted"][0]["leaks_into"], {"trial_record": 0.05},
                         "which genre pays for this admission is named in the artefact")
        self.assertIn("spends the margin", act["what_it_costs"])
        self.assertEqual(prov["genres[invoice].cues"]["admitted_by_ruling"],
                         ["marketing status"])

    def test_rule_9_runs_before_the_merge_so_a_pre_merge_name_still_lands(self):
        """RULE 9 runs before RULE 7, because the brief showed a pre-merge genre name.

        Applied after RULE 7, this answer would be refused as undeclared; applied first, the merge's
        union carries the cue over.
        """
        profile = self._profile(*self.GENRES)
        rulings = self._ruling([["trial_registration", "marketing status"]])
        rulings["merge_types:genres"] = {
            "leaf": "genres[]merge_candidates", "group": "",
            "value": [["trial_record", "trial_registration"]], "source": "operator",
            "declined": False, "rationale": ""}
        prov = {"genres[trial_registration].cues": {"source": "measured"}}
        rec = self._reconcile(profile, rulings, prov)
        self.assertEqual(rec["refusals"], [])
        rules = [a["rule"] for a in rec["actions"]]
        self.assertLess(rules.index("reviewable_cues_admitted_by_ruling"),
                        rules.index("genres_merged_by_ruling"))
        self.assertNotIn("trial_registration", [g["name"] for g in profile["genres"]])
        keep = next(g for g in profile["genres"] if g["name"] == "trial_record")
        self.assertIn("marketing status", keep["cues"],
                      "the admitted cue rode onto the survivor with everything else measured")
        self.assertNotIn("genres[trial_registration].cues", prov)
        self.assertEqual(prov["genres[trial_record].cues"]["merged_from"], ["trial_registration"])

    def test_a_pair_the_run_did_not_park_is_refused_by_stage_3_too(self):
        """Reachable only from a hand-edited rulings file."""
        profile = self._profile(*self.GENRES)
        rec = self._reconcile(profile, self._ruling([["invoice", "please remit"],
                                                    ["air_waybill", "master air waybill"]]))
        bad = [x for x in rec["refusals"] if x["rule"] == "admitted_cue_was_not_offered"]
        self.assertEqual(len(bad), 2)
        self.assertEqual(bad[0]["pair"], ["invoice", "please remit"])
        self.assertIn("parked for review", bad[0]["why"])
        inv = next(g for g in profile["genres"] if g["name"] == "invoice")
        self.assertEqual(inv["cues"], ["invoice cue"], "and nothing was admitted")

    def test_a_decline_admits_nothing_and_is_not_recorded_as_an_empty_leaf(self):
        """A declined cue question admits nothing and the leaf is not recorded as `skipped`.

        The test keys off the measurement, not the question id: a leaf that accepted something was
        not emptied by a decline. """
        profile = self._profile(*self.GENRES)
        rulings = self._ruling([["invoice", "marketing status"]], declined=True)
        rulings["role_priority"] = {"leaf": "date_rules.role_priority", "group": "", "value": [],
                                    "source": "engine_default", "declined": True, "rationale": ""}
        rec = self._reconcile(profile, rulings)
        inv = next(g for g in profile["genres"] if g["name"] == "invoice")
        self.assertEqual(inv["cues"], ["invoice cue"], "a decline is not an admission")
        self.assertNotIn("genres[].cues", rec["empties"])
        standing = next(a for a in rec["actions"]
                        if a["rule"] == "declines_that_left_the_measurement_standing")
        self.assertEqual([q["question"] for q in standing["questions"]],
                         ["admit_reviewable_cues"])
        self.assertEqual(standing["questions"][0]["n_accepted_and_kept"], 3)
        self.assertIn("no engine default was substituted", standing["why"])
        # A declined question whose leaf really is empty is still recorded as skipped.
        self.assertEqual(rec["empties"]["date_rules.role_priority"]["outcome"], "skipped")


# ==================================================== stage 3: the extraction prompts

class TestExtractPrompts(unittest.TestCase):
    """The extraction-prompt leaf. Pure: no engine, no corpus, no model.

    These check the four things that make a generated prompt worse than the `_generic.md` it
    replaces: an identifier the profile does not declare (discarded by `extract/base.py`), a
    restatement of the contract `_EXTRACT_SYSTEM` already sets, no note type at all, and a length
    outside the format's range.
    """

    FIELDS = {
        "value": "This is a bill of lading issued by the carrier. It is the contract of "
                 "carriage and the receipt for the goods, so it is authoritative about what "
                 "was loaded and on whose account.",
        "note_rule": "Write one note per consignment leg: the goods and their count, the "
                     "shipper and consignee, the vessel and voyage, and the freight terms.",
        "tag": "Tag the vessel and the counterparty wherever either is named.",
        "convention": "A bill of lading carries an issue date and a shipped-on-board date, "
                      "and the cargo moved on the second.",
    }
    KEPT = [{"note_type": "delivery_term", "when": "the note turns on when delivery is due."}]
    VOCAB = ["vessel", "counterparty", "delivery_term", "payment_term", BOL]

    def assembled(self, **over):
        fields = {**self.FIELDS, **over}
        return S3.assemble_extract_prompt(BOL, fields, kept_note_types=self.KEPT)

    def test_the_when_clause_does_not_repeat_the_word_the_joiner_supplies(self):
        """A leading "Use when" is stripped, because the joiner already supplies the "when"."""
        kept = [{"note_type": "delivery_term", "when": "Use when the note turns on delivery."},
                {"note_type": "payment_term", "when": "The note states the freight terms."}]
        flat = " ".join(S3.assemble_extract_prompt(BOL, self.FIELDS,
                                                  kept_note_types=kept).split())
        self.assertIn("`delivery_term` when the note turns on delivery", flat)
        self.assertIn("`payment_term` when the note states the freight terms", flat)
        self.assertNotIn("when Use when", flat)
        self.assertNotIn("when The note", flat)

    def test_a_when_clause_that_starts_with_a_name_keeps_its_case(self):
        """Lower-casing applies to a sentence opening, not to an acronym or an identifier."""
        self.assertEqual(S3._when_clause("Apply where an ANDA is referenced."),
                         "an ANDA is referenced")
        self.assertEqual(S3._when_clause("ANDA numbers appear in the header"),
                         "ANDA numbers appear in the header")
        self.assertEqual(S3._when_clause("dose_modification_rule applies to a toxicity"),
                         "dose_modification_rule applies to a toxicity")
        self.assertEqual(S3._when_clause(None), "")

    def test_the_note_type_paragraph_is_the_one_thing_we_write_ourselves(self):
        """The prompt is the only channel: `note_types` is injected into no prompt."""
        text = self.assembled()
        flat = " ".join(text.split())   # the file is wrapped at 78 like the engine's own
        self.assertIn("`delivery_term`", flat)
        self.assertIn("copied exactly", flat)
        # The fallback the engine performs, stated in the prompt.
        self.assertIn("leave the label off", flat)
        self.assertEqual([], S3.check_extract_prompt(text, vocabulary=self.VOCAB,
                                                     n_note_types=1))

    def test_it_does_not_restate_what_the_system_prompt_already_owns(self):
        """`_EXTRACT_SYSTEM` says a genre prompt may add its own convention but never restate the
        contract, so the fixed part is only the note-type sentence."""
        low = self.assembled().lower()
        for banned in ("json", "entity_refs", "allowed entity types", "allowed date roles"):
            self.assertNotIn(banned, low)
        # The trailing `when` clause loses its full stop, so the clause list reads as one.
        self.assertNotIn("due..", self.assembled())

    def test_an_undeclared_identifier_is_a_refusal_with_the_engine_citation(self):
        text = self.assembled() + "\nAlso label it `safety_finding` where relevant.\n"
        problems = S3.check_extract_prompt(text, vocabulary=self.VOCAB, n_note_types=1)
        self.assertEqual(len(problems), 1)
        self.assertIn("safety_finding", problems[0])
        self.assertIn("relabels", problems[0])

    def test_a_prompt_that_names_no_note_type_is_not_refused(self):
        """The extractor lists the profile's note types in every call (`llm_extractor.py`), so a
        prompt that names none still reaches them."""
        text = S3.assemble_extract_prompt(BOL, self.FIELDS, kept_note_types=[])
        problems = S3.check_extract_prompt(text, vocabulary=self.VOCAB, n_note_types=0)
        self.assertFalse(any("note type" in p for p in problems))

    def test_the_floor_refuses_and_length_in_the_other_direction_is_only_reported(self):
        """Only the floor refuses; a long prompt is reported and kept.

        The floor is `_generic.md`: below it the file adds nothing the engine already has. Refusing
        on length would discard a usable prompt. Both thresholds live with the ask, which states
        them. """
        thin = S3.assemble_extract_prompt(BOL, {"value": "A bill of lading."},
                                          kept_note_types=[])
        self.assertTrue(any("430" in p for p in S3.check_extract_prompt(
            thin, vocabulary=self.VOCAB, n_note_types=1)))
        self.assertIsNone(S3.length_report(thin))
        # 3,089 is within the ask's range: no problem and nothing to report.
        self.assertEqual([], S3.check_extract_prompt("x" * 3089, vocabulary=self.VOCAB,
                                                     n_note_types=1))
        self.assertIsNone(S3.length_report("x" * 3089))
        # Past the budget: reported, not refused.
        for over in (3246, 4430, len(self.assembled(note_rule="detail " * 800))):
            text = "x" * over
            self.assertEqual([], S3.check_extract_prompt(text, vocabulary=self.VOCAB,
                                                         n_note_types=1), over)
            self.assertIn(str(over), S3.length_report(text) or "")
            self.assertIn("KEPT", S3.length_report(text))
        # The thresholds are the ask's own, not a second copy.
        self.assertEqual(S3.BUDGET_PROMPT_CHARS, PR.EXTRACT_PROMPT_BUDGET_CHARS)
        self.assertEqual(S3.HOUSE_STYLE_CHARS, PR.EXTRACT_PROMPT_TARGET_CHARS)
        self.assertGreater(S3.BUDGET_PROMPT_CHARS, S3.HOUSE_STYLE_CHARS)
        # The ask states them, so reporting against them is fair.
        self.assertIn(str(PR.EXTRACT_PROMPT_BUDGET_CHARS), PR.EXTRACT_PROMPT.task)
        self.assertIn(str(PR.EXTRACT_PROMPT_TARGET_CHARS), PR.EXTRACT_PROMPT.task)
        # House style is a yardstick, neither a bound that refuses nor one that reports.
        at_house_style = "x" * (S3.HOUSE_STYLE_CHARS + 900)
        self.assertEqual([], S3.check_extract_prompt(at_house_style, vocabulary=self.VOCAB,
                                                     n_note_types=2))
        self.assertIsNone(S3.length_report(at_house_style))

    def test_generic_names_the_profiles_note_types_and_exists_by_necessity(self):
        """`load_prompt` reads the fallback unconditionally, so a missing file raises."""
        text = S3.generic_extract_prompt({"note_types": ["delivery_term", "payment_term"]})
        self.assertIn("`delivery_term`", text)
        self.assertIn("`payment_term`", text)
        self.assertEqual([], S3.check_extract_prompt(text, vocabulary=self.VOCAB,
                                                     n_note_types=2))
        # It is still a valid file for a profile that declares none.
        self.assertTrue(S3.generic_extract_prompt({"note_types": []}).strip())

    def test_the_payload_is_artefact_derived_and_carries_the_verified_cue_rates(self):
        """Stage 3 opens no document; the cue phrases are the corpus's own words about the genre."""
        measurables = {"content": {
            "grouping": {"clusters": [{"genre": BOL, "label_surface": "bill of lading",
                                       "variants": ["bill of lading", "bills of lading"],
                                       "n_docs": 5}]},
            "leaves": {"genres[].cues": {"entries": [
                {"accepted": True, "group": BOL, "value": "shipped on board",
                 "own_rate": 0.96, "other_rate": 0.02},
                {"accepted": False, "group": BOL, "value": "rejected cue",
                 "own_rate": 0.1, "other_rate": 0.1}]}}}}
        payload = S3.genre_briefing_payload(
            {"name": BOL, "authority": "high", "formats": ["txt"],
             "cues": ["shipped on board"]},
            measurables=measurables, entity_types=["vessel"], note_types=["delivery_term"])
        self.assertIn('"shipped on board"  96% of this kind, 2% of the rest', payload)
        self.assertIn('also called: "bills of lading"', payload)
        self.assertIn("trust a reviewer assigned this kind of document: high", payload)
        self.assertNotIn("rejected cue", payload)

    def test_a_genre_whose_prompt_fails_gets_no_file_and_stage_3_does_not_stop(self):
        """The engine's own fallback is the failure policy: no file means `_generic.md`."""
        class _Bad:
            origin = "bad"

            def complete(self, call):
                return LLMResult(text=json.dumps({"items": [{
                    "value": "Return a JSON object of notes.",
                    "note_types": [{"note_type": "invented_type", "when": "always"}]}]}),
                    model="scripted")

        profile = {"name": "freight_documents", "entity_types": ["vessel"],
                   "note_types": ["delivery_term"],
                   "genres": [{"name": BOL, "authority": "high", "formats": [], "cues": []}]}
        got = S3.synthesize_extract_prompts(_Bad(), profile,
                                           measurables={"content": {}})
        row = got["by_genre"][BOL]
        self.assertFalse(row["written"])
        self.assertEqual(got["n_written"], 0)
        self.assertEqual(got["n_refused"], 1)
        self.assertEqual(row["note_types"], [])
        self.assertEqual(row["note_types_rejected"][0]["note_type"], "invented_type")
        self.assertTrue(any("restates the output contract" in w for w in row["why"]))
        # The refused text is kept in the report, because it is the one text not in the profile.
        self.assertIn("rejected_text", row)
        self.assertNotIn("extract_prompt", profile["genres"][0])
        # The fallback is computed regardless, so a run where every call failed still hands over
        # something that names this profile's note types.
        self.assertTrue(profile["extract_prompt_generic"].strip())
        self.assertEqual(got["generic_chars"], len(profile["extract_prompt_generic"]))

    def test_a_long_prompt_goes_into_the_profile_and_is_reported_not_refused(self):
        """A prompt over the length budget is a note, not a lost genre."""
        class _Verbose:
            origin = "verbose"

            def complete(self, call):
                return LLMResult(text=json.dumps({"items": [{
                    "value": "A bill of lading issued by the carrier. " + "It restates. " * 300,
                    "note_rule": "One note per consignment leg.",
                    "tag": "Tag the vessel.",
                    "note_types": [{"note_type": "delivery_term", "when": "freight terms"}]}]}),
                    model="scripted")

        profile = {"name": "freight_documents", "entity_types": ["vessel"],
                   "note_types": ["delivery_term"],
                   "genres": [{"name": BOL, "authority": "high", "formats": [], "cues": []}]}
        got = S3.synthesize_extract_prompts(_Verbose(), profile, measurables={"content": {}})
        row = got["by_genre"][BOL]
        self.assertTrue(row["written"])
        self.assertEqual(got["n_refused"], 0)
        self.assertEqual(got["n_long"], 1)
        self.assertTrue(row["runs_long"])
        self.assertIn("KEPT", row["length_note"])
        self.assertGreater(row["chars"], S3.BUDGET_PROMPT_CHARS)
        # It is in the profile.
        self.assertEqual(row["chars"], len(profile["genres"][0]["extract_prompt"]))
        self.assertNotIn("rejected_text", row)

    def test_schema_shaped_tokens_in_a_generated_prompt_are_reported_not_refused(self):
        """The engine's layering guard, run over the text this stage generates.

        Engine tests apply the same token list to genre cues, declared type names and the
        hand-written extract prompts. A generated prompt is likely to pick up a source's field
        labels, because the model is shown per-genre summaries drawn from real documents;
        `_shipping_module` imitates one.

        Reported, like length: refusing would drop the genre to a fallback that names no genre.
        `check_extract_prompt` still refuses the two harmful cases. The identifier check does not
        catch this: `_IDENT` opens with `\\b`, so in `_shipping_module` there is no word boundary
        before `s`. """
        class _Leaky:
            origin = "leaky"

            def complete(self, call):
                return LLMResult(text=json.dumps({"items": [{
                    "value": ("A bill of lading issued by the carrier. Read the "
                              "`_shipping_module` block and write down what it asserts about the "
                              "structure of the consignment. " + "Prose about cargo. " * 20),
                    "note_rule": "One note per consignment leg.",
                    "tag": "Tag the vessel.",
                    "note_types": [{"note_type": "delivery_term", "when": "freight terms"}]}]}),
                    model="scripted")

        profile = {"name": "freight_documents", "entity_types": ["vessel"],
                   "note_types": ["delivery_term"],
                   "genres": [{"name": BOL, "authority": "high", "formats": [], "cues": []}]}
        got = S3.synthesize_extract_prompts(_Leaky(), profile, measurables={"content": {}})
        row = got["by_genre"][BOL]
        self.assertTrue(row["written"], "a schema-shaped token is not a refusal")
        self.assertEqual(got["n_schema_shaped"], 1)
        self.assertTrue(row["schema_shaped"])
        self.assertIn("_module", row["schema_note"])
        self.assertIn("KEPT", row["schema_note"])
        # The known false positive is named in the note itself, because "structure" is here too.
        self.assertIn("struct", row["schema_note"])
        self.assertIn(row["schema_note"].count("'structure'"), (1, 2))
        # The prompt is in the profile.
        self.assertEqual(row["chars"], len(profile["genres"][0]["extract_prompt"]))

    def test_a_clean_prompt_carries_neither_report(self):
        """Control: both reports are `None` on plain prose."""
        text = ("A bill of lading issued by the carrier. " * 12) + "\n"
        self.assertIsNone(S3.length_report(text))
        self.assertIsNone(S3.schema_shaped_report(text))


class TestGenreSetReview(unittest.TestCase):
    """One review call over the finished genre set, which changes nothing in the profile.

    Pure: no engine, no corpus. Nothing depends on the review's output, so these check that a
    finding is filed and readable and that the profile is byte-identical afterwards.
    """

    PROFILE = {
        "name": "freight_documents", "entity_types": ["vessel"], "note_types": ["delivery_term"],
        "genres": [
            {"name": BOL, "authority": "high", "formats": ["txt"], "cues": ["shipped on board"],
             "filename_tokens": ["bol"],
             "extract_prompt": "This is a bill of lading issued by the carrier.\n\nTag the "
                               "vessel wherever it is named."},
            {"name": "po form", "authority": "medium", "formats": ["txt"], "cues": [],
             "filename_tokens": ["po"]},
        ],
    }

    class _Reviewer:
        origin = "scripted"

        def __init__(self, items):
            self.items, self.calls = items, []

        def complete(self, call):
            self.calls.append(call)
            return LLMResult(text=json.dumps({"items": self.items}), model="scripted")

    def test_the_payload_puts_every_genre_side_by_side_with_its_own_briefing(self):
        """The genres are shown side by side; no other call in the pipeline sees two genres."""
        payload = S3.genre_set_payload(self.PROFILE)
        self.assertIn(f"=== {BOL} ===", payload)
        self.assertIn("=== po form ===", payload)
        self.assertIn('phrases verified to identify it: "shipped on board"', payload)
        # A genre with no cue says so, because "thin" is one of the four findings looked for.
        self.assertIn("phrases verified to identify it: NONE cleared verification", payload)
        self.assertIn("how its own briefing opens: This is a bill of lading", payload)
        # Only the opening paragraph: the rest of a briefing is instructions to an extractor, not a
        # statement of what the kind of document is.
        self.assertNotIn("Tag the vessel wherever", payload)
        self.assertIn("(no briefing was written for it)", payload)

    def test_a_finding_is_filed_by_kind_and_severity_and_high_sorts_first(self):
        llm = self._Reviewer([
            {"value": "'po form' carries no identifying phrase, so only its file name reaches it.",
             "kind": "thin", "genres": ["po form"], "severity": "low",
             "what_a_reader_should_do": "nothing"},
            {"value": f"'{BOL}' and 'po form' would take the same document.",
             "kind": "same_kind", "genres": [BOL, "po form"], "severity": "high",
             "what_a_reader_should_do": "merge them"},
        ])
        got = S3.review_genre_set(llm, self.PROFILE)
        self.assertTrue(got["attempted"])
        self.assertEqual(got["n_findings"], 2)
        self.assertEqual(got["by_kind"], {"same_kind": 1, "thin": 1})
        self.assertEqual(got["n_genres_reviewed"], 2)
        self.assertEqual(got["n_briefings_shown"], 1)
        self.assertEqual(got["findings"][0]["kind"], "same_kind", "high severity sorts first")
        self.assertEqual(got["findings"][0]["genres"], [BOL, "po form"])
        self.assertEqual(got["findings"][0]["what_a_reader_should_do"], "merge them")
        self.assertEqual(len(llm.calls), 1, "one call, whatever the genre count")
        self.assertEqual(llm.calls[0].exposure, "aggregate",
                         "cues are verbatim corpus phrases, so `none` would be a false ledger "
                         "entry")

    def test_a_name_the_profile_does_not_carry_is_kept_in_its_own_field(self):
        """Dropping the field would make the finding look better sourced than it is."""
        llm = self._Reviewer([
            {"value": "'air waybill' and 'po form' overlap.", "kind": "unclear_boundary",
             "genres": ["air waybill", "po form"], "severity": "medium"},
            {"value": "the names read as two systems' words for one thing.",
             "kind": "vocabulary", "genres": ["po form"]},
        ])
        got = S3.review_genre_set(llm, self.PROFILE)
        drifted = next(f for f in got["findings"] if f["kind"] == "unclear_boundary")
        self.assertEqual(drifted["genres"], ["po form"])
        self.assertEqual(drifted["genres_not_in_the_profile"], ["air waybill"])
        # A kind that is not one of the four is filed as `other`, and the word it gave is kept.
        other = next(f for f in got["findings"] if f["kind"] == "other")
        self.assertEqual(other["kind_as_given"], "vocabulary")
        self.assertEqual(other["severity"], "unrated")
        self.assertEqual(got["by_kind"], {"unclear_boundary": 1, "other": 1})

    def test_the_review_changes_nothing_in_the_profile(self):
        """The review reports; RULE 7 acts."""
        import copy

        before = copy.deepcopy(self.PROFILE)
        llm = self._Reviewer([{"value": f"'{BOL}' and 'po form' are one kind; drop 'po form'.",
                               "kind": "same_kind", "genres": [BOL, "po form"],
                               "severity": "high"}])
        got = S3.review_genre_set(llm, self.PROFILE)
        self.assertEqual(self.PROFILE, before)
        self.assertIn("REPORTED, never applied", got["means"])
        self.assertIn("merge_types:genres", got["means"])

    def test_a_one_genre_profile_is_not_reviewed_and_no_call_is_made(self):
        """A set review needs a set; with one genre it is reported as not attempted."""
        llm = self._Reviewer([])
        got = S3.review_genre_set(llm, {"genres": [self.PROFILE["genres"][0]]})
        self.assertFalse(got["attempted"])
        self.assertEqual(got["findings"], [])
        self.assertIn("needs 2", got["why_not"])
        self.assertEqual(llm.calls, [])


# =============================================================================== stage 4

@needs_ekg
class TestStage4Units(unittest.TestCase):
    """`version`, the status ladder, and the round trip that `extra="ignore"` makes necessary."""

    def handoff(self, **over):
        content = {
            "profile": {"name": "freight_documents", "entity_types": ["vessel"],
                        "note_types": [], "genres": [], "resolvers": [],
                        "guard_token_pairs": [],
                        "date_rules": {"path_patterns": [], "filename_patterns": [],
                                       "content_patterns": [], "venues": []}},
            "provenance": {}, "reconciliation": {"actions": [], "refusals": [], "empties": {}},
            "naming": {"value": "freight_documents", "source": "synthesized"},
            "checks": {"failed": [], "pass": True},
            "signature": {"n_decided": 3, "n_declined": 0},
            "corpus": {}, "llm": {}, "decisions_remaining": [],
        }
        content.update(over)
        return {"assay": "profile_adaptation_assay_v2", "stage": 3, "kind": "handoff",
                "digest": "x", "inputs": [], "content": content}

    def test_version_covers_more_than_the_engines_own_profile_version(self):
        a = S4.build_profile(self.handoff())
        h = self.handoff()
        h["content"]["profile"]["genres"] = [
            {"name": BOL, "authority": "low", "cues": ["shipped on board"],
             "filename_tokens": [], "formats": []}]
        b = S4.build_profile(h)
        self.assertNotEqual(a["version"], b["version"],
                            "a cue must move `version`; the engine's own profile_version "
                            "hashes only entity_types, note_types, genre name+authority and "
                            "resolvers, so it would not")
        self.assertTrue(a["version"].startswith("a1-"))

    def test_the_same_content_hashes_to_the_same_version(self):
        self.assertEqual(S4.build_profile(self.handoff())["version"],
                         S4.build_profile(self.handoff())["version"])

    def test_ratified_cannot_be_granted_by_a_flag(self):
        with self.assertRaises(S4.EmitRefused) as cm:
            S4._status(self.handoff(), requested="ratified")
        self.assertIn("developer's commit", str(cm.exception))

    def test_status_drops_to_draft_when_the_required_checks_failed(self):
        h = self.handoff(checks={"failed": ["1_held_out_productivity"], "pass": False})
        status, reasons = S4._status(h, requested="reviewed")
        self.assertEqual(status, "draft")
        self.assertTrue(any("1_held_out_productivity" in r for r in reasons))

    def test_status_drops_to_draft_when_nothing_was_actually_decided(self):
        """The status cap is derived from the digest chain, not from a decider name."""
        h = self.handoff(signature={"n_decided": 0, "n_declined": 3})
        status, reasons = S4._status(h, requested="reviewed")
        self.assertEqual(status, "draft")
        self.assertTrue(any("declined" in r for r in reasons))

    def test_status_drops_to_draft_when_every_question_was_declined(self):
        h = self.handoff(signature={"n_decided": 0, "n_declined": 7})
        status, _ = S4._status(h, requested="reviewed")
        self.assertEqual(status, "draft")

    # -- the hand-edit path: `build_profile` passes a handoff's resolvers straight through ----

    def _handoff_with_binding(self, vocabulary: str, strategy: str):
        h = self.handoff()
        h["content"]["profile"]["resolvers"] = [
            {"entity_type": "vessel", "vocabulary": vocabulary, "strategy": strategy}]
        return h

    def test_a_hand_authored_non_alias_binding_is_disclosed_by_name(self):
        """No probe produces bindings, so a binding in a handoff was written by hand.

        It is the only leaf where an unmeasured value can stop a later stage: `run_resolve` raises
        `FatalError` when the backend does not load, which depends on `$EKG_VOCAB_DIR` on another
        host. It is disclosed in `status_reasons` and the manifest, not refused. """
        profile = S4.build_profile(self._handoff_with_binding("mondo", "tree"))
        said = S4._resolver_disclosure(profile)
        self.assertEqual(len(said), 1)
        self.assertIn("vessel->mondo (tree)", said[0])
        self.assertIn("HAND-AUTHORED", said[0])
        self.assertIn("FatalError", said[0])
        self.assertIn("$EKG_VOCAB_DIR", said[0])
        self.assertIn("--allow-missing-vocab", said[0])

    def test_an_alias_binding_and_no_binding_are_both_silent(self):
        """`alias` cannot halt a run: `configs.get('alias')` is None in every deployment."""
        self.assertEqual(S4._resolver_disclosure(S4.build_profile(self.handoff())), [])
        for strategy in ("alias", "ALIAS", ""):
            profile = S4.build_profile(self._handoff_with_binding("alias", strategy))
            self.assertEqual(S4._resolver_disclosure(profile), [], strategy)

    def test_the_disclosure_reaches_status_reasons_without_capping_the_status(self):
        with tempfile.TemporaryDirectory() as td:
            res = S4.run_stage4(self._handoff_with_binding("mondo", "tree"),
                                out_dir=Path(td))
            self.assertEqual(res["status"], "reviewed", "disclosed, not refused")
            self.assertTrue(any("HAND-AUTHORED" in r for r in res["status_reasons"]),
                            res["status_reasons"])
            manifest = json.loads(Path(res["manifest_path"]).read_text())
            self.assertTrue(any("HAND-AUTHORED" in x for x in manifest["limits"]))

    # -- the blank resolver row -----------------------------------------------------------------

    def test_the_resolver_placeholder_matches_the_engines_own_fields(self):
        """`"resolvers": []` alone reads as an empty measurement, so one blank row shows what a
        binding is made of. A new engine field fails this test. The row lives in `resolvers`, not a
        sibling key."""
        from ekg.core.profile import ResolverBinding
        rows = S4.build_profile(self.handoff())["resolvers"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(set(rows[0]), set(ResolverBinding.model_fields))
        self.assertEqual([k for k, v in rows[0].items() if v], [],
                         "every field blank — a placeholder carrying a value would be config")
        self.assertNotIn("_resolvers", S4.build_profile(self.handoff()))

    def test_the_blank_row_names_no_entity_type_and_the_engine_now_ignores_it(self):
        """The blank row names no entity type, and the manifest reports which engine it met.

        A row naming no entity type is not a binding, which is the engine's `_controlled_types`
        predicate; the manifest measures that predicate rather than asserting it.
        """
        from ekg.core.profile import DomainProfile
        profile = S4.build_profile(self.handoff())
        loaded = DomainProfile.model_validate_json(json.dumps(profile, default=str))
        self.assertEqual([b.entity_type for b in loaded.resolvers], [""],
                         "the row must name no entity type — that is the engine's fix predicate")
        # It never shadows a real type: `resolver_for` still hands out the writable default.
        self.assertEqual(loaded.resolver_for(profile["entity_types"][0]).vocabulary, "alias")

        text = json.dumps(profile, indent=2, sort_keys=True, default=str)
        limits = S4.build_manifest(self.handoff(), profile, status="reviewed", status_reasons=[],
                                   round_trip_result=S4.round_trip(profile, text),
                                   evidence_ref="x.evidence.json")["limits"]
        entry = [x for x in limits if "_controlled_types" in x]
        self.assertTrue(entry, limits)
        self.assertIn("inert on this checkout", entry[0])
        self.assertNotIn("NOT YET SAFE", entry[0])

    def test_the_blank_row_disclosure_follows_the_engine_rather_than_a_paragraph(self):
        """The blank-row disclosure is computed from the engine's predicate, not a fixed
        paragraph."""
        self.assertIn("inert on this checkout", S4._blank_row_safety_disclosure())
        # An older predicate: any non-alias strategy counts, blank type or not.
        with mock.patch("ekg.orchestrate.drivers._controlled_types",
                        new=lambda p: {b.entity_type for b in p.profile.resolvers
                                       if b.strategy != "alias"}):
            text = S4._blank_row_safety_disclosure()   # the port reads it at call time
        self.assertIn("NOT YET SAFE TO BIND", text)
        self.assertIn("--allow-missing-vocab", text)

    def test_the_blank_row_is_configuration_and_says_so_in_the_version(self):
        """The blank row is in a hashed field, so it moves the version: the loaded file differs. The
        manifest, not the profile, says what a filled row would do."""
        profile = S4.build_profile(self.handoff())
        empty = {**profile, "resolvers": []}
        self.assertNotEqual(compute_version(empty), profile["version"])

        text = json.dumps(profile, indent=2, sort_keys=True, default=str)
        clean = S4.round_trip(profile, text)
        self.assertTrue(clean["validates"], clean["message"])
        self.assertEqual(clean["differences"], [])
        self.assertTrue(clean["version_reproduced"])
        self.assertEqual(clean["keys"]["documentation_keys"], [],
                         "an emitted profile carries no `_`-prefixed key")
        self.assertTrue(any("BLANK row" in x for x in
                            S4.build_manifest(self.handoff(), profile, status="reviewed",
                                              status_reasons=[], round_trip_result=clean,
                                              evidence_ref="x.evidence.json")["limits"]))

    def test_the_round_trip_notices_a_leaf_the_engine_never_saw(self):
        """What `extra="ignore"` hides: the file validates but does not carry what was decided."""
        h = self.handoff()
        h["content"]["profile"]["entity_types"] = ["vessel", "counterparty"]
        profile = S4.build_profile(h)
        text = json.dumps(profile, indent=2, sort_keys=True, default=str)
        clean = S4.round_trip(profile, text)
        self.assertTrue(clean["validates"], clean["message"])
        self.assertEqual(clean["differences"], [])
        self.assertTrue(clean["version_reproduced"])

        corrupted = json.loads(text)
        corrupted["entity_types"] = ["vessel"]
        dirty = S4.round_trip(profile,
                             json.dumps(corrupted, indent=2, sort_keys=True, default=str))
        self.assertTrue(any(d["leaf"] == "entity_types" for d in dirty["differences"]),
                        dirty)

    def test_a_leaf_stage_3_never_wrote_is_defaulted_not_a_difference(self):
        """A declined `role_priority` is not reported as a lost leaf.

        The fixture above cannot catch this: with every date field empty, `build_profile` emits
        `date_rules: null`, so both sides are unwritten. One measured content pattern makes
        `date_rules` real while `role_priority` stays absent, the shape Stage 3 produces when the
        operator declines that question.
        """
        h = self.handoff()
        h["content"]["profile"]["date_rules"]["content_patterns"] = [
            {"regex": r"(?P<year>\d{4})"}]
        profile = S4.build_profile(h)
        self.assertIsNotNone(profile["date_rules"], "date_rules must be written for this test")
        self.assertNotIn("role_priority", profile["date_rules"])

        rt = S4.round_trip(profile,
                           json.dumps(profile, indent=2, sort_keys=True, default=str))
        self.assertTrue(rt["validates"], rt["message"])
        self.assertEqual(rt["differences"], [],
                         "an unwritten leaf is not a leaf that failed the round trip")

        entry = next((d for d in rt["defaulted"] if d["leaf"] == "date_role_priority"), None)
        self.assertIsNotNone(entry, rt["defaulted"])
        from ekg.core.profile import DateRules
        self.assertEqual(entry["engine_value"],
                         [getattr(r, "value", r) for r in DateRules().role_priority],
                         "the report must name the engine's own default, read from the engine")
        self.assertTrue(entry["engine_value"],
                        "this leaf's default is non-empty — that is why it exposed the bug")

    def test_a_leaf_we_did_write_is_still_compared(self):
        """The check stays on: a written leaf that changes is still a loss."""
        h = self.handoff()
        h["content"]["profile"]["date_rules"]["role_priority"] = ["filed_at", "event_date"]
        profile = S4.build_profile(h)
        text = json.dumps(profile, indent=2, sort_keys=True, default=str)

        clean = S4.round_trip(profile, text)
        self.assertEqual(clean["differences"], [], clean)
        self.assertFalse(any(d["leaf"] == "date_role_priority" for d in clean["defaulted"]),
                         "a leaf we wrote is not defaulted")

        corrupted = json.loads(text)
        corrupted["date_rules"]["role_priority"] = ["event_date"]
        dirty = S4.round_trip(profile,
                              json.dumps(corrupted, indent=2, sort_keys=True, default=str))
        diff = next((d for d in dirty["differences"] if d["leaf"] == "date_role_priority"), None)
        self.assertIsNotNone(diff, dirty)
        self.assertEqual(diff["written"], ["filed_at", "event_date"])
        self.assertEqual(diff["loaded_back"], ["event_date"])

    def test_the_round_trip_report_stays_json(self):
        """The report is written into the manifest and read by `json.load`, so the sentinel object
        is rendered as text first."""
        rt = S4.round_trip(S4.build_profile(self.handoff()),
                           json.dumps(S4.build_profile(self.handoff()), sort_keys=True,
                                      default=str))
        text = json.dumps(rt)  # raises TypeError if the sentinel leaked through
        self.assertNotIn('"_Unwritten"', text)
        self.assertTrue(rt["defaulted"], "the all-empty fixture leaves plenty unwritten")

    def test_the_registry_round_trip_is_declared_not_performed(self):
        profile = S4.build_profile(self.handoff())
        rt = S4.round_trip(profile, json.dumps(profile, sort_keys=True, default=str))
        self.assertFalse(rt["registry_round_trip"]["performed"])
        self.assertIn("no collision guard", rt["registry_round_trip"]["why"])

    def test_emission_asks_for_no_author(self):
        """The manifest carries no author field. The digest chain is the attribution the pipeline
        can check, and a scheduled run has no name to type."""
        with tempfile.TemporaryDirectory() as td:
            res = S4.run_stage4(self.handoff(), out_dir=td)
            manifest = json.loads(Path(res["manifest_path"]).read_text())
            self.assertNotIn("authored_by", manifest)
            self.assertIn("handoff_digest", manifest["chain"])

    def test_emission_refuses_while_a_decision_is_outstanding(self):
        with tempfile.TemporaryDirectory() as td:
            h = self.handoff(decisions_remaining=["authority:bill_of_lading"])
            with self.assertRaises(S4.EmitRefused) as cm:
                S4.run_stage4(h, out_dir=td)
            self.assertIn("does not decide", str(cm.exception))

    def test_reworded_documentation_may_be_rewritten_in_place_and_says_so(self):
        """Re-emitting over a previous run compares configuration, not bytes, and discloses a
        rewrite.

        `version` covers configuration, so a same-named file whose documentation changed may be
        rewritten in place.
        """
        with tempfile.TemporaryDirectory() as td:
            res = S4.run_stage4(self.handoff(), out_dir=td)
            path = Path(res["profile_path"])
            stale = json.loads(path.read_text())
            stale["_note"] = "wording a person changed by hand"
            path.write_text(json.dumps(stale, indent=2, sort_keys=True), encoding="utf-8")

            again = S4.run_stage4(self.handoff(), out_dir=td)
            self.assertEqual(again["version"], res["version"])       # same name, rewritten
            self.assertNotIn("_note", json.loads(path.read_text()))
            reasons = json.loads(Path(again["manifest_path"]).read_text())["status_reasons"]
            self.assertTrue(any("in place" in r and "documentation" in r for r in reasons),
                            reasons)

    def test_emission_still_refuses_when_the_configuration_itself_differs(self):
        """A same-named file whose configured keys differ is still refused."""
        with tempfile.TemporaryDirectory() as td:
            res = S4.run_stage4(self.handoff(), out_dir=td)
            path = Path(res["profile_path"])
            tampered = json.loads(path.read_text())
            tampered["entity_types"] = ["something_else"]
            path.write_text(json.dumps(tampered, indent=2, sort_keys=True), encoding="utf-8")
            with self.assertRaises(S4.EmitRefused) as cm:
                S4.run_stage4(self.handoff(), out_dir=td)
            self.assertIn("CONFIGURATION differs", str(cm.exception))

            path.write_text("truncated{", encoding="utf-8")          # hand-edited, unparseable
            with self.assertRaises(S4.EmitRefused) as cm:
                S4.run_stage4(self.handoff(), out_dir=td)
            self.assertIn("not readable as a JSON object", str(cm.exception))


class TestUnwrittenVersusEmpty(unittest.TestCase):
    """`_comparable` is pure, so the unwritten-vs-empty distinction is testable without an engine.

    Not `@needs_ekg`, so a checkout-less run still checks it.
    """

    def test_an_absent_leaf_and_an_empty_one_do_not_collapse(self):
        absent = S4._comparable({"date_rules": {"content_patterns": []}})
        empty = S4._comparable({"date_rules": {"role_priority": []}})
        self.assertIs(absent["date_role_priority"], S4.UNWRITTEN)
        self.assertEqual(empty["date_role_priority"], [])

    def test_a_null_leaf_reads_as_unwritten(self):
        """JSON spells "no value" as `null`, and the engine treats it as unset."""
        self.assertIs(S4._comparable({"entity_types": None})["entity_types"], S4.UNWRITTEN)
        self.assertEqual(S4._comparable({"entity_types": ["vessel"]})["entity_types"],
                         ["vessel"])

    def test_every_named_leaf_can_be_unwritten(self):
        """An empty profile yields the sentinel for every leaf, none coerced to [] or {}."""
        out = S4._comparable({})
        self.assertTrue(out, "the leaf set must not be empty")
        for leaf, value in out.items():
            self.assertIs(value, S4.UNWRITTEN, f"{leaf} was coerced instead of left unwritten")

    def test_the_sentinel_is_readable_where_it_is_reported(self):
        self.assertEqual(S4._plain(S4.UNWRITTEN), "<not written by stage 3>")
        self.assertEqual(S4._plain([1, 2]), [1, 2])


# =============================================================================== 1 -> 2 -> 3 -> 4

@needs_ekg
class TestFullPipeline(unittest.TestCase):
    """The whole sequence through real files on disk, as the four commands run it."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cls.llm = _ScriptedLLM()

        # -- stage 1 -----------------------------------------------------------------
        content = S1.run_stage1(view(), cls.llm, knobs(), seed="t",
                               scan_chars=SCAN)
        cls.measurables = write_artefact(d / "measurables.json", stage=1, content=content)
        cls.measurables = read_artefact(d / "measurables.json", expect_stage=1)

        # -- stage 2: the template, then a filled-in one -----------------------------
        tmpl_out = S2.run_stage2(cls.measurables, mode="export", out_dir=d,
                                 reviews_path=d / "answers.template.json")
        tmpl = json.loads(Path(tmpl_out["template_path"]).read_text())
        answers = {}
        for qid, row in tmpl["answers"].items():
            if qid == f"authority:{BOL}":
                answers[qid] = {"value": "high", "rationale": "signed by the master"}
            elif qid == f"authority:{INV}":
                answers[qid] = {"value": "medium", "rationale": "issued by us"}
            elif qid == "source_priority":
                answers[qid] = {"value": {"content": 5, "filename": 1}}
            else:
                answers[qid] = {"value": row["_default_if_declined"]}
        (d / "answers.json").write_text(json.dumps({"answers": answers}))
        cls.s2 = S2.run_stage2(cls.measurables, mode="apply", out_dir=d,
                               reviews_path=d / "answers.json")
        cls.rulings = read_artefact(d / "rulings.json", expect_stage=2)

        # -- stage 3 -----------------------------------------------------------------
        cls.s3 = S3.run_stage3(cls.measurables, cls.rulings, cls.llm, out_dir=d)
        cls.handoff = read_artefact(d / "handoff.json", expect_stage=3)

        # -- stage 4 -----------------------------------------------------------------
        cls.s4 = S4.run_stage4(cls.handoff, out_dir=d / "profile",
                               upstream={"measurables": cls.measurables,
                                         "rulings": cls.rulings})
        cls.dir = d

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_ultimate_artefact_is_name_at_version_json(self):
        path = Path(self.s4["profile_path"])
        self.assertTrue(path.exists())
        self.assertEqual(path.name, f"{self.s4['name']}@{self.s4['version']}.json")
        self.assertEqual(self.s4["name"], "freight_documents")
        self.assertTrue(self.s4["version"].startswith("a1-"))
        for key in ("evidence_path", "manifest_path"):
            self.assertTrue(Path(self.s4[key]).exists(), key)

    def test_the_emitted_file_loads_as_a_domain_profile_with_the_content_we_decided(self):
        from ekg.adapt.ports.profile import validate_profile_json
        text = Path(self.s4["profile_path"]).read_text()
        ok, message, detail = validate_profile_json(text)
        self.assertTrue(ok, message)
        # The engine declares `extract_prompt_generic`, so nothing written is swallowed.
        self.assertEqual(detail["dropped_by_extra_ignore"], [],
                         "a leaf we wrote is not a field the engine declares, and "
                         'extra="ignore" would have swallowed it silently')
        obj = json.loads(text)
        self.assertEqual(sorted(obj["entity_types"]), ["counterparty", "vessel"])
        self.assertEqual(sorted(g["name"] for g in obj["genres"]), [BOL, INV])
        auth = {g["name"]: g["authority"] for g in obj["genres"]}
        self.assertEqual(auth, {BOL: "high", INV: "medium"})
        self.assertIn("shipped on board", dict((g["name"], g["cues"])
                                               for g in obj["genres"])[BOL])
        self.assertEqual(obj["guard_token_pairs"], [["shipper", "consignee"]])
        self.assertEqual(obj["date_rules"]["source_priority"], {"content": 5, "filename": 1})
        self.assertEqual([p["regex"] for p in obj["date_rules"]["content_patterns"]], [ISO])
        self.assertTrue(self.s4["round_trip_clean"])

    def test_the_voyage_type_never_reaches_the_profile(self):
        obj = json.loads(Path(self.s4["profile_path"]).read_text())
        self.assertNotIn("voyage", obj["entity_types"])
        self.assertNotIn("voyage", [r["entity_type"] for r in obj["resolvers"]])

    def test_the_emitted_profile_declares_no_resolver_bindings(self):
        """Resolvers are out of scope, and the file says so with one blank row.

        The blank row declares nothing: `resolver_for()` returns a writable `alias/alias` default
        for any unlisted type, and `""` is not an entity type. The profile does not claim a binding
        was decided. """
        obj = json.loads(Path(self.s4["profile_path"]).read_text())
        self.assertEqual(obj["resolvers"], [{"entity_type": "", "vocabulary": "",
                                             "strategy": ""}])
        self.assertEqual([r for r in obj["resolvers"] if r["entity_type"]], [],
                         "no row names an entity type, so no type is bound")
        row = self.handoff["content"]["provenance"]["resolvers"]
        self.assertEqual(row["source"], "engine_default")
        self.assertIs(row["out_of_scope"], True)
        self.assertIn("alias/alias", row["engine_default_applied"])
        self.assertIn("$EKG_VOCAB_DIR", row["why"])
        self.assertIn("RAISE", row["why"])
        self.assertIn("vocabulary_advice", row["where_the_evidence_is"])

    def test_the_manifest_says_empty_on_purpose_not_measured_empty(self):
        """Measured-empty and not-attempted stay distinct in the manifest."""
        manifest = json.loads(Path(self.s4["manifest_path"]).read_text())
        limit = [x for x in manifest["limits"] if "OUT OF SCOPE" in x]
        self.assertEqual(len(limit), 1, manifest["limits"])
        self.assertIn("$EKG_VOCAB_DIR", limit[0])
        self.assertIn("FatalError", limit[0])
        self.assertIn("vocabulary_advice", limit[0])
        self.assertNotIn("resolvers", manifest["leaf_outcomes"],
                         "an out-of-scope leaf has no measurement outcome to report")

    def test_the_evidence_sidecar_carries_the_free_vocabulary_advice(self):
        ev = json.loads(Path(self.s4["evidence_path"]).read_text())
        adv = ev["vocabulary_advice"]
        self.assertIs(adv["is_a_leaf"], False)
        self.assertEqual({s["entity_type"] for s in adv["by_entity_type"]},
                         {"counterparty", "vessel"})
        self.assertNotIn("voyage", [s["entity_type"] for s in adv["by_entity_type"]])
        # Unchanged from Stage 1: Stage 3 carries it and does not re-derive or edit it.
        self.assertEqual(adv, self.measurables["content"]["vocabulary_advice"])

    def test_the_status_is_reviewed_and_capped_there(self):
        self.assertEqual(self.s4["status"], "reviewed")
        self.assertEqual(self.s4["status_reasons"], [])
        from ekg.adapt.versioning import MAX_STATUS
        self.assertEqual(MAX_STATUS, "reviewed")

    def test_the_manifest_carries_both_v1_provenance_defects_fixed(self):
        manifest = json.loads(Path(self.s4["manifest_path"]).read_text())
        # An empty leaf is not asserted "empty because no surface proposes them" unconditionally.
        outcomes = manifest["leaf_outcomes"]
        self.assertEqual(outcomes["date_rules.path_patterns"], "not_attempted")
        self.assertEqual(outcomes["entity_types"], "measured")
        self.assertIn("not_attempted", manifest["outcome_vocabulary"])
        # Operator-supplied values are disclosed, as inherited ones are.
        by_source = manifest["provenance_by_source"]
        self.assertIn("operator", by_source)
        self.assertTrue(any("authority" in p for p in by_source["operator"]),
                        by_source)
        self.assertIn("measured", by_source)

    def test_the_manifest_discloses_the_binding_gap_rather_than_working_around_it(self):
        manifest = json.loads(Path(self.s4["manifest_path"]).read_text())
        limits = json.dumps(manifest["limits"])
        self.assertIn("EKG_PROJECT_", limits)
        self.assertIn("extra", limits)

    def test_the_version_algorithm_declares_what_it_covers(self):
        manifest = json.loads(Path(self.s4["manifest_path"]).read_text())
        self.assertIn("covers", manifest["version_algorithm"])
        self.assertIn("genres", json.dumps(manifest["version_algorithm"]["covers"]))

    def test_every_stage_declares_the_digest_of_the_one_before_it(self):
        self.assertEqual(verify_chain(self.rulings, {"measurables": self.measurables}), [])
        self.assertEqual(verify_chain(self.handoff, {"measurables": self.measurables,
                                                     "rulings": self.rulings}), [])
        artefact = read_artefact(self.dir / "profile" / "profile.artefact.json",
                                 expect_stage=4)
        self.assertEqual(artefact["content"]["files"]["profile"],
                         Path(self.s4["profile_path"]).name)

    def test_re_emitting_the_same_handoff_is_a_no_op_and_not_an_overwrite(self):
        before = Path(self.s4["profile_path"]).read_text()
        again = S4.run_stage4(self.handoff, out_dir=self.dir / "profile",
                              )
        self.assertEqual(again["version"], self.s4["version"])
        self.assertEqual(Path(again["profile_path"]).read_text(), before)

    # -- the extraction-prompt leaf, end to end ----------------------------------------

    def test_the_prompts_are_in_the_profile_and_no_md_file_is_emitted_at_all(self):
        """One artefact to hand over, not a file tree."""
        obj = json.loads(Path(self.s4["profile_path"]).read_text())
        for g in obj["genres"]:
            self.assertIn("extract_prompt", g, g["name"])
            self.assertGreater(len(g["extract_prompt"]), S3.MIN_PROMPT_CHARS)
        self.assertEqual(self.s4["n_prompts"], 2)
        self.assertEqual(self.s4["n_prompts_missing"], 0)
        out = Path(self.s4["profile_path"]).parent
        self.assertEqual([], sorted(p.name for p in out.rglob("*.md")))
        self.assertFalse((out / "prompts").exists())

    def test_the_generic_fallback_is_carried_in_the_profile_too(self):
        """The generic prompt is a profile key that names this profile's note types."""
        obj = json.loads(Path(self.s4["profile_path"]).read_text())
        self.assertIn("`delivery_term`", obj["extract_prompt_generic"])
        self.assertEqual(self.s4["generic_prompt_chars"], len(obj["extract_prompt_generic"]))

    def test_the_prompt_names_the_note_type_and_nothing_the_profile_does_not_declare(self):
        obj = json.loads(Path(self.s4["profile_path"]).read_text())
        text = next(g["extract_prompt"] for g in obj["genres"] if g["name"] == BOL)
        self.assertEqual([], S3.check_extract_prompt(
            text, vocabulary=[*obj["entity_types"], *obj["note_types"],
                              *(g["name"] for g in obj["genres"])],
            n_note_types=1))
        self.assertIn("`delivery_term`", " ".join(text.split()))

    def test_the_version_moves_with_the_prose_because_it_now_covers_it(self):
        """The prompts are in the profile, so `version` identifies what was handed over."""
        edited = copy.deepcopy(self.handoff)
        for g in edited["content"]["profile"]["genres"]:
            if g["name"] == BOL:
                g["extract_prompt"] += "\nOne more sentence.\n"
        self.assertNotEqual(S4.build_profile(edited)["version"], self.s4["version"])
        edited2 = copy.deepcopy(self.handoff)
        edited2["content"]["profile"]["extract_prompt_generic"] += "Another line.\n"
        self.assertNotEqual(S4.build_profile(edited2)["version"], self.s4["version"])
        # Check 2 still holds: recomputing from the emitted file reproduces the filename.
        m = json.loads(Path(self.s4["manifest_path"]).read_text())
        self.assertTrue(m["round_trip"]["version_reproduced"])

    def test_a_profile_with_no_prompts_hashes_as_it_did_before_they_moved_in(self):
        """A `--no-extract-prompts` emission stays comparable."""
        stripped = copy.deepcopy(self.handoff)
        src = stripped["content"]["profile"]
        src.pop("extract_prompt_generic", None)
        for g in src["genres"]:
            g.pop("extract_prompt", None)
        bare = S4.build_profile(stripped)
        self.assertNotIn("extract_prompt_generic", bare)
        self.assertNotIn("extract_prompt", bare["genres"][0])
        self.assertEqual(bare["version"], compute_version({**bare, "version": ""}))

    def test_the_carried_prompts_now_survive_the_round_trip_as_ordinary_leaves(self):
        """The engine declares both prompt fields, so they are compared like any other leaf and
        `differences` stays empty."""
        rt = json.loads(Path(self.s4["manifest_path"]).read_text())["round_trip"]
        leaves = {row["leaf"] for row in rt["not_yet_carried"]}
        self.assertEqual(leaves, set(), "the exemption bucket should be empty now")
        self.assertEqual([], rt["differences"])
        self.assertTrue(self.s4["round_trip_clean"])
        self.assertEqual(leaves, set(self.s4["prompt_leaves_not_yet_carried"]))
        # Not misfiled as an engine default, which would claim ekg chose a value here.
        self.assertNotIn("extract_prompt_generic", {d["leaf"] for d in rt["defaulted"]})
        # The prose is the extractor's, so check what the manifest tells an operator.
        prompts = json.loads(Path(self.s4["manifest_path"]).read_text())["extract_prompts"]
        self.assertTrue(prompts["not_yet_read"].startswith("READ."), prompts["not_yet_read"])

    def test_the_exemption_is_measured_from_model_fields_not_written_down(self):
        """The exemption is computed from `model_fields`, not written down.

        Removing the fields from the engine model must bring the exemption back. The assay may run
        against an engine older than the assembler, and an emitted profile has to stay loadable
        there. """
        from ekg.core.profile import DomainProfile, GenreSpec
        profile = S4.build_profile(self.handoff)
        ours = S4._comparable(profile)
        self.assertEqual(S4._uncarried_leaves(ours), set(), "the engine declares both fields")

        without = {k: v for k, v in GenreSpec.model_fields.items() if k != "extract_prompt"}
        with mock.patch.dict(GenreSpec.model_fields, without, clear=True):
            back = S4._uncarried_leaves(ours)
        self.assertIn(f"genre:{BOL}:extract_prompt", back)
        self.assertNotIn("extract_prompt_generic", back, "the profile-level one is unaffected")

        without = {k: v for k, v in DomainProfile.model_fields.items()
                   if k != "extract_prompt_generic"}
        with mock.patch.dict(DomainProfile.model_fields, without, clear=True):
            back = S4._uncarried_leaves(ours)
        self.assertEqual(back, {"extract_prompt_generic"})

    def test_the_prompt_disclosure_follows_the_engine_rather_than_a_paragraph(self):
        """Both readings of `not_yet_read` come from `model_fields`, not a fixed paragraph."""
        from ekg.core.profile import GenreSpec
        self.assertTrue(S4._prompt_reading_disclosure().startswith("READ."))
        without = {k: v for k, v in GenreSpec.model_fields.items() if k != "extract_prompt"}
        with mock.patch.dict(GenreSpec.model_fields, without, clear=True):
            text = S4._prompt_reading_disclosure()
        self.assertTrue(text.startswith("NOT READ."), text)
        self.assertIn("GenreSpec.extract_prompt", text)

    def test_the_binding_disclosure_follows_the_engine_rather_than_a_paragraph(self):
        """The `limits` entry about loading vs binding the emitted file is computed from the
        engine."""
        self.assertTrue(S4._path_binding_disclosure().startswith("BINDABLE BY PATH."))
        # An older engine: a shelf name is the only accepted form, so a `.json` path is looked up as
        # a name and misses. Patching `get_profile` reproduces that behaviour.
        with mock.patch("ekg.adapt.ports.profile.engine_binds_profile_by_path",
                        return_value=False):
            text = S4._path_binding_disclosure()
        self.assertTrue(text.startswith("NOT BINDABLE BY PATH."), text)
        self.assertIn("ekg/profiles/", text)      # the fix that is still refused, either way

    def test_the_binding_disclosure_reaches_the_manifest_and_the_operator_line(self):
        limits = json.loads(Path(self.s4["manifest_path"]).read_text())["limits"]
        entry = [x for x in limits if x.startswith("Binding: ")]
        self.assertEqual(len(entry), 1, limits)
        self.assertIn("BINDABLE BY PATH.", entry[0])
        self.assertIn("project.py", entry[0])
        # `cmd_profile_emit` prints the manifest's own words, so the measured text is on the result
        # dict as well as in the file.
        self.assertEqual(self.s4["limits"], limits)
        from ekg.adapt.stages.reports import _headline
        self.assertEqual(_headline(limits, "Binding: "), "BINDABLE BY PATH.")
        self.assertEqual(_headline(limits, "Nothing starts with this: "),
                         "not stated in this manifest")

    def test_the_manifest_reports_the_prompts_per_genre_and_says_they_are_unmeasured(self):
        m = json.loads(Path(self.s4["manifest_path"]).read_text())["extract_prompts"]
        self.assertTrue(m["attempted"])
        self.assertEqual(m["kind"], "synthesized")
        self.assertEqual(m["exposure"], "aggregate")
        self.assertEqual(m["n_genres_with_a_prompt"], 2)
        self.assertTrue(m["per_genre"][BOL]["in_profile"])
        self.assertEqual(m["per_genre"][BOL]["note_types"],
                         ["delivery_term", "payment_term"])
        self.assertIn("not measured", m["not_measured"])
        self.assertIn("_generic.md", m["not_measured"])
        # Either way, the disclosure names the file that decides it.
        self.assertIn("registry.py", m["not_yet_read"])
        limits = json.dumps(json.loads(Path(self.s4["manifest_path"]).read_text())["limits"])
        self.assertIn("The extraction prompts: ", limits)
        self.assertIn("registry.py", limits)
        self.assertIn("NOT comparable", limits)

    def test_a_handoff_from_the_old_file_based_stage_3_is_refused_not_emitted(self):
        """Otherwise the manifest would claim N prompts over a profile carrying none."""
        old = copy.deepcopy(self.handoff)
        for g in old["content"]["profile"]["genres"]:      # a file-based Stage 3 handoff
            g.pop("extract_prompt", None)
        with self.assertRaises(S4.EmitRefused) as cm:
            S4.run_stage4(old, out_dir=self.dir / "stale")
        self.assertIn("Re-run `profile-assemble`", str(cm.exception))
        self.assertFalse((self.dir / "stale").exists(), "refused BEFORE anything was written")

    def test_the_review_vocabulary_is_the_engine_s_three_flags(self):
        """`--review` / `--export-reviews` / `--apply-reviews`, the words `harmonize` and `gigo`
        use.

        All three are run, so a command that prints a stale next step fails here.
        """
        opts = {a.dest for a in self.stage2_parser()._actions}
        self.assertLessEqual({"review", "export_reviews", "apply_reviews"}, opts)
        for gone in ("brief", "answers"):
            self.assertNotIn(gone, opts)

        d = self.dir / "case18"
        def decide(**kw):
            mode = {"review": False, "export_reviews": None, "apply_reviews": None} | kw
            args = argparse.Namespace(measurables=str(self.dir / "measurables.json"), out=str(d),
                                      **mode)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = CLI._cmd_profile_decide(args)
            self.assertEqual(rc, 0, buf.getvalue())
            return buf.getvalue()

        said = decide(review=True)
        self.assertIn("role_priority", said)                  # the queue itself, not a summary
        self.assertIn("--export-reviews", said)               # ... and the step that follows it
        self.assertTrue((d / "questions.json").is_file())
        self.assertFalse((d / "answers.template.json").exists(), "--review writes no template")

        tmpl = d / "answers.template.json"
        said = decide(export_reviews=str(tmpl))
        self.assertIn("--apply-reviews", said)
        rows = json.loads(tmpl.read_text())["answers"]
        tmpl.write_text(json.dumps({"answers": {q: {"value": r["_default_if_declined"]}
                                               for q, r in rows.items()}}))
        said = decide(apply_reviews=str(tmpl))
        self.assertIn("decided", said)                        # `DecideReport.coverage()`
        self.assertIn("rulings.json", said)
        self.assertEqual(read_artefact(d / "rulings.json", expect_stage=2)["content"]["questions"],
                         json.loads((d / "questions.json").read_text())["questions"])

    def test_the_measure_line_tells_the_two_caches_apart(self):
        """Cassette replays and provider cache reads are reported separately, as `CallLog` keeps
        them."""
        from ekg.adapt.stages.reports import MeasureReport                        # noqa: PLC0415
        content = json.loads(json.dumps(self.measurables["content"]))
        content["llm"] = {"calls": 30, "cached": 4, "failed": 0,
                          "usage": {"input_tokens": 900, "output_tokens": 100,
                                    "cache_read_tokens": 7000, "cache_creation_tokens": 0}}
        line = MeasureReport.build("t", content, self.measurables).coverage()
        self.assertIn("calls 30 (4 from cassette, 0 failed, 7000 prompt tokens from the provider "
                      "cache)", line)

    def test_each_stage_reports_in_one_line_of_counts_and_paths(self):
        """The operator surface: counts, paths, digests and a state word, no sentences.

        Explanations of fields live in the manifest; the second half of this test checks they are
        there. """
        from ekg.adapt.stages.reports import (AssembleReport, DecideReport,       # noqa: PLC0415
                                              EmitReport, MeasureReport)
        lines = {
            "measure": MeasureReport.build("t", self.measurables["content"],
                                           self.measurables).coverage(),
            "decide": DecideReport.build(self.s2, self.measurables).coverage(),
            "assemble": AssembleReport.build(self.s3).coverage(),
            "emit": EmitReport.build(self.s4).coverage(),
        }
        for stage, line in lines.items():
            self.assertEqual(len(line.splitlines()), 1, f"{stage}: one line")
            self.assertNotIn(". ", line, f"{stage}: a sentence on stdout")
            self.assertIn(" -> ", line, f"{stage}: a coverage line ends at what it wrote")
        prose = ("what_long_means", "where_they_live", "how_the_engine_will_find_them")
        joined = " ".join(lines.values())
        for key in prose:
            self.assertNotIn(key, joined)
        written = "".join(Path(p).read_text() for p in
                          (self.dir / "handoff.json", self.s4["manifest_path"]))
        for key in prose:
            self.assertIn(key, written, "moved off stdout, not dropped")

    @staticmethod
    def stage2_parser():
        return profile_parser("profile-decide")

    def test_the_default_output_directory_is_write_once(self):
        """A bare re-run refuses to overwrite the default `<handoff dir>/profile`; naming it
        explicitly goes through."""
        def emit(out):
            args = argparse.Namespace(handoff=str(self.dir / "handoff.json"), out=out,
                                      measurables=None, rulings=None, status="reviewed",
                                      allow_round_trip_failure=False)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = CLI._cmd_profile_emit(args)
            return rc, buf.getvalue()

        before = (self.dir / "profile" / f"{self.s4['name']}@{self.s4['version']}.json")
        stamp = before.stat().st_mtime_ns
        rc, said = emit(None)
        self.assertEqual(rc, 2)
        self.assertIn("EMISSION REFUSED", said)
        self.assertIn(before.name, said)
        self.assertEqual(before.stat().st_mtime_ns, stamp, "refused BEFORE writing anything")
        # Naming the directory is consent, so it is allowed once named.
        rc, said = emit(str(self.dir / "profile"))
        self.assertEqual(rc, 0, said)
        self.assertIn(self.s4["version"], said)

    def test_with_a_project_the_profile_lands_beside_that_projects_store(self):
        """The project profile goes to `<data_dir>/profile`, beside `store.sqlite` and
        `decoded_text/`.

        `EKG_PROJECT_<NAME>_PROFILE` is relative to `_DATA`, so the binding artefact is a project
        asset; the handoff directory keeps the evidence chain.
        """
        with tempfile.TemporaryDirectory() as td:
            hot = Path(td) / "hot"
            args = argparse.Namespace(handoff=str(self.dir / "handoff.json"), out=None,
                                      project="kb", measurables=None, rulings=None,
                                      status="reviewed", allow_round_trip_failure=False)
            buf = io.StringIO()
            with mock.patch.dict(os.environ, {"EKG_PROJECT_KB_DATA": str(hot)}):
                with contextlib.redirect_stdout(buf):
                    rc = CLI._cmd_profile_emit(args)
            self.assertEqual(rc, 0, buf.getvalue())
            stem = f"{self.s4['name']}@{self.s4['version']}"
            self.assertEqual(sorted(p.name for p in (hot / "profile").glob("*@*.json")),
                             [f"{stem}.evidence.json", f"{stem}.json", f"{stem}.manifest.json"])
            # The evidence chain stays in the handoff directory.
            self.assertTrue((self.dir / "handoff.json").exists())

    def test_the_prompt_text_is_never_duplicated_outside_the_profile(self):
        """One copy, in the file `version` covers, so there is nothing to drift."""
        obj = json.loads(Path(self.s4["profile_path"]).read_text())
        text = next(g["extract_prompt"] for g in obj["genres"] if g["name"] == BOL)
        for name in ("manifest_path", "evidence_path"):
            self.assertNotIn(text, Path(self.s4[name]).read_text(), name)
        row = self.handoff["content"]["extract_prompts"]["by_genre"][BOL]
        self.assertNotIn("rejected_text", row, "nothing was refused in this fixture")

    def test_stage_3_workers_do_not_change_the_artefact(self):
        """`--workers` does not change the Stage 3 handoff digest.

        One call per genre, fanned out and folded in submission order. A fresh double per run, so
        neither reads the other's state.
        """
        digests = []
        for n in (1, 4):
            d = self.dir / f"w{n}"
            res = S3.run_stage3(self.measurables, self.rulings, _ScriptedLLM(), out_dir=d,
                                workers=n)
            self.assertEqual(res["n_prompts_refused"], 0, "the fixture writes every prompt")
            self.assertGreater(res["n_prompts"], 1, "a one-call fan-out proves nothing")
            digests.append(res["artefact"]["digest"])
        self.assertEqual(*digests)

    def test_stage_3_narrative_goes_to_the_progress_sink_and_not_to_stdout(self):
        """Stage 3 progress goes to the log at INFO, not to stdout.

        Every stage takes `cli._profile_progress`'s callable, so a `--verbose` run keeps narrative
        out of the stdout a following command reads.
        """
        seen: list[str] = []
        out = io.StringIO()
        d = self.dir / "sink"
        with contextlib.redirect_stdout(out):
            res = S3.run_stage3(self.measurables, self.rulings, _ScriptedLLM(), out_dir=d,
                                progress=seen.append)
        self.assertEqual("", out.getvalue(), "the stage itself prints nothing")
        self.assertEqual(res["n_prompts"], sum(1 for m in seen if ": written" in m))
        self.assertIn("reviewing the genre set", seen)
        self.assertTrue(all(m == m.lstrip() for m in seen),
                        "indentation is the log format's job (`cli.py`:576), not the stage's")

    def test_skipping_the_prompts_is_recorded_rather_than_silent(self):
        d = self.dir / "noprompts"
        res = S3.run_stage3(self.measurables, self.rulings, self.llm, out_dir=d,
                            extract_prompts=False)
        handoff = read_artefact(d / "handoff.json", expect_stage=3)
        self.assertIsNone(handoff["content"]["extract_prompts"])
        self.assertEqual(res["n_prompts"], 0)
        prov = handoff["content"]["provenance"]["genres[].extract_prompt"]
        self.assertEqual(prov["outcome"], "not_attempted")
        emitted = S4.run_stage4(handoff, out_dir=d / "profile")
        self.assertEqual(emitted["n_prompts"], 0)
        self.assertEqual(emitted["generic_prompt_chars"], 0)
        self.assertEqual([], emitted["prompt_leaves_not_yet_carried"])
        obj = json.loads(Path(emitted["profile_path"]).read_text())
        self.assertNotIn("extract_prompt_generic", obj)
        m = json.loads(Path(emitted["manifest_path"]).read_text())["extract_prompts"]
        self.assertFalse(m["attempted"])
        self.assertIn("--no-extract-prompts", m["why"])

    def test_stage_3_refuses_rulings_made_against_different_measurements(self):
        stale = copy.deepcopy(self.measurables)
        stale["content"] = dict(stale["content"], genres=["something_else"])
        stale["digest"] = content_digest(stage=1, kind="measurables",
                                         content=stale["content"])
        with self.assertRaises(ArtefactError) as cm:
            S3.run_stage3(stale, self.rulings, self.llm, out_dir=self.dir)
        self.assertIn("do not belong", str(cm.exception))

    def test_stage_4_refuses_a_handoff_whose_upstream_moved(self):
        stale = copy.deepcopy(self.rulings)
        stale["digest"] = "0" * 64
        with self.assertRaises(ArtefactError):
            S4.run_stage4(self.handoff, out_dir=self.dir / "profile2",
                          upstream={"measurables": self.measurables, "rulings": stale})

    def test_stage_3_gates_on_the_required_checks_unless_told_otherwise(self):
        failed = copy.deepcopy(self.measurables)
        failed["content"]["checks"] = dict(failed["content"]["checks"],
                                          failed=["4_agreement"], **{"pass": False})
        failed["digest"] = content_digest(stage=1, kind="measurables",
                                         content=failed["content"])
        rulings = copy.deepcopy(self.rulings)
        rulings["inputs"] = [link(failed)]
        rulings["digest"] = content_digest(stage=2, kind="rulings",
                                          content=rulings["content"])
        with self.assertRaises(S3.Stage3Error) as cm:
            S3.run_stage3(failed, rulings, self.llm, out_dir=self.dir / "gated")
        self.assertIn("--allow-check-failure", str(cm.exception))

    def test_the_failed_check_is_carried_forward_and_caps_the_status(self):
        d = self.dir / "capped"
        failed = copy.deepcopy(self.measurables)
        failed["content"]["checks"] = dict(failed["content"]["checks"],
                                          failed=["4_agreement"], **{"pass": False})
        failed["digest"] = content_digest(stage=1, kind="measurables",
                                         content=failed["content"])
        rulings = copy.deepcopy(self.rulings)
        rulings["inputs"] = [link(failed)]
        rulings["digest"] = content_digest(stage=2, kind="rulings",
                                          content=rulings["content"])
        res = S3.run_stage3(failed, rulings, self.llm, out_dir=d,
                            name_override="freight_docs_draft", allow_check_failure=True)
        self.assertEqual(res["checks_failed"], ["4_agreement"])
        emitted = S4.run_stage4(res["artefact"], out_dir=d / "profile",
                                status="reviewed")
        self.assertEqual(emitted["status"], "draft")
        self.assertTrue(any("4_agreement" in r for r in emitted["status_reasons"]))


@needs_ekg
class TestATypeMergeEndToEnd(unittest.TestCase):
    """The same four commands, with one note-type merge answered.

    `TestTypeMerges` checks RULE 7 computes the right set; this checks the set reaches the
    extractor's briefing. `synthesize_extract_prompts` runs after `reconcile`; a prompt written
    before the merge would name `payment_term`, which `extract/base.py` then discards.
    """

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        llm = _ScriptedLLM()
        content = S1.run_stage1(view(), llm, knobs(), seed="t",
                               scan_chars=SCAN)
        write_artefact(d / "measurables.json", stage=1, content=content)
        measurables = read_artefact(d / "measurables.json", expect_stage=1)

        tmpl_out = S2.run_stage2(measurables, mode="export", out_dir=d,
                                 reviews_path=d / "answers.template.json")
        tmpl = json.loads(Path(tmpl_out["template_path"]).read_text())
        answers = {qid: {"value": row["_default_if_declined"]}
                   for qid, row in tmpl["answers"].items()}
        answers["merge_types:note_types"] = {"value": [["delivery_term", "payment_term"]]}
        (d / "answers.json").write_text(json.dumps({"answers": answers}))
        S2.run_stage2(measurables, mode="apply", out_dir=d, reviews_path=d / "answers.json")
        rulings = read_artefact(d / "rulings.json", expect_stage=2)

        S3.run_stage3(measurables, rulings, llm, out_dir=d)
        handoff = read_artefact(d / "handoff.json", expect_stage=3)
        cls.s4 = S4.run_stage4(handoff, out_dir=d / "profile",
                               upstream={"measurables": measurables, "rulings": rulings})
        cls.profile = json.loads(Path(cls.s4["profile_path"]).read_text())
        cls.handoff = handoff

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_merged_away_type_is_in_no_prompt_and_in_no_list(self):
        self.assertEqual(self.profile["note_types"], ["delivery_term"])
        self.assertEqual(sorted(self.profile["entity_types"]), ["counterparty", "vessel"],
                         "one answer moved one leaf")
        blob = json.dumps([*(g["extract_prompt"] for g in self.profile["genres"]),
                           self.profile["extract_prompt_generic"]])
        self.assertNotIn("payment_term", blob)
        self.assertIn("delivery_term", blob)

    def test_the_profile_still_round_trips_and_the_action_is_on_the_record(self):
        self.assertTrue(self.s4["round_trip_clean"])
        act = next(a for a in self.handoff["content"]["reconciliation"]["actions"]
                   if a["rule"] == "note_types_merged_by_ruling")
        self.assertEqual(act["survivor"], "delivery_term")
        self.assertEqual(act["merged_away"], ["payment_term"])
        self.assertIn("cannot be unioned", act["not_summed"])

    def test_the_version_moves_because_the_declared_types_moved(self):
        """A merge changes what the profile declares, so it mints a new version."""
        unmerged = copy.deepcopy(self.handoff)
        unmerged["content"]["profile"]["note_types"] = ["delivery_term", "payment_term"]
        self.assertNotEqual(S4.build_profile(unmerged)["version"], self.s4["version"])


# =============================================================================== the CLI

class TestCommands(unittest.TestCase):
    """Four commands, one per stage, named so the order reads off `--help`."""

    def test_the_four_chained_stages_are_registered(self):
        """Taken from the engine's parser.

        Asserted as a subset: `profile-fit`, `profile-knobs` and `profile-verify` sit beside the
        four and are not part of the chain. """
        self.assertLessEqual({"profile-assemble", "profile-decide", "profile-emit",
                              "profile-measure"}, set(profile_subparsers()))

    def test_each_command_takes_only_its_predecessors_output(self):
        opts = {name: {a.dest for a in p._actions}
                for name, p in profile_subparsers().items()}
        self.assertIn("measurables", opts["profile-decide"])
        self.assertNotIn("decided_by", opts["profile-decide"])
        self.assertNotIn("interactive", opts["profile-decide"])
        self.assertLessEqual({"measurables", "rulings"}, opts["profile-assemble"])
        self.assertIn("handoff", opts["profile-emit"])
        self.assertNotIn("authored_by", opts["profile-emit"])
        # Only a command that reads a knob may offer `--set`/`--prereg`; otherwise the command line
        # carries a value the artefact never records. Asked of the parser's dests.
        self.assertEqual(sorted(n for n, o in opts.items() if {"set", "prereg"} <= o),
                         ["profile-fit", "profile-measure"])
        self.assertNotIn("cfg", inspect.signature(S3.run_stage3).parameters)

    def test_the_budget_is_costed_from_a_measured_genre_count(self):
        """`round_budget` after P0, not a `plan()` before it, and no guessing flags."""
        b = S1.round_budget(knobs(), n_genres=2, n_docs=6, rounds=2)
        self.assertEqual(b["rounds_M"], 2)
        self.assertEqual(b["docs_per_round_N"], 6)
        self.assertEqual(b["round_calls"], b["calls_per_round"] * 2)
        self.assertGreater(b["consolidate_calls"], 0)
        self.assertFalse(hasattr(S1, "plan"))
        opts = {a.dest for a in self.stage1_parser()._actions}
        for gone in ("dry_run", "assume_genres", "assume_entity_types"):
            self.assertNotIn(gone, opts)

    def test_the_budget_does_not_count_prompts_the_run_will_skip(self):
        """The budget excludes optional prompts (P9, `date_rules.venues`) unless `--optional` is
        passed."""
        with_opt = S1.round_budget(knobs(), n_genres=10, n_docs=6, rounds=5,
                                   include_optional=True)
        without = S1.round_budget(knobs(), n_genres=10, n_docs=6, rounds=5,
                                  include_optional=False)
        self.assertEqual(with_opt["calls_per_round"], 38)
        self.assertEqual(without["calls_per_round"], 37)       # 7 corpus + 3 per genre
        # The gap is exactly the optional prompts, and it is corpus-shaped.
        self.assertEqual(LV.fanout_count(10, 0, include_optional=False)["genre_calls"],
                         LV.fanout_count(10, 0)["genre_calls"])

    def test_consolidation_is_costed_per_leaf_per_genre_not_per_leaf(self):
        """Consolidation fans out over the shortlist's `(leaf, group)` keys, so per-genre leaves
        cost one call per genre and the measurements cost none."""
        b = S1.round_budget(knobs(), n_genres=10, n_docs=6, rounds=5, include_optional=False)
        self.assertEqual(b["consolidate_calls"], b["calls_per_round"])
        self.assertGreater(b["consolidate_calls"], len(LV.MEASURABLE))
        # It moves with the genre count.
        b2 = S1.round_budget(knobs(), n_genres=2, n_docs=6, rounds=5, include_optional=False)
        self.assertLess(b2["consolidate_calls"], b["consolidate_calls"])
        # Declared an upper bound: a leaf below `min_stability` has no shortlist key at all.
        self.assertTrue(b["consolidate_is_upper_bound"])

    def test_the_grouping_source_is_induced_and_cannot_be_chosen(self):
        """The genre comes from induction, never from the corpus's labels; the artefact records how
        it grouped."""
        opts = {a.dest for a in self.stage1_parser()._actions}
        self.assertNotIn("grouping", opts)
        self.assertNotIn("grouping", inspect.signature(S1.run_stage1).parameters)
        self.assertFalse(hasattr(S1, "label_grouping"))
        content = S1.run_stage1(view(), _ScriptedLLM(), knobs(), seed="t", scan_chars=SCAN)
        self.assertEqual(content["config"]["grouping"], "induced")
        self.assertEqual(content["grouping"]["source"], "induced")

    def test_n_labelled_counts_documents_not_the_coarsening_map(self):
        """`n_labelled` counts documents; `label_map` is a map of label kinds and must not be
        used."""
        docs = tuple(DocRecord(doc_id=f"d{i}", text_path=f"d{i}.txt",
                               genre_label="letter" if i < 4 else None)
                     for i in range(6))
        snap = CorpusSnapshot(corpus_id="toy", docs=docs, source="stub",
                              label_map={"letter": "correspondence"})

        class _View:
            docs = ()

            def snapshot(self):
                return snap

        self.assertEqual(view_provenance(_View())["n_labelled"], 4)

    def test_the_knob_table_has_no_leftover_miner_filter(self):
        """No `wanted` variable appears in the handler. Comment lines are stripped first, so the
        check is on code only."""
        code = "\n".join(ln for ln in inspect.getsource(CLI._cmd_profile_knobs).splitlines()
                         if not ln.lstrip().startswith("#"))
        self.assertNotIn("wanted", code)

    def test_the_corpus_flags_have_one_name_each(self):
        """`--corpus` and `--corpus-root` are the only spellings; the old aliases are gone."""
        ap = self.stage1_parser()
        opt = {s: a.dest for a in ap._actions for s in a.option_strings}
        self.assertEqual(opt["--corpus"], "corpus")
        self.assertEqual(opt["--corpus-root"], "corpus_root")
        self.assertNotIn("--slices", opt)
        self.assertNotIn("--frozen-root", opt)

    def stage1_parser(self):
        return profile_parser("profile-measure")


# ====================================================== four guarded behaviours
#
# One class per behaviour. Each fails if the behaviour changes.
#
#   A  the leak verdict that decides is the interval one   (checks.verify_cue_like)
#   B  a `role` must be anchored in the regex's literals   (checks.role_anchor, stage3)
#   C  the resolver registry and the role-priority presets  (stage2, stage3 RULE 6)
#   D  the genre grain is bounded by the acceptance floor   (stage1.cluster_labels)


class TestLeakVerdictIsTheIntervalOne(unittest.TestCase):
    """A. `cues.py` computes two leak verdicts; the interval one acts.

    A foreign genre of 10 documents with one hit has a point leak rate of 0.10, above
    `REJECT_LEAK_RATE`, so the point-estimate `verdict` says reject. But 10 documents cannot
    distinguish 0.10 from 0.05, which is why `score_term` exempts genres below `MIN_LEAK_SUPPORT`
    from the interval decision. Pure statistics; no ekg needed.
    """

    TERM = "shipped on board"

    def rows(self):
        from ekg.adapt.contract import DocRecord
        obs = []
        for i in range(6):                                       # own genre: 6 of 6 hit
            obs.append((DocRecord(doc_id=f"own_{i}", text_path=""),
                        f"header\n{self.TERM} and other words\n", "own"))
        for i in range(10):                                      # foreign genre: 1 of 10 hits
            text = f"{self.TERM} quoted once\n" if i == 0 else "unrelated invoice text\n"
            obs.append((DocRecord(doc_id=f"other_{i}", text_path=""), text, "other"))
        return CK.verify_cue_like(
            terms=[self.TERM], target="own", observations=obs,
            genre_totals={"own": 6, "other": 10}, scan_chars=SCAN,
            cfg=knobs(**{"stats.min_support_docs": 5}), exposure="held_out")

    def test_the_two_verdicts_disagree_on_this_row(self):
        """The two verdicts disagree on this fixture; otherwise the test would prove nothing."""
        row = self.rows()[0]
        self.assertEqual(row["leak_verdict"], "REJECT")
        self.assertNotEqual(row["leak_verdict_lcb"], "REJECT")
        self.assertIn("other", row["leak_underpowered_genres"])
        self.assertEqual(row["worst_leak_rate"], 0.1)
        self.assertEqual(row["worst_leak_rate_lcb"], 0.0)

    def test_the_interval_verdict_governs_and_the_cue_is_admitted(self):
        """The same acceptance call on the point-estimate verdict rejects."""
        from ekg.adapt.accept import acceptance
        row = self.rows()[0]
        self.assertEqual(row["leak_verdict_governing"], "leak_verdict_lcb")
        self.assertTrue(row["accepted"],
                        f"the legacy point-estimate verdict decided this row: {row['verdict']}")
        legacy = acceptance(
            exposure="held_out", target_expected_present=True, own_docs=row["own_docs"],
            own_rate=row["own_rate"], lift=row["lift"], q=row["q"],
            leak_verdict=row["leak_verdict"], min_support_docs=5, fdr_q=0.01,
            min_lift=1.5, prediction_lift=2.0)
        self.assertEqual(legacy.outcome, "reject")
        self.assertIn("leak", legacy.reason)

    def test_both_verdicts_stay_on_the_row_so_the_gap_is_measurable(self):
        row = self.rows()[0]
        for key in ("leak_verdict", "worst_leak_rate", "leak_verdict_lcb",
                    "worst_leak_rate_lcb", "leak_rule", "leak_underpowered_genres"):
            self.assertIn(key, row)

    def test_a_powered_foreign_genre_still_rejects(self):
        """The leak test still rejects when it is powered; only its underpowered arm is exempt."""
        from ekg.adapt.contract import DocRecord
        obs = [(DocRecord(doc_id=f"own_{i}", text_path=""), f"{self.TERM}\n", "own")
               for i in range(8)]
        for i in range(40):                       # 40 foreign docs, 8 hits -> 0.20, powered
            text = f"{self.TERM}\n" if i < 8 else "nothing here\n"
            obs.append((DocRecord(doc_id=f"other_{i}", text_path=""), text, "other"))
        row = CK.verify_cue_like(terms=[self.TERM], target="own", observations=obs,
                                genre_totals={"own": 8, "other": 40}, scan_chars=SCAN,
                                cfg=knobs(**{"stats.min_support_docs": 5}),
                                exposure="held_out")[0]
        self.assertEqual(row["leak_verdict_lcb"], "REJECT")
        self.assertFalse(row["accepted"])
        self.assertIn("leak", row["verdict"]["reason"])


class TestRoleAnchoring(unittest.TestCase):
    """B. A `role` is a claim about which date this is; only literal text can carry it.

    Pure functions of the regex: every assertion is about regex syntax, not a corpus's vocabulary.
    """

    def test_a_bare_format_is_not_anchored(self):
        for regex in (r"(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})",
                      r"(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})",
                      r"(?P<month>\d{1,2})/(?P<day>\d{1,2})/(?P<year>\d{4})",
                      r"(?P<month>January|February|March)\s+(?P<year>\d{4})",
                      r"(?P<month>[A-Z][a-z]{2})\s+(?P<day>\d{1,2}),\s+(?P<year>\d{4})",
                      r"/(?P<year>\d{4})/"):
            with self.subTest(regex=regex):
                anch = CK.role_anchor(regex)
                self.assertFalse(anch["anchored"], anch)
                self.assertEqual(anch["anchor_tokens"], [])

    def test_a_month_name_is_not_an_anchor_but_a_label_is(self):
        self.assertTrue(CK.role_anchor(r"Approval\s+Date:\s*(?P<year>\d{4})")["anchored"])
        self.assertEqual(
            CK.role_anchor(r"(?i)last\s+update\s+posted:\s*(?P<year>\d{4})")["anchor_tokens"],
            ["last", "posted", "update"])

    def test_words_that_merely_start_like_a_month_are_still_anchors(self):
        """`approved` starts with `apr` and `decision` with `dec`, so months are matched exactly; a
        prefix rule would discard the words most likely to be the anchor."""
        for word in ("approved", "decision", "marched", "mayor", "january"):
            anch = CK.role_anchor(rf"{word}\s+(?P<year>\d{{4}})")
            with self.subTest(word=word):
                if word == "january":
                    self.assertFalse(anch["anchored"])
                    self.assertTrue(anch["months_only"])
                else:
                    self.assertEqual(anch["anchor_tokens"], [word])

    def test_a_path_year_role_is_entailed_by_the_leaf_it_came_from(self):
        """`DateRole.PATH_YEAR` is defined as a coarse year off a curated path, so the surface is
        the evidence. Derived from the engine's member names, not a local table."""
        roles = ["path_year", "event_date", "updated_at"]
        self.assertEqual(CK.surface_entailed_roles("date_rules.path_patterns", roles),
                         ["path_year"])
        self.assertEqual(CK.surface_entailed_roles("date_rules.content_patterns", roles), [])
        self.assertEqual(CK.surface_entailed_roles("date_rules.filename_patterns", roles), [])

    @needs_ekg
    def test_stage_3_drops_the_unearned_role_and_keeps_the_pattern(self):
        leaves = {"date_rules.content_patterns": {
            "outcome": "measured", "verifier": "t", "n_tested": 1, "n_accepted": 1,
            "entries": [{"value": ISO, "role": "event_date", "confidence": "high",
                         "precision_declared": "day", "accepted": True}]}}
        measurables = {"content": {"genres": [], "leaves": leaves}}
        rulings = {"content": {"rulings": {}, "signature": {}}}
        joined = S3.join(measurables, rulings)
        specs = joined["profile"]["date_rules"]["content_patterns"]
        self.assertEqual(len(specs), 1, "the PATTERN is kept: it finds real dates")
        self.assertNotIn("role", specs[0])
        self.assertEqual(specs[0]["confidence"], "high")
        prov = [v for k, v in joined["provenance"].items() if k.startswith("date_rules.content")]
        self.assertFalse(prov[0]["role_anchored"])
        dropped = prov[0]["dropped_fields"]
        self.assertEqual([d["field"] for d in dropped], ["date_role"])
        self.assertEqual(dropped[0]["proposed"], "event_date")

    @needs_ekg
    def test_an_anchored_role_survives_stage_3(self):
        anchored = r"Approval\s+Date:\s*(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
        leaves = {"date_rules.content_patterns": {
            "outcome": "measured", "verifier": "t", "n_tested": 1, "n_accepted": 1,
            "entries": [{"value": anchored, "role": "event_date", "accepted": True}]}}
        joined = S3.join({"content": {"genres": [], "leaves": leaves}},
                         {"content": {"rulings": {}, "signature": {}}})
        spec = joined["profile"]["date_rules"]["content_patterns"][0]
        self.assertEqual(spec["role"], "event_date")

    @needs_ekg
    def test_a_pattern_claiming_no_role_records_no_drop(self):
        leaves = {"date_rules.content_patterns": {
            "outcome": "measured", "verifier": "t", "n_tested": 1, "n_accepted": 1,
            "entries": [{"value": ISO, "accepted": True}]}}
        joined = S3.join({"content": {"genres": [], "leaves": leaves}},
                         {"content": {"rulings": {}, "signature": {}}})
        prov = [v for k, v in joined["provenance"].items() if k.startswith("date_rules.content")]
        self.assertIsNone(prov[0]["role_anchored"])
        self.assertNotIn("dropped_fields", prov[0])


@needs_ekg
class TestResolverRegistryAndPresets(unittest.TestCase):
    """C: the role-priority presets, and RULE 6 as a guard over hand-edits.

    Resolvers are outside the assay's scope (`leaves.py`, "Why resolvers are not a leaf"): the
    answer lives in `$EKG_VOCAB_DIR` on a host Stage 1 never sees, and a wrong answer makes
    `run_resolve` raise. RULE 6's coercions fire only on a hand-edited handoff, the one path by
    which a binding can reach a profile.
    """

    def setUp(self):
        from ekg.adapt.ports.profile import (engine_role_priority_presets,
                                             engine_vocabulary_registry)
        self.registry = engine_vocabulary_registry()
        self.presets = engine_role_priority_presets()

    def _questions(self, **over):
        from ekg.adapt.ports.profile import (engine_default_role_priority,
                                             engine_vocabularies)
        content = {"genres": [], "leaves": {"entity_types": {
            "outcome": "measured", "entries": [{"value": "indication", "accepted": True,
                                                "attested": ["asthma"], "n_attested": 1,
                                                "n_docs": 3, "n_held_out_docs": 2}]}}}
        kw = {"vocab": engine_vocabularies(),
              "default_role_priority": engine_default_role_priority(),
              "role_priority_presets": self.presets}
        kw.update(over)
        return {q["id"]: q for q in S2.build_questions(content, **kw)}

    def test_the_engine_ships_more_than_one_named_role_ordering(self):
        self.assertIn("engine_default", self.presets)
        self.assertGreater(len(self.presets), 1,
                           "VERSIONED_RECORD_ROLE_PRIORITY exists in ekg/core/profile.py and "
                           "Stage 2 never mentioned it")
        for name, order in self.presets.items():
            self.assertTrue(order, name)

    def test_a_preset_name_is_a_legal_answer_to_the_ranking(self):
        q = self._questions()["role_priority"]
        name = [k for k in self.presets if k != "engine_default"][0]
        got = S2.validate_answer(q, name, vocab={"date_role": q["options"]})
        self.assertEqual(got, self.presets[name])
        self.assertEqual(q["presets"][name], self.presets[name])

    def test_a_lone_token_that_is_not_a_preset_is_still_refused(self):
        q = self._questions()["role_priority"]
        with self.assertRaises(S2.Stage2Error):
            S2.validate_answer(q, "some_ordering_we_invented",
                               vocab={"date_role": q["options"]})

    def test_a_real_ranking_is_never_replaced_by_a_preset(self):
        q = self._questions()["role_priority"]
        two = q["options"][:2]
        self.assertEqual(S2.validate_answer(q, " ".join(two),
                                            vocab={"date_role": q["options"]}), two)

    def test_build_questions_takes_no_vocabulary_registry(self):
        """The parameter is absent from the signature, not merely unused."""
        import inspect
        params = inspect.signature(S2.build_questions).parameters
        self.assertNotIn("vocabulary_registry", params)
        self.assertEqual([p for p in params if "vocab" in p], ["vocab"],
                         "`vocab` is the enum vocabulary (authority/date_role), not the "
                         "controlled-vocabulary registry")
        self.assertNotIn("vocabulary:indication", self._questions())

    # -- Stage 3 RULE 6, a guard over hand-edits ------------------------------------
    def _profile(self, vocabulary: str, strategy: str) -> dict:
        return {"name": None, "entity_types": ["indication"], "note_types": [], "genres": [],
                "resolvers": [{"entity_type": "indication", "vocabulary": vocabulary,
                               "strategy": strategy}],
                "guard_token_pairs": [],
                "date_rules": {"path_patterns": [], "filename_patterns": [],
                               "content_patterns": [], "venues": []}}

    def _reconcile(self, profile, provenance=None):
        return S3.reconcile(profile, measurables={"content": {"leaves": {}}},
                            rulings_art={"content": {"rulings": {}}},
                            provenance=provenance if provenance is not None else {})

    def test_alias_with_a_controlled_strategy_is_coerced_and_needs_no_registry(self):
        """An `alias` binding is dead: `configs.get('alias')` is None in every deployment."""
        profile = self._profile("alias", "enum")
        prov = {"resolvers[indication].strategy": {"source": "measured"}}
        rec = self._reconcile(profile, prov)
        action = [a for a in rec["actions"]
                  if a["rule"] == "resolver_strategy_coerced_to_alias"][0]
        self.assertEqual(profile["resolvers"][0]["strategy"], "alias")
        self.assertEqual((action["was"], action["now"]), ("enum", "alias"))
        self.assertTrue(action["registry_independent"])
        self.assertEqual(prov["resolvers[indication].strategy"]["coerced_to_alias_from"], "enum")

    def test_a_registry_name_takes_the_registrys_strategy(self):
        """`load_vocabulary` branches on `config.strategy`, never on the binding's."""
        if not self.registry.get("readable"):
            self.skipTest("this checkout ships no vocabularies.yaml")
        wrong = {"tree": "rag", "rag": "tree"}
        pick = next(((n, s) for n, s in self.registry["strategies"].items() if s in wrong), None)
        if pick is None:
            self.skipTest("no registry vocabulary with a tree/rag strategy to disagree with")
        name, real = pick
        profile = self._profile(name, wrong[real])
        rec = self._reconcile(profile)
        action = [a for a in rec["actions"]
                  if a["rule"] == "resolver_strategy_taken_from_registry"][0]
        self.assertEqual(profile["resolvers"][0]["strategy"], real)
        self.assertEqual(action["vocabulary"], name)
        self.assertEqual(action["now"], real)

    def test_a_vocabulary_the_registry_does_not_have_is_flagged_and_not_rewritten(self):
        if not self.registry.get("readable"):
            self.skipTest("this checkout ships no vocabularies.yaml")
        profile = self._profile("a_registry_we_do_not_ship", "enum")
        rec = self._reconcile(profile)
        action = [a for a in rec["actions"]
                  if a["rule"] == "resolver_vocabulary_absent_from_registry"][0]
        self.assertFalse(action["changed"])
        self.assertEqual(profile["resolvers"][0]["strategy"], "enum",
                         "a deployment may pass its own config_path; the answer stands")
        self.assertEqual(rec["vocabulary_registry"]["readable"], True)

    def test_a_registry_name_whose_strategy_already_agrees_is_left_alone(self):
        if not self.registry.get("readable"):
            self.skipTest("this checkout ships no vocabularies.yaml")
        name, real = next(iter(self.registry["strategies"].items()))
        rec = self._reconcile(self._profile(name, real))
        self.assertEqual([a for a in rec["actions"] if a["rule"].startswith("resolver_strategy")],
                         [])

    def test_a_binding_with_no_provenance_is_flagged_as_hand_authored(self):
        """The assay measures no bindings, so an unprovenanced one was entered by hand."""
        rec = self._reconcile(self._profile("alias", "alias"))
        action = [a for a in rec["actions"]
                  if a["rule"] == "resolver_binding_is_hand_authored"][0]
        self.assertFalse(action["changed"])
        self.assertIn("$EKG_VOCAB_DIR", action["warning"])
        self.assertIn("FatalError", action["warning"])

    def test_a_binding_that_survives_coercion_is_flagged_as_able_to_halt_resolve(self):
        if not self.registry.get("readable"):
            self.skipTest("this checkout ships no vocabularies.yaml")
        name, real = next(iter(self.registry["strategies"].items()))
        profile = self._profile(name, real)
        prov = {"resolvers[indication].strategy": {"source": "operator"}}
        rec = self._reconcile(profile, prov)
        halt = [a for a in rec["actions"] if a["rule"] == "resolver_binding_can_halt_resolve"]
        self.assertEqual(len(halt), 1, rec["actions"])
        self.assertEqual(halt[0]["vocabulary"], name)
        self.assertIn("--allow-missing-vocab", halt[0]["mitigation"])
        self.assertTrue(prov["resolvers[indication].strategy"]["can_halt_resolve"])

    def test_a_binding_coerced_back_to_alias_cannot_halt_resolve(self):
        """RULE 6 (a) makes the file say what the engine does, and is never fatal."""
        rec = self._reconcile(self._profile("alias", "enum"))
        self.assertEqual([a for a in rec["actions"]
                          if a["rule"] == "resolver_binding_can_halt_resolve"], [])

    def test_an_unedited_stage_3_profile_never_enters_the_guard(self):
        """The guard is for hand-edits only: `join()` emits no bindings."""
        profile = {"name": None, "entity_types": ["indication"], "note_types": [], "genres": [],
                   "resolvers": [], "guard_token_pairs": [],
                   "date_rules": {"path_patterns": [], "filename_patterns": [],
                                  "content_patterns": [], "venues": []}}
        rec = self._reconcile(profile)
        self.assertEqual([a for a in rec["actions"] if a["rule"].startswith("resolver")], [])


class TestGenreGrainIsBoundedByTheEvidence(unittest.TestCase):
    """D. A cluster too small to be a genre is dropped, and the leak-power gap is disclosed.

    The size floor is a share (`adapt.min_genre_share`); these tests use the explicit `min_docs`
    override, the direct-caller path for testing the clustering itself. The share rule is tested
    in `TestTheGenreSetDoesNotGrowWithTheLabellingBudget`.

    Pure: `cluster_labels` needs no engine and no corpus, only labels.
    """

    def labels(self, sizes: Mapping[str, int]) -> dict:
        return {f"{name}_{i}": name.replace("_", " ")
                for name, n in sizes.items() for i in range(n)}

    def test_a_cluster_below_the_size_floor_cannot_verify_a_cue_so_it_is_not_a_genre(self):
        """Two 4-document genres, with the floor at 5."""
        labels = self.labels({"big_genre": 12, "small_genre": 4})
        info, groups = S1.cluster_labels(labels, max_genres=8, min_docs=5)
        self.assertEqual([c["genre"] for c in info["clusters"]], ["big_genre"])
        eb = info["evidence_budget"]
        self.assertEqual(eb["min_docs"], 5)
        self.assertEqual(eb["n_clusters_below_min_docs"], 1)
        self.assertEqual(eb["docs_lost_below_min_docs"], 4)
        self.assertEqual(eb["binding_constraint"], "min_genre_share")
        self.assertEqual({groups[f"small_genre_{i}"] for i in range(4)}, {"?"},
                         "the documents go to `?`, not into a neighbouring genre")
        self.assertEqual(info["n_unassigned"], 4)

    def test_the_old_floor_of_two_would_have_kept_it(self):
        """Same labels with a floor of 2: both genres are kept."""
        info, _ = S1.cluster_labels(self.labels({"big_genre": 12, "small_genre": 4}),
                                    max_genres=8, min_docs=2)
        self.assertEqual(len(info["clusters"]), 2)

    def test_max_genres_truncation_is_reported_with_the_documents_it_costs(self):
        info, _ = S1.cluster_labels(
            self.labels({"a_genre": 9, "b_genre": 8, "c_genre": 7}), max_genres=2, min_docs=5)
        eb = info["evidence_budget"]
        self.assertEqual([c["genre"] for c in info["clusters"]], ["a_genre", "b_genre"])
        self.assertEqual(eb["binding_constraint"], "max_genres")
        self.assertEqual([t["n_docs"] for t in eb["clusters_truncated_by_cap"]], [7])
        self.assertEqual(eb["docs_lost_to_the_cap"], 7)

    def test_leak_power_is_disclosed_and_never_enforced(self):
        from ekg.adapt.audit.cues import MIN_LEAK_SUPPORT
        sizes = {"a_genre": 10, "b_genre": 9, "c_genre": 8}
        info, _ = S1.cluster_labels(self.labels(sizes), max_genres=8, min_docs=5)
        eb = info["evidence_budget"]
        self.assertEqual(len(info["clusters"]), 3, "the disclosure must not drop a genre")
        self.assertEqual(eb["leak_support_threshold"], MIN_LEAK_SUPPORT)
        self.assertEqual([g["genre"] for g in eb["genres_underpowered_for_leak"]],
                         ["a_genre", "b_genre", "c_genre"])
        self.assertEqual(eb["genres_supported_at_leak_power"], 27 // MIN_LEAK_SUPPORT)
        # The advice is more labelled documents, never "declare fewer genres": the corpus decides
        # how many kinds it holds; the sample size only decides how well each is measured.
        self.assertIn("adapt.grouping_docs", eb["recommendation"])
        self.assertNotIn("--set adapt.max_genres=", eb["recommendation"])

    def test_a_powered_grain_says_so_instead(self):
        from ekg.adapt.audit.cues import MIN_LEAK_SUPPORT
        info, _ = S1.cluster_labels(self.labels({"a_genre": MIN_LEAK_SUPPORT,
                                                 "b_genre": MIN_LEAK_SUPPORT}),
                                    max_genres=8, min_docs=5)
        eb = info["evidence_budget"]
        self.assertEqual(eb["genres_underpowered_for_leak"], [])
        self.assertNotIn("adapt.max_genres", eb["recommendation"])
        self.assertEqual(eb["binding_constraint"], "nothing")

    @needs_ekg
    def test_stage_1_takes_the_floor_from_the_knob_and_not_from_a_literal(self):
        llm = _ScriptedLLM()
        content = S1.run_stage1(view(), llm, knobs(**{"adapt.min_genre_share": 0.5}),
                               seed="t", scan_chars=SCAN)
        eb = content["grouping"]["evidence_budget"]
        self.assertEqual(eb["min_genre_share"], 0.5)
        self.assertEqual(eb["min_docs"], 5, "half of the 10-document fixture")
        self.assertEqual(eb["clusters_qualifying"], 2, "both fixture genres have 5 documents")
        self.assertEqual(content["genres"], [BOL, INV])

    @needs_ekg
    def test_the_acceptance_floor_no_longer_decides_which_genres_exist(self):
        """`stats.min_support_docs` is an acceptance knob and does not gate genre existence.

        Raising it past every fixture genre's size leaves the genre set alone.
        """
        content = S1.run_stage1(view(), _ScriptedLLM(), knobs(**{"stats.min_support_docs": 9}),
                               seed="t", scan_chars=SCAN)
        self.assertEqual(content["genres"], [BOL, INV])
        self.assertEqual(content["grouping"]["evidence_budget"]["binding_constraint"], "nothing")


class TestTheGenreSetDoesNotGrowWithTheLabellingBudget(unittest.TestCase):
    """The size floor is a share of the labelled sample, not a document count.

    A fixed count would lower the bar as the labelling budget grows, so label-granularity noise
    would become genres just because the sample got bigger. The corpus decides how many kinds of
    document it contains; the sample size decides how well each one is measured.
    """

    #: One corpus composition: 60% / 30% / 8% / 2%. The 2% kind is below the 2.5% floor at any
    #: sample size, so it stays out as the sample scales.
    MIX = ((60, "alpha_genre"), (30, "beta_genre"), (8, "gamma_genre"), (2, "delta_genre"))

    def labels(self, n_total: int) -> dict:
        out = {}
        for pct, name in self.MIX:
            for i in range(n_total * pct // 100):
                out[f"{name}_{i}"] = name.replace("_", " ")
        return out

    def test_two_and_a_half_percent_of_two_hundred_is_five_documents(self):
        """The default share equals a 5-document floor at 200 labelled documents."""
        info, _ = S1.cluster_labels(self.labels(200), max_genres=12)
        eb = info["evidence_budget"]
        self.assertEqual(eb["n_labelled"], 200)
        self.assertEqual(eb["min_genre_share"], 0.025)
        self.assertEqual(eb["min_docs"], 5)

    def test_the_same_composition_yields_the_same_genres_at_two_hundred_and_at_five_hundred(self):
        small, _ = S1.cluster_labels(self.labels(200), max_genres=12)
        large, _ = S1.cluster_labels(self.labels(500), max_genres=12)
        self.assertEqual([c["genre"] for c in small["clusters"]],
                         ["alpha_genre", "beta_genre", "gamma_genre"])
        self.assertEqual([c["genre"] for c in large["clusters"]],
                         [c["genre"] for c in small["clusters"]],
                         "2.5x the labelling budget, same corpus, same genre set")
        self.assertEqual(large["evidence_budget"]["min_docs"], 13, "ceil(2.5% of 500)")
        self.assertEqual(large["evidence_budget"]["binding_constraint"], "min_genre_share")

    def test_the_old_absolute_floor_would_have_minted_a_genre_out_of_the_bigger_sample(self):
        """10 documents clear a 5-document floor but not 2.5% of 500."""
        labels = self.labels(500)
        old, _ = S1.cluster_labels(labels, max_genres=12, min_docs=5)
        new, _ = S1.cluster_labels(labels, max_genres=12)
        self.assertIn("delta_genre", [c["genre"] for c in old["clusters"]])
        self.assertNotIn("delta_genre", [c["genre"] for c in new["clusters"]])
        self.assertEqual(len(old["clusters"]) - len(new["clusters"]), 1)

    def test_the_floor_is_never_zero_on_a_tiny_sample(self):
        """`max(1, ...)`: 2.5% of 8 rounds to nothing, and a vacuous gate is a bug."""
        info, _ = S1.cluster_labels({f"d{i}": ("one kind" if i else "other kind")
                                     for i in range(8)}, max_genres=12)
        self.assertEqual(info["evidence_budget"]["min_docs"], 1)
        self.assertEqual(len(info["clusters"]), 2, "nothing is dropped, but the gate still exists")


# ============================================== the fit check on a grown corpus
#
# Two numbers at zero model calls: how many documents the bound profile cannot place, and how
# many of its declared cues this corpus would no longer admit. The analysis is Stage 1's own
# function, an unplaced document is excluded rather than guessed at, and nothing is written.


class _FitPort:
    """A `ScoringPort` double: the genre comes from a plan, so no engine and no model.

    The arithmetic tests check how `fit_check` treats a decision; a real scorer would make each
    case depend on `pharma`'s cue library. The ekg-backed test below covers the real port.
    """

    origin = "test double (no engine)"

    def __init__(self, plan: dict) -> None:
        self._plan = plan
        self.n_decide = 0

    def decide(self, text, doc):
        self.n_decide += 1
        genre, low, reason = self._plan[doc.doc_id]
        return Decision(genre, 0.0 if low else 0.9, low, reason, {})


def _fit_snapshot(genres) -> ProfileSnapshot:
    return ProfileSnapshot(
        name="fixture", version="a1-fixture", entity_types=(), note_types=(),
        genres=tuple(genres), cue_scan_chars=SCAN,
        source="test fixture (no engine)")


def _fit_genre(name, declared, *, engine_extra=()) -> GenreSnapshot:
    """`cues` is the engine's union, `declared_cues` the profile's own, as `ports/` builds it."""
    return GenreSnapshot(name=name, authority="unverified",
                         cues=tuple(declared) + tuple(engine_extra),
                         filename_tokens=(), declared_cues=tuple(declared))


class TestProfileFit(unittest.TestCase):
    """The corpus half: 8 posters, 8 press releases, one of each unreadable in its own way."""

    def setUp(self):
        texts, plan = {}, {}
        for i in range(8):
            texts[f"pos_{i}"] = (f"Poster session {i}. Presented at the annual meeting. "
                                f"Interim results are shown in Figure 1.")
            plan[f"pos_{i}"] = ("poster", False, None)
            texts[f"pre_{i}"] = (f"Press release {i}. The company today announced topline "
                                 f"results. Interim results are described below.")
            plan[f"pre_{i}"] = ("press", False, None)
        texts["amb_1"] = "A short memorandum about nothing in particular."
        plan["amb_1"] = ("poster", True, None)                 # below threshold: unplaced
        texts["blank_1"] = "   "
        plan["blank_1"] = (None, True, "empty_text_layer")     # the engine's short circuit
        self.view = MemoryView(texts)
        self.port = _FitPort(plan)
        self.snapshot = _fit_snapshot([
            # `poster session` is in every poster and no press release; `interim results` is in
            # both, so it does not identify the genre; the last is dead.
            _fit_genre("poster", ("poster session", "interim results",
                                  "marketing authorisation"),
                       engine_extra=("conference poster",)),
            _fit_genre("press", ("today announced",)),
            _fit_genre("tracker", ("line item",)),             # no document lands here
            # No declared cue at all: scored entirely by the engine's library.
            _fit_genre("deck", (), engine_extra=("agenda", "next steps")),
        ])

    def fit(self, **kw):
        return FIT.fit_check(self.view, self.snapshot, self.port, knobs(), **kw)

    def test_a_concentrated_cue_is_admitted_and_a_dead_one_is_not(self):
        res = self.fit()
        poster = res["cues"]["by_genre"]["poster"]
        self.assertEqual(poster["admitted"], ["poster session"])
        rejected = {r["value"]: r for r in poster["rejected"]}
        self.assertEqual(sorted(rejected), ["interim results", "marketing authorisation"])
        # The two rejections are different findings and read differently.
        self.assertEqual(rejected["marketing authorisation"]["own_docs"], 0)
        self.assertIn("support 0 <", rejected["marketing authorisation"]["reason"])
        self.assertEqual(rejected["interim results"]["own_docs"], 8)
        self.assertLess(rejected["interim results"]["lift"], 1.5)

    def test_the_headline_counts_add_up_to_the_declared_total(self):
        c = self.fit()["cues"]
        self.assertEqual(c["n_declared"], 5)
        self.assertEqual(c["n_admitted"] + c["n_rejected"] + c["n_untestable"], c["n_declared"])
        self.assertEqual(c["n_untestable"], 1, "`tracker` has no document to measure against")

    def test_an_unplaced_document_is_counted_and_never_scored_under_its_best_guess(self):
        """`amb_1`'s best guess is `poster`, but the engine would escalate it to a model, so it is
        excluded, as `measure_and_verify` treats an ungrouped document."""
        res = self.fit()
        d = res["documents"]
        self.assertEqual((d["n"], d["placed"], d["low_confidence"], d["empty_text"]),
                         (18, 16, 1, 1))
        self.assertEqual(d["by_genre"], {"poster": 8, "press": 8})

    def test_empty_text_is_counted_apart_from_an_ambiguous_genre(self):
        """Nothing to classify and an unclear genre are reported as different problems, so the
        review queue stays triageable."""
        d = self.fit()["documents"]
        self.assertEqual(d["empty_text"], 1)
        self.assertEqual(d["low_confidence"], 1)

    def test_a_genre_with_no_placed_document_is_untestable_not_failing(self):
        e = self.fit()["cues"]["by_genre"]["tracker"]
        self.assertFalse(e["testable"])
        self.assertEqual((e["admitted"], e["rejected"]), ([], []))
        self.assertIn("denominator", e["why_untestable"])

    def test_a_genre_the_profile_declares_nothing_for_is_listed_not_dropped(self):
        """A genre that declares no cue is listed as untestable rather than dropped."""
        e = self.fit()["cues"]["by_genre"]["deck"]
        self.assertEqual((e["n_declared"], e["n_engine_added"]), (0, 2))
        self.assertFalse(e["testable"])
        self.assertIn("built-in library", e["why_untestable"])

    def test_the_engine_s_own_cues_are_counted_and_not_tested(self):
        """A cue from the engine's library, not the profile, is not tested: no profile edit can
        remove it."""
        poster = self.fit()["cues"]["by_genre"]["poster"]
        self.assertEqual(poster["n_engine_added"], 1)
        self.assertEqual(poster["n_declared"], 3)
        tested = set(poster["admitted"]) | {r["value"] for r in poster["rejected"]}
        self.assertNotIn("conference poster", tested)

    def test_the_verdicts_come_from_stage_1s_own_function(self):
        """The fit check and Stage 1 use the same frozen analysis, so their verdicts are
        comparable."""
        self.assertIs(FIT.verify_cue_like, CK.verify_cue_like)
        self.assertEqual(self.fit()["exposure"], "sampled",
                         "the rung Stage 1 verifies cues at; see the module docstring")

    def test_there_is_no_model_and_no_artefact(self):
        res = self.fit()
        self.assertNotIn("llm", inspect.signature(FIT.fit_check).parameters)
        for key in ("digest", "path", "stage", "content"):
            self.assertNotIn(key, res)
        src = Path(FIT.__file__).read_text()
        for writer in ("write_artefact", "build_llm", "content_digest"):
            self.assertNotIn(writer, src)

    def test_every_document_is_read_once(self):
        """The corpus is read once, not once per genre; the check runs after every ingest batch."""
        self.fit()
        self.assertEqual(self.port.n_decide, 18)

    def test_it_states_what_it_cannot_tell_you(self):
        res = self.fit()
        joined = " ".join(res["limits"])
        for claim in ("DETERMINISTIC-LAYER", "exposure=sampled", "DECLARED",
                      "filename_tokens", "namespaces"):
            self.assertIn(claim, joined)


class TestFitWarnings(unittest.TestCase):
    """The counts become a plain warning when they say the profile may not describe the corpus."""

    def test_a_fitting_corpus_raises_no_warning(self):
        t = TestProfileFit()
        t.setUp()
        self.assertEqual(t.fit()["warnings"], [])

    def test_a_document_placed_by_prior_alone_is_flagged(self):
        """One document placed as a poster by a prior alone, matching none of the poster
        genre's cues, with no cue admissible at one document."""
        view = MemoryView({"deck_1": "Monthly Competitive Intelligence Report. Newsflow. "
                                     "Catalysts this month. Trial timelines."})
        port = _FitPort({"deck_1": ("poster", False, None)})
        snapshot = _fit_snapshot([_fit_genre("poster", ("poster session", "presented at")),
                                  _fit_genre("press", ("today announced",))])
        res = FIT.fit_check(view, snapshot, port, knobs())
        self.assertEqual(res["documents"]["placed_without_cue"], 1)
        joined = " ".join(res["warnings"])
        self.assertIn("1 of 1 placed document(s) contain none of their genre's declared cues", joined)
        self.assertIn("no cue can be admitted", joined)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            FIT.report_fit(res)
        self.assertIn("  ! 1 of 1 placed", out.getvalue())


class TestFitQuarantineQueue(unittest.TestCase):
    """The store half: which quarantined documents a profile change could actually admit."""

    QUEUE = {"store": "/tmp/s.sqlite", "n_quarantined": 74,
             "by_stage_reason": [{"stage": "ingest", "reason": "low_confidence_genre", "n": 59},
                                 {"stage": "ingest", "reason": "decode_fail", "n": 4},
                                 {"stage": "ingest", "reason": "decode_timeout", "n": 11}]}

    def test_only_the_ambiguous_genre_reason_is_actionable(self):
        """Only the ambiguous-genre reason counts as actionable; decoder drops are not a profile
        gap."""
        self.assertEqual(FIT.profile_reason_count(self.QUEUE), 59)

    def test_no_store_means_no_claim(self):
        self.assertEqual(FIT.profile_reason_count(None), 0)
        self.assertEqual(FIT.profile_reason_count({"by_stage_reason": []}), 0)

    def test_the_report_marks_the_actionable_count_and_names_the_rest(self):
        res = {"profile": {"name": "p", "version": "v"}, "engine": "e", "scan_chars": SCAN,
               "documents": {"n": 1, "placed": 1, "low_confidence": 0, "empty_text": 0,
                             "unreadable": 0, "by_genre": {"poster": 1}},
               "cues": {"n_declared": 0, "n_admitted": 0, "n_rejected": 0, "n_untestable": 0,
                        "by_genre": {}},
               "quarantine": self.QUEUE, "limits": ["a stated limit"], "min_support_docs": 5}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertLogs("ekg.adapt.fit", "INFO") as log:
            FIT.report_fit(res)
        out, logged = buf.getvalue(), "\n".join(log.output)
        # stdout is the two numbers: the queue total and the actionable share.
        self.assertIn("store queue 74 quarantined, 59 a profile change could admit", out)
        self.assertEqual(1, len(out.strip().splitlines()))
        # The reason-by-reason breakdown and the stated limits are logged.
        self.assertIn("★ ingest/low_confidence_genre: 59", logged)
        self.assertIn("decode_timeout: 11", logged)
        self.assertIn("a stated limit", logged)
        # The count is an upper bound: admitting any document needs a cue that clears the support
        # floor, so the floor is stated where the count is read.
        self.assertIn("stats.min_support_docs=5", logged)

    def test_an_unreadable_store_is_reported_and_the_corpus_half_still_runs(self):
        """A warning, so it reaches an operator who configured no logging."""
        args = argparse.Namespace(store="/nonexistent/store.sqlite")
        with self.assertLogs("ekg.cli", "WARNING") as log:
            self.assertIsNone(CLI._profile_quarantine(args))
        self.assertIn("store queue not read", "\n".join(log.output))

    def test_no_store_named_is_silent(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertNoLogs("ekg.cli"):
            self.assertIsNone(CLI._profile_quarantine(argparse.Namespace(store=None)))
        self.assertEqual(buf.getvalue(), "")


class TestFitCommandSurface(unittest.TestCase):
    """Where the command lives determines what it can read."""

    def parser(self):
        return profile_parser("profile-fit")

    def test_no_module_of_the_four_stages_can_reach_the_incumbent_profile(self):
        """`profile-fit` reads the bound profile; the chained four cannot.

        All of `stages/` is scanned, so a `bind_profile` import cannot enter through any of them.
        """
        for mod in sorted(Path(S1.__file__).parent.glob("*.py")):
            src = mod.read_text()
            for token in ("bind_profile", "load_profile_snapshot", "snapshot_from_profile"):
                self.assertNotIn(token, src, f"{mod.name} must not reach the incumbent profile")

    def test_the_engine_cli_registers_it_beside_the_stages(self):
        """End to end through `sagekg --help`, not a rebuilt parser.

        `profile-knobs`/`profile-verify` carry the prefix because bare `knobs`/`verify` would claim
        the whole engine's.
        """
        from ekg import cli as ENGINE
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit):
            ENGINE.main(["--help"])
        out = buf.getvalue()
        for cmd in ("profile-measure", "profile-decide", "profile-assemble", "profile-emit",
                    "profile-fit", "profile-knobs", "profile-verify"):
            self.assertIn(cmd, out)
        self.assertNotIn("\n    knobs", out)

    def test_the_assay_subcommands_dispatch_through_the_engines_own_main(self):
        """One dispatch table for all eighteen commands, engine and assay alike.

        Driven end to end, because a parser that registers and dispatches nowhere passes a `--help`
        assertion.
        """
        from ekg.adapt import verify as VERIFY
        seen = []

        def fake(json_out=None):
            seen.append(json_out)
            return 7

        with mock.patch.object(VERIFY, "main", fake):
            rc = CLI.main(["profile-verify", "--out", "/tmp/nowhere.json"])
        self.assertEqual((rc, seen), (7, ["/tmp/nowhere.json"]))

    def test_it_offers_the_knob_flags_because_it_reads_knobs(self):
        """`profile-fit` offers no `--set`/`--prereg`: it reads no knob, and a check at other
        thresholds would compare different standards of evidence."""
        dests = {a.dest for a in self.parser()._actions}
        self.assertLessEqual({"set", "prereg", "profile", "store", "verbose"}, dests)
        self.assertIn("verify_cue_like", Path(FIT.__file__).read_text(),
                      "the knobs are read by this call and nowhere else")

    def test_the_profile_flag_takes_a_name_or_a_path(self):
        p = self.parser()
        self.assertEqual(p.parse_args([]).profile, "drug_regulatory_review")
        self.assertEqual(p.parse_args(["--profile", "out/x@a1.json"]).profile, "out/x@a1.json")


@needs_ekg
class TestFitAgainstTheShippedProfile(unittest.TestCase):
    """The same check driven by the real classifier and the real shelf."""

    def setUp(self):
        from ekg.adapt.ports.classifier import EkgScoringPort
        from ekg.adapt.ports.profile import bind_profile, snapshot_from_profile
        self.profile = bind_profile("pharma")
        self.snapshot = snapshot_from_profile(self.profile)
        self.port = EkgScoringPort(self.profile)
        self.view = MemoryView({
            f"d_{i}": ("Poster session. Presented at the annual meeting of the society. "
                       "Interim analysis of the phase 3 trial. Figure 1 shows overall "
                       "survival by treatment arm. " * 4)
            for i in range(6)})

    def test_it_runs_with_no_model_call_and_places_documents(self):
        res = FIT.fit_check(self.view, self.snapshot, self.port, knobs())
        d = res["documents"]
        self.assertEqual(d["n"], 6)
        self.assertEqual(d["placed"] + d["low_confidence"] + d["empty_text"], 6)
        self.assertIn("deterministic layer only", res["engine"])

    def test_the_denominator_is_the_profile_s_own_cues_not_the_engine_s_union(self):
        res = FIT.fit_check(self.view, self.snapshot, self.port, knobs())
        declared = sum(len(set(g.declared_cues)) for g in self.snapshot.genres)
        self.assertEqual(res["cues"]["n_declared"], declared)
        added = sum(e["n_engine_added"] for e in res["cues"]["by_genre"].values())
        self.assertGreater(added, 0, "the engine unions in its own library; that must be visible")

    def test_a_shelf_name_and_a_file_path_reach_the_same_profile(self):
        from ekg.adapt.ports.profile import bind_profile
        from ekg.profiles import _SEEDS
        by_path = bind_profile(str(_SEEDS["pharma"]))
        self.assertEqual(by_path.version, self.profile.version)
        with self.assertRaises(KeyError):
            bind_profile("no_such_profile")
        with self.assertRaises(ValueError):
            bind_profile("/nonexistent/profile.json")


@needs_ekg
class TestQuarantineCountsAreReadOnly(unittest.TestCase):

    def counts(self, rows):
        from ekg.core import JournalStatus
        from ekg.store import SqliteStore
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "store.sqlite"
            store = SqliteStore(path)
            for doc_id, stage, reason in rows:
                store.set_journal(doc_id, stage, JournalStatus.QUARANTINED, reason=reason)
            store.close()
            from ekg.adapt.ports.store import quarantine_counts
            counts = quarantine_counts(path)
            store = SqliteStore(path)
            try:
                # A read that opened a run would leave a `runs` row; the fit check leaves none.
                n_runs = len(store._conn.execute("SELECT * FROM runs").fetchall())
                n_journal = len(store.list_journal())
            finally:
                store.close()
        return counts, n_runs, n_journal

    def test_it_counts_by_stage_and_reason(self):
        counts, _, _ = self.counts([("a", "ingest", "low_confidence_genre"),
                                    ("b", "ingest", "low_confidence_genre"),
                                    ("c", "ingest", "decode_fail")])
        self.assertEqual(counts, {("ingest", "low_confidence_genre"): 2,
                                  ("ingest", "decode_fail"): 1})

    def test_reading_the_queue_writes_nothing(self):
        _, n_runs, n_journal = self.counts([("a", "ingest", "low_confidence_genre")])
        self.assertEqual((n_runs, n_journal), (0, 1))

    def test_a_missing_store_is_not_created(self):
        from ekg.adapt.ports.store import quarantine_counts
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nope.sqlite"
            with self.assertRaises(FileNotFoundError):
                quarantine_counts(missing)
            self.assertFalse(missing.exists())


class TestWhatARunPersistsHangsOffAConfiguredRoot(unittest.TestCase):
    """No CWD-relative default with a version number in it, and no CWD dot-directory."""

    def parser(self):
        return CLI._build_parser(), profile_parser("profile-measure")

    def test_measure_requires_an_out_directory(self):
        _, m = self.parser()
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                m.parse_args([])
        self.assertEqual(m.parse_args(["--out", "RUNS"]).out, "RUNS")

    def test_the_run_directory_is_per_corpus_only_where_two_corpora_can_collide(self):
        """`--corpus a,b --out RUNS` needs a per-corpus level; under `--project` the artefacts go
        straight into `--out`."""
        from ekg.cli import _profile_run_dir as _run_dir
        with tempfile.TemporaryDirectory() as td:
            got = _run_dir(f"{td}/RUNS", "c1", per_corpus=True)
            self.assertEqual(got, Path(td) / "RUNS" / "c1")
            self.assertTrue(got.is_dir())
            flat = _run_dir(f"{td}/RUNS", "c1", per_corpus=False)
            self.assertEqual(flat, Path(td) / "RUNS")
            self.assertTrue(flat.is_dir())

    def test_the_cassette_defaults_under_the_engine_data_root(self):
        import argparse

        from ekg.cli import _profile_cassette as _cassette
        args = argparse.Namespace(cassette=None)
        with mock.patch.dict(os.environ, {"EKG_DATA_DIR": "/d"}, clear=True):
            self.assertEqual(_cassette(args), Path("/d/adapt/cassettes"))
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_cassette(args), Path("data/kb/adapt/cassettes"))
        self.assertEqual(_cassette(argparse.Namespace(cassette="C")), Path("C"))

    def test_the_cassette_is_not_inside_the_run_directory(self):
        """Replay works across runs: the keys are corpus-independent and the store is flat."""
        import argparse

        from ekg.cli import _profile_cassette as _cassette
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertNotIn("RUNS", str(_cassette(argparse.Namespace(cassette=None, out="RUNS"))))


class TestTheCorpusRootComesFromTheEnvironment(unittest.TestCase):
    """`$EKG_SOURCES_DIR`, the variable the engine already resolves a corpus from.

    There is no hard-coded corpus root. The command takes no `--project`, so it uses the
    project-agnostic variable.
    """

    def args(self, **kw):
        base = dict(project=None, folder=None, corpus=None, corpus_root=None, max_docs=None)
        return argparse.Namespace(**{**base, **kw})

    def test_a_named_corpus_with_no_root_anywhere_is_an_error_naming_both_ways(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit) as e:
                list(CLI._profile_views(self.args(corpus="c")))
        self.assertIn("--corpus-root", str(e.exception))
        self.assertIn("EKG_SOURCES_DIR", str(e.exception))

    def test_the_root_falls_back_to_the_configured_sources_dir(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"EKG_SOURCES_DIR": td}, clear=True):
                self.assertEqual(CLI._profile_root(self.args()), Path(td))
                self.assertEqual(CLI._profile_root(self.args(corpus_root="/elsewhere")), Path("/elsewhere"))

    def test_the_value_is_expanded_like_the_engine_expands_it(self):
        with mock.patch.dict(os.environ, {"EKG_SOURCES_DIR": "$HOME/c", "HOME": "/h"}, clear=True):
            self.assertEqual(CLI._profile_root(self.args()), Path("/h/c"))

    def test_with_no_flags_the_corpus_is_the_one_this_workspace_ingests(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "public_ctgov_fda"
            (root).mkdir()
            (root / "a.txt").write_text("x")
            with mock.patch.dict(os.environ, {"EKG_SOURCES_DIR": str(root)}, clear=True):
                got = list(CLI._profile_views(self.args()))
        self.assertEqual([n for n, _ in got], ["public_ctgov_fda"])
        # The id is the engine's (`decode.source._stable_doc_id`): ingest gives the same file under
        # the same root this id in `sources.doc_id`, so a `--store` journal row joins to the store.
        from ekg.decode.source import _stable_doc_id
        self.assertEqual([d.doc_id for d in got[0][1].docs], [_stable_doc_id("a.txt")])

    def test_with_no_flags_and_no_configured_corpus_it_says_what_to_set(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit) as e:
                list(CLI._profile_views(self.args()))
        for expected in ("--folder", "--corpus", "EKG_SOURCES_DIR"):
            self.assertIn(expected, str(e.exception))

    def test_no_module_in_the_package_holds_an_absolute_path_constant(self):
        root = Path(FIT.__file__).parent          # the assay package; `CLI` is the engine's
        offenders = [f"{p.relative_to(root)}:{i}"
                     for p in sorted(root.rglob("*.py"))
                     for i, ln in enumerate(p.read_text().splitlines(), 1)
                     if '= Path("/' in ln and not ln.lstrip().startswith("#")]
        self.assertEqual(offenders, [])


class TestACorpusIsReadThroughTheEnginesOwnLayer(unittest.TestCase):
    """`ports/sources.py`: the assay enumerates and decodes with the engine's two layers.

    A PDF corpus is read, and document ids are the engine's.
    """

    def corpus(self, tmp: Path, **kw):
        (tmp / "sub").mkdir()
        (tmp / "a.txt").write_text("Informed consent form, version 2.")
        (tmp / "sub" / "b.md").write_text("# Deck\n\nQ3 results.")
        (tmp / "c.pdf").write_bytes(b"%PDF-1.4 never decoded in this test")
        (tmp / "notes.doc").write_text("legacy")     # not a document to this engine
        from ekg.adapt.ports.sources import load_sources
        return load_sources(tmp, **kw)

    def test_the_document_set_is_the_one_ingest_would_enumerate(self):
        """`discover()`, so `.pdf` is in and `.doc` (claimed by no engine decoder) is out."""
        with tempfile.TemporaryDirectory() as td:
            snap, _ = self.corpus(Path(td))
        self.assertEqual([d.extra["rel_path"] for d in snap.docs],
                         ["a.txt", "c.pdf", "sub/b.md"])

    def test_the_filename_and_the_format_are_carried_which_is_why_this_port_exists(self):
        """Each record carries the filename and format, which the classifier scores."""
        with tempfile.TemporaryDirectory() as td:
            snap, _ = self.corpus(Path(td))
        self.assertEqual([d.filename for d in snap.docs], ["a.txt", "c.pdf", "b.md"])
        self.assertEqual([d.fmt for d in snap.docs], ["txt", "pdf", "md"])

    def test_the_ids_and_hashes_are_the_engines_so_a_journal_row_joins_to_the_store(self):
        from ekg.decode.source import _stable_doc_id, content_hash_file
        with tempfile.TemporaryDirectory() as td:
            snap, _ = self.corpus(Path(td))
            self.assertEqual([d.doc_id for d in snap.docs],
                             [_stable_doc_id(r) for r in ("a.txt", "c.pdf", "sub/b.md")])
            self.assertEqual(snap.docs[0].content_hash,
                             content_hash_file(Path(td) / "a.txt"))

    def test_a_live_corpus_is_unlabelled_by_construction_and_declares_no_freeze_digest(self):
        """No ground truth, so every label-requiring estimate is unavailable; a directory publishes
        no freeze digest, so none is claimed."""
        with tempfile.TemporaryDirectory() as td:
            snap, _ = self.corpus(Path(td))
        self.assertEqual({d.genre_label for d in snap.docs}, {None})
        self.assertEqual({d.stratum for d in snap.docs}, {"?"})
        self.assertEqual(snap.label_map, {})
        self.assertIsNone(snap.declared_hash)
        self.assertTrue(snap.snapshot_hash())          # identity still comes from the content

    def test_the_text_comes_back_through_the_engines_decoder(self):
        with tempfile.TemporaryDirectory() as td:
            snap, reader = self.corpus(Path(td))
            txt = next(d for d in snap.docs if d.filename == "a.txt")
            self.assertEqual(reader.read(txt), "Informed consent form, version 2.")
            self.assertEqual(reader.read(txt, limit=8), "Informed")
            self.assertEqual(reader.counts()["n_documents_decoded"], 1)
            self.assertEqual(reader.counts()["n_decode_calls"], 1, "the second read was cached")

    def test_a_document_that_will_not_decode_is_counted_once_and_not_retried(self):
        """A document that fails to decode is counted once and not retried. `None` (not "") keeps
        "no text obtainable" apart from the classifier's empty-text case."""
        with tempfile.TemporaryDirectory() as td:
            snap, reader = self.corpus(Path(td))
            gone = next(d for d in snap.docs if d.filename == "a.txt")
            (Path(td) / "a.txt").unlink()
            self.assertIsNone(reader.read(gone))
            self.assertIsNone(reader.read(gone))
        self.assertEqual(reader.counts()["n_unreadable"], 1)
        self.assertEqual(reader.counts()["n_decode_calls"], 1)
        self.assertEqual(len(reader.unreadable), 1)
        self.assertIn(gone.doc_id, reader.unreadable[0])

    def test_max_docs_truncates_and_the_artefact_can_say_so(self):
        from ekg.adapt.corpus import view_provenance
        from ekg.adapt.corpus import SnapshotView
        with tempfile.TemporaryDirectory() as td:
            snap, reader = self.corpus(Path(td), max_docs=2)
            block = view_provenance(SnapshotView(snap, reader))
        self.assertEqual(block["n_docs"], 2)
        self.assertEqual(block["view_class"], "SnapshotView")     # no new view class

    def test_the_corpus_block_names_the_adapter_the_project_and_the_data_dir(self):
        """The adapter names itself in `source`, since `view_class` is `SnapshotView` for every
        ported corpus; otherwise the artefact cannot say which one read the corpus."""
        from ekg.adapt.corpus import SnapshotView, view_provenance
        with tempfile.TemporaryDirectory() as td:
            snap, reader = self.corpus(Path(td), corpus_id="kb", project="kb",
                                       data_dir="/hot/kb")
            src = view_provenance(SnapshotView(snap, reader))["source"]
        self.assertEqual(snap.corpus_id, "kb")
        self.assertIn("ports.sources", src)
        self.assertIn("project=kb", src)
        self.assertIn("data_dir=/hot/kb", src)

    def test_the_operator_path_no_longer_walks_the_tree_itself(self):
        """`FolderView` remains for tests that run without ekg; the command surface does not use
        it."""
        code = [ln for ln in Path(CLI.__file__).read_text().splitlines()
                if not ln.lstrip().startswith("#")]
        self.assertEqual([ln for ln in code if "FolderView" in ln], [])
        self.assertTrue([ln for ln in code if "load_sources" in ln])


class TestTheAssayReadsAProjectsRootsButNeverItsProfile(unittest.TestCase):
    """`--project NAME`, the same flag the engine's own commands take.

    It reads `EKG_PROJECT_<UP>_SOURCES` / `_DATA` directly. `Project.load` requires `_PROFILE` and
    returns an object carrying a profile, which would put one within a blind Stage 1's reach.
    """

    def env(self, td):
        return {"EKG_PROJECT_KB_SOURCES": f"{td}/src", "EKG_PROJECT_KB_DATA": f"{td}/hot"}

    def test_the_roots_resolve_with_no_profile_bound_anywhere(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, self.env(td), clear=True):
                self.assertEqual(CLI._project_roots("kb"),
                                 (Path(f"{td}/src"), Path(f"{td}/hot")))

    def test_the_fallbacks_are_project_loads_own(self):
        with mock.patch.dict(os.environ, {"EKG_DATA_DIR": "/d"}, clear=True):
            self.assertEqual(CLI._project_roots("kb"), (Path("/d/kb/source"), Path("/d/kb")))
        with mock.patch.dict(os.environ, {"EKG_SOURCES_DIR": "/corpus"}, clear=True):
            self.assertEqual(CLI._project_roots("kb")[0], Path("/corpus"))

    def test_a_project_run_never_goes_through_project_load(self):
        from ekg.orchestrate.project import Project
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "src").mkdir()
            (Path(td) / "src" / "a.txt").write_text("x")
            args = argparse.Namespace(project="kb", folder=None, corpus=None, corpus_root=None,
                                      max_docs=None)
            with mock.patch.dict(os.environ, self.env(td), clear=True):
                with mock.patch.object(Project, "load",
                                       side_effect=AssertionError("Project.load")) as never:
                    got = list(CLI._profile_views(args))
        never.assert_not_called()
        self.assertEqual([n for n, _ in got], ["kb"])
        self.assertEqual(len(got[0][1].docs), 1)


class TestTheAssayDeclaresNoCommandLineOfItsOwn(unittest.TestCase):
    """Every flag the assay offers is declared in `ekg/cli.py`, like every other subcommand.

    `ekg/adapt/` is the measurement; argparse, run dirs, env lookups, the model seam and the store
    are the engine's infrastructure.
    """

    def test_no_module_under_adapt_calls_add_argument_or_add_parser(self):
        root = Path(FIT.__file__).parent
        offenders = [f"{p.relative_to(root)}:{i}"
                     for p in sorted(root.rglob("*.py"))
                     for i, ln in enumerate(p.read_text().splitlines(), 1)
                     if ("add_argument(" in ln or "add_parser(" in ln
                         or "add_subparsers(" in ln) and not ln.lstrip().startswith("#")]
        self.assertEqual(offenders, [])

    def test_the_seven_subcommands_all_dispatch_from_the_engines_one_table(self):
        handlers = CLI._build_parser().parse_args(["profile-knobs"])._handlers
        for name in profile_subparsers():
            self.assertIn(name, handlers, f"{name} registers but dispatches nowhere")
        self.assertEqual(len(profile_subparsers()), 7)


class TestTheLabelMapTravelsWithTheCorpus(unittest.TestCase):
    """The label -> genre coarsening belongs to the corpus, not the adapter.

    `stratum` is the A0 sampling frame, so a wrong map would make every rate a rate for an
    unnamed population.
    """

    def corpus(self, tmp: Path, *, labels=("fine", "coarse"), slice_json=None, sidecar=None):
        (tmp / "selection").mkdir(parents=True)
        (tmp / "selection" / "meta.jsonl").write_text(
            "".join(json.dumps({"doc_id": f"d{i}", "genre": lbl}) + "\n"
                    for i, lbl in enumerate(labels)))
        (tmp / "corpus_manifest.jsonl").write_text("")
        (tmp / "slice.json").write_text(json.dumps(slice_json or {"slice_hash": "h"}))
        if sidecar is not None:
            (tmp / "label_map.json").write_text(json.dumps(sidecar))
        from ekg.adapt.ports.snapshot import load_snapshot
        return load_snapshot(tmp.name, tmp.parent)[0]

    def test_slice_json_carries_it(self):
        with tempfile.TemporaryDirectory() as td:
            snap = self.corpus(Path(td) / "c", slice_json={"slice_hash": "h",
                                                           "label_map": {"fine": "coarse"}})
        self.assertEqual(snap.label_map, {"fine": "coarse"})
        self.assertEqual(sorted(d.stratum for d in snap.docs), ["coarse", "coarse"])

    def test_a_sidecar_carries_it_when_slice_json_does_not(self):
        with tempfile.TemporaryDirectory() as td:
            snap = self.corpus(Path(td) / "c", sidecar={"fine": "coarse"})
        self.assertEqual(snap.label_map, {"fine": "coarse"})

    def test_neither_is_identity_and_says_so(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertLogs("ekg.adapt.ports.snapshot", level="WARNING") as cm:
                snap = self.corpus(Path(td) / "c")
        self.assertEqual(snap.label_map, {"coarse": "coarse", "fine": "fine"})
        self.assertIn("label_map", "\n".join(cm.output))

    def test_an_unlabelled_corpus_needs_no_map_and_is_not_warned_about(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(logging.getLogger("ekg.adapt.ports.snapshot"),
                                   "warning") as warn:
                snap = self.corpus(Path(td) / "c", labels=(None, None))
        self.assertEqual(snap.label_map, {})
        warn.assert_not_called()

    def test_the_adapter_names_no_corpus_label(self):
        """No label vocabulary in the adapter source."""
        from ekg.adapt.ports import snapshot as SN
        code = "\n".join(ln for ln in inspect.getsource(SN).splitlines()
                         if not ln.lstrip().startswith("#:"))
        for label in ("trial_registration", "drug_label", "regulatory_summary"):
            self.assertNotIn(f'"{label}"', code)


# ======================================= a corpus that grows (generations + carrying)

def grown_view(extra: int = 1) -> MemoryView:
    """The fixture corpus plus `extra` more bills of lading: the same corpus, a later reading."""
    texts = dict(TEXTS)
    for i in range(6, 6 + extra):
        texts[f"bol_{i}"] = _bol(i, "MV Coral Bay", f"2024-06-{i:02d}")
    return MemoryView(texts,
                      labels={d: ("bill_of_lading" if d.startswith("bol")
                                  else "commercial_invoice") for d in texts},
                      paths={d: f"/corp/2024/{d}.txt" for d in texts},
                      corpus_id="freight_fixture")


class TestCorpusGenerations(unittest.TestCase):
    """A generation is a reading of the corpus, not a run of the command.

    Identity is the four content fields in `READING_IDENTITY`, so re-running over an unchanged
    corpus is the same generation and appends nothing. Counting invocations would move the
    artefact digest on every re-run.
    """

    def test_a_first_reading_is_generation_one_and_records_itself(self):
        block = corpus_generations(view())
        self.assertEqual((block["generation"], block["n_generations"]), (1, 1))
        entry, = block["generations"]
        self.assertEqual(entry["generation"], 1)
        self.assertEqual((entry["corpus_id"], entry["n_docs"]), ("freight_fixture", 10))

    def test_a_grown_corpus_is_generation_two_and_the_first_reading_survives(self):
        """The earlier reading is kept, so a ruling carried forward from it stays traceable to the
        numbers it was made against."""
        first = corpus_generations(view())
        second = corpus_generations(grown_view(), previous=first)
        self.assertEqual((second["generation"], second["n_generations"]), (2, 2))
        self.assertEqual([g["n_docs"] for g in second["generations"]], [10, 11])
        self.assertEqual(second["generations"][0], first["generations"][0])
        self.assertNotEqual(second["generations"][0]["snapshot_hash"],
                            second["generations"][1]["snapshot_hash"])

    def test_re_reading_an_unchanged_corpus_appends_nothing_and_reuses_its_number(self):
        first = corpus_generations(view())
        again = corpus_generations(view(), previous=first)
        self.assertEqual(again, first, "an unchanged corpus is one reading, however often it "
                                       "is read")
        third = corpus_generations(view(), previous=corpus_generations(grown_view(),
                                                                      previous=first))
        self.assertEqual((third["generation"], third["n_generations"]), (1, 2),
                         "re-reading the EARLIER state names generation 1 again, and still "
                         "does not append")

    def test_a_block_written_before_this_wave_is_read_as_generation_one(self):
        """A bare `view_provenance` dict is read as an earlier generation, not discarded."""
        old = view_provenance(view())
        self.assertNotIn("generations", old)
        block = corpus_generations(grown_view(), previous=old)
        self.assertEqual((block["generation"], block["n_generations"]), (2, 2))
        self.assertEqual(block["generations"][0]["generation"], 1)
        self.assertEqual(block["generations"][0]["snapshot_hash"], old["snapshot_hash"])

    def test_two_readings_of_different_corpora_are_still_two_generations(self):
        """Nothing requires the entries to name the same corpus, and the block says so."""
        first = corpus_generations(view())
        other = corpus_generations(MemoryView({"a": "text"}, corpus_id="somewhere_else"),
                                   previous=first)
        self.assertEqual(other["generation"], 2)
        self.assertEqual([g["corpus_id"] for g in other["generations"]],
                         ["freight_fixture", "somewhere_else"])
        self.assertIn("not required to name the same corpus", other["means"])

    def test_current_reading_reads_all_three_shapes_so_no_caller_guesses(self):
        block = corpus_generations(grown_view(), previous=corpus_generations(view()))
        self.assertEqual(current_reading(block)["n_docs"], 11)
        self.assertEqual(current_reading(view_provenance(view()))["n_docs"], 10)
        self.assertEqual(current_reading(None), {})
        self.assertEqual(current_reading({}), {})
        # Neither the history nor the prose is a field of the reading.
        self.assertNotIn("generations", current_reading(block))
        self.assertNotIn("means", current_reading(view_provenance(view())))

    def test_current_reading_names_the_corpus_the_cassette_is_namespaced_by(self):
        """The block names the corpus, so each corpus gets its own cassette namespace."""
        block = corpus_generations(view())
        self.assertNotIn("name", block)
        self.assertEqual(current_reading(block).get("corpus_id", "corpus"), "freight_fixture")


class TestSampleBasis(unittest.TestCase):
    """Four denominators live in one Stage 1 artefact, so the artefact has to say which is which."""

    COUNTS = {"grouped": 8, "labelled": 9, "readable": 10, "sampled": 6, "discovered": 11}

    def test_every_measurable_leaf_declares_its_basis(self):
        """A leaf missing from the table would take `discovered`, the largest of the four, and
        overstate what measured it."""
        self.assertEqual({lf.id for lf in LV.MEASURABLE}, set(CK.SAMPLE_BASIS))
        self.assertEqual(set(CK.SAMPLE_BASIS.values()), set(CK.BASIS_MEANS))

    def test_each_basis_takes_its_own_count(self):
        for leaf_id, basis in (("genres[].formats", "grouped"), ("genres[].cues", "labelled"),
                               ("entity_types", "readable"),
                               ("note_types", "sampled"),
                               ("date_rules.path_patterns", "discovered")):
            s = CK.leaf_sample(leaf_id, counts=self.COUNTS, generation=2)
            self.assertEqual((s["basis"], s["n_docs_measured"], s["corpus_generation"]),
                             (basis, self.COUNTS[basis], 2), leaf_id)

    def test_an_unknown_leaf_falls_back_to_discovered(self):
        s = CK.leaf_sample("not_a_leaf", counts=self.COUNTS, generation=1)
        self.assertEqual((s["basis"], s["n_docs_measured"]), ("discovered", 11))

    def test_comparable_samples_refuses_every_way_two_samples_can_differ(self):
        base = CK.leaf_sample("entity_types", counts=self.COUNTS, generation=1)
        cases = (
            (None, "records no sample"),
            (CK.leaf_sample("entity_types", counts=self.COUNTS, generation=2),
             "different corpus generations"),
            (CK.leaf_sample("note_types", counts=self.COUNTS, generation=1),
             "different denominators"),
            ({**base, "n_docs_measured": 9}, "same basis, different n"),
        )
        for other, why in cases:
            with self.subTest(why=why):
                verdict = CK.comparable_samples(base, other)
                self.assertFalse(verdict["comparable"])
                self.assertIn(why, verdict["why"])
        self.assertTrue(CK.comparable_samples(base, dict(base))["comparable"])

    def test_the_note_type_overlap_is_refused_as_a_rate_and_says_why(self):
        """The one comparison whose two sides differ: note types come off the documents the rounds
        read, entity types off every readable one."""
        samples = {lf.id: CK.leaf_sample(lf.id, counts=self.COUNTS, generation=1)
                   for lf in LV.MEASURABLE}
        block = CK.sample_comparability(samples)
        rows = {r["comparison"]: r for r in block["comparisons"]}
        overlap = rows["3_collision.note_type_entity_type_overlap"]
        self.assertFalse(overlap["rate_comparison_permitted"])
        self.assertEqual(overlap["kind"], "set")
        self.assertIn("different denominators", overlap["sample_verdict"])
        self.assertIn("3_collision.note_type_entity_type_overlap", block["refused_as_rates"])
        self.assertEqual(block["n_refused_as_rates"], 1)
        # Same leaf on both sides: one sample, so a rate over it is sound.
        self.assertTrue(rows["1_held_out_productivity.ratio"]["rate_comparison_permitted"])
        # The rounds comparison has no document denominator, so it needs no sample.
        rounds = rows["4_agreement.mean_stability_by_leaf"]
        self.assertTrue(rounds["rate_comparison_permitted"])
        self.assertNotIn("a_sample", rounds)

    def test_a_missing_samples_map_refuses_rather_than_asserting_comparability(self):
        block = CK.sample_comparability({})
        self.assertEqual(block["n_refused_as_rates"], 4)
        for row in block["comparisons"]:
            if row["kind"] != "rounds":
                self.assertIn("records no sample", row["sample_verdict"])


@needs_ekg
class TestStage1RecordsWhichSampleEachLeafSaw(unittest.TestCase):
    """The artefact end of the two blocks above, and the digest property they preserve."""

    @classmethod
    def setUpClass(cls):
        cls.first = S1.run_stage1(view(), _ScriptedLLM(), knobs(), seed="t", scan_chars=SCAN)

    def test_every_leaf_carries_its_sample_and_the_generation_it_was_measured_at(self):
        counts = self.first["verification"]["samples"]["counts"]
        self.assertEqual(set(counts), set(CK.BASIS_MEANS))
        self.assertEqual(counts["discovered"], 10)
        for leaf_id, block in self.first["leaves"].items():
            with self.subTest(leaf=leaf_id):
                self.assertEqual(block["sample"],
                                 CK.leaf_sample(leaf_id, counts=counts, generation=1))
        self.assertEqual(self.first["verification"]["corpus_generation"], 1)
        self.assertEqual(self.first["corpus"]["generation"], 1)

    def test_the_bases_are_explained_once_in_the_artefact_not_on_every_leaf(self):
        self.assertEqual(self.first["verification"]["samples"]["bases"], CK.BASIS_MEANS)
        for block in self.first["leaves"].values():
            self.assertNotIn("basis_means", block["sample"])

    def test_re_measuring_an_unchanged_corpus_does_not_move_the_digest(self):
        """`corpus.generations` is inside `content`, so it is digested; re-running over the same
        corpus appends nothing and the digest holds."""
        def digest(content):
            return content_digest(stage=1, kind="measurables", content=content)

        again = S1.run_stage1(view(), _ScriptedLLM(), knobs(), seed="t", scan_chars=SCAN,
                              previous=self.first)
        self.assertEqual(again["corpus"], self.first["corpus"])
        self.assertEqual(digest(again), digest(self.first))

    def test_a_grown_corpus_moves_the_generation_and_the_leaves_say_so(self):
        grown = S1.run_stage1(grown_view(3), _ScriptedLLM(), knobs(), seed="t", scan_chars=SCAN,
                              previous=self.first)
        self.assertEqual(grown["corpus"]["generation"], 2)
        self.assertEqual([g["n_docs"] for g in grown["corpus"]["generations"]], [10, 13])
        self.assertEqual(grown["verification"]["samples"]["counts"]["discovered"], 13)
        for block in grown["leaves"].values():
            self.assertEqual(block["sample"]["corpus_generation"], 2)

    def test_stage_1_reads_nothing_out_of_previous_but_the_corpus_block(self):
        """Given a poisoned `previous` artefact, only the reading history comes across."""
        poisoned = {"corpus": self.first["corpus"],
                    "leaves": {"entity_types": {"entries": [{"value": "smuggled_in"}]}},
                    "checks": {"pass": False}}
        out = S1.run_stage1(view(), _ScriptedLLM(), knobs(), seed="t", scan_chars=SCAN,
                            previous=poisoned)
        self.assertNotIn("smuggled_in", json.dumps(out["leaves"]))
        self.assertTrue(out["checks"]["pass"])


@needs_ekg
class TestAnAnswerSpaceIsNarrowerThanTheEvidence(unittest.TestCase):
    """`inputs_digest` decides whether a human answer may be reused, so its scope is the design.
    Taken over the evidence, it would move on every re-measurement and carry nothing."""

    @classmethod
    def setUpClass(cls):
        from ekg.adapt.ports.profile import (engine_default_role_priority, engine_vocabularies)
        cls.vocab = engine_vocabularies()
        cls.default_roles = engine_default_role_priority()
        cls.first = S1.run_stage1(view(), _ScriptedLLM(), knobs(), seed="t", scan_chars=SCAN)
        cls.grown = S1.run_stage1(grown_view(3), _ScriptedLLM(), knobs(), seed="t",
                                  scan_chars=SCAN, previous=cls.first)

    def questions(self, content, **over) -> dict:
        qs = S2.build_questions(content, vocab=self.vocab,
                                default_role_priority=self.default_roles, **over)
        return {q["id"]: q for q in qs}

    def test_the_evidence_moved_but_the_answer_space_did_not(self):
        a, b = self.questions(self.first), self.questions(self.grown)
        common = set(a) & set(b)
        self.assertIn(f"authority:{BOL}", common)
        moved = [qid for qid in sorted(common) if a[qid]["digest"] != b[qid]["digest"]]
        self.assertTrue(moved, "three more documents must move some question's evidence, or "
                               "this test is not testing anything")
        for qid in moved:
            with self.subTest(question=qid):
                self.assertEqual(a[qid]["inputs_digest"], b[qid]["inputs_digest"],
                                 "a digest that moves with the document count carries nothing")

    def test_a_changed_option_set_does_move_it(self):
        q = self.questions(self.first)[f"authority:{BOL}"]
        narrower = dict(q, options=q["options"][:1])
        self.assertNotEqual(S2._answer_space(narrower), S2._answer_space(q))

    def test_a_revised_preset_invalidates_a_ranking_answered_by_its_name(self):
        """Presets are carried whole: the stored value is the expanded ordering, so a later preset
        change does not alter what the operator chose."""
        base = self.questions(self.first, role_priority_presets={"house": ["as_of"]})
        after = self.questions(self.first, role_priority_presets={"house": ["filed_at"]})
        self.assertNotEqual(base["role_priority"]["inputs_digest"],
                            after["role_priority"]["inputs_digest"])

    def test_the_answer_space_never_carries_a_count(self):
        for qid, q in self.questions(self.first).items():
            with self.subTest(question=qid):
                space = json.dumps(S2._answer_space(q))
                for counted in ("n_docs", "n_held_out_docs", "lift", "leak_rate"):
                    self.assertNotIn(counted, space)


@needs_ekg
class TestCarryingAHumanAnswerForward(unittest.TestCase):
    """When the corpus grows, the previous profile stands: it remains as it was or is expanded
    with items already vetted. Nothing is re-decided."""

    @classmethod
    def setUpClass(cls):
        from ekg.adapt.ports.profile import (engine_default_role_priority, engine_vocabularies)
        cls.vocab = engine_vocabularies()
        cls.content = S1.run_stage1(view(), _ScriptedLLM(), knobs(), seed="t", scan_chars=SCAN)
        cls.questions = S2.build_questions(
            cls.content, vocab=cls.vocab,
            default_role_priority=engine_default_role_priority())
        cls.by_id = {q["id"]: q for q in cls.questions}
        cls.qid = f"authority:{BOL}"

    def previous(self, answers: Mapping, *, questions=None, digest="dPREV") -> dict:
        """A materialized previous rulings artefact holding `answers`."""
        got = S2.apply_answers(questions or self.questions, dict(answers), vocab=self.vocab)
        return {"digest": digest,
                "content": {"rulings": got["rulings"], "declined": got["declined"],
                            "corpus": self.content["corpus"]}}

    def carry(self, answers_now: Mapping, previous: Mapping | None) -> dict:
        got = S2.apply_answers(self.questions, dict(answers_now), vocab=self.vocab)
        return S2.carry_forward(self.questions, got, previous=previous, vocab=self.vocab)

    def test_a_declined_question_with_a_previous_answer_carries_it_and_discloses_it(self):
        out = self.carry({}, self.previous({self.qid: "high"}))
        r = out["rulings"][self.qid]
        self.assertEqual((r["value"], r["source"], r["declined"]), ("high", "operator_carried",
                                                                   False))
        self.assertEqual(r["carried_from"]["digest"], "dPREV")
        self.assertEqual(r["carried_from"]["source"], "operator")
        self.assertNotIn(self.qid, out["declined"])
        self.assertEqual([c["question_id"] for c in out["carried_forward"]], [self.qid])

    def test_a_carried_ruling_keeps_the_timestamp_of_the_answer_it_reuses(self):
        """Restamping it would erase the fact the block discloses."""
        prev = self.previous({self.qid: "high"})
        prev["content"]["rulings"][self.qid]["answered_at"] = "2024-01-01T00:00:00Z"
        r = self.carry({}, prev)["rulings"][self.qid]
        self.assertEqual(r["answered_at"], "2024-01-01T00:00:00Z")

    def test_a_fresh_answer_always_wins(self):
        out = self.carry({self.qid: "low"}, self.previous({self.qid: "high"}))
        self.assertEqual(out["rulings"][self.qid]["value"], "low")
        self.assertNotIn("carried_from", out["rulings"][self.qid])
        self.assertEqual(out["carried_forward"], [])
        self.assertIn("a fresh answer always wins",
                      self.why(out["not_carried"], self.qid))

    def test_a_previous_decline_is_never_carried(self):
        """A decline is not a judgement to preserve.

        The previous artefact has a ruling for every question here, all declined, so nothing may be
        reused.
        """
        out = self.carry({}, self.previous({}))
        self.assertEqual(out["carried_forward"], [])
        self.assertEqual(out["not_carried"], [])
        self.assertEqual(sorted(out["declined"]), sorted(self.by_id))
        self.assertEqual(out["carried_from"], {"digest": "dPREV", "generation": 1})

    def test_with_no_previous_artefact_at_all_the_block_says_so(self):
        out = self.carry({}, None)
        self.assertEqual((out["carried_forward"], out["not_carried"], out["carried_from"]),
                         ([], [], {}))
        self.assertIn("nothing was carried and nothing was dropped", out["means"])

    def test_a_moved_answer_space_is_re_asked_rather_than_assumed(self):
        prev = self.previous({self.qid: "high"})
        prev["content"]["rulings"][self.qid]["inputs_digest"] = "something else"
        out = self.carry({}, prev)
        self.assertEqual(out["carried_forward"], [])
        self.assertIn("answer space moved", self.why(out["not_carried"], self.qid))
        self.assertEqual(out["rulings"][self.qid]["source"], "engine_default")

    def test_an_artefact_predating_the_answer_space_digest_is_re_asked(self):
        prev = self.previous({self.qid: "high"})
        prev["content"]["rulings"][self.qid].pop("inputs_digest")
        out = self.carry({}, prev)
        self.assertEqual(out["carried_forward"], [])
        self.assertIn("predates the answer-space digest", self.why(out["not_carried"], self.qid))

    def test_a_value_that_no_longer_validates_is_not_carried(self):
        prev = self.previous({self.qid: "high"})
        prev["content"]["rulings"][self.qid]["value"] = "not_an_authority"
        out = self.carry({}, prev)
        self.assertEqual(out["carried_forward"], [])
        self.assertIn("no longer validates", self.why(out["not_carried"], self.qid))

    def test_an_answer_whose_question_is_gone_is_still_accounted_for(self):
        """A genre merged away takes its `authority:` question with it; the answer is still
        listed."""
        prev = self.previous({self.qid: "high"})
        prev["content"]["rulings"]["authority:air_waybill"] = dict(
            prev["content"]["rulings"][self.qid])
        out = self.carry({}, prev)
        self.assertIn("no question with this id",
                      self.why(out["not_carried"], "authority:air_waybill"))

    def test_no_previous_answer_ends_up_unaccounted_for(self):
        """Every question is accounted for, asserted over all of them at once."""
        prev = self.previous({self.qid: "high", "role_priority": {"value": ["as_of"]},
                              "guard_token_pairs": "east|west"})
        out = self.carry({"guard_token_pairs": "north|south"}, prev)
        answered = {qid for qid, r in prev["content"]["rulings"].items()
                    if not r["declined"]}
        seen = ({c["question_id"] for c in out["carried_forward"]}
                | {n["question_id"] for n in out["not_carried"]})
        self.assertEqual(seen, answered)
        self.assertEqual({c["question_id"] for c in out["carried_forward"]},
                         {self.qid, "role_priority"})

    def test_the_signature_counts_the_fourth_source_separately(self):
        self.assertEqual(S2.SOURCES,
                         ("measured", "operator", "operator_carried", "engine_default"))
        out = self.carry({}, self.previous({self.qid: "high"}))
        sig = S2.sign(rulings=out["rulings"], measurables_digest="dNOW")
        self.assertEqual(sig["by_source"]["operator_carried"], 1)
        self.assertEqual(sig["n_decided"], 1, "a carried answer IS a decision")

    def test_the_manifest_names_the_fourth_source_and_counts_it_without_branching(self):
        """`by_source` reads `provenance[...]["source"]` without testing it against a literal, so
        the new value flows through."""
        handoff = {"assay": "profile_adaptation_assay_v2", "stage": 3, "kind": "handoff",
                   "digest": "x", "inputs": [], "content": {
                       "profile": {"name": "freight_documents", "entity_types": ["vessel"],
                                   "note_types": [], "genres": [], "resolvers": [],
                                   "guard_token_pairs": [],
                                   "date_rules": {"path_patterns": [], "filename_patterns": [],
                                                  "content_patterns": [], "venues": []}},
                       "provenance": {f"genres[{BOL}].authority": {
                           "source": "operator_carried", "outcome": "measured"}},
                       "reconciliation": {"actions": [], "refusals": [], "empties": {}},
                       "naming": {"value": "freight_documents", "source": "synthesized"},
                       "checks": {"failed": [], "pass": True},
                       "signature": {"n_decided": 1, "n_declined": 0},
                       "corpus": {}, "llm": {}, "decisions_remaining": []}}
        profile = S4.build_profile(handoff)
        man = S4.build_manifest(handoff, profile, status="reviewed", status_reasons=[],
                                round_trip_result=S4.round_trip(
                                    profile, json.dumps(profile, indent=2, sort_keys=True,
                                                        default=str)),
                                evidence_ref="x.evidence.json")
        for source in S2.SOURCES:
            self.assertIn(source, man["source_vocabulary"], source)
        self.assertIn("EARLIER reading", man["source_vocabulary"]["operator_carried"])
        self.assertEqual(man["provenance_counts"]["operator_carried"], 1)
        self.assertEqual(man["provenance_by_source"]["operator_carried"],
                         [f"genres[{BOL}].authority"])

    def test_the_template_marks_a_carried_row_without_filling_it_in(self):
        """Pre-filling would turn a carried human judgement into a fresh one and lose the
        `operator_carried` disclosure."""
        prev = self.previous({self.qid: "high"})["content"]["rulings"]
        row = S2._template_row(self.by_id[self.qid], previous=prev[self.qid])
        self.assertIsNone(row["value"])
        self.assertTrue(row["_carries_forward"])
        self.assertEqual(row["_previous_value"], "high")
        self.assertIn("leave `value` null", row["_previous_note"])
        stale = dict(prev[self.qid], inputs_digest="moved")
        moved = S2._template_row(self.by_id[self.qid], previous=stale)
        self.assertFalse(moved["_carries_forward"])
        self.assertIn("NOT carried", moved["_previous_note"])
        self.assertNotIn("_carries_forward", S2._template_row(self.by_id[self.qid]))

    @staticmethod
    def why(rows: Sequence[Mapping], qid: str) -> str:
        return next((r["why"] for r in rows if r["question_id"] == qid), "")


@needs_ekg
class TestStage2ReadsThePreviousRulingsFromWhatIsMaterialized(unittest.TestCase):
    """No flag, as in Stage 1: the resume authority is the artefact."""

    @classmethod
    def setUpClass(cls):
        cls.content = S1.run_stage1(view(), _ScriptedLLM(), knobs(), seed="t", scan_chars=SCAN)

    def apply(self, td: Path, answers: Mapping) -> dict:
        art = write_artefact(td / "measurables.json", stage=1, content=self.content)
        ans = td / "a.json"
        ans.write_text(json.dumps({"answers": answers}))
        return S2.run_stage2(art, mode="apply", out_dir=td, reviews_path=ans)

    def test_the_second_run_in_the_same_out_dir_carries_the_first_runs_answers(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            first = self.apply(td, {f"authority:{BOL}": {"value": "high"}})
            self.assertEqual(first["n_carried"], 0)
            self.assertEqual(first["artefact"]["content"]["carried_from"], {})
            second = self.apply(td, {})
            self.assertEqual(second["n_carried"], 1)
            content = second["artefact"]["content"]
            self.assertEqual(content["rulings"][f"authority:{BOL}"]["source"],
                             "operator_carried")
            self.assertEqual(content["carried_from"]["digest"], first["artefact"]["digest"])
            self.assertEqual(content["carried_from"]["generation"], 1)

    def test_a_fresh_out_dir_asks_every_question_again(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            self.apply(Path(a), {f"authority:{BOL}": {"value": "high"}})
            res = self.apply(Path(b), {})
            self.assertEqual((res["n_carried"], res["n_not_carried"]), (0, 0))
            self.assertEqual(res["n_declined"], res["n_questions"])

    def test_an_unreadable_previous_artefact_costs_a_re_ask_and_nothing_else(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            self.apply(td, {f"authority:{BOL}": {"value": "high"}})
            (td / "rulings.json").write_text("{not json")
            self.assertIsNone(S2.previous_rulings(td))
            res = self.apply(td, {})
            self.assertEqual(res["n_carried"], 0)

    def test_the_export_template_counts_the_rows_the_operator_may_leave_alone(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            self.apply(td, {f"authority:{BOL}": {"value": "high"},
                            "role_priority": {"value": ["as_of"]}})
            res = S2.run_stage2(
                write_artefact(td / "measurables.json", stage=1, content=self.content),
                mode="export", out_dir=td, reviews_path=td / "answers.template.json")
            self.assertEqual(res["n_carries_forward"], 2)
            tmpl = json.loads(Path(res["template_path"]).read_text())
            self.assertIn("already carry a previous answer", " ".join(tmpl["_how"]))
            self.assertIsNone(tmpl["answers"][f"authority:{BOL}"]["value"])

    def test_the_chain_stays_absolute_whatever_was_carried(self):
        """Carrying decides whether one human answer may be reused, never whether a rulings artefact
        may point at measurements it was not built from."""
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            self.apply(td, {f"authority:{BOL}": {"value": "high"}})
            second = self.apply(td, {})
            mine = read_artefact(td / "measurables.json", expect_stage=1)
            self.assertEqual(verify_chain(second["artefact"], {"measurables": mine}), [])
            other = write_artefact(td / "other.json", stage=1,
                                   content={**self.content, "note": "a different reading"})
            problems = verify_chain(second["artefact"], {"measurables": other})
            self.assertEqual(len(problems), 1)
            self.assertIn("has changed since", problems[0])


@needs_ekg
class TestTheProfileStageInTheRunSequence(unittest.TestCase):
    """`sagekg run --through profile`: the four stages driven as one stage of the pipeline.

    The four `profile-*` commands remain the granular entry point. The stage adds two things:

    1. It resumes off what is materialized: run twice, it does the next missing thing.
    2. It stops at Stage 2, the normative gate: four leaves no corpus can settle.
    """

    @classmethod
    def setUpClass(cls):
        cls.content = S1.run_stage1(view(), _ScriptedLLM(), knobs(), seed="t", scan_chars=SCAN)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = Path(self.tmp.name)
        self.data, self.name = d / "data", "gateproj"
        for var, val in (("SOURCES", d / "source"), ("DATA", self.data)):
            os.environ[f"EKG_PROJECT_GATEPROJ_{var}"] = str(val)
            self.addCleanup(os.environ.pop, f"EKG_PROJECT_GATEPROJ_{var}", None)
        os.environ.pop("EKG_PROJECT_GATEPROJ_PROFILE", None)
        # Where the stage derives its run directory: no `--out` in the pipeline. One directory holds
        # the chain and the profile it emits.
        self.run_dir = self.data / "profile"
        self.run_dir.mkdir(parents=True)

    def run_stage(self, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = CLI.main(["run", "--project", self.name, "--through", "profile", *extra])
        return rc, out.getvalue()

    def measured(self):
        write_artefact(self.run_dir / "measurables.json", stage=1, content=self.content)

    def test_it_stops_at_the_human_gate_and_says_how_to_come_back(self):
        self.measured()
        with mock.patch("ekg.adapt.ports.model.build_llm",
                        side_effect=AssertionError("stage 2 makes no model call")):
            rc, out = self.run_stage()
        self.assertEqual(rc, 0)                       # a gate is not a failure
        self.assertIn("STOPPED AT THE EXPERT GATE", out)
        self.assertIn("--apply-reviews", out)
        self.assertTrue((self.run_dir / "answers.template.json").exists())
        self.assertFalse((self.run_dir / "rulings.json").exists())

    def test_it_does_not_re_measure_what_the_run_directory_already_holds(self):
        """The resume authority is the artefact, so reaching the gate again does not re-run the paid
        Stage 1."""
        self.measured()
        before = (self.run_dir / "measurables.json").read_bytes()
        with mock.patch.object(CLI, "_cmd_profile_measure",
                               side_effect=AssertionError("stage 1 must not run again")):
            rc, out = self.run_stage()
        self.assertEqual(rc, 0)
        self.assertIn("STOPPED AT THE EXPERT GATE", out)
        self.assertEqual((self.run_dir / "measurables.json").read_bytes(), before)

    def test_the_whole_stage_writes_into_one_directory(self):
        """Stage 1 is handed the run directory itself, and the chain reads back out of it.

        Measure appends a `<corpus>` level only for spellings that can name several corpora, so a
        parent here would put `measurables.json` a level too high.
        """
        seen = []
        with mock.patch.object(CLI, "_cmd_profile_measure", side_effect=lambda a: (
                seen.append(a.out) or self.measured())), \
             mock.patch("ekg.adapt.ports.model.build_llm",
                        side_effect=AssertionError("stage 2 makes no model call")):
            rc, out = self.run_stage()
        self.assertEqual(rc, 0)
        self.assertEqual(seen, [str(self.run_dir)])
        self.assertIn("STOPPED AT THE EXPERT GATE", out)
        for f in ("measurables.json", "questions.json", "answers.template.json"):
            self.assertTrue((self.run_dir / f).exists(), f)
        self.assertFalse((self.data / "adapt").exists())      # no second home for the chain

    def test_past_the_gate_it_resumes_at_the_next_missing_artefact(self):
        """With rulings on disk the stage goes on to assemble and emit; the order is under test, not
        those stages' internals."""
        self.measured()
        write_artefact(self.run_dir / "rulings.json", stage=2, content={},
                       inputs=[link(read_artefact(self.run_dir / "measurables.json",
                                                  expect_stage=1))])
        called = []
        with mock.patch.object(CLI, "_cmd_profile_assemble", side_effect=lambda a: (
                called.append(("assemble", a.measurables, a.rulings)) or 0)), \
             mock.patch.object(CLI, "_cmd_profile_emit", side_effect=lambda a: (
                called.append(("emit", a.handoff, a.project)) or 0)):
            rc, out = self.run_stage()
        self.assertEqual(rc, 0)
        self.assertNotIn("STOPPED AT THE EXPERT GATE", out)
        self.assertEqual([c[0] for c in called], ["assemble", "emit"])
        self.assertEqual(called[0][1:], (str(self.run_dir / "measurables.json"),
                                         str(self.run_dir / "rulings.json")))
        self.assertEqual(called[1][1:], (str(self.run_dir / "handoff.json"), self.name))

    def test_a_ruling_file_the_gate_no_longer_wants_is_an_error(self):
        """Past the gate, `--apply-reviews` would be read by nothing, so passing it is an error."""
        self.measured()
        write_artefact(self.run_dir / "rulings.json", stage=2, content={})
        with self.assertRaises(SystemExit) as caught:
            self.run_stage("--apply-reviews", str(self.run_dir / "answers.template.json"))
        self.assertIn("the gate is behind this run", str(caught.exception))

    def test_the_two_files_emitted_beside_the_profile_are_not_profiles(self):
        """Emit writes three files and exactly one of them is a profile.

        `*@*.json` also matches the `.manifest.json` sidecar, which sorts after `.json`, so a glob
        taking `[-1]` would bind the manifest.
        """
        self.measured()
        write_artefact(self.run_dir / "rulings.json", stage=2, content={},
                       inputs=[link(read_artefact(self.run_dir / "measurables.json",
                                                  expect_stage=1))])
        stem = "acme@a1-0123456789ab"
        prof_dir = self.data / "profile"

        def emit(_args):
            prof_dir.mkdir(parents=True, exist_ok=True)
            (prof_dir / f"{stem}.json").write_text(json.dumps(
                {"name": "acme", "version": "a1-0123456789ab", "entity_types": ["drug"]}))
            for side in ("evidence", "manifest"):
                (prof_dir / f"{stem}.{side}.json").write_text('{"assay": "profile_v2"}')
            return 0

        with mock.patch.object(CLI, "_cmd_profile_assemble", return_value=0), \
             mock.patch.object(CLI, "_cmd_profile_emit", side_effect=emit):
            rc, out = self.run_stage()
        self.assertEqual(rc, 0)
        self.assertIn(f"acme@a1-0123456789ab emitted -> {prof_dir / f'{stem}.json'}", out)

        # The next run reads the same directory: one profile, not three.
        rc, out = self.run_stage()
        self.assertEqual(rc, 0)
        self.assertIn("emitted by an earlier run", out)
        self.assertNotIn("manifest", out)

    def test_run_did_not_grow_the_assays_flags(self):
        """Everything the stage needs is derived from the project, so `run` gains one flag: the
        answer to its own gate."""
        sub = [a for a in CLI._build_parser()._actions
               if isinstance(a, argparse._SubParsersAction)][0]
        dests = {a.dest for a in sub.choices["run"]._actions}
        for absent in ("out", "corpus", "corpus_root", "folder", "store", "max_docs", "seed",
                       "timeout", "cassette", "set", "prereg", "review", "export_reviews"):
            self.assertNotIn(absent, dests, f"`run` must not grow the assay's {absent!r}")
        self.assertIn("apply_reviews", dests)


if __name__ == "__main__":
    unittest.main()
