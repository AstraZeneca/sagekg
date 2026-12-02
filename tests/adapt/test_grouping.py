"""The genre hierarchy: P0 labels → exact keys → P0b parents → genres, and the gate on them.

Pure where it can be: `label_table`, `cluster_labels`, `head_noun_taxonomy` and the P0b partition
check need no engine and no corpus. `induce_taxonomy` runs on a scripted model. The Stage 2/3
tests read the engine's live enums, as `test_adapt.py`'s do.
"""

from __future__ import annotations

import json
import re
import unittest

from ekg.adapt.stages import checks as CK
from ekg.adapt.stages import prompts as PR
from ekg.adapt.stages import stage1 as S1
from ekg.adapt.stages import stage2 as S2
from ekg.adapt.stages import stage3 as S3
from ekg.adapt.ports.model import LLMResult

from test_adapt import BOL, INV, SCAN, TEXTS, PATHS, LABELS, MemoryView, _ScriptedLLM, knobs, \
    needs_ekg, view


def labels(sizes: dict[str, int], wording: dict[str, list[str]] | None = None) -> dict:
    """`{doc_id: label}`: `sizes[name]` documents labelled `name`, cycling through `wording[name]`
    when given (several wordings of one kind)."""
    out = {}
    for name, n in sizes.items():
        forms = (wording or {}).get(name) or [name]
        for i in range(n):
            out[f"{name}_{i}"] = forms[i % len(forms)]
    return out


class _TaxonomyLLM:
    """Answers P0b only, from a fixed `{label: parent}` map, read back through the label ids in
    the prompt. `replies` overrides the reply text per call, in order."""

    origin = "scripted:taxonomy"

    def __init__(self, parent_of: dict[str, str], replies: list[str | None] | None = None,
                 catalogue_id: dict[str, str] | None = None):
        self.parent_of = parent_of
        self.replies = list(replies or [])
        self.catalogue_id = catalogue_id or {}
        self.calls = []

    def complete(self, call):
        self.calls.append(call)
        if self.replies:
            r = self.replies.pop(0)
            if r is not None:
                return LLMResult(text=r, model="scripted")
        rows = re.findall(r'^(k\d+)\t\d+ document\(s\)\t"([^"]+)"', call.prompt, re.MULTILINE)
        by_parent: dict[str, list[str]] = {}
        for kid, surface in rows:
            by_parent.setdefault(self.parent_of.get(surface, surface), []).append(kid)
        items = [{"value": p, "members": m, "catalogue_id": self.catalogue_id.get(p, ""),
                  "reason": "scripted"} for p, m in by_parent.items()]
        return LLMResult(text=json.dumps({"items": items, "refused": False, "note": ""}),
                         model="scripted")


class TestLabelKeys(unittest.TestCase):
    def test_keys_are_exact_and_the_token_overlap_merge_is_gone(self):
        """`test report` and `stability test report` share 2 of 3 tokens; they stay two keys."""
        t = S1.label_table(labels({"test report": 3, "stability test report": 2}))
        self.assertEqual([r.key for r in t], ["report test", "report stability test"])

    def test_head_noun_reads_of_and_for_phrases_from_the_front(self):
        self.assertEqual(S1.head_noun("certificate of analysis"), "certificate")
        self.assertEqual(S1.head_noun("request for proposal"), "request")
        self.assertEqual(S1.head_noun("stability reports"), "report")
        self.assertEqual(S1.head_noun("process"), "process")


class TestParents(unittest.TestCase):
    def test_floor_and_cap_apply_to_parents_and_children_are_kept(self):
        lab = labels({"batch record": 4, "executed batch record": 3, "memo": 2})
        tax = {"mode": "induced",
               "assignments": {"batch record": "batch_record", "batch executed record": "batch_record",
                               "memo": "memo"},
               "parents": {"batch_record": {"name": "batch record"}, "memo": {"name": "memo"}}}
        info, groups = S1.cluster_labels(lab, max_genres=20, min_docs=5, taxonomy=tax)
        [c] = info["clusters"]
        self.assertEqual((c["genre"], c["n_docs"]), ("batch_record", 7))
        self.assertEqual([ch["label"] for ch in c["children"]],
                         ["batch record", "executed batch record"])
        # `variants` keeps its shape: strings, which Stage 3's briefing prints.
        self.assertTrue(all(isinstance(v, str) for v in c["variants"]))
        self.assertEqual(groups["memo_0"], "?")
        eb = info["evidence_budget"]
        self.assertEqual((eb["n_label_keys"], eb["n_parents"], eb["docs_kept"]), (3, 2, 7))
        self.assertEqual(eb["coverage_without_floor"], 1.0)

    def test_head_noun_fallback_groups_what_exact_keys_cannot(self):
        lab = labels({"stability report": 6, "batch report": 5, "deviation report": 4, "sop": 3})
        tax = S1.head_noun_taxonomy(S1.label_table(lab))
        info, _ = S1.cluster_labels(lab, max_genres=20, min_docs=5, taxonomy=tax)
        self.assertEqual([(c["genre"], c["n_docs"]) for c in info["clusters"]], [("report", 15)])

    def test_the_loss_cause_and_the_kept_count_are_stated(self):
        """A long tail below the floor is fragmentation; the advice says how many documents
        actually landed in a kept genre, not how many were labelled."""
        lab = labels({"invoice": 40, **{f"kind {i}": 1 for i in range(30)}})
        info, _ = S1.cluster_labels(lab, max_genres=20, min_docs=5)
        eb = info["evidence_budget"]
        self.assertEqual(eb["loss_cause"], "fragmentation")
        self.assertIn("fragmentation", eb["recommendation"])
        self.assertEqual(eb["docs_kept"], 40)
        self.assertEqual(eb["genres_that_can_reject_cues"], 1)

    def test_the_default_cap_is_twenty(self):
        self.assertEqual(S1.KNOBS["adapt.max_genres"].default, 20)


class TestP0bPartitionIsCheckedInCode(unittest.TestCase):
    def setUp(self):
        t = S1.label_table(labels({"alpha": 3, "beta": 2, "gamma": 1}))
        self.ids = {f"k{i}": r for i, r in enumerate(t, 1)}

    def test_unknown_ids_twice_placed_and_left_out(self):
        items = [{"value": "first", "members": ["k1", "k9"]},
                 {"value": "second", "members": ["k1", "k2"], "catalogue_id": "nope"}]
        assign, parents, issues = S1._read_partition(items, ids=self.ids, anchors={},
                                                     catalogue_ids={"x"})
        self.assertEqual(assign, {"alpha": "first", "beta": "second", "gamma": "gamma"})
        self.assertEqual(issues["unknown_ids"], ["k9"])
        self.assertEqual(issues["placed_twice"], ["k1"])
        self.assertEqual(issues["left_out"], ["k3"])
        self.assertEqual(issues["unknown_catalogue_ids"], ["nope"])
        self.assertIsNone(parents["second"]["from_catalogue"])


class TestInduceTaxonomy(unittest.TestCase):
    LAB = labels({"executed batch record": 6, "batch production record": 5,
                  "certificate of analysis": 7, "coa": 4, "memo": 1})
    PARENT = {"executed batch record": "batch record", "batch production record": "batch record",
              "certificate of analysis": "certificate of analysis", "coa": "certificate of analysis"}

    def run_it(self, llm, **kw):
        return S1.induce_taxonomy(llm, self.LAB, max_genres=20, log=S1.CallLog(), seed="t", **kw)

    def test_three_runs_one_kept_and_the_agreement_reported(self):
        llm = _TaxonomyLLM(self.PARENT)
        tax = self.run_it(llm)
        self.assertEqual(len(llm.calls), S1.TAXONOMY_RUNS)
        self.assertEqual(len({c.prompt for c in llm.calls}), S1.TAXONOMY_RUNS,
                         "each run sees the labels in a different order")
        self.assertEqual(tax["mode"], "induced")
        self.assertEqual(tax["stability"]["mean_ari"], 1.0)
        self.assertEqual(tax["stability"]["mean_ari_to_consensus"], 1.0)
        self.assertEqual(tax["assignments"]["batch executed record"], "batch_record")
        self.assertEqual(tax["assignments"]["coa"], "certificate_of_analysis")
        info, _ = S1.cluster_labels(self.LAB, max_genres=20, min_docs=5, taxonomy=tax)
        self.assertEqual({c["genre"]: c["n_docs"] for c in info["clusters"]},
                         {"batch_record": 11, "certificate_of_analysis": 11})

    def test_no_document_text_or_path_reaches_p0b(self):
        llm = _TaxonomyLLM(self.PARENT)
        self.run_it(llm)
        material = llm.calls[0].prompt.split("MATERIAL")[-1]
        self.assertNotIn("/", material)
        self.assertTrue(all(ln.startswith("k") for ln in material.strip().splitlines()[1:]))

    def test_an_unparseable_reply_is_retried_once_then_the_rest_carry_it(self):
        llm = _TaxonomyLLM(self.PARENT, replies=["not json", None, None, None])
        tax = self.run_it(llm)
        self.assertEqual(len(llm.calls), S1.TAXONOMY_RUNS + 1)
        self.assertEqual(tax["mode"], "induced")
        self.assertTrue(all(r["usable"] for r in tax["runs"]))

    def test_with_no_usable_reply_the_head_noun_fallback_is_used(self):
        refuse = json.dumps({"items": [], "refused": True, "note": "no"})
        tax = self.run_it(_TaxonomyLLM({}, replies=[refuse] * S1.TAXONOMY_RUNS))
        self.assertEqual(tax["mode"], "head_noun_fallback")
        self.assertEqual(tax["assignments"]["batch executed record"], "record")

    def test_a_catalogue_id_is_checked_and_an_exact_name_is_marked_lexically(self):
        cat = [{"id": "T1", "label": "batch record", "synonyms": []},
               {"id": "T2", "label": "certificate of analysis", "synonyms": ["CoA"]}]
        llm = _TaxonomyLLM(self.PARENT, catalogue_id={"batch record": "T1"})
        tax = self.run_it(llm, catalogue=cat, catalogue_info={"name": "fixture", "sha256": "s"})
        self.assertIn("REFERENCE LIST", llm.calls[0].prompt)
        self.assertEqual(tax["parents"]["batch_record"]["catalogue_match"], "taxonomy")
        self.assertEqual(tax["parents"]["certificate_of_analysis"]["from_catalogue"], "T2")
        self.assertEqual(tax["parents"]["certificate_of_analysis"]["catalogue_match"], "lexical")

    def test_a_previous_taxonomy_keeps_its_parents_and_only_new_kinds_are_asked(self):
        first = self.run_it(_TaxonomyLLM(self.PARENT))
        grown = {**self.LAB, **labels({"master batch record": 3})}
        llm = _TaxonomyLLM({**self.PARENT, "master batch record": "batch record"})
        tax = S1.induce_taxonomy(llm, grown, max_genres=20, log=S1.CallLog(), seed="t",
                                 previous=first)
        self.assertEqual(tax["n_keys_carried"], len(S1.label_table(self.LAB)))
        self.assertEqual(tax["n_keys_shown"], 1)
        self.assertIn("PARENTS ALREADY IN USE", llm.calls[0].prompt)
        self.assertEqual(tax["assignments"]["coa"], "certificate_of_analysis")

    def test_over_the_same_kinds_the_previous_taxonomy_is_not_used(self):
        """Same prompts, so the cassette replays them and an unchanged corpus keeps its digest."""
        first = self.run_it(_TaxonomyLLM(self.PARENT))
        llm = _TaxonomyLLM(self.PARENT)
        again = S1.induce_taxonomy(llm, self.LAB, max_genres=20, log=S1.CallLog(), seed="t",
                                   previous=first)
        self.assertEqual(again["n_keys_carried"], 0)
        self.assertEqual(again, first)


class TestConsensus(unittest.TestCase):
    ROWS = S1.label_table(labels({"alpha": 5, "beta": 4, "gamma": 3, "delta": 2}))

    def test_a_pair_joins_only_when_most_runs_join_it(self):
        runs = [({"alpha": "x", "beta": "x", "gamma": "y", "delta": "y"}, {}),
                ({"alpha": "x", "beta": "x", "gamma": "z", "delta": "w"}, {}),
                ({"alpha": "x", "beta": "v", "gamma": "y", "delta": "y"}, {})]
        assign, parents = S1.consensus_partition(runs, rows=self.ROWS)
        self.assertEqual(assign["alpha"], assign["beta"])        # 2 of 3 runs
        self.assertEqual(assign["gamma"], assign["delta"])       # 2 of 3 runs
        self.assertNotEqual(assign["alpha"], assign["gamma"])
        self.assertEqual(assign["alpha"], "x")                   # the name most docs were given

    def test_an_outlier_run_does_not_decide(self):
        """Two runs agree; the third splits everything. The consensus follows the two."""
        agree = {"alpha": "p", "beta": "p", "gamma": "p", "delta": "q"}
        split = {k: k for k in agree}
        assign, _ = S1.consensus_partition([(agree, {}), (split, {}), (agree, {})],
                                           rows=self.ROWS)
        self.assertEqual(len({assign[k] for k in ("alpha", "beta", "gamma")}), 1)


class _SmallKindsLLM(_TaxonomyLLM):
    """P0b as `_TaxonomyLLM`; P0c folds or pools by parent name from fixed maps."""

    def __init__(self, parent_of, fold=None, pool=None):
        super().__init__(parent_of)
        self.fold, self.pool = fold or {}, pool or {}

    def complete(self, call):
        if call.stage != "P0c":
            return super().complete(call)
        self.calls.append(call)
        kept = dict(re.findall(r"^(g\d+)\t([^\t]+)\t", call.prompt, re.MULTILINE))
        small = re.findall(r"^(s\d+)\t([^\t]+)\t", call.prompt.split("MATERIAL")[-1],
                           re.MULTILINE)
        by_name = {v: k for k, v in kept.items()}
        items, pools = [], {}
        for sid, name in small:
            if name in self.fold:
                items.append({"value": self.fold[name], "members": [sid],
                              "into": by_name[self.fold[name]]})
            elif name in self.pool:
                pools.setdefault(self.pool[name], []).append(sid)
        items += [{"value": n, "members": m, "into": ""} for n, m in pools.items()]
        return LLMResult(text=json.dumps({"items": items, "refused": False, "note": ""}),
                         model="scripted")


class TestSmallKindsPass(unittest.TestCase):
    LAB = labels({"certificate of analysis": 20, "coa": 4, "training record": 6, "cv": 5,
                  "job description": 3, "waybill": 2})
    PARENT = {"coa": "coa", "certificate of analysis": "certificate of analysis"}

    def run_it(self, llm):
        return S1.induce_taxonomy(llm, self.LAB, max_genres=20, log=S1.CallLog(), seed="t",
                                  min_share=0.25)            # floor: ceil(0.25 * 40) = 10 docs

    def test_fold_pool_and_leave(self):
        llm = _SmallKindsLLM(self.PARENT, fold={"coa": "certificate of analysis"},
                             pool={"training record": "personnel record", "cv": "personnel record",
                                   "job description": "personnel record"})
        tax = self.run_it(llm)
        self.assertEqual(sum(1 for c in llm.calls if c.stage == "P0c"), S1.TAXONOMY_RUNS)
        self.assertIn("at least 10 documents", llm.calls[-1].prompt)
        a = tax["assignments"]
        self.assertEqual(a["coa"], "certificate_of_analysis")
        self.assertEqual({a["record training"], a["cv"], a["description job"]},
                         {"personnel_record"})
        self.assertEqual(a["waybill"], "waybill")                 # left: fits nowhere
        info, _ = S1.cluster_labels(self.LAB, max_genres=20, min_share=0.25, taxonomy=tax)
        self.assertEqual({c["genre"]: c["n_docs"] for c in info["clusters"]},
                         {"certificate_of_analysis": 24, "personnel_record": 14})

    def test_a_pool_that_stays_below_the_floor_is_not_kept(self):
        llm = _SmallKindsLLM(self.PARENT, pool={"job description": "hr", "waybill": "hr"})
        tax = self.run_it(llm)
        self.assertEqual(tax["second_pass"]["pooled"], [])
        self.assertEqual(tax["assignments"]["waybill"], "waybill")

    def test_the_p0b_prompt_states_the_floor(self):
        llm = _SmallKindsLLM(self.PARENT)
        self.run_it(llm)
        self.assertIn("fewer than 10 documents does not become a genre", llm.calls[0].prompt)


@needs_ekg
class TestTheUnassignedAreNegativesForCues(unittest.TestCase):
    """A labelled document whose kind fell to `?` is an out-of-genre observation; an unlabelled
    document is not an observation at all."""

    def test_question_mark_documents_count_and_unlabelled_ones_do_not(self):
        texts = {**TEXTS, "memo_1": "INTERNAL MEMO\nShipped on board notes for the team."}
        lab = {**LABELS, "memo_1": "memo"}
        v = MemoryView(texts, labels=lab, paths={**PATHS, "memo_1": "/corp/2024/memo_1.txt"},
                       corpus_id="freight_plus_memo")

        class LLM(_ScriptedLLM):
            def _p0(self, call):
                if call.label == "memo_1":
                    return {"items": [{"value": "internal memo", "evidence": ["MEMO"]}]}
                return super()._p0(call)

        content = S1.run_stage1(v, LLM(), knobs(**{"adapt.min_genre_share": 0.2,
                                                   "adapt.grouping_docs": 11}),
                                seed="t", scan_chars=SCAN)
        ver = content["verification"]
        self.assertEqual(ver["genre_totals"].get("?"), 1)
        self.assertEqual((ver["n_docs_labelled"], ver["n_docs_grouped"]), (11, 10))
        self.assertEqual(content["leaves"]["genres[].cues"]["sample"]["basis"], "labelled")
        self.assertFalse(any("?" in p["genres"] for p in CK.genre_collisions(content["leaves"])))


@needs_ekg
class TestTheGenreQuestion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ekg.adapt.ports.profile import engine_default_role_priority, engine_vocabularies
        cls.vocab = engine_vocabularies()
        cls.content = S1.run_stage1(view(), _ScriptedLLM(), knobs(), seed="t", scan_chars=SCAN)
        cls.default_rp = engine_default_role_priority()
        cls.questions = S2.build_questions(cls.content, vocab=cls.vocab,
                                           default_role_priority=cls.default_rp)
        cls.by_id = {q["id"]: q for q in cls.questions}

    def test_each_grouped_genre_is_asked_with_its_children(self):
        q = self.by_id[f"genre:{BOL}"]
        self.assertEqual(q["kind"], "text")
        self.assertEqual(q["default"], BOL)
        self.assertEqual([c["label"] for c in q["evidence"]["children"]], ["bill of lading"])
        self.assertEqual(q["evidence"]["other_genres"], [INV])

    def test_an_artefact_without_children_is_not_asked(self):
        """Measurables written before the hierarchy have no `children`: old answer files fit."""
        old = json.loads(json.dumps(self.content))
        for c in old["grouping"]["clusters"]:
            c.pop("children")
        qs = S2.build_questions(old, vocab=self.vocab, default_role_priority=self.default_rp)
        self.assertFalse([q for q in qs if q["id"].startswith("genre:")])

    def test_rename_drop_and_a_name_another_genre_holds(self):
        q = self.by_id[f"genre:{BOL}"]
        self.assertEqual(S2.validate_answer(q, "Ocean Bill", vocab=self.vocab), "ocean_bill")
        self.assertEqual(S2.validate_answer(q, "drop", vocab=self.vocab), "drop")
        with self.assertRaisesRegex(S2.Stage2Error, "merge_types:genres"):
            S2.validate_answer(q, INV, vocab=self.vocab)
        with self.assertRaisesRegex(S2.Stage2Error, "snake_case"):
            S2.validate_answer(q, "bill/lading", vocab=self.vocab)

    def test_a_declined_genre_question_keeps_the_genre(self):
        got = S2.apply_answers(self.questions, {}, vocab=self.vocab)
        r = got["rulings"][f"genre:{BOL}"]
        self.assertTrue(r["declined"])
        self.assertEqual(r["value"], BOL)


class TestRenameAndDropInStage3(unittest.TestCase):
    @staticmethod
    def _profile(*names):
        return {"name": None, "entity_types": ["vessel"], "note_types": [], "resolvers": [],
                "guard_token_pairs": [],
                "genres": [{"name": n, "cues": [f"{n} cue"], "filename_tokens": [n[:3]],
                            "formats": ["txt"], "authority": "medium"} for n in names],
                "date_rules": {"path_patterns": [], "filename_patterns": [],
                               "content_patterns": [], "venues": []}}

    @staticmethod
    def _rulings(**values):
        return {"content": {"rulings": {
            f"genre:{g}": {"leaf": "genres[].name", "group": g, "value": v, "source": "operator",
                           "declined": False, "rationale": ""} for g, v in values.items()}}}

    def _reconcile(self, profile, rulings, prov=None):
        return S3.reconcile(profile, measurables={"content": {"leaves": {}}},
                            rulings_art=rulings, provenance=prov if prov is not None else {})

    def test_a_rename_keeps_the_measured_name_for_the_briefing(self):
        p = self._profile("bill_of_lading", "invoice")
        prov = {"genres[bill_of_lading].cues": {"source": "measured"}}
        rec = self._reconcile(p, self._rulings(bill_of_lading="ocean_bill"), prov)
        self.assertEqual([g["name"] for g in p["genres"]], ["ocean_bill", "invoice"])
        self.assertEqual(p["genres"][0]["measured_as"], "bill_of_lading")
        self.assertIn("genres[ocean_bill].cues", prov)
        self.assertEqual([a["rule"] for a in rec["actions"]], ["genre_renamed_by_ruling"])
        measurables = {"content": {"grouping": {"clusters": [
            {"genre": "bill_of_lading", "label_surface": "bill of lading", "variants": [],
             "n_docs": 5}]}, "leaves": {}}}
        brief = S3.genre_briefing_payload(p["genres"][0], measurables=measurables,
                                          entity_types=["vessel"], note_types=[])
        self.assertIn("kind of document: ocean_bill", brief)
        self.assertIn('call it: "bill of lading"', brief)

    def test_drop_sweeps_the_genre(self):
        p = self._profile("bill_of_lading", "invoice")
        rec = self._reconcile(p, self._rulings(invoice="drop"))
        self.assertEqual([g["name"] for g in p["genres"]], ["bill_of_lading"])
        self.assertIn("genre_dropped_sweeps_its_signals", [a["rule"] for a in rec["actions"]])

    def test_renaming_onto_another_genre_is_refused(self):
        p = self._profile("bill_of_lading", "invoice")
        rec = self._reconcile(p, self._rulings(bill_of_lading="invoice"))
        self.assertEqual([r["rule"] for r in rec["refusals"]],
                         ["genre_renamed_onto_another_genre"])
        self.assertEqual([g["name"] for g in p["genres"]], ["bill_of_lading", "invoice"])


class TestPromptP0b(unittest.TestCase):
    def test_p0b_is_registered_and_reads_labels_only(self):
        self.assertIs(PR.PROMPTS["P0b"], PR.P0b)
        self.assertIs(PR.PROMPTS["P0c"], PR.P0c)
        self.assertFalse(PR.P0b.requires_evidence)
        self.assertIn("FORM AND FUNCTION", PR.P0b.task)


if __name__ == "__main__":
    unittest.main()


class TestStabilityCountsTheMergedConcept(unittest.TestCase):
    def test_five_wordings_each_seen_once_are_one_stable_concept(self):
        """`lot_number`, `batch_lot`, … each proposed in one round: no name clears the floor, the
        concept does."""
        names = ["lot_number", "batch_lot", "manufacturing_batch", "lot_batch_number", "lot_batch"]
        rows = [{"value": n, "m": 1, "M": 5, "rounds_seen": [i + 1], "evidence": [f"d{i}"],
                 "n_evidence": 1} for i, n in enumerate(names)]
        reply = ({"items": [{"value": "manufacturing_batch", "merged_from": [1, 2, 3, 4, 5]}]},
                 {"dropped": []}, None)
        items, meta, res = reply[0]["items"], reply[1], reply[2]
        out = S1.consolidate_fold(leaf="entity_types", group="", rows=rows, m_total=5,
                                  answer=(items, meta, res), log=S1.CallLog())
        [item] = out["items"]
        self.assertEqual((item["m"], item["stability"]), (5, 1.0))
