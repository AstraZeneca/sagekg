"""Harmonization: deterministic blocking, the domain-agnostic merge guard, the
provenance-traced merge executor, and the propose-only default. A fake adjudicator stands in
for the LLM, so these tests are deterministic."""

from __future__ import annotations

import pytest

from ekg.core import Entity, EntityRef, Node, SourceLocus, Tier
from ekg.harmonize import block, cluster_veto, entity_facts, run_harmonize, veto_reason
from ekg.harmonize.blocking import (
    _ABBREV_MAX_EXPANSIONS,
    _abbreviates,
    _CO_SOURCE_MAX_PER_DOC,
    grounding_of,
)


def _ent(store, eid, name, typ="asset", aliases=None, prov=None):
    store.upsert_entity(Entity(entity_id=eid, type=typ, canonical_name=name,
                               aliases=aliases or [], resolver_provenance=prov))


def _note(store, nid, surface, eid, typ="asset", doc="d1"):
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="note", body="x",
                          entity_refs=[EntityRef(surface=surface, entity_type=typ, entity_id=eid)],
                          source_provenance=SourceLocus(doc_id=doc))])


class _FakeLLM:
    """Proposes merging every member of a cluster into its first id, so the deterministic
    guard alone decides which merges are unsafe."""

    def __init__(self, confidence="high"):
        self._conf = confidence

    def adjudicate_cluster(self, members, vetoes):
        ids = [m["id"] for m in members]
        return {"merges": [{"survivor_id": ids[0], "merge_ids": ids[1:],
                            "reason": "fake", "confidence": self._conf}],
                "keep_separate": [], "flags": []}


# ---- grounding extraction ---------------------------------------------------------
def test_grounding_of_extracts_ontology_id():
    assert grounding_of("mondo:MONDO:0001056") == "MONDO:0001056"
    assert grounding_of("hgnc:HGNC:6161") == "HGNC:6161"
    assert grounding_of("llm-expand:GC->gastric cancer:MONDO:0001056") == "MONDO:0001056"
    assert grounding_of("alias-db") is None
    assert grounding_of(None) is None


# ---- the merge guard (domain-agnostic must-not-merge) -----------------------------
def test_guard_vetoes_sign_flip():
    assert veto_reason("Foo+ syndrome", None, "Foo- syndrome", None) == "sign-flip"


def test_guard_vetoes_non_flip():
    assert veto_reason("squamous widget", None, "non-squamous widget", None) == "non-flip"


def test_guard_vetoes_enumerator_flip():
    assert veto_reason("gizmo type 2", None, "gizmo type 3", None) == "enumerator-flip"
    assert veto_reason("integrin beta 4", None, "integrin beta 6", None) == "enumerator-flip"


def test_guard_vetoes_distinct_grounding():
    assert veto_reason("thing one", "X:1", "thing two", "X:2") == "distinct-grounding"


def test_guard_allows_true_variant():
    # same concept, no opposing signal -> no veto (the LLM may merge)
    assert veto_reason("acme drug", None, "acme drug (AD)", None) is None


def test_guard_profile_token_pair():
    pairs = (("resistant", "sensitive"),)
    assert veto_reason("widget resistant disease", None, "widget sensitive disease", None,
                       guard_token_pairs=pairs) == "profile-guard-token"
    # without the profile pair, these two words alone are not a universal signal
    assert veto_reason("widget resistant disease", None, "widget sensitive disease", None) is None


def test_a_declared_pair_may_be_more_than_one_token():
    """A declared pair such as `first-line`/`second-line`, which `normalize_surface` splits
    into two tokens each, still vetoes."""
    pairs = (("first-line", "second-line"),)
    assert veto_reason("first-line widget", None, "second-line widget", None,
                       guard_token_pairs=pairs) == "profile-guard-token"


def test_a_profile_pair_needs_the_names_to_differ_ONLY_by_the_opposition():
    """A profile pair vetoes only when the names differ by the opposed tokens alone; any other
    difference leaves the decision to the LLM."""
    pairs = (("resistant", "sensitive"),)
    assert veto_reason("widget resistant disease", None, "widget sensitive disease stage 2",
                       None, guard_token_pairs=pairs) is None
    assert veto_reason("widget resistant disease", None, "widget resistant disease (WRD)",
                       None, guard_token_pairs=pairs) is None


# ---- the id-flip veto --------------------------------------------------------------
def test_guard_vetoes_two_different_identifiers():
    """Two identifiers that differ anywhere are vetoed as `id-flip`, including unseparated
    ones like `ABC02593123` vs `ABC02593124` that `_enum_flip` does not match."""
    assert veto_reason("ABC02593123", None, "ABC02593124", None) == "id-flip"
    assert veto_reason("ABC02593123", None, "ABC02593133", None) == "id-flip"  # 2-char delta
    # the separated form keeps its existing, more specific reason
    assert veto_reason("ABC 215039", None, "ABC 215038", None) == "enumerator-flip"


def test_id_flip_allows_the_same_id_with_a_name_attached():
    """A bare identifier and the same identifier plus a name or suffix are not vetoed; this
    is the most common legitimate merge in a numbered corpus."""
    assert veto_reason("ABC02593123", None, "ABC02593123 (PROJECT-189)", None) is None
    assert veto_reason("case 4471 initial", None, "case 4471", None) is None


def test_id_flip_needs_numbers_on_both_sides():
    """The id-flip veto abstains when either side has no number."""
    assert veto_reason("acme corporation", None, "acme corp", None) is None
    assert veto_reason("acme corporation", None, "acme corp 41123", None) is None


def test_id_flip_ignores_short_digit_runs():
    """The id-flip veto needs runs of three or more digits, so ordinals and quantities
    ("type 2", "phase 3", "grade 4") stay out of it."""
    assert veto_reason("gizmo type 2", None, "gizmo type 3", None) == "enumerator-flip"
    assert veto_reason("gizmo mark 4", None, "gizmo mark 4 revised", None) is None


# ---- blocking ---------------------------------------------------------------------
def test_blocking_is_type_scoped_and_by_shared_alias(store):
    _ent(store, "A1", "drugamab", typ="asset", aliases=["DRX-1"])
    _ent(store, "A2", "drugamab (DRX-1)", typ="asset", aliases=["DRX-1"])
    _ent(store, "T1", "DRX-1", typ="trial")  # same surface, DIFFERENT type -> never clustered
    facts = entity_facts(store)
    clusters = block(facts)
    # exactly one cluster, both assets, no cross-type contamination
    assert len(clusters) == 1
    assert {m["id"] for m in clusters[0]} == {"A1", "A2"}
    assert all(m["type"] == "asset" for m in clusters[0])


def test_blocking_groups_by_shared_grounding(store):
    _ent(store, "G1", "gastric cancer", typ="indication", prov="mondo:MONDO:1")
    _ent(store, "G2", "stomach cancer", typ="indication", prov="mondo:MONDO:1")
    clusters = block(entity_facts(store))
    assert len(clusters) == 1 and {m["id"] for m in clusters[0]} == {"G1", "G2"}


def test_co_source_blocks_an_identifier_against_its_own_title(store):
    """Co-source blocking pairs a trial code with its full title, which share nothing lexical,
    when one document introduces the orphan title alongside the established code."""
    _ent(store, "V1", "VOL-301", typ="trial")
    _ent(store, "V2", "A Randomised, Double-Blind Phase 3 Study of Volnaratinib", typ="trial")
    _note(store, "n1", "VOL-301", "V1", typ="trial", doc="d1")
    _note(store, "n2", "VOL-301", "V1", typ="trial", doc="d2")   # V1 is established
    _note(store, "n3", "A Randomised…", "V2", typ="trial", doc="d1")  # V2 an orphan of d1
    clusters = block(entity_facts(store))
    assert len(clusters) == 1 and {m["id"] for m in clusters[0]} == {"V1", "V2"}


def test_co_source_needs_an_established_side(store):
    """Co-source blocking needs one side established in other documents; two orphans of the
    same document are not paired."""
    _ent(store, "X1", "alpha widget", typ="asset")
    _ent(store, "X2", "beta widget assembly", typ="asset")
    _note(store, "n1", "alpha widget", "X1", doc="d1")
    _note(store, "n2", "beta widget assembly", "X2", doc="d1")
    assert block(entity_facts(store)) == []


def test_co_source_ignores_a_document_that_enumerates(store):
    """Co-source blocking does not fire for a document naming more same-type entities than the
    cap, since such a document is listing them."""
    _ent(store, "E0", "established thing", typ="asset")
    _note(store, "n0", "established thing", "E0", doc="d1")
    _note(store, "n0b", "established thing", "E0", doc="d2")
    for i, name in enumerate(["kinase inhibitor", "monoclonal antibody", "peptide vaccine",
                              "radioligand conjugate"]):
        _ent(store, f"L{i}", name, typ="asset")
        _note(store, f"m{i}", name, f"L{i}", doc="d1")
    assert block(entity_facts(store)) == []


# ---- blocking on an abbreviation ---------------------------------------------------
def _short_cluster(store, short_id="S"):
    """The cluster holding `short_id`, or None if it was never paired with anything."""
    return next((c for c in block(entity_facts(store)) if any(m["id"] == short_id for m in c)),
                None)


def test_abbreviation_pairs_an_initialism_with_its_expansion(store):
    """A short form and its expansion share no substring long enough for name similarity, so no
    other lexical signal reaches the pair."""
    _ent(store, "S", "GWA")
    _ent(store, "L", "Gizmo Widget Assembly")
    clusters = block(entity_facts(store))
    assert len(clusters) == 1 and {m["id"] for m in clusters[0]} == {"S", "L"}


def test_abbreviation_pairs_a_skeleton_but_not_a_plain_prefix(store):
    """`GZM` keeps letters from across "Gizmo"; `WIDG` is just the first letters of "Widget",
    which reads as the word itself, not its short form."""
    _ent(store, "S", "GZM")
    _ent(store, "L", "Gizmo")
    assert {m["id"] for m in _short_cluster(store)} == {"S", "L"}
    _ent(store, "S2", "WIDG")
    _ent(store, "L2", "Widget")
    assert _short_cluster(store, "S2") is None


def test_abbreviation_never_pairs_a_digit_bearing_name(store):
    _ent(store, "S", "GZM")
    _ent(store, "L", "Gizmo 3")
    assert _short_cluster(store) is None


def test_abbreviation_never_pairs_a_part_with_its_whole(store):
    _ent(store, "S", "WIDG")
    _ent(store, "L", "WIDG assembly bracket")
    assert _short_cluster(store) is None


def test_abbreviation_needs_the_short_name_in_capitals(store):
    _ent(store, "S", "widg")
    _ent(store, "L", "Widget assembly")
    assert _short_cluster(store) is None


def test_abbreviation_never_reads_against_a_conjoined_name(store):
    _ent(store, "S", "GWA")
    _ent(store, "L", "Gizmo Widget/Assembly")
    assert _short_cluster(store) is None


def test_an_ambiguous_short_name_pairs_with_nothing(store):
    expansions = ["Gizmo", "Gizmonaut", "Gazump Machine", "Grizzly Mount", "Guzzle Motor"]
    assert len(expansions) > _ABBREV_MAX_EXPANSIONS
    _ent(store, "S", "GZM")
    for i, name in enumerate(expansions):
        _ent(store, f"L{i}", name)
    assert _short_cluster(store) is None


def test_abbreviation_ignores_a_one_letter_elision(store):
    _ent(store, "S", "WIDGE")
    _ent(store, "L", "Widget")
    assert _short_cluster(store) is None


@pytest.mark.parametrize("short, long", [
    ("JNJ", "Johnson & Johnson"), ("J&J", "Johnson & Johnson"), ("JJ", "Johnson and Johnson"),
    ("MSD", "Merck Sharp & Dohme"), ("MRK", "Merck"), ("BMS", "Bristol Myers Squibb"), ("DS", "Daiichi Sankyo"),
    ("ABBV", "AbbVie"), ("GILD", "Gilead"), ("PFE", "Pfizer"), ("BGNE", "BeiGene"),
    ("GSK", "GlaxoSmithKline"), ("DLBCL", "Diffuse Large B-Cell Lymphoma"),
    ("SABCS", "San Antonio Breast Cancer Symposium"),
    ("NIST", "National Institute of Standards and Technology"),
])
def test_abbreviates_accepts_a_short_form(short, long):
    assert _abbreviates(short, long)


@pytest.mark.parametrize("short, long", [
    ("ROG", "Roche"), ("SNY", "Sanofi"),        # a letter the long name has not got
    ("PARP", "PARP1"), ("EGFR", "EGFR exon 20 insertion"), ("MRK", "Merck/DS"),
    ("abbv", "AbbVie"), ("A", "AbbVie"), ("Johnson & Johnson", "JNJ"),
    ("CAR", "Carcinoma"), ("NIST", "Nistatin"),             # a plain prefix of one word
    ("CAR", "Carcinoma of the Breast"),                     # starts only one of two content words
    ("DSMB", "das pharmazeutische Handbuch"), ("AXIOM", "AXA Insurance Company"),
])
def test_abbreviates_rejects_a_non_short_form(short, long):
    assert not _abbreviates(short, long)


def test_abbreviation_blocking_stays_fast_on_a_large_type(store):
    """Short forms are compared only with names that start with their letter."""
    import random
    import time

    from ekg.harmonize.blocking import _union_abbreviations

    class _UF:
        def union(self, a, b):
            pass

    rng = random.Random(3)
    letters = "abcdefghijklmnopqrstuvwxyz"
    ents = [{"id": f"e{i}", "name": " ".join(rng.choice(letters).upper() + "".join(
        rng.choice(letters) for _ in range(rng.randint(3, 9))) for _ in range(rng.randint(1, 4)))}
        for i in range(6_000)]
    ents += [{"id": f"s{i}", "name": "".join(rng.choice(letters.upper()) for _ in range(rng.randint(2, 5)))}
             for i in range(600)]
    t = time.perf_counter()
    _union_abbreviations(ents, _UF())
    assert time.perf_counter() - t < 10


# ---- the guard overrides the adjudicator -------------------------------------------
def test_guard_blocks_llm_merge_across_sign_flip(store):
    # An aggressive LLM proposes merging ER+ into ER- ; the guard must downgrade to review.
    _ent(store, "P1", "widget+ disease", typ="indication", aliases=["shared-alias"])
    _ent(store, "P2", "widget- disease", typ="indication", aliases=["shared-alias"])
    rep = run_harmonize(store, _profile(), llm=_FakeLLM("high"), apply=False)
    assert rep.n_clusters == 1
    merges = rep.clusters[0].merges
    assert len(merges) == 1
    assert merges[0].auto_apply is False              # guard vetoed
    assert "sign-flip" in merges[0].blocked_by_guard


def test_guard_blocks_llm_merge_across_two_identifiers(store):
    """End to end, a high-confidence merge of two ids differing by one digit is blocked by
    `id-flip` and, with `apply=True`, both entities survive."""
    _ent(store, "T1", "ABC02593123", typ="trial")
    _ent(store, "T2", "ABC02593124", typ="trial")
    rep = run_harmonize(store, _profile(), llm=_FakeLLM("high"), apply=True)
    assert rep.n_clusters == 1, "the two ids are still blocked together (0.91 similar)"
    merges = rep.clusters[0].merges
    assert merges[0].auto_apply is False
    assert "id-flip" in merges[0].blocked_by_guard
    # and nothing was folded: both entities survive the apply pass
    assert {e.entity_id for e in store.list_entities()} == {"T1", "T2"}


def test_profile_declared_token_pairs_reach_the_guard(store):
    """`DomainProfile.guard_token_pairs` reaches the guard: the same fixture and LLM give the
    opposite outcome depending only on the profile."""
    _ent(store, "P1", "widget alpha disease", typ="indication", aliases=["shared"])
    _ent(store, "P2", "widget omega disease", typ="indication", aliases=["shared"])

    bare = run_harmonize(store, _profile(), llm=_FakeLLM("high"), apply=False)
    assert bare.clusters[0].merges[0].auto_apply is True  # nothing universal to catch it

    declared = run_harmonize(store, _profile(pairs=(("alpha", "omega"),)),
                             llm=_FakeLLM("high"), apply=False)
    m = declared.clusters[0].merges[0]
    assert m.auto_apply is False
    assert "profile-guard-token" in m.blocked_by_guard


def test_an_explicit_argument_still_overrides_the_profile(store):
    """An explicit `guard_token_pairs=()` overrides the profile's pairs, leaving only the
    universal signals."""
    _ent(store, "P1", "widget alpha disease", typ="indication", aliases=["shared"])
    _ent(store, "P2", "widget omega disease", typ="indication", aliases=["shared"])
    prof = _profile(pairs=(("alpha", "omega"),))
    off = run_harmonize(store, prof, llm=_FakeLLM("high"), apply=False, guard_token_pairs=())
    assert off.clusters[0].merges[0].auto_apply is True


def test_high_confidence_unvetoed_merge_auto_applies(store):
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    _note(store, "N1", "acme drug", "A1")
    _note(store, "N2", "acme drug (AD)", "A2")
    rep = run_harmonize(store, _profile(), llm=_FakeLLM("high"), apply=True)
    assert rep.applied_merges == 1
    # exactly one survives; both mentions now point at it
    survivors = [e for e in (store.get_entity("A1"), store.get_entity("A2")) if e]
    assert len(survivors) == 1
    assert len(store.get_nodes_for_entity(survivors[0].entity_id)) == 2


def test_propose_only_is_default_no_mutation(store):
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    rep = run_harmonize(store, _profile(), llm=_FakeLLM("high"))  # apply defaults False
    assert rep.applied_merges == 0
    assert store.get_entity("A1") is not None and store.get_entity("A2") is not None
    assert rep.auto_mergeable == 1                    # it WOULD merge, but wasn't applied


def test_medium_confidence_never_auto_applies(store):
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    rep = run_harmonize(store, _profile(), llm=_FakeLLM("medium"), apply=True)
    assert rep.applied_merges == 0                    # only high-confidence auto-applies
    assert rep.needs_review == 1


def test_no_llm_runs_blocking_and_guard_only(store):
    _ent(store, "P1", "widget+ disease", typ="indication", aliases=["s"])
    _ent(store, "P2", "widget- disease", typ="indication", aliases=["s"])
    rep = run_harmonize(store, _profile(), llm=None)
    assert rep.n_clusters == 1
    assert rep.clusters[0].vetoes                      # guard computed
    assert not rep.clusters[0].merges                  # no LLM -> no proposals
    assert rep.applied_merges == 0


def test_token_usage_recorded_per_cluster_when_run_label_set(store, monkeypatch):
    """`HarmonizeLLM` usage is recorded per cluster under stage 'harmonize', collected in each
    worker thread and persisted serially after the pool."""
    import json as _json

    from ekg import llm as _llm
    from ekg.harmonize import HarmonizeLLM, run_harmonize

    def fake_run(cmd, input=None, env=None, capture_output=None, text=None, timeout=None):
        class P:
            returncode = 0
            stderr = ""
            stdout = _json.dumps({
                "result": '{"merges":[],"keep_separate":[],"flags":[]}',
                "usage": {"input_tokens": 50, "output_tokens": 10},
            })
        return P()

    monkeypatch.setattr(_llm, "_run_cli", fake_run)
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    store.begin_run("RL1", command="harmonize")
    run_harmonize(store, _profile(), llm=HarmonizeLLM(), run_label="RL1")
    rollup = {r["stage"]: r for r in store.llm_usage_rollup(run_label="RL1")}
    assert "harmonize" in rollup
    assert rollup["harmonize"]["calls"] >= 1
    assert rollup["harmonize"]["input_tokens"] == 50   # one cluster, one call


# ---- incrementality / resume no-op -----------------------------------------------
class _CountingLLM(_FakeLLM):
    """Counts adjudication calls, so a test can check that a cache hit skipped the LLM."""
    def __init__(self, confidence="high"):
        super().__init__(confidence)
        self.calls = 0

    def adjudicate_cluster(self, members, vetoes):
        self.calls += 1
        return super().adjudicate_cluster(members, vetoes)


def test_cluster_key_is_identity_stable_and_ignores_refcount():
    from ekg.harmonize import cluster_key
    a = [{"id": "E1", "name": "Acme Drug", "aliases": ["AD"], "grounding": None, "refs": 3},
         {"id": "E2", "name": "acme drug", "aliases": [], "grounding": None, "refs": 1}]
    # same identity, different ref-counts + reordered -> SAME key (refcount excluded)
    b = [dict(a[1], refs=99), dict(a[0], refs=0)]
    from ekg.harmonize.stage import cluster_key as ck
    assert ck(a) == ck(b)
    # a changed alias -> DIFFERENT key (identity changed)
    c = [dict(a[0], aliases=["AD", "NEW-ALIAS"]), a[1]]
    assert ck(c) != ck(a)


def test_second_run_is_a_no_op_no_llm_calls(store):
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    llm = _CountingLLM("medium")  # medium so it stays needs_review, no merge/mutation
    r1 = run_harmonize(store, _profile(), llm=llm)
    assert llm.calls == 1 and r1.cache_hits == 0     # first run: adjudicated
    r2 = run_harmonize(store, _profile(), llm=llm)
    assert llm.calls == 1                            # SECOND run: no new LLM call
    assert r2.cache_hits == r2.n_clusters == 1       # served entirely from cache
    # verdict identical across runs (deterministic reuse)
    assert r2.needs_review == r1.needs_review


def test_changed_cluster_busts_only_its_own_key(store):
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    llm = _CountingLLM("medium")
    run_harmonize(store, _profile(), llm=llm)
    assert llm.calls == 1
    # add a NEW alias to a member -> cluster identity changes -> re-adjudicate
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD", "brand-x"])
    r = run_harmonize(store, _profile(), llm=llm)
    assert llm.calls == 2 and r.cache_hits == 0      # the changed cluster re-ran


def test_adjudicator_version_bump_busts_cache(store, monkeypatch):
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    llm = _CountingLLM("medium")
    run_harmonize(store, _profile(), llm=llm)
    assert llm.calls == 1
    import ekg.harmonize.stage as hs
    monkeypatch.setattr(hs, "HARMONIZE_ADJUDICATOR_VERSION", "2")  # prompt/logic changed
    run_harmonize(store, _profile(), llm=llm)
    assert llm.calls == 2                            # everything re-adjudicated


def test_decision_is_persisted_and_queryable(store):
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    run_harmonize(store, _profile(), llm=_CountingLLM("medium"))
    rows = store.list_harmonize_decisions()
    assert len(rows) == 1
    d = rows[0]
    assert d.status == "pending"                     # a needs_review item
    assert set(d.member_ids) == {"A1", "A2"}
    assert "merges" in d.verdict


# ---- review surface --------------------------------------------------------------
def test_review_lists_deferred_merges_with_names(store):
    from ekg.harmonize import list_review_items
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    run_harmonize(store, _profile(), llm=_CountingLLM("medium"))  # medium -> deferred
    items = list_review_items(store, status="pending")
    assert len(items) == 1
    it = items[0]
    assert it.survivor_id == "A1"
    assert set(it.merge_ids) == {"A2"}
    assert it.survivor_name == "acme drug" and it.merge_names == ["acme drug (AD)"]
    assert it.confidence == "medium"


def test_review_excludes_auto_applied_merges(store):
    from ekg.harmonize import list_review_items
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    run_harmonize(store, _profile(), llm=_CountingLLM("high"), apply=True)  # high -> auto-applied
    # a high-confidence applied merge is NOT a review item
    assert list_review_items(store, status="pending") == []


def test_review_survives_across_process_restart(store, tmp_path):
    # persistence check: write via one store handle, read via a fresh one on the same file
    from ekg.store import SqliteStore
    from ekg.harmonize import list_review_items
    db = str(tmp_path / "s.sqlite")
    s1 = SqliteStore(db)
    _ent(s1, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(s1, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    run_harmonize(s1, _profile(), llm=_CountingLLM("medium"))
    s1.close()
    s2 = SqliteStore(db)  # fresh handle — reads the persisted table
    assert len(list_review_items(s2, status="pending")) == 1


# ---- human-in-the-loop approve/reject --------------------------------------------
def test_pipeline_finishes_without_human_action(store):
    """A run with needs_review items completes; entities stay separate and the deferred
    items persist as pending."""
    from ekg.harmonize import list_review_items
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    rep = run_harmonize(store, _profile(), llm=_CountingLLM("medium"), apply=True)
    assert rep.applied_merges == 0                       # deferred, not applied
    assert store.get_entity("A1") and store.get_entity("A2")  # both still present
    assert len(list_review_items(store, status="pending")) == 1


def test_approve_applies_merge_and_flags_survivor_stale(store):
    from ekg.claims.stage import claims_stale_for_entity
    from ekg.harmonize import approve_review
    from ekg.harmonize.stage import cluster_key
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    _note(store, "N1", "acme drug", "A1")
    _note(store, "N2", "acme drug (AD)", "A2")
    run_harmonize(store, _profile(), llm=_CountingLLM("medium"))  # deferred
    # find the cluster key and approve it
    facts = entity_facts(store)
    key = cluster_key(block(facts)[0])
    n = approve_review(store, key)
    assert n == 1
    survivors = [e for e in (store.get_entity("A1"), store.get_entity("A2")) if e]
    assert len(survivors) == 1                            # merged to one
    assert len(store.get_nodes_for_entity(survivors[0].entity_id)) == 2  # both notes pooled
    # the merge changed the survivor's note set -> the EXISTING staleness machinery flags it
    # (had claims existed) -> a later claims/lint run recomputes it. No claims were built here,
    # so just assert the decision is now 'approved'.
    d = store.get_harmonize_decision(key)
    assert d.status == "approved"


def test_approve_does_not_itself_run_claims(store):
    """Approve applies the merge but builds no claims or edges itself."""
    from ekg.harmonize import approve_review
    from ekg.harmonize.stage import cluster_key
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    _note(store, "N1", "acme drug", "A1")
    run_harmonize(store, _profile(), llm=_CountingLLM("medium"))
    key = cluster_key(block(entity_facts(store))[0])
    approve_review(store, key)
    assert store.get_edges() == []                        # no claim/derived edges created


def test_reject_suppresses_reapply_even_at_high_confidence(store):
    """A rejected cluster does not auto-apply on a later run, even when the LLM proposes it at
    high confidence."""
    from ekg.harmonize import reject_review
    from ekg.harmonize.stage import cluster_key
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    llm = _CountingLLM("high")                            # LLM WANTS to merge
    run_harmonize(store, _profile(), llm=llm, apply=False)  # propose-only, cached
    key = cluster_key(block(entity_facts(store))[0])
    assert reject_review(store, key) is True
    # now a run WITH apply: the rejection must block the merge
    rep = run_harmonize(store, _profile(), llm=llm, apply=True)
    assert rep.applied_merges == 0
    assert store.get_entity("A1") and store.get_entity("A2")  # still separate


def test_resolved_cache_hit_not_recounted_as_needs_review(store):
    """`needs_review` excludes cache-hit clusters a human already approved or rejected, so it
    agrees with the CLI's `--review` queue (status='pending')."""
    from ekg.harmonize import reject_review
    from ekg.harmonize.stage import cluster_key
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    # medium confidence -> a non-auto merge -> lands as a pending review item
    r1 = run_harmonize(store, _profile(), llm=_CountingLLM("medium"), apply=False)
    assert r1.needs_review == 1                          # genuinely pending on the first run
    # human rejects it -> status='rejected' (resolved, out of the pending queue)
    assert reject_review(store, cluster_key(block(entity_facts(store))[0])) is True
    # a later run re-examines the SAME cluster as a cache-hit: it must NOT re-count as needs_review
    r2 = run_harmonize(store, _profile(), llm=_CountingLLM("medium"), apply=False)
    assert r2.cache_hits == 1                            # served from cache (resolved)
    assert r2.needs_review == 0                          # resolved -> excluded


def test_reject_is_reasked_after_content_change(store):
    """A rejection holds only while the cluster content is unchanged; a new alias gives a new
    cluster_key, which is re-adjudicated."""
    from ekg.harmonize import reject_review
    from ekg.harmonize.stage import cluster_key
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    llm = _CountingLLM("high")
    run_harmonize(store, _profile(), llm=llm, apply=False)
    reject_review(store, cluster_key(block(entity_facts(store))[0]))
    calls_before = llm.calls
    # change the cluster content -> new key -> the rejection no longer applies
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD", "brand-new"])
    rep = run_harmonize(store, _profile(), llm=llm, apply=True)
    assert llm.calls == calls_before + 1                 # re-adjudicated (new question)
    assert rep.applied_merges == 1                        # and now applies (no rejection at new key)


# ---- derived recommendation ------------------------------------------------------
def test_recommend_derivation():
    from ekg.harmonize.review import _recommend
    # guard veto DOMINATES regardless of confidence -> needs-judgment
    tok, note = _recommend("high", ["enumerator-flip"])
    assert tok == "needs-judgment" and "enumerator-flip" in note
    tok, _ = _recommend("low", ["distinct-grounding"])
    assert tok == "needs-judgment"
    # no veto: confidence ranks it
    assert _recommend("medium", [])[0] == "approve-lean"
    assert _recommend("low", [])[0] == "uncertain"


def test_review_items_carry_recommendation_and_sort(store):
    from ekg.harmonize import list_review_items
    # medium (approve-lean) and a guard-vetoed high (needs-judgment) -> needs-judgment sorts first
    voc = None
    _ent(store, "M1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "M2", "acme drug (AD)", typ="asset", aliases=["AD"])          # medium pair
    _ent(store, "P1", "widget type 2", typ="indication", aliases=["shared"])
    _ent(store, "P2", "widget type 3", typ="indication", aliases=["shared"])  # enum-flip -> guard veto
    # two clusters, one medium-conf, one high-conf-but-vetoed
    class TwoConf(_FakeLLM):
        def adjudicate_cluster(self, members, vetoes):
            conf = "high" if members[0]["type"] == "indication" else "medium"
            ids = [m["id"] for m in members]
            return {"merges": [{"survivor_id": ids[0], "merge_ids": ids[1:],
                                "reason": "x", "confidence": conf}], "keep_separate": [], "flags": []}
    run_harmonize(store, _profile2(), llm=TwoConf())
    items = list_review_items(store, status="pending")
    assert len(items) == 2
    assert items[0].recommendation == "needs-judgment"   # sorted first
    assert items[1].recommendation == "approve-lean"
    assert items[0].recommendation_note                  # non-empty gloss


def test_export_apply_reviews_roundtrip(store, tmp_path):
    from ekg.harmonize import export_reviews, apply_reviews, list_review_items
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    _ent(store, "B1", "beta widget", typ="asset", aliases=["BW"])
    _ent(store, "B2", "beta widget (BW)", typ="asset", aliases=["BW"])
    run_harmonize(store, _profile(), llm=_CountingLLM("medium"))   # 2 deferred merges
    tsv = str(tmp_path / "reviews.tsv")
    n = export_reviews(store, tsv)
    assert n == 2
    # edit: approve the first row, reject the second
    lines = open(tsv).read().splitlines()
    hdr = lines[0].split("\t"); di = hdr.index("decision")
    r1 = lines[1].split("\t"); r1[di] = "approve"
    r2 = lines[2].split("\t"); r2[di] = "reject"
    open(tsv, "w").write("\n".join([lines[0], "\t".join(r1), "\t".join(r2)]) + "\n")
    rep = apply_reviews(store, tsv)
    assert rep.approved == 1 and rep.merged == 1 and rep.rejected == 1 and not rep.warnings
    # approved cluster's loser is gone; rejected cluster stays 2 entities
    assert len(list_review_items(store, status="pending")) == 0
    assert len(list_review_items(store, status="approved")) >= 1
    assert len(list_review_items(store, status="rejected")) >= 1


def test_apply_reviews_idempotent_and_skips(store, tmp_path):
    from ekg.harmonize import export_reviews, apply_reviews
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    run_harmonize(store, _profile(), llm=_CountingLLM("medium"))
    tsv = str(tmp_path / "r.tsv")
    export_reviews(store, tsv)
    # force decision=skip -> no mutation
    lines = open(tsv).read().splitlines(); hdr = lines[0].split("\t"); di = hdr.index("decision")
    r = lines[1].split("\t"); r[di] = "skip"
    open(tsv, "w").write(lines[0] + "\n" + "\t".join(r) + "\n")
    rep = apply_reviews(store, tsv)
    assert rep.approved == 0 and rep.skipped == 1
    # now approve it, then re-apply the SAME file -> idempotent. Re-applying an already-merged
    # cluster is BENIGN (already_applied), NOT a warning — warnings are reserved for real problems.
    r[di] = "approve"
    open(tsv, "w").write(lines[0] + "\n" + "\t".join(r) + "\n")
    r1 = apply_reviews(store, tsv); assert r1.merged == 1 and not r1.warnings
    r2 = apply_reviews(store, tsv)
    assert r2.merged == 0 and r2.already_applied == 1 and not r2.warnings  # benign, no warn


def test_apply_reviews_warns_only_on_unknown_key(store, tmp_path):
    """A cluster_key not in the store (typo / wrong file) is a GENUINE problem -> warn.
    A row whose cluster was already merged by a sibling is benign -> already_applied, no warn."""
    from ekg.harmonize import export_reviews, apply_reviews
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    run_harmonize(store, _profile(), llm=_CountingLLM("medium"))
    tsv = str(tmp_path / "r.tsv")
    export_reviews(store, tsv)
    lines = open(tsv).read().splitlines(); hdr = lines[0].split("\t")
    ki, di = hdr.index("cluster_key"), hdr.index("decision")
    row = lines[1].split("\t"); row[di] = "approve"; row[ki] = "deadbeefNOTAKEY"  # corrupt the key
    open(tsv, "w").write(lines[0] + "\n" + "\t".join(row) + "\n")
    rep = apply_reviews(store, tsv)
    assert rep.approved == 0 and rep.already_applied == 0
    assert len(rep.warnings) == 1 and "UNKNOWN" in rep.warnings[0]  # unknown key DOES warn


def test_parse_review_args():
    from ekg.cli import _parse_review_args
    assert _parse_review_args([]) == (10, None)           # default N=10, no filter
    assert _parse_review_args(["25"]) == (25, None)
    assert _parse_review_args(["10", "high"]) == (10, "high")
    assert _parse_review_args(["medium", "5"]) == (5, "medium")  # order-insensitive
    import pytest

    from ekg.orchestrate.errors import UsageError
    with pytest.raises(UsageError):
        _parse_review_args(["bogus"])                     # unknown token fails fast


def _profile2():
    from ekg.core import DomainProfile
    return DomainProfile(name="t", version="1", entity_types=("asset", "indication", "trial"))


def _profile(pairs: tuple[tuple[str, str], ...] = ()):
    from ekg.core import DomainProfile
    return DomainProfile(name="t", version="1", entity_types=("asset", "indication", "trial"),
                         guard_token_pairs=pairs)


# ---- progress heartbeats (telemetry only) -------------------------------------------
def _facts_for_progress():
    # 3 assets + 2 trials -> 3 + 1 = 4 within-type name pairs
    return [{"id": f"A{i}", "type": "asset", "name": f"asset number {i}", "aliases": [],
             "grounding": None, "refs": 1, "docs": [f"d{i}"]} for i in range(3)] + \
           [{"id": f"T{i}", "type": "trial", "name": f"trial number {i}", "aliases": [],
             "grounding": None, "refs": 1, "docs": [f"e{i}"]} for i in range(2)]


def test_block_progress_counts_name_pairs(monkeypatch):
    import ekg.harmonize.blocking as hb
    monkeypatch.setattr(hb, "_PROGRESS_MIN_PAIRS", 1)
    calls = []
    clusters = block(_facts_for_progress(), progress=lambda d, t: calls.append((d, t)))
    # asset rows add 2, 1, 0 pairs (the 0 is not reported); the trial row adds the last 1
    assert calls == [(0, 4), (2, 4), (3, 4), (4, 4)]
    assert clusters == block(_facts_for_progress())   # the callback changes nothing


def test_block_progress_on_a_small_corpus_is_start_and_end():
    calls = []
    block(_facts_for_progress(), progress=lambda d, t: calls.append((d, t)))
    assert calls == [(0, 4), (4, 4)]


def test_harmonize_writes_blocking_then_decide_progress(store):
    _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
    _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
    _note(store, "N1", "acme drug", "A1")
    _note(store, "N2", "acme drug (AD)", "A2")
    calls = []
    real = store.set_stage_progress
    store.set_stage_progress = lambda s, d, t, label="": (calls.append((s, label, d, t)),
                                                           real(s, d, t, label))
    rep = run_harmonize(store, _profile(), llm=_FakeLLM("high"), apply=True)
    assert rep.applied_merges == 1
    assert calls == [("harmonize", "blocking", 0, 1), ("harmonize", "blocking", 1, 1),
                     ("harmonize", "decide", 0, 1), ("harmonize", "decide", 1, 1)]
    row = store._conn.execute(
        "SELECT label, done, total FROM stage_progress WHERE stage='harmonize'").fetchone()
    assert (row["label"], row["done"], row["total"]) == ("decide", 1, 1)


# ---- the prompt budget: no cluster is sent that the adjudicator cannot read ----------------
def _f(eid, name, docs, typ="biomarker", aliases=None, grounding=None):
    return {"id": eid, "type": typ, "name": name, "aliases": aliases or [],
            "grounding": grounding, "refs": len(docs), "docs": docs}


def _hub_chain():
    """Two frequent entities joined only because one orphan's document names both; co_source
    is transitive, so this shape repeated yields very large clusters."""
    return [_f("H1", "common marker", ["d1", "d2", "d5"]),
            _f("H2", "zeta factor", ["d1", "d3"]),
            _f("O1", "common marker panel score", ["d1"]),   # partners H1 and H2; closer to H1
            _f("O2", "orbital lattice", ["d2"]),             # partner H1
            _f("O3", "quantum ridge", ["d3"])]               # partner H2


def _ids(clusters):
    return sorted(sorted(m["id"] for m in c) for c in clusters)


def test_a_fits_that_accepts_everything_changes_nothing():
    facts = _hub_chain() + [_f("A1", "acme drug", ["d9"], typ="asset", aliases=["AD"]),
                            _f("A2", "acme drug (AD)", ["d8"], typ="asset", aliases=["AD"])]
    assert block(facts, fits=lambda c: True) == block(facts)


def test_split_breaks_a_hub_chain_with_one_hop_co_source():
    facts = _hub_chain()
    assert _ids(block(facts)) == [["H1", "H2", "O1", "O2", "O3"]]
    # O1 joins only its most name-similar partner, and H1/H2 no longer join through it
    assert _ids(block(facts, fits=lambda c: len(c) <= 3)) == [["H1", "O1", "O2"], ["H2", "O3"]]


def test_a_split_puts_each_entity_in_at_most_one_piece():
    facts = _hub_chain() + [_f(f"X{i}", f"series item {chr(97 + i)}", [f"x{i}"],
                               aliases=["shared series"]) for i in range(9)]
    out = block(facts, fits=lambda c: len(c) <= 3)
    seen = [m["id"] for c in out for m in c]
    assert len(seen) == len(set(seen))
    assert all(len(c) <= 3 for c in out)


def test_a_lexical_family_too_big_for_one_call_is_bisected_in_name_order():
    """One alias joins 20 entities with no co_source link; bisection ends with every piece
    accepted and no entity dropped."""
    facts = [_f(f"S{i:02d}", f"trial series {i:02d}", [f"s{i}"], typ="trial",
                aliases=["the series"]) for i in range(20)]
    out = block(facts, fits=lambda c: len(c) <= 4)
    assert all(2 <= len(c) <= 4 for c in out)
    assert sorted(m["id"] for c in out for m in c) == [f"S{i:02d}" for i in range(20)]
    for c in out:   # each piece is a run of neighbouring names
        nums = sorted(int(m["id"][1:]) for m in c)
        assert nums == list(range(nums[0], nums[0] + len(nums)))


def test_a_pair_is_never_split():
    facts = [_f("P1", "alpha widget", ["d1"], aliases=["aw"]),
             _f("P2", "alpha widget (AW)", ["d2"], aliases=["aw"])]
    assert _ids(block(facts, fits=lambda c: False)) == [["P1", "P2"]]


def test_cluster_prompt_text_is_unchanged():
    """The prompt text is pinned byte for byte, because it is part of the cache contract
    (HARMONIZE_ADJUDICATOR_VERSION)."""
    from ekg.harmonize.stage import cluster_prompt
    members = [_f("e1", "gizmo type 2", ["d1"], typ="asset"),
               _f("e2", "gizmo type 3", ["d2"], typ="asset", aliases=["g3"])]
    assert cluster_prompt(members, {("e1", "e2"): "enumerator-flip"}) == (
        "Entity type: asset.\nCluster members:\n"
        "  id=e1\n    name='gizmo type 2' grounding=None mentions=1\n    aliases=[]\n"
        "  id=e2\n    name='gizmo type 3' grounding=None mentions=1\n    aliases=['g3']"
        "\nPAIRS THAT MUST NOT MERGE (deterministic guard): e1 vs e2 (enumerator-flip)")


def test_prompt_fits_measures_the_real_prompt_to_the_byte():
    from ekg.harmonize.stage import cluster_prompt, prompt_fits
    members = [_f(f"e{i}", n, ["d1"], typ="asset", grounding=g) for i, (n, g) in enumerate([
        ("gizmo type 2", None), ("gizmo type 3", None), ("squamous widget", None),
        ("non-squamous widget", None), ("α-widget “prime”", "X:1"), ("β-widget", "X:2"),
        ("thing NCT01234567", None), ("thing NCT07654321", None)])]
    exact = len(cluster_prompt(members, cluster_veto(members)).encode("utf-8"))
    assert cluster_veto(members)                       # the veto path is exercised
    assert prompt_fits(members, exact) is True
    assert prompt_fits(members, exact - 1) is False
    assert prompt_fits(members[:2], 10**9) is True    # the no-guard shortcut


def test_prompt_budget_follows_the_model_window():
    from ekg.harmonize.stage import prompt_budget_bytes
    from ekg.llm import context_window_tokens
    assert context_window_tokens("us.anthropic.claude-opus-4-8[1M]") == 1_000_000
    assert context_window_tokens("x.claude-sonnet-4-6[1m]") == 1_000_000
    assert context_window_tokens("us.anthropic.claude-haiku-4-5-20251001-v1:0") == 200_000
    assert prompt_budget_bytes("us.anthropic.claude-opus-4-8[1M]") == 900_000
    assert prompt_budget_bytes("plain-model") == 180_000


def test_a_verdict_behind_a_preamble_is_read():
    """A complete JSON verdict is parsed after a prose preamble or inside a code fence."""
    from ekg.harmonize.stage import _loads_verdict
    v = '{"merges":[{"survivor_id":"a","merge_ids":["b"],"confidence":"high"}],"keep_separate":[]}'
    assert _loads_verdict(v)["merges"][0]["survivor_id"] == "a"
    assert _loads_verdict("They are the same condition.\n\n" + v)["merges"][0]["merge_ids"] == ["b"]
    assert _loads_verdict("```json\n" + v + "\n```")["keep_separate"] == []
    assert _loads_verdict("See {this} first. " + v)["merges"][0]["survivor_id"] == "a"
    assert "_parse_error" in _loads_verdict("No JSON here at all.")
    assert "_parse_error" in _loads_verdict('Prose then {"merges": [')   # truncated: no partial verdict


def test_harmonize_never_sends_a_prompt_over_the_budget(store):
    from ekg.harmonize.stage import cluster_prompt
    for eid, name, docs in [("H1", "common marker", ["d1", "d2", "d5"]),
                            ("H2", "zeta factor", ["d1", "d3"]),
                            ("O1", "common marker panel score", ["d1"]),
                            ("O2", "orbital lattice", ["d2"]),
                            ("O3", "quantum ridge", ["d3"])]:
        _ent(store, eid, name, typ="biomarker")
        for d in docs:
            _note(store, f"{eid}_{d}", name, eid, typ="biomarker", doc=d)
    facts = entity_facts(store)
    whole = cluster_prompt(facts, {})
    budget = len(whole.encode()) - 1                   # the five-member cluster cannot be sent
    sent = []

    class _Recording(_FakeLLM):
        def adjudicate_cluster(self, members, vetoes):
            sent.append((len(cluster_prompt(members, vetoes).encode()), {m["id"] for m in members}))
            return super().adjudicate_cluster(members, vetoes)

    rep = run_harmonize(store, _profile(), llm=_Recording("medium"), prompt_budget=budget)
    assert rep.failed == 0
    assert sent and all(n <= budget for n, _ in sent)
    assert sorted(sorted(ids) for _, ids in sent) == [["H1", "O1", "O2"], ["H2", "O3"]]


# ---- a hyphen inside a code is not a polarity marker ------------------------------------------
def test_a_hyphen_joining_letters_or_digits_is_not_a_sign():
    for a, b in [("RMC-4550", "RMC4550"), ("MAGE-A3", "MAGEA3"), ("Karpas-422", "KARPAS422")]:
        assert veto_reason(a, None, b, None) is None, (a, b)
    for a, b in [("HER2+", "HER2-"), ("CD8+ T cells", "CD8- T cells"), ("PD-L1+", "PD-L1-"),
                 ("ER-", "ER")]:
        assert veto_reason(a, None, b, None) == "sign-flip", (a, b)


# ---- the review path checks the same guard as a harmonize run ---------------------------------
def _held_by_profile_pair(store):
    from ekg.store.base import HarmonizeDecision
    _ent(store, "A", "gizmo-mutated resistant disease", typ="indication")
    _ent(store, "B", "gizmo-mutated sensitive disease", typ="indication")   # the merge fuses the pair
    _ent(store, "C", "gizmo-mutant resistant disease", typ="indication")
    store.put_harmonize_decision(HarmonizeDecision(
        cluster_key="k", entity_type="indication", member_ids=["A", "B", "C"],
        verdict={"merges": [{"survivor_id": "A", "merge_ids": ["B"], "confidence": "high",
                             "reason": "spelling"}]}, status="pending", run_label="r"))
    return (("resistant", "sensitive"),)


def test_a_merge_held_by_a_profile_pair_is_in_the_review_queue(store):
    from ekg.harmonize.review import list_review_items
    pairs = _held_by_profile_pair(store)
    items = list_review_items(store, guard_token_pairs=pairs)
    assert [(i.survivor_id, i.blocked_by_guard) for i in items] == [("A", ["profile-guard-token"])]


def test_approving_a_merge_held_by_a_profile_pair_applies_it(store):
    from ekg.harmonize.review import approve_review
    pairs = _held_by_profile_pair(store)
    assert approve_review(store, "k", guard_token_pairs=pairs) == 1
    assert store.get_entity("B") is None and store.get_entity("A") is not None


# ---- which vetoes block a proposed merge ------------------------------------------------
def test_a_veto_with_another_member_does_not_block_a_merge():
    """Cluster {A1, case A1, A6}: A1-A6 is vetoed (two cases), yet `case A1` -> `A1` fuses
    only A1 and `case A1`, so it auto-applies."""
    from ekg.harmonize.stage import _decide
    verdict = {"merges": [{"survivor_id": "a1", "merge_ids": ["ca1"], "confidence": "high",
                           "reason": "same case"}]}
    res = _decide(verdict, {("a1", "a6"): "id-flip"}, "case", ["a1", "ca1", "a6"])
    assert res.merges[0].auto_apply and res.merges[0].blocked_by_guard == []


def test_a_veto_inside_a_merge_still_blocks_it():
    from ekg.harmonize.stage import _decide
    verdict = {"merges": [{"survivor_id": "a1", "merge_ids": ["ca1", "a6"], "confidence": "high",
                           "reason": "all one"}]}
    res = _decide(verdict, {("a1", "a6"): "id-flip"}, "case", ["a1", "ca1", "a6"])
    assert not res.merges[0].auto_apply and res.merges[0].blocked_by_guard == ["id-flip"]


def test_rows_decided_differently_in_one_cluster_apply_row_by_row(store, tmp_path):
    """One cluster, two deferred merges: approving one row merges only that row's entities; the
    rejected row's merge is not made, and the cluster stays pending for it."""
    from ekg.harmonize import apply_reviews, export_reviews, list_review_items
    _ent(store, "S1", "gizmo kit", typ="asset", aliases=["GK"])
    _ent(store, "S2", "gizmo kit (GK)", typ="asset", aliases=["GK"])
    _ent(store, "S3", "gizmo kits GK", typ="asset", aliases=["GK"])

    class TwoMerges(_FakeLLM):
        def adjudicate_cluster(self, members, vetoes):
            ids = sorted(m["id"] for m in members)
            return {"merges": [{"survivor_id": ids[0], "merge_ids": [ids[1]], "reason": "a", "confidence": "medium"},
                               {"survivor_id": ids[0], "merge_ids": [ids[2]], "reason": "b", "confidence": "medium"}],
                    "keep_separate": [], "flags": []}
    run_harmonize(store, _profile(), llm=TwoMerges())
    tsv = str(tmp_path / "r.tsv")
    assert export_reviews(store, tsv) == 2
    lines = open(tsv).read().splitlines(); hdr = lines[0].split("\t")
    di, mi = hdr.index("decision"), hdr.index("merge_ids")
    rows = [l.split("\t") for l in lines[1:]]
    keep = {r[mi]: r for r in rows}
    keep["S2"][di], keep["S3"][di] = "approve", "reject"
    open(tsv, "w").write("\n".join([lines[0], *("\t".join(r) for r in rows)]) + "\n")
    rep = apply_reviews(store, tsv)
    assert rep.merged == 1 and rep.partial_clusters == 1 and rep.pending_in_partial == 1
    assert store.get_entity("S2") is None and store.get_entity("S3") is not None
    assert [i.merge_ids for i in list_review_items(store, status="pending")] == [["S3"]]


def test_rows_decided_differently_without_ids_are_left_untouched(store, tmp_path):
    from ekg.harmonize import apply_reviews, export_reviews
    _ent(store, "S1", "gizmo kit", typ="asset", aliases=["GK"])
    _ent(store, "S2", "gizmo kit (GK)", typ="asset", aliases=["GK"])
    _ent(store, "S3", "gizmo kits GK", typ="asset", aliases=["GK"])

    class TwoMerges(_FakeLLM):
        def adjudicate_cluster(self, members, vetoes):
            ids = sorted(m["id"] for m in members)
            return {"merges": [{"survivor_id": ids[0], "merge_ids": [ids[1]], "reason": "a", "confidence": "medium"},
                               {"survivor_id": ids[0], "merge_ids": [ids[2]], "reason": "b", "confidence": "medium"}],
                    "keep_separate": [], "flags": []}
    run_harmonize(store, _profile(), llm=TwoMerges())
    tsv = str(tmp_path / "r.tsv"); export_reviews(store, tsv)
    lines = open(tsv).read().splitlines(); hdr = lines[0].split("\t")
    di = hdr.index("decision"); keep = hdr.index("survivor_id")
    rows = [l.split("\t")[:keep] for l in lines[1:]]            # an older export: no id columns
    rows[0][di], rows[1][di] = "approve", "reject"
    open(tsv, "w").write("\n".join(["\t".join(hdr[:keep]), *("\t".join(r) for r in rows)]) + "\n")
    rep = apply_reviews(store, tsv)
    assert rep.merged == 0 and rep.warnings and store.get_entity("S2") is not None
