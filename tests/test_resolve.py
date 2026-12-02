"""Resolution: variant collapse, cache hit, non-blocking miss, ambiguity by context,
and registry enrichment at most once."""

from __future__ import annotations

import json

from ekg.core import EntityRef, Node, SourceLocus, Tier
from ekg.resolve import (
    AliasResolver,
    ResolveStage,
    StrategyEnum,
    StrategyTree,
    load_profile_vocabularies,
)
from ekg.resolve.models import VocabularyTerm
from ekg.resolve.stage import _confident_hits, _confident_match

from _fakes import ContextAdjudicator


def _note(store, nid, refs, doc="d1", body="x"):
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", body=body,
                          entity_refs=refs, source_provenance=SourceLocus(doc_id=doc))])


def test_variant_collapse_and_cache_hit(store, oncology):
    _note(store, "N1", [EntityRef(surface="KEYNOTE-689", entity_type="trial")])
    _note(store, "N2", [EntityRef(surface="Keynote 689", entity_type="trial")])
    ReSolve = ResolveStage(store, oncology)
    ReSolve.run()
    e1 = store.get_node("N1").entity_refs[0].entity_id
    e2 = store.get_node("N2").entity_refs[0].entity_id
    assert e1 == e2  # variants collapse to one entity (dedup)


def test_miss_is_non_blocking(store, oncology):
    _note(store, "N1", [EntityRef(surface="Wonderdrug", entity_type="asset")])
    rep = ResolveStage(store, oncology).run()
    assert rep.misses == 0  # a miss mints, never blocks
    assert store.get_node("N1").entity_refs[0].resolved


def test_registry_enrichment_fires_at_most_once(store, oncology):
    class SpyTree(StrategyTree):
        searches = 0
        def search(self, q, max_results=10):
            SpyTree.searches += 1
            return super().search(q, max_results)

    voc = SpyTree("OncoTree", [VocabularyTerm(id="LUAD", label="Lung Adenocarcinoma")])
    _note(store, "N1", [EntityRef(surface="Lung Adenocarcinoma", entity_type="indication")])
    _note(store, "N2", [EntityRef(surface="Lung Adenocarcinoma", entity_type="indication")], doc="d2")
    ResolveStage(store, oncology, vocabularies={"indication": voc}).run()
    assert store.get_node("N1").entity_refs[0].entity_id == "LUAD"
    assert SpyTree.searches == 1  # consulted once, then alias-cached


def test_ambiguous_surface_resolves_by_context(store, oncology):
    ar = AliasResolver(store)
    ar.register_alias("trial", "MYSTIC", "e_trial_mystic_onco")
    ar.register_alias("trial", "MYSTIC", "e_trial_mystic_infect")
    _note(store, "M1", [EntityRef(surface="MYSTIC", entity_type="trial"),
                        EntityRef(surface="durvalumab", entity_type="asset")], doc="d2")
    _note(store, "M2", [EntityRef(surface="MYSTIC", entity_type="trial"),
                        EntityRef(surface="ceftazidime", entity_type="asset")], doc="d3")
    adj = ContextAdjudicator({"durvalumab": "e_trial_mystic_onco", "ceftazidime": "e_trial_mystic_infect"})
    ResolveStage(store, oncology, adjudicator=adj).run()
    m1 = [r.entity_id for r in store.get_node("M1").entity_refs if r.entity_type == "trial"][0]
    m2 = [r.entity_id for r in store.get_node("M2").entity_refs if r.entity_type == "trial"][0]
    assert m1 == "e_trial_mystic_onco" and m2 == "e_trial_mystic_infect"  # two entities by context


def test_vocab_homonym_reaches_context_disambiguation(store, oncology):
    """Two vocabulary terms sharing a surface both surface as candidates, so resolution
    routes to context disambiguation instead of picking the first."""
    voc = StrategyEnum("HGNC", [
        VocabularyTerm(id="HGNC:1", label="Gene One", synonyms=["AMBIG"]),
        VocabularyTerm(id="HGNC:2", label="Gene Two", synonyms=["AMBIG"]),
    ])
    _note(store, "N1", [EntityRef(surface="AMBIG", entity_type="target"),
                        EntityRef(surface="context-one", entity_type="asset")])
    adj = ContextAdjudicator({"context-one": "HGNC:1"})
    ResolveStage(store, oncology, vocabularies={"target": voc}, adjudicator=adj).run()
    rid = [r.entity_id for r in store.get_node("N1").entity_refs if r.entity_type == "target"][0]
    assert rid == "HGNC:1"  # picked by context among the two homonyms


def test_vocab_homonym_without_adjudicator_stays_unresolved(store, oncology):
    """Without an adjudicator, an ambiguous mention stays unresolved."""
    voc = StrategyEnum("HGNC", [
        VocabularyTerm(id="HGNC:1", label="Gene One", synonyms=["AMBIG"]),
        VocabularyTerm(id="HGNC:2", label="Gene Two", synonyms=["AMBIG"]),
    ])
    _note(store, "N1", [EntityRef(surface="AMBIG", entity_type="target")])
    rep = ResolveStage(store, oncology, vocabularies={"target": voc}).run()
    assert rep.ambiguous_unresolved == 1
    assert not store.get_node("N1").entity_refs[0].resolved


# --- loser-reap: homonym candidates minted-but-never-referenced are swept ----------
def test_losing_candidate_is_reaped_after_disambiguation(store, oncology):
    """A losing homonym candidate, minted this run but referenced by no mention, is
    reaped at end of stage together with its alias row."""
    voc = StrategyEnum("HGNC", [
        VocabularyTerm(id="HGNC:1", label="Gene One", synonyms=["AMBIGNAME"]),
        VocabularyTerm(id="HGNC:2", label="Gene Two", synonyms=["AMBIGNAME"]),
    ])
    _note(store, "N1", [EntityRef(surface="AMBIGNAME", entity_type="target"),
                        EntityRef(surface="context-one", entity_type="asset")])
    adj = ContextAdjudicator({"context-one": "HGNC:1"})
    rep = ResolveStage(store, oncology, vocabularies={"target": voc}, adjudicator=adj).run()
    assert rep.reaped == 1
    assert store.get_entity("HGNC:1") is not None          # winner survives
    assert store.get_entity("HGNC:2") is None              # loser reaped
    # the loser's polluting surface alias is gone; "AMBIGNAME" now maps only to the winner
    assert store.lookup_alias("target", "AMBIGNAME") == ["HGNC:1"]


def test_reap_does_not_touch_referenced_entity(store, oncology):
    """A losing candidate referenced by another mention is kept; zero references, checked
    after the full mention walk, is the only reap trigger."""
    voc = StrategyEnum("HGNC", [
        VocabularyTerm(id="HGNC:1", label="Gene One", synonyms=["AMBIG"]),
        VocabularyTerm(id="HGNC:2", label="Gene Two", synonyms=["AMBIG", "GENE-TWO"]),
    ])
    # N1: ambiguous "AMBIG" -> context picks HGNC:1. N2: unambiguous "GENE-TWO" -> HGNC:2.
    _note(store, "N1", [EntityRef(surface="AMBIG", entity_type="target"),
                        EntityRef(surface="context-one", entity_type="asset")])
    _note(store, "N2", [EntityRef(surface="GENE-TWO", entity_type="target")], doc="d2")
    adj = ContextAdjudicator({"context-one": "HGNC:1"})
    rep = ResolveStage(store, oncology, vocabularies={"target": voc}, adjudicator=adj).run()
    assert rep.reaped == 0                                  # HGNC:2 is referenced by N2
    assert store.get_entity("HGNC:1") is not None
    assert store.get_entity("HGNC:2") is not None
    n2 = store.get_node("N2").entity_refs[0].entity_id
    assert n2 == "HGNC:2"


def test_reaped_surface_cache_hits_winner_next_run(store, oncology):
    """After the reap, a later identical mention resolves by alias cache hit without
    re-consulting the vocabulary or the adjudicator."""
    class SpyEnum(StrategyEnum):
        searches = 0
        def search(self, q, max_results=10):
            SpyEnum.searches += 1
            return super().search(q, max_results)

    class SpyAdj(ContextAdjudicator):
        calls = 0
        def disambiguate(self, *a, **k):
            SpyAdj.calls += 1
            return super().disambiguate(*a, **k)

    voc = SpyEnum("HGNC", [
        VocabularyTerm(id="HGNC:1", label="Gene One", synonyms=["AMBIGNAME"]),
        VocabularyTerm(id="HGNC:2", label="Gene Two", synonyms=["AMBIGNAME"]),
    ])
    adj = SpyAdj({"context-one": "HGNC:1"})
    _note(store, "N1", [EntityRef(surface="AMBIGNAME", entity_type="target"),
                        EntityRef(surface="context-one", entity_type="asset")])
    ResolveStage(store, oncology, vocabularies={"target": voc}, adjudicator=adj).run()
    assert SpyEnum.searches == 1 and SpyAdj.calls == 1      # first run: search + disambiguate

    # Second run: an identical surface cache-hits HGNC:1 directly.
    _note(store, "N2", [EntityRef(surface="AMBIGNAME", entity_type="target")], doc="d2")
    ResolveStage(store, oncology, vocabularies={"target": voc}, adjudicator=adj).run()
    assert store.get_node("N2").entity_refs[0].entity_id == "HGNC:1"
    assert SpyEnum.searches == 1                            # no re-search (alias cache hit)
    assert SpyAdj.calls == 1                                # no re-disambiguation


# --- confident-match: exact + guarded fuzzy -------------------------------------
def test_fuzzy_match_accepts_near_miss_for_long_surface():
    """A long surface with a small spelling drift matches by fuzzy ratio."""
    term = VocabularyTerm(id="MONDO:1", label="gastric carcinoma")
    assert _confident_match("gastric carcinomas", term)


def test_short_surface_never_fuzzy_matches():
    """An acronym-length surface matches only exactly (after normalization), so 'ABC'
    does not fuzzy-match 'aneurysmal bone cyst'."""
    abc = VocabularyTerm(id="MONDO:2", label="aneurysmal bone cyst", synonyms=["ABCs"])
    assert not _confident_match("ABC", abc)  # fuzzy blocked for a short surface
    exact = VocabularyTerm(id="MONDO:3", label="ALL")
    assert _confident_match("all", exact)  # exact (normalized) still qualifies


def test_exact_match_beats_fuzzy_near_miss():
    """An exact match excludes fuzzy near-miss siblings, so the surface is not made
    ambiguous by them."""
    exact = VocabularyTerm(id="MONDO:1", label="gastric cancer")
    fuzzy = VocabularyTerm(id="MONDO:2", label="gastric carcinoma")
    hits = _confident_hits("gastric cancer", [exact, fuzzy])
    assert [h.id for h in hits] == ["MONDO:1"]  # exact-only; fuzzy sibling dropped


def test_fuzzy_hits_used_when_no_exact_match():
    """With no exact candidate, guarded fuzzy hits still resolve."""
    v1 = VocabularyTerm(id="MONDO:10", label="non-small cell lung carcinoma")
    hits = _confident_hits("non small cell lung carcinomas", [v1])
    assert [h.id for h in hits] == ["MONDO:10"]


def test_fuzzy_family_collapses_to_closest_not_all_siblings():
    """A fuzzy near-miss of several enumerated siblings resolves to the single closest
    one (argmax of the fuzzy ratio), not the whole family."""
    fam = [
        VocabularyTerm(id="HGNC:4", label="ITGB4", synonyms=["integrin, beta 4"]),
        VocabularyTerm(id="HGNC:5", label="ITGB5", synonyms=["integrin, beta 5"]),
        VocabularyTerm(id="HGNC:6", label="ITGB6", synonyms=["integrin, beta 6"]),
        VocabularyTerm(id="HGNC:7", label="ITGB7", synonyms=["integrin, beta 7"]),
        VocabularyTerm(id="HGNC:8", label="ITGB8", synonyms=["integrin, beta 8"]),
    ]
    hits = _confident_hits("integrin beta-6", fam)
    assert [h.id for h in hits] == ["HGNC:6"]  # only the closest, not the fanned-out family


def test_fuzzy_genuine_ties_are_kept_for_disambiguation():
    """Candidates tied on fuzzy ratio are all kept for context disambiguation."""
    a = VocabularyTerm(id="MONDO:1", label="fooxbar syndrome")
    b = VocabularyTerm(id="MONDO:2", label="fooybar syndrome")
    hits = _confident_hits("foozbar syndrome", [a, b])  # one char off each -> equal ratio
    assert {h.id for h in hits} == {"MONDO:1", "MONDO:2"}


def test_canonical_label_exact_beats_synonym_exact():
    """When two terms match exactly but only one owns the surface as its label, the label
    owner is the single confident hit."""
    label_owner = VocabularyTerm(id="MONDO:1", label="gastric cancer")
    syn_owner = VocabularyTerm(id="MONDO:2", label="gastric carcinoma",
                               synonyms=["gastric cancer"])
    hits = _confident_hits("gastric cancer", [label_owner, syn_owner])
    assert [h.id for h in hits] == ["MONDO:1"]


def test_genuine_homonyms_still_ambiguous():
    """Two terms carrying the surface only as a synonym stay ambiguous."""
    a = VocabularyTerm(id="MONDO:100", label="gastric cancer", synonyms=["GCAN"])
    b = VocabularyTerm(id="MONDO:200", label="gonorrhea", synonyms=["GCAN"])
    hits = _confident_hits("GCAN", [a, b])
    assert {h.id for h in hits} == {"MONDO:100", "MONDO:200"}  # ambiguous, both kept


def test_a_short_synonym_alone_is_not_a_confident_hit():
    """A surface of 3 characters or fewer that matches only a synonym is no hit (the mention
    then expands from its note); the same surface as a label still is one."""
    gene = VocabularyTerm(id="HGNC:1", label="RNF130", synonyms=["GP", "goliath protein"])
    assert _confident_hits("gp", [gene]) == []
    assert _confident_hits("gp", [gene], exact_only=True) == []
    assert _confident_hits("GC", [VocabularyTerm(id="M:1", label="gastric cancer", synonyms=["GC"]),
                                  VocabularyTerm(id="M:2", label="gonorrhea", synonyms=["GC"])]) == []
    kit = VocabularyTerm(id="HGNC:2", label="KIT", synonyms=["CD117"])
    assert [h.id for h in _confident_hits("kit", [kit])] == ["HGNC:2"]
    assert [h.id for h in _confident_hits("goliath protein", [gene])] == ["HGNC:1"]
    pd1 = VocabularyTerm(id="HGNC:3", label="PDCD1", synonyms=["PD-1"])
    assert [h.id for h in _confident_hits("PD-1", [pd1])] == ["HGNC:3"]   # 4 characters normalized


# --- LLM resolver tail: expand (abbreviation) + label-aware disambiguation ---------
def test_abbreviation_expands_then_ontology_resolves(store, oncology):
    """An unmatched abbreviation is expanded by the adjudicator, the vocabulary is
    re-searched on the expansion, and the ontology supplies the id."""
    voc = StrategyEnum("mondo", [
        VocabularyTerm(id="MONDO:0005494", label="triple-negative breast cancer"),
    ])
    _note(store, "N1", [EntityRef(surface="TNBC", entity_type="indication")])
    adj = ContextAdjudicator({}, expansions={"TNBC": "triple-negative breast cancer"})
    ResolveStage(store, oncology, vocabularies={"indication": voc}, adjudicator=adj).run()
    ref = store.get_node("N1").entity_refs[0]
    assert ref.entity_id == "MONDO:0005494"  # resolved via expansion + ontology gate


def test_bad_expansion_cannot_inject_an_id(store, oncology):
    """An expansion that matches no ontology term falls back to an alias mint, never a
    vocabulary id."""
    voc = StrategyEnum("mondo", [VocabularyTerm(id="MONDO:1", label="breast cancer")])
    _note(store, "N1", [EntityRef(surface="ZZZ", entity_type="indication")])
    adj = ContextAdjudicator({}, expansions={"ZZZ": "not a real disease at all"})
    ResolveStage(store, oncology, vocabularies={"indication": voc}, adjudicator=adj).run()
    ref = store.get_node("N1").entity_refs[0]
    assert ref.resolved and not ref.entity_id.startswith("MONDO:")  # alias-mint, no fake id


def test_expand_declined_falls_back_to_alias_mint(store, oncology):
    """expand() returning None falls back to an alias mint."""
    voc = StrategyEnum("mondo", [VocabularyTerm(id="MONDO:1", label="breast cancer")])
    _note(store, "N1", [EntityRef(surface="EC", entity_type="indication")])
    adj = ContextAdjudicator({}, expansions={})  # no expansion known -> None
    rep = ResolveStage(store, oncology, vocabularies={"indication": voc}, adjudicator=adj).run()
    assert rep.resolved == 1 and store.get_node("N1").entity_refs[0].resolved


def test_ambiguous_expansion_routes_to_disambiguation(store, oncology):
    """An expansion matching several terms only via synonyms routes to context
    disambiguation."""
    voc = StrategyEnum("mondo", [
        VocabularyTerm(id="MONDO:1", label="pulmonary large cell neuroendocrine carcinoma",
                       synonyms=["large cell neuroendocrine carcinoma"]),
        VocabularyTerm(id="MONDO:2", label="cervical large cell neuroendocrine carcinoma",
                       synonyms=["large cell neuroendocrine carcinoma"]),
    ])
    _note(store, "N1", [EntityRef(surface="LCNEC", entity_type="indication"),
                        EntityRef(surface="lung", entity_type="asset")])
    adj = ContextAdjudicator({"lung": "MONDO:1"},
                             expansions={"LCNEC": "large cell neuroendocrine carcinoma"})
    ResolveStage(store, oncology, vocabularies={"indication": voc}, adjudicator=adj).run()
    rid = [r.entity_id for r in store.get_node("N1").entity_refs
           if r.entity_type == "indication"][0]
    assert rid == "MONDO:1"  # disambiguated by context, not blindly picked


def test_disambiguate_receives_candidate_labels(store, oncology):
    """The adjudicator receives (id, label) pairs, not bare ids."""
    seen = {}

    class LabelSpy:
        def disambiguate(self, surface, entity_type, candidates, context):
            seen["candidates"] = candidates
            return candidates[0][0]  # pick first id
        def expand(self, surface, entity_type, note_text=None):
            return None

    voc = StrategyEnum("HGNC", [
        VocabularyTerm(id="HGNC:1", label="Gene One", synonyms=["AMBIG"]),
        VocabularyTerm(id="HGNC:2", label="Gene Two", synonyms=["AMBIG"]),
    ])
    _note(store, "N1", [EntityRef(surface="AMBIG", entity_type="target")])
    ResolveStage(store, oncology, vocabularies={"target": voc}, adjudicator=LabelSpy()).run()
    labels = dict(seen["candidates"])
    assert labels == {"HGNC:1": "Gene One", "HGNC:2": "Gene Two"}  # (id,label) pairs delivered


def test_disambiguation_context_includes_the_note_prose(store, oncology):
    """The disambiguation context includes the mention's note body, not only sibling
    surfaces."""
    seen = {}

    class CtxSpy:
        def disambiguate(self, surface, entity_type, candidates, context):
            seen["context"] = context
            return candidates[0][0]
        def expand(self, surface, entity_type, note_text=None):
            return None

    voc = StrategyEnum("mondo", [
        VocabularyTerm(id="MONDO:1", label="neuroendocrine carcinoma", synonyms=["NECA"]),
        VocabularyTerm(id="MONDO:2", label="necrotizing enterocolitis", synonyms=["NECA"]),
    ])
    _note(store, "N1", [EntityRef(surface="NECA", entity_type="indication")],
          body="In 31 evaluable NECA patients, the ADC produced an ORR of 58%.")
    ResolveStage(store, oncology, vocabularies={"indication": voc}, adjudicator=CtxSpy()).run()
    joined = " ".join(seen["context"])
    assert "31 evaluable NECA patients" in joined  # the note prose reached the adjudicator


def test_expand_receives_note_text(store, oncology):
    """expand() receives the note prose so it can ground an abbreviation in the document."""
    seen = {}

    class ExpandSpy:
        def disambiguate(self, surface, entity_type, candidates, context):
            return None
        def expand(self, surface, entity_type, note_text=None):
            seen["note_text"] = note_text
            return None

    voc = StrategyEnum("mondo", [VocabularyTerm(id="MONDO:9", label="breast cancer")])
    _note(store, "N1", [EntityRef(surface="ABC", entity_type="indication")],
          body="All ABC patients had prior endocrine therapy and CDK4/6 inhibitors.")
    ResolveStage(store, oncology, vocabularies={"indication": voc}, adjudicator=ExpandSpy()).run()
    assert seen["note_text"] and "endocrine therapy" in seen["note_text"]  # prose reached expand


def test_disambiguate_none_recovers_the_name_from_prose_and_mints_distinct(store, oncology):
    """When disambiguate rejects every candidate, the surface is expanded from the prose
    and a distinct entity is minted, keyed on the expanded name."""
    class Adj:
        def disambiguate(self, surface, entity_type, candidates, context):
            return None  # the note names something not among the candidates
        def expand(self, surface, entity_type, note_text=None):
            return "gynecologic cancer"  # recovered from the note gloss

    voc = StrategyEnum("mondo", [
        VocabularyTerm(id="MONDO:A", label="gastric cancer", synonyms=["GC"]),
        VocabularyTerm(id="MONDO:B", label="gonorrhea", synonyms=["GC"]),
    ])
    _note(store, "N1", [EntityRef(surface="GC", entity_type="indication")],
          body="Among 139 patients with gynecologic cancers (GC), the ORR was 42%.")
    rep = ResolveStage(store, oncology, vocabularies={"indication": voc}, adjudicator=Adj()).run()
    ref = store.get_node("N1").entity_refs[0]
    ent = store.get_entity(ref.entity_id)
    assert ent.canonical_name == "gynecologic cancer"          # minted from prose, not gastric
    assert ent.entity_id not in ("MONDO:A", "MONDO:B")          # a distinct entity, no wrong id
    assert rep.created == 1


def test_ambiguous_surface_is_not_cached_after_prose_mint(store, oncology):
    """An ambiguous surface placed via prose recovery is not alias-cached, so a later note
    with a different sense decides by its own context."""
    class Adj:
        def __init__(self): self.calls = 0
        def disambiguate(self, surface, entity_type, candidates, context):
            # first note: none of the candidates fit; second note: gastric IS correct
            ids = {cid for cid, _ in candidates}
            return "MONDO:A" if "gastric adenocarcinoma" in " ".join(context) and "MONDO:A" in ids else None
        def expand(self, surface, entity_type, note_text=None):
            return "gynecologic cancer"

    voc = StrategyEnum("mondo", [
        VocabularyTerm(id="MONDO:A", label="gastric cancer", synonyms=["GCAN"]),
        VocabularyTerm(id="MONDO:B", label="gonorrhea", synonyms=["GCAN"]),
    ])
    _note(store, "N1", [EntityRef(surface="GCAN", entity_type="indication")],
          body="Among patients with gynecologic cancers (GCAN), the ORR was 42%.")
    _note(store, "N2", [EntityRef(surface="GCAN", entity_type="indication")],
          body="In gastric adenocarcinoma (GCAN), the regimen improved survival.")
    ResolveStage(store, oncology, vocabularies={"indication": voc}, adjudicator=Adj()).run()
    e1 = store.get_entity(store.get_node("N1").entity_refs[0].entity_id)
    e2 = store.get_entity(store.get_node("N2").entity_refs[0].entity_id)
    assert e1.canonical_name == "gynecologic cancer"  # first note: minted from prose
    assert e2.entity_id == "MONDO:A"                    # second note: gastric, not the cached first sense


def test_zero_hit_shorthand_still_resolves_via_expansion(store, oncology):
    """A surface with zero ontology hits is expanded, re-searched and resolved to the
    ontology id."""
    class Adj:
        def disambiguate(self, surface, entity_type, candidates, context):
            return None
        def expand(self, surface, entity_type, note_text=None):
            return "triple-negative breast carcinoma"

    voc = StrategyEnum("mondo", [
        VocabularyTerm(id="MONDO:T", label="triple-negative breast carcinoma", synonyms=[]),
    ])
    _note(store, "N1", [EntityRef(surface="TNBC", entity_type="indication")],
          body="Patients with TNBC received the ADC.")
    ResolveStage(store, oncology, vocabularies={"indication": voc}, adjudicator=Adj()).run()
    assert store.get_node("N1").entity_refs[0].entity_id == "MONDO:T"


def test_expand_research_is_exact_only_no_fuzzy_polarity_flip(store, oncology):
    """Re-searching an expansion uses exact match only, so a one-word-off sibling of the
    opposite polarity is not fuzzy-matched."""
    class Adj:
        def disambiguate(self, surface, entity_type, candidates, context):
            return None
        def expand(self, surface, entity_type, note_text=None):
            return "HR-positive HER2-negative breast cancer"  # correct expansion

    voc = StrategyEnum("mondo", [
        # the opposite-polarity sibling is the only near-match; the correct term is absent
        VocabularyTerm(id="MONDO:POS", label="triple-positive breast carcinoma",
                       synonyms=["HR-positive HER2-positive breast cancer"]),
    ])
    _note(store, "N1", [EntityRef(surface="HR+/HER2- BC", entity_type="indication")],
          body="HR+/HER2- BC patients received the therapy.")
    ResolveStage(store, oncology, vocabularies={"indication": voc}, adjudicator=Adj()).run()
    ent = store.get_entity(store.get_node("N1").entity_refs[0].entity_id)
    assert ent.entity_id != "MONDO:POS"                     # not fuzzy-matched onto the wrong sibling
    assert "negative" in ent.canonical_name.lower()          # kept the correct polarity (minted distinct)


def test_variant_surfaces_converge_on_one_entity_via_expanded_name(store, oncology):
    """Two unmatched surfaces whose expansions give the same name mint one shared entity;
    identity is the name, not the surface."""
    class Adj:
        def disambiguate(self, surface, entity_type, candidates, context):
            return None
        def expand(self, surface, entity_type, note_text=None):
            # both variants normalize to the same identity-bearing name
            return "HER2-positive breast carcinoma"

    voc = StrategyEnum("mondo", [VocabularyTerm(id="MONDO:X", label="pancreatic cancer")])
    _note(store, "N1", [EntityRef(surface="HER2+ BC", entity_type="indication")],
          body="HER2+ BC patients received the ADC.")
    _note(store, "N2", [EntityRef(surface="HER2-positive breast cancer", entity_type="indication")],
          body="HER2-positive breast cancer cohort, ORR 60%.")
    rep = ResolveStage(store, oncology, vocabularies={"indication": voc}, adjudicator=Adj()).run()
    e1 = store.get_node("N1").entity_refs[0].entity_id
    e2 = store.get_node("N2").entity_refs[0].entity_id
    assert e1 == e2                                   # both variants -> one entity
    assert store.get_entity(e1).canonical_name == "HER2-positive breast carcinoma"
    assert rep.created == 1                           # minted once, not twice


def test_abstention_does_not_overfire_when_a_candidate_is_correct(store, oncology):
    """When the note's sense is one of the candidates, disambiguate resolves to it and
    no entity is minted."""
    class Adj:
        def disambiguate(self, surface, entity_type, candidates, context):
            ids = {cid for cid, _ in candidates}
            return "MONDO:A" if "gastric" in " ".join(context) and "MONDO:A" in ids else None
        def expand(self, surface, entity_type, note_text=None):
            raise AssertionError("expand must not be called when a candidate is correct")

    voc = StrategyEnum("mondo", [
        VocabularyTerm(id="MONDO:A", label="gastric cancer", synonyms=["GCAN"]),
        VocabularyTerm(id="MONDO:B", label="gonorrhea", synonyms=["GCAN"]),
    ])
    _note(store, "N1", [EntityRef(surface="GCAN", entity_type="indication")],
          body="In gastric cancer (GCAN), the regimen improved PFS.")
    rep = ResolveStage(store, oncology, vocabularies={"indication": voc}, adjudicator=Adj()).run()
    assert store.get_node("N1").entity_refs[0].entity_id == "MONDO:A"  # resolved to the right candidate
    assert rep.created == 0                                            # no spurious mint


# --- load_profile_vocabularies: profile bindings -> Strategy map ------------------
def _write_vocab_config(tmp_path):
    cfg = tmp_path / "vocabularies.yaml"
    cfg.write_text(
        "vocabularies:\n"
        "  mondo:\n    strategy: tree\n    source: mondo.json\n"
        "    source_format: obojson\n    prefix: MONDO\n",
        encoding="utf-8",
    )
    return cfg


def _write_mondo(tmp_path):
    data = {"graphs": [{"nodes": [
        {"id": "http://purl.obolibrary.org/obo/MONDO_0004992", "lbl": "cancer",
         "meta": {"synonyms": [{"val": "malignant neoplasm"}]}},
    ], "edges": []}]}
    (tmp_path / "mondo.json").write_text(json.dumps(data), encoding="utf-8")


def test_load_profile_vocabularies_builds_bound_backends(oncology, tmp_path):
    """The profile's indication->mondo (tree) binding loads into a keyed Strategy;
    alias-strategy bindings (trial/asset/company) are never loaded."""
    _write_mondo(tmp_path)
    vocabs = load_profile_vocabularies(
        oncology, config_path=_write_vocab_config(tmp_path), base_dir=tmp_path)
    assert set(vocabs) == {"indication"}  # only the non-alias binding with data present
    assert vocabs["indication"].search("cancer")


def test_load_profile_vocabularies_skips_missing_data_file(oncology, tmp_path):
    """A binding whose data file is absent is skipped and resolve falls back to the
    alias DB."""
    vocabs = load_profile_vocabularies(
        oncology, config_path=_write_vocab_config(tmp_path), base_dir=tmp_path)
    assert vocabs == {}  # mondo.json not written -> indication silently skipped


def test_vocab_name_matching_is_case_insensitive(oncology, tmp_path):
    """Vocabulary names match the config key case-insensitively ('HGNC' vs 'hgnc')."""
    cfg = tmp_path / "vocabularies.yaml"
    cfg.write_text(  # key is lowercase 'hgnc'; the profile binding is uppercase 'HGNC'
        "vocabularies:\n  hgnc:\n    strategy: tree\n    source: hgnc.csv\n    source_format: csv\n",
        encoding="utf-8",
    )
    (tmp_path / "hgnc.csv").write_text("id,label,synonyms\nHGNC:3430,ERBB2,HER2|NEU\n",
                                       encoding="utf-8")
    vocabs = load_profile_vocabularies(oncology, config_path=cfg, base_dir=tmp_path)
    assert "target" in vocabs  # matched despite HGNC vs hgnc
    assert vocabs["target"].search("HER2")  # and the alias folds onto ERBB2


def test_a_mention_that_only_names_its_kind_mints_nothing(store, oncology):
    _note(store, "N1", [EntityRef(surface="the trial", entity_type="trial"),
                        EntityRef(surface="KEYNOTE-689", entity_type="trial")])
    rep = ResolveStage(store, oncology).run()
    refs = store.get_node("N1").entity_refs
    assert refs[0].entity_id is None and refs[1].entity_id is not None
    assert rep.pointers == 1 and store.get_entity("e_trial_the_trial") is None
    _note(store, "N2", [EntityRef(surface="TRIAL-1", entity_type="trial")])
    ResolveStage(store, oncology).run()
    assert store.get_node("N2").entity_refs[0].entity_id is not None   # a numbered name is a name


# --- the model confirms doubtful vocabulary hits ------------------------------------
class _Confirm:
    """Records disambiguate calls; picks the candidate the note names, or none."""

    def __init__(self, picks):
        self.picks, self.calls = picks, []

    def disambiguate(self, surface, entity_type, candidates, context):
        self.calls.append((surface, [c for c, _ in candidates]))
        for word, cid in self.picks.items():
            if word in " ".join(context):
                return cid
        return None

    def expand(self, surface, entity_type, note_text=None):
        return None


def _one_term_voc(label, synonyms=(), strategy="tree"):
    from ekg.resolve.backends import StrategyEnum, StrategyTree
    cls = StrategyTree if strategy == "tree" else StrategyEnum
    return cls("hgnc", [VocabularyTerm(id="T:1", label=label, synonyms=list(synonyms))])


def test_a_short_hit_is_confirmed_by_the_model_per_mention(store, oncology):
    """A hit on a short name is linked only when the note confirms it; each mention is asked."""
    voc = _one_term_voc("GP2", ["glycoprotein 2 (zymogen granule membrane)"])
    _note(store, "N1", [EntityRef(surface="GP2", entity_type="target")], body="pancreatic zymogen GP2 levels")
    _note(store, "N2", [EntityRef(surface="GP2", entity_type="target")], body="the viral GP2 envelope", doc="d2")
    adj = _Confirm({"pancreatic": "T:1"})
    rep = ResolveStage(store, oncology, vocabularies={"target": voc}, adjudicator=adj).run()
    assert len(adj.calls) == 2 and rep.checked == 2
    assert store.get_node("N1").entity_refs[0].entity_id == "T:1"
    assert store.get_node("N2").entity_refs[0].entity_id != "T:1"       # declined: minted instead
    assert store.lookup_alias("target", "GP2") != ["T:1"]               # the surface is not learned


def test_a_loose_fuzzy_hit_is_confirmed_but_a_spelling_variant_is_not(store, oncology):
    """A fuzzy hit links directly only when its spelling differs by accents, punctuation, a
    trailing parenthetical or a plural."""
    from ekg.resolve.stage import _needs_check
    from ekg.resolve.models import VocabularyStrategy
    term = VocabularyTerm(id="T:1", label="P-glycoprotein")
    assert _needs_check("PICV glycoprotein", [term], VocabularyStrategy.TREE)      # fuzzy, different name
    variant = VocabularyTerm(id="T:2", label="Interleukin-6 receptors")
    assert not _needs_check("interleukin 6 receptor", [variant], VocabularyStrategy.TREE)


def test_a_synonym_only_hit_in_a_nearest_neighbour_vocabulary_is_confirmed(store, oncology):
    """In a rag vocabulary a synonym match is checked; a label match is not."""
    from ekg.resolve.stage import _needs_check
    from ekg.resolve.models import VocabularyStrategy
    sub = VocabularyTerm(id="R:1", label="Gizmo Sciences (Ruritania)", synonyms=["Gizmo Sciences"])
    assert _needs_check("Gizmo Sciences", [sub], VocabularyStrategy.RAG)
    assert not _needs_check("Gizmo Sciences (Ruritania)", [sub], VocabularyStrategy.RAG)
    assert not _needs_check("Gizmo Sciences", [sub], VocabularyStrategy.TREE)


def test_without_a_model_a_doubtful_hit_links_as_before(store, oncology):
    voc = _one_term_voc("GP2")
    _note(store, "N1", [EntityRef(surface="GP2", entity_type="target")])
    rep = ResolveStage(store, oncology, vocabularies={"target": voc}).run()
    assert store.get_node("N1").entity_refs[0].entity_id == "T:1" and rep.checked == 0
