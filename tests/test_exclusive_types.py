"""Exclusive entity types: a name the corpus types as two types of one group is never learned as an
alias of either, and each of its mentions is confirmed in its own note (`exclusive_entity_types`).

Made-up names only: a product and a project of one company, where a project is named after its product.
"""

from __future__ import annotations

import pytest

from ekg.core import DomainProfile, EntityRef, Node, SourceLocus, Tier
from ekg.core.profile import profile_digest
from ekg.resolve import ResolveStage, StrategyEnum
from ekg.resolve.models import VocabularyTerm

from _fakes import ContextAdjudicator


def _profile(groups=(("product", "project"),)):
    return DomainProfile(name="p", version="1", entity_types=("product", "project"),
                         exclusive_entity_types=groups)


def _note(store, nid, surface, etype, body="x"):
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="t", body=body,
                          entity_refs=[EntityRef(surface=surface, entity_type=etype)],
                          source_provenance=SourceLocus(doc_id="d1"))])


def _vocab():
    return StrategyEnum("products", [VocabularyTerm(id="P:1", label="Avanzarine", synonyms=["avanzar"])])


def _linked(store, nid):
    row = store._conn.execute("SELECT entity_id FROM node_entity_refs WHERE node_id=?", (nid,)).fetchone()
    return row[0] if row else None


def _run(store, profile, adjudicator=None, workers=1):
    return ResolveStage(store, profile, vocabularies={"product": _vocab()},
                        adjudicator=adjudicator).run(workers=workers)


def _seed(store):
    _note(store, "n_proj", "AVANZAR", "project", body="The AVANZAR study enrolled 400.")
    _note(store, "n_prod", "AVANZAR", "product", body="AVANZAR reported its first readout.")


def test_without_the_setting_a_name_links_and_is_learned_as_before(store):
    _seed(store)
    _run(store, _profile(groups=()), ContextAdjudicator({}))
    assert _linked(store, "n_prod") == "P:1"
    assert store.alias_keys_without_spaces("product") >= {"avanzar"}


def test_a_name_typed_two_ways_is_not_learned_and_its_hit_is_confirmed(store):
    _seed(store)
    report = _run(store, _profile(), ContextAdjudicator({}))     # the model confirms no hit
    assert _linked(store, "n_prod") is None
    assert "avanzar" not in store.alias_keys_without_spaces("product")
    assert report.guarded >= 1 and "typed two ways" in report.coverage()


def test_a_confirmed_hit_links_but_the_name_is_still_not_learned(store):
    _seed(store)
    _run(store, _profile(), ContextAdjudicator({"readout": "P:1"}))
    assert _linked(store, "n_prod") == "P:1"
    assert "avanzar" not in store.alias_keys_without_spaces("product")


def test_with_no_model_a_guarded_hit_stays_unresolved(store):
    _seed(store)
    _run(store, _profile(), adjudicator=None)
    assert _linked(store, "n_prod") is None


def test_an_open_type_does_not_mint_a_guarded_name_under_its_surface(store):
    _note(store, "n_proj", "ZETA-1", "project")
    _note(store, "n_prod", "ZETA 1", "product")           # spaces or hyphens: one name
    ResolveStage(store, _profile()).run()
    assert _linked(store, "n_prod") is None
    assert "zeta1" not in store.alias_keys_without_spaces("product")


def test_an_ordinary_name_is_learned_as_before(store):
    _note(store, "n_prod", "AVANZAR", "product", body="AVANZAR reported its first readout.")
    _run(store, _profile(), ContextAdjudicator({}))
    assert _linked(store, "n_prod") == "P:1"


def test_workers_give_the_same_links(tmp_path):
    from ekg.store import SqliteStore
    out = []
    for w in (1, 4):
        s = SqliteStore(str(tmp_path / f"s{w}.sqlite"))
        _seed(s)
        _note(s, "n_other", "AVANZAR", "product", body="AVANZAR readout in March.")
        _run(s, _profile(), ContextAdjudicator({"readout": "P:1"}), workers=w)
        out.append(sorted(tuple(r) for r in s._conn.execute("SELECT node_id, entity_id FROM node_entity_refs")))
        s.close()
    assert out[0] == out[1]


@pytest.mark.parametrize("groups, match", [
    ((("product",),), "two or more"),
    ((("product", "drug"),), "not in entity_types"),
    ((("product", "project"), ("project", "product")), "more than one group"),
])
def test_a_malformed_group_is_refused(groups, match):
    with pytest.raises(ValueError, match=match):
        _profile(groups=groups)


def test_the_setting_unset_leaves_every_shipped_digest_and_dump_alone():
    from ekg.profiles import get_profile
    for name in ("pharma", "onco_conference", "manufacturing"):
        p = get_profile(name)
        assert "exclusive_entity_types" not in p.model_dump(mode="json")
        assert profile_digest(p) == profile_digest(p.model_copy(update={"exclusive_entity_types": ()}))
    assert profile_digest(_profile(groups=())) != profile_digest(_profile())
