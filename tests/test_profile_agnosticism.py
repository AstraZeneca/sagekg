"""The engine is domain-agnostic, and a vocabulary change invalidates derived output.

  * the engine ingests under a vocabulary it has never seen, with no code change, and
  * changing the vocabulary changes the profile's identity, which makes derived pages stale.

The profile is a literal `DomainProfile` in a toy non-pharma domain (home cooking), so the test
cannot pass on a hardcoded pharma assumption.
"""

from __future__ import annotations

import logging

from ekg.core import (Authority, DateRole, DocFormat, DomainProfile, Entity, EntityRef, GenreSpec, Node,
                      ResolutionMethod, Source, Tier)
from ekg.core.profile import _digest_form, profile_digest
from ekg.decode.types import DecodedDocument, DecodedUnit
from ekg.extract import build_default_registry
from ekg.generate import PageGenerator, SimplePageLLM
from ekg.profiles import get_profile, list_profiles
from ekg.store import SqliteStore

from _fakes import FakeExtractLLM


def _cooking_profile(*, version: str = "v1", extra_types: tuple[str, ...] = ()) -> DomainProfile:
    """A toy non-pharma profile: a vocabulary only, with no cues, filename tokens or date rules.

    Every field but the entity types is optional with a working default (`docs/profile.md`).
    """
    return DomainProfile(
        name="cooking",
        version=version,
        entity_types=("recipe", "ingredient", "technique", *extra_types),
        note_types=("step", "tip"),
        genres=(GenreSpec(name="recipe_card", authority=Authority.MEDIUM),),
    )


def test_engine_ingests_under_a_profile_it_has_never_seen_no_code_change():
    profile = _cooking_profile()
    assert profile.authority_for_genre("recipe_card") is Authority.MEDIUM

    registry = build_default_registry(
        profile,
        llm=FakeExtractLLM([
            {"body": "Whisk the egg until smooth.", "note_type": "step",
             "entity_refs": [{"surface": "egg", "entity_type": "ingredient"}]}
        ]),
    )
    src = Source(doc_id="r1", filename="carbonara.md", rel_path="carbonara.md",
                 content_hash="h", format=DocFormat.MD)
    decoded = DecodedDocument(source=src, text="Carbonara recipe",
                              units=[DecodedUnit(kind="document", text="Carbonara recipe")])
    notes = registry.extract("recipe_card", decoded, profile).nodes

    assert len(notes) == 1
    # `ingredient` is a valid entity type because the profile declares it; `ekg/` never
    # mentions the word.
    assert notes[0].entity_refs[0].entity_type == "ingredient"


def test_extending_the_vocabulary_moves_the_profile_digest():
    """Extending the entity types changes `profile_digest`, which hashes every profile field."""
    base = _cooking_profile()
    extended = _cooking_profile(extra_types=("cuisine",))

    assert profile_digest(extended) != profile_digest(base)
    # It is a content hash: the same vocabulary built twice gives the same digest.
    assert profile_digest(_cooking_profile()) == profile_digest(base)


def test_the_event_date_settings_at_their_defaults_leave_every_shelf_digest_alone():
    """The two event-date settings are off by default and left out of the digest there, so a
    shelf profile keeps the digest it was stamped with. A profile that names a role moves it."""
    keys = ("event_roles", "no_date_order_supersedes_roles")
    for name in list_profiles():
        profile = get_profile(name)
        rules = _digest_form(profile.model_dump(mode="json")).get("date_rules") or {}
        assert not any(k in rules for k in keys), name
        for k in keys:
            on = profile.model_copy(update={"date_rules": profile.effective_date_rules().model_copy(
                update={k: (DateRole.PRESENTED_AT,)})})
            assert profile_digest(on) != profile_digest(profile), (name, k)


def test_a_page_built_under_the_old_profile_version_is_stale_under_the_new_one():
    profile = _cooking_profile()
    store = SqliteStore(":memory:")
    store.upsert_entity(Entity(entity_id="e_recipe_c", type="recipe",
                               canonical_name="Carbonara"))
    store.add_nodes([Node(node_id="page_e_recipe_c", tier=Tier.DERIVED, type="page",
                          body="## Carbonara", profile_version=profile.version,
                          entity_refs=[EntityRef(surface="Carbonara", entity_type="recipe",
                                                 entity_id="e_recipe_c",
                                                 resolution=ResolutionMethod.ALIAS)])])

    bumped = _cooking_profile(version="v999", extra_types=("cuisine",))
    gen = PageGenerator(store, bumped, llm=SimplePageLLM())
    assert gen.is_stale("e_recipe_c", store.get_node("page_e_recipe_c"))


def test_an_event_date_setting_naming_a_role_no_priority_lists_warns(caplog):
    """A listed role in no `role_priority` (the profile's or a genre's) can date a document only
    through the corpus date manifest, so the profile loads and the log says so."""
    rules = {"role_priority": ["published_at"]}
    for key in ("event_roles", "no_date_order_supersedes_roles"):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="ekg.core.profile"):
            profile = DomainProfile.model_validate({"name": "t", "version": "v1", "entity_types": ["trial"],
                                                    "date_rules": {**rules, key: ["presented_at"]}})
        assert getattr(profile.date_rules, key) == (DateRole.PRESENTED_AT,)
        assert key in caplog.text and "presented_at" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ekg.core.profile"):
        DomainProfile.model_validate({
            "name": "t", "version": "v1", "entity_types": ["trial"],
            "genres": [{"name": "deck", "authority": "low", "role_priority": ["presented_at"]}],
            "date_rules": {**rules, "event_roles": ["presented_at"]}})
    assert caplog.text == ""   # a genre's role_priority lists it
