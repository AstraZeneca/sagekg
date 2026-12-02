"""run_resolve fails fast when a profile declares a controlled vocabulary whose backend is not
loaded, instead of falling back to alias surface-dedup. A profile with only alias bindings runs
alias-only with no error."""

from __future__ import annotations

import pytest

from ekg.orchestrate import Project
from ekg.orchestrate.drivers import _controlled_types, run_resolve
from ekg.orchestrate.errors import FatalError
from ekg.profiles import get_profile
from ekg.resolve import StrategyEnum
from ekg.resolve.models import VocabularyTerm


def _project(tmp_path, profile: str) -> Project:
    return Project(name="t", sources_dir=tmp_path, data_dir=tmp_path, profile_name=profile)


def test_controlled_types_are_the_non_alias_bindings():
    onc = get_profile("pharma")
    # pharma binds indication->mondo (tree), target->HGNC (tree), asset->chembl (rag),
    # company->ror (rag) — all non-alias = "controlled". trial stays alias by design
    # (its NCT id is unique-in-text, so exact-match alias already canonicalizes it).
    assert _controlled_types_for(onc) == {"indication", "target", "asset", "company"}
    # manufacturing declares only alias bindings -> nothing controlled.
    assert _controlled_types_for(get_profile("manufacturing")) == set()


def _controlled_types_for(profile):
    class _P:  # _controlled_types reads project.profile only
        pass
    p = _P()
    p.profile = profile
    return _controlled_types(p)


def test_a_row_naming_no_entity_type_is_not_a_binding():
    """A resolver row with a blank entity type is not a controlled binding.

    Emitted profiles carry such a row; a row that names a type is still enforced.
    """
    from ekg.core.profile import ResolverBinding
    blank = get_profile("manufacturing").model_copy(
        update={"resolvers": (ResolverBinding(entity_type="", vocabulary="", strategy=""),)})
    assert _controlled_types_for(blank) == set()
    # A row that names a type is still enforced, even with a blank strategy.
    named = get_profile("manufacturing").model_copy(
        update={"resolvers": (ResolverBinding(entity_type="machine", vocabulary="",
                                             strategy=""),)})
    assert _controlled_types_for(named) == {"machine"}


def test_resolve_fails_fast_when_declared_vocab_absent(tmp_path, store):
    """oncology declares controlled vocabs but none are loaded -> raise, naming them."""
    proj = _project(tmp_path, "pharma")
    with pytest.raises(FatalError) as ei:
        run_resolve(proj, store=store, vocabularies={})  # explicit empty -> nothing loaded
    msg = str(ei.value)
    assert "indication" in msg and "target" in msg
    assert "allow-missing-vocab" in msg  # points at the escape hatch


def test_allow_missing_vocab_opt_out_runs_without_vocab(tmp_path, store):
    """The deliberate opt-out lets an oncology resolve run alias-only (no raise)."""
    proj = _project(tmp_path, "pharma")
    rep = run_resolve(proj, store=store, vocabularies={}, allow_missing_vocab=True)
    assert rep.resolved == 0 and rep.misses == 0  # empty store, ran with no error


def test_alias_only_profile_needs_no_vocab(tmp_path, store):
    """A profile with only alias bindings (manufacturing) has no controlled type to
    enforce -> resolve runs with no vocab and no error."""
    proj = _project(tmp_path, "manufacturing")
    rep = run_resolve(proj, store=store, vocabularies={})  # no opt-out needed
    assert rep.resolved == 0  # ran clean on an empty store


def test_partial_vocab_load_still_fails_for_the_missing_one(tmp_path, store):
    """Loading some but not all declared vocabs still fails, naming only the missing ones."""
    proj = _project(tmp_path, "pharma")
    voc = StrategyEnum("mondo", [VocabularyTerm(id="MONDO:1", label="cancer")])
    with pytest.raises(FatalError) as ei:
        run_resolve(proj, store=store, vocabularies={"indication": voc})  # target missing
    msg = str(ei.value)
    assert "target" in msg and "indication" not in msg
