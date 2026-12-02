"""A profile binds an entity type to a built-in vocabulary by name, or to its own file by
suffix; the search method comes from the registry for a built-in, and is inferred (or set by
the profile) for a file."""

from __future__ import annotations

import json

import pytest

from ekg.core import DomainProfile
from ekg.core.profile import ResolverBinding
from ekg.resolve.backends import StrategyRag, StrategyTree
from ekg.resolve.loader import (RAG_MIN_TERMS, binding_config, is_vocabulary_file,
                                load_config, load_profile_vocabularies)


def _profile(*bindings):
    return DomainProfile(name="t", version="1", entity_types=("instrument", "indication", "trial"),
                         resolvers=[ResolverBinding(**b) for b in bindings])


def _registry(tmp_path):
    cfg = tmp_path / "vocabularies.yaml"
    cfg.write_text("vocabularies:\n  mondo:\n    strategy: tree\n    source: mondo.json\n"
                   "    source_format: obojson\n    prefix: MONDO\n", encoding="utf-8")
    return cfg


def _csv(path, rows):
    path.write_text("id,label,synonyms\n" + "".join(f"{i},{l},{s}\n" for i, l, s in rows),
                    encoding="utf-8")


def test_a_profile_can_name_its_own_file_with_no_registry_entry(tmp_path):
    _csv(tmp_path / "instruments.csv", [("INS-1", "Mass spectrometer", "MS|mass spec")])
    p = _profile({"entity_type": "instrument", "vocabulary": "instruments.csv"})
    v = load_profile_vocabularies(p, config_path=_registry(tmp_path), base_dir=tmp_path)
    assert isinstance(v["instrument"], StrategyTree)
    assert [t.id for t in v["instrument"].search("mass spec")] == ["INS-1"]


def test_a_large_flat_file_is_searched_by_nearest_neighbour(tmp_path):
    _csv(tmp_path / "big.csv", [(f"X{i}", f"item {i}", "") for i in range(RAG_MIN_TERMS + 1)])
    p = _profile({"entity_type": "instrument", "vocabulary": "big.csv"})
    made = []
    v = load_profile_vocabularies(p, config_path=_registry(tmp_path), base_dir=tmp_path,
                                  embedder_factory=lambda: made.append(1) or _NoEmbedder())
    assert isinstance(v["instrument"], StrategyRag) and made == [1]


def test_a_file_with_a_hierarchy_is_searched_by_name_whatever_its_size(tmp_path):
    rows = "".join(f"X{i},item {i},,X0\n" for i in range(1, RAG_MIN_TERMS + 2))
    (tmp_path / "tree.csv").write_text("id,label,synonyms,parents\nX0,root,,\n" + rows, encoding="utf-8")
    p = _profile({"entity_type": "instrument", "vocabulary": "tree.csv"})
    v = load_profile_vocabularies(p, config_path=_registry(tmp_path), base_dir=tmp_path)
    assert isinstance(v["instrument"], StrategyTree)


def test_the_profile_strategy_overrides_inference_for_a_file(tmp_path):
    _csv(tmp_path / "small.csv", [("A", "alpha", "")])
    p = _profile({"entity_type": "instrument", "vocabulary": "small.csv", "strategy": "rag"})
    v = load_profile_vocabularies(p, config_path=_registry(tmp_path), base_dir=tmp_path,
                                  embedder_factory=_NoEmbedder)
    assert isinstance(v["instrument"], StrategyRag)


def test_json_files_are_told_apart_by_shape(tmp_path):
    (tmp_path / "flat.json").write_text(json.dumps([{"id": "A", "label": "alpha", "synonyms": ["a"]}]))
    (tmp_path / "onto.json").write_text(json.dumps({"graphs": [{"nodes": [
        {"id": "http://x/T_1", "lbl": "thing", "meta": {"synonyms": [{"val": "stuff"}]}}], "edges": []}]}))
    (tmp_path / "other.json").write_text(json.dumps({"terms": []}))
    p = _profile({"entity_type": "instrument", "vocabulary": "flat.json"},
                 {"entity_type": "indication", "vocabulary": "onto.json"})
    v = load_profile_vocabularies(p, config_path=_registry(tmp_path), base_dir=tmp_path)
    assert [t.id for t in v["instrument"].search("a")] == ["A"]
    assert v["indication"].search("stuff")
    with pytest.raises(ValueError, match="list of"):
        binding_config(ResolverBinding(entity_type="x", vocabulary="other.json"), {}, tmp_path)


def test_a_built_in_takes_its_strategy_from_the_registry(tmp_path):
    configs = {c.name: c for c in load_config(_registry(tmp_path))}
    (tmp_path / "mondo.json").write_text("{}")
    ok = ResolverBinding(entity_type="indication", vocabulary="mondo")
    same = ResolverBinding(entity_type="indication", vocabulary="mondo", strategy="tree")
    clash = ResolverBinding(entity_type="indication", vocabulary="mondo", strategy="rag")
    assert binding_config(ok, configs, tmp_path).strategy.value == "tree"
    assert binding_config(same, configs, tmp_path).strategy.value == "tree"
    with pytest.raises(ValueError, match="searched by tree"):
        binding_config(clash, configs, tmp_path)


def test_problems_are_reported_in_words_the_user_can_act_on(tmp_path):
    configs = {c.name: c for c in load_config(_registry(tmp_path))}
    with pytest.raises(ValueError, match=r"unknown vocabulary 'mondoo' \(built-ins: mondo"):
        binding_config(ResolverBinding(entity_type="x", vocabulary="mondoo"), configs, tmp_path)
    with pytest.raises(ValueError, match="sagekg vocab fetch mondo"):
        binding_config(ResolverBinding(entity_type="x", vocabulary="mondo"), configs, tmp_path)
    with pytest.raises(ValueError, match="instruments.csv is not in"):
        binding_config(ResolverBinding(entity_type="x", vocabulary="instruments.csv"), configs, tmp_path)


def test_alias_and_blank_rows_load_nothing_and_a_missing_file_is_skipped(tmp_path):
    p = _profile({"entity_type": "trial", "vocabulary": "alias", "strategy": "alias"},
                 {"entity_type": "", "vocabulary": "", "strategy": ""},
                 {"entity_type": "instrument", "vocabulary": "missing.csv"})
    assert load_profile_vocabularies(p, config_path=_registry(tmp_path), base_dir=tmp_path) == {}
    assert ResolverBinding(entity_type="t", vocabulary="alias").is_alias
    assert not ResolverBinding(entity_type="t", vocabulary="instruments.csv").is_alias
    assert is_vocabulary_file("glossaries/instruments.TSV") and not is_vocabulary_file("mondo")


def test_a_file_binding_without_a_strategy_is_a_controlled_type(tmp_path, monkeypatch):
    """A binding that names a file but no strategy uses a list, so resolve must load it."""
    from ekg.orchestrate.drivers import _controlled_types

    class _P:
        profile = _profile({"entity_type": "instrument", "vocabulary": "instruments.csv"},
                           {"entity_type": "trial", "vocabulary": "alias"})
    assert _controlled_types(_P()) == {"instrument"}


def test_rag_vocabularies_share_one_embedder_built_once(tmp_path):
    for name in ("a.csv", "b.csv"):
        _csv(tmp_path / name, [(f"{name}{i}", f"term {i}", "") for i in range(RAG_MIN_TERMS + 1)])
    p = _profile({"entity_type": "instrument", "vocabulary": "a.csv"},
                 {"entity_type": "indication", "vocabulary": "b.csv"})
    made = []
    v = load_profile_vocabularies(p, config_path=_registry(tmp_path), base_dir=tmp_path,
                                  embedder_factory=lambda: made.append(_NoEmbedder()) or made[-1])
    assert len(made) == 1 and len(v) == 2


class _NoEmbedder:
    def query(self, text, max_results):
        return []
