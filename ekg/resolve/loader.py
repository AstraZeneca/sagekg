"""Load YAML/JSON-declared vocabularies into Strategy backends.

A YAML (or JSON) config maps `name -> {strategy, source, source_format}`; this resolves
it into a read-only Strategy backend, with a processed-JSON cache so reload is fast and
lookups stay local instead of calling a live registry per document.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from .backends import Embedder, StrategyEnum, StrategyRag, StrategyTree
from .models import SourceFormat, VocabularyStrategy, VocabularyTerm
from .parsers import parse
from .strategy import Strategy


class VocabularyConfig(BaseModel):
    name: str
    #: None = infer from the terms when they load (`infer_strategy`); used for files a profile
    #: names directly without a strategy.
    strategy: VocabularyStrategy | None = None
    source: str | None = None
    source_format: SourceFormat | None = None
    #: optional VocabularyTerm-field -> source-key remap for flat JSON sources whose
    #: keys differ from VocabularyTerm's (e.g. {id: code, label: name}).
    field_map: dict[str, str] | None = None
    #: for obojson sources: keep only this ontology's own nodes (e.g. "MONDO"),
    #: skipping xref nodes from merged ontologies.
    prefix: str | None = None
    #: where `sagekg vocab fetch` gets a built-in's data (see `ekg.resolve.fetch`).
    fetch: dict | None = None
    #: "concept": one id per real-world thing. "form": the vocabulary gives forms of one thing
    #: their own ids and links them by `relationships.form_of` (see `ekg.resolve.identity`).
    ids: Literal["concept", "form"] = "concept"
    #: "vocabulary": entity names for resolve. "document_types": a catalogue of kinds of
    #: document, offered to the profile stage's grouping probe; never bound by a resolver.
    kind: Literal["vocabulary", "document_types"] = "vocabulary"


def load_config(path: str | Path) -> list[VocabularyConfig]:
    """Read a YAML/JSON vocabulary config file into typed entries."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw) if path.suffix == ".json" else yaml.safe_load(raw)
    out: list[VocabularyConfig] = []
    for name, spec in (data.get("vocabularies", {})).items():
        out.append(VocabularyConfig(name=name, **spec))
    return out


#: Suffixes a profile may use to name a vocabulary file directly, and the format each means.
#: `.json` is told apart by shape: a list of terms, or OBO-Graphs JSON (an object with `graphs`).
VOCAB_FILE_SUFFIXES = (".csv", ".tsv", ".obo", ".json")
_SUFFIX_FORMAT = {".csv": SourceFormat.CSV, ".tsv": SourceFormat.TSV, ".obo": SourceFormat.OBO}

#: A flat list longer than this is searched by nearest neighbour (`rag`); a shorter one, or any
#: list with a hierarchy, by name (`tree`). Name search scans the whole list on a miss.
RAG_MIN_TERMS = 5_000


def is_vocabulary_file(vocabulary: str) -> bool:
    """Whether a profile's `vocabulary` names a file (it ends in a known suffix) rather than a
    built-in."""
    return Path(vocabulary).suffix.lower() in VOCAB_FILE_SUFFIXES


def _json_format(path: Path) -> SourceFormat:
    with open(path, encoding="utf-8") as f:
        head = f.read(1 << 16).lstrip()
    if head.startswith("["):
        return SourceFormat.JSON_FLAT
    if head.startswith("{") and '"graphs"' in head:
        return SourceFormat.OBOJSON
    raise ValueError(f"{path.name}: a JSON vocabulary must be a list of {{id, label, synonyms}} "
                     "objects, or OBO-Graphs JSON")


def file_config(vocabulary: str, base_dir: str | Path, strategy: str | None = None) -> VocabularyConfig:
    """The config for a vocabulary file a profile names directly: its format from the suffix
    (and, for `.json`, its shape); its strategy as given, or None to infer it on load."""
    path = Path(base_dir) / vocabulary
    suffix = path.suffix.lower()
    fmt = _json_format(path) if suffix == ".json" else _SUFFIX_FORMAT[suffix]
    return VocabularyConfig(name=vocabulary, source=vocabulary, source_format=fmt,
                            strategy=VocabularyStrategy(strategy.lower()) if strategy else None)


def infer_strategy(terms: list[VocabularyTerm]) -> VocabularyStrategy:
    """`tree` for a list with a hierarchy or of modest size; `rag` for a large flat list."""
    if any(t.parents for t in terms) or len(terms) <= RAG_MIN_TERMS:
        return VocabularyStrategy.TREE
    return VocabularyStrategy.RAG


def _cache_path(cache_dir: Path, name: str) -> Path:
    return cache_dir / f"{name}.json"


def load_vocabulary(
    config: VocabularyConfig,
    *,
    base_dir: Path | None = None,
    cache_dir: Path | None = None,
    embedder: Embedder | None = None,
) -> Strategy:
    """Load + parse a vocabulary into its backend. A config without a strategy gets one from
    `infer_strategy`."""
    terms = _load_terms(config, base_dir, cache_dir)
    return _backend(config.name, config.strategy or infer_strategy(terms), terms, embedder)


def _backend(name: str, strategy: VocabularyStrategy, terms: list[VocabularyTerm],
             embedder: Embedder | None) -> Strategy:
    if strategy is VocabularyStrategy.ENUM:
        return StrategyEnum(name, terms)
    if strategy is VocabularyStrategy.TREE:
        return StrategyTree(name, terms)
    if strategy is VocabularyStrategy.RAG:
        return StrategyRag(name, terms, embedder=embedder)
    raise ValueError(f"{strategy} is not a read-only vocabulary strategy")


def _load_terms(
    config: VocabularyConfig, base_dir: Path | None, cache_dir: Path | None
) -> list[VocabularyTerm]:
    if config.source is None or config.source_format is None:
        return []
    source = Path(base_dir or ".") / config.source
    cache = _cache_path(cache_dir, config.name.replace("/", "__")) if cache_dir else None
    if cache and cache.exists() and cache.stat().st_mtime >= source.stat().st_mtime:
        data = json.loads(cache.read_text(encoding="utf-8"))
        return [VocabularyTerm.model_validate(t) for t in data]
    terms = parse(source, config.source_format, config.field_map, config.prefix)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([t.model_dump() for t in terms]), encoding="utf-8")
    return terms


def binding_config(binding, configs: dict[str, VocabularyConfig],
                   base_dir: str | Path) -> VocabularyConfig:
    """The config a profile binding resolves to. Raises ValueError, with a message for the
    user, when the vocabulary is unknown, its file is missing or unreadable, or the binding
    sets a strategy that contradicts a built-in's."""
    voc = binding.vocabulary
    if is_vocabulary_file(voc):
        if not (Path(base_dir) / voc).is_file():
            raise ValueError(f"{binding.entity_type}: vocabulary file {voc} is not in {base_dir}")
        if binding.strategy and binding.strategy.lower() not in ("enum", "tree", "rag"):
            raise ValueError(f"{binding.entity_type}: strategy {binding.strategy!r} is not one "
                             "of enum, tree, rag")
        return file_config(voc, base_dir, binding.strategy)
    cfg = configs.get(voc.lower())
    known = ", ".join(sorted(n for n, c in configs.items() if c.kind == "vocabulary")) or "none"
    if cfg is None:
        raise ValueError(f"{binding.entity_type}: unknown vocabulary {voc!r} (built-ins: {known}; "
                         f"a file needs its suffix: {', '.join(VOCAB_FILE_SUFFIXES)})")
    if cfg.kind != "vocabulary":
        raise ValueError(f"{binding.entity_type}: {voc!r} is a document-type catalogue, read by "
                         f"the profile stage (`--doc-types`), not a resolver vocabulary "
                         f"(built-ins: {known})")
    if binding.strategy and cfg.strategy and binding.strategy.lower() != cfg.strategy.value:
        raise ValueError(f"{binding.entity_type}: the built-in {voc} is searched by "
                         f"{cfg.strategy.value}; remove `strategy: {binding.strategy}` from the "
                         "profile")
    if cfg.source and not (Path(base_dir) / cfg.source).is_file():
        raise ValueError(f"{binding.entity_type}: {voc} needs {cfg.source} in {base_dir} "
                         f"(`sagekg vocab fetch {voc.lower()}`)")
    return cfg


def load_profile_vocabularies(
    profile,
    *,
    config_path: str | Path,
    base_dir: str | Path,
    cache_dir: str | Path | None = None,
    embedder: Embedder | None = None,
    embedder_factory: Callable[[], Embedder] | None = None,
) -> dict[str, Strategy]:
    """Build the `{entity_type: Strategy}` map ResolveStage consumes from the profile's
    bindings that use a list. A binding names a built-in in `config_path` or a file in
    `base_dir` (see `binding_config`). A binding that cannot be loaded is skipped, so its
    entity type falls back to the alias DB; `run_resolve` refuses to start in that case unless
    told to allow it. Returns {} if nothing loads.

    Every `rag` vocabulary shares one embedder: `embedder`, or one built by `embedder_factory`
    the first time a vocabulary turns out to need it.

    Built-in names match case-insensitively: a binding to "HGNC" and a config key "hgnc" are
    the same vocabulary."""
    try:
        configs = {c.name.lower(): c for c in load_config(config_path)}
    except Exception:  # noqa: BLE001 — no/blank config -> only file bindings can load
        configs = {}
    out: dict[str, Strategy] = {}
    for b in profile.resolvers:
        if not b.entity_type or b.is_alias:
            continue
        try:
            cfg = binding_config(b, configs, base_dir)
        except ValueError:
            continue
        try:
            terms = _load_terms(cfg, Path(base_dir), Path(cache_dir) if cache_dir else None)
            strategy = cfg.strategy or infer_strategy(terms)
            if strategy is VocabularyStrategy.RAG and embedder is None and embedder_factory:
                embedder = embedder_factory()
            out[b.entity_type] = _backend(cfg.name, strategy, terms, embedder)
        except Exception:  # noqa: BLE001 — a bad vocab must not sink the whole stage
            continue
    return out
