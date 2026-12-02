"""Resolution toolkit: controlled-vocabulary backends and the writable alias DB.

Provides a Strategy Protocol with scale-tiered read-only backends (enum/tree/rag),
YAML/JSON-declared vocabularies, ontology parsers and a store-backed cache; the writable
`alias` backend, which accumulates from the corpus and performs dedup; and an LLM
`Adjudicator` for disambiguation. `ResolveStage` orchestrates these.
"""

from __future__ import annotations

from .adjudicator import Adjudicator, ClaudeAdjudicator
from .alias import AliasResolver, ResolveResult
from .backends import Embedder, StrategyEnum, StrategyRag, StrategyTree
from .embedder import HashEmbedder, VectorStoreEmbedder
from .loader import (
    VocabularyConfig,
    load_config,
    load_profile_vocabularies,
    load_vocabulary,
)
from .models import SourceFormat, VocabularyInfo, VocabularyStrategy, VocabularyTerm
from .parsers import parse
from .stage import ResolveReport, ResolveStage
from .strategy import Strategy

__all__ = [
    "Adjudicator",
    "ClaudeAdjudicator",
    "AliasResolver",
    "ResolveResult",
    "Embedder",
    "HashEmbedder",
    "VectorStoreEmbedder",
    "StrategyEnum",
    "StrategyRag",
    "StrategyTree",
    "VocabularyConfig",
    "load_config",
    "load_profile_vocabularies",
    "load_vocabulary",
    "SourceFormat",
    "VocabularyInfo",
    "VocabularyStrategy",
    "VocabularyTerm",
    "parse",
    "ResolveReport",
    "ResolveStage",
    "Strategy",
]
