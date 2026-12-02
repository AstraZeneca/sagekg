"""Controlled-vocabulary term models.

`VocabularyTerm` maps onto Entity `{entity_id, canonical_name, aliases, resolver_provenance}`.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class VocabularyStrategy(str, Enum):
    ENUM = "enum"  # < 100 terms, in-memory dict
    TREE = "tree"  # < 1000 terms, hierarchy-aware
    RAG = "rag"  # 1000+ terms, embedding search
    ALIAS = "alias"  # writable, accumulating (the open-ended default)


class SourceFormat(str, Enum):
    JSON_FLAT = "json_flat"
    JSON_HIERARCHICAL = "json_hierarchical"
    OBOJSON = "obojson"  # OBO-Graphs JSON (MONDO/UBERON/etc.): graphs[0].nodes, meta.synonyms
    CSV = "csv"
    TSV = "tsv"
    OBO = "obo"
    ROR = "ror"  # ROR v2 org registry: records with names[]{value,types} -> label+synonyms


class VocabularyTerm(BaseModel):
    """A single canonical term: id + label + synonyms + hierarchy."""

    id: str
    label: str
    synonyms: list[str] = Field(default_factory=list)
    definition: str | None = None
    parents: list[str] = Field(default_factory=list)
    children: list[str] = Field(default_factory=list)
    relationships: dict[str, list[str]] = Field(default_factory=dict)


class VocabularyInfo(BaseModel):
    name: str
    strategy: VocabularyStrategy
    source_format: str = ""
    term_count: int = 0
