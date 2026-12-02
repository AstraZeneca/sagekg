"""Extract stage: genre-routed prose-note extraction."""

from __future__ import annotations

from .base import Extractor, ExtractorSpec, ExtractResult, RawNote, note_to_node
from .llm_extractor import ClaudeExtractLLM, ExtractLLM, LlmExtractor
from .prompts import load_prompt
from .registry import (
    DEFAULT_TABULAR_GENRES,
    ExtractorRegistry,
    build_default_registry,
)
from .tracker import TrackerExtractor

__all__ = [
    "Extractor",
    "ExtractorSpec",
    "ExtractResult",
    "RawNote",
    "note_to_node",
    "ExtractLLM",
    "ClaudeExtractLLM",
    "LlmExtractor",
    "TrackerExtractor",
    "ExtractorRegistry",
    "build_default_registry",
    "DEFAULT_TABULAR_GENRES",
    "load_prompt",
]
