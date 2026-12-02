"""Classify stage: detect a document's *genre*, driven by the profile."""

from __future__ import annotations

from .classify import (
    Classification,
    GenreLLM,
    LlmGenreClassifier,
    apply_authority,
    classify,
)

__all__ = [
    "Classification",
    "GenreLLM",
    "LlmGenreClassifier",
    "apply_authority",
    "classify",
]
