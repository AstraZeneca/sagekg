"""The date-resolution subsystem (temporal grounding).

Deterministic generators turn a document's content and metadata (plus optional
per-deployment path/filename patterns and a venue registry) into `TemporalValue`
candidates. The LLM extractor also emits date candidates from the same read that
produces the notes (see `from_llm`), validated by `candidates_from_llm_dates`. The
role-first adjudicator (`resolve_valid_time`) pools all candidates and picks the
canonical valid time. Pure: no I/O, no store.
"""

from __future__ import annotations

from .adjudicate import Resolution, adjudicate
from .corpus_dates import corpus_date
from .from_llm import candidates_from_llm_dates
from .generators import (
    candidates_from_content,
    candidates_from_filename,
    candidates_from_metadata,
    candidates_from_path,
    candidates_from_venues,
    generate_candidates,
)
from .resolve import resolve_valid_time

__all__ = [
    "candidates_from_path",
    "candidates_from_filename",
    "candidates_from_content",
    "candidates_from_venues",
    "candidates_from_metadata",
    "generate_candidates",
    "candidates_from_llm_dates",
    "adjudicate",
    "corpus_date",
    "Resolution",
    "resolve_valid_time",
]
