"""The domain-agnostic core: the typed graph spine + the thin profile interface.

Knowledge is prose in a Node `body`; this package is everything *around* it that
is typed. Four spine classes — Source, Entity, Node, Edge — plus the
two-phase EntityRef, sub-doc SourceLocus, the AliasEntry, the engine enums, the
DomainProfile interface, and the JSONL dump/load seam.
"""

from __future__ import annotations

from .enums import (
    ORDINAL_RANK,
    Authority,
    BodyFormat,
    Confidence,
    DatePrecision,
    DateRole,
    DateSource,
    DerivedType,
    DocFormat,
    EdgeType,
    JournalStatus,
    Ordinal,
    ResolutionMethod,
    Strength,
    Tier,
)
from .degrade import (
    FailureBreaker,
    max_unit_attempts,
)
from .errors import (
    ProfileValidationError,
    UnknownEntityTypeError,
    UnknownGenreError,
)
from .models import (
    AliasEntry,
    Edge,
    Entity,
    EntityRef,
    LINEAGE_DECLARED,
    Node,
    Source,
    SourceLineage,
    SourceLink,
    SourceRebind,
    SECTION_CARD,
    note_card,
    source_card,
    SourceLocus,
    TemporalValue,
    content_version,
    identifier_tokens,
    alias_key,
    normalize_surface,
    work_id_of,
)
from .profile import (
    ConfidenceInputs,
    ConfidenceResult,
    DatePattern,
    DateRules,
    DomainProfile,
    VERSIONED_RECORD_ROLE_PRIORITY,
    GenreSpec,
    ResolverBinding,
    VenueEntry,
    profile_digest,
)
from .provenance import git_sha, repo_root
from .quantities import int_to_words, numeral_variants, words_to_int
from .serialize import dump_jsonl, kind_of, load_jsonl

__all__ = [
    "work_id_of",
    # enums
    "ORDINAL_RANK",
    "Authority",
    "BodyFormat",
    "Confidence",
    "DatePrecision",
    "DateRole",
    "DateSource",
    "DerivedType",
    "DocFormat",
    "EdgeType",
    "JournalStatus",
    "Ordinal",
    "ResolutionMethod",
    "Strength",
    "Tier",
    # degradation
    "FailureBreaker",
    "max_unit_attempts",
    # errors
    "ProfileValidationError",
    "UnknownEntityTypeError",
    "UnknownGenreError",
    # models
    "AliasEntry",
    "Edge",
    "Entity",
    "EntityRef",
    "LINEAGE_DECLARED",
    "Node",
    "Source",
    "SourceLineage",
    "SourceLink",
    "SourceRebind",
    "SECTION_CARD",
    "note_card",
    "source_card",
    "SourceLocus",
    "TemporalValue",
    "content_version",
    "identifier_tokens",
    "alias_key",
    "normalize_surface",
    # profile
    "ConfidenceInputs",
    "ConfidenceResult",
    "DatePattern",
    "DateRules",
    "DomainProfile",
    "GenreSpec",
    "ResolverBinding",
    "VERSIONED_RECORD_ROLE_PRIORITY",
    "VenueEntry",
    "profile_digest",
    # provenance
    "git_sha",
    "repo_root",
    # quantities
    "int_to_words",
    "numeral_variants",
    "words_to_int",
    # serialize
    "dump_jsonl",
    "kind_of",
    "load_jsonl",
]
