"""The domain profile — a thin graph vocabulary, induced per corpus.

A profile declares only the graph vocabulary: the entity types, the genres and
their authority ranking, the resolver registries, and a configurable confidence
heuristic. It declares no per-record field schemas. The same engine serves any
domain by swapping the profile, with no code changes.

A profile is reusable domain vocabulary; a project binds exactly one profile.
The profile version is part of the idempotency key.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import date

from pydantic import BaseModel, Field, field_validator, model_serializer, model_validator

from .enums import ORDINAL_RANK, Authority, DatePrecision, DateRole, DocFormat, Ordinal
from .errors import UnknownEntityTypeError, UnknownGenreError

_log = logging.getLogger(__name__)


class ResolverBinding(BaseModel):
    """Which vocabulary resolves an entity type.

    `vocabulary` is a built-in name from the engine's registry (`"mondo"`), a file in
    `EKG_VOCAB_DIR` named with its suffix (`"instruments.csv"`), or `"alias"` for no list
    (names are kept as written and deduplicated through the alias DB).

    `strategy` is optional. A built-in's search method is set by the registry, so the field
    is left out (or matches it). For a file it overrides the inferred method (`enum`, `tree`
    or `rag`). `"alias"` here means no list, whatever `vocabulary` says.
    """

    entity_type: str
    vocabulary: str
    strategy: str | None = None

    @property
    def is_alias(self) -> bool:
        """True when the entity type uses no list, only the alias DB."""
        return (self.strategy or "").lower() == "alias" or self.vocabulary.lower() == "alias"


class GenreSpec(BaseModel):
    """A genre the profile recognizes, with its source-authority tier.

    `cues` are lowercase substrings whose presence in a document's text is evidence
    for this genre. They are domain config consumed by the domain-agnostic classifier,
    and are unioned with the classifier's built-in library for the genre name, so they
    extend the built-ins and never replace them. Use language a human author of the
    genre would write ("inclusion criteria"), not a serializer key or one vendor's
    field label.

    `filename_tokens` and `formats` do the same for the other two signals: name
    fragments that suggest this genre, and container formats that lean toward it. All
    three default to empty and are unioned with the classifier's built-ins.

    `extract_prompt`, `vision` and `tabular` configure the extractor for this genre.
    The extractor registry otherwise decides these from hardcoded genre names
    (`{"poster","deck"}`, `DEFAULT_TABULAR_GENRES`), which a newly named genre cannot
    match. Each is OR-ed with the name-based default, so a declaration can only turn a
    behaviour on: `vision=False` means "no opinion", not suppression.

    `role_priority`, when set, replaces `DateRules.role_priority` for documents of this genre
    only: a genre of versioned records can lead with the record's own revision date
    (`VERSIONED_RECORD_ROLE_PRIORITY`) while every other genre keeps the profile's ordering.

    `structured` marks a genre whose decoded form is a nested list of labelled fields
    (`**Label**: value`) holding repeated records, such as a registry export or an
    application history. Its documents are read by rule (`StructuredRecordExtractor`): each
    repeated record becomes one note carrying its own fields and the short fields of the group
    it sits in. It declares no field names; the layout alone says what a record is.
    """

    name: str
    authority: Authority = Authority.LOW
    cues: tuple[str, ...] = ()
    filename_tokens: tuple[str, ...] = ()
    formats: tuple[DocFormat, ...] = ()
    extract_prompt: str | None = None  # this genre's prose-extraction prompt; None => the library
    vision: bool = False               # the decoded pages need a vision pass
    tabular: bool = False              # the decoded form is a table => deterministic row extraction
    role_priority: tuple[DateRole, ...] | None = None  # this genre's date-role ordering; None => the profile's
    structured: bool = False           # nested labelled fields => deterministic record extraction
    field_entity_types: dict[str, str] = Field(default_factory=dict)  # structured, tabular: label/header -> entity type


class DatePattern(BaseModel):
    """A profile-declared regex that maps a path/filename/content substring to a
    date candidate. The regex must expose named groups from {`year`,`month`,`day`}
    (whichever the pattern can capture); the engine builds a `TemporalValue` at the
    implied precision (year-only → year precision, etc.). Domain-specific config,
    consumed by the domain-agnostic candidate generator."""

    regex: str
    role: DateRole = DateRole.UNKNOWN     # what a match MEANS (path_year, presented_at, …)
    precision: DatePrecision = DatePrecision.UNKNOWN  # override if the pattern implies one
    confidence: Ordinal = Ordinal.MEDIUM  # how trustworthy this pattern is


class VenueEntry(BaseModel):
    """One row of a profile's venue/event registry: an event name/alias → the
    date (interval) it was held. Lets a doc tagged with a known event resolve to
    that event's date at event/year precision (source=registry). Domain config."""

    name: str
    aliases: tuple[str, ...] = ()
    start: date
    end: date | None = None
    precision: DatePrecision = DatePrecision.INTERVAL
    role: DateRole = DateRole.PRESENTED_AT


class DateRules(BaseModel):
    """A profile's domain-specific temporal configuration, consumed by the
    domain-agnostic date-resolution subsystem. Every part is optional; a profile
    that declares none gets the engine default (metadata + content regex + LLM).
    Holds declarative config only (patterns, a registry, priorities), no mechanism."""

    #: patterns applied to the relative PATH (year from a curated folder, etc.)
    path_patterns: tuple[DatePattern, ...] = ()
    #: patterns applied to the FILENAME
    filename_patterns: tuple[DatePattern, ...] = ()
    #: patterns applied to document CONTENT (first-page/footer date phrases)
    content_patterns: tuple[DatePattern, ...] = ()
    #: the venue/event registry
    venues: tuple[VenueEntry, ...] = ()
    #: role priority for selecting valid time — earliest wins. The engine default is a
    #: general enterprise ordering; a profile overrides per its genres. A role left out
    #: cannot win at all (see `adjudicate`), so this tuple also defines which roles are
    #: valid-time roles.
    role_priority: tuple[DateRole, ...] = (
        DateRole.PRESENTED_AT,
        DateRole.PUBLISHED_AT,
        DateRole.EVENT_DATE,
        DateRole.EFFECTIVE_AT,
        DateRole.AS_OF,
        DateRole.PERIOD_COVERED,
        # `sent_at` above `filed_at`: a letter is true when it was sent; a filing date
        # it quotes belongs to the submission it answers.
        DateRole.SENT_AT,
        DateRole.FILED_AT,
        DateRole.AUTHORED_AT,
        DateRole.UPDATED_AT,
        DateRole.PATH_YEAR,
        DateRole.CREATED_META,   # the low-confidence floor — last resort
    )
    #: Source tiebreak within a role (higher = preferred), by DateSource value.
    #: The engine default trusts a stated content/registry date over a coarse
    #: path-year, metadata last; a domain with reliably dated filenames can rank
    #: filename above content. Empty => engine default.
    source_priority: dict[str, int] = Field(default_factory=dict)

    #: Characters per scanned region (head and tail are separate regions) that the
    #: content generator reads before running the profile's patterns or the generic
    #: fallback regex. Bounds cost on very large documents. 0 or negative means "the
    #: whole document".
    content_scan_chars: int = 4000
    #: Drop an extracted note that states a calendar date its document does not contain
    #: (`extract.dates.unverified_dates`). A note extracted from a later part of a long
    #: document can state a date that appears nowhere in it; this keeps such a note out of
    #: the knowledge base. Off by default.
    verify_extracted_dates: bool = False
    #: Date roles that date one event (a meeting, a congress). Two documents dated in these roles
    #: with intervals that do not overlap record two separate events, so the lineage guard never
    #: lets one be a revision of the other. Empty by default.
    event_roles: tuple[DateRole, ...] = ()
    #: Date roles that do not order claims on their own. When both contradicting claims' dates
    #: have one of these roles, the later date does not make a `supersedes` edge; only a
    #: document's own revision does. The pair stays a live contradiction. Empty by default.
    no_date_order_supersedes_roles: tuple[DateRole, ...] = ()


#: Role priority for a corpus of versioned records — revisions of a subject that
#: outlives them: registry versions, contract amendments, SOP and policy revisions,
#: engineering change orders, amended filings, re-issued specs.
#:
#: The engine default leads with the dates a document talks about. In versioned
#: records those dates (a start date, a planned completion) belong to the subject and
#: are identical in every version, so versions would share one valid time and be
#: `contested` instead of ordered. This ordering leads with the record's own
#: revision/effective date, which is what differs between versions.
#:
#: `presented_at`/`published_at` stay high, so mixed-in conference or published
#: material resolves as under the default. A profile opts in explicitly.
VERSIONED_RECORD_ROLE_PRIORITY: tuple[DateRole, ...] = (
    DateRole.UPDATED_AT,      # the revision's own date — what makes versions distinct
    DateRole.EFFECTIVE_AT,    # when this revision started to apply
    DateRole.PRESENTED_AT,
    DateRole.PUBLISHED_AT,
    DateRole.SENT_AT,
    DateRole.FILED_AT,
    DateRole.AS_OF,
    DateRole.EVENT_DATE,      # demoted: an event a record describes, not the record
    DateRole.PERIOD_COVERED,
    DateRole.AUTHORED_AT,
    DateRole.PATH_YEAR,
    DateRole.CREATED_META,    # the low-confidence floor — last resort
)


class ConfidenceInputs(BaseModel):
    """The evidence signals a claim's ordinal confidence is computed from."""

    support_count: int = 0
    contradiction_count: int = 0
    authorities: list[Authority] = Field(default_factory=list)  # supporting sources' authority
    superseded: bool = False


class ConfidenceResult(BaseModel):
    confidence: Ordinal
    contested: bool


#: The reserved genre for a document that is none of the profile's kinds. Every profile has it
#: implicitly: no cues, LOW authority, the generic extraction prompt. The classifier's fallback
#: may choose it, so such a document enters the KB labelled and low-trust instead of being forced
#: into the nearest declared genre. It is not in `genres`, so it never changes a profile's digest;
#: a profile that declares a genre with this name keeps its own.
OTHER_GENRE = "other"


class DomainProfile(BaseModel):
    """The declared graph vocabulary for one corpus/domain.

    Concrete profiles (e.g. `profiles/drug_regulatory_review`) are instances of this class,
    built by profile induction and human-confirmed. Subclass to override
    `compute_confidence` if a domain needs a different heuristic; the default
    combines corroboration, authority and supersedence.
    """

    name: str
    version: str
    entity_types: tuple[str, ...]
    note_types: tuple[str, ...] = ()  # optional lightweight grouping labels (never a schema)
    genres: tuple[GenreSpec, ...] = ()
    resolvers: tuple[ResolverBinding, ...] = ()
    date_rules: DateRules | None = None  # domain temporal config; None => engine default
    #: Optional must-not-merge token pairs for the harmonize guard. The guard already
    #: catches universal sign markers (`X+`/`X-`, `non-X`/`X`); this adds domain
    #: oppositions such as "resistant"/"sensitive". Two names differing only by a
    #: declared pair are never the same entity. Pairs are unordered and matched
    #: lowercased. Empty is valid; the universal signals still apply.
    guard_token_pairs: tuple[tuple[str, str], ...] = ()
    #: The prose-extraction prompt for any genre without its own `extract_prompt` — the
    #: fallback between the per-genre field and the prompt library on disk. Setting it
    #: makes a profile self-contained (no file in `prompts/extract/` needed).
    #: None => fall through to the library.
    extract_prompt_generic: str | None = None
    #: Document metadata: for a document that is one record of a table (a one-row CSV or Excel
    #: file), which column fills which field, as ordered (field, column) pairs; written in a
    #: profile as `{"field": "COLUMN", ...}`. Added by hand after `profile-emit`, as `resolvers`
    #: rows are. None (absent) leaves stored metadata as it is; empty clears it at the next lint.
    #: Not in the digest when None or empty, and not in the computed version.
    source_metadata_fields: tuple[tuple[str, str], ...] | None = None
    #: Groups of entity types no one name is two of, e.g. `[["product", "project"]]`. Where the
    #: corpus types a name as one type of a group and also as another, `resolve` never learns it
    #: as an alias of either, and confirms each mention of it with the model in its own note.
    #: Empty: types are left as extracted, and every name is learned as an alias.
    exclusive_entity_types: tuple[tuple[str, ...], ...] = ()
    #: Each row of a Gantt timeline the PPTX decoder read is also a note of its own, by rule
    #: (`extract/timeline_rows.py`), so a bar's dates are findable when the model's notes skip
    #: them. Off by default: it adds notes, and claims calls, to every deck with a Gantt table.
    timeline_row_notes: bool = False

    @model_validator(mode="after")
    def _check_exclusive_entity_types(self) -> "DomainProfile":
        seen: set[str] = set()
        for group in self.exclusive_entity_types:
            if len(set(group)) < 2:
                raise ValueError(f"exclusive_entity_types: {list(group)} needs two or more types")
            unknown = [t for t in group if t not in self.entity_types]
            if unknown:
                raise ValueError(f"exclusive_entity_types: {unknown} not in entity_types")
            if again := seen & set(group):
                raise ValueError(f"exclusive_entity_types: {sorted(again)} in more than one group")
            seen |= set(group)
        return self

    def exclusive_group(self, entity_type: str) -> tuple[str, ...]:
        """The `exclusive_entity_types` group `entity_type` is in, else empty."""
        return next((tuple(g) for g in self.exclusive_entity_types if entity_type in g), ())

    @field_validator("source_metadata_fields", mode="before")
    @classmethod
    def _metadata_pairs(cls, value):
        if value is None:
            return None
        pairs = list(value.items()) if isinstance(value, dict) else [tuple(p) for p in value]
        seen: set[str] = set()
        for pair in pairs:
            if len(pair) != 2 or not all(isinstance(x, str) for x in pair):
                raise ValueError("source_metadata_fields: each entry is a field name and a column name")
            field, column = pair
            if not field or field != field.strip() or not column or column != column.strip():
                raise ValueError("source_metadata_fields: field and column names must be non-empty, "
                                 "with no surrounding spaces")
            if field in seen:
                raise ValueError(f"source_metadata_fields: field {field!r} is named twice")
            seen.add(field)
        return tuple(pairs)

    @model_serializer(mode="wrap")
    def _leave_out_unset_metadata(self, handler):
        """An unset `source_metadata_fields` is not written, so a profile without it saves back as
        it was read. A set one is written as (field, column) pairs, which keep their order where
        a JSON object written with sorted keys would not."""
        data = handler(self)
        if isinstance(data, dict) and self.source_metadata_fields is None:
            data.pop("source_metadata_fields", None)
        if isinstance(data, dict) and not self.exclusive_entity_types:
            data.pop("exclusive_entity_types", None)     # likewise when no group is set
        if isinstance(data, dict) and not self.timeline_row_notes:
            data.pop("timeline_row_notes", None)         # and at its default
        return data

    @model_validator(mode="after")
    def _check_nonempty(self) -> "DomainProfile":
        if not self.entity_types:
            raise ValueError("a profile must declare at least one entity type")
        return self

    @model_validator(mode="after")
    def _warn_on_event_roles_no_priority_lists(self) -> DomainProfile:
        """A role in no `role_priority` (the profile's or a genre's) wins a document's date only
        through the corpus date manifest, so an event-date setting naming it may never fire. The
        profile still loads: a manifest can supply that role."""
        if self.date_rules is None:
            return self
        ranked = set(self.date_rules.role_priority)
        for g in self.genres:
            ranked |= set(g.role_priority or ())
        for key in ("event_roles", "no_date_order_supersedes_roles"):
            stray = [r.value for r in getattr(self.date_rules, key) if r not in ranked]
            if stray:
                _log.warning("profile %s: date_rules.%s names %s, which no role_priority lists; only "
                             "a corpus date manifest can give a document that role", self.name, key, stray)
        return self

    # --- runtime validation of profile enums (unknown value -> review queue) ---

    def validate_entity_type(self, value: str) -> str:
        if value not in self.entity_types:
            raise UnknownEntityTypeError(value)
        return value

    def validate_genre(self, value: str) -> str:
        if value not in {g.name for g in self.genres} and value != OTHER_GENRE:
            raise UnknownGenreError(value)
        return value

    def authority_for_genre(self, genre: str) -> Authority:
        for g in self.genres:
            if g.name == genre:
                return g.authority
        if genre == OTHER_GENRE:
            return Authority.LOW
        raise UnknownGenreError(genre)

    def effective_date_rules(self, genre: str | None = None) -> DateRules:
        """The profile's temporal config, or the engine default when none is set.
        The default has no patterns or registry (it relies on doc metadata, content
        extraction and the LLM) but a general `role_priority`, so a new domain
        resolves dates with no temporal config. With `genre`, that genre's own
        `role_priority` (when it declares one) replaces the profile's."""
        rules = self.date_rules if self.date_rules is not None else DateRules()
        spec = next((g for g in self.genres if g.name == genre), None) if genre else None
        if spec is not None and spec.role_priority:
            return rules.model_copy(update={"role_priority": tuple(spec.role_priority)})
        return rules

    def resolver_for(self, entity_type: str) -> ResolverBinding:
        for r in self.resolvers:
            if r.entity_type == entity_type:
                return r
        # Open-ended default: the writable alias DB (the dedup mechanism).
        return ResolverBinding(entity_type=entity_type, vocabulary="alias", strategy="alias")

    # --- the profile-configurable confidence heuristic ---

    def compute_confidence(self, inputs: ConfidenceInputs) -> ConfidenceResult:
        """An ordinal heuristic over support/contradiction counts, authority and supersedence.

        The inputs are stored, so this math can be upgraded without re-ingesting.
        Never a calibrated probability; the *reasoning* is written into page prose.
        """
        contested = inputs.contradiction_count > 0
        max_auth = max(
            (ORDINAL_RANK[a] for a in inputs.authorities),
            default=ORDINAL_RANK[Authority.LOW],
        )

        # Base level: a single low-authority source is low; corroboration or a
        # high-authority source raises it.
        if inputs.support_count >= 3 or max_auth >= ORDINAL_RANK[Authority.HIGH]:
            level = 2  # high
        elif inputs.support_count == 2 or max_auth >= ORDINAL_RANK[Authority.MEDIUM]:
            level = 1  # medium
        else:
            level = 0  # low

        # Contradiction and supersedence each pull it down a notch.
        if contested:
            level -= 1
        if inputs.superseded:
            level -= 1
        level = max(0, min(2, level))

        confidence = {0: Ordinal.LOW, 1: Ordinal.MEDIUM, 2: Ordinal.HIGH}[level]
        return ConfidenceResult(confidence=confidence, contested=contested)


def profile_digest(profile: DomainProfile) -> str:
    """A content hash over every field of a bound profile.

    The pipeline keys idempotency on `version`; this digest changes whenever any field
    changes, including a file edited in place without a version bump. A store that records
    both can detect one version name arriving with different content.

    Canonical form is `sort_keys` JSON of the model dump, so the digest depends on the
    profile's values, not on the key order of the source file.
    """
    payload = json.dumps(_digest_form(profile.model_dump(mode="json")), sort_keys=True,
                         ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


#: Options added after profiles were first stamped. Left at their default they are left out of
#: the digest, so a profile written before they existed keeps the digest it was stamped with.
_GENRE_OPTIONS_SINCE_STAMPED = {"structured": False, "field_entity_types": {}}
_DATE_OPTIONS_SINCE_STAMPED = {"verify_extracted_dates": False, "event_roles": [],
                               "no_date_order_supersedes_roles": []}


def _digest_form(dump: dict) -> dict:
    for key in ("source_metadata_fields", "exclusive_entity_types", "timeline_row_notes"):
        if not dump.get(key):
            dump.pop(key, None)
    for g in dump.get("genres") or []:
        for k, default in _GENRE_OPTIONS_SINCE_STAMPED.items():
            if g.get(k) == default:
                g.pop(k, None)
    rules = dump.get("date_rules")
    if isinstance(rules, dict):
        for k, default in _DATE_OPTIONS_SINCE_STAMPED.items():
            if rules.get(k) == default:
                rules.pop(k, None)
    return dump
