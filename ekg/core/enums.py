"""Engine vocabularies — static, domain-independent enums.

These are the graph spine's type-like values. They are hardcoded so a typo fails
at construction instead of becoming content. Domain vocabularies (entity `type`,
`genre`, the note-`type` label) are not here; they are profile enums validated at
runtime against the active `DomainProfile`.

Content stays as plain strings: the markdown `body`, `canonical_name`, `aliases`,
a mention `surface`, a claim's `proposition`.
"""

from __future__ import annotations

from enum import Enum


class Tier(str, Enum):
    """Primary = source-extracted evidence; derived = synthesized (claim/page)."""

    PRIMARY = "primary"
    DERIVED = "derived"


class DerivedType(str, Enum):
    """The two engine-reserved `type` values a derived Node may carry.

    Primary notes instead carry a profile note-`type` *label* (a plain str,
    validated against the profile), so `Node.type` itself stays a `str`.
    """

    CLAIM = "claim"
    PAGE = "page"


class EdgeType(str, Enum):
    """The closed, engine-level epistemic edge vocabulary.

    Domain relations ("trial evaluates drug") are not edges — they live in a
    note's prose and its entity references. Adding an edge type is a deliberate
    engine change.
    """

    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    SUPERSEDES = "supersedes"
    DERIVED_FROM = "derived_from"
    # No REFINES or TEMPORAL_ORDER_UNKNOWN. A contradiction the dates cannot order stays
    # a contested CONTRADICTS (SUPERSEDES fires only when confidently ordered). The claim
    # judge emits only contradiction pairs, so there is no input that could produce REFINES.


class Ordinal(str, Enum):
    """The shared `low|medium|high` ordinal.

    Used (as distinct *roles*, same scale) for a claim's `confidence`, an edge's
    `strength`, and a Source's `authority`. Never a calibrated probability.
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# Role aliases — same scale, different meaning at the call site.
Confidence = Ordinal
Strength = Ordinal
Authority = Ordinal

# Ordering helper for the heuristics (claims, supersedence, authority compare).
ORDINAL_RANK: dict[Ordinal, int] = {Ordinal.LOW: 0, Ordinal.MEDIUM: 1, Ordinal.HIGH: 2}


class DatePrecision(str, Enum):
    """How precisely a date is known, so a coarse date is not stored as a fake exact
    day (2026 as `2026-01-01`). Precision gates supersession: two year-precision
    dates in the same year cannot be strictly ordered."""

    DAY = "day"
    MONTH = "month"
    YEAR = "year"
    INTERVAL = "interval"  # an explicit start..end span (e.g. an enrollment window)
    UNKNOWN = "unknown"    # no usable date — excluded from temporal ordering


class DateRole(str, Enum):
    """What a date means in a document. Role, not source, decides valid time: a
    conference doc's valid time is when it was presented, not its data cutoff, even
    though both are stated in the content. Profiles set the per-genre role priority.

    The general role vocabulary spans enterprise documents (meeting notes, memos,
    decisions, contracts, filings, reports, decks, correspondence, code). A profile
    declares which roles its genres carry and their priority; adding a role is an
    engine change, like adding an EdgeType. Grouped by the temporal question each
    answers, which is the grouping supersession and valid-time selection use."""

    # --- when the content was true / the described event happened (valid-time) ---
    EVENT_DATE = "event_date"        # an event occurred: meeting, incident, experiment run
    PRESENTED_AT = "presented_at"    # presented at a conference/event (a kind of event date)
    EFFECTIVE_AT = "effective_at"    # a policy/contract/decision takes effect (often != authored)
    AS_OF = "as_of"                  # point-in-time a report/statement describes ("as of Dec 31")
    PERIOD_COVERED = "period_covered"  # interval a report spans (Q3 report -> Jul..Sep); interval-valued
    DATA_CUTOFF = "data_cutoff"      # analysis/data cutoff (NOT the doc's valid time)
    PUBLISHED_AT = "published_at"    # publication/release date

    # --- when the document itself was issued/made (weaker valid-time) ---
    AUTHORED_AT = "authored_at"      # drafted/written
    FILED_AT = "filed_at"            # filing/submission (regulatory, legal)
    SENT_AT = "sent_at"              # correspondence sent/received (email, letter)
    UPDATED_AT = "updated_at"        # explicit revision/version date
    CREATED_META = "created_meta"    # file/PDF CreateDate — LOW-confidence floor (unreliable)
    PATH_YEAR = "path_year"          # coarse year from a curated path/folder (role often uncertain)

    # --- when the content stops being true (first-class supersession signal) ---
    EXPIRES_AT = "expires_at"        # expiration / sunset / valid-until — supersedes by its own terms

    UNKNOWN = "unknown"              # role could not be determined


class DateSource(str, Enum):
    """Where a date candidate came from — the tiebreak within a role, and the audit
    trail (every candidate persists its source)."""

    CONTENT = "content"          # stated in the document text (regex or LLM-extracted)
    REGISTRY = "registry"        # profile venue/event registry lookup
    PATH = "path"                # directory path pattern
    FILENAME = "filename"        # filename pattern
    METADATA = "metadata"        # PDF/office CreateDate
    LLM = "llm"                  # LLM semantic extraction/adjudication
    MANUAL = "manual"            # human-supplied correction
    CORPUS = "corpus"            # supplied with the corpus by whatever produced it (`temporal.corpus_dates`)


class ResolutionMethod(str, Enum):
    """How an entity mention's `entity_id` was filled at RESOLVE."""

    ALIAS = "alias"  # the writable alias DB (the open-ended default)
    ENUM = "enum"  # small controlled vocabulary
    TREE = "tree"  # hierarchy-aware controlled vocabulary
    RAG = "rag"  # embedding search over a vocabulary
    LLM = "llm"  # LLM adjudication of the tail / disambiguation
    REGISTRY = "registry"  # one-shot external-registry lookup


class DocFormat(str, Enum):
    """A Source's container format. Decoders key off this."""

    PDF = "pdf"
    PPTX = "pptx"
    DOCX = "docx"
    XLSX = "xlsx"
    TXT = "txt"
    HTML = "html"
    MD = "md"
    JSON = "json"  # structured export (registry/API records): rendered to prose, no schema
    IMAGE = "image"  # standalone raster (jpg/png/…): decoded via the pdf decoder (OCR)


class BodyFormat(str, Enum):
    """A Node `body`'s format. The knowledge is markdown prose."""

    MARKDOWN = "markdown"
    TEXT = "text"


class JournalStatus(str, Enum):
    """Per-(doc, stage) pipeline status. The store is the source of truth; the journal
    is a recoverable audit log, and resume state is recomputable from the store."""

    PENDING = "pending"
    OK = "ok"
    ERROR_TRANSIENT = "error_transient"  # 429/timeout -> retry with backoff
    ERROR_FATAL = "error_fatal"
    QUARANTINED = "quarantined"  # carries a reason code
