"""The domain-agnostic core schema — the typed graph spine.

Four pydantic classes carry everything:

  * **Source** — the provenance anchor: the document a note came from.
  * **Entity** — canonical identity of a thing the corpus talks about.
  * **Node** — the unified prose-bearing class (note | claim | page), discriminated
    by `tier` + `type`. Its `body` is a markdown `TEXT` field: the knowledge.
  * **Edge** — a closed-vocabulary epistemic relation between assertions.

Plus **EntityRef** (the two-phase mention), **SourceLocus** (sub-doc provenance),
and **AliasEntry** (one row of the writable alias index).

A Node's domain-specific content is its markdown `body`,
never a per-domain typed/validated payload. There is no `create_model`, no field
schema. The only structured data is this spine. Frontmatter-equivalent metadata
(`title`, `summary`, `keywords`) are typed columns, never JSON inside `body`.
"""

from __future__ import annotations

import hashlib
import os
import re
from datetime import date, datetime, timezone

from pydantic import BaseModel, Field, field_validator, model_serializer, model_validator

from .enums import (
    Authority,
    BodyFormat,
    Confidence,
    DatePrecision,
    DateRole,
    DateSource,
    DerivedType,
    DocFormat,
    EdgeType,
    Ordinal,
    ResolutionMethod,
    Strength,
    Tier,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def normalize_surface(surface: str) -> str:
    """Canonicalize a mention surface for the alias index key.

    Lowercase, unify separators (`-`/`_`/`/` -> space), collapse whitespace, strip
    surrounding punctuation. Unifying separators is what collapses code variants
    like `ABC-123` / `Abc 123` / `abc_123` onto one key.
    This is the key normalization only; the stored `surface` stays verbatim.
    """
    s = surface.strip().lower()
    s = re.sub(r"[-_/]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" \t\r\n.,;:!?'\"()[]{}")


#: A `-` that ends a token ("HER2-", "ER-/PR-") is a negative sign, not a separator.
_SIGN_MINUS_RE = re.compile(r"(?<=[\w+%])-(?=$|[\s/,;:)\]])")
_KEPT_MINUS = "\x00"


def alias_key(surface: str) -> str:
    """The alias index key of a surface: `normalize_surface`, except that a `-` ending a token
    is a sign and is kept, so "HER2-" and "HER2" are different keys while `ABC-123` and
    `Abc 123` still meet. Used only to store and look up alias rows."""
    return normalize_surface(_SIGN_MINUS_RE.sub(_KEPT_MINUS, surface.strip().lower())
                             ).replace(_KEPT_MINUS, "-")


#: identifier shape: contains a digit AND a letter, >=4 chars. Catches `VOL-301`, `NCT01234567`,
#: `REV-4`, `AMD-2`; excludes bare numbers (years, doses, counts), which are never identities.
#: Hyphens and underscores are kept (unlike `normalize_surface`) so an identifier stays one token.
_IDENTIFIER_RE = re.compile(r"^(?=[\w-]*\d)(?=[\w-]*[^\W\d_])[\w-]{4,}$", re.UNICODE)
_WORD_RE = re.compile(r"[\w-]+", re.UNICODE)


def identifier_tokens(text: str) -> set[str]:
    """The identifier-shaped tokens in a string, lowercased for matching.

    Shared by source lineage (do two documents carry the same record id?) and entity blocking
    (does one name carry the id another name is?), so both use one definition."""
    return {t.lower() for t in _WORD_RE.findall(text or "") if _IDENTIFIER_RE.match(t)}


def content_version(
    body: str,
    entity_refs: "list[EntityRef]",
    source_provenance: "SourceLocus | None",
) -> str:
    """Deterministic content-hash identity of a Node (the `version`).

    Hashes the *immutable* content set at EXTRACT/LOAD — `body`, each mention's
    verbatim `surface` + `entity_type` + `role`, and sub-doc provenance —
    excluding the resolved `entity_id`. RESOLVE fills ids
    without bumping the version (nodes are immutable after LOAD); only an actual
    correction to the body bumps it. Reused by page idempotency, dedup, and
    derived-staleness as a stable identity.
    """
    h = hashlib.sha256()
    h.update(body.encode("utf-8"))
    for ref in entity_refs:
        h.update(b"\x00")
        h.update(ref.surface.encode("utf-8"))
        h.update(b"\x01")
        h.update(ref.entity_type.encode("utf-8"))
        h.update(b"\x02")
        h.update((ref.role or "").encode("utf-8"))
    if source_provenance is not None:
        h.update(b"\x03")
        # `section` says where the note sits (its slide's title), not what it asserts: left out, so
        # recording it changes no note's version and makes nothing stale.
        h.update(source_provenance.model_dump_json(exclude={"section"}).encode("utf-8"))
    return h.hexdigest()[:16]


class SourceLocus(BaseModel):
    """Sub-document provenance for a primary note.

    Cites the exact origin: a page, a slide, or a `sheet!cell`. `doc_id` ties it
    back to the Source. `section` is the title of the slide the note came from, when the decoder
    reads one (`DecodedUnit.section`); it is stored only when set.
    """

    doc_id: str
    page: int | None = None
    slide: int | None = None
    sheet: str | None = None
    cell: str | None = None
    section: str | None = None

    @model_serializer(mode="wrap")
    def _leave_out_no_section(self, handler):
        out = handler(self)
        if isinstance(out, dict) and out.get("section") is None:
            out.pop("section", None)
        return out

    def describe(self) -> str:
        if self.page is not None:
            return f"{self.doc_id} p.{self.page}"
        if self.slide is not None:
            return f"{self.doc_id} slide {self.slide}"
        if self.sheet is not None:
            loc = self.sheet + (f"!{self.cell}" if self.cell else "")
            return f"{self.doc_id} {loc}"
        return self.doc_id


class TemporalValue(BaseModel):
    """A structured point/interval in time with precision, role, source, and
    confidence.

    Models valid time as an interval [`start`, `end`] with explicit `precision`
    rather than a bare `date`, so a year is not sorted as if day-precise. A point
    date is the interval start==end. Comparison is interval-aware (`is_after`,
    `overlaps`): two same-year year-precision dates overlap and do not strictly
    order, which prevents false supersession edges.

    `role` (what the date means), not `source` (where it came from), selects a
    document's valid time; `source`/`evidence_quote`/`resolver_version` are the
    audit trail. `confidence` is the engine's ordinal, never a calibrated
    probability. Domain-agnostic: the profile supplies role priorities and
    patterns, never new fields."""

    start: date | None = None            # interval start (== end for a point date)
    end: date | None = None              # interval end (inclusive); None with start => open/point
    display: str | None = None           # human string as found ("May 2026", "Q3 2025")
    precision: DatePrecision = DatePrecision.UNKNOWN
    role: DateRole = DateRole.UNKNOWN
    source: DateSource | None = None
    confidence: Ordinal = Ordinal.LOW
    evidence_quote: str | None = None    # the source text the date was read from (audit)
    resolver_version: str | None = None  # which resolver/version produced it (transaction-time audit)
    #: A numeric day/month date whose order the document did not settle (`05/03/2024`): read in
    #: the pattern's order. Working state for adjudication; not stored.
    order_undecided: bool = Field(default=False, exclude=True)

    @model_validator(mode="after")
    def _coherent_interval(self) -> "TemporalValue":
        # A point date: end defaults to start. A closed interval must not run backwards.
        if self.start is not None and self.end is None:
            object.__setattr__(self, "end", self.start)
        if self.start is not None and self.end is not None and self.end < self.start:
            raise ValueError(f"TemporalValue end {self.end} precedes start {self.start}")
        return self

    @property
    def known(self) -> bool:
        """True iff this carries a usable date (can participate in ordering)."""
        return self.start is not None and self.precision is not DatePrecision.UNKNOWN

    def is_after(self, other: "TemporalValue") -> bool:
        """Strictly after: this interval's start is past the other's end (no overlap).
        None-safe: an unknown date is never strictly after anything. Supersession is
        gated on this test, so overlapping intervals produce no edge."""
        if not self.known or not other.known:
            return False
        return self.start > other.end  # type: ignore[operator]

    def overlaps(self, other: "TemporalValue") -> bool:
        """Intervals share time (e.g. two same-conference docs), so they coexist and do
        not order. Unknown dates never overlap."""
        if not self.known or not other.known:
            return False
        return self.start <= other.end and other.start <= self.end  # type: ignore[operator]


class SourceLink(BaseModel):
    """One web link a document carries: its URL and, when the producer gave one, a name."""

    url: str
    name: str = ""


#: Digests of empty content, which every empty file shares (sha256, sha1, md5).
_EMPTY_DIGESTS = frozenset({
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "da39a3ee5e6b4b0d3255bfef95601890afd80709",
    "d41d8cd98f00b204e9800998ecf8427e",
})


def work_id_of(fmt: str, content_hash: str | None) -> str | None:
    """The work a file is a copy of: files of one format with identical bytes are one work, wherever
    they are stored. None when the hash does not identify the bytes: no hash, a provider's placeholder
    (`rclone:<size>:<mtime>`, `ekg/decode/provider.py`), or empty content."""
    h = (content_hash or "").strip()
    if not h or h.startswith("rclone:") or h.rsplit(":", 1)[-1].lower() in _EMPTY_DIGESTS:
        return None
    return f"w_{fmt}:{h}"


class Source(BaseModel):
    """The document a note came from — the provenance anchor.

    `rel_path` is always relative to `$EKG_SOURCES_DIR` so the chain survives
    copying the KB to another machine. `content_hash` doubles as the idempotency
    key. Valid time (the document's own content date, the basis for temporal
    supersedence, distinct from the transaction time `decoded_at`) is carried by
    `valid_time`; `doc_date` is the scalar form of `valid_time`'s start.
    `authority` is assigned from genre/venue by profile-declared rules.
    """

    doc_id: str
    filename: str
    rel_path: str
    content_hash: str
    format: DocFormat
    decoded_at: datetime | None = None
    decoder_version: str | None = None
    text_hash: str | None = None       # sha256 of the text decode wrote; ingest compares it
    #: The work this file is a copy of (`work_id_of`): set by the store from `format` and
    #: `content_hash`, never by the caller. None for empty files and placeholder hashes.
    work_id: str | None = None
    doc_date: date | None = None       # scalar form of `valid_time`'s start
    valid_time: TemporalValue | None = None  # structured valid time; None until the date resolver runs
    genre: str | None = None             # the profile genre ingest classified it as; None before ingest
    authority: Authority = Authority.LOW
    source_url: str | None = None   # the one web link to cite; None when the document has none
    # every link it carries, by the role its producer gave it ("press release", "record page"…);
    # `source_url` is chosen from these. Read from the corpus's link manifest (`decode.source_links`).
    source_links: dict[str, list[SourceLink]] | None = None
    # Document metadata copied from the columns the profile names (`source_metadata_fields`), in
    # the profile's field order, with the stamp of the mapping and text it was read from and how
    # the read went (`ekg.metadata`). All three None until read.
    metadata: dict[str, str] | None = None
    metadata_stamp: str | None = None
    metadata_status: str | None = None

    @field_validator("rel_path")
    @classmethod
    def _must_be_relative(cls, v: str) -> str:
        if os.path.isabs(v) or re.match(r"^[A-Za-z]:[\\/]", v) or v.startswith("~"):
            raise ValueError(
                f"Source.rel_path must be relative to $EKG_SOURCES_DIR, got absolute path: {v!r}"
            )
        return v


#: `SourceLineage.method` of a relation the corpus's producer declared (`ekg/lineage/manifest.py`),
#: not one the engine inferred. Only these retire what the older document alone says.
LINEAGE_DECLARED = "declared"


class SourceLineage(BaseModel):
    """One source supersedes another as a later revision of the same artifact (the source-level
    analogue of entity identity).

    Records that two documents are one artifact at two points in its life, so the claims stage
    can order their statements instead of inferring a conflict from prose alone.

    Domain-agnostic: a lineage is two `doc_id`s, a direction, and the basis in prose. It applies
    to a protocol and its amendment, a draft and its final, deck revisions, or a wiki history.

    `basis` is human-readable prose; the claims stage copies it onto the `supersedes` edge's
    `provenance`. `signals` names the detectors that proposed the pair, for diagnosing a wrong
    link."""

    new_doc_id: str  # the later revision
    old_doc_id: str  # the one it revises
    relation: str = "revises"
    method: str = ""              # llm_adjudicated | signals_unanimous | declared
    basis: str = ""               # prose: WHY these are one artifact, in order
    signals: list[str] = Field(default_factory=list)
    adjudicator_version: str = ""
    decided_at: datetime = Field(default_factory=_utcnow)


class SourceRebind(BaseModel):
    """One document's identity moved — the same document at a new path.

    Distinct from `SourceLineage` (revision), where both documents keep their own identity and
    knowledge. A rebind is identity-preserving: the old `doc_id` stops existing and everything
    attached to it (notes, resolved dates, journal, decoded text) carries over to the new one.

    Needed because `doc_id = sha1(rel_path)` (content-addressed ids would orphan every FK on each
    corpus revision), so a moved or renamed file otherwise arrives as a new document and the KB
    holds the same evidence twice.

    `status`: `pending` = a candidate awaiting human review, `done` = performed, `rejected` =
    not the same document (kept so the pass does not ask again). `basis` is prose stating the
    grounds for the identity change."""

    new_doc_id: str
    old_doc_id: str
    old_rel_path: str
    new_rel_path: str
    content_hash: str = ""
    method: str = ""              # identical_bytes | same_filename
    basis: str = ""               # prose: WHY this is one document, and what needed a human
    status: str = "done"          # pending | done | rejected
    decided_by: str = ""          # auto | human
    decided_at: datetime = Field(default_factory=_utcnow)


#: How a note's section joins its document's card in `nodes_fts.card`.
SECTION_CARD = " | section: "


def note_card(doc_card: str, section: str | None) -> str:
    """The search card of one note: its document's `source_card`, then its section when it has one,
    so a slide's title finds the notes on it though they never write the title."""
    return doc_card + SECTION_CARD + section if section else doc_card


def source_card(src: "Source | None", lineage: "SourceLineage | None" = None) -> str:
    """A note's source identity as one short line of prose — the document it came from, what
    its date means, that date, its year, its authority tier, and (when known) its lineage.

    A note's prose says what the source asserts, not what the source is, so questions like
    "does the 2024 abstract change the dose?" need this line to be retrievable and weighable.
    The store indexes it into `nodes_fts.card` and the query stage prefixes it onto context
    items; both use this function, so what retrieval matched and what the model reads agree.

    The lineage clause states whether the document is a later or earlier revision, which the
    prose itself does not say.

    Domain-agnostic: every field is a spine field on `Source`. Returns "" when there is no
    source (derived nodes)."""
    if src is None:
        return ""
    vt = src.valid_time
    day = vt.start.isoformat() if (vt and vt.start) else (src.doc_date.isoformat() if src.doc_date else "")
    # `display` is the date as found ("Last Updated 2019-03-14", "Presented 2024-09-10"), so it
    # carries the date's role in the document's own words.
    parts = [src.filename, (vt.display if vt and vt.display else ""), day, day[:4],
             f"authority {src.authority.value}"]
    # The basis is prose naming the counterpart document, written once when the lineage was
    # decided, so the card never has to render a doc_id hash at a reader.
    if lineage is not None and lineage.new_doc_id == src.doc_id:
        parts.append(f"— a later revision; it {lineage.relation} an earlier version of the same "
                     f"document{': ' + lineage.basis if lineage.basis else ''}")
    elif lineage is not None and lineage.old_doc_id == src.doc_id:
        parts.append("— an EARLIER version of this document; a later revision of it also exists "
                     "in this knowledge base")
    return " ".join(p for p in parts if p)


class EntityRef(BaseModel):
    """A mention of an entity inside a note — filled in two phases.

    EXTRACT writes the verbatim `surface` + expected `entity_type` (+ optional
    `role`). RESOLVE later fills `entity_id` + `resolution` provenance and
    never overwrites the surface. `resolved` doubles as RESOLVE's resume
    marker. In `SqliteStore` the surface lives on the immutable `nodes` table and
    the `entity_id` on the `node_entity_refs` join.
    """

    surface: str
    entity_type: str  # profile enum — validated against the active profile at LOAD
    role: str | None = None
    entity_id: str | None = None
    resolution: ResolutionMethod | None = None
    resolver_provenance: str | None = None

    @property
    def resolved(self) -> bool:
        return self.entity_id is not None

    def resolve_to(
        self,
        entity_id: str,
        method: ResolutionMethod,
        provenance: str | None = None,
    ) -> "EntityRef":
        """Return a copy with the entity_id filled — surface preserved verbatim."""
        return self.model_copy(
            update={
                "entity_id": entity_id,
                "resolution": method,
                "resolver_provenance": provenance,
            }
        )


class Entity(BaseModel):
    """A canonical thing the corpus talks about.

    `type` is a profile enum, validated at runtime. Entities have identity but no
    prose body of their own — their "page" is a derived Node.
    """

    entity_id: str
    type: str  # profile enum
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    resolver_provenance: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)


class AliasEntry(BaseModel):
    """One row of the writable alias index (a core engine mechanism, not a profile concern).

    The domain-agnostic map `{entity_type, normalized_surface} -> entity_id`,
    accumulated as documents are ingested. A surface can be ambiguous (maps to
    candidate entities); context disambiguates at resolve time, never a blind
    merge.
    """

    entity_type: str
    normalized_surface: str
    entity_id: str
    provenance: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)


class Node(BaseModel):
    """The unified prose-bearing class: note | claim | page.

    Discriminated by `tier` + `type`:
      * primary note (`tier=primary`) — one document's assertion, as prose.
      * claim (`tier=derived, type=claim`) — a prose `proposition` many notes
        assert, with an ordinal `confidence` and a `contested` flag.
      * page (`tier=derived, type=page`) — synthesized cited prose for an entity.

    `body` is the markdown knowledge prose (`TEXT`) — never a typed payload.
    `title`/`summary`/`keywords` are the frontmatter-equivalent typed columns
    (*frontmatter -> columns, prose -> body*), domain-agnostic. `version` is the
    content-hash identity. Derived nodes have no `source_provenance` — their
    provenance is `derived_from` edges.
    """

    node_id: str
    tier: Tier
    type: str  # primary: profile note-type label; derived: "claim" | "page"
    title: str = ""
    summary: str = ""
    keywords: list[str] = Field(default_factory=list)
    body: str = ""
    format: BodyFormat = BodyFormat.MARKDOWN
    entity_refs: list[EntityRef] = Field(default_factory=list)
    source_provenance: SourceLocus | None = None  # primary notes only
    proposition: str | None = None  # claims only — the prose proposition
    confidence: Confidence | None = None  # claims only — ordinal
    contested: bool = False  # claims only
    version: str = ""  # content-hash; auto-filled if empty
    prompt_version: str | None = None  # derived nodes: the prompt build signature
    profile_version: str | None = None  # derived nodes: the profile version at build
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime | None = None  # derived nodes on regeneration

    @model_validator(mode="after")
    def _validate_spine(self) -> "Node":
        if self.tier is Tier.DERIVED:
            if self.type not in (DerivedType.CLAIM.value, DerivedType.PAGE.value):
                raise ValueError(
                    f"derived Node.type must be 'claim' or 'page', got {self.type!r}"
                )
            if self.source_provenance is not None:
                raise ValueError(
                    "derived nodes carry no source_provenance — provenance is derived_from edges"
                )
        else:  # primary note
            if self.source_provenance is None:
                raise ValueError("primary notes require source_provenance (P7 traceability)")

        is_claim = self.type == DerivedType.CLAIM.value
        if self.confidence is not None and not is_claim:
            raise ValueError("confidence is set on claims only")
        if self.proposition is not None and not is_claim:
            raise ValueError("proposition is set on claims only")

        if not self.version:
            object.__setattr__(
                self,
                "version",
                content_version(self.body, self.entity_refs, self.source_provenance),
            )
        return self


#: Prefixes of the claim state a page's `derived_from` edge records in `Edge.provenance`.
STATE_SUPERSEDED_BY = "superseded_by:"
STATE_LAST_SEEN = "last_seen:"


class Edge(BaseModel):
    """A closed-vocabulary epistemic relation between assertions.

    `type` is the engine enum. `strength` is ordinal. For `derived_from`,
    `consumed_version` records the endpoint's `version` at build time, so
    derived-staleness is a set-equality check (a new/removed/corrected endpoint
    mismatches -> regenerate). `provenance` records the deterministic rule or LLM
    judgment that created the edge. On a page's `derived_from` edge to a claim it instead
    records the claim's state when the page was built, so the page goes stale when it changes:
    `superseded_by:<claim ids>` (`STATE_SUPERSEDED_BY`), `last_seen:<doc>><doc>`
    (`STATE_LAST_SEEN`), or None. A `supersedes` edge's ordering grounds in the endpoints'
    Source `doc_date`, never ingest order.
    """

    type: EdgeType
    src: str  # node_id
    dst: str  # node_id
    strength: Strength = Strength.MEDIUM
    consumed_version: str | None = None  # endpoint version at build time
    provenance: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)
