"""Extractor interface and shared note->Node construction.

Extract turns one decoded document into 1..N prose notes, each a primary Node
with a markdown `body`, tagging the verbatim `surface` of each entity mention
(with its expected `entity_type`) and citing its sub-document locus. It reads no
stored knowledge and writes only its own notes (keyed by `doc_id`), so it is
stateless and parallel.

There is no payload validation; the body is free prose. A mention tagged with an entity type the
profile does not declare is dropped from the note's `entity_refs` and counted (the name stays in
the prose); the note and its document are kept. The note-`type` label never quarantines either (it
falls back to the genre name).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Protocol

from pydantic import BaseModel, Field, field_validator, model_validator

from ..core import (
    DomainProfile,
    EntityRef,
    Node,
    Source,
    SourceLocus,
    Tier,
)
from ..decode import DecodedDocument


class ExtractorSpec(BaseModel):
    """A genre's extraction config. There is no output schema: notes are prose."""

    genre: str
    prompt: str
    entity_types: tuple[str, ...]  # the subset of the profile vocab this genre tags
    model_tier: str = "EXTRACT"  # a genre may override the EXTRACT tier
    vision: bool = False


_PAGE = re.compile(r"\b(?:pages?|pg)\.?\s*#?\s*(\d+)|\bpp?(?:\.\s*|\s+)(\d+)", re.IGNORECASE)
_SLIDE = re.compile(r"\bslides?\s*#?\s*(\d+)", re.IGNORECASE)
_SHEET_CELL = re.compile(r"^\s*'?([^'!]+?)'?!\s*([A-Za-z]{1,3}\d+)\s*$")
_SHEET = re.compile(r"\bsheet\s*[:#]?\s*(?:'([^']+)'|\"([^\"]+)\"|([^,;()]+?))\s*(?=$|[,;()]|\bcell\b)",
                    re.IGNORECASE)
_CELL = re.compile(r"\bcell\s*[:#]?\s*([A-Za-z]{1,3}\d+)\b", re.IGNORECASE)
_BARE = re.compile(r"^\s*#?(\d+)\s*(?:[-–—]\s*\d+)?\s*$")
_LOCUS_KEYS = {"page": "page", "pages": "page", "slide": "slide", "slides": "slide",
               "sheet": "sheet", "cell": "cell"}


def parse_locus(value: object) -> dict:
    """The locus fields named by one `locus` value, as `{page, slide, sheet, cell, locus_index}`
    keys (only those it names). Accepts a string ("page 3", "pp. 3-4", "slide 4", "Sheet1!B2",
    "sheet Q1, cell B2", "3"), a dict of those keys, a list of either (first value per field
    wins) or a bare number. A range keeps its first number; anything unreadable names nothing."""
    if isinstance(value, bool) or value is None:
        return {}
    if isinstance(value, int):
        return {"locus_index": value}
    if isinstance(value, dict):
        return {_LOCUS_KEYS[k.lower()]: v for k, v in value.items()
                if isinstance(k, str) and k.lower() in _LOCUS_KEYS and v is not None}
    if isinstance(value, (list, tuple)):
        out: dict = {}
        for item in value:
            for k, v in parse_locus(item).items():
                out.setdefault(k, v)
        return out
    if not isinstance(value, str):
        return {}
    if m := _SHEET_CELL.match(value):
        return {"sheet": m.group(1).strip(), "cell": m.group(2).upper()}
    out = {}
    if m := _PAGE.search(value):
        out["page"] = int(m.group(1) or m.group(2))
    if m := _SLIDE.search(value):
        out["slide"] = int(m.group(1))
    if m := _SHEET.search(value):
        out["sheet"] = next(g for g in m.groups() if g is not None).strip()
    if m := _CELL.search(value):
        out["cell"] = m.group(1).upper()
    if not out and (m := _BARE.match(value)):
        out["locus_index"] = int(m.group(1))
    return out


class RawNote(BaseModel):
    """The extractor's per-note output, before it becomes a spine Node.

    `body` is free prose. The locus fields and `entity_refs` are the only
    structure; everything domain-specific is in the prose.
    """

    body: str
    title: str = ""
    summary: str = ""
    keywords: list[str] = Field(default_factory=list)
    note_type: str | None = None  # optional grouping label (never a schema)
    page: int | None = None
    slide: int | None = None
    sheet: str | None = None
    cell: str | None = None
    # A locus number that names no kind ("locus": 3); `note_to_node` reads it as the
    # document's page or slide.
    locus_index: int | None = None
    entity_refs: list[EntityRef] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _read_locus(cls, data: object) -> object:
        """Fill the locus fields from a single `locus` value.

        The prompt asks for "the locus it came from", and the model often answers in one
        field ("locus": "page 3", "slides 4-6", "Sheet1!B2", {"page": 3}) rather than the
        flat keys, which pydantic would otherwise drop. A flat key the model also sent wins."""
        if not isinstance(data, dict) or "locus" not in data:
            return data
        out = dict(data)
        for k, v in parse_locus(out.pop("locus")).items():
            if out.get(k) is None:
                out[k] = v
        return out

    @field_validator("entity_refs", mode="before")
    @classmethod
    def _readable_mentions(cls, v: object) -> object:
        """Keep the mentions that are readable and drop the rest, so one malformed item cannot cost
        the note (and with it the document). A mention is an object with a text `surface` and
        `entity_type`; a `role` that is not text is dropped from the mention. A single object is
        read as a list of one; anything else that is not a list is no mentions."""
        if isinstance(v, dict):
            v = [v]
        if not isinstance(v, list):
            return []
        out = []
        for item in v:
            if not isinstance(item, dict):
                continue
            surface, etype = item.get("surface"), item.get("entity_type")
            if not (isinstance(surface, str) and surface.strip() and isinstance(etype, str) and etype.strip()):
                continue
            role = item.get("role")
            out.append({**item, "role": role if isinstance(role, str) else None})
        return out

    @field_validator("page", "slide", mode="before")
    @classmethod
    def _first_int_locus(cls, v: object) -> object:
        """Coerce a page/slide range ("1-2", "pp. 3-4", [3, 4]) to its first number.

        The model may report a range for a note that spans loci; the locus is a
        single int. Non-strings pass through unchanged; an unparseable string
        becomes None (no locus) instead of failing the note."""
        if isinstance(v, list):  # a list of loci ([145, 146]): its first, the smallest
            ints = [x for x in v if isinstance(x, int) and not isinstance(x, bool)]
            return min(ints) if ints else None
        if not isinstance(v, str):
            return v
        m = re.search(r"\d+", v)
        return int(m.group()) if m else None


class ExtractResult(BaseModel):
    """What one extraction produces: the prose notes and the raw date candidates read
    in the same pass. `raw_dates` are unvalidated `{quote, year, month, day, role}`
    dicts; the driver validates them into TemporalValue (`temporal.from_llm`). A
    non-LLM extractor (tracker) returns no dates; its docs date via the deterministic tier."""

    nodes: list[Node] = Field(default_factory=list)
    raw_dates: list[dict] = Field(default_factory=list)
    # every name of a declared type the text contains, kept apart from notes (`ekg/names/`);
    # a non-LLM extractor returns none
    names: list = Field(default_factory=list)
    # mentions dropped because their entity type is not declared by the profile, by type
    dropped_entity_types: dict[str, int] = Field(default_factory=dict)
    # notes dropped because they state a date their document does not contain
    # (`DateRules.verify_extracted_dates`)
    dropped_unverified_dates: int = 0


class Extractor(Protocol):
    """A genre extractor: decoded document -> notes + date candidates."""

    spec: ExtractorSpec

    def extract(
        self, decoded: DecodedDocument, profile: DomainProfile
    ) -> ExtractResult: ...


def _fallback_locus(decoded: DecodedDocument) -> SourceLocus:
    doc_id = decoded.source.doc_id
    if decoded.units:
        # A note no unit was found for is not on the first one: it takes that unit's place to
        # cite, not its title.
        return decoded.units[0].locus(doc_id).model_copy(update={"section": None})
    return SourceLocus(doc_id=doc_id)


def _note_locus(raw: RawNote, decoded: DecodedDocument) -> SourceLocus:
    """The note's locus, checked against the document's own pages and slides.

    A kindless `locus_index` becomes the document's page or slide when the document has
    exactly one of the two. A page or slide number the document does not have is dropped
    (a misread, not a place to cite); a document with no page or slide units is not checked.
    With nothing left, the note falls back to the document's first unit. A slide's title
    (`DecodedUnit.section`) goes with it."""
    have = {kind: {u.index for u in decoded.units if u.kind == kind} for kind in ("page", "slide")}
    found = {"page": raw.page, "slide": raw.slide}
    if found["page"] is None and found["slide"] is None and raw.locus_index is not None:
        kinds = [k for k in ("page", "slide") if have[k]]
        if len(kinds) == 1:
            found[kinds[0]] = raw.locus_index
    for kind in ("page", "slide"):
        if found[kind] is not None and have[kind] and found[kind] not in have[kind]:
            found[kind] = None
    if any(v is not None for v in (found["page"], found["slide"], raw.sheet, raw.cell)):
        section = next((u.section for u in decoded.units
                        if u.kind == "slide" and u.index == found["slide"]), None)
        return SourceLocus(doc_id=decoded.source.doc_id, page=found["page"], slide=found["slide"],
                           sheet=raw.sheet, cell=raw.cell, section=section)
    return _fallback_locus(decoded)


def note_to_node(
    raw: RawNote,
    index: int,
    decoded: DecodedDocument,
    spec: ExtractorSpec,
    profile: DomainProfile,
    dropped: Counter | None = None,
) -> Node:
    """Build a validated primary Node from a raw note.

    Keeps each mention whose `entity_type` the profile declares. A mention with an undeclared
    type is dropped and counted in `dropped` by type: one stray tag must not cost the document,
    and the count tells a profile reviewer which kind of thing the profile is missing. The `body`
    prose is never validated.
    """
    source = decoded.source
    locus = _note_locus(raw, decoded)

    refs = []
    for r in raw.entity_refs:
        if r.entity_type not in profile.entity_types:
            if dropped is not None:
                dropped[r.entity_type] += 1
            continue
        refs.append(EntityRef(surface=r.surface, entity_type=r.entity_type, role=r.role))
    # note-type label: use it only if it is a declared label, else the genre name.
    note_type = (
        raw.note_type if raw.note_type in profile.note_types else spec.genre
    )
    return Node(
        node_id=f"{source.doc_id}:n{index}",
        tier=Tier.PRIMARY,
        type=note_type,
        title=raw.title or (raw.body[:60]),
        summary=raw.summary,
        keywords=raw.keywords,
        body=raw.body,
        entity_refs=refs,
        source_provenance=locus,
    )
