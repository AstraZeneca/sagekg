"""One name a document contains, and the checks that keep only what the text supports."""

from __future__ import annotations

import logging
import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..core import alias_key

_log = logging.getLogger(__name__)

#: The version of the inventory tables' contract (`source_inventory_*`).
VERSION = 1

#: The instruction that asks a model for a text's names. Ingest's extraction call carries it beside
#: the notes and dates; `sagekg index-sources` sends it alone.
NAMES_RULES = (
    "Also list \"names\": every name of an allowed entity type that appears anywhere in the "
    "text, including title slides, headers, footers, reference lists and passing mentions that "
    "carry no fact, and including parts the genre instruction says to skip for notes. Each as "
    "{surface (the name verbatim), entity_type (one of the allowed types), canonical_name (the "
    "full name only when the text itself spells it out, else the surface), relationship "
    "(\"direct\" when this document is that entity's own material, \"mention\" when it only "
    "refers to it, \"uncertain\" when you cannot tell), quote (the verbatim text the name "
    "appears in), year (the entity's own edition year when the text writes it beside the name, "
    "else null), year_quote (the verbatim text holding that year, or null)}. List each name "
    "once per place it appears; if none, use []."
)

#: Decode's locus markers, as `<!-- pdf-page: 3 -->`.
_MARKER = re.compile(r"^<!-- (pdf-page|pptx-slide|xlsx-sheet): (.+?) -->[ \t]*$", re.MULTILINE)
_FIELD = {"pdf-page": "page", "pptx-slide": "slide", "xlsx-sheet": "sheet"}


class Relationship(StrEnum):
    DIRECT = "direct"          # this document is the entity's own material
    MENTION = "mention"        # the document refers to it
    UNCERTAIN = "uncertain"    # the relationship or the identity cannot be told


class EvidenceKind(StrEnum):
    TEXT = "text"
    PATH = "path"


class NameMention(BaseModel):
    """One name, with the words it appears in and where."""

    model_config = ConfigDict(extra="ignore")

    surface: str = Field(min_length=1)
    entity_type: str = Field(min_length=1)
    canonical_name: str = Field(min_length=1)
    relationship: Relationship = Relationship.UNCERTAIN
    quote: str = Field(min_length=1)
    evidence_kind: EvidenceKind = EvidenceKind.TEXT
    context: str = ""
    # The entity's own edition year, never the year of the document that mentions it.
    year: int | None = Field(default=None, ge=1, le=9999)
    year_quote: str | None = None
    page: int | None = Field(default=None, ge=1)
    slide: int | None = Field(default=None, ge=1)
    sheet: str | None = None
    cell: str | None = None


def valid_names(raw: list, *, text: str, path: str, entity_types: tuple[str, ...] | list[str],
                first: dict | None = None) -> tuple[list[NameMention], int]:
    """The names of one reply that the text supports, and how many were dropped.

    A name is kept only when its type is declared, its quote is in this text (or, for a path
    quote, in the document's path) and its surface is in its quote. A year without its own
    quote is dropped from the name, not the name itself; a full name the text does not contain
    falls back to the surface. The locator comes from the decode marker before the quote, else
    from `first` (the part's first page or slide)."""
    kept: list[NameMention] = []
    dropped = 0
    markers = list(_MARKER.finditer(text))
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            dropped += 1
            continue
        item = dict(item)
        item.setdefault("canonical_name", item.get("surface") or "")
        try:
            m = NameMention.model_validate(item)
        except ValidationError:
            dropped += 1
            continue
        where = text if m.evidence_kind is EvidenceKind.TEXT else path
        if m.entity_type not in entity_types or m.quote not in where or m.surface not in m.quote:
            dropped += 1
            continue
        update: dict = {}
        if alias_key(m.canonical_name) != alias_key(m.surface) and m.canonical_name not in text \
                and m.canonical_name not in path:
            update["canonical_name"] = m.surface
        if m.year is not None and not (m.year_quote and str(m.year) in m.year_quote
                                       and (m.year_quote in text or m.year_quote in path)):
            update.update(year=None, year_quote=None)
        if m.evidence_kind is EvidenceKind.TEXT:
            at = text.find(m.quote)
            before = [mk for mk in markers if mk.start() <= at]
            if before:
                kind, value = before[-1].group(1), before[-1].group(2).strip()
                key = _FIELD[kind]
                update[key] = value if key == "sheet" else int(value) if value.isdigit() else None
            elif first:
                update.update({k: v for k, v in first.items() if k in ("page", "slide", "sheet")})
        kept.append(m.model_copy(update=update) if update else m)
    if dropped:
        _log.info("extract: dropped %d name(s) the text does not support", dropped)
    return kept, dropped
