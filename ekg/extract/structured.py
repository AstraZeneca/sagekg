"""The structured-record extractor: deterministic, one document -> one note per record.

Some documents are exports of records: an application history lists each of its submissions, a
registry export each version's fields. Decoded, they are nested lists of labelled fields
(`**Label**: value`) under labelled blocks (`- **Submission 3**:`) and headings (`### Item 2`).
Read by a model in windows, such a document loses what makes each record findable: the record's
identifier is written once per group, often after the records, so a later window sees the
records without it.

This extractor reads the layout instead. A heading starts a group. A block whose label ends in a
number ("Submission 3", "Product 1") is a record; the group's other fields are its context. Each
record becomes one note carrying its own fields and its group's short single-value fields (the
application number, the owner, the product name), so every note names the record it belongs
to. No field name is declared anywhere: the layout alone says what a record is.

Exports flatten nesting, so a group's own fields can follow its last record. They start at the
first field of the last record that the group also carries in another block (its identifier,
repeated in a summary block) and that the kind's other records lack, and run to the end.

A document of the genre with no records in this layout (a letter filed under the same genre)
goes to the fallback extractor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..core import DomainProfile, EntityRef, Node, SourceLocus, Tier
from ..decode import DecodedDocument
from .base import Extractor, ExtractorSpec, ExtractResult

_HEADING = re.compile(r"^\s*#{1,6}\s+(?P<title>.+?)\s*$")
_BLOCK = re.compile(r"^(?P<indent>\s*)[-*]\s+\*\*(?P<label>[^*]+?)\*\*:?\s*$")
_FIELD = re.compile(r"^\s*(?:[-*]\s+)?\*\*(?P<label>[^*]+?)\*\*:\s*(?P<value>\S.*?)\s*$")
_NUMBERED = re.compile(r"^(?P<stem>.*\S)\s+(?P<n>\d+)$")
#: A group field longer than this, or listing several values, is not copied into each record.
_MAX_CONTEXT_VALUE = 80


@dataclass
class _Block:
    label: str
    indent: int = 0
    parent: "_Block | None" = None
    fields: list[tuple[str, str]] = field(default_factory=list)

    @property
    def stem(self) -> str | None:
        m = _NUMBERED.match(self.label)
        return m.group("stem") if m else None


@dataclass
class _Group:
    title: str
    fields: list[tuple[str, str]] = field(default_factory=list)   # fields outside any block
    blocks: list[_Block] = field(default_factory=list)


def parse_groups(text: str) -> list[_Group]:
    """The document as groups (one per heading; one in all when there is none) of blocks and
    fields. A field belongs to the block most recently opened in its group."""
    groups = [_Group(title="")]
    cur: _Block | None = None
    for line in (text or "").splitlines():
        if (h := _HEADING.match(line)):
            groups.append(_Group(title=h.group("title")))
            cur = None
        elif (b := _BLOCK.match(line)):
            indent = len(b.group("indent").expandtabs(4))
            parent = cur
            while parent is not None and parent.indent >= indent:
                parent = parent.parent
            cur = _Block(label=b.group("label").strip(), indent=indent, parent=parent)
            groups[-1].blocks.append(cur)
        elif (f := _FIELD.match(line)):
            pair = (f.group("label").strip(), f.group("value").strip())
            (cur.fields if cur is not None else groups[-1].fields).append(pair)
    return [g for g in groups if g.fields or g.blocks]


def _short(value: str) -> bool:
    return len(value) <= _MAX_CONTEXT_VALUE and ", " not in value


def _record_of(block: _Block) -> _Block | None:
    """The outermost numbered block `block` sits in (itself included), or None."""
    rec, b = None, block
    while b is not None:
        if b.stem:
            rec = b
        b = b.parent
    return rec


def records(group: _Group) -> tuple[list[_Block], list[tuple[str, str]]]:
    """The group's records (outermost numbered blocks) and its context fields. A numbered block
    nested in a record (a document filed with a submission) is part of that record, not a record
    of its own: `children` lists it under the record."""
    recs, other = [], []
    for b in group.blocks:
        rec = _record_of(b)
        if rec is b:
            recs.append(b)
            b.children = []
        elif rec is None:
            other.append(b)
    for b in group.blocks:
        rec = _record_of(b)
        if rec is not None and rec is not b and b.stem and b.fields:
            rec.children.append(b)
    context = list(group.fields) + [p for b in other for p in b.fields]
    context_labels = {k for k, _ in context}
    by_stem: dict[str, list[_Block]] = {}
    for r in recs:
        by_stem.setdefault(r.stem, []).append(r)
    for same in by_stem.values():
        last = same[-1]
        # The group's own fields follow its last record from the first field the group also
        # carries elsewhere (its identifier, repeated in a summary block) to the end.
        cut = next((i for i, (k, _) in enumerate(last.fields)
                    if k in context_labels and all(k not in dict(r.fields) for r in same[:-1])), None)
        if cut is not None:
            context += last.fields[cut:]
            last.fields = last.fields[:cut]
    short: list[tuple[str, str]] = []
    labels: set[str] = set()
    for k, v in context:
        if _short(v) and k not in labels:
            labels.add(k)
            short.append((k, v))
    return recs, short


def _label_entity_type(label: str, profile: DomainProfile, mapped: dict[str, str]) -> str | None:
    """The entity type a field's value names: the profile's mapping for this genre, else a name
    label that contains one of an entity type's words ("Owner name" -> organization)."""
    key = label.strip().lower()
    if key in mapped:
        return mapped[key]
    words = set(re.findall(r"[a-z]+", key))
    if "name" not in words:  # "Reference item: No" names nothing; "Owner name: X" names X
        return None
    for et in profile.entity_types:
        if any(w in words for w in et.lower().split("_") if len(w) > 3):
            return et
    return None


class StructuredRecordExtractor:
    def __init__(self, spec: ExtractorSpec, fallback: Extractor | None = None,
                 entity_fields: dict[str, str] | None = None) -> None:
        self.spec = spec
        self._fallback = fallback
        self._mapped = {k.strip().lower(): v for k, v in (entity_fields or {}).items()}

    def extract(self, decoded: DecodedDocument, profile: DomainProfile) -> ExtractResult:
        nodes: list[Node] = []
        for group in parse_groups(decoded.text):
            recs, context = records(group)
            for rec in recs:
                own = [(k, v) for k, v in rec.fields if v]
                if not own:
                    continue
                nodes.append(self._note(decoded, profile, group, rec, own, context, len(nodes)))
        if not nodes and self._fallback is not None:
            return self._fallback.extract(decoded, profile)
        return ExtractResult(nodes=nodes, raw_dates=[])

    def _note(self, decoded, profile, group, rec, own, context, index) -> Node:
        own_labels = {k for k, _ in own}
        ctx = [(k, v) for k, v in context if k not in own_labels]
        kids = "".join(f" {c.label}: " + ". ".join(f"{k}: {v}" for k, v in c.fields) + "."
                       for c in getattr(rec, "children", []))
        ident = next((v for _, v in ctx + own
                      if re.fullmatch(r"[\w-]*\d[\w-]*", v) and re.search(r"[A-Za-z]", v)), None)
        title = " · ".join(t for t in (ident, group.title, rec.label) if t)
        body = (". ".join(f"{k}: {v}" for k, v in ctx) + (". " if ctx else "")
                + f"{rec.label}: " + ". ".join(f"{k}: {v}" for k, v in own) + "." + kids)
        refs: list[EntityRef] = []
        seen: set[tuple[str, str]] = set()
        for k, v in ctx + own:
            et = _label_entity_type(k, profile, self._mapped)
            if et is not None and et in profile.entity_types and (et, v.lower()) not in seen:
                seen.add((et, v.lower()))
                refs.append(EntityRef(surface=v, entity_type=et))
        return Node(
            node_id=f"{decoded.source.doc_id}:n{index}",
            tier=Tier.PRIMARY,
            type=self.spec.genre,
            title=title,
            body=body,
            entity_refs=refs,
            source_provenance=SourceLocus(doc_id=decoded.source.doc_id),
        )
