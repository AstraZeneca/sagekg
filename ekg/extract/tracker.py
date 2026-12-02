"""The tracker extractor: deterministic, one document -> N notes.

An XLSX tracker is many rows; each row becomes one primary prose note whose body
renders the row's cells as a sentence (the numbers stay in the prose, never a
typed payload). It uses no LLM. A column whose header names
one of the allowed entity types tags that cell's value as an entity surface
(a light header->type heuristic, not a schema). Provenance is `sheet!cell`.

A genre's `field_entity_types` maps further headers to entity types ("PART NUMBER" -> part),
for exports whose headers name no type. A mapped cell may list several names ("ACME, GLOBEX, INITECH",
"A1 + B2"): each is its own surface, and a placeholder ("Not disclosed") is none. Mapped
columns are mentioned first, in the mapping's order, so the mapping names what a row is about;
the note is titled by that first column's value. A sheet that opens with a title row (one label
over an untitled table) takes its header from the next row.
"""

from __future__ import annotations

import re

from ..core import DomainProfile, EntityRef, Node, SourceLocus, Tier
from ..decode import DecodedDocument
from .base import ExtractorSpec, ExtractResult

_ROW = re.compile(r"^\s*\|(.+)\|\s*$")
_SEP = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
#: A cell's own `|` is escaped by the decoder (`\\|`); only an unescaped one ends a cell.
_CELL_SPLIT = re.compile(r"(?<!\\)\|")
#: The header pandas gives a column whose first-row cell is empty.
_UNNAMED = re.compile(r"^Unnamed: \d+$")
#: Separators between the names a mapped cell lists (never inside parentheses: "Volnaratinib
#: (VOL-301; Volnara)" is one name).
_LIST_SEP = re.compile(r"\s*[,;]\s*|\s+\+\s+")
#: Values that name nothing.
_PLACEHOLDERS = frozenset({"", "-", "--", "n/a", "na", "none", "nan", "tbd", "tbc", "unknown",
                           "not disclosed", "undisclosed", "not applicable"})


def _cells(line: str) -> list[str]:
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    return [c.strip().replace("\\|", "|") for c in _CELL_SPLIT.split(body)]


def _named(cells: list[str]) -> int:
    return sum(1 for c in cells if c and not _UNNAMED.match(c))


def _split_list(value: str) -> list[str]:
    """A cell's parts at `_LIST_SEP`, outside parentheses."""
    parts, depth, start = [], 0, 0
    i = 0
    while i < len(value):
        ch = value[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            m = _LIST_SEP.match(value, i)
            if m and m.end() > i:
                parts.append(value[start:i])
                start = i = m.end()
                continue
        i += 1
    parts.append(value[start:])
    return parts


def _key(header: str) -> str:
    """A header as the mapping matches it: case and runs of whitespace ignored."""
    return " ".join(header.split()).lower()


def _first_named(cells: list[str]) -> str | None:
    return next((c for c in cells if c and not _UNNAMED.match(c)), None)


def _surfaces(value: str) -> list[str]:
    """The names a mapped cell lists, placeholders dropped, in order, each once."""
    out: list[str] = []
    for part in _split_list(value):
        part = part.strip()
        if part.lower() not in _PLACEHOLDERS and part not in out:
            out.append(part)
    return out


def _header_entity_type(header: str, entity_types: tuple[str, ...]) -> str | None:
    h = header.strip().lower().replace(" ", "_")
    for et in entity_types:
        if h == et or h.rstrip("s") == et or h == et + "s":
            return et
    return None


class TrackerExtractor:
    def __init__(self, spec: ExtractorSpec, entity_fields: dict[str, str] | None = None) -> None:
        self.spec = spec
        self._mapped = {_key(k): v for k, v in (entity_fields or {}).items()}
        self._rank = {k: i for i, k in enumerate(self._mapped)}

    def extract(self, decoded: DecodedDocument, profile: DomainProfile) -> ExtractResult:
        nodes: list[Node] = []
        counter = 0
        for unit in decoded.units:
            lines = [ln for ln in unit.text.splitlines() if _ROW.match(ln)]
            # First pipe row is the header; the separator row is skipped.
            header: list[str] | None = None
            data_rownum = 0
            for ln in lines:
                if _SEP.match(ln):
                    continue
                cells = _cells(ln)
                if header is None:
                    header = cells
                    continue
                # A sheet that opens with a title over an untitled table (one label, the rest
                # `Unnamed: N`): its header is the first non-empty row below, if that row names more
                # columns. Only for a genre that maps columns; other sheets keep the first row as header.
                if self._mapped and data_rownum == 0 and _named(header) <= 1 \
                        and all(_UNNAMED.match(h) for h in header if h and h != _first_named(header)):
                    if not any(cells):
                        continue                        # a blank row under the title
                    if _named(cells) >= 2 and _named(cells) > _named(header):
                        header = cells
                        continue
                data_rownum += 1
                node = self._row_to_node(
                    header, cells, unit.name, data_rownum, counter, decoded, profile
                )
                if node is not None:
                    nodes.append(node)
                    counter += 1
        # No LLM date candidates; tracker docs date via the deterministic tier
        # (metadata/content regex).
        return ExtractResult(nodes=nodes, raw_dates=[])

    def _row_to_node(
        self, header, cells, sheet, rownum, index, decoded, profile
    ) -> Node | None:
        pairs = [(h, c) for h, c in zip(header, cells) if h and c]
        if not pairs:
            return None
        body = ". ".join(f"{h}: {c}" for h, c in pairs) + "."
        refs: list[EntityRef] = []
        title = cells[0] if cells and cells[0] else f"row {rownum}"
        if not self._mapped:
            # No mapping: a header that names an entity type tags its cell.
            for h, c in pairs:
                et = _header_entity_type(h, self.spec.entity_types)
                if et is not None:
                    refs.append(EntityRef(surface=c, entity_type=profile.validate_entity_type(et)))
        else:
            # Mapped columns come first, in the mapping's order, so the mapping says what a row is
            # about (its first mention, which claims group the note under); other tagged columns
            # follow in sheet order. The note is titled by the first mapped value that names one.
            tagged: list[tuple[int, int, str, str, str]] = []  # (rank, column, cell, surface, type)
            for col, (h, c) in enumerate(pairs):
                if _UNNAMED.match(h):
                    continue
                key = _key(h)
                mapped = self._mapped.get(key)
                et = mapped or _header_entity_type(h, self.spec.entity_types)
                if et is None:
                    continue
                et = profile.validate_entity_type(et)
                rank = self._rank[key] if mapped else len(self._rank)
                for surface in (_surfaces(c) if mapped else [c]):
                    tagged.append((rank, col, c, surface, et))
            tagged.sort(key=lambda t: (t[0], t[1]))
            seen: set[tuple[str, str]] = set()
            for _rank, _col, _cell, surface, et in tagged:
                if (surface, et) not in seen:
                    seen.add((surface, et))
                    refs.append(EntityRef(surface=surface, entity_type=et))
            first_mapped = next((t for t in tagged if t[0] < len(self._rank)), None)
            if first_mapped is not None:       # the cell of the first mapped column naming one
                title = first_mapped[2]
        return Node(
            node_id=f"{decoded.source.doc_id}:n{index}",
            tier=Tier.PRIMARY,
            type=self.spec.genre,
            title=title,
            body=body,
            entity_refs=refs,
            source_provenance=SourceLocus(doc_id=decoded.source.doc_id, sheet=sheet, cell=f"R{rownum}"),
        )
