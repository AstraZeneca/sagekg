"""One note per Gantt bar, by rule: the timeline tables the PPTX decoder reads, as primary notes.

The decoder reads a landscape slide's Gantt bars into a table under `### Timeline: <title>`
(`decoders/pptx/timeline.py`, `render_timeline`), one row per bar. The model's notes on a slide
may keep a bar's start or end for only some rows, or skip the slide, so when the profile asks
(`timeline_row_notes`) each row also becomes a note of its own, with no model call: the row's
label, the bar's span and phase, its milestones, N and notes, the timeline's title and the axis
caveat. A row the decoder marks as misread (`timeline_text.MISREAD_ROW`) is skipped.

A row note names what the document's names (`ExtractResult.names`) and the model's notes on the
same slide name, where the row holds that name; `resolve` links them like any other mention. Its
subject (the claims stage shards on it) is a name in the row's label, the one the slide's notes
most often lead with; a row whose label holds no name gets no mentions, so no other name stands
in as its subject.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from ..core import EntityRef, Node, SourceLocus, Tier, normalize_surface
from ..decode import DecodedDocument
from ..decoders.pptx import timeline_text

_SLIDE = re.compile(r"^<!-- pptx-slide: (\d+)")
_TITLE = timeline_text.HEADING
_HEADER = timeline_text.TABLE_HEADER
_INTRO = timeline_text.INTRO.rstrip(".")
_AXIS = re.compile(r"the (\d{4}) to (\d{4}) year axis")
_AS_OF = re.compile(r"Data as of (.+?)\.(?:\s|$)")
_CONTINUES = re.compile(re.escape(timeline_text.CONTINUES) + r" (\d+)")
#: A cell's own `|`, as `render_timeline` escapes it.
_CELL_SPLIT = re.compile(r"(?<!\\)\|")
_ARROW = " (arrow)"


@dataclass
class _Timeline:
    slide: int
    title: str
    axis: tuple[str, str] | None = None
    as_of: str | None = None
    continues_from: int | None = None


@dataclass
class TimelineRow:
    timeline: _Timeline
    label: str
    start: str
    end: str
    phase: str
    markers: str
    n: str
    notes: str
    confidence: str


def _cells(line: str) -> list[str]:
    inner = line.strip()
    inner = inner[1:] if inner.startswith("|") else inner
    inner = inner[:-1] if inner.endswith("|") and not inner.endswith("\\|") else inner
    return [c.strip().replace("\\|", "|") for c in _CELL_SPLIT.split(inner)]


def timeline_rows(text: str) -> list[TimelineRow]:
    """Every Gantt row of a decoded deck, in reading order."""
    rows: list[TimelineRow] = []
    slide: int | None = None
    tl: _Timeline | None = None
    in_table = False
    for line in text.split("\n"):  # not splitlines(): a cell can hold a U+2028 line separator
        if m := _SLIDE.match(line):
            slide, tl, in_table = int(m.group(1)), None, False
        elif slide is not None and (line == _TITLE or line.startswith(_TITLE + ": ")):
            title = line.removeprefix(_TITLE).removeprefix(": ").strip().replace("\\|", "|")
            tl = _Timeline(slide=slide, title=title)
            in_table = False
        elif tl is None:
            continue
        elif line.startswith(_INTRO):
            if m := _AXIS.search(line):
                tl.axis = (m.group(1), m.group(2))
            if m := _AS_OF.search(line):
                tl.as_of = m.group(1)
            if m := _CONTINUES.search(line):
                tl.continues_from = int(m.group(1))
        elif line.strip() == _HEADER:
            in_table = True
        elif in_table and line.startswith("| --- "):
            continue
        elif in_table and line.startswith("|"):
            cells = _cells(line)
            if len(cells) == 8 and cells[0]:
                rows.append(TimelineRow(tl, *cells))
        elif in_table and line.strip():
            tl, in_table = None, False  # the table ended
    return rows


def _bar_end(value: str, side: str) -> str:
    if value.endswith(_ARROW):
        month = value.removesuffix(_ARROW).strip()
        return f"{month} or {'earlier' if side == 'start' else 'later'} (the bar runs off the axis)"
    return value


#: Punctuation that sits against a word in a cell ("Halvex;", "(corvatinib") and is not part of it.
_EDGE = ".,;:!?'\"()[]{}|"


def _tokens(text: str) -> list[str]:
    """`text` (normalized) as words, each without the punctuation against it."""
    return [t for t in (w.strip(_EDGE) for w in text.split()) if t]


def _spans(hay: list[str], nee: list[str]) -> list[tuple[int, int]]:
    """Every `(start, end)` token span where `nee` occurs in `hay`."""
    if not nee:
        return []
    k = len(nee)
    return [(i, i + k) for i in range(len(hay) - k + 1) if hay[i:i + k] == nee]


def _row_refs(row: TimelineRow, notes: list[Node], names: list = ()) -> list[EntityRef]:
    """The names (`names`, then the notes' mentions) the row's label or notes hold, the subject
    first; none when the label holds none."""
    label = _tokens(normalize_surface(row.label))
    text = label + _tokens(normalize_surface(row.notes))
    found: dict[tuple[str, str], tuple[list[tuple[int, int]], EntityRef]] = {}
    candidates = [(n.surface, n.entity_type) for n in names]
    candidates += [(r.surface, r.entity_type) for note in notes for r in note.entity_refs]
    for raw, entity_type in candidates:
        surface = normalize_surface(raw)
        key = (surface, entity_type)
        if key in found:
            continue
        if spans := _spans(text, _tokens(surface)):
            found[key] = (spans, EntityRef(surface=raw, entity_type=entity_type))
    # A name inside a longer one the row also holds ("XR" in "Gizmo XR") is not a mention of its
    # own, unless the row also holds it apart from every longer name.
    longer = {k: [sp for o, (sps, _) in found.items() if o[0] != k[0] for sp in sps]
              for k in found}
    kept = [k for k, (spans, _) in found.items()
            if any(not any(a <= i and j <= b and (a, b) != (i, j) for a, b in longer[k])
                   for i, j in spans)]
    names = {s for s, _ in kept}
    led = Counter(normalize_surface(n.entity_refs[0].surface) for n in notes
                  if n.entity_refs and any(normalize_surface(r.surface) in names for r in n.entity_refs))
    in_label = len(label)
    if not any(found[k][0][0][0] < in_label for k in kept):
        return []           # no name in the label: a notes-cell name is not the bar's subject
    kept.sort(key=lambda k: (found[k][0][0][0] >= in_label, -led[k[0]], found[k][0][0][0]))
    return [found[k][1] for k in kept]


def _sentence(text: str) -> str:
    """`text` ending in one full stop, though the cell may already end in one."""
    return text.rstrip().rstrip(".") + "."


def _body(row: TimelineRow, title: str) -> tuple[str, str]:
    tl = row.timeline
    start, end = _bar_end(row.start, "start"), _bar_end(row.end, "end")
    span = f"from {start} to {end}" if start and end else "with no bar dates read"
    where = f"slide {tl.slide}" + (f", continuing the timeline from slide {tl.continues_from}"
                                   if tl.continues_from else "")
    as_of = f", data as of {tl.as_of}" if tl.as_of else ""
    parts = [_sentence(f"Timeline '{title}' ({where}{as_of}): {row.label}"),
             f"Bar: {row.phase or 'phase not shown'}, {span}."]
    if row.markers:
        parts.append(_sentence(f"Milestones on the bar: {row.markers}"))
    if row.n:
        parts.append(_sentence(f"N: {row.n}"))
    if row.notes:
        parts.append(_sentence(f"Notes: {row.notes}"))
    if tl.axis and (start or end):
        parts.append(f"Start and end are read from where the bar sits on the {tl.axis[0]} to "
                     f"{tl.axis[1]} axis; the slide does not print them.")
    if row.confidence:
        parts.append(f"Decoder confidence: {row.confidence}.")
    return " ".join(parts), span


def _misread(row: TimelineRow) -> bool:
    return row.confidence.startswith("low") and any(r in row.confidence for r in timeline_text.MISREAD_ROW)


def timeline_notes(decoded: DecodedDocument, model_notes: list[Node], note_type: str,
                   names: list = ()) -> list[Node]:
    """One primary note per Gantt row of `decoded` the decoder did not mark misread, ids
    `<doc_id>:g<slide>_<k>`; none for a document the decoder found no timeline in. `names` are
    the document's names (`ExtractResult.names`)."""
    rows = [r for r in timeline_rows(decoded.text) if not _misread(r)]
    if not rows:
        return []
    doc_id = decoded.source.doc_id
    by_slide: dict[int, list[Node]] = {}
    for n in model_notes:
        if n.source_provenance is not None and n.source_provenance.slide is not None:
            by_slide.setdefault(n.source_provenance.slide, []).append(n)
    units = {u.index: u for u in decoded.units if u.kind == "slide"}
    per_slide: Counter = Counter()
    notes = []
    for row in rows:
        slide = row.timeline.slide
        k = per_slide[slide]
        per_slide[slide] += 1
        title = row.timeline.title or "untitled"
        body, span = _body(row, title)
        # A note that cites no slide was put on its window's first one, so a slide no note cites
        # is matched against the whole deck's notes.
        on_slide = [n for n in names if getattr(n, "slide", None) in (slide, None)]
        refs = _row_refs(row, by_slide.get(slide) or model_notes, on_slide)
        unit = units.get(slide)
        notes.append(Node(
            node_id=f"{doc_id}:g{slide}_{k}",
            tier=Tier.PRIMARY,
            type=note_type,
            title=f"{row.label}: {row.phase or 'bar'} {span} (timeline '{title}', slide {slide})",
            keywords=["timeline", "gantt", *([row.timeline.title] if row.timeline.title else [])],
            body=body,
            entity_refs=refs,
            source_provenance=unit.locus(doc_id) if unit else SourceLocus(doc_id=doc_id, slide=slide),
        ))
    return notes
