"""Read a Gantt (landscape timeline) slide from its shapes into a markdown table.

Gantt slides draw timelines as bars against a year axis, made of plain shapes (no
table, no chart). The text pass keeps the words and loses the bars. This module reads the
geometry back: it fits the year axis, finds the bars, groups them into rows by vertical band, and
maps each bar's left and right edge to a `YYYY-MM` month. No OCR, no model, no rendering.

Axis rules:
  * a year starts at the left edge of its year cell when the slide draws one, not at the label's
    centre;
  * an edge on a month line reads as that month; End is the last month a bar covers, not the
    month after it;
  * zero-height lines, white label boxes, overlays inside a bar and readout ticks are not bars; a
    short bar counts when it is drawn like the long ones;
  * each text box belongs to exactly one row, the one whose vertical band holds it;
  * low-confidence rows are kept and say why;
  * each bar carries its phase style (solid or hashed) and whether its ends are drawn as arrow
    points;
  * each row carries the markers the slide's legend names, whether the legend sits above or below
    the plot.
"""

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from statistics import median

from pptx.enum.dml import MSO_FILL
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.oxml.ns import qn

from . import timeline_text

EMU_PER_INCH = 914400

_YEAR_RE = re.compile(r"^(19|20)\d{2}$")
_NSIZE_RE = re.compile(r"\bN\s*=\s*[\d,]+", re.I)
_N_BOX_RE = re.compile(r"^\s*N\s*=", re.I)
_GENERATED_RE = re.compile(r"(?:Generated|Updated)\s+([A-Za-z]{3,9})\.?\s+\d{1,2},?\s+(\d{4})", re.I)
_NON_TITLE_RE = re.compile(r"^\s*(legend|generated|updated|source|footnote|note)\b", re.I)
# A date printed next to a marker: "Mar '30", "Apr’31", "1H30", "2Q31".
_DATE_TEXT_RE = re.compile(r"^(?:[A-Za-z]{3,9}\.?|[1-4]Q|[12]H)\s*['’‘`]?\s*\d{2}(?:\d{2})?$")
# "Phase A, Phase B: Hashed" or "Hashed = Phase A, Phase B"
_STYLE_LEGEND_RE = re.compile(r"^(?:(?P<p1>.+?)\s*:\s*(?P<s1>hashed|solid)|(?P<s2>hashed|solid)\s*=\s*(?P<p2>.+?))\s*$",
                              re.I)
_LEGEND_CAPTION_RE = re.compile(r"^\s*(?:legend|key)\s*:?\s*$", re.I)
# A footnote line: "* Source: ...", "Note: ...". A bare "*" box is a glyph, which a legend may name.
_FOOTNOTE_RE = re.compile(r"^\s*(?:[*†‡]\s*\S|sources?\b|notes?\b|footnotes?\b)", re.I)
_FOOTNOTE_GLYPHS = {"*", "†", "‡"}
_PAGE_COUNT_RE = timeline_text.PAGE_COUNT_RE
_PLAUSIBLE_YEARS = (2005, 2040)
_ONGOING_MARGIN_YEARS = 2  # a bar ending > last_year + this is "ongoing", not a real date
_LABEL_MIN_CHARS = 3
_HATCH_MIN_STROKES = 3  # a hashed bar is drawn as many open strokes; a solid bar is one closed path
# A bar edge drawn on a month line can sit a hair to either side of it (EMU rounding). This fraction
# of a month absorbs that, so the edge reads as the month it starts, not the one before.
_MONTH_TOLERANCE = 0.05
_MIN_BAR_MONTHS = 0.9  # narrower than this (most of a month) is a tick marker, not a bar
_BAR_HEIGHT_SHARE = 0.75  # a bar is at least this share of the slide's usual bar height


@dataclass
class TimelineBar:
    """One Gantt bar. `start`/`end` are `YYYY-MM` months read from the bar's edges."""

    x0: float  # left edge, inches
    x1: float  # right edge, inches
    top: float
    bottom: float
    start: str
    end: str | None  # None when `ongoing`
    ongoing: bool  # the bar ends more than _ONGOING_MARGIN_YEARS past the last labelled year
    left_arrow: bool  # this end is drawn as a point, not a square edge
    right_arrow: bool
    style: str  # "hashed" | "solid" | ""
    text: str = ""


@dataclass
class TimelineRow:
    label: str
    bars: list[TimelineBar]
    n_size: str = ""
    markers: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    confidence: str = "low"  # "high" | "low"
    reasons: list[str] = field(default_factory=list)  # why the row is "low"


@dataclass
class Axis:
    """How x (inches) maps to years: year = intercept + slope * x."""

    kind: str  # "year-cells" | "year-labels" | "endcaps"
    years: list[int]
    slope: float
    intercept: float
    bottom: float  # the plot starts below this y
    top: float  # the axis band's top; the legend sits above it

    def x_at(self, year: float) -> float:
        return (year - self.intercept) / self.slope

    def _months(self, x: float) -> float:
        """Months since year 0 at x. Each year is twelve equal widths, as a year axis draws it, not
        calendar days, so the same geometry gives the same month in a leap year."""
        return (self.intercept + self.slope * x) * 12

    @staticmethod
    def _ym(months: int) -> str:
        return f"{months // 12:04d}-{months % 12 + 1:02d}"

    def month(self, x: float) -> str:
        """The `YYYY-MM` month that contains the point x (a marker's centre)."""
        return self._ym(math.floor(self._months(x)))

    def first_month(self, x: float) -> str:
        """The `YYYY-MM` month that starts at or contains x: a bar's left edge on a month line."""
        return self._ym(math.floor(self._months(x) + _MONTH_TOLERANCE))

    def last_month(self, x: float) -> str:
        """The `YYYY-MM` month that ends at or contains x: a bar's right edge on the line between
        June and July means the bar runs through June."""
        return self._ym(math.ceil(self._months(x) - _MONTH_TOLERANCE) - 1)

    @property
    def month_width(self) -> float:
        """One month, in inches."""
        return 1 / (12 * self.slope)


@dataclass
class TimelineSlide:
    title: str
    data_as_of: str  # "YYYY-MM" or ""
    axis: Axis
    rows: list[TimelineRow]
    style_legend: dict[str, str]  # "hashed"/"solid" -> the phases the slide's legend gives them


@dataclass
class _Shp:
    sh: object
    x: float
    y: float
    w: float
    h: float
    txt: str

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def cx(self) -> float:
        return self.x + self.w / 2


# ---------------------------------------------------------------- shape geometry


def _grp_xfrm(grp):
    xfrm = grp._element.find(qn("p:grpSpPr"))
    xfrm = xfrm.find(qn("a:xfrm")) if xfrm is not None else None
    if xfrm is None:
        return None
    parts = [xfrm.find(qn(t)) for t in ("a:off", "a:ext", "a:chOff", "a:chExt")]
    if any(p is None for p in parts):
        return None
    off, ext, cho, che = parts
    return (int(off.get("x")), int(off.get("y")), int(ext.get("cx")), int(ext.get("cy")),
            int(cho.get("x")), int(cho.get("y")), int(che.get("cx")), int(che.get("cy")))


def _leaves(shape, ax=0.0, ay=0.0, sx=1.0, sy=1.0, acc=None):
    """Flatten groups to leaf shapes with absolute EMU geometry, honouring group scaling.

    (ax, ay, sx, sy) map a coordinate in the current space to absolute EMU: abs = a + s * local."""
    if acc is None:
        acc = []
    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        t = _grp_xfrm(shape)
        if t is None:
            gl, gt = ax + sx * (shape.left or 0), ay + sy * (shape.top or 0)
            for ch in shape.shapes:
                _leaves(ch, gl, gt, sx, sy, acc)
            return acc
        ox, oy, ecx, ecy, chx, chy, chcx, chcy = t
        nsx = sx * (ecx / chcx if chcx else 1.0)
        nsy = sy * (ecy / chcy if chcy else 1.0)
        for ch in shape.shapes:
            _leaves(ch, ax + sx * ox - nsx * chx, ay + sy * oy - nsy * chy, nsx, nsy, acc)
    else:
        acc.append((shape, ax + sx * (shape.left or 0), ay + sy * (shape.top or 0), sx, sy))
    return acc


def _shapes(slide) -> list[_Shp]:
    out: list[_Shp] = []
    for sh in slide.shapes:
        for s, left, top, sx, sy in _leaves(sh):
            txt = s.text_frame.text.strip() if s.has_text_frame else ""
            out.append(_Shp(s, left / EMU_PER_INCH, top / EMU_PER_INCH, (s.width or 0) * sx / EMU_PER_INCH,
                            (s.height or 0) * sy / EMU_PER_INCH, txt))
    return out


def _fill(s: _Shp):
    """The shape's fill type, or None for shape kinds with no fill (pictures, connectors, frames)."""
    try:
        return s.sh.fill.type
    except AttributeError:
        return None


def _fill_rgb(s: _Shp) -> str | None:
    clr = s.sh._element.find(f"{qn('p:spPr')}/{qn('a:solidFill')}/{qn('a:srgbClr')}")
    return clr.get("val").upper() if clr is not None else None


def _geometry(s: _Shp) -> str:
    sp = s.sh._element.find(qn("p:spPr"))
    prst = sp.find(qn("a:prstGeom")) if sp is not None else None
    return prst.get("prst") if prst is not None else "custom"


def _marker_key(s: _Shp) -> tuple[str, str] | None:
    """(geometry, fill colour) of a small marker shape, or None without an explicit RGB fill.

    The geometry is part of the key: a red cross and a red triangle are different markers."""
    rgb = _fill_rgb(s)
    return None if rgb is None else (_geometry(s), rgb)


def _paths(s: _Shp) -> list:
    return s.sh._element.findall(f"{qn('p:spPr')}/{qn('a:custGeom')}/{qn('a:pathLst')}/{qn('a:path')}")


def _is_hatch(s: _Shp) -> bool:
    """A hashed bar: drawn as many open strokes (moveTo/lnTo pairs, never closed), or a pattern fill."""
    if _fill(s) == MSO_FILL.PATTERNED:
        return True
    paths = _paths(s)
    moves = sum(len(p.findall(qn("a:moveTo"))) for p in paths)
    closed = any(p.find(qn("a:close")) is not None for p in paths)
    return moves >= _HATCH_MIN_STROKES and not closed


def _tips(s: _Shp) -> tuple[bool, bool]:
    """(left, right): is that end of a closed bar outline drawn as a point (an arrow)?

    An end is a point when every vertex at that extreme x lies strictly between the top and the
    bottom edge. The legends do not say what an arrow means, so it is reported, not interpreted."""
    paths = _paths(s)
    if len(paths) != 1 or paths[0].find(qn("a:close")) is None:
        return False, False
    h = int(paths[0].get("h") or 0)
    try:
        pts = [(int(p.get("x")), int(p.get("y"))) for p in paths[0].iter(qn("a:pt"))]
    except ValueError:  # a point given by a guide name ("w", "hd2"), not a number: ends unknown
        return False, False
    if not pts or h <= 0:
        return False, False
    lo, hi = min(x for x, _ in pts), max(x for x, _ in pts)

    def pointed(edge: int) -> bool:
        return all(0 < y < h for x, y in pts if x == edge)

    return pointed(lo), pointed(hi)


def _ph_type(s: _Shp) -> str | None:
    if s.sh.is_placeholder:
        return str(s.sh.placeholder_format.type).split(".")[-1].split(" ")[0]
    return None


# ---------------------------------------------------------------- axis


def _linfit(pts: list[tuple[float, int]]) -> tuple[float, float] | None:
    """Least-squares (slope, intercept) of year against x, or None for a degenerate axis."""
    n = len(pts)
    sx = sum(x for x, _ in pts)
    sy = sum(y for _, y in pts)
    sxx = sum(x * x for x, _ in pts)
    sxy = sum(x * y for x, y in pts)
    denom = n * sxx - sx * sx
    if denom == 0:
        return None
    slope = (n * sxy - sx * sy) / denom
    return slope, (sy - slope * sx) / n


def _year_cell(label: _Shp, shps: list[_Shp], width: float) -> _Shp | None:
    """The filled cell one year wide that holds this year label, if the slide draws one.

    The cell is a shape of its own behind the label, or the label itself when the label box is
    filled and one year wide."""
    for s in shps:
        if (s.txt in ("", label.txt) and 0.8 * width <= s.w <= 1.2 * width and s.h > 0.05
                and _fill(s) in (MSO_FILL.SOLID, MSO_FILL.PATTERNED)
                and s.y < label.y + label.h and label.y < s.y + s.h
                and s.x - 0.05 <= label.cx <= s.x + s.w + 0.05):
            return s
    return None


def _detect_axis(shps: list[_Shp]) -> Axis | None:
    caps = [s for s in shps if "EndCaps" in s.sh.name and _YEAR_RE.match(s.txt)]
    if len(caps) >= 2:
        pts = sorted((s.cx, int(s.txt)) for s in caps)
        fit = _linfit(pts)
        if fit and fit[0] > 0:
            return Axis("endcaps", [y for _, y in pts], fit[0], fit[1],
                        max(s.y + s.h for s in caps), min(s.y for s in caps))
    years = [s for s in shps if _YEAR_RE.match(s.txt)]
    if len(years) < 4:
        return None
    band = Counter(round(s.y, 1) for s in years).most_common(1)[0][0]
    labels: dict[float, _Shp] = {}
    for s in sorted((s for s in years if abs(s.y - band) < 0.3), key=lambda s: s.cx):
        labels.setdefault(round(s.cx, 2), s)
    if len(labels) < 4:
        return None
    fit = _linfit([(s.cx, int(s.txt)) for s in labels.values()])
    if not fit or fit[0] <= 0:
        return None
    kind, pts, band_shapes = "year-labels", [(s.cx, int(s.txt)) for s in labels.values()], list(labels.values())
    cells = [_year_cell(s, shps, 1 / fit[0]) for s in labels.values()]
    if all(cells):
        # The year starts at its cell's left edge, wherever the label sits inside the cell.
        refit = _linfit([(c.x, int(s.txt)) for c, s in zip(cells, labels.values())])
        if refit and refit[0] > 0:
            kind, fit, band_shapes = "year-cells", refit, band_shapes + cells
            pts = [(c.x, int(s.txt)) for c, s in zip(cells, labels.values())]
    return Axis(kind, [y for _, y in pts], fit[0], fit[1],
                max(s.y + s.h for s in band_shapes), min(s.y for s in band_shapes))


# ---------------------------------------------------------------- bars and rows


def _look(s: _Shp) -> tuple[str, str] | None:
    """How a bar is drawn: (geometry, RGB fill or "pattern"), or None for no fill or a white one."""
    paint = "pattern" if _fill(s) == MSO_FILL.PATTERNED else _fill_rgb(s)
    return None if paint in (None, "FFFFFF") else (_geometry(s), paint)


_WIDE_INCHES = 0.25
_WIDE_MONTHS = 3


def _wide(axis: Axis) -> float:
    """The fallback width (inches) for a bar without doubt on an axis so compressed that no shape
    reaches a quarter inch: three months."""
    return min(_WIDE_INCHES, _WIDE_MONTHS * axis.month_width)


def _bar_shapes(shps: list[_Shp], axis: Axis, marker_names: dict[tuple[str, str], str]) -> list[_Shp]:
    """The shapes that are bars, among `shps` (the plot's shapes, without the legend)."""
    left, right = axis.x_at(axis.years[0]), axis.x_at(axis.years[-1] + 1)
    found = []
    for s in shps:
        if s.y < axis.bottom:
            continue
        # 0.05 in is the floor: an axis or gridline is a zero-height freeform, never a bar.
        if not (s.w >= _MIN_BAR_MONTHS * axis.month_width and 0.05 <= s.h <= 0.45):
            continue
        if not (left - 0.6 <= s.x <= right):
            continue
        # A "N=..." caption box beside a bar is not a bar: only filled shapes and textless freeforms are.
        # A white box with text is a label's background, not a bar.
        if s.txt and _fill_rgb(s) == "FFFFFF":
            continue
        if _fill(s) in (MSO_FILL.SOLID, MSO_FILL.PATTERNED) or (
                s.sh.shape_type == MSO_SHAPE_TYPE.FREEFORM and not s.txt):
            found.append(s)
    # An overlay drawn inside a taller bar (the white box behind on-bar text) is not a bar of its own.
    found = [a for a in found if not any(
        b.h > a.h + 0.02 and b.x - 0.02 <= a.x and a.x + a.w <= b.x + b.w + 0.02
        and b.y - 0.02 <= a.y and a.y + a.h <= b.y + b.h + 0.02 for b in found)]
    # Shapes a quarter inch wide are bars without doubt (on a compressed axis where none is, shapes
    # three months wide), and a slide needs one to be a timeline. A narrower shape (but at least
    # _MIN_BAR_MONTHS wide, so never a tick) is a short bar only when it looks like the long ones: as
    # tall, and the same shape and colour as one of them. A small square marker is not as tall; a
    # readout tick is narrower than a month. A shape the legend names as a marker is a marker when it
    # sits in a row that has a long bar, and a bar when it is its row's only bar.
    floor = _WIDE_INCHES
    wide = [s for s in found if s.w >= floor]
    if not wide:
        floor = _wide(axis)
        wide = [s for s in found if s.w >= floor]
    if not wide:
        return []
    usual = median(s.h for s in wide)
    looks = {_look(s) for s in wide} - {None}

    def beside_a_long_bar(s: _Shp) -> bool:
        return any(b.y <= s.cy <= b.y + b.h for b in wide)

    return [s for s in found if s.w >= floor or (
        s.h >= _BAR_HEIGHT_SHARE * usual and _look(s) in looks
        and not (_marker_key(s) in marker_names and beside_a_long_bar(s)))]


def _bars(bar_shapes: list[_Shp], axis: Axis) -> list[TimelineBar]:
    """One bar per drawn box: a hashed bar is a hatch shape plus an outline with the same box."""
    groups: dict[tuple, list[_Shp]] = defaultdict(list)
    for s in bar_shapes:
        groups[(round(s.y / 0.05), round(s.x / 0.05), round((s.x + s.w) / 0.05))].append(s)
    last_year = axis.years[-1]
    bars = []
    for grp in groups.values():
        x0, x1 = min(s.x for s in grp), max(s.x + s.w for s in grp)
        tips = [_tips(s) for s in grp]
        left_tip, right_tip = any(t[0] for t in tips), any(t[1] for t in tips)
        if any(_is_hatch(s) for s in grp):
            style = "hashed"
        elif any(_fill(s) == MSO_FILL.SOLID for s in grp):
            style = "solid"
        else:
            style = ""
        end = axis.last_month(x1)
        ongoing = int(end[:-3]) > last_year + _ONGOING_MARGIN_YEARS
        bars.append(TimelineBar(
            x0=round(x0, 3), x1=round(x1, 3), top=min(s.y for s in grp), bottom=max(s.y + s.h for s in grp),
            start=axis.first_month(x0), end=None if ongoing else end, ongoing=ongoing, left_arrow=left_tip,
            right_arrow=right_tip, style=style, text=" ".join(s.txt for s in grp if s.txt)))
    return sorted(bars, key=lambda b: (b.top, b.x0))


def _row_bands(bars: list[TimelineBar]) -> list[list[TimelineBar]]:
    """Group bars into rows: a bar joins the open row when its centre lies inside the row's band."""
    rows: list[list[TimelineBar]] = []
    for b in sorted(bars, key=lambda b: ((b.top + b.bottom) / 2, b.x0)):
        c = (b.top + b.bottom) / 2
        if rows and min(r.top for r in rows[-1]) <= c <= max(r.bottom for r in rows[-1]):
            rows[-1].append(b)
        else:
            rows.append([b])
    return [sorted(r, key=lambda b: b.x0) for r in rows]


def _territories(bands: list[list[TimelineBar]]) -> list[tuple[float, float]]:
    """The vertical span each row owns: from halfway to the row above to halfway to the row below.

    Every point of the plot belongs to at most one row, so a text box is never shared by two."""
    spans = [(min(b.top for b in r), max(b.bottom for b in r)) for r in bands]
    gaps = [spans[i + 1][0] - spans[i][1] for i in range(len(spans) - 1)]
    edge = max(median(gaps), 0.0) / 2 if gaps else median(b - t for t, b in spans)
    out = []
    for i, (top, bottom) in enumerate(spans):
        upper = (spans[i - 1][1] + top) / 2 if i else top - edge
        lower = (bottom + spans[i + 1][0]) / 2 if i + 1 < len(spans) else bottom + edge
        out.append((upper, lower))
    return out


# ---------------------------------------------------------------- legend


def _style_key(text: str) -> tuple[str, str] | None:
    """("hashed" | "solid", the phases it marks) when `text` is a style key line, else None."""
    m = _STYLE_LEGEND_RE.match(" ".join(text.split()))
    return ((m["s1"] or m["s2"]).lower(), (m["p1"] or m["p2"]).strip(" ,;")) if m else None


def _style_keys(texts: list[_Shp]) -> list[tuple[str, str, list[_Shp]]]:
    """The style key lines among `texts`, with the boxes each is read from. A key may be one box
    ("Hashed = Phase A", line breaks allowed) or two: the style word and its phases in the next box to
    the right on the same line, or directly below."""
    out = []
    for t in texts:
        if (key := _style_key(t.txt)) is not None:
            out.append((*key, [t]))
            continue
        nexts = [n for n in texts if n is not t and (
            (abs(n.cy - t.cy) <= 0.12 and t.x + t.w - 0.1 <= n.x <= t.x + t.w + 0.4)
            or (0 <= n.y - (t.y + t.h) <= 0.3 and n.x < t.x + t.w and t.x < n.x + n.w))]
        for n in sorted(nexts, key=lambda n: (n.y, n.x)):
            if (key := _style_key(f"{t.txt} {n.txt}")) is not None:
                out.append((*key, [t, n]))
                break
    return out


def _touches(text: _Shp, swatch: _Shp) -> bool:
    """Is `text` a legend label for `swatch`: on its line, starting just after its right edge?"""
    return abs(text.cy - swatch.cy) <= 0.12 and swatch.x + swatch.w - 0.1 <= text.x <= swatch.x + swatch.w + 0.4


def _legend_layout(shps: list[_Shp], axis: Axis) -> tuple[float | None, list[_Shp]]:
    """Where the legends below the axis are: (the top of a legend below the plot or None, the shapes
    of a key drawn beside the rows).

    A "Legend" or "Key" caption or a style key line anchors a legend. It is the legend below the plot
    when no labelled row lies under it and it, or one of its swatches, sits inside the plot's
    x range; everything from there down is legend. Any other anchor is a key beside the rows: its
    caption, style lines, swatches and their labels are legend, not row text."""
    left, right = axis.x_at(axis.years[0]), axis.x_at(axis.years[-1] + 1)
    texts = [s for s in shps if s.txt and s.y >= axis.bottom]
    styles = _style_keys(texts)
    style_ids = {id(b) for *_, boxes in styles for b in boxes}
    anchors = [t for t in texts if _LEGEND_CAPTION_RE.match(t.txt)] + [boxes[0] for *_, boxes in styles]
    if not anchors:
        return None, []
    swatches = [s for s in shps if not s.txt and s.y >= axis.bottom
                and _fill(s) in (MSO_FILL.SOLID, MSO_FILL.PATTERNED)
                and any(_touches(t, s) for t in texts)]
    # A text that is a swatch's label ("[swatch] Ph3") is a legend label, never a row's label.
    swatch_labels = {id(t) for t in texts for sw in swatches if _touches(t, sw)}
    labels = [t for t in texts if id(t) not in style_ids | swatch_labels and not _LEGEND_CAPTION_RE.match(t.txt)
              and _is_trial_label(t.txt)]
    bars = _bar_shapes(shps, axis, {})

    def labelled(b: _Shp) -> bool:
        """A row's bar: a row label left of it on its line, or printed on it."""
        if b.txt and id(b) not in style_ids and _is_trial_label(b.txt):
            return True
        return any(t.x + t.w <= b.x + 0.15 and t.y < b.y + b.h and b.y < t.y + t.h for t in labels)

    for a in sorted(anchors, key=lambda a: a.y):
        top = a.y - 0.15
        xs = [a.x] + [sw.x for sw in swatches if sw.y >= top]
        if any(left - 0.05 <= x <= right for x in xs) and not any(b.y >= top and labelled(b) for b in bars):
            return top, []
    keys = [s for s in texts if _LEGEND_CAPTION_RE.match(s.txt) or id(s) in style_ids]
    near = [sw for sw in swatches if any(_touches(k, sw) for k in keys)]
    near_labels = [t for t in texts for sw in near if _touches(t, sw)]
    return None, list({id(s): s for s in keys + near + near_labels}.values())


def _legend(shps: list[_Shp]) -> tuple[dict[tuple[str, str], str], dict[str, str], dict[str, str]]:
    """What the slide's legend says, read from `shps`, the shapes of the legend area (above the axis,
    and a legend below the plot). Footnotes ("* Source: ...") are not legend entries.

    Returns (marker key of each small legend shape -> its label, glyph -> its label,
    "hashed"/"solid" -> the phases that style marks). A key two legend entries share is dropped."""
    texts = [s for s in shps if s.txt and not _FOOTNOTE_RE.match(s.txt)]

    def label_right_of(key: _Shp) -> str | None:
        near = [t for t in texts if t is not key and key.x - 0.1 <= t.x <= key.x + key.w + 0.4
                and abs(t.cy - key.cy) <= 0.12 and not _is_glyph(t.txt)]
        return min(near, key=lambda t: abs(t.cy - key.cy)).txt if near else None

    keys: dict[tuple[str, str], str] = {}
    shared: set[tuple[str, str]] = set()
    for s in shps:
        key = _marker_key(s)
        if s.txt or key is None or s.w > 0.2 or s.h > 0.2:
            continue
        label = label_right_of(s)
        if label is None:
            continue
        if key in keys and keys[key] != label:
            shared.add(key)
        keys[key] = label
    glyphs = {s.txt: lbl for s in texts if _is_glyph(s.txt) and (lbl := label_right_of(s))}
    styles = {style: phases for style, phases, _ in _style_keys(texts)}
    return {k: v for k, v in keys.items() if k not in shared}, glyphs, styles


def _is_glyph(text: str) -> bool:
    return len(text) == 1 and not text.isalnum()


# ---------------------------------------------------------------- labels and confidence


def _is_trial_label(text: str) -> bool:
    """A row label (an acronym run, an asset code), not a section header or an endpoint note."""
    t = _NSIZE_RE.sub("", text or "").strip()
    if len(t) < _LABEL_MIN_CHARS:
        return False
    if re.search(r"%|\b1EP\b|\bDCO\b|\breadout\b|\bpower\b", t, re.I):
        return False
    return bool(re.search(r"[A-Z]{2,}", t) or re.search(r"[A-Za-z]-?\d", t))


def _low_reasons(row: TimelineRow, axis: Axis) -> list[str]:
    """Why a row's dates or label cannot be trusted as read; an empty list means `high`."""
    reasons = []
    if axis.kind == "endcaps":
        reasons.append("axis read from think-cell end caps")
    if axis.kind == "year-labels":
        reasons.append("no year cells, so dates are read from year label centres and may be early")
    if not _is_trial_label(row.label):
        reasons.append(timeline_text.LABEL_NOT_A_NAME)
    if any(not (_PLAUSIBLE_YEARS[0] <= int(b.start[:-3]) <= _PLAUSIBLE_YEARS[1]) for b in row.bars):
        reasons.append(timeline_text.START_OUT_OF_RANGE)
    slack = 0.25 * axis.month_width
    first = axis.x_at(axis.years[0])
    # Clearly before the first month, or cut at the axis start (an arrow end there). A bar that starts
    # on the first axis month with a square end is a real start in that month.
    if any(b.x0 < first - slack or (b.left_arrow and b.x0 <= first + slack) for b in row.bars):
        reasons.append("starts at or before the axis start, so the start may be the axis edge")
    if any(not b.ongoing and b.x1 > axis.x_at(axis.years[-1] + 1) + slack for b in row.bars):
        reasons.append("ends past the axis, so the end is extrapolated")
    return reasons


def _title(shps: list[_Shp], axis: Axis) -> str:
    """The slide's heading: the title placeholder, else the topmost longest text above the axis."""
    for s in shps:
        if _ph_type(s) in ("TITLE", "CENTER_TITLE") and s.txt and not _NON_TITLE_RE.match(s.txt):
            return s.txt
    above = [s for s in shps if s.txt and s.y < axis.top and not _YEAR_RE.match(s.txt)
             and not _NON_TITLE_RE.match(s.txt) and not _STYLE_LEGEND_RE.match(s.txt) and len(s.txt) >= 4]
    if not above:
        return ""
    top_y = min(s.y for s in above)
    return max((s for s in above if s.y - top_y <= 0.25), key=lambda s: len(s.txt)).txt


def _data_as_of(shps: list[_Shp], deck_name: str) -> str:
    for s in shps:
        m = _GENERATED_RE.search(s.txt)
        if m:
            try:
                return f"{int(m.group(2)):04d}-{datetime.strptime(m.group(1)[:3], '%b').month:02d}"
            except ValueError:
                continue
    for m in re.finditer(r"(?<!\d)20\d{6}(?!\d)", deck_name):  # 20260626 -> 2026-06, a real date only
        try:
            return datetime.strptime(m.group(0), "%Y%m%d").strftime("%Y-%m")
        except ValueError:
            continue
    return ""


# ---------------------------------------------------------------- one row's texts


def _assemble_row(bars: list[TimelineBar], texts: list[_Shp], ticks: list[_Shp], axis: Axis,
                  marker_names: dict[tuple[str, str], str], glyph_names: dict[str, str]) -> TimelineRow:
    top, bottom = min(b.top for b in bars), max(b.bottom for b in bars)
    axis_left = axis.x_at(axis.years[0])

    def overlap(s: _Shp) -> float:
        return max(0.0, min(bottom, s.y + s.h) - max(top, s.y))

    left = [t for t in texts if t.x < axis_left - 0.05]
    on_band = [t for t in left if t.h and overlap(t) >= t.h / 2]
    if on_band:
        label_shapes = sorted(on_band, key=lambda t: t.y)
    elif left:
        label_shapes = [min(left, key=lambda t: abs(t.cy - (top + bottom) / 2))]
    else:
        before = [t for t in texts if t.x < bars[0].x0 and not _N_BOX_RE.match(t.txt)]
        label_shapes = [max(before, key=lambda t: len(t.txt))] if before else []
    used = {id(t) for t in label_shapes} | {id(t) for t in left}  # other left texts are section headers
    # Text printed on a bar (often the item name, in decks that label the bar itself) belongs to the label.
    on_bar = [b.text for b in bars if b.text and not _N_BOX_RE.match(b.text)]
    label = " ".join([t.txt for t in label_shapes] + on_bar)

    rest = sorted((t for t in texts if id(t) not in used), key=lambda t: (t.x, t.y))
    n_box = next((t for t in rest if _N_BOX_RE.match(t.txt)), None)
    # A footnote mark ("*") stays a note, unless the legend names it.
    glyphs = [t for t in rest if _is_glyph(t.txt) and (t.txt not in _FOOTNOTE_GLYPHS or t.txt in glyph_names)]
    dates = [t for t in rest if _DATE_TEXT_RE.match(t.txt)]
    markers: list[str] = []
    paired: set[int] = set()
    for g in sorted(glyphs, key=lambda t: t.cx):
        name = glyph_names.get(g.txt)
        free = [d for d in dates if id(d) not in paired and abs(d.cx - g.cx) <= 0.8]
        if free:  # the printed date beside the glyph; else the month the glyph sits at
            d = min(free, key=lambda d: abs(d.cx - g.cx))
            paired.add(id(d))
            when = d.txt
        else:
            when = axis.month(g.cx)
        markers.append(" ".join(p for p in (g.txt, name, when) if p))
    seen_ticks: set[tuple] = set()
    for t in sorted(ticks, key=lambda t: t.cx):
        key = (marker_names[_marker_key(t)], axis.month(t.cx))
        if key not in seen_ticks:
            seen_ticks.add(key)
            markers.append(f"{key[0]} {key[1]}")
    done = {id(n_box)} | {id(g) for g in glyphs} | paired
    notes = [t.txt for t in rest if id(t) not in done]
    n_on_bar = next((b.text for b in bars if _N_BOX_RE.match(b.text)), None)
    if n_box is not None or n_on_bar:
        n_size = n_box.txt if n_box is not None else n_on_bar
    else:
        m = next((m for src in [b.text for b in bars] + [label] if (m := _NSIZE_RE.search(src))), None)
        n_size = m.group(0).rstrip(",") if m else ""
    return TimelineRow(label=label, bars=bars, n_size=n_size, markers=list(dict.fromkeys(markers)),
                       notes=list(dict.fromkeys(n for n in notes if n)))


def _norm_label(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).casefold()


def _merge_rows_by_label(rows: list[TimelineRow], axis: Axis) -> list[TimelineRow]:
    """Fold rows whose labels are equal (after whitespace and case) into the first one.

    One item can be drawn twice, or have its phase bars land in two bands. Only equal labels merge,
    so "TRIAL-X" and "TRIAL-X Ph3" stay apart; an empty label never merges. A bar drawn twice is kept once."""
    out: list[TimelineRow] = []
    by_key: dict[str, TimelineRow] = {}
    for r in rows:
        key = _norm_label(r.label)
        first = by_key.get(key) if key else None
        if first is None:
            if key:
                by_key[key] = r
            out.append(r)
            continue
        boxes = {(round(b.x0, 2), round(b.x1, 2)) for b in first.bars}
        first.bars = sorted(first.bars + [b for b in r.bars if (round(b.x0, 2), round(b.x1, 2)) not in boxes],
                            key=lambda b: (b.x0, b.x1))
        first.n_size = first.n_size or r.n_size
        first.markers = list(dict.fromkeys(first.markers + r.markers))
        first.notes = list(dict.fromkeys(first.notes + r.notes))
    for r in out:
        r.reasons = _low_reasons(r, axis)
        r.confidence = "low" if r.reasons else "high"
    return out


# ---------------------------------------------------------------- entry points


def _slide_size(slide) -> tuple[float, float] | None:
    """(width, height) in inches, or None when the deck does not record its slide size."""
    prs = slide.part.package.presentation_part.presentation
    if not prs.slide_width or not prs.slide_height:
        return None
    return prs.slide_width / EMU_PER_INCH, prs.slide_height / EMU_PER_INCH


def read_timeline(slide, deck_name: str = "", number: int | None = None) -> TimelineSlide | None:
    """The slide's Gantt timeline, or None when the slide has no year axis with bars under it.

    `number` is the slide's 1-based position; a text that prints it at the slide's edge, outside
    the plot, is the slide number, not a note."""
    shps = _shapes(slide)
    axis = _detect_axis(shps)
    if axis is None:
        return None
    legend_top, side_key = _legend_layout(shps, axis)
    below = legend_top is not None
    side_ids = {id(s) for s in side_key}

    def in_legend(s: _Shp) -> bool:
        return (below and s.y >= legend_top) or id(s) in side_ids

    plot = [s for s in shps if not in_legend(s)]
    legend = [s for s in shps if s.y + s.h <= axis.top + 0.05 or in_legend(s)]
    marker_names, glyph_names, styles = _legend(legend)
    bar_shapes = _bar_shapes(plot, axis, marker_names)
    bars = _bars(bar_shapes, axis)
    if not bars:
        return None
    bands = _row_bands(bars)
    spans = _territories(bands)
    bar_ids = {id(s.sh) for s in bar_shapes}
    axis_left, axis_right = axis.x_at(axis.years[0]), axis.x_at(axis.years[-1] + 1)
    size = _slide_size(slide)
    rows_bottom = max(b.bottom for b in bars)

    def is_slide_number(s: _Shp) -> bool:
        """The slide number placeholder, or the slide's number typed at the slide's edge (the bottom or
        right 0.75 in), outside the plot. Without a recorded slide size there is no edge to test."""
        if _ph_type(s) == "SLIDE_NUMBER":
            return True
        if number is None or s.txt != str(number) or size is None:
            return False
        at_edge = s.y >= size[1] - 0.75 or s.x >= size[0] - 0.75
        return at_edge and (s.y >= rows_bottom or s.x >= axis_right or s.x + s.w <= axis_left)

    texts = [s for s in plot if s.txt and s.h >= 0.02 and s.cy >= axis.bottom and id(s.sh) not in bar_ids
             and not _YEAR_RE.match(s.txt) and not is_slide_number(s)]
    rows = []
    for band, (upper, lower) in zip(bands, spans):
        bar_h = median(b.bottom - b.top for b in band)
        mine = [t for t in texts if upper <= t.cy < lower]
        ticks = [s for s in plot if not s.txt and s.w < 0.12 and s.h >= 0.6 * bar_h and s.x >= axis_left
                 and upper <= s.cy < lower and _marker_key(s) in marker_names]
        rows.append(_assemble_row(band, mine, ticks, axis, marker_names, glyph_names))
    return TimelineSlide(title=_title(shps, axis), data_as_of=_data_as_of(shps, deck_name), axis=axis,
                         rows=_merge_rows_by_label(rows, axis), style_legend=styles)


def same_timeline(title_a: str, title_b: str) -> bool:
    """Do two slide titles name one timeline? Yes when equal once a trailing page count ("(1/2)") is dropped."""
    key_a, key_b = (_PAGE_COUNT_RE.sub("", t).strip() for t in (title_a, title_b))
    return bool(key_a) and key_a == key_b


def _cell(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ").strip()


def render_timeline(tl: TimelineSlide, continues: int | None = None) -> str:
    """The timeline as a markdown section headed by the slide title, one table row per bar label."""
    title = _cell(tl.title)
    intro = (f"{timeline_text.INTRO} Start and End are months derived from where each bar sits on "
             f"the {tl.axis.years[0]} to {tl.axis.years[-1]} year axis; the slide does not print them.")
    if any(b.left_arrow or b.right_arrow for r in tl.rows for b in r.bars):
        intro += " \"(arrow)\" marks a bar end drawn as an arrow point."
    if tl.data_as_of:
        intro += f" Data as of {tl.data_as_of}."
    if continues is not None:
        intro += f" {timeline_text.CONTINUES} {continues}."
    head = timeline_text.HEADING
    lines = [f"{head}: {title}" if title else head, "", intro, "",
             timeline_text.TABLE_HEADER, timeline_text.TABLE_RULE]
    for r in tl.rows:
        first = min(r.bars, key=lambda b: b.start)
        start = f"{first.start} (arrow)" if first.left_arrow else first.start
        if any(b.ongoing for b in r.bars):
            end = "ongoing"
        else:
            last = max(r.bars, key=lambda b: b.end)
            end = f"{last.end} (arrow)" if last.right_arrow else last.end
        phases = [f"{b.style} ({tl.style_legend[b.style]})" if b.style in tl.style_legend else b.style
                  for b in r.bars]
        phase = " then ".join(p for p in phases if p)
        confidence = f"low ({'; '.join(r.reasons)})" if r.reasons else r.confidence
        cells = [r.label, start, end, phase, "; ".join(r.markers), r.n_size, "; ".join(r.notes), confidence]
        lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return "\n".join(lines)
