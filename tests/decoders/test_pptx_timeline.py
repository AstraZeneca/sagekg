"""The PPTX decoder's Gantt timeline reader, on small synthetic slides built with python-pptx.

Each slide has a bare-year axis (optionally drawn in year cells), bars at known geometry and text
boxes for labels, N-sizes and notes, so every expected month can be worked out by hand. All labels,
numbers and notes are made up.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

pptx = pytest.importorskip("pptx")

from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Inches  # noqa: E402

from ekg.decoders.pptx.timeline import read_timeline, render_timeline, same_timeline  # noqa: E402

AXIS_TOP = 1.0  # the year labels sit on this band; rows start below it
X0 = 2.0        # 2020 starts here; one inch per year, so the axis ends at 9.0 (2027-01)


def _slide(prs=None):
    prs = prs or pptx.Presentation()
    return prs, prs.slides.add_slide(prs.slide_layouts[6])


def _text(slide, text, left, top, width=1.6, height=0.26):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    box.text_frame.text = text
    return box


def _fill(shape, rgb):
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(rgb)
    return shape


def _shape(slide, kind, left, top, width, height, rgb):
    return _fill(slide.shapes.add_shape(kind, Inches(left), Inches(top), Inches(width), Inches(height)), rgb)


def _axis(slide, years=range(2020, 2027), cells=False, per=1.0):
    """Year labels `per` inches apart; with `cells`, each label sits at the left of a filled cell one
    year wide."""
    for i, year in enumerate(years):
        if cells:
            _shape(slide, MSO_SHAPE.RECTANGLE, X0 + i * per, AXIS_TOP, per, 0.25, "D9D9D9")
            _text(slide, str(year), X0 + i * per + 0.02, AXIS_TOP, width=0.5, height=0.3)
        else:
            _text(slide, str(year), X0 + i * per - 0.3, AXIS_TOP, width=0.6, height=0.3)


def _bar(slide, left, width, top, *, height=0.26, rgb="00AA00", text=""):
    bar = _shape(slide, MSO_SHAPE.RECTANGLE, left, top, width, height, rgb)
    if text:
        bar.text_frame.text = text
    return bar


def _freeform(slide, points, *, close=True, rgb="00AA00"):
    """A freeform from (x, y) points in inches; `close=False` with extra lists draws open strokes."""
    first, *rest = points
    builder = slide.shapes.build_freeform(Inches(first[0][0]), Inches(first[0][1]), scale=1.0)
    builder.add_line_segments([(Inches(x), Inches(y)) for x, y in first[1:]], close=close)
    for stroke in rest:
        builder.move_to(Inches(stroke[0][0]), Inches(stroke[0][1]))
        builder.add_line_segments([(Inches(x), Inches(y)) for x, y in stroke[1:]], close=close)
    return _fill(builder.convert_to_shape(), rgb)


def _row(slide, label, top, left, width, *, n="", note=""):
    """One trial row: a label left of the axis, a bar, an N box over the bar, a notes box after it."""
    _text(slide, label, 0.1, top, width=1.8)
    _bar(slide, left, width, top)
    if n:
        _text(slide, n, left + 0.1, top - 0.02, width=1.0, height=0.22)
    if note:
        _text(slide, note, left + width + 0.1, top, width=2.0)


# ---- axis and dates --------------------------------------------------------------------

def test_slide_without_a_year_axis_is_not_a_timeline():
    _, slide = _slide()
    _text(slide, "Agenda", 1, 1, width=6)
    _bar(slide, 3.0, 1.5, 2.0)
    assert read_timeline(slide) is None


def test_a_bar_runs_from_its_first_month_through_its_last():
    # 3.0 is the line where 2021 starts and 4.5 the line where 2022-07 starts: the bar runs
    # through 2022-06.
    _, slide = _slide()
    _axis(slide, cells=True)
    _row(slide, "TRIAL-A drug-x", 1.6, 3.0, 1.5)
    tl = read_timeline(slide)
    assert tl.axis.kind == "year-cells"
    bar = tl.rows[0].bars[0]
    assert (bar.start, bar.end, bar.ongoing) == ("2021-01", "2022-06", False)
    assert tl.rows[0].confidence == "high"


def test_year_cells_anchor_the_year_at_the_cell_left_edge():
    # The label sits at the left of its cell; its centre is 0.27 in into the year. Read from the
    # label centre, this bar would start about three months early (2020-09 instead of 2021-01).
    _, slide = _slide()
    _axis(slide, cells=True)
    _row(slide, "TRIAL-A drug-x", 1.6, 3.0, 1.5)
    assert read_timeline(slide).rows[0].bars[0].start == "2021-01"


@pytest.mark.parametrize("per", [1.0, 4 / 3, 0.75])
@pytest.mark.parametrize("cells", [True, False])
def test_bar_edges_on_month_lines_read_as_those_months(cells, per):
    # Every month line of 2021, for a left edge and for a right edge. At 4/3 or 3/4 in per year a
    # month line does not fall on a whole EMU, so an edge sits a hair to one side of it; that hair
    # must not move the edge into the month before.
    _, slide = _slide()
    _axis(slide, cells=cells, per=per)
    for m in range(12):
        _row(slide, f"TRIAL-S{m:02d}", 1.4 + 0.42 * m, X0 + per * (1 + m / 12), per / 2)
    _, ends = _slide()
    _axis(ends, cells=cells, per=per)
    for m in range(1, 13):
        _row(ends, f"TRIAL-E{m:02d}", 1.4 + 0.42 * (m - 1), X0 + per / 2, per * (0.5 + m / 12))
    starts = [r.bars[0].start for r in read_timeline(slide).rows]
    assert starts == [f"2021-{m:02d}" for m in range(1, 13)]
    last = [r.bars[0].end for r in read_timeline(ends).rows]
    assert last == [f"2021-{m:02d}" for m in range(1, 13)]


def test_bar_far_past_the_axis_is_ongoing():
    _, slide = _slide()
    _axis(slide, cells=True)
    _row(slide, "TRIAL-A drug-x", 1.6, 7.0, 4.5)  # 2025 to mid 2029, more than two years past 2026
    tl = read_timeline(slide)
    assert tl.rows[0].bars[0].ongoing and tl.rows[0].bars[0].end is None
    assert "| ongoing |" in render_timeline(tl)


def test_dates_the_axis_cannot_vouch_for_make_the_row_low():
    _, slide = _slide()
    _axis(slide, cells=True)
    _row(slide, "TRIAL-A drug-x", 1.6, 8.0, 1.5)   # ends at 9.5, past the axis end at 9.0
    _row(slide, "TRIAL-B drug-y", 2.1, 3.0, 1.0)
    tl = read_timeline(slide)
    assert [r.confidence for r in tl.rows] == ["low", "high"]
    assert tl.rows[0].reasons == ["ends past the axis, so the end is extrapolated"]
    assert "| 2026-01 | 2027-06 | solid |  |  |  | low (ends past the axis, so the end is extrapolated) |" \
        in render_timeline(tl)
    _, labels = _slide()
    _axis(labels)                                  # no year cells: label centres only
    _row(labels, "TRIAL-B drug-y", 1.6, 3.0, 1.0)
    row = read_timeline(labels).rows[0]
    assert row.confidence == "low" and "year label centres" in row.reasons[0]


# ---- bars ------------------------------------------------------------------------------

def test_lines_label_boxes_and_overlays_are_not_bars():
    _, slide = _slide()
    _axis(slide, cells=True)
    _freeform(slide, [[(X0, 1.5), (X0 + 6, 1.5)]], close=False)            # the zero-height axis line
    _text(slide, "N=99 decoy", 7.5, 1.6, width=0.8)                         # a caption box beside the bar
    _bar(slide, 0.3, 1.6, 2.2, height=0.14, rgb="FFFFFF", text="TRIAL-W drug-w")  # white label box
    _bar(slide, 3.0, 1.5, 1.6)
    _bar(slide, 3.1, 0.8, 1.64, height=0.15, rgb="FFFFFF")                  # white box behind on-bar text
    _bar(slide, 2.0, 1.0, 2.2, height=0.14, rgb="808080")                   # the white-labelled row's bar
    tl = read_timeline(slide)
    assert [len(r.bars) for r in tl.rows] == [1, 1]
    assert tl.rows[1].label == "TRIAL-W drug-w"


def test_a_one_month_bar_counts_but_ticks_and_small_squares_do_not():
    _, slide = _slide()
    _axis(slide, cells=True)
    _row(slide, "TRIAL-A drug-x", 1.6, 3.0, 2.0)
    _row(slide, "TRIAL-B drug-y", 2.1, 4.0, 1 / 12)                         # one month, as tall as the rest
    _shape(slide, MSO_SHAPE.RECTANGLE, 5.0, 2.6, 0.04, 0.26, "FF0000")     # a tick
    _shape(slide, MSO_SHAPE.RECTANGLE, 6.0, 2.65, 0.1, 0.1, "FF0000")      # a small status square
    rows = read_timeline(slide).rows
    assert [(r.label, r.bars[0].start, r.bars[0].end) for r in rows] == [
        ("TRIAL-A drug-x", "2021-01", "2022-12"), ("TRIAL-B drug-y", "2022-01", "2022-01")]


def test_phase_style_solid_hashed_and_pattern_with_the_legend_mapping():
    _, slide = _slide()
    _axis(slide, cells=True)
    _text(slide, "Phase A, Phase B: Hashed", 8.0, 0.2, width=1.5, height=0.2)
    _text(slide, "Phase C: Solid", 8.0, 0.4, width=1.5, height=0.2)
    _text(slide, "TRIAL-A drug-x", 0.1, 1.6, width=1.8)
    _bar(slide, 3.0, 1.0, 1.6)
    _text(slide, "TRIAL-B drug-y", 0.1, 2.1, width=1.8)
    # A hatch: open diagonal strokes, never closed, plus the outline drawn as its own shape.
    _freeform(slide, [[(3.0 + i * 0.2, 2.36), (3.2 + i * 0.2, 2.1)] for i in range(5)], close=False)
    _freeform(slide, [[(3.0, 2.1), (4.0, 2.1), (4.0, 2.36), (3.0, 2.36)]], rgb="FFFFFF").fill.background()
    _text(slide, "TRIAL-C drug-z", 0.1, 2.6, width=1.8)
    _bar(slide, 3.0, 1.0, 2.6).fill.patterned()
    tl = read_timeline(slide)
    assert [[b.style for b in r.bars] for r in tl.rows] == [["solid"], ["hashed"], ["hashed"]]
    assert tl.style_legend == {"hashed": "Phase A, Phase B", "solid": "Phase C"}
    assert "| solid (Phase C) |" in render_timeline(tl)
    assert "| hashed (Phase A, Phase B) |" in render_timeline(tl)


def test_an_arrow_end_is_reported_not_turned_into_ongoing():
    _, slide = _slide()
    _axis(slide, cells=True)
    _text(slide, "TRIAL-A drug-x", 0.1, 1.6, width=1.8)
    _freeform(slide, [[(3.0, 1.6), (5.3, 1.6), (5.5, 1.73), (5.3, 1.86), (3.0, 1.86)]])  # point at the right
    tl = read_timeline(slide)
    bar = tl.rows[0].bars[0]
    assert (bar.right_arrow, bar.left_arrow, bar.ongoing) == (True, False, False)
    assert "| 2021-01 | 2023-06 (arrow) |" in render_timeline(tl)


def test_a_freeform_point_given_by_a_guide_name_does_not_fail_the_slide():
    _, slide = _slide()
    _axis(slide, cells=True)
    _text(slide, "TRIAL-A drug-x", 0.1, 1.6, width=1.8)
    shape = _freeform(slide, [[(3.0, 1.6), (4.5, 1.6), (4.5, 1.86), (3.0, 1.86)]])
    next(shape._element.iter(qn("a:pt"))).set("x", "w")   # a named point, legal in OOXML
    bar = read_timeline(slide).rows[0].bars[0]
    assert (bar.start, bar.end, bar.left_arrow, bar.right_arrow) == ("2021-01", "2022-06", False, False)


def test_a_bar_inside_a_scaled_group_maps_from_its_absolute_position():
    # The child is drawn at (0, 0) and 0.75 in wide inside a group scaled 2x and placed at x=3.0, so on
    # the slide it spans 3.0 to 4.5 in.
    _, slide = _slide()
    _axis(slide, cells=True)
    _text(slide, "TRIAL-A drug-x", 0.1, 1.6, width=1.8)
    group = slide.shapes.add_group_shape([_bar(slide, 0, 0.75, 0, height=0.13)])
    xfrm = group._element.find(qn("p:grpSpPr")).find(qn("a:xfrm"))
    for tag, a, b, v in (("a:off", "x", "y", (3.0, 1.6)), ("a:ext", "cx", "cy", (1.5, 0.26)),
                         ("a:chOff", "x", "y", (0, 0)), ("a:chExt", "cx", "cy", (0.75, 0.13))):
        el = xfrm.find(qn(tag))
        el.set(a, str(int(Inches(v[0]))))
        el.set(b, str(int(Inches(v[1]))))
    bar = read_timeline(slide).rows[0].bars[0]
    assert (bar.start, bar.end) == ("2021-01", "2022-06")


# ---- rows and text ---------------------------------------------------------------------

def test_each_text_box_goes_to_the_row_whose_band_holds_it():
    # Rows half an inch apart, notes boxes straddling the plot. A box near the line between two rows
    # still belongs to exactly one of them, and a notes box inside the plot is still read.
    _, slide = _slide()
    _axis(slide, cells=True)
    _row(slide, "TRIAL-A drug-x", 1.6, 5.0, 1.5, n="N=100, 1L", note="Note A. PCD Mar'30")
    _row(slide, "TRIAL-B drug-y", 2.1, 5.5, 2.0, n="N=200", note="Note B. PCD Apr'31")
    _row(slide, "TRIAL-C drug-z", 2.6, 4.0, 1.0, note="Note C")
    rows = read_timeline(slide).rows
    assert [r.notes for r in rows] == [["Note A. PCD Mar'30"], ["Note B. PCD Apr'31"], ["Note C"]]
    assert [r.n_size for r in rows] == ["N=100, 1L", "N=200", ""]


def test_a_number_note_is_kept_and_only_the_slide_number_is_dropped():
    # The slide is 10 in wide. The last row sits low; the slide's number "2" is typed at the right
    # edge, in that row's band but outside the plot. A "2" and a "450" inside the plot are notes.
    _, slide = _slide()
    _axis(slide, cells=True)
    _row(slide, "TRIAL-A drug-x", 1.6, 3.0, 1.0, note="450")
    _row(slide, "TRIAL-B drug-y", 2.1, 3.0, 1.0, note="2")
    _row(slide, "TRIAL-C drug-z", 6.9, 3.0, 1.0)
    _text(slide, "2", 9.5, 6.92, width=0.3, height=0.2)
    rows = read_timeline(slide, number=2).rows
    assert [r.notes for r in rows] == [["450"], ["2"], []]
    assert read_timeline(slide).rows[2].notes == ["2"]      # without the slide's number, kept as text


def test_one_trial_split_across_bands_merges_and_a_bar_drawn_twice_counts_once():
    _, slide = _slide()
    _axis(slide, cells=True)
    _row(slide, "TRIAL-D drug-d", 1.6, 3.0, 1.0, note="Note D")
    _row(slide, "TRIAL-D drug-d", 2.1, 3.0, 1.0, note="Note D")      # the same row drawn again
    _row(slide, "TRIAL-E drug-e", 2.6, 3.0, 1.0)
    _row(slide, "TRIAL-E drug-e", 3.1, 4.5, 1.0)                     # a second phase, one band lower
    _row(slide, "TRIAL-E drug-e Ph3", 3.6, 3.0, 1.0)                 # a prefix match is another trial
    tl = read_timeline(slide)
    assert [(r.label, len(r.bars)) for r in tl.rows] == [
        ("TRIAL-D drug-d", 1), ("TRIAL-E drug-e", 2), ("TRIAL-E drug-e Ph3", 1)]
    assert tl.rows[0].notes == ["Note D"]
    assert "| TRIAL-E drug-e | 2021-01 | 2023-06 |" in render_timeline(tl)


def test_low_confidence_rows_are_kept_and_marked():
    _, slide = _slide()
    _axis(slide, cells=True)
    _row(slide, "Section header", 1.6, 3.0, 1.0)     # a section header, not a trial label
    _row(slide, "TRIAL-F drug-f", 2.1, 3.0, 1.0)
    tl = read_timeline(slide)
    assert [(r.label, r.confidence) for r in tl.rows] == [("Section header", "low"), ("TRIAL-F drug-f", "high")]
    assert "| Section header | 2021-01 | 2021-12 | solid |  |  |  | low (label is not a trial name) |" \
        in render_timeline(tl)


def test_legend_markers_glyphs_with_dates_and_colour_ticks():
    _, slide = _slide()
    _axis(slide, cells=True)
    _text(slide, "▼", 8.0, 0.1, width=0.3, height=0.24)
    _text(slide, "Milestone M", 8.15, 0.1, width=0.8, height=0.24)
    _shape(slide, MSO_SHAPE.RECTANGLE, 8.1, 0.5, 0.08, 0.08, "FF0000")
    _text(slide, "Readout X", 8.15, 0.42, width=0.6, height=0.24)
    _shape(slide, MSO_SHAPE.ISOSCELES_TRIANGLE, 9.1, 0.5, 0.08, 0.08, "FF0000")
    _text(slide, "Event Y", 9.15, 0.42, width=0.6, height=0.24)
    _row(slide, "TRIAL-G drug-g", 1.9, 3.0, 4.0)
    _text(slide, "Mar '24", 6.6, 1.68, width=0.5, height=0.22)
    _text(slide, "▼", 6.85, 1.68, width=0.3, height=0.22)
    _shape(slide, MSO_SHAPE.RECTANGLE, 6.5, 1.9, 0.06, 0.26, "FF0000")
    _shape(slide, MSO_SHAPE.ISOSCELES_TRIANGLE, 6.0, 1.9, 0.1, 0.26, "FF0000")
    row = read_timeline(slide).rows[0]
    # One colour, two shapes: the red triangle is the legend's "Event Y", the red rectangle its "Readout X".
    assert row.markers == ["▼ Milestone M Mar '24", "Event Y 2024-01", "Readout X 2024-07"]
    assert row.notes == []


def test_a_legend_below_the_plot_is_read_and_makes_no_rows():
    _, slide = _slide()
    _axis(slide, cells=True)
    _row(slide, "TRIAL-H drug-h", 1.6, 3.0, 2.0)
    _shape(slide, MSO_SHAPE.RECTANGLE, 4.5, 1.6, 0.06, 0.26, "FF0000")    # a tick in the row
    _text(slide, "Legend", 0.1, 3.0, width=0.8, height=0.24)
    _bar(slide, 2.0, 0.5, 3.3, height=0.15).fill.patterned()              # a sample bar, not a trial
    _text(slide, "Hashed = Phase A", 2.6, 3.27, width=1.4, height=0.2)
    _bar(slide, 4.2, 0.5, 3.3, height=0.15)
    _text(slide, "Solid = Phase C", 4.8, 3.27, width=1.4, height=0.2)
    _shape(slide, MSO_SHAPE.RECTANGLE, 6.3, 3.33, 0.08, 0.08, "FF0000")
    _text(slide, "Readout X", 6.4, 3.27, width=1.0, height=0.2)
    tl = read_timeline(slide)
    assert [r.label for r in tl.rows] == ["TRIAL-H drug-h"]
    assert tl.style_legend == {"hashed": "Phase A", "solid": "Phase C"}
    assert tl.rows[0].markers == ["Readout X 2022-07"]
    assert tl.rows[0].notes == []


def test_render_carries_the_title_axis_and_continuation():
    _, slide = _slide()
    _text(slide, "Example landscape", 0.1, 0.1, width=5.0, height=0.5)
    _text(slide, "Generated Mar 3, 2025", 6.0, 0.1, width=2.0, height=0.2)
    _axis(slide, cells=True)
    _row(slide, "TRIAL-A drug-x", 1.6, 3.0, 1.0)
    tl = read_timeline(slide)
    out = render_timeline(tl, continues=13)
    assert out.startswith("### Timeline: Example landscape\n\n")
    assert "2020 to 2026 year axis" in out and "Data as of 2025-03." in out
    assert "Continues the timeline that starts on slide 13." in out
    assert "Continues" not in render_timeline(tl)


def test_same_timeline_ignores_a_page_count_only():
    assert same_timeline("Example landscape (1/2)", "Example landscape (2/2)")
    assert same_timeline("Example landscape", "Example landscape")
    assert not same_timeline("Example landscape", "Other landscape")
    assert not same_timeline("", "")


# ---- the decoder: to-md ----------------------------------------------------------------

def _to_md(path) -> str:
    r = subprocess.run([sys.executable, "-m", "ekg.decoders.pptx", "to-md", str(path)],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_to_md_appends_timelines_and_links_continuation_slides(tmp_path):
    prs, prose = _slide()
    _text(prose, "Body text on slide one", 1, 1, width=6)
    for page in (1, 2):
        _, slide = _slide(prs)
        _text(slide, f"Example landscape ({page}/2)", 0.1, 0.1, width=5.0, height=0.5)
        _axis(slide, cells=True)
        _row(slide, f"TRIAL-{page} drug", 1.6, 3.0, 1.0)
    path = tmp_path / "deck.pptx"
    prs.save(path)
    out = _to_md(path)
    slide1, slide2, slide3 = out.split("<!-- pptx-slide: ")[1:]
    assert slide1 == "1 -->\n\n## Slide 01\n\nBody text on slide one\n\n"   # a prose slide is unchanged
    assert "### Timeline: Example landscape (1/2)" in slide2 and "Continues" not in slide2
    assert "| TRIAL-1 drug | 2021-01 | 2021-12 | solid |" in slide2
    assert "### Timeline: Example landscape (2/2)" in slide3
    assert "Continues the timeline that starts on slide 2." in slide3
    assert slide3.endswith(" | high |\n")


def test_a_reader_failure_keeps_the_slide_text(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from ekg.decoders.pptx import to_md

    prs, slide = _slide()
    _text(slide, "Body text on the timeline slide", 0.1, 0.1, width=5.0, height=0.5)
    _axis(slide, cells=True)
    _row(slide, "TRIAL-1 drug", 1.6, 3.0, 1.0)
    path = tmp_path / "deck.pptx"
    prs.save(path)

    def fail(*args, **kwargs):
        raise ValueError("made-up reader bug")

    monkeypatch.setattr(to_md, "read_timeline", fail)
    to_md.run_to_md(SimpleNamespace(input=str(path), output=None, slide_markers=True))
    out, err = capsys.readouterr()
    assert "Body text on the timeline slide" in out and "TRIAL-1 drug" in out
    assert "### Timeline" not in out
    assert "pptx-timeline: reader failed on slide 1: made-up reader bug" in err


# ---- review cases ----------------------------------------------------------------------

def test_a_slide_of_markers_only_is_not_a_timeline():
    _, slide = _slide()
    _axis(slide, cells=True)
    for i in range(4):
        _text(slide, f"MILESTONE-{i}", 0.1, 1.6 + 0.5 * i, width=1.8)
        _shape(slide, MSO_SHAPE.RECTANGLE, 3.0 + i, 1.6 + 0.5 * i, 0.15, 0.26, "00AA00")
    assert read_timeline(slide) is None


def test_a_key_beside_the_rows_does_not_cut_the_rows_below_it():
    _, slide = _slide()
    _axis(slide, cells=True)
    for i, top in enumerate((1.6, 2.1, 2.6, 3.1)):
        _row(slide, f"TRIAL-{i} drug", top, 3.0, 2.0)
    _text(slide, "Key", 7.5, 2.1, width=0.5, height=0.2)
    _text(slide, "Hashed = Phase A", 7.5, 2.3, width=1.4, height=0.2)
    tl = read_timeline(slide)
    assert [r.label for r in tl.rows] == [f"TRIAL-{i} drug" for i in range(4)]
    assert [r.notes for r in tl.rows] == [[], [], [], []]           # the key's text is not a row's note
    assert tl.style_legend == {"hashed": "Phase A"}


def test_a_short_bar_drawn_like_a_legend_swatch_is_still_a_bar():
    _, slide = _slide()
    _axis(slide, cells=True)
    _shape(slide, MSO_SHAPE.RECTANGLE, 8.1, 0.5, 0.08, 0.08, "FF0000")
    _text(slide, "Readout X", 8.15, 0.42, width=0.6, height=0.24)
    _row(slide, "TRIAL-A drug-x", 1.6, 3.0, 2.0)
    _bar(slide, 3.0, 2.0, 2.1, rgb="FF0000")
    _text(slide, "TRIAL-B drug-y", 0.1, 2.6, width=1.8)
    _bar(slide, 4.0, 1.5 / 12, 2.6, rgb="FF0000")                         # a month and a half
    rows = read_timeline(slide).rows
    assert [(r.label, r.bars[0].start, r.bars[0].end) for r in rows][-1] == ("TRIAL-B drug-y", "2022-01", "2022-02")


def test_a_tick_in_the_bar_colour_does_not_set_the_end():
    _, slide = _slide()
    _axis(slide, cells=True)
    _row(slide, "TRIAL-A drug-x", 1.6, 3.0, 1.0)
    _bar(slide, 4.5, 0.07, 1.6)                                            # under 0.9 of a month (0.083 in)
    row = read_timeline(slide).rows[0]
    assert ([(b.start, b.end) for b in row.bars], row.confidence) == ([("2021-01", "2021-12")], "high")


def test_a_bar_cut_at_the_axis_start_is_low_and_a_real_first_month_start_is_not():
    _, slide = _slide()
    _axis(slide, cells=True)
    _row(slide, "TRIAL-A drug-x", 1.6, X0, 1.0)                  # square end: a real start in 2020-01
    _text(slide, "TRIAL-B drug-y", 0.1, 2.1, width=1.8)
    _freeform(slide, [[(X0, 2.23), (X0 + 0.15, 2.1), (X0 + 1.0, 2.1), (X0 + 1.0, 2.36), (X0 + 0.15, 2.36)]])
    rows = read_timeline(slide).rows                                # the second bar is cut: arrow at the start
    assert [(r.bars[0].start, r.confidence) for r in rows] == [("2020-01", "high"), ("2020-01", "low")]
    assert rows[1].reasons == ["starts at or before the axis start, so the start may be the axis edge"]


@pytest.mark.parametrize("caption", ["Legend:", "KEY", "key :"])
def test_a_legend_caption_and_a_key_over_two_boxes_anchor_the_legend(caption):
    _, slide = _slide()
    _axis(slide, cells=True)
    _row(slide, "TRIAL-H drug-h", 1.6, 3.0, 2.0)
    _text(slide, caption, 2.0, 3.0, width=0.8, height=0.24)
    _bar(slide, 2.0, 0.5, 3.3, height=0.15).fill.patterned()              # a sample bar, not a trial
    _text(slide, "Hashed =", 2.6, 3.27, width=0.8, height=0.2)
    _text(slide, "Phase A, Phase B", 2.6, 3.5, width=1.4, height=0.2)      # the key's second line
    _bar(slide, 4.2, 0.5, 3.8, height=0.15)
    _text(slide, "Solid =\nPhase C", 4.8, 3.77, width=1.4, height=0.4)     # one box, two lines
    tl = read_timeline(slide)
    assert [r.label for r in tl.rows] == ["TRIAL-H drug-h"]
    assert tl.style_legend == {"hashed": "Phase A, Phase B", "solid": "Phase C"}


def test_a_footnote_is_not_a_legend_entry():
    _, slide = _slide()
    _axis(slide, cells=True)
    _text(slide, "*", 7.0, 0.3, width=0.2, height=0.2)
    _text(slide, "Source: company PR", 7.15, 0.3, width=1.6, height=0.2)
    _text(slide, "▲", 7.0, 0.55, width=0.2, height=0.2)
    _text(slide, "Event Y", 7.15, 0.55, width=1.0, height=0.2)
    _row(slide, "TRIAL-A drug-x", 1.6, 3.0, 2.0, note="*")
    _text(slide, "▲", 4.0, 1.6, width=0.2, height=0.2)
    row = read_timeline(slide).rows[0]
    assert row.markers == ["▲ Event Y 2022-02"]
    assert row.notes == ["*"]


def test_a_legend_line_whose_labels_look_like_trial_codes_is_still_a_legend():
    _, slide = _slide()
    _axis(slide, cells=True)
    _row(slide, "TRIAL-H drug-h", 1.6, 3.0, 2.0)
    _text(slide, "Legend", 2.0, 3.0, width=0.8, height=0.2)
    _bar(slide, 2.0, 0.5, 3.3, height=0.15)
    _text(slide, "Ph3", 2.55, 3.27, width=0.4, height=0.2)
    _bar(slide, 3.2, 0.5, 3.3, height=0.15).fill.patterned()
    _text(slide, "Ph2", 3.75, 3.27, width=0.4, height=0.2)
    assert [r.label for r in read_timeline(slide).rows] == ["TRIAL-H drug-h"]


def test_a_legend_named_tick_beside_a_long_bar_is_a_marker_not_the_end():
    _, slide = _slide()
    _axis(slide, cells=True)
    _shape(slide, MSO_SHAPE.RECTANGLE, 8.1, 0.5, 0.08, 0.08, "FF0000")
    _text(slide, "Readout X", 8.15, 0.42, width=0.6, height=0.24)
    _text(slide, "TRIAL-A drug-x", 0.1, 1.6, width=1.8)
    _bar(slide, 3.0, 1.0, 1.6, rgb="FF0000")
    _bar(slide, 4.5, 0.09, 1.6, rgb="FF0000")                          # about a month: a readout tick
    row = read_timeline(slide).rows[0]
    assert ([(b.start, b.end) for b in row.bars], row.markers) == ([("2021-01", "2021-12")], ["Readout X 2022-07"])


def test_a_legend_whose_caption_sits_under_the_label_column_is_found():
    _, slide = _slide()
    _axis(slide, cells=True)
    _row(slide, "TRIAL-H drug-h", 1.6, 3.0, 2.0)
    _text(slide, "Legend", 0.1, 3.0, width=0.8, height=0.2)            # left of the axis
    _bar(slide, 3.0, 0.5, 3.3, height=0.15)
    _text(slide, "Phase A", 3.55, 3.27, width=0.8, height=0.2)
    _bar(slide, 4.6, 0.5, 3.3, height=0.15).fill.patterned()
    _text(slide, "Phase B", 5.15, 3.27, width=0.8, height=0.2)
    assert [r.label for r in read_timeline(slide).rows] == ["TRIAL-H drug-h"]


def test_a_compressed_axis_still_reads_its_bars():
    # 30 years at a quarter inch each: a six-month bar is an eighth of an inch.
    _, slide = _slide()
    _axis(slide, years=range(2000, 2030), cells=True, per=0.25)
    _row(slide, "TRIAL-A drug-x", 1.6, X0 + 2.5, 0.125)
    _row(slide, "TRIAL-B drug-y", 2.1, X0 + 5.0, 0.2)                    # no bar reaches a quarter inch
    rows = read_timeline(slide).rows
    assert [(r.bars[0].start, r.bars[0].end) for r in rows] == [("2010-01", "2010-06"), ("2020-01", "2020-10")]


def test_a_footnote_mark_the_legend_names_is_a_marker():
    _, slide = _slide()
    _axis(slide, cells=True)
    _text(slide, "*", 7.0, 0.3, width=0.2, height=0.2)
    _text(slide, "Estimated date", 7.15, 0.3, width=1.6, height=0.2)
    _row(slide, "TRIAL-A drug-x", 1.6, 3.0, 2.0)
    _text(slide, "*", 4.0, 1.6, width=0.2, height=0.2)
    row = read_timeline(slide).rows[0]
    assert (row.markers, row.notes) == (["* Estimated date 2022-02"], [])


def test_without_a_slide_size_a_typed_number_is_kept():
    prs, slide = _slide()
    prs.part._element.remove(prs.part._element.find(qn("p:sldSz")))
    _axis(slide, cells=True)
    _row(slide, "TRIAL-A drug-x", 6.9, 3.0, 1.0)
    _text(slide, "2", 9.5, 6.92, width=0.3, height=0.2)
    assert read_timeline(slide, number=2).rows[0].notes == ["2"]
