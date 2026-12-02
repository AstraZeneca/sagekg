"""Convert a PPTX to a single markdown stream, one '## heading' per slide.

A slide drawn as a Gantt timeline also gets a timeline table after its text (see timeline.py)."""

import sys
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from .timeline import read_timeline, render_timeline, same_timeline


def _iter_shapes(shapes):
    """Yield shapes in reading order, flattening group shapes."""
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_shapes(shape.shapes)
        else:
            yield shape


def _table_to_md(table) -> str:
    rows = []
    for row in table.rows:
        cells = [cell.text.strip().replace("|", "\\|").replace("\n", " ") for cell in row.cells]
        rows.append(cells)
    if not rows:
        return ""
    cols = max(len(r) for r in rows)
    normalized = [r + [""] * (cols - len(r)) for r in rows]
    out = []
    out.append("| " + " | ".join(normalized[0]) + " |")
    out.append("| " + " | ".join(["---"] * cols) + " |")
    for row in normalized[1:]:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def _slide_title(slide) -> str | None:
    try:
        title_shape = slide.shapes.title
    except Exception:
        title_shape = None
    if title_shape is None:
        return None
    if not title_shape.has_text_frame:
        return None
    text = title_shape.text_frame.text.strip()
    return text or None


def _slide_body(slide, title_shape_id: int | None) -> list[str]:
    """Render non-title shape content as a list of markdown blocks."""
    blocks: list[str] = []
    img_counter = 0
    for shape in _iter_shapes(slide.shapes):
        # Skip the title shape (already emitted as ##)
        if title_shape_id is not None and shape.shape_id == title_shape_id:
            continue
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
            try:
                ext = shape.image.ext
            except Exception:
                ext = "png"
            img_counter += 1
            # Image references point under figures/; `{SLIDE}` is filled in by
            # the caller with the slide number.
            blocks.append(f"![](figures/slide_{{SLIDE}}_img_{img_counter:02d}.{ext})")
            continue
        if getattr(shape, "has_table", False):
            md = _table_to_md(shape.table)
            if md:
                blocks.append(md)
            continue
        if getattr(shape, "has_text_frame", False):
            text = shape.text_frame.text.strip()
            if text:
                blocks.append(text)
    return blocks


def run_to_md(args) -> None:
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    prs = Presentation(str(input_path))
    slide_markers = bool(getattr(args, "slide_markers", True))

    parts: list[str] = []
    # Consecutive timeline slides with one title (page counts aside) are one timeline over several slides.
    run_title, run_start = None, None
    for idx, slide in enumerate(prs.slides, start=1):
        slide_block: list[str] = []
        if slide_markers:
            slide_block.append(f"<!-- pptx-slide: {idx} -->")
        title = _slide_title(slide)
        heading = f"## {title}" if title else f"## Slide {idx:02d}"
        slide_block.append(heading)

        title_shape_id = None
        try:
            if slide.shapes.title is not None:
                title_shape_id = slide.shapes.title.shape_id
        except Exception:
            title_shape_id = None

        body_blocks = _slide_body(slide, title_shape_id)
        for block in body_blocks:
            slide_block.append(block.replace("{SLIDE}", f"{idx:02d}"))

        try:
            timeline = read_timeline(slide, deck_name=input_path.name, number=idx)
            continued = (timeline is not None and run_title is not None
                         and same_timeline(timeline.title, run_title))
            table = None if timeline is None else render_timeline(
                timeline, continues=run_start if continued else None)
        except Exception as e:  # noqa: BLE001 — the table is best-effort, the slide's text stands
            print(f"pptx-timeline: reader failed on slide {idx}: {e}", file=sys.stderr)
            timeline = None
        if timeline is None:
            run_title, run_start = None, None
        else:
            slide_block.append(table)
            if not continued:
                run_title, run_start = timeline.title, idx

        parts.append("\n\n".join(slide_block))

    text = "\n\n".join(parts) + "\n"

    out = getattr(args, "output", None)
    if out:
        Path(out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
