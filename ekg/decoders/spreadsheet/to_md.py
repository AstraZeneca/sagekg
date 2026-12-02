"""Convert a spreadsheet to a single markdown stream, one ## per sheet."""

import sys
from pathlib import Path

import pandas as pd

from .common import FileFormat, check_file_exists, detect_format, load_dataframe


def _cell_to_str(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    text = str(value)
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _df_to_md(df: pd.DataFrame) -> str:
    """Render a dataframe as a markdown table. Uses the dataframe's own columns as header row."""
    if df.empty and len(df.columns) == 0:
        return ""
    headers = [_cell_to_str(c) for c in df.columns]
    cols = max(len(headers), 1)
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * cols) + " |")
    for _, row in df.iterrows():
        cells = [_cell_to_str(row[col]) for col in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run_to_md(args) -> None:
    path = Path(args.file)
    check_file_exists(path)
    fmt = detect_format(path)

    sheet_markers = bool(getattr(args, "sheet_markers", True))
    requested_sheet = getattr(args, "sheet", None)

    if fmt == FileFormat.XLSX:
        sheets_dict = pd.read_excel(path, sheet_name=None, dtype=object)
        names = list(sheets_dict.keys())
        if requested_sheet:
            if requested_sheet not in sheets_dict:
                print(
                    f"Error: sheet '{requested_sheet}' not found (available: {', '.join(names)})",
                    file=sys.stderr,
                )
                sys.exit(1)
            names = [requested_sheet]
    else:
        df = load_dataframe(str(path))
        sheets_dict = {path.stem: df}
        names = [path.stem]

    parts: list[str] = []
    for name in names:
        df = sheets_dict[name]
        block: list[str] = []
        if sheet_markers:
            block.append(f"<!-- xlsx-sheet: {name} -->")
        block.append(f"## {name}")
        body = _df_to_md(df)
        if body:
            block.append(body.rstrip())
        parts.append("\n\n".join(block))

    text = "\n\n".join(parts) + "\n"

    output = getattr(args, "output", None)
    if output:
        Path(output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
