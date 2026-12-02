"""Shared utilities: validate input, report errors."""

import sys
from pathlib import Path

from docx import Document


def error(msg: str) -> None:
    print(f"Error: {msg}", file=sys.stderr)
    sys.exit(1)


def check_input_docx(path: Path) -> None:
    """Validate that the input file exists and is a readable .docx."""
    if not path.exists():
        error(f"file '{path}' not found")
    try:
        Document(str(path))
    except Exception:
        error(f"'{path}' is not a valid .docx file")
