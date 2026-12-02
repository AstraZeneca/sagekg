"""CLI entry point: the `to-md` subcommand, dispatch, error handling."""

import argparse
import platform
import sys
import traceback
from pathlib import Path


def _check_input_pdf(path: Path, password: str | None = None) -> None:
    """Validate that the input file exists and is a valid PDF."""
    if not path.exists():
        _error(f"file '{path}' not found")
    try:
        from pypdf import PdfReader
        reader = PdfReader(path)
        # Always attempt decryption with the supplied password (or empty string):
        # permission-encrypted files with an empty user password open this way,
        # matching poppler. Only a genuine, unmet user password fails here.
        if reader.is_encrypted and not reader.decrypt(password or ""):
            if password:
                _error(f"incorrect password for '{path}'")
            _error(f"'{path}' is encrypted (use --password)")
    except Exception as e:
        if "encrypted" in str(e).lower() or "password" in str(e).lower():
            raise
        _error(f"'{path}' is not a valid PDF")


def _error(msg: str) -> None:
    print(f"Error: {msg}", file=sys.stderr)
    sys.exit(1)


def main() -> None:
    if platform.system() == "Windows":
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="pdf", description="PDF -> markdown decoder")
    parser.add_argument("--password", help="Password for encrypted PDFs")
    subs = parser.add_subparsers(dest="command", required=True)

    p = subs.add_parser("to-md", help="PDF to Markdown")
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", help="Output file (default: stdout)")
    p.add_argument("--pages", help="Page range (e.g. 1-3,5)")
    p.add_argument("--page-markers", action=argparse.BooleanOptionalAction, default=True,
                   help="Insert <!-- pdf-page: N --> HTML comment markers at page boundaries (default: on)")
    p.add_argument("--no-ocr", action="store_true",
                   help="Disable pymupdf4llm's automatic OCR; read only the native text layer "
                        "(fast/clean on born-digital PDFs; yields ~nothing on scanned/image-only PDFs)")

    args = parser.parse_args()

    try:
        _dispatch(args)
    except SystemExit:
        raise
    except ValueError as e:
        _error(str(e))
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        _error(str(e))


def _dispatch(args: argparse.Namespace) -> None:
    match args.command:
        case "to-md":
            from .to_md import _IMAGE_EXTS, run_to_md
            # Image inputs are converted to PDF inside run_to_md; skip the
            # PDF-validity gate for them (still error if the file is missing).
            if args.input.suffix.lower() in _IMAGE_EXTS:
                if not args.input.exists():
                    _error(f"file '{args.input}' not found")
            else:
                _check_input_pdf(args.input, args.password)
            run_to_md(args.input, args.password, args.output, args.pages, args.page_markers, args.no_ocr)
