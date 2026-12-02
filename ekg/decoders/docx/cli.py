"""CLI entry point: the `to-md` subcommand, dispatch, error handling."""

import argparse
import platform
import sys
import traceback
from pathlib import Path

from .common import check_input_docx, error


def main() -> None:
    if platform.system() == "Windows":
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="docx", description="Word (.docx) -> markdown decoder")
    parser.add_argument("--verbose", action="store_true", help="Show full error details")
    subs = parser.add_subparsers(dest="command", required=True)

    p = subs.add_parser("to-md", help="DOCX to Markdown")
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", help="Output file (default: stdout)")

    args = parser.parse_args()

    try:
        _dispatch(args)
    except SystemExit:
        raise
    except ValueError as e:
        error(str(e))
    except Exception as e:
        if args.verbose:
            traceback.print_exc(file=sys.stderr)
        error(str(e))


def _dispatch(args: argparse.Namespace) -> None:
    match args.command:
        case "to-md":
            from .to_md import run_to_md
            check_input_docx(args.input)
            run_to_md(args.input, args.output)
