"""CLI entry point: the `to-md` subcommand."""
import argparse

from .to_md import run_to_md


def main() -> None:
    parser = argparse.ArgumentParser(prog='spreadsheet', description='Spreadsheet -> markdown decoder (supports .xlsx, .xlsm, .csv, .tsv, .txt)')
    subs = parser.add_subparsers(dest='command', required=True)

    p = subs.add_parser('to-md', help='Convert spreadsheet to Markdown (one ## per sheet)')
    p.add_argument('file')
    p.add_argument('-o', '--output', help='Output file (default: stdout)')
    p.add_argument('--sheet', help='Only convert this sheet (xlsx only)')
    p.add_argument('--sheet-markers', action=argparse.BooleanOptionalAction, default=True,
                   help='Insert <!-- xlsx-sheet: name --> comments at sheet boundaries (default: on)')

    args = parser.parse_args()
    commands = {
        'to-md': run_to_md,
    }
    commands[args.command](args)
