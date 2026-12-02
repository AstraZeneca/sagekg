"""CLI entry point: the `to-md` subcommand."""
import argparse

from .to_md import run_to_md


def main() -> None:
    parser = argparse.ArgumentParser(prog='pptx', description='PowerPoint -> markdown decoder')
    subs = parser.add_subparsers(dest='command', required=True)

    # --- to-md ---
    p = subs.add_parser('to-md', help='Convert PPTX to Markdown (single stream, one ## per slide)')
    p.add_argument('input', help='Input PPTX file')
    p.add_argument('-o', '--output', help='Output file (default: stdout)')
    p.add_argument('--slide-markers', action=argparse.BooleanOptionalAction, default=True,
                   help='Insert <!-- pptx-slide: N --> comments at slide boundaries (default: on)')

    args = parser.parse_args()
    commands = {
        'to-md': run_to_md,
    }

    commands[args.command](args)
