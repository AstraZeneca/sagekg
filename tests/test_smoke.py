"""Smoke test: the package imports and the CLI entry point runs."""

from ekg.cli import main


def test_cli_runs():
    # No subcommand -> prints help and exits cleanly.
    assert main([]) == 0
