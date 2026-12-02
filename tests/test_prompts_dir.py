"""Prompts load from the installed package when there is one, else from the source checkout."""

from __future__ import annotations

from ekg import prompts_dir as pd


def test_a_checkout_reads_the_repository_prompts():
    assert (pd.prompts_dir() / "extract" / "_generic.md").is_file()
    assert (pd.prompts_dir() / "generate" / "page.md").is_file()


def test_the_packaged_copy_wins_when_present(tmp_path, monkeypatch):
    packaged = tmp_path / "ekg" / "prompts"
    packaged.mkdir(parents=True)
    monkeypatch.setattr(pd, "_PACKAGED", packaged)
    assert pd.prompts_dir() == packaged


def test_the_wheel_carries_the_prompts():
    import tomllib
    from pathlib import Path

    cfg = tomllib.loads((Path(pd.__file__).parents[1] / "pyproject.toml").read_text())
    assert cfg["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"] == {"prompts": "ekg/prompts"}
