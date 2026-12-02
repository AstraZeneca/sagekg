"""`--filter @FILE` keeps exactly the corpus-relative paths the file lists."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ekg.cli import _discover, _paths_file_regex


def test_listed_paths_and_nothing_else(tmp_path):
    src = tmp_path / "src"
    for rel in ("a/x (1).pdf", "a/x (1).pdf.bak", "b/y+z.docx", "c/w.txt"):
        f = src / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("t")
    listing = tmp_path / "keep.txt"
    listing.write_text("# recovered docs\na/x (1).pdf\n\nb/y+z.docx\n")
    got = _discover(SimpleNamespace(sources_dir=src), f"@{listing}")
    assert sorted(str(p.relative_to(src)) for p in got) == ["a/x (1).pdf", "b/y+z.docx"]


def test_an_empty_list_is_refused(tmp_path):
    listing = tmp_path / "keep.txt"
    listing.write_text("# nothing\n\n")
    with pytest.raises(SystemExit):
        _paths_file_regex(str(listing))
