"""discover() include (--filter) and exclude (--exclude) regexes.

`pattern` keeps matching paths; `exclude` drops matching paths and applies after `pattern`.
A path matching both is excluded.
"""
from __future__ import annotations

from ekg.orchestrate.drivers import discover


def _corpus(root):
    # mimic a two-source layout: json records and pdfs, across waves
    (root / "ctgov").mkdir(parents=True, exist_ok=True)
    (root / "fda").mkdir(parents=True, exist_ok=True)
    names = [
        "ctgov/NCT001_W16.json",
        "ctgov/NCT002_W17.json",
        "fda/drug__NDA1__Label__s003_W16.pdf",
        "fda/drug__NDA1__Letter__ltr_W16.pdf",
        "fda/drug__NDA1__Review__rev_W17.pdf",
    ]
    for n in names:
        (root / n).write_text("x", encoding="utf-8")
    return names


def test_no_filters_returns_all(tmp_path):
    _corpus(tmp_path)
    assert len(discover(tmp_path)) == 5


def test_pattern_keeps_matching(tmp_path):
    _corpus(tmp_path)
    got = {p.name for p in discover(tmp_path, pattern=r"_W16")}
    assert got == {"NCT001_W16.json", "drug__NDA1__Label__s003_W16.pdf", "drug__NDA1__Letter__ltr_W16.pdf"}


def test_exclude_drops_matching(tmp_path):
    _corpus(tmp_path)
    got = {p.name for p in discover(tmp_path, exclude=r"__Label__")}
    # every non-Label file kept; the Label PDF dropped
    assert "drug__NDA1__Label__s003_W16.pdf" not in got
    assert "drug__NDA1__Letter__ltr_W16.pdf" in got
    assert "NCT001_W16.json" in got
    assert len(got) == 4


def test_pattern_and_exclude_compose(tmp_path):
    _corpus(tmp_path)
    # keep W16 and drop Label: the W16 Label is excluded even though it matches the pattern
    got = {p.name for p in discover(tmp_path, pattern=r"_W16", exclude=r"__Label__")}
    assert got == {"NCT001_W16.json", "drug__NDA1__Letter__ltr_W16.pdf"}


def test_exclude_none_is_noop(tmp_path):
    _corpus(tmp_path)
    assert len(discover(tmp_path, exclude=None)) == 5  # default no-op
