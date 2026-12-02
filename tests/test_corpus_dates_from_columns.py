"""The corpus date manifest from a date column of the corpus's tabular documents
(`redate --from-columns`)."""

from __future__ import annotations

import csv
import json
from datetime import date, datetime
from pathlib import Path

import pytest

from ekg.temporal.corpus_dates import corpus_date, manifest_path
from ekg.temporal.from_columns import (as_manifest, date_from_columns, manifest_rows,
                                       parse_cell_date, write_manifest)


def _csv(path, header, *rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for row in rows:
            w.writerow(row)
    return path


def _write(root, columns, role=None, force=False):
    rows, counts = manifest_rows(root, sorted(root.iterdir()), columns, role=role)
    return write_manifest(root, rows, force=force), counts


@pytest.mark.parametrize("cell,expected", [
    ("Fri, 24 Jul 2026 15:02:25 +0000", date(2026, 7, 24)),
    ("Fri, 24 Jul 2026 23:30:00 -0500", date(2026, 7, 24)),   # the day the cell states
    ("2026-07-27T22:34:02.624454", date(2026, 7, 27)),
    ("2026-07-27", date(2026, 7, 27)),
    (date(2026, 7, 27), date(2026, 7, 27)),
    (datetime(2026, 7, 27, 9, 30), date(2026, 7, 27)),
    (45678, None), ("45678", None),                          # a number is not a date
    ("", None), (None, None), ("not a date", None),
    ("The filing date is set for Feb 09, 2027", None),       # a sentence is not read
])
def test_a_cell_is_read_only_when_it_is_a_date(cell, expected):
    assert parse_cell_date(cell) == expected


def test_column_order_is_precedence_and_names_match_in_any_case(tmp_path):
    f = _csv(tmp_path / "a.csv", ["Sent", "Updated"], ["Fri, 24 Jul 2026 15:02:25 +0000", "2026-09-01"])
    assert date_from_columns(f, ["SENT", "UPDATED"])[0] == date(2026, 7, 24)
    assert date_from_columns(f, ["updated", "sent"])[0] == date(2026, 9, 1)
    assert date_from_columns(f, ["missing"])[0] is None


def test_the_earliest_date_by_default_the_latest_for_updated_at(tmp_path):
    f = _csv(tmp_path / "a.csv", ["D"], ["2026-01-02"], ["2026-03-04"])
    assert date_from_columns(f, ["D"]) == (date(2026, 1, 2), True)
    assert date_from_columns(f, ["D"], latest=True) == (date(2026, 3, 4), True)
    rows, counts = manifest_rows(tmp_path, [f], ["D"], role="updated_at")
    assert rows[0]["start"] == "2026-03-04" and counts["rows_disagree"] == 1


def test_the_rows_feed_corpus_date_and_a_non_tabular_file_is_passed_over(tmp_path):
    _csv(tmp_path / "one.csv", ["D"], ["Fri, 24 Jul 2026 15:02:25 +0000"])
    _csv(tmp_path / "two.csv", ["D"], ["nothing here"])
    (tmp_path / "deck.pptx").write_bytes(b"not a table")
    dest, counts = _write(tmp_path, ["D"], role="sent_at")
    assert counts == {"tabular": 2, "dated": 1, "undated": 1, "unreadable": 0, "rows_disagree": 0}
    v = corpus_date(tmp_path, "one.csv")
    assert v.start == date(2026, 7, 24) and v.role.value == "sent_at" and v.source.value == "corpus"
    assert corpus_date(tmp_path, "two.csv") is None
    assert not list(tmp_path.glob("*.tmp"))                    # the write leaves no temporary file


def test_in_memory_rows_match_what_the_manifest_would_give(tmp_path):
    _csv(tmp_path / "a.csv", ["D"], ["2026-01-02"])
    rows, _ = manifest_rows(tmp_path, [tmp_path / "a.csv"], ["D"], role="sent_at")
    assert as_manifest(rows)["a.csv"].start == date(2026, 1, 2)
    assert not manifest_path(tmp_path).exists()                # building rows writes nothing


def test_an_existing_manifest_is_kept_without_force(tmp_path):
    dest = manifest_path(tmp_path)
    dest.write_text(json.dumps({"rel_path": "a.csv", "start": "1999-01-01"}) + "\n")
    _csv(tmp_path / "a.csv", ["D"], ["2026-01-02"])
    with pytest.raises(FileExistsError):
        _write(tmp_path, ["D"])
    assert corpus_date(tmp_path, "a.csv").start == date(1999, 1, 1)
    _write(tmp_path, ["D"], force=True)
    assert corpus_date(tmp_path, "a.csv").start == date(2026, 1, 2)


def test_no_dates_writes_no_manifest(tmp_path):
    _csv(tmp_path / "a.csv", ["D"], ["n/a"])
    dest, counts = _write(tmp_path, ["D"])
    assert dest is None and not manifest_path(tmp_path).exists() and counts["undated"] == 1


def test_the_manifest_goes_where_ekg_corpus_dates_points(tmp_path, monkeypatch):
    elsewhere = tmp_path / "manifests" / "dates.jsonl"
    elsewhere.parent.mkdir()
    monkeypatch.setenv("EKG_CORPUS_DATES", str(elsewhere))
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _csv(corpus / "a.csv", ["D"], ["2026-01-02"])
    dest, _ = _write(corpus, ["D"])
    assert dest == elsewhere and elsewhere.exists() and not (corpus / "_dates.jsonl").exists()


def test_an_unknown_role_is_refused(tmp_path):
    _csv(tmp_path / "a.csv", ["D"], ["2026-01-02"])
    with pytest.raises(ValueError, match="unknown date role"):
        manifest_rows(tmp_path, [tmp_path / "a.csv"], ["D"], role="sent")


def test_an_excel_date_cell_is_read(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Posted", "Count"])
    ws.append([datetime(2026, 5, 6, 10, 0), 45678])
    wb.save(tmp_path / "a.xlsx")
    assert date_from_columns(tmp_path / "a.xlsx", ["posted"])[0] == date(2026, 5, 6)
    assert date_from_columns(tmp_path / "a.xlsx", ["count"])[0] is None


def test_redate_without_apply_uses_the_rows_and_writes_no_manifest(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ekg import cli
    proj = SimpleNamespace(sources_dir=tmp_path)
    _csv(tmp_path / "a.csv", ["D"], ["2026-01-02"])
    monkeypatch.setattr("ekg.orchestrate.drivers.discover", lambda root: sorted(Path(root).iterdir()))
    args = SimpleNamespace(from_columns="D", date_role="sent_at", force=False, apply=False)
    dates = cli._redate_dates_from_columns(args, proj)
    assert dates["a.csv"].start == date(2026, 1, 2) and not manifest_path(tmp_path).exists()
    dates = cli._redate_dates_from_columns(SimpleNamespace(**{**vars(args), "apply": True}), proj)
    assert manifest_path(tmp_path).exists()
    from ekg.orchestrate.errors import ConfigurationError
    with pytest.raises(ConfigurationError, match="--force"):
        cli._redate_dates_from_columns(args, proj)


def test_a_remote_corpus_is_refused(monkeypatch):
    from types import SimpleNamespace

    from ekg import cli
    from ekg.orchestrate.errors import ConfigurationError
    monkeypatch.setattr("ekg.decode.provider.is_remote", lambda p: True)
    with pytest.raises(ConfigurationError, match="remote corpus"):
        cli._redate_dates_from_columns(SimpleNamespace(from_columns="D", date_role=None, force=False,
                                                       apply=False), SimpleNamespace(sources_dir="x"))


