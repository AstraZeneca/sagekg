"""A UTF-16 text table (a byte-order mark first, as Excel's "Unicode text" and some audit-trail
exports write it) decodes; a UTF-8 one reads exactly as before."""

from __future__ import annotations

import subprocess
import sys

import pytest

pytest.importorskip("pandas")

_ROWS = "Date,User,Action\n2024-10-15,J. Doe,Approved plan\n"


def _to_md(path) -> str:
    r = subprocess.run([sys.executable, "-m", "ekg.decoders.spreadsheet", "to-md", str(path)],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-be"])
def test_a_utf16_csv_decodes(tmp_path, encoding):
    p = tmp_path / "audit.csv"
    bom = b"\xff\xfe" if encoding == "utf-16" else b"\xfe\xff"
    p.write_bytes((bom if encoding == "utf-16-be" else b"") + _ROWS.encode(encoding))
    assert p.read_bytes()[:2] == bom
    out = _to_md(p)
    assert "Approved plan" in out and "J. Doe" in out


def test_a_utf8_csv_reads_as_before(tmp_path):
    from ekg.decoders.spreadsheet.common import _text_encoding

    p = tmp_path / "plain.csv"
    p.write_text(_ROWS, encoding="utf-8")
    assert _text_encoding(p) is None
    assert "Approved plan" in _to_md(p)


_TAB_ROWS = 'Date\t"User"\t"Action"\n2024-10-15\t"Doe, J."\t"Approved, final"\n2024-10-16\t"A. Roe"\t"Signed"\n'


@pytest.mark.parametrize("rows", [_TAB_ROWS, _TAB_ROWS.replace(", ", " ")], ids=["commas", "no-commas"])
def test_a_utf16_tab_separated_csv_splits_into_columns(tmp_path, rows):
    p = tmp_path / "audit.csv"
    p.write_bytes(rows.encode("utf-16"))
    out = _to_md(p)
    assert "| Date | User | Action |" in out and "\t" not in out


def test_a_utf16_one_column_table_stays_one_column(tmp_path):
    p = tmp_path / "notes.csv"
    p.write_bytes("Note\nfirst entry\nsecond entry\n".encode("utf-16"))
    assert "| Note |\n| --- |\n| first entry |" in _to_md(p)


def test_a_utf8_semicolon_csv_reads_as_before(tmp_path):
    """Delimiter detection is UTF-16 only: a UTF-8 file's decoded text, and so its cache key, holds."""
    p = tmp_path / "eu.csv"
    p.write_text("Date;User\n2024-10-15;J. Doe\n", encoding="utf-8")
    assert "| Date;User |" in _to_md(p)
