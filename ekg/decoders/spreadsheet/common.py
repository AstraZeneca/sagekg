"""Shared utilities for the spreadsheet decoder."""
import csv
from enum import Enum
from pathlib import Path

import pandas as pd


class FileFormat(str, Enum):
    CSV = "csv"
    TSV = "tsv"
    TXT = "txt"
    XLSX = "xlsx"


def check_file_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"file not found: {path}")


def detect_format(path: Path) -> FileFormat:
    suffix = path.suffix.lower()
    match suffix:
        case ".xlsx" | ".xlsm":
            return FileFormat.XLSX
        case ".csv":
            return FileFormat.CSV
        case ".tsv":
            return FileFormat.TSV
        case ".txt":
            return FileFormat.TXT
        case _:
            raise ValueError(f"unsupported format '{suffix}'. Supported: .xlsx, .xlsm, .csv, .tsv, .txt")


def _text_encoding(path: Path) -> str | None:
    """`utf-16` for a text table that starts with a UTF-16 byte-order mark (Excel's "Unicode text"
    and some audit-trail exports), else None: pandas' UTF-8 default."""
    with path.open("rb") as fh:
        head = fh.read(2)
    return "utf-16" if head in (b"\xff\xfe", b"\xfe\xff") else None


def _utf16_delimiter(path: Path, default: str) -> str:
    """The delimiter of a UTF-16 text table, read from its first 64 KiB: Excel's "Unicode text"
    export is tab-separated whatever the file's extension. `default` when the sample shows no
    consistent `,` `\\t` `;` or `|` (a one-column table)."""
    with path.open(encoding="utf-16", errors="replace", newline="") as fh:
        sample = fh.read(64 * 1024)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t;|").delimiter
    except csv.Error:
        return default


def _read_text_table(path: Path, default_sep: str) -> pd.DataFrame:
    """A CSV/TSV/TXT table. A UTF-8 file reads with `default_sep`; a UTF-16
    file reads with the delimiter its content shows."""
    encoding = _text_encoding(path)
    sep = _utf16_delimiter(path, default_sep) if encoding else default_sep
    return pd.read_csv(path, sep=sep, encoding=encoding)


def load_dataframe(file_path: str, sheet_name: str | None = None) -> pd.DataFrame:
    """Load any supported file as a pandas DataFrame."""
    path = Path(file_path)
    check_file_exists(path)
    fmt = detect_format(path)
    match fmt:
        case FileFormat.XLSX:
            kwargs = {"sheet_name": sheet_name} if sheet_name else {}
            return pd.read_excel(path, **kwargs)
        case FileFormat.CSV:
            return _read_text_table(path, ",")
        case FileFormat.TSV | FileFormat.TXT:
            return _read_text_table(path, "\t")
