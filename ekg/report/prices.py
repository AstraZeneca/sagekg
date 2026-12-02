"""Prices, in US dollars per million tokens, for the report's cost panel.

The engine holds no prices: they change, and they differ by provider. A prices file gives them,
named by `sagekg report --prices FILE` or, for every report including the one a stage writes when
it ends, by `EKG_PRICES`. Without one the report counts tokens and prices nothing.

The file is JSON. Each key is a substring of a model id, so a gateway id
(`us.anthropic.claude-haiku-4-5-20251001-v1:0`) finds the row `claude-haiku-4-5`; the longest
matching key wins. A row is `{"input":, "output":, "cache_read":, "cache_write":}` or
`[input, output]`; a key starting with `_` is a note. A model with no row, or with cache tokens
and no cache price, shows tokens but no dollars.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

#: The variable naming the prices file when `--prices` is not given.
PRICES_ENV = "EKG_PRICES"

Price = tuple[float, float, float | None, float | None]


def prices_path(path: str | Path | None = None) -> str | None:
    """The prices file to use: `path`, else `$EKG_PRICES`, else None."""
    return str(path) if path else (os.environ.get(PRICES_ENV) or None)


def _opt(v) -> float | None:
    return None if v is None else float(v)


def load_prices(path: str | Path | None) -> dict[str, Price]:
    """The rows of a prices file, `(input, output, cache read, cache write)` per key; empty
    without a file."""
    if not path:
        return {}
    table: dict[str, Price] = {}
    for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict):
            table[k] = (float(v["input"]), float(v["output"]), _opt(v.get("cache_read")),
                        _opt(v.get("cache_write")))
        else:
            table[k] = (float(v[0]), float(v[1]), None, None)
    return table


def price_basis(path: str | Path | None) -> str | None:
    """How the report names the prices it used; None without a prices file."""
    return "the rates listed in the cost tab" if path else None


def price_of(model: str, table: dict) -> Price | None:
    hits = [k for k in table if k in (model or "")]
    return table[max(hits, key=len)] if hits else None


def cost(model: str, *, tokens_in: int, cache_read: int, cache_write: int, tokens_out: int,
         table: dict) -> float | None:
    p = price_of(model, table)
    if p is None:
        return None
    pin, pout, pread, pwrite = p
    if (cache_read and pread is None) or (cache_write and pwrite is None):
        return None
    return (tokens_in * pin + cache_read * (pread or 0) + cache_write * (pwrite or 0)
            + tokens_out * pout) / 1e6
