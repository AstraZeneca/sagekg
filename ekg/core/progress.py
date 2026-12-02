"""Progress lines and one-line error text, shared by the stages so their logs read alike."""

from __future__ import annotations

import logging
import re


def heartbeat(log: logging.Logger, stage: str, unit: str, done: int, total: int, line: str) -> None:
    """Log `<stage>: done/total <unit> — <line>` at INFO every 1% of `total`, and at the end."""
    step = max(1, total // 100)
    if done % step == 0 or done == total:
        log.info("%s: %d/%d %s — %s", stage, done, total, unit, line)


def one_line(text: object, limit: int = 200) -> str:
    """`text` on one line (whitespace runs collapsed), cut to `limit` characters, so a warning that
    quotes an error stays one grep-able line."""
    flat = re.sub(r"\s+", " ", str(text)).strip()
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"
