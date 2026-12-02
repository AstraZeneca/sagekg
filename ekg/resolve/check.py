"""`sagekg vocab check`: is a vocabulary or document-type catalogue CSV well formed?

Reads the file the way `parsers.parse_csv` does and reports what would make it load wrongly or
not at all. Changes nothing.
"""

from __future__ import annotations

import csv
from pathlib import Path

#: Columns `parse_csv` reads; only `id` is required.
COLUMNS = ("id", "label", "synonyms", "definition", "parents")


def check_catalogue(path: str | Path) -> tuple[list[str], int]:
    """`(problems, n_rows)` for one CSV. An empty list means it loads as written."""
    path = Path(path)
    if not path.is_file():
        return [f"{path} does not exist"], 0
    problems: list[str] = []
    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            header = list(reader.fieldnames or [])
            rows = list(reader)
    except UnicodeDecodeError as exc:
        return [f"not UTF-8 ({exc.reason} at byte {exc.start})"], 0
    if "id" not in header:
        return [f"no `id` column (header: {', '.join(header) or 'empty'})"], len(rows)
    unknown = [h for h in header if h not in COLUMNS]
    if unknown:
        problems.append(f"columns not read: {', '.join(unknown)} (read: {', '.join(COLUMNS)})")
    if "label" not in header:
        problems.append("no `label` column: each id is its own label")
    ids: dict[str, int] = {}
    for i, r in enumerate(rows, 2):
        rid = (r.get("id") or "").strip()
        if not rid:
            problems.append(f"line {i}: empty id")
            continue
        if rid in ids:
            problems.append(f"line {i}: id {rid!r} repeats line {ids[rid]}")
        else:
            ids[rid] = i
    parents: dict[str, list[str]] = {}
    for r in rows:   # a repeated id keeps the parents of every row that names it
        parents.setdefault((r.get("id") or "").strip(), []).extend(
            p.strip() for p in (r.get("parents") or "").split("|") if p.strip())
    for rid, ps in parents.items():
        for p in ps:
            if p not in ids:
                problems.append(f"id {rid!r}: parent {p!r} is not an id in this file")
    # A cycle: walking parents from an id comes back to it.
    for start in parents:
        seen, stack = set(), list(parents.get(start, []))
        while stack:
            x = stack.pop()
            if x == start:
                problems.append(f"id {start!r} is its own ancestor")
                break
            if x in seen:
                continue
            seen.add(x)
            stack.extend(parents.get(x, []))
    return problems, len(rows)
