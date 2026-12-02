"""The machine-readable result of a stage command (`--result-json FILE`).

One JSON object per command, the same shape for every stage and for `run`, written when the command
ends, including when it stops on a configuration error:

  * `outcome`: `ok`, `refused` (rows the command declined), `usage_error` (flags that do not go
    together), `aborted` (the systemic-failure breaker stopped a stage) or `config_error`;
    `exit_code` matches the process's (`errors.EXIT_*`);
  * `stages`: per stage run, its report's counts (per-item detail is left out: harmonize's clusters,
    lint's finding lists, coverage residue; an id list longer than `_LIST_CAP` is cut, with its total);
  * `journal`: journal rows written while the command ran, by `stage/status[:reason]`;
  * `usage`: LLM usage recorded under the command's run label, by stage.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from pydantic import BaseModel

SCHEMA = "ekg-result/1"
#: Longest id list kept in a stage summary; a longer one is cut, and its total recorded.
_LIST_CAP = 100


def summarize(report: Any) -> dict:
    """A report's counts and flags, without its per-item detail."""
    if isinstance(report, BaseModel):
        data = report.model_dump(mode="json")
    elif isinstance(report, dict):
        data = dict(report)
    else:
        data = dict(vars(report))
    if "clusters" in data:  # harmonize: the proposals go to --proposals-out, not here
        data.pop("clusters")
        for name in ("auto_mergeable", "needs_review", "failed", "refused", "adjudicated"):
            if hasattr(report, name):
                data[name] = getattr(report, name)
    if isinstance(data.get("findings"), dict):  # lint: how many of each finding
        data["findings"] = {k: (len(v) if isinstance(v, list) else v)
                            for k, v in data["findings"].items()}
    if isinstance(data.get("source_coverage"), dict):
        data["source_coverage"].pop("residue", None)
    for key, value in list(data.items()):
        if isinstance(value, list) and len(value) > _LIST_CAP:
            data[key] = value[:_LIST_CAP]
            data[f"{key}_total"] = len(value)
    return data


def _store_counts(store: Path, since: datetime, run_label: str | None) -> tuple[dict, list]:
    if not store.is_file():
        return {}, []
    conn = sqlite3.connect(f"file:{quote(str(store))}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        journal = {
            f"{r['stage']}/{r['status']}" + (f":{r['reason']}" if r["reason"] else ""): r["n"]
            for r in conn.execute(
                "SELECT stage, status, reason, COUNT(*) AS n FROM journal "
                "WHERE julianday(updated_at) >= julianday(?) GROUP BY stage, status, reason "
                "ORDER BY stage, status, reason", (since.isoformat(),))
        }
        usage = [dict(r) for r in conn.execute(
            "SELECT stage, COUNT(*) AS units, SUM(n_calls) AS calls, "
            "SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens, "
            "SUM(cache_read_tokens) AS cache_read_tokens, "
            "SUM(cache_creation_tokens) AS cache_creation_tokens, "
            "SUM(duration_api_ms) AS duration_api_ms "
            "FROM llm_usage WHERE run_label=? GROUP BY stage ORDER BY stage", (run_label,))
        ] if run_label else []
    except sqlite3.Error:  # an older store without a table: the counts are simply absent
        return {}, []
    finally:
        conn.close()
    return journal, usage


def write_result(path: str | Path, *, command: str, project: str | None, run_label: str | None,
                 outcome: str, exit_code: int, started_at: datetime, ended_at: datetime,
                 stages: list[tuple[str, Any]], store: Path | None, message: str | None = None) -> Path:
    """Write the command's result to `path`, atomically. Returns the path."""
    journal, usage = _store_counts(store, started_at, run_label) if store else ({}, [])
    result = {
        "schema": SCHEMA,
        "command": command,
        "project": project,
        "run_label": run_label,
        "outcome": outcome,
        "exit_code": exit_code,
        "message": message,
        "started_at": started_at.isoformat(),
        "ended_at": ended_at.isoformat(),
        "stages": [{"stage": name, "aborted": bool(getattr(report, "aborted", False)),
                    "report": summarize(report)} for name, report in stages],
        "journal": journal,
        "usage": usage,
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    staged = out.with_name(out.name + ".tmp")
    staged.write_text(json.dumps(result, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    staged.replace(out)
    return out
