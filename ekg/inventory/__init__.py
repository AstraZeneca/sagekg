"""`sagekg inventory`: what is under a source folder, before anything reads it.

A helper, not a stage: it walks a folder once with `stat` (no file is opened, no model call) and
writes an interactive offline HTML page that keeps the folder's own tree, with each folder's files,
sizes, types, dates and decode status: decodable or not before decode, and what decode recorded
when given a project's store (read-only). See `docs/inventory.md`.
"""

from __future__ import annotations

import json
from pathlib import Path

from .scan import EXT_CAT, STATUS_AFTER, STATUS_BEFORE, scan

_TEMPLATE = Path(__file__).with_name("template.html")


def human(b: float) -> str:
    """Bytes in decimal units (1 GB = 10^9 bytes)."""
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if b < 1000 or unit == "TB":
            return f"{b:.0f} {unit}" if unit == "B" else f"{b:.1f} {unit}"
        b /= 1000
    return f"{b:.1f} PB"


def summary_text(payload: dict, *, top: int = 30, types: int = 20) -> str:
    """The plain-text summary: totals, the top-level folders by size, the types by size."""
    m, t, dirs = payload["meta"], payload["meta"]["totals"], payload["dirs"]
    out = ([f"Name:    {m['name']}"] if m.get("name") else []) + [f"Source:  {m['root']}",
           f"Scanned: {m['scanned_at_utc']} in {m['elapsed_s']} s",
           f"Total:   {human(t['bytes'])} in {t['files']:,} files, {t['folders']:,} folders, "
           f"max depth {t['max_depth']}",
           f"Flags:   {t['errors']} unreadable, {t['symlinks']} symlinks, {t['hidden']} hidden, "
           f"{t['empty']} empty files, {t['empty_folders']} folders with no files"]
    dec = t.get("decode") or {}
    if dec:
        order = STATUS_AFTER if "store" in m.get("decode_basis", {}) else STATUS_BEFORE
        out.append("Decode:  " + ", ".join(f"{dec[k][0]:,} {k.replace('_', ' ')} ({human(dec[k][1])})"
                                          for k in order if k in dec))
    out.append("")
    kids = sorted((r for r in dirs if r[1] == 0), key=lambda r: -r[6])
    out.append(f"{'Top-level folder':48} {'size':>10} {'files':>10} {'folders':>8}")
    out += [f"{r[0][:48]:48} {human(r[6]):>10} {r[5]:>10,} {r[7]:>8,}" for r in kids[:top]]
    if len(kids) > top:
        out.append(f"... and {len(kids) - top} more")
    out.append(f"{'(files directly in the source)':48} {human(dirs[0][4]):>10} {dirs[0][3]:>10,}")
    out += ["", f"{'Type':12} {'category':12} {'files':>10} {'size':>10} {'% size':>7}"]
    tb = max(t["bytes"], 1)
    for e, (n, b) in sorted(payload["ext_total"].items(), key=lambda kv: -kv[1][1])[:types]:
        out.append(f"{e:12} {EXT_CAT.get(e, 'other'):12} {n:>10,} {human(b):>10} {100 * b / tb:>6.1f}%")
    return "\n".join(out)


def render_html(payload: dict) -> str:
    """The page: the template with the payload inlined (a `</` in a name cannot close the script)."""
    blob = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    return _TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", blob)


def file_names(name: str) -> dict[str, str]:
    """The three files written for a source called `name`."""
    return {"report": f"inventory_report_{name}.html", "data": f"inventory_data_{name}.json",
            "summary": f"inventory_summary_{name}.txt"}


def write_payload(payload: dict, out_dir: str | Path, name: str) -> tuple[Path, str]:
    """Write the page, the data and the summary for `payload` into `out_dir`, named after `name`.
    Returns the page's path and the summary text."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = file_names(name)
    (out / names["data"]).write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
                                     encoding="utf-8")
    (out / names["report"]).write_text(render_html(payload), encoding="utf-8")
    text = summary_text(payload)
    (out / names["summary"]).write_text(text + "\n", encoding="utf-8")
    return out / names["report"], text


def write_inventory(source: str | Path, out_dir: str | Path, *, files_per_dir: int = 25,
                    excludes: list[str] | None = None, name: str | None = None,
                    store: str | Path | None = None) -> tuple[Path, str]:
    """Scan `source` and write its page, data and summary into `out_dir`, named after `name` (a
    project name, which also heads the page) or else the source folder (`inventory_report_<name>.html`,
    ...). `store` (a project's store.sqlite) adds each file's decode status. Returns the page's path
    and the summary text."""
    payload = scan(source, files_per_dir=files_per_dir, excludes=excludes, store=store)
    if name:
        payload["meta"]["name"] = name
    return write_payload(payload, out_dir, name or Path(payload["meta"]["root"]).name or "root")


__all__ = ["file_names", "human", "render_html", "scan", "summary_text", "write_inventory", "write_payload"]
