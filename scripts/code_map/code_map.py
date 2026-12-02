"""Build the code map: an interactive HTML page of how the engine is wired, read from its source.

Python's own parser reads `ekg/` (nothing is imported or run). The page has four views:

  * Code connections: one box per part (a package, a top-level module, or modules a
    `docs/code_map.toml` entry names in `modules`, such as a helper command inside a package); a
    line when one part imports another, runs it as a program (`python -m ekg.x`) or imports it by
    name.
  * Data flow: the store tables (and the decoded-text files) each part writes and reads, from its
    calls on a store object, its own SQL, and the decoded-text read/write functions.
  * Follow one document: the hand-written story in `docs/code_map.toml`.
  * What changed: parts, connections, data flows, files and functions that differ from a base
    commit (`--base`, default the commit before HEAD). A removed part is a change, not an error.

The only hand-written text is in `docs/code_map.toml`. When it is behind the code (a part or table
with no description, an entry for something that is gone), the map still builds and says so in a
warning. The build fails only when the map cannot be built.

Usage:  python3 scripts/code_map/code_map.py [--base REV] [--out FILE]
Exit:   0 built (with or without warnings), 1 not built.
Under GitHub Actions, warnings and errors also print as annotations and a summary is written to
the run page.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from collections import Counter, defaultdict
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TEXT = REPO / "docs" / "code_map.toml"
#: The repository's file links: `REPO_URL` in ekg/__init__.py, read as text (the workflow installs
#: no packages, so `ekg` is not imported).
_URL = re.search(r'^REPO_URL = "([^"]+)"', (REPO / "ekg" / "__init__.py").read_text(encoding="utf-8"), re.M)
if not _URL:
    raise SystemExit("code map: REPO_URL not found in ekg/__init__.py")
GITHUB = _URL.group(1) + "/blob/main/"
COLS = 6
UNSORTED = "Unsorted: no description yet"
FOLDER = "decoded_text"           # the decoded-text files: not a table, shown with the tables

SQLISH = re.compile(r"\b(SELECT|INSERT|UPDATE|DELETE|REPLACE)\b")
W_SQL = re.compile(r"\b(?:INSERT(?:\s+OR\s+\w+)?\s+INTO|UPDATE(?:\s+OR\s+\w+)?|DELETE\s+FROM|REPLACE\s+INTO)\s+\"?(\w+)",
                   re.IGNORECASE)
R_SQL = re.compile(r"\b(?:FROM|JOIN)\s+\"?(\w+)", re.IGNORECASE)
#: The package folder the map reads.
PACKAGES = ("ekg",)
MODULE_NAME = re.compile(r"^ekg\.(\w+)")
TIER = re.compile(r"""(?:tier\s*[:=]\s*(?:str\s*=\s*)?|resolve_model\(|RETRY_TIER\s*=\s*)["']([A-Z]+)["']""")

WARNINGS: list[str] = []


def warn(msg: str) -> None:
    WARNINGS.append(msg)


def carved(text: dict) -> dict[str, str]:
    """Module path under `ekg/` (e.g. `temporal/redate.py`) -> the part the toml gives it."""
    return {m: k for k, e in text.get("parts", {}).items() for m in e.get("modules", [])}


def part_of(pkg: Path, p: Path, carve: dict[str, str] | None = None) -> str:
    rel = p.relative_to(pkg)
    if carve and rel.as_posix() in carve:
        return carve[rel.as_posix()]
    return rel.parts[0] if len(rel.parts) > 1 else rel.stem


def owner(mod: list[str], carve: dict[str, str]) -> str | None:
    """The part that holds dotted module `mod` (["ekg", "temporal", "redate"]), when carved out."""
    return carve.get("/".join(mod[1:]) + ".py")


def build(root: Path, carve: dict[str, str] | None = None) -> dict:
    """Everything the map shows that is read from the code under `root` (a checkout of the repo).
    `carve` gives some modules a part of their own (see `carved`)."""
    carve = carve or {}
    pkg = next((root / n for n in PACKAGES if (root / n).is_dir()), root / PACKAGES[0])
    for m in sorted(m for m in carve if not (pkg / m).is_file()):
        warn(f"docs/code_map.toml names module ekg/{m}, which is not in the code")
    sources = {p: p.read_text(encoding="utf-8") for p in sorted(pkg.rglob("*.py"))
               if "__pycache__" not in p.parts and part_of(pkg, p) != "__init__"}
    trees = {}
    for p, s in sources.items():
        try:
            trees[p] = ast.parse(s, filename=str(p))
        except SyntaxError as e:
            raise RuntimeError(f"cannot parse {p.relative_to(root)}: line {e.lineno}: {e.msg}") from e
    parts = sorted({part_of(pkg, p, carve) for p in sources})

    tier_vars = {}                    # tier -> the variables that set its model id, first wins
    llm = trees.get(pkg / "llm.py")
    for node in ast.walk(llm) if llm else []:
        if isinstance(node, ast.AnnAssign | ast.Assign) and isinstance(node.value, ast.Dict):
            name = node.target.id if isinstance(node, ast.AnnAssign) else getattr(node.targets[0], "id", "")
            if name == "TIER_VARS":
                tier_vars = {k.value: [e.value for e in v.elts if isinstance(e, ast.Constant)]
                             for k, v in zip(node.value.keys, node.value.values)
                             if isinstance(k, ast.Constant) and isinstance(v, ast.Tuple)}

    store_file = pkg / "store" / "sqlite_store.py"
    tables = set(re.findall(r"CREATE (?:VIRTUAL )?TABLE IF NOT EXISTS (\w+)", sources.get(store_file, "")))

    def norm(t: str) -> str:          # the FTS index's shadow tables are one table to a reader
        return "nodes_fts" if t.startswith("nodes_fts") else t

    tables = {norm(t) for t in tables}
    columns = table_columns(sources.get(store_file, ""))

    def sql_rw(node: ast.AST) -> tuple[set, set]:
        w, r = set(), set()
        for s in ast.walk(node):
            if isinstance(s, ast.Constant) and isinstance(s.value, str) and SQLISH.search(s.value):
                w |= {norm(t) for t in W_SQL.findall(s.value) if norm(t) in tables}
                r |= {norm(t) for t in R_SQL.findall(s.value) if norm(t) in tables}
        return w, r

    meth: dict[str, list] = {}       # store method -> [writes, reads, self-calls]
    for cls in [n for n in trees.get(store_file, ast.Module(body=[], type_ignores=[])).body
                if isinstance(n, ast.ClassDef)]:
        for f in cls.body:
            if isinstance(f, ast.FunctionDef):
                w, r = sql_rw(f)
                calls = {c.func.attr for c in ast.walk(f) if isinstance(c, ast.Call)
                         and isinstance(c.func, ast.Attribute) and isinstance(c.func.value, ast.Name)
                         and c.func.value.id == "self"}
                meth[f.name] = [w, r, calls]
    changed = True
    while changed:                    # a method touches what the methods it calls touch
        changed = False
        for m in meth.values():
            for c in m[2]:
                if c in meth and not (meth[c][0] <= m[0] and meth[c][1] <= m[1]):
                    m[0] |= meth[c][0]
                    m[1] |= meth[c][1]
                    changed = True
    public = {m: v for m, v in meth.items() if not m.startswith("_") and (v[0] or v[1])}

    def is_store(v: ast.AST) -> bool:
        n = v.id if isinstance(v, ast.Name) else v.attr if isinstance(v, ast.Attribute) else ""
        return "store" in n.lower()

    def from_mod(mod: list[str], names) -> list[tuple[str, str | None]]:
        out = []
        for a in names:
            sub = owner(mod + [a.name], carve)          # `from ekg.temporal import redate`
            if sub:
                out.append((sub, None))
            elif len(mod) > 1:
                out.append((owner(mod, carve) or mod[1], a.name))
            else:
                out.append((a.name, None))
        return out

    def targets(p: Path, node: ast.Import | ast.ImportFrom) -> list[tuple[str, str | None]]:
        if isinstance(node, ast.Import):
            return [(owner(a.name.split("."), carve) or a.name.split(".")[1], None)
                    for a in node.names if a.name.startswith(tuple(f"{n}." for n in PACKAGES))]
        if node.level == 0:
            mod = (node.module or "").split(".")
            return from_mod(mod, node.names) if mod[0] in PACKAGES else []
        base = list(p.relative_to(root).with_suffix("").parts)[:-node.level]
        return from_mod(base + (node.module.split(".") if node.module else []), node.names)

    writes, reads = defaultdict(set), defaultdict(set)
    imports, users = Counter(), defaultdict(set)
    files, tiers = defaultdict(list), defaultdict(set)
    for p, tree in trees.items():
        part, name = part_of(pkg, p, carve), f"{PACKAGES[0]}/{p.relative_to(pkg)}"
        doc = (ast.get_docstring(tree) or "").strip()
        top = []
        for n in tree.body:
            if isinstance(n, ast.FunctionDef | ast.ClassDef) and not n.name.startswith("_"):
                d = (ast.get_docstring(n) or "").strip().split("\n\n")[0].replace("\n", " ")
                top.append({"name": n.name, "kind": "class" if isinstance(n, ast.ClassDef) else "function",
                            "doc": d[:200]})
        files[part].append({"name": name, "lines": sources[p].count("\n") + 1,
                            "doc": doc.split("\n\n")[0].replace("\n", " ")[:260], "defs": top})
        tiers[part] |= set(TIER.findall(sources[p])) & set(tier_vars)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import | ast.ImportFrom):
                for t, nm in targets(p, node):
                    if t in parts and t != part:
                        imports[(part, t)] += 1
                        if nm:
                            users[(t, nm)].add(part)
            text = node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else \
                node.values[0].value if isinstance(node, ast.JoinedStr) and node.values and \
                isinstance(node.values[0], ast.Constant) else ""
            if (m := MODULE_NAME.match(text)) and "@" not in text and m.group(1) in parts and m.group(1) != part:
                imports[(part, m.group(1))] += 1
            if isinstance(node, ast.Call):
                f = node.func
                fname = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
                if part != "store" and isinstance(f, ast.Attribute) and fname in public and is_store(f.value):
                    writes[part] |= public[fname][0]
                    reads[part] |= public[fname][1]
                if fname == "write_txt":
                    writes[part].add(FOLDER)
                if fname in ("read_txt", "load_decoded"):
                    reads[part].add(FOLDER)
        if part != "store":
            w, r = sql_rw(tree)
            writes[part] |= w
            reads[part] |= r
    for part, fl in files.items():
        for f in fl:
            for d in f["defs"]:
                d["used_by"] = sorted(users.get((part, d["name"]), ()))
    flows = [{"part": p, "table": t, "mode": "write"} for p, ts in writes.items() for t in sorted(ts)]
    flows += [{"part": p, "table": t, "mode": "read"} for p, ts in reads.items() for t in sorted(ts - writes[p])]
    return {"parts": parts, "files": dict(files), "tiers": {k: sorted(v) for k, v in tiers.items()},
            "tier_vars": tier_vars, "tables": sorted(tables | {FOLDER}), "columns": columns,
            "links": [{"from": a, "to": b, "n": n} for (a, b), n in sorted(imports.items())], "flows": flows}


def snapshot(d: dict) -> dict:
    return {"parts": {k: {"files": {f["name"]: f["lines"] for f in d["files"].get(k, [])},
                          "defs": sorted(f"{f['name']}:{x['name']}" for f in d["files"].get(k, []) for x in f["defs"])}
                      for k in d["parts"]},
            "links": sorted(f"{x['from']}>{x['to']}" for x in d["links"]),
            "flows": sorted(f"{x['part']}>{x['mode']}>{x['table']}" for x in d["flows"])}


def diff(old: dict, new: dict) -> dict[str, list[str]]:
    """What differs between two snapshots, per part, in plain words."""
    out = defaultdict(list)
    for p in sorted(set(new["parts"]) - set(old["parts"])):
        out[p].append("new part")
    for p in sorted(set(old["parts"]) - set(new["parts"])):
        out[p].append("part removed")
    for p in sorted(set(old["parts"]) & set(new["parts"])):
        a, b = old["parts"][p], new["parts"][p]
        for f in sorted(set(b["files"]) - set(a["files"])):
            out[p].append(f"new file {f} ({b['files'][f]} lines)")
        for f in sorted(set(a["files"]) - set(b["files"])):
            out[p].append(f"file removed: {f}")
        for f in sorted(set(a["files"]) & set(b["files"])):
            d = b["files"][f] - a["files"][f]
            if abs(d) >= 30 and abs(d) >= 0.2 * a["files"][f]:
                out[p].append(f"{f}: {a['files'][f]} → {b['files'][f]} lines")
        for x in sorted(set(b["defs"]) - set(a["defs"])):
            out[p].append(f"new function/class {x.split(':')[1]} ({x.split(':')[0]})")
        for x in sorted(set(a["defs"]) - set(b["defs"])):
            out[p].append(f"removed function/class {x.split(':')[1]} ({x.split(':')[0]})")
    for x in sorted(set(new["links"]) - set(old["links"])):
        a, b = x.split(">")
        out[a].append(f"now uses {b}")
    for x in sorted(set(old["links"]) - set(new["links"])):
        a, b = x.split(">")
        out[a].append(f"no longer uses {b}")
    for x in sorted(set(new["flows"]) - set(old["flows"])):
        a, m, t = x.split(">")
        out[a].append(f"now {m}s {t}")
    for x in sorted(set(old["flows"]) - set(new["flows"])):
        a, m, t = x.split(">")
        out[a].append(f"no longer {m}s {t}")
    return dict(out)


def git(*args: str) -> str:
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else ""


def resolve_base(rev: str | None) -> str | None:
    """The commit to compare against: `rev` if it names one here, else the commit before HEAD."""
    for cand in ([rev] if rev and set(rev) != {"0"} else []) + ["HEAD~1"]:
        sha = git("rev-parse", "--verify", "--quiet", f"{cand}^{{commit}}")
        if sha:
            if cand != rev and rev and set(rev) != {"0"}:
                warn(f"base {rev} is not in this checkout; comparing with the commit before HEAD instead")
            return sha
    return None


def build_at(sha: str, carve: dict[str, str]) -> dict:
    """`build` on the source of commit `sha`, via `git archive` (the working tree is not touched)."""
    names = [n for n in PACKAGES if git("ls-tree", "--name-only", sha, n)]
    if not names:
        raise FileNotFoundError(f"no package folder in commit {sha}")
    blob = subprocess.run(["git", "-C", str(REPO), "archive", sha, names[0]], capture_output=True, check=True).stdout
    with tempfile.TemporaryDirectory(prefix="code_map_") as tmp:
        with tarfile.open(fileobj=BytesIO(blob)) as t:
            t.extractall(tmp, filter="data")
        return build(Path(tmp), carve)


def _doc_md(part: str, text: dict) -> str:
    """The part's doc: the toml's `doc`, else `docs/<part>.md` when it exists."""
    doc = text.get("parts", {}).get(part, {}).get("doc")
    if doc and (REPO / doc).exists():
        return doc
    if doc:
        warn(f"docs/code_map.toml gives part '{part}' doc '{doc}', which does not exist")
    return f"docs/{part}.md" if (REPO / "docs" / f"{part}.md").exists() else ""


def layout(d: dict, text: dict) -> tuple[list[dict], list[str], dict]:
    """Place the parts by the hand-written rows; warn where the text and the code disagree."""
    rows = list(text.get("rows", []))
    described = text.get("parts", {})
    for k in sorted(set(described) - set(d["parts"])):
        warn(f"docs/code_map.toml describes part '{k}', which is not in the code; left off the map")
    placed, cells, unsorted = [], {}, []
    for k in d["parts"]:
        e = described.get(k)
        if not e or not str(e.get("plain", "")).strip():
            warn(f"part '{k}' has no description in docs/code_map.toml; drawn under '{UNSORTED}'")
            unsorted.append(k)
            continue
        r, c = e.get("row"), e.get("col")
        if not (isinstance(r, int) and 0 <= r < len(rows) and isinstance(c, int) and 0 <= c < COLS):
            warn(f"part '{k}' has row/col {r}/{c} outside the map; drawn under '{UNSORTED}'")
            unsorted.append(k)
            continue
        if (r, c) in cells:
            warn(f"parts '{cells[(r, c)]}' and '{k}' share row {r}, col {c}; '{k}' drawn under '{UNSORTED}'")
            unsorted.append(k)
            continue
        cells[(r, c)] = k
        placed.append({"id": k, "row": r, "col": c, "plain": e["plain"]})
    for i, k in enumerate(unsorted):
        if i % COLS == 0:
            rows.append(UNSORTED)
        placed.append({"id": k, "row": len(rows) - 1, "col": i % COLS, "plain": ""})
    described_t = text.get("tables", {})
    for t in sorted(set(described_t) - set(d["tables"])):
        warn(f"docs/code_map.toml describes table '{t}', which is not in the store schema; left off the map")
    tables = {t: v for t, v in described_t.items() if t in d["tables"]}
    for t in sorted(set(d["tables"]) - set(tables)):
        warn(f"table '{t}' has no description in docs/code_map.toml; shown without one")
        tables[t] = ""
    return placed, rows, tables


#: A column definition's first word, when it starts a constraint rather than naming a column.
_CONSTRAINT = {"PRIMARY", "UNIQUE", "FOREIGN", "CHECK", "CONSTRAINT"}


def table_columns(schema: str) -> dict[str, list[str]]:
    """Each table's columns, in order, from the store's `CREATE TABLE` statements and the
    `ALTER TABLE … ADD COLUMN` migrations after them."""
    cols: dict[str, list[str]] = {}
    for m in re.finditer(r"CREATE (?:VIRTUAL )?TABLE IF NOT EXISTS (\w+)(?: USING \w+)?\s*\((.*?)\n?\);",
                         schema, re.S):
        body = "\n".join(line.split("--")[0] for line in m.group(2).splitlines())
        parts, depth, cur = [], 0, ""
        for ch in body:
            depth += ch == "("
            depth -= ch == ")"
            if ch == "," and depth == 0:
                parts.append(cur)
                cur = ""
            else:
                cur += ch
        parts.append(cur)
        names = [p.split()[0] for p in parts if p.split() and p.split()[0].upper() not in _CONSTRAINT]
        cols[m.group(1)] = names
    for t, c in re.findall(r"ALTER TABLE (\w+) ADD COLUMN (\w+)", schema):
        if t in cols and c not in cols[t]:
            cols[t].append(c)
    return cols


def store_groups(text: dict, tables: dict) -> list[list]:
    """The store row's bands: `[store_groups]` in docs/code_map.toml, in its order. A table no
    group names goes under "Unsorted", with a warning."""
    groups, seen = [], set()
    for name, members in text.get("store_groups", {}).items():
        for t in [t for t in members if t not in tables]:
            warn(f"docs/code_map.toml puts table '{t}' in store group '{name}', but it is not in the store schema")
        kept = [t for t in members if t in tables and t not in seen]
        seen |= set(kept)
        if kept:
            groups.append([name, kept])
    rest = sorted(set(tables) - seen)
    for t in rest:
        warn(f"table '{t}' is in no store group in docs/code_map.toml; drawn under {UNSORTED}")
    return groups + ([[UNSORTED, rest]] if rest else [])


def story(text: dict, parts: set[str], tables: set[str]) -> list[dict]:
    steps = []
    for i, s in enumerate(text.get("steps", []), 1):
        gone = [p for p in s.get("parts", []) if p not in parts] + [t for t in s.get("tables", []) if t not in tables]
        if gone:
            warn(f"story step {i} ('{s.get('title', '')}') names {', '.join(gone)}, not in the code; left out of that step")
        steps.append({"title": s.get("title", f"Step {i}"), "text": s.get("text", ""), "data": s.get("data", ""),
                      "parts": [p for p in s.get("parts", []) if p in parts],
                      "tables": [t for t in s.get("tables", []) if t in tables]})
    return steps


def report(out: Path, d: dict, change: dict | None, base: str | None) -> None:
    gha = os.environ.get("GITHUB_ACTIONS") == "true"
    for w in WARNINGS:
        print(f"::warning title=code map::{w}" if gha else f"warning: {w}")
    n_chg = sum(len(v) for v in (change or {}).values())
    line = (f"code map built: {len(d['parts'])} parts, {sum(len(v) for v in d['files'].values())} files, "
            f"{len(d['links'])} code connections, {len(d['flows'])} data flows; {len(WARNINGS)} warning(s); "
            + (f"{n_chg} change(s) in {len(change)} part(s) since {base[:7]}" if base else "no base commit to compare"))
    print(line)
    print(f"wrote {out}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if gha and summary:
        md = ["### Code map", "", line, ""]
        if change:
            md += ["| part | what changed |", "|---|---|"]
            md += [f"| `{k}` | {'<br>'.join(v[:8])}{'<br>…' if len(v) > 8 else ''} |" for k, v in sorted(change.items())]
        if WARNINGS:
            md += ["", "**Warnings** (the map still built):", ""] + [f"- {w}" for w in WARNINGS]
        md += ["", "Download the page from this run's **Artifacts** (`code-map`)."]
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write("\n".join(md) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default=None, help="commit to compare with (default: the commit before HEAD)")
    ap.add_argument("--out", default=str(REPO / "code_map.html"), help="where to write the page")
    a = ap.parse_args()
    out = Path(a.out)
    text = tomllib.loads(TEXT.read_text(encoding="utf-8")) if TEXT.exists() else {}
    if not TEXT.exists():
        warn("docs/code_map.toml is missing; every part is drawn without a description")
    carve = carved(text)
    d = build(REPO, carve)
    base = resolve_base(a.base)
    change = None
    if base:
        saved = list(WARNINGS)
        try:
            change = diff(snapshot(build_at(base, carve)), snapshot(d))
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            change = None
            WARNINGS[:] = saved
            warn(f"the change view is off: {exc}")
        else:
            WARNINGS[:] = saved                      # the base's own gaps are not this commit's
    else:
        warn("no earlier commit in this checkout; the change view is off")
    parts, rows, tables = layout(d, text)
    steps = story(text, set(d["parts"]), set(tables))
    def tiers_of(k: str) -> list[str]:
        """The tiers the part's code names, plus any its toml entry states (a model passed in)."""
        stated = text.get("parts", {}).get(k, {}).get("tiers", [])
        for t in sorted(set(stated) - set(d["tier_vars"])):
            warn(f"docs/code_map.toml gives part '{k}' tier '{t}', which the code does not define")
        return sorted(set(d["tiers"].get(k, [])) | (set(stated) & set(d["tier_vars"])))

    head = git("log", "-1", "--format=%h %ad", "--date=short")
    dirty = bool(git("status", "--porcelain", "--", "ekg", "docs/code_map.toml"))
    data = {
        "rows": rows, "unsorted": UNSORTED, "github": GITHUB, "tables": tables, "steps": steps,
        "columns": d["columns"], "storeGroups": store_groups(text, tables),
        "tierVars": d["tier_vars"], "links": d["links"], "flows": [f for f in d["flows"] if f["table"] in tables],
        "commit": head + (" + uncommitted changes" if dirty else ""),
        "made": datetime.now(UTC).strftime("%Y-%m-%d"), "warnings": WARNINGS,
        "change": {"base": git("log", "-1", "--format=%h %ad", "--date=short", base), "changes": change} if base else None,
        "parts": [{**p, "files": d["files"].get(p["id"], []), "tiers": tiers_of(p["id"]),
                   "lines": sum(f["lines"] for f in d["files"].get(p["id"], [])),
                   "code_doc": next((f["doc"] for f in d["files"].get(p["id"], []) if f["name"].endswith("__init__.py")),
                                    (d["files"].get(p["id"]) or [{"doc": ""}])[0]["doc"]),
                   "doc_md": _doc_md(p["id"], text)}
                  for p in parts],
    }
    html = (HERE / "template.html").read_text(encoding="utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace("__GITHUB__", GITHUB).replace("__DATA__", json.dumps(data).replace("</", "<\\/")), encoding="utf-8")
    report(out, d, change, base)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 - any failure means no map; say why and exit 1
        msg = f"code map not built: {type(exc).__name__}: {exc}"
        print(f"::error title=code map::{msg}" if os.environ.get("GITHUB_ACTIONS") == "true" else f"error: {msg}",
              file=sys.stderr)
        sys.exit(1)
