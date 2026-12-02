"""The Contents tab's reading: one model call that turns the grid's numbers into a few plain
takeaways, marked as model-written in the report.

The model gets only counts and type and genre names (`panel`), never document text, and no tools.
The reading is saved beside the report page, keyed by the panel, the prompt and the model, so a
report rebuilt over the same numbers makes no call. Any failure leaves the report without a
reading and with a one-line reason; it never fails the report. See `docs/report.md`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .gather import BY_GENRE_ROW

_log = logging.getLogger(__name__)

PROMPT_VERSION = "2"

PROMPT = """You write the reading of a knowledge base's contents grid, for people who open its report for the first time and want to know what it holds and what it is good for.
The input (JSON below) holds counts only: which note types (the topics of notes) cover which entity types (the kinds of things notes name), how a clustering groups both, how strongly each note-type group reaches each entity-type group (group_links), and which document genres the notes come from. `domain` names what the knowledge base was set up for, when known.
Write exactly 5 numbered takeaways, nothing before or after them; each at most 60 words, plus up to 4 "- " sub-lines where a takeaway names groups:
1. What it is about: the subject areas it holds, and what they suggest the corpus serves.
2. Its themes: one "- " line per note-type group: a short theme name, what it covers, which entity-type group it reaches most (group_links), and 3 example members.
3. Where the themes meet: the note types that reach across groups, and which questions they let a reader follow from one theme to another.
4. What a reader can ask it well: the kinds of question the densest pairs and broad note types support.
5. Where it is thin: what a reader should not expect to find, from the narrowest note types, the entity types with the fewest entities, and the notes with no note type.
Rules:
- Interpret: say what the patterns mean for someone using this knowledge base. Use the ordinary meaning of the type, genre and domain names.
- Every takeaway rests on the numbers: end it with its sources in brackets, e.g. [group_links R1-C1: 62% of cells at 5% or more].
- Write "suggests" or "appears" for anything the numbers do not state. State nothing about particular documents, products, people or dates.
- No advice on running the project; no judgement of quality."""

#: The share from which a note type counts as reaching an entity type.
COVERAGE_MIN = 0.05
#: Groups cut from each clustering tree, rows and columns.
GROUPS = 3
BROADEST, NARROWEST, TOP_PAIRS = 6, 5, 12
MAX_TAKEAWAYS = 6   # the prompt asks for 5
#: One call, after the run: short, and not retried.
CALL_TIMEOUT_S = 180
CACHE_NAME = "report_reading.json"

_UNSAFE = re.compile(r"[^A-Za-z0-9_ ()-]")


def _name(s: str) -> str:
    """A type or genre name as the model sees it: these are labels a model wrote from documents,
    so only plain characters pass, at most 64."""
    return _UNSAFE.sub("", str(s))[:64] or "unnamed"


def groups(order: list[int], merges: list[tuple[int, int, float, int]], k: int = GROUPS) -> list[list[int]]:
    """The `k` groups under the top of a `_cluster` tree (its last k-1 merges undone), each in
    leaf order, the groups in the order their first leaf appears."""
    n = len(order)
    if n == 0:
        return []
    members = {i: [i] for i in range(n)}
    for a, b, _h, i in merges:
        members[i] = members[a] + members[b]
    roots = {merges[-1][3]} if merges else {0}
    for a, b, _h, i in reversed(merges):
        if len(roots) >= k:
            break
        if i in roots:
            roots = (roots - {i}) | {a, b}
    rank = {leaf: p for p, leaf in enumerate(order)}
    out = [sorted(members[r], key=rank.__getitem__) for r in roots]
    return sorted(out, key=lambda g: rank[g[0]])


def panel(c: dict, domain: str | None = None) -> dict | None:
    """The numbers the model reads, from `gather.contents()`, and the profile's name as `domain`;
    None when the grid is empty."""
    from .render import _cluster

    rows, cols, cells, totals = c.get("rows") or [], c.get("cols") or [], c.get("cells") or {}, c.get("entity_totals") or {}
    if not rows or not cols or not cells:
        return None
    share = [[cells[(r, e)]["entities"] / max(1, totals.get(e, 0)) if (r, e) in cells else 0.0 for e in cols]
             for r in rows]
    ro, rm = _cluster(share)
    co, cm = _cluster([list(x) for x in zip(*share)])
    reach = sorted(((r, sum(1 for v in share[i] if v >= COVERAGE_MIN)) for i, r in enumerate(rows)),
                   key=lambda t: (-t[1], t[0]))
    of = len(cols)

    def cover(items):
        return [{"note_type": _name(r), "entity_types_covered_at_5pct": k, "of": of} for r, k in items]

    def layers(v):
        return [[_name(g), round(100 * s, 1)] for g, s in v]

    rg, cg = groups(ro, rm), groups(co, cm)

    def link(g, h):
        vals = [share[i][j] for i in g for j in h]
        return {"cells_at_5pct_or_more_pct": round(100 * sum(v >= COVERAGE_MIN for v in vals) / len(vals)),
                "mean_share_pct": round(100 * sum(vals) / len(vals), 1)}

    no_type = sum(x["notes"] for (r, _e), x in cells.items() if r == BY_GENRE_ROW)
    pairs = sorted(cells.items(), key=lambda kv: (-kv[1]["entities"], -kv[1]["notes"]))[:TOP_PAIRS]
    return {
        "about": ("Counts from one knowledge base built from a document corpus. Rows are note types "
                  "(the topic of a note), columns are entity types (the kinds of things notes name). "
                  "A cell's share is the fraction of an entity type's entities that at least one note "
                  "of that type names."),
        "totals": {"entity_types": len(cols), "note_types": len([r for r in rows if r != BY_GENRE_ROW]),
                   "entities_by_type": {_name(e): totals.get(e, 0) for e in cols}},
        "domain": _name(domain) if domain else None,
        "row_groups_from_clustering": {f"R{k}": [_name(rows[i]) for i in g] for k, g in enumerate(rg, 1)},
        "column_groups_from_clustering": {f"C{k}": [_name(cols[j]) for j in g] for k, g in enumerate(cg, 1)},
        "group_links": {f"R{a}-C{b}": link(g, h) for a, g in enumerate(rg, 1) for b, h in enumerate(cg, 1)},
        "broadest_note_types": cover(reach[:BROADEST]),
        "narrowest_note_types": cover(sorted(reach[-NARROWEST:], key=lambda t: (t[1], t[0]))),
        "no_note_type_row": {"name": _name(BY_GENRE_ROW), "notes": no_type} if BY_GENRE_ROW in rows else None,
        "top_pairs": [{"note_type": _name(r), "entity_type": _name(e), "entities": x["entities"],
                       "of": totals.get(e, 0), "share_pct": round(100 * x["entities"] / max(1, totals.get(e, 0)), 1),
                       "notes": x["notes"], "documents": x["documents"],
                       "top_genres": [_name(g) for g, _ in x["genres"].most_common(3)]}
                      for (r, e), x in pairs],
        "row_genres": {_name(r): layers(v) for r, v in (c.get("row_layers") or {}).items() if v},
        "column_genres": {_name(e): layers(v) for e, v in (c.get("col_layers") or {}).items() if v},
    }


def takeaways(text: str) -> list[str] | None:
    """The numbered takeaways of a reply; None when it is not 1 to `MAX_TAKEAWAYS` of them with
    nothing before. A line that is not numbered continues the takeaway above it, on a new line."""
    items: list[str] = []
    for line in (text or "").splitlines():
        line = line.strip().replace("**", "")
        if not line:
            continue
        m = re.match(r"^(\d+)[.)]\s+(.*)$", line)
        if m:
            items.append(m.group(2))
        elif items:
            items[-1] += "\n" + line
        else:
            return None
    return items if 1 <= len(items) <= MAX_TAKEAWAYS else None


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _save(path: Path, data: dict) -> None:
    """Written whole or not at all, so two reports at once never leave half a file."""
    fd, tmp = tempfile.mkstemp(prefix=".reading-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _ask(prompt: str, model: str) -> str:
    from ..adapt.ports.model import NO_TOOLS
    from ..llm import call_claude_once

    return call_claude_once(prompt, tier="REPORT", model=model, timeout=CALL_TIMEOUT_S,
                            disallowed_tools=NO_TOOLS, cut_off_raises=True)


def reading(c: dict, cache_dir: str | Path, domain: str | None = None) -> dict | None:
    """The reading of the grid `c`: {"takeaways", "model", "created"} or {"reason"}; None when
    the grid is empty (nothing to read). Saved readings in `cache_dir` are reused."""
    from ..llm import ModelNotSet, resolve_model, stopping

    p = panel(c, domain)
    if p is None:
        return None
    try:
        model = resolve_model("REPORT")
    except ModelNotSet as exc:
        _log.info("report: no Contents reading (%s is not set)", exc.variable)
        return {"reason": f"set {exc.variable} to add a model-written reading of this grid"}
    data = json.dumps(p, sort_keys=True, separators=(",", ":"))
    key = hashlib.sha256(f"{PROMPT_VERSION}\n{model}\n{data}".encode()).hexdigest()
    path = Path(cache_dir) / CACHE_NAME
    saved = _load(path)
    if isinstance(saved, dict) and saved.get("key") == key and takeaways("\n".join(
            f"{i}. {t}" for i, t in enumerate(saved.get("takeaways") or [], 1))):
        _log.info("report: Contents reading unchanged, reused")
        return {k: saved[k] for k in ("takeaways", "model", "created")}
    if stopping():
        return {"reason": "the run was stopping, so no reading was asked for"}
    _log.info("report: asking %s for the Contents reading", model)
    try:
        text = _ask(f"{PROMPT}\n\n{data}", model)
    except Exception as exc:  # noqa: BLE001 — a reading must never fail the report
        return {"reason": f"the model call failed ({str(exc).splitlines()[0][:160] if str(exc) else type(exc).__name__})"}
    items = takeaways(text)
    if items is None:
        return {"reason": "the model's reply was not a numbered list of takeaways, so it is not shown"}
    out = {"takeaways": items, "model": model,
           "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
    try:
        _save(path, {"key": key, **out})
    except OSError:
        pass   # shown now, asked again next time
    return out
