"""Document-type catalogues for the profile stage: which are bound, and what they list.

A catalogue is a vocabulary CSV (`id,label,synonyms,definition,parents`, as `sagekg vocab fetch`
writes it) of kinds of document. A project binds one or more with
`EKG_PROJECT_<NAME>_DOC_TYPES=name[,name]`, or a run with `--doc-types name[,name]`. Each name is
a registry entry with `kind: document_types` (`sagekg vocab list`) or a `.csv` file, read from
`EKG_VOCAB_DIR` (a path to a file also works). Unbound, the profile stage reads none.

Stage 1 offers the entries to its grouping probe (P0b) as a reference list and records the
catalogue's provenance in `grouping.catalogue`.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def doc_types_for(project: str | None, given: str | None) -> list[str]:
    """The catalogue names this run binds: `given` (the flag), else the project's
    `EKG_PROJECT_<NAME>_DOC_TYPES`, else none."""
    raw = given
    if raw is None and project:
        up = project.upper().replace("-", "_")
        raw = os.environ.get(f"EKG_PROJECT_{up}_DOC_TYPES")
    return [n.strip() for n in (raw or "").split(",") if n.strip()]


def _registry() -> dict:
    import ekg
    from ekg.resolve.loader import load_config
    path = Path(ekg.__file__).resolve().parent / "resolve" / "vocabularies.yaml"
    return {c.name.lower(): c for c in load_config(path)}


def catalogue_file(name: str, vocab_dir: str | Path | None) -> Path:
    """Where a bound name's file is. Raises `ValueError` naming the fix."""
    if name.lower().endswith(".csv"):
        p = Path(name)
        if not p.is_absolute():
            if not vocab_dir:
                raise ValueError(f"doc types: {name} is a file name, but EKG_VOCAB_DIR is not set")
            p = Path(vocab_dir) / name
        if not p.is_file():
            raise ValueError(f"doc types: {p} does not exist")
        return p
    cfg = _registry().get(name.lower())
    if cfg is None or cfg.kind != "document_types":
        known = sorted(n for n, c in _registry().items() if c.kind == "document_types")
        raise ValueError(f"doc types: {name!r} is not a document-type catalogue "
                         f"(built-ins: {', '.join(known) or 'none'}; or name a .csv file)")
    if not vocab_dir:
        raise ValueError(f"doc types: {name} is read from EKG_VOCAB_DIR, which is not set")
    p = Path(vocab_dir) / cfg.source
    if not p.is_file():
        raise ValueError(f"doc types: {name} needs {cfg.source} in {vocab_dir} "
                         f"(`sagekg vocab fetch {name.lower()}`)")
    return p


def load_catalogues(names: list[str], *, vocab_dir: str | Path | None = None
                    ) -> tuple[list[dict], dict | None]:
    """`(entries, provenance)` for the bound names; `([], None)` when none is bound.

    An entry is `{id, label, synonyms, parents, catalogue}`. Two catalogues that use one id get
    it prefixed with the catalogue name, so every id is unique. Provenance names each file, its
    sha256, its entry count and, where `sagekg vocab fetch` wrote one, the source it was reshaped
    from (`<file>.source.json`).
    """
    if not names:
        return [], None
    from ekg.resolve.parsers import parse_csv

    vocab_dir = vocab_dir or os.environ.get("EKG_VOCAB_DIR")
    per, files = [], []
    for name in names:
        path = catalogue_file(name, vocab_dir)
        terms = parse_csv(path)
        rows = [{"id": t.id, "label": t.label, "synonyms": list(t.synonyms),
                 "parents": list(t.parents), "catalogue": name} for t in terms if t.id]
        note_path = path.with_name(path.name + ".source.json")
        note = json.loads(note_path.read_text(encoding="utf-8")) if note_path.is_file() else {}
        files.append({"name": name, "file": path.name,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "n_entries": len(rows),
                      **({"source_url": note.get("source_url"),
                          "upstream_version": (note.get("upstream") or {}).get("Version"),
                          "fetched_at": note.get("fetched_at")} if note else {})})
        per.append(rows)
    seen: dict[str, int] = {}
    for rows in per:
        for r in rows:
            seen[r["id"]] = seen.get(r["id"], 0) + 1
    entries = []
    for rows in per:
        for r in rows:
            if seen[r["id"]] > 1:
                r = {**r, "id": f"{r['catalogue']}:{r['id']}",
                     "parents": [f"{r['catalogue']}:{p}" for p in r["parents"]]}
            entries.append(r)
    combined = hashlib.sha256("|".join(f["sha256"] for f in files).encode()).hexdigest()
    return entries, {"name": "+".join(names), "sha256": combined, "n_entries": len(entries),
                     "files": files}
