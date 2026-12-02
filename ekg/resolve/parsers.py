"""Ontology parsers -> VocabularyTerm lists.

Dependency-free formats only (JSON flat/hierarchical, OBO-Graphs JSON, CSV, TSV, OBO,
ROR). To add a format, add a parser here and a SourceFormat value.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .models import SourceFormat, VocabularyTerm


#: VocabularyTerm fields whose value is a list; a source's naturally-scalar value
#: (e.g. OncoTree's `parent`) is coerced to a 1-element list when mapped onto them.
_TERM_LIST_FIELDS = {"synonyms", "parents", "children"}


def _remap_term(obj: dict, field_map: dict[str, str] | None) -> VocabularyTerm:
    """Build a VocabularyTerm from a source object, honoring an optional field_map
    (VocabularyTerm-field -> source-key), where a vocabulary declares its own key
    names. With no field_map, the object must already use VocabularyTerm's field
    names."""
    if not field_map:
        return VocabularyTerm.model_validate(obj)
    out: dict = {}
    for term_field, src_key in field_map.items():
        if src_key not in obj:
            continue
        val = obj[src_key]
        if term_field in _TERM_LIST_FIELDS and not isinstance(val, list):
            val = [val] if val not in (None, "") else []
        out[term_field] = val
    return VocabularyTerm.model_validate(out)


def parse_json_flat(path: Path, field_map: dict[str, str] | None = None) -> list[VocabularyTerm]:
    """A flat list of term objects. Without `field_map` each object must use
    VocabularyTerm's field names (`id`/`label`/`synonyms`/…); with `field_map` the
    source's own keys are remapped (e.g. OncoTree `code`->id, `name`->label)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [_remap_term(t, field_map) for t in data]


def parse_json_hierarchical(path: Path, field_map: dict[str, str] | None = None) -> list[VocabularyTerm]:
    """Objects already carrying `parents`/`children` (or their mapped equivalents)."""
    return parse_json_flat(path, field_map)


def _parse_delimited(path: Path, delimiter: str) -> list[VocabularyTerm]:
    terms: list[VocabularyTerm] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=delimiter):
            syn = row.get("synonyms", "") or ""
            terms.append(
                VocabularyTerm(
                    id=row["id"],
                    label=row.get("label", row["id"]),
                    synonyms=[s.strip() for s in syn.split("|") if s.strip()],
                    definition=row.get("definition") or None,
                    parents=[p.strip() for p in (row.get("parents", "") or "").split("|") if p.strip()],
                )
            )
    return terms


def parse_csv(path: Path) -> list[VocabularyTerm]:
    return _parse_delimited(path, ",")


def parse_tsv(path: Path) -> list[VocabularyTerm]:
    return _parse_delimited(path, "\t")


def parse_obo(path: Path) -> list[VocabularyTerm]:
    """Minimal OBO: [Term] stanzas with id/name/synonym/is_a."""
    terms: list[VocabularyTerm] = []
    cur: dict | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line == "[Term]":
            if cur:
                terms.append(_obo_term(cur))
            cur = {"synonyms": [], "parents": []}
            continue
        if cur is None or ":" not in line:
            continue
        key, _, val = line.partition(":")
        key, val = key.strip(), val.strip()
        if key == "id":
            cur["id"] = val
        elif key == "name":
            cur["label"] = val
        elif key == "synonym":
            q = val.split('"')
            if len(q) >= 2:
                cur["synonyms"].append(q[1])
        elif key == "is_a":
            cur["parents"].append(val.split("!")[0].strip())
    if cur:
        terms.append(_obo_term(cur))
    return terms


def _obo_term(d: dict) -> VocabularyTerm:
    return VocabularyTerm(
        id=d.get("id", ""),
        label=d.get("label", d.get("id", "")),
        synonyms=d.get("synonyms", []),
        parents=d.get("parents", []),
    )


def parse_obojson(path: Path, prefix: str | None = None) -> list[VocabularyTerm]:
    """OBO-Graphs JSON (MONDO, UBERON, DOID, …): `graphs[0].nodes`, each node with
    `id` (a PURL), `lbl`, and `meta.synonyms[].val`. `prefix` (e.g. "MONDO") keeps
    only that ontology's own nodes and normalizes the PURL to a `PREFIX:1234567` id;
    without it, all nodes are kept. is_a edges in graphs[0].edges become `parents`."""
    data = json.loads(path.read_text(encoding="utf-8"))
    graphs = data.get("graphs", [])
    if not graphs:
        return []
    g = graphs[0]
    token = f"{prefix}_" if prefix else None

    def norm_id(nid: str) -> str | None:
        tail = nid.rsplit("/", 1)[-1]  # PURL -> last path segment (e.g. MONDO_0004992)
        if token is not None and token not in nid and not tail.startswith(f"{prefix}:"):
            return None  # a foreign node (xref) in a merged ontology — skip
        return tail.replace("_", ":")

    # is_a parent edges (sub -> obj), keyed by normalized subject id
    parents: dict[str, list[str]] = {}
    for e in g.get("edges", []):
        if e.get("pred") in ("is_a", "rdfs:subClassOf"):
            s, o = norm_id(e.get("sub", "")), norm_id(e.get("obj", ""))
            if s and o:
                parents.setdefault(s, []).append(o)

    terms: list[VocabularyTerm] = []
    for n in g.get("nodes", []):
        nid = norm_id(n.get("id", ""))
        lbl = (n.get("lbl") or "").strip()
        if not nid or not lbl:
            continue
        syns = [s.get("val", "").strip() for s in n.get("meta", {}).get("synonyms", [])
                if s.get("val", "").strip()]
        terms.append(VocabularyTerm(id=nid, label=lbl, synonyms=syns,
                                    parents=parents.get(nid, [])))
    return terms


def parse_ror(path: Path) -> list[VocabularyTerm]:
    """ROR v2 registry JSON: a flat list of org records, each `{id, names:[{value,
    types:[...]}]}`. The name typed `ror_display` (fallback: first `label`) is the
    canonical label; every other name (label/alias/acronym) becomes a synonym. Flat
    (no hierarchy)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    terms: list[VocabularyTerm] = []
    for r in data:
        rid = r.get("id")
        names = r.get("names", []) or []
        if not rid or not names:
            continue
        label = None
        for n in names:  # prefer the display name as canonical
            if "ror_display" in (n.get("types") or []):
                label = (n.get("value") or "").strip()
                break
        if not label:
            label = (names[0].get("value") or "").strip()
        if not label:
            continue
        syns = sorted({(n.get("value") or "").strip() for n in names
                       if (n.get("value") or "").strip() and (n.get("value") or "").strip() != label})
        terms.append(VocabularyTerm(id=rid, label=label, synonyms=list(syns)))
    return terms


_PARSERS = {
    SourceFormat.JSON_FLAT: parse_json_flat,
    SourceFormat.JSON_HIERARCHICAL: parse_json_hierarchical,
    SourceFormat.OBOJSON: parse_obojson,
    SourceFormat.CSV: parse_csv,
    SourceFormat.TSV: parse_tsv,
    SourceFormat.OBO: parse_obo,
    SourceFormat.ROR: parse_ror,
}


_JSON_FORMATS = {SourceFormat.JSON_FLAT, SourceFormat.JSON_HIERARCHICAL}


def parse(path: Path, source_format: SourceFormat,
          field_map: dict[str, str] | None = None,
          prefix: str | None = None) -> list[VocabularyTerm]:
    """`field_map` (VocabularyTerm-field -> source-key) applies to the flat JSON
    parsers; `prefix` (keep only one ontology's nodes) applies to OBO-Graphs JSON;
    delimited/OBO parsers use their own fixed columns/stanzas."""
    try:
        parser = _PARSERS[source_format]
    except KeyError:
        raise ValueError(f"no parser for source format {source_format}") from None
    if source_format in _JSON_FORMATS:
        return parser(path, field_map)
    if source_format is SourceFormat.OBOJSON:
        return parser(path, prefix)
    return parser(path)
