"""Fetch the built-in vocabularies from their public sources into a vocabulary folder.

Each built-in's registry entry (`vocabularies.yaml`) carries a `fetch` block saying where its data
comes from: a direct `url`, the newest record of a Zenodo `zenodo_community`, or the newest link
matching `pattern` on a `url_dir` page (a directory listing or any web page; relative links are
resolved against it). `member` picks the file inside a downloaded archive (a list picks through
nested archives), and `reshape` names the conversion for sources that no reader takes as
published (`hgnc`, `chembl`, and the document-type catalogues `ich_document_types`,
`ich_headings`, `ncit_subtree`). Files are written under a temporary name and moved into place
when complete. A reshaped document-type catalogue gets a `<file>.source.json` beside it naming
where it came from.
"""

from __future__ import annotations

import csv
import fnmatch
import json
import logging
import re
import shutil
import sqlite3
import tarfile
import tempfile
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path

_log = logging.getLogger(__name__)

_UA = {"User-Agent": "ekg-vocab"}

#: HGNC columns whose values become synonyms, in this order (values are `|`-separated).
HGNC_SYNONYM_COLUMNS = ("alias_symbol", "prev_symbol", "alias_name", "prev_name", "name")
#: ChEMBL synonym types that name a drug the way a document might.
CHEMBL_SYNONYM_TYPES = frozenset({"INN", "BAN", "USAN", "JAN", "TRADE_NAME", "RESEARCH_CODE",
                                  "OTHER", "MERCK_INDEX", "FDA", "USP", "ATC"})


def _open(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=60)


def download(url: str, dest: Path) -> Path:
    """Stream `url` to `dest`, logging progress about every 10%."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with _open(url) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, step, next_log = 0, max(total // 10, 1 << 24), 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if done >= next_log:
                _log.info("download %s: %d of %s MB", dest.name, done >> 20,
                          total >> 20 if total else "?")
                next_log = done + step
    part.replace(dest)
    return dest


def source_url(spec: dict) -> str:
    """The download address a `fetch` block resolves to now."""
    if "url" in spec:
        return spec["url"]
    if "zenodo_community" in spec:
        api = (f"https://zenodo.org/api/communities/{spec['zenodo_community']}/records"
               "?sort=newest&size=1")
        with _open(api) as r:
            rec = json.load(r)["hits"]["hits"][0]
        files = [f for f in rec["files"] if fnmatch.fnmatch(f["key"], spec.get("file", "*"))]
        return files[0]["links"]["self"]
    if "url_dir" in spec:
        with _open(spec["url_dir"]) as r:
            names = sorted(set(re.findall(spec["pattern"], r.read().decode("utf-8", "replace"))),
                           key=_natural)
        if not names:
            raise RuntimeError(f"no file matching {spec['pattern']} at {spec['url_dir']}")
        return urllib.parse.urljoin(spec["url_dir"], names[-1])
    raise ValueError("a fetch block needs url, zenodo_community or url_dir")


def _natural(name: str) -> list:
    """Sort key that orders version numbers by value: `v1.0.10` after `v1.0.9`."""
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", name) if t]


def reshape_hgnc(src: Path, dest: Path) -> int:
    """HGNC's complete set (tab-separated) → `id,label,synonyms` for approved genes."""
    n = 0
    part = dest.with_name(dest.name + ".part")
    with open(src, newline="", encoding="utf-8") as f, open(part, "w", newline="", encoding="utf-8") as o:
        w = csv.writer(o, lineterminator="\n")
        w.writerow(["id", "label", "synonyms"])
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("status") != "Approved":
                continue
            syns: list[str] = []
            for col in HGNC_SYNONYM_COLUMNS:
                for s in (r.get(col) or "").split("|"):
                    s = s.strip()
                    if s and s not in syns:
                        syns.append(s)
            w.writerow([r["hgnc_id"], r["symbol"], "|".join(syns)])
            n += 1
    part.replace(dest)
    return n


def build_chembl(db: Path, dest: Path, *, min_phase: float = 0.0) -> int:
    """ChEMBL's SQLite release → `{id, label, synonyms}` for drugs past `min_phase` (approved and
    clinical by default).

    A drug ChEMBL files as a salt, solvate or hydrate of another compound also gets
    `relationships: {form_of: [<the parent's id>]}`, from `molecule_hierarchy.parent_molregno`
    (`ekg.resolve.identity`). The parent is ChEMBL's salt-stripped form, which is the same
    compound; `active_molregno` is not used, because it names a prodrug's active drug, which is
    another compound."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        drugs = con.execute("SELECT molregno, chembl_id, pref_name FROM molecule_dictionary "
                            "WHERE max_phase IS NOT NULL AND max_phase > ? ORDER BY molregno",
                            (min_phase,)).fetchall()
        syn: dict[int, set[str]] = {}
        for mr, s, st in con.execute("SELECT molregno, synonyms, syn_type FROM molecule_synonyms"):
            if s and (st in CHEMBL_SYNONYM_TYPES or st is None):
                syn.setdefault(mr, set()).add(s.strip())
        parent: dict[int, str] = dict(con.execute(
            "SELECT h.molregno, p.chembl_id FROM molecule_hierarchy h "
            "JOIN molecule_dictionary p ON p.molregno = h.parent_molregno "
            "WHERE h.parent_molregno IS NOT NULL AND h.parent_molregno != h.molregno"))
    finally:
        con.close()
    out = []
    for mr, cid, pref in drugs:
        label = pref or cid
        rec = {"id": cid, "label": label,
               "synonyms": sorted(x for x in syn.get(mr, ()) if x and x.lower() != label.lower())}
        if parent.get(mr) and parent[mr] != cid:
            rec["relationships"] = {"form_of": [parent[mr]]}
        out.append(rec)
    part = dest.with_name(dest.name + ".part")
    part.write_text(json.dumps(out), encoding="utf-8")
    part.replace(dest)
    return len(out)


# ------------------------------------------------------------------ document-type catalogues
#
# A catalogue is a vocabulary CSV (`id,label,synonyms,definition,parents`, read by
# `parsers.parse_csv`) listing kinds of document. The profile stage offers it to the grouping
# probe (`ekg/adapt/ports/catalogue.py`); resolve never reads one.

_CATALOGUE_COLUMNS = ("id", "label", "synonyms", "definition", "parents")
_INVISIBLE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")


def _clean(text: str | None) -> str:
    """Strip zero-width characters, fold non-breaking spaces, collapse whitespace."""
    return " ".join(_INVISIBLE.sub("", (text or "").replace("\u00a0", " ")).split())


def _write_catalogue(rows: list[dict], dest: Path) -> int:
    part = dest.with_name(dest.name + ".part")
    with open(part, "w", newline="", encoding="utf-8") as o:
        w = csv.writer(o, lineterminator="\n")
        w.writerow(_CATALOGUE_COLUMNS)
        for r in rows:
            w.writerow([r["id"], r["label"], "|".join(r.get("synonyms") or []),
                        r.get("definition") or "", "|".join(r.get("parents") or [])])
    part.replace(dest)
    return len(rows)


def _genericode_rows(src: Path) -> tuple[dict, list[dict]]:
    """An OASIS genericode code list → (identification, rows as {column id: value})."""
    root = ET.parse(src).getroot()
    ident = {(el.tag.split("}")[-1]): _clean(el.text) for el in root.find("Identification")
             if el.text and el.text.strip()}
    rows = []
    for row in root.iter("Row"):
        rec = {}
        for v in row.iter("Value"):
            sv = v.find("SimpleValue")
            rec[v.get("ColumnRef")] = _clean(sv.text if sv is not None else "")
        rows.append(rec)
    return ident, rows


def _dash(v: str | None) -> str:
    return "" if (v or "").strip() in ("", "-") else (v or "").strip()


def reshape_ich_document_types(src: Path, dest: Path) -> tuple[int, dict]:
    """ICH M8 `ich-document` code list → one row per active document type."""
    ident, rows = _genericode_rows(src)
    out = []
    for r in rows:
        if r.get("status", "").lower() != "active" or not r.get("code"):
            continue
        label = r.get("description") or r["code"]
        content = _dash(r.get("content"))
        syn = [content] if content and content.lower() != label.lower() else []
        ref = _dash(r.get("reference"))
        out.append({"id": r["code"], "label": label, "synonyms": syn,
                    "definition": f"ICH reference: {ref}" if ref else ""})
    return _write_catalogue(out, dest), ident


def reshape_ich_headings(src: Path, dest: Path) -> tuple[int, dict]:
    """ICH M8 `ich-cou` code list (CTD headings) → one row per active heading, each under the
    nearest active heading its code extends (`ich_2.3.s` under `ich_2.3`)."""
    ident, rows = _genericode_rows(src)
    active = {r["code"]: r for r in rows
              if r.get("code") and r.get("status", "").lower() == "active"}
    out = []
    for code, r in active.items():
        label = r.get("description") or code
        bare = re.sub(r"^m\d[\w.]*\s+", "", label).strip()
        parent, probe = "", code
        while "." in probe:
            probe = probe.rsplit(".", 1)[0]
            if probe in active:
                parent = probe
                break
        out.append({"id": code, "label": label,
                    "synonyms": [bare] if bare and bare.lower() != label.lower() else [],
                    "definition": _dash(r.get("remarks")), "parents": [parent] if parent else []})
    return _write_catalogue(out, dest), ident


#: Synonyms shorter than this are NCIt's abbreviations (`RP`, `Sub-I CV`); they would match
#: by accident, so they are dropped.
_MIN_SYNONYM_CHARS = 6


def reshape_ncit_subtree(src: Path, dest: Path, *, root: str) -> tuple[int, dict]:
    """NCIt's `Thesaurus.FLAT` (code, IRI, parents, synonyms, definition, display name, status,
    semantic type, subsets; tab-separated) → the concepts under `root`, each under its parents
    inside the subtree."""
    rows: dict[str, list[str]] = {}
    kids: dict[str, list[str]] = {}
    with open(src, encoding="utf-8") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 7:
                continue
            rows[c[0]] = c
            for p in (c[2].split("|") if c[2] else []):
                kids.setdefault(p, []).append(c[0])
    if root not in rows:
        raise RuntimeError(f"NCIt concept {root} is not in {src.name}")
    under, stack = set(), [root]
    while stack:
        for k in kids.get(stack.pop(), []):
            if k not in under:
                under.add(k)
                stack.append(k)
    out = []
    for code in sorted(under):
        c = rows[code]
        if "retired" in c[6].lower() or "obsolete" in c[6].lower():
            continue
        syns = [_clean(s) for s in c[3].split("|") if _clean(s)]
        label = _clean(c[5]) or (syns[0] if syns else code)
        keep = []
        for s_ in syns:
            if len(s_) >= _MIN_SYNONYM_CHARS and s_.lower() != label.lower() and s_ not in keep:
                keep.append(s_)
        out.append({"id": code, "label": label, "synonyms": keep[:8],
                    "definition": _clean(c[4])[:500],
                    "parents": [p for p in (c[2].split("|") if c[2] else []) if p in under]})
    return _write_catalogue(out, dest), {"root": root, "root_label": _clean(rows[root][5])
                                         or _clean(rows[root][3].split("|")[0])}


def _write_source_note(dest: Path, *, name: str, url: str, upstream: dict) -> None:
    """`<file>.source.json`: where a reshaped catalogue came from. Read into the profile's
    provenance (`grouping.catalogue`)."""
    note = {"name": name, "source_url": url, "upstream": upstream, "reshaped": True,
            "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    dest.with_name(dest.name + ".source.json").write_text(json.dumps(note, indent=1) + "\n",
                                                           encoding="utf-8")


def _extract(archive: Path, member: str, into: Path) -> Path:
    """The archive member matching the glob `member`, extracted into `into`."""
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            name = next(n for n in z.namelist() if fnmatch.fnmatch(Path(n).name, member))
            return Path(z.extract(name, into))
    with tarfile.open(archive) as t:
        m = next(m for m in t.getmembers() if m.isfile() and fnmatch.fnmatch(Path(m.name).name, member))
        t.extract(m, into, filter="data")
        return into / m.name


def fetch(name: str, config, out_dir: Path) -> Path:
    """Fetch the built-in `name` (its registry `config`) into `out_dir`; returns the file written."""
    spec = config.fetch or {}
    if not spec:
        raise ValueError(f"{name} has no fetch source in the registry")
    dest = out_dir / config.source
    out_dir.mkdir(parents=True, exist_ok=True)
    url = source_url(spec)
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=f".{name}-") as tmp:
        tmp = Path(tmp)
        got = download(url, tmp / Path(url.split("?")[0].rstrip("/").split("/")[-1]).name)
        if got.name in ("content", ""):  # Zenodo serves a file at .../<name>/content
            got = got.rename(tmp / Path(url.split("/files/")[-1].split("/")[0]).name)
        members = spec.get("member")
        for m in ([members] if isinstance(members, str) else (members or [])):
            got = _extract(got, m, tmp)
        reshape = spec.get("reshape")
        if reshape == "hgnc":
            n = reshape_hgnc(got, dest)
        elif reshape == "chembl":
            n = build_chembl(got, dest)
        elif reshape in ("ich_document_types", "ich_headings", "ncit_subtree"):
            if reshape == "ich_document_types":
                n, upstream = reshape_ich_document_types(got, dest)
            elif reshape == "ich_headings":
                n, upstream = reshape_ich_headings(got, dest)
            else:
                n, upstream = reshape_ncit_subtree(got, dest, root=spec["root"])
            _write_source_note(dest, name=name, url=url,
                               upstream={**upstream, "file": got.name})
        elif reshape:
            raise ValueError(f"{name}: unknown reshape {reshape!r}")
        else:
            shutil.move(str(got), dest)
            n = None
    _log.info("vocab %s: wrote %s%s", name, dest, f" ({n} terms)" if n is not None else "")
    return dest
