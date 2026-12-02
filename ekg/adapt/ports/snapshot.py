"""Adapter: a frozen corpus directory -> `CorpusSnapshot` + a `TextReader`.

Read-only: a frozen corpus is a fixed population whose `slice_hash` is quoted in run
manifests. Any directory in the layout below loads; the caller names which one.

Expected layout:

    <slice>/slice.json                 slice_id, n_docs, slice_hash, source_dump, ...
    <slice>/selection/meta.jsonl       doc_id, valid_time, authority, genre, date_source
    <slice>/corpus_manifest.jsonl      doc_id, content_hash, txt_path, meaningful_text_len
    <slice>/txt/<doc_id>.txt           the decoded text (symlinked into the dump)

`genre` in `meta.jsonl` is ground truth derived outside ekg from the source's own record
types, not the classifier's output, so measuring the classifier against it is not circular.

A frozen slice is content-addressed: filenames are `d_<hash>.txt` and no original filename
or container format survives, so the classifier's filename and format terms are inert and
accuracy is a cue-only lower bound (see `ports/classifier.py`). `load_snapshot` reports read
counts explicitly so a reproduction that reads a different number is visible.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from ekg.adapt.contract import CorpusSnapshot, DocRecord  # noqa: E402

log = logging.getLogger(__name__)

#: Where the label -> genre coarsening comes from: the corpus, not this module. A corpus may
#: label more finely than the profile's genres, and only its author knows how labels coarsen.
#: Read from `slice.json` first (a key beside `slice_hash`, so inside the freeze digest), then
#: a `label_map.json` sidecar.
LABEL_MAP_KEY = "label_map"
LABEL_MAP_SIDECAR = "label_map.json"


@dataclass
class SnapshotTextReader:
    """`TextReader` over a slice's `txt/` tree.

    Returns None, not "", for an unreadable file, so the caller can count a missing file (a
    corpus defect) separately from empty text (the classifier's empty-text case).
    """

    root: Path
    unreadable: list[str]

    def read(self, doc: DocRecord, limit: int | None = None) -> str | None:
        p = self.root / doc.text_path if not Path(doc.text_path).is_absolute() \
            else Path(doc.text_path)
        try:
            with p.open(encoding="utf-8", errors="replace") as fh:
                return fh.read() if limit is None else fh.read(limit)
        except OSError:
            self.unreadable.append(doc.doc_id)
            return None


def load_snapshot(name: str, root: Path) -> tuple[CorpusSnapshot, SnapshotTextReader]:
    """Load the corpus `name` under `root`. Labels come from `selection/meta.jsonl`, hashes and
    text paths from `corpus_manifest.jsonl`; a doc present in meta but absent from the manifest
    still gets a record with the conventional `txt/<doc_id>.txt` path, so a manifest gap
    surfaces as an unreadable file rather than as a missing document.

    `root` is required; the caller resolves it (`commands._root`, from `$EKG_SOURCES_DIR`). The
    label -> genre coarsening comes from the corpus (`_label_map`)."""
    base = Path(root) / name
    if not base.is_dir():
        raise FileNotFoundError(f"no such frozen corpus: {base}")

    meta = _read_jsonl(base / "selection" / "meta.jsonl")
    manifest = {r["doc_id"]: r for r in _read_jsonl(base / "corpus_manifest.jsonl")}
    declared = _slice_hash(base)
    label_map = _label_map(base, {r.get("genre") for r in meta} - {None})

    docs: list[DocRecord] = []
    for row in meta:
        doc_id = row["doc_id"]
        man = manifest.get(doc_id, {})
        label = row.get("genre")
        docs.append(
            DocRecord(
                doc_id=doc_id,
                text_path=man.get("txt_path") or f"txt/{doc_id}.txt",
                genre_label=label,
                # Stratum defaults to the mapped label: a frozen slice carries no separate
                # sampling frame. The default is recorded in the artefact.
                stratum=label_map.get(label, label) if label else "?",
                filename="",   # content-addressed: no original filename survives
                fmt="txt",
                content_hash=man.get("content_hash"),
                meaningful_text_len=man.get("meaningful_text_len"),
                extra={
                    "valid_time": row.get("valid_time"),
                    "authority": row.get("authority"),
                    "date_source": row.get("date_source"),
                    "date_type": row.get("date_type"),
                },
            )
        )

    snapshot = CorpusSnapshot(
        corpus_id=name,
        docs=tuple(docs),
        label_map=label_map,
        source=str(base),
        declared_hash=declared,
    )
    return snapshot, SnapshotTextReader(root=base, unreadable=[])


def _label_map(base: Path, labels: set[str]) -> dict[str, str]:
    """The corpus's own label -> genre coarsening: `slice.json`'s `label_map`, else a
    `label_map.json` sidecar, else IDENTITY over the labels observed.

    The identity fallback warns when the corpus is labelled: identity claims the label
    vocabulary already is the profile's genre vocabulary, and a wrong map lands silently in
    `DocRecord.stratum`, skewing the stratified sample. An unlabelled corpus gets no warning.
    """
    for src, raw in ((f"{base.name}/slice.json `{LABEL_MAP_KEY}`", _slice_json(base).get(LABEL_MAP_KEY)),
                     (f"{base.name}/{LABEL_MAP_SIDECAR}", _read_json(base / LABEL_MAP_SIDECAR))):
        if isinstance(raw, dict) and raw:
            mapping = {str(k): str(v) for k, v in raw.items()}
            missing = sorted(labels - set(mapping))
            if missing:
                log.warning("%s maps no genre for %d observed label(s): %s — those pass through "
                            "unmapped", src, len(missing), ", ".join(missing))
            return mapping
    if labels:
        log.warning("%s supplies no `%s` in slice.json and no %s, so its %d label(s) are taken as "
                    "genre names unchanged: %s. If this corpus labels more finely than the profile "
                    "declares genres, ship the map with the corpus — the strata are drawn from it.",
                    base, LABEL_MAP_KEY, LABEL_MAP_SIDECAR, len(labels), ", ".join(sorted(labels)))
    return {lbl: lbl for lbl in sorted(labels)}


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:                              # noqa: BLE001 — absent/unreadable is not an error
        return None


def _slice_json(base: Path) -> dict:
    got = _read_json(base / "slice.json")
    return got if isinstance(got, dict) else {}


def _read_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


def _slice_hash(base: Path) -> str | None:
    got = _slice_json(base).get("slice_hash")
    return str(got) if got else None
