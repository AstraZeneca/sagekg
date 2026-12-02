"""One walk of a source folder: per-folder file counts, sizes, types and dates, from `stat` alone.

No file is opened. Symlinks are counted and not followed; an entry or folder that cannot be read is
counted as an error and the walk goes on. Folders are recorded parents first, so every subtree total
is one reverse pass (`_aggregate`).

Each file also gets a decode status. Without a store it is `decodable` or `not_decodable`, by the
extension list `decode` itself uses. With a project's store it is what decode recorded for the file
(`decoded`, `flagged`, `parked`, `excluded`) or `pending` when it has no record yet. A remote corpus
(`rclone:<fs>`) is read from its provider's listing, so nothing is downloaded.
"""

from __future__ import annotations

import heapq
import logging
import os
import re
import sqlite3
import stat
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path

_log = logging.getLogger(__name__)

#: extensions read as one type, not as their last suffix.
COMPOUND = (".tar.gz", ".tar.bz2", ".tar.xz", ".tar.zst")
#: a suffix counts as a type only in this shape; "report v1.2 final" has none.
_EXT_OK = re.compile(r"^\.[a-z0-9_+\-]{1,10}$")
#: the category each known extension falls under; any other is "other".
CATEGORIES = {
    "document": "pdf doc docx docm odt rtf txt md tex epub pages",
    "slides": "ppt pptx pptm pps ppsx odp key",
    "spreadsheet": "xls xlsx xlsm xlsb csv tsv ods numbers",
    "image": "png jpg jpeg gif tif tiff bmp svg webp heic emf wmf ico eps psd ai",
    "audio/video": "mp3 wav m4a aac flac ogg mp4 mov avi mkv wmv webm m4v",
    "archive": "zip tar gz tgz bz2 xz 7z rar zst tar.gz tar.bz2 tar.xz tar.zst",
    "email": "msg eml pst mbox",
    "web": "html htm xhtml mhtml css",
    "data": "json jsonl ndjson xml yaml yml parquet h5 hdf5 sqlite sqlite3 db pkl pickle feather arrow "
            "npy npz rds rdata sas7bdat xpt sav dta avro orc log ini cfg conf toml",
    "code": "py pyc ipynb r rmd js ts java c h cpp hpp cs go rs sh bash ps1 bat sql scala jl m pl rb php",
}
EXT_CAT = {"." + e: cat for cat, exts in CATEGORIES.items() for e in exts.split()}
#: the columns of one folder row in the payload, in order.
COLS = ("name", "parent", "depth", "files_here", "bytes_here", "files_total", "bytes_total",
        "folders_total", "mtime_min", "mtime_max", "ext_here", "largest_here", "flags", "decode_here",
        "attention_here")
_ERRORS_KEPT = 200
#: decode statuses: before decode (extension only), and after it (what the store recorded).
STATUS_BEFORE = ("decodable", "not_decodable")
STATUS_AFTER = ("decoded", "flagged", "parked", "excluded", "pending", "not_decodable")
#: the statuses that list their files in a folder's `attention_here`, with the reason.
_ATTENTION = ("parked", "flagged", "excluded")
_ATTENTION_KEPT = 100  # per folder
#: a folder with no subfolders lists every file, up to this many (the page's deepest level)
FILES_PER_LEAF = 1000


def ext_of(name: str) -> str:
    low = name.lower()
    for c in COMPOUND:
        if low.endswith(c):
            return c
    e = os.path.splitext(low)[1]
    return e if _EXT_OK.match(e) else "(none)"


def _clean(name: str) -> str:
    """Names with bytes that are not UTF-8 come back with surrogate escapes; make them printable."""
    return name.encode("utf-8", "surrogateescape").decode("utf-8", "replace")


@dataclass
class _Folder:
    name: str
    parent: int
    depth: int
    n_files: int = 0
    n_bytes: int = 0
    ext: dict[str, list[int]] = field(default_factory=dict)
    largest: list[tuple[int, str, int]] = field(default_factory=list)  # min-heap of (size, name, mtime)
    t_min: int | None = None
    t_max: int | None = None
    flags: dict[str, int] = field(default_factory=dict)  # err, lnk, hid, empty
    dec: dict[str, list[int]] = field(default_factory=dict)  # status -> [files, bytes]
    attn: list[list[str]] = field(default_factory=list)  # [name, status, reason] for _ATTENTION
    s_files: int = 0
    s_bytes: int = 0
    s_folders: int = 0
    s_min: int | None = None
    s_max: int | None = None

    def bump(self, flag: str) -> None:
        self.flags[flag] = self.flags.get(flag, 0) + 1


def _decodable(name: str) -> bool:
    """What `decode` would read: its own extension filter (`drivers.discover`), applied the same way."""
    from ..orchestrate.drivers import _SUPPORTED

    return Path(name).suffix.lower() in _SUPPORTED


Status = Callable[[str, str], tuple[str, str | None]]


def by_extension(rel_path: str, name: str) -> tuple[str, str | None]:
    """Before decode: whether decode would read the file."""
    return ("decodable" if _decodable(name) else "not_decodable"), None


def from_store(store_path: str | Path) -> Status:
    """After decode: each file's status as the project's store records it, read once, read-only.
    `parked` is a decode that produced no text; `flagged`, text kept with a quality warning;
    `excluded`, a reviewer's drop; `pending`, nothing decoded yet (not reached, a failed fetch, or
    reset for reprocessing). As decode's own check does, a record counts only while its text file
    exists in the text directory the store records (one listing of that directory)."""
    from ..decode import artefact
    from ..decode.source import _stable_doc_id

    con = sqlite3.connect(f"file:{Path(store_path)}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT doc_id, stage, status, reason FROM journal "
                           "WHERE stage IN ('dump_text', 'gigo')").fetchall()
        rec_dir = con.execute("SELECT path FROM artefacts WHERE kind = ?",
                              (artefact.TEXT_DIRNAME,)).fetchone()
    except sqlite3.OperationalError:            # a store without an artefacts table
        rec_dir = None
    finally:
        con.close()
    text_root = Path(rec_dir[0]) if rec_dir else artefact.legacy_text_dir(Path(store_path).parent)
    try:
        texts = {os.path.splitext(n)[0] for n in os.listdir(text_root)}
    except OSError:
        texts = None                            # no text directory to check against
    rec: dict[str, dict[str, tuple[str, str | None]]] = {}
    for doc_id, stage_, status, reason in rows:
        rec.setdefault(doc_id, {})[stage_] = (str(status).lower(), reason)

    def status_of(rel_path: str, name: str) -> tuple[str, str | None]:
        if not _decodable(name):
            return "not_decodable", None
        r = rec.get(_stable_doc_id(rel_path))
        if not r or "dump_text" not in r:
            return "pending", None
        dump, gigo = r["dump_text"], r.get("gigo")
        if dump[0] != "ok":
            return "parked", dump[1]
        if texts is not None and _stable_doc_id(rel_path) not in texts:
            return "pending", None              # its text is gone; decode will redo it
        if gigo and gigo[0] == "error_fatal":
            return "excluded", gigo[1]
        if gigo and gigo[0] == "quarantined":
            return "flagged", gigo[1]
        return "decoded", None

    return status_of


def _count_file(f: _Folder, name: str, size: int, mt: int, rel_path: str, status_of: Status,
                files_per_dir: int) -> None:
    """One file into its folder's totals: size, type, dates, its largest-files list and decode status."""
    f.n_files += 1
    f.n_bytes += size
    slot = f.ext.setdefault(ext_of(name), [0, 0])
    slot[0] += 1
    slot[1] += size
    if name.startswith("."):
        f.bump("hid")
    if size == 0:
        f.bump("empty")
    f.t_min = mt if f.t_min is None else min(f.t_min, mt)
    f.t_max = mt if f.t_max is None else max(f.t_max, mt)
    status, reason = status_of(rel_path, name)
    d = f.dec.setdefault(status, [0, 0])
    d[0] += 1
    d[1] += size
    if status in _ATTENTION and len(f.attn) < _ATTENTION_KEPT:
        f.attn.append([name, status, reason or ""])
    if len(f.largest) < files_per_dir:
        heapq.heappush(f.largest, (size, name, mt, status))
    elif size > f.largest[0][0]:
        heapq.heapreplace(f.largest, (size, name, mt, status))


def _walk(root: Path, files_per_dir: int, excludes: list[str],
          errors: list[list[str]], status_of: Status = by_extension) -> list[_Folder]:
    folders: list[_Folder] = []
    seen, t0 = 0, time.monotonic()
    stack = [(str(root), -1, 0, root.name or str(root))]
    while stack:
        path, parent, depth, name = stack.pop()
        f = _Folder(_clean(name), parent, depth)
        idx = len(folders)
        folders.append(f)
        try:
            it = os.scandir(path)
        except OSError as exc:
            f.bump("err")
            if len(errors) < _ERRORS_KEPT:
                errors.append([_clean(path), f"{type(exc).__name__}: {exc.strerror or exc}"])
            continue
        subdirs = []
        with it:
            for entry in it:
                if excludes and any(fnmatch(entry.name, pat) for pat in excludes):
                    continue
                try:
                    if entry.is_symlink():
                        f.bump("lnk")
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        subdirs.append((entry.path, entry.name))
                        continue
                    st = entry.stat(follow_symlinks=False)
                except OSError as exc:
                    f.bump("err")
                    if len(errors) < _ERRORS_KEPT:
                        errors.append([_clean(entry.path), f"{type(exc).__name__}: {exc.strerror or exc}"])
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue  # sockets, fifos, devices
                size, mt, ename = st.st_size, int(st.st_mtime), _clean(entry.name)
                _count_file(f, ename, size, mt, os.path.relpath(entry.path, root), status_of,
                            files_per_dir)
                seen += 1
                if seen % 20000 == 0:
                    _log.info("inventory: %s files, %s folders, %.0f files/s", f"{seen:,}",
                              f"{len(folders):,}", seen / max(time.monotonic() - t0, 1e-9))
        # children pop in name order, so the record order reads like the tree
        for p, n in sorted(subdirs, key=lambda x: x[1].lower(), reverse=True):
            stack.append((p, idx, depth + 1, n))
    return folders


def _from_listing(root_name: str, entries: Iterable[tuple[str, int, int]], files_per_dir: int,
                  status_of: Status) -> list[_Folder]:
    """The folder records for a listing of `(rel_path, size, mtime)`, as `_walk` builds them for a
    folder on disk: parents before children, so `_aggregate` works unchanged."""
    folders = [_Folder(_clean(root_name), -1, 0)]
    index = {"": 0}
    for seen, (rel, size, mt) in enumerate(sorted(entries), start=1):
        parts = rel.split("/")
        parent = ""
        for depth, part in enumerate(parts[:-1], start=1):
            here = f"{parent}/{part}" if parent else part
            if here not in index:
                index[here] = len(folders)
                folders.append(_Folder(_clean(part), index[parent], depth))
            parent = here
        _count_file(folders[index[parent]], _clean(parts[-1]), size, mt, rel, status_of,
                    files_per_dir)
        if seen % 20000 == 0:
            _log.info("inventory: %s files, %s folders", f"{seen:,}", f"{len(folders):,}")
    return folders


def _remote_entries(provider) -> list[tuple[str, int, int]]:
    from ..decode.provider import _expiry

    out = []
    for e in provider.entries().values():
        try:
            mt = int(_expiry(e.modified)) if e.modified else 0
        except ValueError:
            mt = 0
        out.append((e.rel_path, e.size, mt))
    return out


def _aggregate(folders: list[_Folder]) -> None:
    """Subtree totals, bottom-up: a child always has a larger index than its parent."""
    for f in folders:
        f.s_files, f.s_bytes, f.s_folders, f.s_min, f.s_max = f.n_files, f.n_bytes, 0, f.t_min, f.t_max
    for f in reversed(folders):
        if f.parent < 0:
            continue
        p = folders[f.parent]
        p.s_files += f.s_files
        p.s_bytes += f.s_bytes
        p.s_folders += f.s_folders + 1
        if f.s_min is not None:
            p.s_min = f.s_min if p.s_min is None else min(p.s_min, f.s_min)
            p.s_max = f.s_max if p.s_max is None else max(p.s_max, f.s_max)


def _trim(folders: list[_Folder], files_per_dir: int) -> None:
    """Keep every listed file in a folder with no subfolders; elsewhere only its `files_per_dir`
    largest."""
    has_kids = {f.parent for f in folders if f.parent >= 0}
    for i, f in enumerate(folders):
        if i in has_kids and len(f.largest) > files_per_dir:
            f.largest = heapq.nlargest(files_per_dir, f.largest)
            heapq.heapify(f.largest)


def scan(source: str | Path, *, files_per_dir: int = 25, excludes: list[str] | None = None,
         store: str | Path | None = None, files_per_leaf: int = FILES_PER_LEAF) -> dict:
    """The inventory of `source` as a JSON-ready payload: `meta` (source, time, totals, a sample of
    errors), `cols` and one row per folder in `dirs`, the type→category map and the per-type totals.
    Each folder keeps its `files_per_dir` largest files, and a folder with no subfolders lists every
    file (up to `files_per_leaf`); totals always count every file.

    `source` is a folder, or a remote corpus's virtual root (`decode/provider.py`), read from its
    listing. `store` (a project's store.sqlite) turns each file's decode status from "would decode
    read it" into what decode recorded."""
    from ..decode.provider import is_remote, provider_for

    status_of = from_store(store) if store else by_extension
    keep = max(files_per_dir, files_per_leaf)  # trimmed back to files_per_dir above the deepest level
    excludes = list(excludes or [])
    errors: list[list[str]] = []
    t0 = time.monotonic()
    if is_remote(source):
        provider = provider_for(source)
        root, root_label = Path(source), provider.describe()
        entries = _remote_entries(provider)
        if excludes:
            entries = [e for e in entries
                       if not any(fnmatch(part, pat) for part in e[0].split("/") for pat in excludes)]
        folders = _from_listing(root_label, entries, keep, status_of)
    else:
        root = Path(source).resolve()
        if not root.is_dir():
            raise NotADirectoryError(str(root))
        root_label = str(root)
        folders = _walk(root, keep, excludes, errors, status_of)
    _trim(folders, files_per_dir)
    _aggregate(folders)
    elapsed = time.monotonic() - t0

    rows, ext_total, dec_total = [], {}, {}
    for f in folders:
        rows.append([f.name, f.parent, f.depth, f.n_files, f.n_bytes, f.s_files, f.s_bytes, f.s_folders,
                     f.s_min, f.s_max, f.ext,
                     [[n, s, t, st] for s, n, t, st in sorted(f.largest, reverse=True)],
                     f.flags, f.dec, f.attn])
        for e, (n, b) in f.ext.items():
            s = ext_total.setdefault(e, [0, 0])
            s[0] += n
            s[1] += b
        for k, (n, b) in f.dec.items():
            s = dec_total.setdefault(k, [0, 0])
            s[0] += n
            s[1] += b
    top = folders[0]
    flag_sum = lambda k: sum(f.flags.get(k, 0) for f in folders)  # noqa: E731
    meta = {
        "root": root_label,
        "scanned_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "elapsed_s": round(elapsed, 1),
        "files_per_dir": files_per_dir,
        "files_per_leaf": files_per_leaf,
        "excludes": excludes,
        "totals": {"files": top.s_files, "bytes": top.s_bytes, "folders": top.s_folders,
                   "max_depth": max(f.depth for f in folders),
                   "errors": flag_sum("err"), "symlinks": flag_sum("lnk"), "hidden": flag_sum("hid"),
                   "empty": flag_sum("empty"),
                   "empty_folders": sum(1 for f in folders if f.s_files == 0),
                   "decode": dec_total},
        "decode_basis": {"store": str(store)} if store else {"extension": True},
        "errors_sample": errors,
    }
    return {"meta": meta, "cols": list(COLS), "dirs": rows, "ext_cat": EXT_CAT, "ext_total": ext_total}
