"""Where a corpus's bytes live: a local folder, or remote storage reached through rclone.

Every stage names a document by its path under `project.sources_dir`. For a local corpus that is
the folder itself. For a remote corpus (`EKG_PROJECT_<NAME>_SOURCES=rclone:<fs>`, any `<fs>` rclone
accepts, e.g. `box,root_folder_id=123456789:`) it is a virtual root, `/__rclone__/<fs>`, that
exists on no disk. Paths under it keep their meaning: the path relative to the root is the remote
path, so `doc_id` follows the same rule, and only the bytes come from elsewhere.

`provider_for(sources_dir)` returns the provider behind a root: a virtual root names its own
`<fs>`, and any other root is a local folder.
A provider answers four questions: which files there are (`paths`), a file's content hash
(`content_hash`), whether a path is present (`exists`) and its web link (`source_url`). Only
`fetch` touches bytes, and only decode calls it: a remote file is copied to scratch, decoded
and deleted, so no copy of the corpus is kept.

A remote corpus is listed once per process with `rclone lsjson`. A Box file is downloaded by its
id with the token rclone keeps (rclone finds a single Box file by path through Box's pre-upload
check, which a viewer may not call); any other backend's file comes through one `rclone rcd`
daemon per process. Either way the login is refreshed in one place, by one locked rclone call,
not in a process per file (Box refresh tokens are single-use).
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

SCHEME = "rclone:"
VIRTUAL_BASE = Path("/__rclone__")

#: Web link per rclone backend type, from the file's id. A backend not listed gets no link;
#: `EKG_SOURCE_URL_TEMPLATE` (with `{id}` and/or `{path}`) overrides for any backend.
_URL_TEMPLATES = {"box": "https://app.box.com/file/{id}"}
URL_TEMPLATE_ENV = "EKG_SOURCE_URL_TEMPLATE"
#: Extra rclone flags for every call, e.g. `--tpslimit 8` (split like a shell would).
RCLONE_ARGS_ENV = "EKG_RCLONE_ARGS"
#: Where fetched files are written while they are decoded (default: the system temp dir).
SCRATCH_ENV = "EKG_SCRATCH_DIR"
#: Seconds one fetch may take before it fails.
FETCH_TIMEOUT_ENV = "EKG_FETCH_TIMEOUT"
_LIST_TIMEOUT = 3600.0
_DAEMON_START_TIMEOUT = 30.0
_BOX_CONTENT = "https://api.box.com/2.0/files/{id}/content"
#: Waits before re-trying a download Box answered 429 or 5xx.
_RETRY_WAITS = (2.0, 8.0, 30.0)


class SourceFetchError(RuntimeError):
    """A remote file could not be fetched. Transient: the document is not parked, and the next
    pass tries it again."""


def resolve_sources(value: str) -> Path:
    """An `EKG_PROJECT_<NAME>_SOURCES` value as the corpus root: the virtual root for
    `rclone:<fs>`, else the folder, with `$VAR`/`~` expanded."""
    if value.startswith(SCHEME):
        fs = value[len(SCHEME):].strip()
        if not fs:
            raise ValueError(f"{value!r}: name the remote after {SCHEME!r}, e.g. rclone:box:Folder")
        return VIRTUAL_BASE / fs
    return Path(os.path.expanduser(os.path.expandvars(value)))


def is_remote(sources_dir: str | Path) -> bool:
    p = Path(sources_dir)
    return p != VIRTUAL_BASE and p.is_relative_to(VIRTUAL_BASE)


class LocalProvider:
    """A corpus in a local folder."""

    remote = False

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def describe(self) -> str:
        return str(self.root)

    def paths(self) -> list[Path]:
        """Every path under the root; `discover` filters them."""
        return list(self.root.rglob("*"))

    def content_hash(self, path: str | Path) -> str:
        from .source import content_hash_file

        return content_hash_file(path)

    def exists(self, rel_path: str) -> bool:
        return (self.root / rel_path).exists()

    def source_url(self, rel_path: str) -> str | None:
        return None

    @contextmanager
    def fetch(self, path: str | Path):
        yield Path(path)


@dataclass(frozen=True)
class RemoteEntry:
    """One remote file as the listing gives it."""

    rel_path: str
    size: int
    content_hash: str
    modified: str | None
    file_id: str | None


def _content_hash(item: dict) -> str:
    """The listing's hash, prefixed with its kind so it never reads as a local sha256. A backend
    that gives no hash falls back to size and modified time, which still changes with the file."""
    hashes = item.get("Hashes") or {}
    for kind in ("sha256", "sha1", "md5"):
        if hashes.get(kind):
            return f"{kind}:{hashes[kind]}"
    return f"rclone:{item.get('Size')}:{item.get('ModTime')}"


def _expiry(value: str) -> float:
    """An rclone token expiry (`…T15:09:13.763331132Z`, `…T15:05:35.705494-04:00`) as epoch
    seconds; the fraction is cut to microseconds, which `fromisoformat` reads."""
    m = re.fullmatch(r"(.+?)(?:\.(\d+))?(Z|[+-]\d\d:\d\d)?", str(value).strip())
    if m is None:
        raise ValueError(f"unreadable token expiry {value!r}")
    base, frac, zone = m.groups()
    stamp = base + (f".{frac[:6]}" if frac else "") + ("+00:00" if zone in (None, "Z") else zone)
    return datetime.fromisoformat(stamp).timestamp()


def _backend_type(fs: str, rclone: str) -> str | None:
    """The rclone backend behind `fs`: `:box,…:` names it; otherwise the configured remote's type."""
    if fs.startswith(":"):
        return fs[1:].split(",")[0].split(":")[0] or None
    name = fs.split(":")[0].split(",")[0]
    try:
        out = subprocess.run([rclone, "listremotes", "--long"], capture_output=True, text=True,
                             timeout=60, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        remote, _, kind = line.partition(":")
        if remote.strip() == name:
            return kind.strip() or None
    return None


class RcloneProvider:
    """A remote corpus behind any rclone `fs`. Listed once; fetched through one daemon."""

    remote = True

    def __init__(self, fs: str, *, rclone: str = "rclone"):
        self.fs = fs
        self.root = VIRTUAL_BASE / fs
        self.rclone = rclone
        self._entries: dict[str, RemoteEntry] | None = None
        self._backend_type: str | None = None
        self._backend_known = False
        self._lock = threading.Lock()
        self._daemon: subprocess.Popen | None = None
        self._url: str | None = None
        self._token_lock = threading.Lock()
        self._token: str | None = None
        self._token_expiry = 0.0

    def describe(self) -> str:
        return f"{SCHEME}{self.fs}"

    def _args(self) -> list[str]:
        return shlex.split(os.environ.get(RCLONE_ARGS_ENV, ""))

    # ---------------------------------------------------------------- listing
    def _list(self) -> list[dict]:
        cmd = [self.rclone, "lsjson", "-R", "--files-only", "--hash", self.fs, *self._args()]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=_LIST_TIMEOUT,
                                  check=False)
        except FileNotFoundError as exc:
            raise SourceFetchError(f"rclone not found ({self.rclone}); install it to read "
                                   f"{self.describe()}") from exc
        if proc.returncode != 0:
            raise SourceFetchError(f"listing {self.describe()} failed: {proc.stderr.strip()[-500:]}")
        return json.loads(proc.stdout or "[]")

    def entries(self) -> dict[str, RemoteEntry]:
        with self._lock:
            if self._entries is None:
                items = self._list()
                self._entries = {
                    i["Path"]: RemoteEntry(rel_path=i["Path"], size=int(i.get("Size") or 0),
                                           content_hash=_content_hash(i),
                                           modified=i.get("ModTime"), file_id=i.get("ID"))
                    for i in items if not i.get("IsDir")}
            return self._entries

    def _rel(self, path: str | Path) -> str:
        return str(PurePosixPath(Path(path).relative_to(self.root)))

    def _entry(self, path: str | Path) -> RemoteEntry:
        rel = self._rel(path)
        entry = self.entries().get(rel)
        if entry is None:
            raise FileNotFoundError(f"{rel} is not in {self.describe()}")
        return entry

    def paths(self) -> list[Path]:
        return [self.root / rel for rel in self.entries()]

    def content_hash(self, path: str | Path) -> str:
        return self._entry(path).content_hash

    def exists(self, rel_path: str) -> bool:
        return rel_path in self.entries()

    def backend(self) -> str | None:
        """The rclone backend type behind `fs` (`box`, `s3`, …), looked up once."""
        if not self._backend_known:
            self._backend_type = _backend_type(self.fs, self.rclone)
            self._backend_known = True
        return self._backend_type

    def source_url(self, rel_path: str) -> str | None:
        template = (os.environ.get(URL_TEMPLATE_ENV, "").strip()
                    or _URL_TEMPLATES.get(self.backend() or ""))
        entry = self.entries().get(rel_path)
        if not template or entry is None:
            return None
        if "{id}" in template and not entry.file_id:
            return None
        return template.format(id=entry.file_id or "", path=rel_path)

    # ---------------------------------------------------------------- Box, by file id
    def _remote_name(self) -> str | None:
        """The configured remote `fs` names; None for an on-the-fly `:backend,…:` fs."""
        return None if self.fs.startswith(":") else self.fs.split(":")[0].split(",")[0]

    def _read_token(self) -> None:
        proc = subprocess.run([self.rclone, "config", "dump"], capture_output=True, text=True,
                              timeout=60, check=False)
        try:
            tok = json.loads(json.loads(proc.stdout)[self._remote_name()]["token"])
            self._token = tok["access_token"]
            self._token_expiry = _expiry(tok["expiry"])
        except (ValueError, KeyError, TypeError) as exc:
            raise SourceFetchError(f"no Box token for {self.describe()} in rclone's config "
                                   f"({type(exc).__name__}: {exc})") from exc

    def _refresh_token(self) -> None:
        """One cheap call through rclone, which refreshes an expiring token and saves it."""
        subprocess.run([self.rclone, "lsjson", "--max-depth", "1", "--dirs-only", self.fs,
                        *self._args()], capture_output=True, text=True, timeout=300, check=False)

    def _box_token(self, *, stale: str | None = None) -> str:
        """A current access token. `stale` is a token Box just refused: refresh unless another
        thread already has."""
        with self._token_lock:
            due = self._token is None or time.time() >= self._token_expiry - 5
            if stale is not None and stale == self._token:
                due = True
            if due:
                if self._token is not None:
                    self._refresh_token()
                self._read_token()
            return self._token

    def _download_box(self, entry: RemoteEntry, dest: Path, timeout: float) -> None:
        url = _BOX_CONTENT.format(id=entry.file_id)
        token, refreshed = self._box_token(), False
        for attempt in range(len(_RETRY_WAITS) + 1):
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r, dest.open("wb") as fh:
                    shutil.copyfileobj(r, fh, 1 << 20)
                return
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and not refreshed:
                    token, refreshed = self._box_token(stale=token), True
                    continue
                if (exc.code == 429 or exc.code >= 500) and attempt < len(_RETRY_WAITS):
                    time.sleep(_RETRY_WAITS[attempt])
                    continue
                raise SourceFetchError(f"fetching {entry.rel_path}: Box answered {exc.code} "
                                       f"{exc.reason}") from exc
            except OSError as exc:
                if attempt < len(_RETRY_WAITS):
                    time.sleep(_RETRY_WAITS[attempt])
                    continue
                raise SourceFetchError(f"fetching {entry.rel_path}: {exc}") from exc

    # ---------------------------------------------------------------- fetching
    def _start_daemon(self) -> str:
        with self._lock:
            if self._url is not None and self._daemon is not None and self._daemon.poll() is None:
                return self._url
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            cmd = [self.rclone, "rcd", f"--rc-addr=127.0.0.1:{port}", "--rc-no-auth", *self._args()]
            try:
                self._daemon = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                                stderr=subprocess.DEVNULL)
            except FileNotFoundError as exc:
                raise SourceFetchError(f"rclone not found ({self.rclone})") from exc
            atexit.register(self.close)
            url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + _DAEMON_START_TIMEOUT
            while time.monotonic() < deadline:
                try:
                    self._call(url, "rc/noop", {}, timeout=5)
                    self._url = url
                    return url
                except (OSError, SourceFetchError):
                    if self._daemon.poll() is not None:
                        break
                    time.sleep(0.2)
            self.close()
            raise SourceFetchError(f"the rclone daemon for {self.describe()} did not start")

    @staticmethod
    def _call(url: str, method: str, params: dict, *, timeout: float) -> dict:
        req = urllib.request.Request(f"{url}/{method}", data=json.dumps(params).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            try:
                detail = json.loads(detail).get("error", detail)
            except ValueError:
                pass
            raise SourceFetchError(f"{method}: {detail}") from exc

    @contextmanager
    def fetch(self, path: str | Path):
        """The file's bytes in scratch, under its own name, deleted on exit."""
        entry = self._entry(path)
        by_id = self.backend() == "box" and entry.file_id and self._remote_name()
        url = None if by_id else self._start_daemon()
        scratch = os.environ.get(SCRATCH_ENV) or None
        tmp = Path(tempfile.mkdtemp(prefix="ekg-fetch-", dir=scratch))
        try:
            name = PurePosixPath(entry.rel_path).name
            timeout = float(os.environ.get(FETCH_TIMEOUT_ENV) or 1800)
            local = tmp / name
            if by_id:
                self._download_box(entry, local, timeout)
            else:
                try:
                    self._call(url, "operations/copyfile",
                               {"srcFs": self.fs, "srcRemote": entry.rel_path,
                                "dstFs": str(tmp), "dstRemote": name}, timeout=timeout)
                except OSError as exc:
                    raise SourceFetchError(f"fetching {entry.rel_path}: {exc}") from exc
            if not local.is_file() or local.stat().st_size != entry.size:
                got = local.stat().st_size if local.is_file() else "nothing"
                raise SourceFetchError(f"fetching {entry.rel_path}: expected {entry.size} bytes, "
                                       f"got {got}")
            yield local
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def close(self) -> None:
        if self._daemon is not None and self._daemon.poll() is None:
            self._daemon.terminate()
            try:
                self._daemon.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._daemon.kill()
        self._daemon, self._url = None, None


_remote: dict[str, RcloneProvider] = {}
_remote_lock = threading.Lock()


def provider_for(sources_dir: str | Path):
    """The provider behind a corpus root. One `RcloneProvider` per remote per process, so the
    listing and the daemon are shared by every stage and worker thread."""
    root = Path(sources_dir)
    if not is_remote(root):
        return LocalProvider(root)
    fs = str(root.relative_to(VIRTUAL_BASE))
    with _remote_lock:
        prov = _remote.get(fs)
        if prov is None:
            prov = _remote[fs] = RcloneProvider(fs, rclone=shutil.which("rclone") or "rclone")
        return prov
