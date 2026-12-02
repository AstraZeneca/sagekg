"""Source providers: a corpus in remote storage, read through rclone, behaves like a local folder.

A fake `rclone` on PATH serves `lsjson`, `listremotes` and a minimal `rcd` from a local folder and
logs every fetch, so the tests can tell when a file's bytes are read: listing, hashing, linking,
skipping and measuring must read none; only decode fetches, and it leaves nothing in scratch.
"""

from __future__ import annotations

import hashlib
import os
import sys

import pytest

from ekg.decode import provider as prov
from ekg.decode.provider import (
    VIRTUAL_BASE,
    LocalProvider,
    SourceFetchError,
    is_remote,
    provider_for,
    resolve_sources,
)
from ekg.decode.source import _stable_doc_id, content_hash_of, mint_source
from ekg.orchestrate import Project, run_decode
from ekg.orchestrate.drivers import discover

_FAKE_RCLONE = r'''#!{python}
import hashlib, http.server, json, os, re, shutil, sys
from pathlib import Path

root = Path(os.environ["FAKE_RCLONE_ROOT"])
log = Path(os.environ["FAKE_RCLONE_LOG"])
args = sys.argv[1:]

def note(line):
    with log.open("a") as fh:
        fh.write(line + "\n")

if args[0] == "lsjson":
    note("lsjson")
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            out.append({{"Path": rel, "Name": p.name, "Size": p.stat().st_size,
                        "ModTime": "2026-05-21T10:04:16-07:00", "IsDir": False,
                        "Hashes": {{"sha1": hashlib.sha1(p.read_bytes()).hexdigest()}},
                        "ID": str(int(hashlib.sha1(rel.encode()).hexdigest()[:8], 16))}})
    print(json.dumps(out))
elif args[0] == "listremotes":
    print("fake: " + os.environ.get("FAKE_RCLONE_TYPE", "s3"))
elif args[:2] == ["config", "dump"]:
    note("config dump")
    token = {{"access_token": os.environ.get("FAKE_RCLONE_TOKEN", "t1"),
             "expiry": "2999-01-01T00:00:00.123456789Z"}}
    print(json.dumps({{"fake": {{"type": "box", "token": json.dumps(token)}}}}))
elif args[0] == "rcd":
    port = int(next(a for a in args if a.startswith("--rc-addr=")).rsplit(":", 1)[1])
    fail = os.environ.get("FAKE_RCLONE_FAIL")

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{{}}")
            if self.path == "/operations/copyfile":
                src = body["srcRemote"]
                note("fetch " + src)
                if fail and re.search(fail, src):
                    self.send_response(500); self.end_headers()
                    self.wfile.write(json.dumps({{"error": "simulated outage"}}).encode())
                    return
                shutil.copyfile(root / src, Path(body["dstFs"]) / body["dstRemote"])
            self.send_response(200); self.end_headers(); self.wfile.write(b"{{}}")

    http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """A remote corpus: its files under `root`, read through the fake rclone as `rclone:fake:`."""
    bin_dir, root, scratch = tmp_path / "bin", tmp_path / "remote", tmp_path / "scratch"
    for d in (bin_dir, root, scratch):
        d.mkdir()
    exe = bin_dir / "rclone"
    exe.write_text(_FAKE_RCLONE.format(python=sys.executable))
    exe.chmod(0o755)
    log = tmp_path / "rclone.log"
    log.touch()
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_RCLONE_ROOT", str(root))
    monkeypatch.setenv("FAKE_RCLONE_LOG", str(log))
    monkeypatch.setenv("EKG_SCRATCH_DIR", str(scratch))
    monkeypatch.delenv("EKG_SOURCE_URL_TEMPLATE", raising=False)
    monkeypatch.setattr(prov, "_remote", {})
    project = Project(name="r", sources_dir=resolve_sources("rclone:fake:"),
                      data_dir=tmp_path / "data", profile_name="pharma")

    class Remote:
        pass

    r = Remote()
    r.root, r.scratch, r.project = root, scratch, project
    r.log = lambda: [line for line in log.read_text().splitlines() if line]
    r.fetches = lambda: [line[6:] for line in r.log() if line.startswith("fetch ")]

    def add(rel: str, text: str) -> None:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    r.add = add
    yield r
    for p in prov._remote.values():
        p.close()


_BODY = "TRIAL-7 reported an overall-survival hazard ratio of 0.58 in the pivotal readout."


def test_a_plain_path_is_a_local_folder_exactly_as_before(tmp_path):
    assert resolve_sources(str(tmp_path)) == tmp_path
    assert not is_remote(tmp_path)
    assert isinstance(provider_for(tmp_path), LocalProvider)


def test_an_rclone_value_is_a_virtual_root_that_keeps_the_remote_name():
    root = resolve_sources("rclone:box,root_folder_id=123456789:")
    assert root == VIRTUAL_BASE / "box,root_folder_id=123456789:" and is_remote(root)
    with pytest.raises(ValueError):
        resolve_sources("rclone:")


def test_listing_hashing_and_linking_read_no_bytes(remote, monkeypatch):
    monkeypatch.setenv("FAKE_RCLONE_TYPE", "box")
    remote.add("Regulatory/m1/cover letter.md", _BODY)
    paths = discover(remote.project.sources_dir)
    assert [p.name for p in paths] == ["cover letter.md"]
    src = mint_source(paths[0], sources_dir=remote.project.sources_dir)
    rel = "Regulatory/m1/cover letter.md"
    assert src.rel_path == rel and src.doc_id == _stable_doc_id(rel)  # the local doc_id rule
    sha1 = hashlib.sha1(_BODY.encode()).hexdigest()
    assert src.content_hash == f"sha1:{sha1}"
    assert content_hash_of(paths[0], remote.project.sources_dir) == src.content_hash
    assert src.source_url.startswith("https://app.box.com/file/")
    assert remote.fetches() == [] and remote.log().count("lsjson") == 1   # listed once


def test_a_url_template_overrides_the_backend_link(remote, monkeypatch):
    monkeypatch.setenv("EKG_SOURCE_URL_TEMPLATE", "https://example.org/files/{path}")
    remote.add("a.md", _BODY)
    [p] = discover(remote.project.sources_dir)
    assert mint_source(p, sources_dir=remote.project.sources_dir).source_url == \
        "https://example.org/files/a.md"


def test_decode_fetches_each_file_once_and_keeps_no_copy(remote):
    remote.add("TMF/report.md", _BODY)
    remote.add("CMC/batch.txt", "Batch 12 released on 2024-03-01.")
    rep = run_decode(remote.project, workers=1)
    assert rep.ok == 2 and rep.quarantined == 0
    assert sorted(remote.fetches()) == ["CMC/batch.txt", "TMF/report.md"]
    assert list(remote.scratch.iterdir()) == []                          # evicted after decode
    store = remote.project.open_store()
    try:
        assert store.get_source(_stable_doc_id("TMF/report.md")).content_hash.startswith("sha1:")
    finally:
        store.close()

    again = run_decode(remote.project, workers=1)                        # resume: nothing fetched
    assert again.skipped == 2 and len(remote.fetches()) == 2


def test_parallel_decode_shares_one_daemon(remote, oncology):
    for i in range(6):
        remote.add(f"d{i}.md", f"{_BODY} Document {i}.")
    rep = run_decode(remote.project, workers=4)
    assert rep.ok == 6 and len(remote.fetches()) == 6
    assert list(remote.scratch.iterdir()) == []


def test_a_failed_fetch_is_retried_next_pass_not_parked(remote, monkeypatch):
    remote.add("ok.md", _BODY)
    remote.add("flaky.md", _BODY + " Second copy.")
    monkeypatch.setenv("FAKE_RCLONE_FAIL", "flaky")
    rep = run_decode(remote.project, workers=1)
    assert rep.ok == 1 and rep.by_reason == {"fetch_failed": 1}
    assert list(remote.scratch.iterdir()) == []

    for p in prov._remote.values():                                      # the outage ends
        p.close()
    monkeypatch.delenv("FAKE_RCLONE_FAIL")
    again = run_decode(remote.project, workers=1)
    assert again.ok == 1 and again.skipped == 1


def test_a_missing_file_is_not_fetched(remote):
    remote.add("a.md", _BODY)
    p = provider_for(remote.project.sources_dir)
    with pytest.raises(FileNotFoundError):
        p.content_hash(remote.project.sources_dir / "gone.md")
    assert not p.exists("gone.md") and p.exists("a.md")


def test_a_fetch_error_names_the_file(remote, monkeypatch):
    remote.add("x.md", _BODY)
    monkeypatch.setenv("FAKE_RCLONE_FAIL", "x")
    p = provider_for(remote.project.sources_dir)
    with pytest.raises(SourceFetchError, match="simulated outage"), \
            p.fetch(remote.project.sources_dir / "x.md"):
        pass
    assert list(remote.scratch.iterdir()) == []


def test_the_profile_reader_uses_decoded_text_and_fetches_nothing(remote):
    from ekg.adapt.ports.sources import DecodedTextReader, load_sources

    remote.add("a.md", _BODY)
    with pytest.raises(FileNotFoundError, match="decode"):
        load_sources(remote.project.sources_dir, project="r", data_dir=remote.project.data_dir)
    run_decode(remote.project, workers=1)
    fetched = len(remote.fetches())
    snap, reader = load_sources(remote.project.sources_dir, project="r",
                                data_dir=remote.project.data_dir)
    assert isinstance(reader, DecodedTextReader)
    assert "0.58" in reader.read(snap.docs[0])
    assert len(remote.fetches()) == fetched


def test_a_local_fetch_is_the_file_itself(tmp_path):
    f = tmp_path / "a.md"
    f.write_text(_BODY)
    with LocalProvider(tmp_path).fetch(f) as local:
        assert local == f
    assert f.exists()


def test_a_box_file_downloads_by_id_and_a_refused_token_is_refreshed_once(remote, monkeypatch):
    """Box is read by file id (a viewer may not use the path lookup rclone's Box backend makes);
    a 401 refreshes the token through rclone, once, and the download is retried."""
    import io
    import urllib.error

    monkeypatch.setenv("FAKE_RCLONE_TYPE", "box")
    remote.add("IP/portfolio.md", _BODY)
    [path] = discover(remote.project.sources_dir)
    p = provider_for(remote.project.sources_dir)
    file_id = p.entries()["IP/portfolio.md"].file_id
    seen = []

    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout):
        seen.append((req.full_url, req.headers["Authorization"]))
        if len(seen) == 1:
            monkeypatch.setenv("FAKE_RCLONE_TOKEN", "t2")              # rclone refreshes to t2
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)
        return Reply((remote.root / "IP/portfolio.md").read_bytes())

    monkeypatch.setattr(prov.urllib.request, "urlopen", urlopen)
    with p.fetch(path) as local:
        assert local.read_text() == _BODY and local.name == "portfolio.md"
    assert seen == [(f"https://api.box.com/2.0/files/{file_id}/content", "Bearer t1"),
                    (f"https://api.box.com/2.0/files/{file_id}/content", "Bearer t2")]
    assert remote.fetches() == []                                       # no daemon involved
    assert list(remote.scratch.iterdir()) == []

