"""`sagekg inventory`: one stat-only walk gives per-folder and subtree totals, reads types the way a
reader would, counts symlinks without following them, keeps each folder's largest files, and inlines
a name that contains `</script>` without breaking the page."""

from __future__ import annotations

import json
import os
import re

from ekg.inventory import render_html, scan, write_inventory
from ekg.inventory.scan import ext_of


def _tree(tmp_path):
    root = tmp_path / "src"
    (root / "a" / "deep").mkdir(parents=True)
    (root / "b").mkdir()
    (root / "empty").mkdir()
    (root / "top.pdf").write_bytes(b"x" * 10)
    (root / "a" / "one.PDF").write_bytes(b"x" * 100)
    (root / "a" / "two.tar.gz").write_bytes(b"x" * 50)
    (root / "a" / "deep" / "notes v1.2 final").write_bytes(b"x" * 5)
    (root / "a" / "deep" / ".hidden").write_bytes(b"")
    (root / "b" / "s.xlsx").write_bytes(b"x" * 7)
    os.symlink(root / "a", root / "b" / "link_to_a")
    return root


def _rows(payload):
    return {r[0]: r for r in payload["dirs"]}


def test_totals_roll_up_and_symlinks_are_not_followed(tmp_path):
    p = scan(_tree(tmp_path))
    t = p["meta"]["totals"]
    assert (t["files"], t["bytes"], t["folders"], t["max_depth"]) == (6, 172, 4, 2)
    assert (t["symlinks"], t["hidden"], t["empty"], t["empty_folders"]) == (1, 1, 1, 1)
    rows = _rows(p)
    a = rows["a"]
    assert (a[3], a[4], a[5], a[6], a[7]) == (2, 150, 4, 155, 1)  # here vs subtree
    assert rows["src"][1] == -1 and rows["deep"][2] == 2
    assert rows["b"][12] == {"lnk": 1} and rows["b"][5] == 1  # the link to a/ adds nothing


def test_types_are_read_case_blind_with_compound_suffixes():
    assert ext_of("one.PDF") == ".pdf"
    assert ext_of("two.tar.gz") == ".tar.gz"
    assert ext_of("notes v1.2 final") == "(none)"
    assert ext_of(".hidden") == "(none)"


def test_each_folder_keeps_its_largest_files_and_counts_all(tmp_path):
    root = tmp_path / "many"
    (root / "leaf").mkdir(parents=True)
    for i in range(10):
        (root / f"f{i}.txt").write_bytes(b"x" * (i + 1))
        (root / "leaf" / f"g{i}.txt").write_bytes(b"x" * (i + 1))
    rows = _rows(scan(root, files_per_dir=3))
    r = rows["many"]                           # has a subfolder: its 3 largest files
    assert r[3] == 10 and r[4] == 55
    assert [f[0] for f in r[11]] == ["f9.txt", "f8.txt", "f7.txt"]
    assert len(rows["leaf"][11]) == 10         # the deepest level lists every file
    capped = _rows(scan(root, files_per_dir=3, files_per_leaf=4))["leaf"]
    assert [f[0] for f in capped[11]] == ["g9.txt", "g8.txt", "g7.txt", "g6.txt"]


def test_excluded_names_are_skipped(tmp_path):
    p = scan(_tree(tmp_path), excludes=["deep", "*.xlsx"])
    assert "deep" not in _rows(p) and p["meta"]["totals"]["files"] == 3


def test_page_inlines_names_that_would_close_a_script(tmp_path):
    root = tmp_path / "x"
    root.mkdir()
    payload = scan(root)
    payload["dirs"][0][0] = "</script><b>bad"
    html = render_html(payload)
    blob = re.search(r'<script id="payload" type="application/json">(.*?)</script>', html, re.S).group(1)
    assert json.loads(blob)["dirs"][0][0] == "</script><b>bad"


def test_write_inventory_writes_page_data_and_summary(tmp_path):
    page, text = write_inventory(_tree(tmp_path), tmp_path / "out")
    out = page.parent
    assert sorted(f.name for f in out.iterdir()) == [
        "inventory_data_src.json", "inventory_report_src.html", "inventory_summary_src.txt"]
    assert page.name == "inventory_report_src.html"
    assert "172 B in 6 files, 4 folders" in text
    assert json.loads((out / "inventory_data_src.json").read_text())["meta"]["totals"]["files"] == 6


def test_a_project_name_heads_the_page_and_names_the_files(tmp_path):
    page, text = write_inventory(_tree(tmp_path), tmp_path / "out", name="project-x")
    assert page.name == "inventory_report_project-x.html"
    assert text.startswith("Name:    project-x\nSource:")
    data = json.loads((page.parent / "inventory_data_project-x.json").read_text())
    assert data["meta"]["name"] == "project-x"


# ---- decode status ---------------------------------------------------------------------

def test_before_decode_each_file_is_decodable_or_not_by_decodes_own_list(tmp_path):
    p = scan(_tree(tmp_path))
    # top.pdf, one.PDF and s.xlsx decode; two.tar.gz, the extensionless file and .hidden do not
    assert p["meta"]["totals"]["decode"] == {"decodable": [3, 117], "not_decodable": [3, 55]}
    rows = _rows(p)
    assert rows["a"][13] == {"decodable": [1, 100], "not_decodable": [1, 50]}
    assert rows["a"][14] == []                                     # nothing to review before decode
    assert {f[0]: f[3] for f in rows["a"][11]} == {"one.PDF": "decodable", "two.tar.gz": "not_decodable"}


def test_after_decode_each_file_has_the_status_the_store_records(tmp_path):
    from ekg.orchestrate import Project, run_decode

    src = tmp_path / "src"
    (src / "ok").mkdir(parents=True)
    (src / "ok" / "report.md").write_text("TRIAL-7 met its primary endpoint in the pivotal study.\n" * 5)
    (src / "ok" / "blank.txt").write_text("")                    # decodes empty: flagged, text kept
    (src / "bad.pdf").write_bytes(b"not a pdf")                  # fails: parked
    (src / "bundle.zip").write_bytes(b"PK")                      # not decodable
    project = Project(name="inv", sources_dir=src, data_dir=tmp_path / "data", profile_name="")
    run_decode(project, workers=1)
    (src / "ok" / "late.md").write_text("Added after the decode pass.\n")   # no record yet: pending
    (src / "ok" / "gone.md").write_text("Decoded, then its text is deleted.\n" * 5)
    run_decode(project, paths=[src / "ok" / "gone.md"], workers=1)
    from ekg.decode import artefact
    from ekg.decode.source import _stable_doc_id
    artefact.doc_path(artefact.text_dir(project.data_dir), _stable_doc_id("ok/gone.md")).unlink()

    p = scan(src, store=project.store_path)
    assert p["meta"]["decode_basis"] == {"store": str(project.store_path)}
    dec = p["meta"]["totals"]["decode"]
    assert {k: v[0] for k, v in dec.items()} == {
        "decoded": 1, "flagged": 1, "parked": 1, "pending": 2, "not_decodable": 1}
    rows = _rows(p)
    assert rows["src"][14] == [["bad.pdf", "parked", "decode_fail"]]
    assert rows["ok"][14] == [["blank.txt", "flagged", "empty_text"]]
    assert {f[0]: f[3] for f in rows["ok"][11]} == {
        "report.md": "decoded", "blank.txt": "flagged", "late.md": "pending", "gone.md": "pending"}


def test_a_remote_corpus_is_inventoried_from_its_listing(tmp_path, monkeypatch):
    from ekg.decode import provider as prov
    from ekg.decode.provider import RcloneProvider, RemoteEntry, resolve_sources

    fake = RcloneProvider("fake:")
    fake._entries = {e.rel_path: e for e in (
        RemoteEntry("Reg/m1/cover.pdf", 1000, "sha1:a", "2026-05-21T10:04:16-07:00", "1"),
        RemoteEntry("Reg/m1/data.zip", 5000, "sha1:b", "2026-05-22T10:04:16Z", "2"),
        RemoteEntry("notes.docx", 300, "sha1:c", None, "3"))}
    monkeypatch.setattr(prov, "_remote", {"fake:": fake})
    p = scan(resolve_sources("rclone:fake:"))
    t = p["meta"]["totals"]
    assert (t["files"], t["bytes"], t["folders"]) == (3, 6300, 2)
    assert t["decode"] == {"decodable": [2, 1300], "not_decodable": [1, 5000]}
    assert p["meta"]["root"] == "rclone:fake:"
    rows = _rows(p)
    assert rows["m1"][2] == 2 and rows["m1"][9] > 0               # depth, and the listing's date
    assert "<!--" not in render_html(p)[:20] and '"decode"' in render_html(p)
