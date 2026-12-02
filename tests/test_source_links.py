"""A document's own web links: read from the corpus's link manifest when it is minted, set in place
on a built store by `sagekg links`, written from named columns by `--from-columns`, and shown to the
reader in the query footer, the report and the export."""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import sys

import pytest

from ekg import cli
from ekg.core import DocFormat, Source, SourceLink
from ekg.decode.source import mint_source
from ekg.decode.source_links import (
    MANIFEST_NAME,
    cell_links,
    links_for,
    parse_line,
    read_manifest,
    write_manifest_from_columns,
)
from ekg.links import apply_links, plan_links
from ekg.store.sqlite_store import SqliteStore


@pytest.fixture(autouse=True)
def _own_environment(monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())


def _manifest(root, *lines):
    (root / MANIFEST_NAME).write_text("".join(
        (x if isinstance(x, str) else json.dumps(x)) + "\n" for x in lines), encoding="utf-8")


# --------------------------------------------------------------------------- the manifest
def test_a_manifest_line_gives_the_link_to_cite_and_every_link_by_role():
    rel, url, links = parse_line(json.dumps({
        "rel_path": "./alerts\\A-1.csv", "url": "https://fda.gov/x",
        "links": {"press release": ["https://fda.gov/x", "https://pr.example/y"],
                  "attachments": [{"url": "https://box.example/d", "name": "deck.pdf"}]}}))
    assert rel == "alerts/A-1.csv"                       # a path as any producer writes it
    assert url == "https://fda.gov/x"
    assert [x.url for x in links["press release"]] == ["https://fda.gov/x", "https://pr.example/y"]
    assert links["attachments"] == [SourceLink(url="https://box.example/d", name="deck.pdf")]


def test_without_a_url_the_first_link_of_the_first_role_is_cited():
    _, url, _ = parse_line(json.dumps({"rel_path": "a.pdf",
                                       "links": {"record": [], "page": ["https://record.example/2"]}}))
    assert url == "https://record.example/2"


def test_only_web_links_are_kept_and_a_line_with_none_names_nothing():
    _, url, links = parse_line(json.dumps({"rel_path": "a.pdf", "url": "javascript:alert(1)",
                                           "links": {"x": ["ftp://h/f", "https://ok.example/"]}}))
    assert url == "https://ok.example/" and [x.url for x in links["x"]] == ["https://ok.example/"]
    assert parse_line(json.dumps({"rel_path": "a.pdf", "links": {"x": ["file:///etc/passwd"]}})) is None
    assert parse_line("{not json") is None
    assert parse_line(json.dumps({"url": "https://no.path/"})) is None


def test_bad_lines_are_skipped_and_counted_and_a_later_line_wins(tmp_path):
    _manifest(tmp_path, {"rel_path": "a.pdf", "url": "https://one.example/"}, "{broken",
              {"rel_path": "a.pdf", "url": "https://two.example/"})
    entries, bad = read_manifest(tmp_path)
    assert bad == 1 and entries["a.pdf"][0] == "https://two.example/"


def test_links_for_never_raises(tmp_path):
    assert links_for(tmp_path, "a.pdf") == (None, None)            # no manifest
    (tmp_path / MANIFEST_NAME).mkdir()                              # unreadable manifest
    assert links_for(tmp_path, "a.pdf") == (None, None)


def test_a_minted_document_carries_its_manifest_links(tmp_path):
    (tmp_path / "posters").mkdir()
    doc = tmp_path / "posters" / "a.pdf"
    doc.write_bytes(b"%PDF-1.4")
    _manifest(tmp_path, {"rel_path": "posters/a.pdf", "links": {"record": ["https://r.example/1"]}})
    src = mint_source(doc, sources_dir=tmp_path)
    assert src.source_url == "https://r.example/1"
    assert src.source_links == {"record": [SourceLink(url="https://r.example/1")]}
    other = tmp_path / "posters" / "b.pdf"
    other.write_bytes(b"%PDF-1.4")
    assert mint_source(other, sources_dir=tmp_path).source_url is None


# --------------------------------------------------------------------------- cells and columns
def test_a_cell_holds_links_however_it_is_written():
    inner = json.dumps([{"linkName": "deck.pdf", "linkUrl": "https://box.example/e"}])
    assert cell_links(json.dumps(inner)) == [SourceLink(url="https://box.example/e", name="deck.pdf")]  # JSON in JSON
    assert [x.url for x in cell_links('["https://a.example/1", "https://a.example/1"]')] == ["https://a.example/1"]
    assert [x.url for x in cell_links("see https://a.example/2, and https://b.example/3.")] == [
        "https://a.example/2", "https://b.example/3"]
    assert cell_links("no link here") == [] and cell_links("") == [] and cell_links("[]") == []


_COLUMNS = ["ID", "SOURCELINK", "CITELINEURL", "ATTACHMENTS", "MAILCONTENT"]


def _csv(path, *rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(_COLUMNS)
        for cells in rows:
            w.writerow([cells.get(c, "") for c in _COLUMNS])
    return path


def test_from_columns_writes_the_manifest_in_the_order_the_columns_are_named(tmp_path):
    a = _csv(tmp_path / "a.csv", {"SOURCELINK": json.dumps(["https://fda.gov/x"]),
                                  "CITELINEURL": json.dumps(["https://record.example/1"]),
                                  "ATTACHMENTS": json.dumps(json.dumps([{"linkName": "d.pdf",
                                                                         "linkUrl": "https://box.example/d"}])),
                                  "MAILCONTENT": "x" * 200_000})          # past the stdlib field cap
    b = _csv(tmp_path / "b.csv", {"CITELINEURL": "https://record.example/2"},
             {"CITELINEURL": "https://record.example/3"})               # every row counts
    c = _csv(tmp_path / "c.csv", {"ID": "no links"})
    (tmp_path / "d.pdf").write_bytes(b"%PDF-1.4")                       # not tabular: not read
    csv.field_size_limit(131072)
    n = write_manifest_from_columns(tmp_path, [a, b, c, tmp_path / "d.pdf"],
                                    ["sourcelink", "CITELINEURL", "Attachments"])
    assert (n["tabular"], n["with_links"], n["without_links"]) == (3, 2, 1)
    entries, bad = read_manifest(tmp_path)
    assert bad == 0
    assert entries["a.csv"][0] == "https://fda.gov/x"                   # the first named column wins
    assert entries["a.csv"][1]["Attachments"] == [SourceLink(url="https://box.example/d", name="d.pdf")]
    assert entries["b.csv"][0] == "https://record.example/2"
    assert [x.url for x in entries["b.csv"][1]["CITELINEURL"]] == ["https://record.example/2",
                                                                   "https://record.example/3"]
    with pytest.raises(FileExistsError):                                # a producer's manifest is kept
        write_manifest_from_columns(tmp_path, [a], ["SOURCELINK"])
    write_manifest_from_columns(tmp_path, [b], ["CITELINEURL"], force=True)
    assert set(read_manifest(tmp_path)[0]) == {"b.csv"}


def test_from_columns_reads_excel_workbooks(tmp_path):
    Workbook = pytest.importorskip("openpyxl", reason="openpyxl").Workbook

    wb = Workbook()
    wb.active.append(["Title", "Link"])
    wb.active.append(["Row", "https://sheet.example/1"])
    wb.save(tmp_path / "w.xlsx")
    write_manifest_from_columns(tmp_path, [tmp_path / "w.xlsx"], ["link"])
    assert read_manifest(tmp_path)[0]["w.xlsx"][0] == "https://sheet.example/1"


# --------------------------------------------------------------------------- a built store
def _built(project):
    sys.path.insert(0, os.path.dirname(__file__))
    from _fakes import FakeExtractLLM, write_doc

    from ekg.orchestrate import run_decode, run_ingest

    for i in range(3):
        write_doc(project.sources_dir, f"poster-{i}.md", f"TRIAL-{i} hazard ratio 0.58 body text.")
    _manifest(project.sources_dir, {"rel_path": "poster-0.md", "url": "https://one.example/0"})
    run_decode(project, workers=1)
    note = [{"body": "TRIAL-X OS HR 0.58.", "page": 1,
             "entity_refs": [{"surface": "TRIAL-X", "entity_type": "trial"}]}]
    run_ingest(project, extract_llm=FakeExtractLLM(note))
    os.environ["EKG_PROJECT_T_SOURCES"] = str(project.sources_dir)
    os.environ["EKG_PROJECT_T_DATA"] = str(project.data_dir)
    os.environ["EKG_PROJECT_T_PROFILE"] = "pharma"


def _rows(project):
    c = sqlite3.connect(project.store_path)
    try:
        cols = [r[1] for r in c.execute("PRAGMA table_info(sources)")]
        return {r[cols.index("rel_path")]: dict(zip(cols, r))
                for r in c.execute("SELECT * FROM sources")}, \
            c.execute("SELECT COUNT(*), GROUP_CONCAT(version) FROM nodes").fetchone()
    finally:
        c.close()


def test_links_reach_the_store_through_decode_and_ingest(project):
    _built(project)
    rows, _ = _rows(project)
    assert rows["poster-0.md"]["source_url"] == "https://one.example/0"   # kept through ingest's re-put
    assert rows["poster-1.md"]["source_url"] is None


def test_ekg_links_sets_only_the_two_columns_in_place(project, capsys):
    _built(project)
    before, nodes_before = _rows(project)
    _manifest(project.sources_dir, {"rel_path": "poster-1.md", "url": "https://one.example/1"},
              {"rel_path": "poster-9.md", "url": "https://missing.example/"})
    assert cli.main(["links", "--project", "t"]) == 0                    # dry run
    out = capsys.readouterr().out
    assert "1 document(s) would change" in out and "poster-9.md" in out and "dry run" in out
    assert _rows(project)[0] == before
    assert cli.main(["links", "--project", "t", "--apply"]) == 0
    after, nodes_after = _rows(project)
    assert after["poster-1.md"]["source_url"] == "https://one.example/1"
    assert after["poster-0.md"]["source_url"] == "https://one.example/0"  # unlisted: kept
    for rel in before:                                                    # nothing else changed
        assert {k: v for k, v in after[rel].items() if not k.startswith("source_")} == \
               {k: v for k, v in before[rel].items() if not k.startswith("source_")}
    assert nodes_after == nodes_before                                    # notes and versions untouched
    s = SqliteStore(project.store_path)
    try:
        assert plan_links(s, project.sources_dir).changes == []          # converged
        plan = plan_links(s, project.sources_dir, clear_unlisted=True)
        assert [c.rel_path for c in plan.changes] == ["poster-0.md"]
        rep = apply_links(s, plan)
        assert rep.cleared == 1 and s.get_source(
            next(d for d, (_, r) in s.sources_index().items() if r == "poster-0.md")).source_url is None
    finally:
        s.close()


def test_ekg_links_from_columns_writes_the_manifest_then_fills_the_store(project, capsys):
    _built(project)
    _csv(project.sources_dir / "alert.csv", {"SOURCELINK": json.dumps(["https://fda.gov/z"])})
    (project.sources_dir / MANIFEST_NAME).unlink()
    assert cli.main(["links", "--project", "t", "--from-columns", "SOURCELINK,CITELINEURL"]) == 0
    assert "1 of 1 tabular document(s) have a link" in capsys.readouterr().out
    assert read_manifest(project.sources_dir)[0]["alert.csv"][0] == "https://fda.gov/z"
    assert cli.main(["links", "--project", "t", "--from-columns", "SOURCELINK"]) != 0   # exists


def test_an_older_store_gains_the_columns_and_reads_without_them(tmp_path):
    db = tmp_path / "old.sqlite"
    s = SqliteStore(str(db))
    s.add_source(Source(doc_id="A", filename="a.pdf", rel_path="a.pdf", content_hash="h",
                        format=DocFormat.PDF))
    s.close()
    c = sqlite3.connect(db)                       # the schema before the columns existed
    c.execute("ALTER TABLE sources DROP COLUMN source_url")
    c.execute("ALTER TABLE sources DROP COLUMN source_links")
    c.commit()
    c.close()
    ro = SqliteStore.open_read_only(str(db))
    assert ro.get_source("A").source_url is None  # read-only: no migration, still readable
    ro.close()
    rw = SqliteStore(str(db))
    assert rw.set_source_links("A", "https://a.example/", {"link": [SourceLink(url="https://a.example/")]})
    assert rw.get_source("A").source_url == "https://a.example/"
    assert not rw.set_source_links("nope", None, None)
    rw.close()


def test_a_rebind_keeps_the_links_and_the_text_hash(tmp_path):
    s = SqliteStore(str(tmp_path / "s.sqlite"))
    s.add_source(Source(doc_id="OLD", filename="a.pdf", rel_path="a.pdf", content_hash="h",
                        format=DocFormat.PDF, text_hash="t1", source_url="https://a.example/",
                        source_links={"link": [SourceLink(url="https://a.example/")]}))
    s.rebind_doc("OLD", Source(doc_id="NEW", filename="a.pdf", rel_path="moved/a.pdf",
                               content_hash="h", format=DocFormat.PDF))
    new = s.get_source("NEW")
    assert (new.text_hash, new.source_url) == ("t1", "https://a.example/")
    s.close()


# --------------------------------------------------------------------------- the reader
def test_the_query_footer_report_and_export_show_the_link(project, tmp_path):
    from ekg.core import Node, SourceLocus, Tier
    from ekg.generate.export import export_markdown
    from ekg.query.query import _sources_footer
    from ekg.report.gather import documents

    _built(project)
    s = SqliteStore(project.store_path)
    try:
        doc = next(d for d, (_, r) in s.sources_index().items() if r == "poster-0.md")
        note = Node(node_id=f"{doc}:n0", tier=Tier.PRIMARY, type="x", title="t", body="b",
                    source_provenance=SourceLocus(doc_id=doc, page=1))
        assert "<https://one.example/0>" in _sources_footer(s, [note])
        assert documents(s)["linked"] == 1
        from ekg.core import Edge, EdgeType
        page = Node(node_id="page_e_x", tier=Tier.DERIVED, type="page", title="X", body="X is.")
        s.add_nodes([page])
        s.add_edges([Edge(src="page_e_x", dst=note.node_id, type=EdgeType.DERIVED_FROM)])
        export_markdown(s, tmp_path / "md")
        fm = (tmp_path / "md" / "page_e_x.md").read_text()
        assert 'url: "https://one.example/0"' in fm and 'name: "poster-0.md"' in fm
    finally:
        s.close()
