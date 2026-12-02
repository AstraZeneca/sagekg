"""Document-type catalogues: fetch, reshape, check, bind. No network: sources are small fixtures."""

from __future__ import annotations

import io
import json

import pytest

from ekg.adapt.ports import catalogue as CAT
from ekg.resolve import fetch as F
from ekg.resolve.check import check_catalogue
from ekg.resolve.loader import VocabularyConfig, binding_config, load_config

_GC = """<?xml version="1.0" encoding="UTF-8"?>
<gc:CodeList xmlns:gc="http://docs.oasis-open.org/codelist/ns/genericode/1.0/">
  <Identification><ShortName>{short}</ShortName><Version>7</Version></Identification>
  <SimpleCodeList>{rows}</SimpleCodeList>
</gc:CodeList>"""


def _row(**cols):
    vals = "".join(f'<Value ColumnRef="{k}"><SimpleValue>{v}</SimpleValue></Value>'
                   for k, v in cols.items())
    return f"<Row>{vals}</Row>"


def test_ich_document_types_keep_active_rows_and_strip_invisible_characters(tmp_path):
    src = tmp_path / "doc.xml"
    src.write_text(_GC.format(short="ich-document", rows="".join([
        _row(code="ich_document_type_3", description="synopsis​",
             content="Study Report Synopsis", reference="E3 2", status="Active"),
        _row(code="ich_document_type_9", description="old type", content="-", reference="-",
             status="Retired"),
    ])), encoding="utf-8")
    n, ident = F.reshape_ich_document_types(src, tmp_path / "out.csv")
    assert n == 1 and ident["Version"] == "7"
    rows = (tmp_path / "out.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "id,label,synonyms,definition,parents"
    assert rows[1] == "ich_document_type_3,synopsis,Study Report Synopsis,ICH reference: E3 2,"


def test_ich_headings_hang_under_the_nearest_active_heading(tmp_path):
    src = tmp_path / "cou.xml"
    src.write_text(_GC.format(short="ich-cou", rows="".join([
        _row(code="ich_2", description="m2 summaries", status="Retired"),
        _row(code="ich_2.3", description="m2.3 quality overall summary", status="Active"),
        _row(code="ich_2.3.s.1", description="m2.3.s.1 general information", status="Active"),
    ])), encoding="utf-8")
    F.reshape_ich_headings(src, tmp_path / "h.csv")
    rows = [r.split(",") for r in (tmp_path / "h.csv").read_text().splitlines()[1:]]
    assert rows[0][:3] == ["ich_2.3", "m2.3 quality overall summary", "quality overall summary"]
    assert rows[1][0] == "ich_2.3.s.1" and rows[1][-1] == "ich_2.3"     # skips the missing 2.3.s


def test_ncit_subtree_keeps_descendants_and_drops_short_abbreviations(tmp_path):
    src = tmp_path / "Thesaurus.txt"
    lines = [
        "C1\t<iri>\t\tRoot Docs\troot\tRoot Docs\t\t\t",
        "C2\t<iri>\tC1\tTrial Protocol Documentation|Protocol|Prot\tA protocol.\t\t\t\t",
        "C3\t<iri>\tC2\tProtocol Amendment Documentation|Protocol Amendment\t\t\tRetired_Concept\t\t",
        "C4\t<iri>\tC9\tUnrelated\t\t\t\t\t",
    ]
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    n, up = F.reshape_ncit_subtree(src, tmp_path / "n.csv", root="C1")
    assert n == 1 and up["root_label"] == "Root Docs"
    row = (tmp_path / "n.csv").read_text().splitlines()[1]
    assert row.startswith("C2,Trial Protocol Documentation,Protocol,")   # `Prot` is too short
    with pytest.raises(RuntimeError, match="C404"):
        F.reshape_ncit_subtree(src, tmp_path / "x.csv", root="C404")


def test_a_page_link_resolves_against_the_page_and_the_newest_version_wins(monkeypatch):
    page = ('<a href="/files/Pkg_v1.0.9_0.zip">old</a> <a href="/files/Pkg_v1.0.10_0.zip">new</a>'
            '<a href="/files/Other.zip">x</a>')

    class R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(F, "_open", lambda url: R(page.encode()))
    url = F.source_url({"url_dir": "https://example.org/page/standard",
                        "pattern": r"/files/Pkg_v[\d.]+(?:_\d+)?\.zip"})
    assert url == "https://example.org/files/Pkg_v1.0.10_0.zip"
    # A directory listing with relative names still joins under the directory.
    monkeypatch.setattr(F, "_open", lambda url: R(b'<a href="chembl_9_sqlite.tar.gz">'
                                                  b'<a href="chembl_35_sqlite.tar.gz">'))
    assert F.source_url({"url_dir": "https://ftp.example.org/chembl/latest/",
                         "pattern": r"chembl_\d+_sqlite\.tar\.gz"}) == \
        "https://ftp.example.org/chembl/latest/chembl_35_sqlite.tar.gz"


def test_the_registry_marks_catalogues_and_resolve_will_not_bind_one(tmp_path):
    from ekg.orchestrate.drivers import _VOCAB_CONFIG
    configs = {c.name: c for c in load_config(_VOCAB_CONFIG)}
    cats = sorted(n for n, c in configs.items() if c.kind == "document_types")
    assert cats == ["ich_ectd_doc_types", "ich_ectd_headings", "ncit_trial_documents"]
    assert all(configs[n].fetch for n in cats)
    assert configs["mondo"].kind == "vocabulary"

    class B:
        entity_type, vocabulary, strategy = "document", "ich_ectd_doc_types", None

    with pytest.raises(ValueError, match="document-type catalogue"):
        binding_config(B(), configs, tmp_path)


def _write_cat(path, rows, note=None):
    path.write_text("id,label,synonyms,definition,parents\n"
                    + "".join(f"{r}\n" for r in rows), encoding="utf-8")
    if note:
        path.with_name(path.name + ".source.json").write_text(json.dumps(note))


def test_load_catalogues_reads_files_records_provenance_and_keeps_ids_unique(tmp_path):
    _write_cat(tmp_path / "a.csv", ["T1,batch record,BMR,,", "T2,sop,,,"],
               note={"source_url": "https://example.org/a.zip", "upstream": {"Version": "4"},
                     "fetched_at": "2026-11-11T00:00:00Z"})
    _write_cat(tmp_path / "b.csv", ["T1,certificate of analysis,CoA,,"])
    entries, info = CAT.load_catalogues(["a.csv", "b.csv"], vocab_dir=tmp_path)
    assert [e["id"] for e in entries] == ["a.csv:T1", "T2", "b.csv:T1"]
    assert info["n_entries"] == 3 and len(info["sha256"]) == 64
    assert info["files"][0]["source_url"] == "https://example.org/a.zip"
    assert info["files"][0]["upstream_version"] == "4"
    assert CAT.load_catalogues([], vocab_dir=tmp_path) == ([], None)


def test_binding_comes_from_the_flag_then_the_project_and_a_missing_file_names_the_fix(
        tmp_path, monkeypatch):
    monkeypatch.setenv("EKG_PROJECT_ACME_DOC_TYPES", "ich_ectd_doc_types, own.csv")
    assert CAT.doc_types_for("acme", None) == ["ich_ectd_doc_types", "own.csv"]
    assert CAT.doc_types_for("acme", "x.csv") == ["x.csv"]
    assert CAT.doc_types_for(None, None) == []
    with pytest.raises(ValueError, match="sagekg vocab fetch ich_ectd_doc_types"):
        CAT.catalogue_file("ich_ectd_doc_types", tmp_path)
    with pytest.raises(ValueError, match="not a document-type catalogue"):
        CAT.catalogue_file("mondo", tmp_path)


def test_vocab_check_reports_what_would_load_wrongly(tmp_path):
    _write_cat(tmp_path / "ok.csv", ["A,alpha,,,", "B,beta,,,A"])
    assert check_catalogue(tmp_path / "ok.csv") == ([], 2)
    _write_cat(tmp_path / "bad.csv", ["A,alpha,,,B", "B,beta,,,A", "A,again,,,", "C,gamma,,,Z"])
    problems, n = check_catalogue(tmp_path / "bad.csv")
    text = "\n".join(problems)
    assert n == 4
    assert "repeats line 2" in text and "'Z' is not an id" in text and "own ancestor" in text
    (tmp_path / "noid.csv").write_text("name,label\nx,y\n")
    assert "no `id` column" in check_catalogue(tmp_path / "noid.csv")[0][0]


def test_a_vocabulary_config_defaults_to_the_resolver_kind():
    assert VocabularyConfig(name="x").kind == "vocabulary"
