"""`sagekg vocab`: the built-ins are fetched from their sources and, where no reader takes the source
as published, reshaped into a format the engine reads. Offline: downloads are replaced."""

from __future__ import annotations

import io
import json
import sqlite3
import tarfile
import zipfile

import pytest

from ekg.resolve import fetch as F
from ekg.resolve.loader import load_config


def test_hgnc_becomes_id_label_synonyms_for_approved_genes(tmp_path):
    src = tmp_path / "hgnc.txt"
    src.write_text("hgnc_id\tsymbol\tname\tstatus\talias_symbol\tprev_symbol\talias_name\tprev_name\n"
                   "HGNC:1\tERBB2\terb-b2 receptor\tApproved\tHER2|NEU\tERBB2\t\told name\n"
                   "HGNC:2\tOLD\tgone\tEntry Withdrawn\t\t\t\t\n", encoding="utf-8")
    assert F.reshape_hgnc(src, tmp_path / "hgnc.csv") == 1
    assert (tmp_path / "hgnc.csv").read_text() == (
        "id,label,synonyms\nHGNC:1,ERBB2,HER2|NEU|ERBB2|old name|erb-b2 receptor\n")


def test_chembl_keeps_drugs_past_phase_zero_with_identity_synonyms(tmp_path):
    db = tmp_path / "chembl_99.db"
    con = sqlite3.connect(db)
    con.executescript(
        "CREATE TABLE molecule_dictionary (molregno INT, chembl_id TEXT, pref_name TEXT, max_phase REAL);"
        "CREATE TABLE molecule_synonyms (molregno INT, synonyms TEXT, syn_type TEXT);"
        "CREATE TABLE molecule_hierarchy (molregno INT, parent_molregno INT, active_molregno INT);"
        "INSERT INTO molecule_dictionary VALUES (1,'CHEMBL1','DRUGAMAB',4),(2,'CHEMBL2','TOOL',0),"
        "(3,'CHEMBL3',NULL,2);"
        "INSERT INTO molecule_synonyms VALUES (1,'DRX-2281','RESEARCH_CODE'),(1,'Drugzo','TRADE_NAME'),"
        "(1,'drugamab','INN'),(1,'Drugamabum','LATIN'),(3,'X-3','RESEARCH_CODE');")
    con.commit()
    con.close()
    assert F.build_chembl(db, tmp_path / "out.json") == 2
    assert json.loads((tmp_path / "out.json").read_text()) == [
        {"id": "CHEMBL1", "label": "DRUGAMAB", "synonyms": ["DRX-2281", "Drugzo"]},
        {"id": "CHEMBL3", "label": "CHEMBL3", "synonyms": ["X-3"]}]


def test_chembl_links_a_salt_to_its_parent_but_not_a_prodrug_to_its_active_drug(tmp_path):
    db = tmp_path / "chembl_99.db"
    con = sqlite3.connect(db)
    con.executescript(
        "CREATE TABLE molecule_dictionary (molregno INT, chembl_id TEXT, pref_name TEXT, max_phase REAL);"
        "CREATE TABLE molecule_synonyms (molregno INT, synonyms TEXT, syn_type TEXT);"
        "CREATE TABLE molecule_hierarchy (molregno INT, parent_molregno INT, active_molregno INT);"
        "INSERT INTO molecule_dictionary VALUES (1,'CHEMBL852','MELPHALAN',4),"
        "(2,'CHEMBL1200863','MELPHALAN HYDROCHLORIDE',4),(3,'CHEMBL1456','MYCOPHENOLATE MOFETIL',4),"
        "(4,'CHEMBL866','MYCOPHENOLIC ACID',4);"
        # the salt's parent is the free base; the prodrug is its own parent, active = another compound
        "INSERT INTO molecule_hierarchy VALUES (1,1,1),(2,1,1),(3,3,4),(4,4,4);")
    con.commit()
    con.close()
    F.build_chembl(db, tmp_path / "out.json")
    by_id = {r["id"]: r for r in json.loads((tmp_path / "out.json").read_text())}
    assert by_id["CHEMBL1200863"]["relationships"] == {"form_of": ["CHEMBL852"]}
    assert "relationships" not in by_id["CHEMBL852"]
    assert "relationships" not in by_id["CHEMBL1456"]  # a prodrug is not a form of its active drug


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_an_archive_member_is_found_by_its_name_pattern(tmp_path, kind):
    arc = tmp_path / ("a.zip" if kind == "zip" else "a.tar.gz")
    if kind == "zip":
        with zipfile.ZipFile(arc, "w") as z:
            z.writestr("v1-ror-data.csv", "x")
            z.writestr("v1-ror-data.json", "[]")
    else:
        with tarfile.open(arc, "w:gz") as t:
            data = b"db"
            info = tarfile.TarInfo("chembl_99/chembl_99_sqlite/chembl_99.db")
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    member = "*-ror-data.json" if kind == "zip" else "chembl_*.db"
    got = F._extract(arc, member, tmp_path / "x")
    assert got.is_file() and got.name in ("v1-ror-data.json", "chembl_99.db")


def test_source_urls_resolve_from_a_listing_or_zenodo(monkeypatch):
    class R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_open(url):
        if "zenodo" in url:
            return R(json.dumps({"hits": {"hits": [{"files": [
                {"key": "v2-ror-data.zip", "links": {"self": "https://z/v2-ror-data.zip/content"}}]}]}}).encode())
        return R(b'<a href="chembl_36_sqlite.tar.gz"> <a href="chembl_37_sqlite.tar.gz">')
    monkeypatch.setattr(F, "_open", fake_open)
    assert F.source_url({"url": "https://x/a"}) == "https://x/a"
    assert F.source_url({"url_dir": "https://e/latest/", "pattern": r"chembl_\d+_sqlite\.tar\.gz"}) \
        == "https://e/latest/chembl_37_sqlite.tar.gz"
    assert F.source_url({"zenodo_community": "ror-data", "file": "*-ror-data.zip"}) \
        == "https://z/v2-ror-data.zip/content"


def test_every_built_in_names_a_fetch_source():
    from ekg.orchestrate.drivers import _VOCAB_CONFIG

    for c in load_config(_VOCAB_CONFIG):
        assert c.fetch and any(k in c.fetch for k in ("url", "url_dir", "zenodo_community")), c.name


def test_fetch_writes_the_registry_file_name(tmp_path, monkeypatch):
    from ekg.orchestrate.drivers import _VOCAB_CONFIG

    raw = tmp_path / "raw.txt"
    raw.write_text("hgnc_id\tsymbol\tname\tstatus\nHGNC:5\tA1BG\talpha-1-B glycoprotein\tApproved\n")
    monkeypatch.setattr(F, "source_url", lambda spec: "https://x/hgnc_complete_set.txt")
    monkeypatch.setattr(F, "download", lambda url, dest: dest.write_bytes(raw.read_bytes()) and dest)
    cfg = {c.name: c for c in load_config(_VOCAB_CONFIG)}["hgnc"]
    out = F.fetch("hgnc", cfg, tmp_path / "vocab")
    assert out == tmp_path / "vocab" / "hgnc.csv"
    assert out.read_text().splitlines()[1] == "HGNC:5,A1BG,alpha-1-B glycoprotein"
    assert not [p for p in (tmp_path / "vocab").iterdir() if p.name.startswith(".")]


def test_the_cli_lists_and_refuses_unclear_requests(tmp_path, monkeypatch, capsys):
    from ekg.cli import main

    monkeypatch.setenv("EKG_VOCAB_DIR", str(tmp_path))
    assert main(["vocab", "list"]) == 0
    out = capsys.readouterr().out
    assert all(n in out for n in ("mondo", "hgnc", "chembl", "ror")) and "drug_regulatory_review (indication)" in out
    with pytest.raises(SystemExit, match="unknown: mondoo"):
        main(["vocab", "fetch", "mondoo"])
    monkeypatch.delenv("EKG_VOCAB_DIR")
    with pytest.raises(SystemExit, match="set EKG_VOCAB_DIR"):
        main(["vocab", "fetch", "mondo"])


def test_for_profile_fetches_exactly_what_the_profile_uses(tmp_path, monkeypatch, capsys):
    from ekg.cli import main

    got = []
    monkeypatch.setattr(F, "fetch", lambda name, cfg, folder: got.append(name) or folder / cfg.source)
    assert main(["vocab", "fetch", "--for-profile", "pharma", "--out", str(tmp_path)]) == 0
    assert sorted(got) == ["chembl", "hgnc", "mondo", "ror"]
    assert "warning: chembl downloads" in capsys.readouterr().err
