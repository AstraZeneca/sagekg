"""The profile shelf: seed JSON reached by name, an artefact reached by path.

`test_profile_vocab.py` tests what the seeds declare; this file tests how the engine loads and
binds them. `DomainProfile` uses pydantic's default `extra="ignore"`, so an undeclared key would
validate and vanish; the round-trip tests catch that.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ekg.profiles import _SEEDS, get_profile, list_profiles, load_profile


def test_the_shelf_is_the_table_and_nothing_else():
    assert "drug_regulatory_review" in list_profiles()
    assert sorted(_SEEDS) == list_profiles()


@pytest.mark.parametrize("name", sorted(_SEEDS))
def test_each_row_names_a_file_that_defines_the_profile_the_row_claims(name):
    path = _SEEDS[name]
    assert path.exists(), f"{name} names {path}, which is not there"
    assert path.suffix == ".json"
    # The key and the profile's own `name` agree, so artefacts stamped with it name the right domain.
    assert get_profile(name).name == name


@pytest.mark.parametrize("name,version", [("pharma", "seed-7"), ("manufacturing", "seed-1"), ("onco_conference", "seed-1")])
def test_the_conversion_preserved_the_version_verbatim(name, version):
    # A profile's version is its identity downstream: pages, claims and notes are invalidated
    # against it.
    assert get_profile(name).version == version


@pytest.mark.parametrize("name", sorted(_SEEDS))
def test_nothing_in_the_file_is_silently_dropped_on_load(name):
    """Re-dumping the loaded profile reproduces the file exactly.

    An undeclared key shows up as missing from the re-dump, and a value pydantic coerced shows
    up as changed.
    """
    path = _SEEDS[name]
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    round_tripped = get_profile(name).model_dump(mode="json")
    assert round_tripped == on_disk, (
        f"{path.name} does not survive a load: "
        f"keys only in the file = {sorted(set(on_disk) - set(round_tripped))}, "
        f"keys only after loading = {sorted(set(round_tripped) - set(on_disk))}"
    )


@pytest.mark.parametrize("name", sorted(_SEEDS))
def test_the_files_are_written_the_one_canonical_way(name):
    """Each seed file is in canonical JSON layout (indent 2, sorted keys), so hand edits give
    readable diffs."""
    path = _SEEDS[name]
    canonical = json.dumps(get_profile(name).model_dump(mode="json"),
                           indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    assert path.read_text(encoding="utf-8") == canonical, (
        f"{path.name} is not canonically formatted — regenerate it with "
        "json.dumps(..., indent=2, sort_keys=True, ensure_ascii=False) + newline"
    )


def test_an_unknown_name_says_what_is_known():
    with pytest.raises(KeyError) as e:
        get_profile("finance")
    assert "finance" in str(e.value) and "drug_regulatory_review" in str(e.value)


def test_a_bad_path_raises_naming_the_path_not_a_bare_name(tmp_path):
    # A missing, malformed or invalid profile file raises ValueError naming the path.
    missing = tmp_path / "nope.json"
    with pytest.raises(ValueError, match=str(missing)):
        load_profile(missing)

    junk = tmp_path / "junk.json"
    junk.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match=str(junk)):
        load_profile(junk)

    incomplete = tmp_path / "incomplete.json"          # valid JSON, not a valid profile
    incomplete.write_text('{"name": "x", "version": "1", "entity_types": []}', encoding="utf-8")
    with pytest.raises(ValueError, match=str(incomplete)):
        load_profile(incomplete)


def test_load_profile_reads_a_measured_artefact_from_anywhere(tmp_path):
    """`load_profile` reads a profile artefact from any path without adding it to the shelf."""
    art = tmp_path / "clinical_research@a1-12db82382025.json"
    art.write_text(json.dumps({"name": "clinical_research", "version": "a1-12db82382025",
                               "entity_types": ["trial", "condition"]}), encoding="utf-8")
    p = load_profile(art)
    assert p.name == "clinical_research" and p.version == "a1-12db82382025"
    assert p.entity_types == ("trial", "condition")
    assert "clinical_research" not in list_profiles(), "loading by path must not join the shelf"


def test_importing_the_package_reads_nothing_off_disk():
    """Importing `ekg.profiles` loads no profile file; seeds load lazily from an explicit table.

    Runs in a subprocess because the cache is already warm here. Lazy loading keeps a malformed
    file's failure local to the profile that names it.
    """
    probe = ("import ekg.profiles as P, json\n"
             "print(json.dumps({'loaded': sorted(P._LOADED), 'shelf': sorted(P._SEEDS)}))\n")
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parents[1])
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["loaded"] == [], f"import read {out['loaded']} off disk"
    assert out["shelf"] == ["drug_regulatory_review"]


# --- the binding: EKG_PROJECT_<NAME>_PROFILE takes a name or a path --------------------------
# The shelf is keyed by name alone; the path form binds one specific edition of a profile.


def _artefact(dirpath, name="clinical_research", version="a1-12db82382025"):
    p = Path(dirpath) / f"{name}@{version}.json"
    p.write_text(json.dumps({"name": name, "version": version,
                             "entity_types": ["trial", "condition"]}), encoding="utf-8")
    return p


def test_a_project_binds_a_shelf_name(monkeypatch, tmp_path):
    from ekg.orchestrate.project import Project
    monkeypatch.setenv("EKG_PROJECT_SHELFY_PROFILE", "pharma")
    monkeypatch.setenv("EKG_PROJECT_SHELFY_DATA", str(tmp_path))
    assert Project.load("shelfy").profile.name == "pharma"


def test_a_project_binds_one_measured_edition_by_path(monkeypatch, tmp_path):
    from ekg.orchestrate.project import Project
    art = _artefact(tmp_path)
    monkeypatch.setenv("EKG_PROJECT_PATHY_PROFILE", str(art))
    monkeypatch.setenv("EKG_PROJECT_PATHY_DATA", str(tmp_path))
    p = Project.load("pathy").profile
    assert (p.name, p.version) == ("clinical_research", "a1-12db82382025")
    assert "clinical_research" not in list_profiles(), "a path binding must not join the shelf"


def test_two_editions_of_one_profile_stay_distinct(monkeypatch, tmp_path):
    """Two editions with the same `profile.name`, bound by path, keep their distinct versions."""
    from ekg.orchestrate.project import Project
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = _artefact(tmp_path / "a", "clinical_research", "a1-0f781a6815f1")
    b = _artefact(tmp_path / "b", "clinical_research", "a1-12db82382025")
    seen = set()
    for label, art in (("EA", a), ("EB", b)):
        monkeypatch.setenv(f"EKG_PROJECT_{label}_PROFILE", str(art))
        monkeypatch.setenv(f"EKG_PROJECT_{label}_DATA", str(tmp_path))
        seen.add(Project.load(label).profile.version)
    assert seen == {"a1-0f781a6815f1", "a1-12db82382025"}


def test_the_discriminator_is_the_json_suffix_and_not_a_filesystem_probe(monkeypatch, tmp_path):
    """A binding is a path only if it ends in `.json`; a file named like a shelf entry in the
    working directory does not change its meaning."""
    from ekg.orchestrate.project import Project
    monkeypatch.setenv("EKG_PROJECT_SLUGGY_PROFILE", "pharma")
    monkeypatch.setenv("EKG_PROJECT_SLUGGY_DATA", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pharma").write_text("not a profile", encoding="utf-8")
    assert Project.load("sluggy").profile.name == "pharma"   # still the shelf


def test_a_path_binding_expands_env_vars_and_tilde(monkeypatch, tmp_path):
    from ekg.orchestrate.project import Project
    (tmp_path / "profile").mkdir()
    art = _artefact(tmp_path / "profile")
    monkeypatch.setenv("MY_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("EKG_PROJECT_EXPANDY_PROFILE", "$MY_RUN_DIR/profile/" + art.name)
    monkeypatch.setenv("EKG_PROJECT_EXPANDY_DATA", str(tmp_path))
    assert Project.load("expandy").profile.version == "a1-12db82382025"


def test_a_missing_artefact_fails_loud_naming_the_path(monkeypatch, tmp_path):
    # A missing artefact raises on first access; there is no fallback to a default profile.
    from ekg.orchestrate.project import Project
    gone = tmp_path / "nope.json"
    monkeypatch.setenv("EKG_PROJECT_GONEY_PROFILE", str(gone))
    monkeypatch.setenv("EKG_PROJECT_GONEY_DATA", str(tmp_path))
    proj = Project.load("goney")           # load() does not read the file
    with pytest.raises(ValueError, match=str(gone)):
        _ = proj.profile


def test_a_path_binding_is_read_once(monkeypatch, tmp_path):
    """`Project.profile` caches a path-bound profile after the first read."""
    from ekg.orchestrate.project import Project
    art = _artefact(tmp_path)
    monkeypatch.setenv("EKG_PROJECT_CACHEY_PROFILE", str(art))
    monkeypatch.setenv("EKG_PROJECT_CACHEY_DATA", str(tmp_path))
    proj = Project.load("cachey")
    first = proj.profile
    art.unlink()                            # a second read would now fail
    assert proj.profile is first
