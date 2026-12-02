"""Source coverage (`ekg/lint/coverage.py`): how much of each decoded document reached a note.

Coverage is a measurement, never a failure; the residue names the dropped passages, and a store
with no decoded text on disk reports nothing.
"""

from __future__ import annotations

from datetime import date

from ekg.core import (
    Authority,
    DocFormat,
    EntityRef,
    Node,
    ResolutionMethod,
    Source,
    SourceLocus,
    Tier,
)
from ekg.lint import measure_source_coverage
from ekg.lint.coverage import log_source_coverage

_DOC = (
    "VOL-301 assigns 200 milligrams once daily to the experimental cohort.\n"
    "The primary measure is overall survival, assessed centrally.\n"
    "Amendment 2 replaced the primary measure with progression-free survival.\n"
)


def _src(store, doc_id: str = "A"):
    store.add_source(Source(doc_id=doc_id, filename=f"{doc_id}.pdf", rel_path=f"{doc_id}.pdf",
                            content_hash=doc_id, format=DocFormat.PDF, doc_date=date(2020, 1, 1),
                            authority=Authority.HIGH))


def _note(store, nid: str, doc: str, body: str):
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", title=body[:40],
                          body=body,
                          entity_refs=[EntityRef(surface="VOL-301", entity_type="trial",
                                                 entity_id="e1",
                                                 resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id=doc, page=1))])


def _dump(tmp_path, doc_id: str, text: str):
    d = tmp_path / "decoded_text"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{doc_id}.txt").write_text(text, encoding="utf-8")
    return tmp_path / "decoded_text"


def test_a_dropped_passage_lands_in_the_residue(store, tmp_path):
    """A sentence that produced no note (here, the amendment) appears in the residue."""
    _src(store)
    _note(store, "N1", "A", "VOL-301 assigns 200 milligrams once daily to the experimental cohort.")
    _note(store, "N2", "A", "The primary measure is overall survival, assessed centrally.")
    cov = measure_source_coverage(store, _dump(tmp_path, "A", _DOC))
    assert cov.sources_measured == 1 and cov.passages == 3 and cov.represented == 2
    assert 0.6 < cov.coverage < 0.7
    assert len(cov.residue) == 1
    assert "Amendment 2" in cov.residue[0].text
    assert "amendment" in cov.residue[0].distinctive
    log_source_coverage(cov)  # reporting must never raise


def test_full_representation_leaves_no_residue(store, tmp_path):
    _src(store)
    for i, line in enumerate(_DOC.strip().split("\n")):
        _note(store, f"N{i}", "A", line)
    cov = measure_source_coverage(store, _dump(tmp_path, "A", _DOC))
    assert cov.coverage == 1.0 and cov.residue == []


def test_no_decoded_text_makes_no_observation(store, tmp_path):
    """With no decoded text to compare against, coverage reports no passages rather than 0%."""
    _src(store)
    _note(store, "N1", "A", "VOL-301 assigns 200 milligrams once daily.")
    cov = measure_source_coverage(store, tmp_path / "decoded_text")
    assert cov.passages == 0 and cov.coverage == 1.0
    assert measure_source_coverage(store, None).passages == 0


def test_a_source_whose_dump_is_missing_is_counted_not_guessed(store, tmp_path):
    _src(store, "A")
    _src(store, "B")
    _note(store, "N1", "A", "VOL-301 assigns 200 milligrams once daily to the experimental cohort.")
    _note(store, "N2", "B", "VOL-301 opened 14 sites.")
    cov = measure_source_coverage(store, _dump(tmp_path, "A", _DOC))
    assert cov.sources_measured == 1 and cov.skipped_no_text == 1


def test_short_passages_are_not_measurable(store, tmp_path):
    """Headings and table cells have too few distinctive tokens to measure and are skipped."""
    _src(store)
    _note(store, "N1", "A", "unrelated text")
    cov = measure_source_coverage(store, _dump(tmp_path, "A", "Introduction.\nTable 1.\nPage 2.\n"))
    assert cov.passages == 0


def test_the_measurement_never_fails_a_run(store, tmp_path, project):
    """Lint reports coverage and its residue but never fails because of it; extraction is
    selective by design."""
    from ekg.lint import run_lint

    _src(store)
    _note(store, "N1", "A", "VOL-301 assigns 200 milligrams once daily to the experimental cohort.")
    _dump(project.data_dir, "A", _DOC)
    report = run_lint(project, store=store)
    assert report.source_coverage is not None
    assert report.source_coverage.residue, "the dropped passages must be reported"
    assert report.failed == 0


def test_coverage_is_measured_where_decode_PUT_the_text(store, tmp_path, project):
    """Lint reads the text root recorded in the store, which may differ from
    `<data_dir>/decoded_text`."""
    from ekg.lint import run_lint

    _src(store)
    _note(store, "N1", "A", "VOL-301 assigns 200 milligrams once daily to the experimental cohort.")
    store.set_artefact("decoded_text", _dump(tmp_path / "durable", "A", _DOC))
    report = run_lint(project, store=store)
    assert report.source_coverage is not None
    assert report.source_coverage.sources_measured == 1 and report.source_coverage.passages == 3
