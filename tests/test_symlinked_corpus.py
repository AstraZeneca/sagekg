"""A corpus of symlinks is a normal corpus.

`mint_source` relativizes a path against the corpus root before resolving links, so a document
that is a symlink to a file outside the corpus is identified by its place in the corpus.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ekg.decode import artefact
from ekg.decode.source import mint_source

from _fakes import decode_and_ingest, FakeExtractLLM, write_doc

_NOTE = [{"body": "TRIAL-X OS HR 0.58.", "page": 1,
          "entity_refs": [{"surface": "TRIAL-X", "entity_type": "trial"}]}]


def _farm(tmp_path, n=3):
    """A `store/` of real files and a `corpus/` of symlinks to them."""
    store, corpus = tmp_path / "store", tmp_path / "corpus"
    store.mkdir(), corpus.mkdir()
    for i in range(n):
        (store / f"d_{i}.md").write_text(f"TRIAL-{i} hazard ratio 0.58.", encoding="utf-8")
        (corpus / f"d_{i}.md").symlink_to(store / f"d_{i}.md")
    return store, corpus


def test_a_symlinked_document_is_identified_by_its_place_in_the_corpus(tmp_path):
    store, corpus = _farm(tmp_path, 1)
    src = mint_source(corpus / "d_0.md", sources_dir=corpus)
    assert src.rel_path == "d_0.md"                       # not the store's absolute path
    assert src.filename == "d_0.md"
    # The bytes come from the link's target; only the identity is the corpus's.
    assert src.content_hash == mint_source(store / "d_0.md", sources_dir=store).content_hash


def test_real_files_keep_the_doc_id_they_already_have(tmp_path):
    """For real files, the doc_id matches the one minted from fully resolved paths."""
    root = tmp_path / "real"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "poster.md").write_text("body", encoding="utf-8")
    src = mint_source(root / "sub" / "poster.md", sources_dir=root)
    assert src.rel_path == str(Path("sub") / "poster.md")
    # Minting from resolved paths gives the same doc_id on a corpus of real files.
    assert src.doc_id == mint_source(
        (root / "sub" / "poster.md").resolve(), sources_dir=root.resolve()).doc_id


def test_a_resolved_path_under_a_symlinked_root_still_mints(tmp_path):
    """A resolved path under a symlinked corpus root mints via the resolved-pairing fallback."""
    real, link = tmp_path / "real", tmp_path / "link"
    real.mkdir()
    (real / "doc.md").write_text("body", encoding="utf-8")
    link.symlink_to(real, target_is_directory=True)
    assert mint_source((real / "doc.md").resolve(), sources_dir=link).rel_path == "doc.md"


def test_a_path_outside_the_corpus_still_raises(tmp_path):
    """A file outside the corpus still raises ValueError."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (b / "stray.md").write_text("body", encoding="utf-8")
    with pytest.raises(ValueError, match="not in the corpus"):
        mint_source(b / "stray.md", sources_dir=a)


def test_decode_runs_over_a_symlinked_corpus(project, tmp_path):
    """Decode and ingest over a symlinked corpus: 3 documents decoded, none quarantined."""
    hidden = tmp_path / "elsewhere"
    hidden.mkdir()
    for i in range(3):
        write_doc(hidden, f"poster-{i}.md", f"TRIAL-{i} hazard ratio 0.58 body text.")
        (project.sources_dir / f"poster-{i}.md").symlink_to(hidden / f"poster-{i}.md")

    report = decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1)
    assert (report.ok, report.quarantined) == (3, 0)
    assert len(list(artefact.text_dir(project.data_dir).glob("*.md"))) == 3


def test_the_assays_corpus_port_loads_a_symlink_farm(tmp_path):
    """The assay's `load_sources` loads every document of a symlink farm."""
    from ekg.adapt.ports.sources import load_sources

    _, corpus = _farm(tmp_path, 3)
    snap, _reader = load_sources(corpus, corpus_id="farm")
    assert len(snap.docs) == 3
    assert sorted(d.extra["rel_path"] for d in snap.docs) == ["d_0.md", "d_1.md", "d_2.md"]
