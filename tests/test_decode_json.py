"""The `.json` decoder renders structured records to prose, independent of domain."""
from __future__ import annotations

import json
from pathlib import Path

from ekg.core.enums import DocFormat
from ekg.decode import decode, get_decoder
from ekg.decode.json import render_json
from ekg.decode.source import infer_format
from ekg.decode.types import DecodeError
from ekg.orchestrate.drivers import _SUPPORTED


def test_json_registered_end_to_end():
    """`.json` is a known format, has a decoder, and is discoverable for ingest."""
    assert infer_format("x.json") is DocFormat.JSON
    assert get_decoder(DocFormat.JSON) is not None
    assert ".json" in _SUPPORTED  # the discover() gate — else .json is silently skipped


def test_renders_labeled_prose_not_raw_json():
    """Output is labeled prose, not a raw or fenced JSON dump."""
    rec = {"briefTitle": "A study of X", "overallStatus": "RECRUITING",
           "conditions": ["breast cancer", "TNBC"]}
    out = render_json(rec)
    assert "```json" not in out and not out.strip().startswith("{")
    assert "**Brief Title**: A study of X" in out       # camelCase -> readable label
    assert "**Overall Status**: RECRUITING" in out
    assert "breast cancer, TNBC" in out                 # scalar list -> inline joined line


def test_generic_no_domain_knowledge():
    """Same-shaped records from different domains (car repair, trial) render to same-shaped prose."""
    car = {"repairJob": {"vehicle": "Honda Civic", "parts": ["brake pad", "rotor"]}}
    out = render_json(car)
    assert "Repair Job" in out and "Honda Civic" in out and "brake pad, rotor" in out
    # Structural equivalence: a same-shaped record from any other domain renders
    # with the same heading/label/inline-list scaffolding — only the content differs.
    trial = {"studyRecord": {"title": "A trial", "conditions": ["breast cancer", "TNBC"]}}
    out2 = render_json(trial)
    def line_kind(ln):  # classify a line by structure, not its words
        if ln.startswith("#"):
            return "heading"
        if ln.startswith("**"):
            return "label"
        return "text"
    shape = lambda s: [line_kind(ln) for ln in s.splitlines() if ln.strip()]
    assert shape(out) == shape(out2)  # identical structural scaffold, different content


def test_top_level_list_and_nesting():
    """Handles a top-level array (FDA label files are lists) and nested objects/arrays."""
    out = render_json([{"a": 1}, {"a": 2}])
    assert "1" in out and "2" in out
    nested = render_json({"outer": {"inner": {"leaf": "value"}}})
    assert "value" in nested and "Outer" in nested and "Leaf" in nested


def test_empties_and_bools_and_scalars():
    """Nulls/empties dropped; booleans humanized; bare scalars pass through."""
    out = render_json({"kept": "yes-value", "dropped": None, "empty_list": [],
                       "flag": True, "count": 0})
    assert "yes-value" in out
    assert "Dropped" not in out and "Empty list" not in out   # empties skipped
    assert "**Flag**: yes" in out                              # bool -> yes/no
    assert "**Count**: 0" in out                               # 0 is a real value, kept


def test_decoder_decode_roundtrip(tmp_path: Path):
    """The decoder integrates with mint_source and yields a single document unit."""
    p = tmp_path / "rec.json"
    p.write_text(json.dumps({"title": "T", "body": "hello"}), encoding="utf-8")
    doc = decode(p, sources_dir=tmp_path)
    assert doc.source.format is DocFormat.JSON
    assert doc.source.decoder_version == "lws.json@1"
    assert len(doc.units) == 1 and doc.units[0].kind == "document"
    assert "hello" in doc.text


def test_invalid_json_raises_decode_error(tmp_path: Path):
    """Malformed JSON -> DecodeError (quarantine `decode_fail`), not a crash."""
    p = tmp_path / "bad.json"
    p.write_text("{not valid json", encoding="utf-8")
    try:
        decode(p, sources_dir=tmp_path)
        assert False, "expected DecodeError"
    except DecodeError:
        pass
