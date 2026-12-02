"""A reply that does not parse is repaired (stray backslashes) or asked again; replies that parse
today give exactly what they gave."""

from __future__ import annotations

import json

import pytest

from ekg.core import DocFormat, Source
from ekg.decode.types import DecodedDocument
from ekg.extract.base import ExtractorSpec, RawNote
from ekg.extract.llm_extractor import (
    LlmExtractor,
    _escape_lone_backslashes,
    _loads_notes,
    _loads_obj,
)
from ekg.profiles import get_profile

_NOTE = {"body": "Lot 42 passed release.", "type": "fact", "entity_refs": [], "page": 1}


def test_valid_escapes_parse_as_before():
    text = json.dumps({"notes": [dict(_NOTE, body='a \\ b "c" \u00e9 \t tab')]})
    assert _loads_obj(text) == json.loads(text)
    assert _escape_lone_backslashes(r'"\\_ \" \u00e9 \n"') == r'"\\_ \" \u00e9 \n"'


def test_stray_backslashes_are_kept_as_text():
    reply = r'{"notes": [{"body": "see \\server\share\_name and 5\% w/v", "type": "fact", "entity_refs": []}]}'
    obj = _loads_obj(reply)
    assert obj["notes"][0]["body"] == r"see \server\share\_name and 5\% w/v"


def test_other_breakage_still_raises():
    with pytest.raises(json.JSONDecodeError):
        _loads_obj('{"notes": [{"body": "a 20" hose", "type": "fact"}]}')


def test_items_that_are_not_notes_are_skipped():
    obj = {"notes": [_NOTE, {"quote": "12 May 2021", "year": 2021}, "stray", dict(_NOTE, body="kept")]}
    assert [n.body for n in _loads_notes(obj)] == ["Lot 42 passed release.", "kept"]


def test_a_list_of_pages_is_its_first_page():
    assert RawNote.model_validate(dict(_NOTE, page=[147, 145, 146])).page == 145


class _Replies:
    """Returns the queued replies in order and counts calls."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def extract(self, system, prompt, *, tier):
        self.calls += 1
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def _run(llm, text="Lot 42 passed release on page one."):
    profile = get_profile("pharma")
    src = Source(doc_id="D", filename="d.pdf", rel_path="d.pdf", content_hash="h", format=DocFormat.PDF)
    spec = ExtractorSpec(genre="other", prompt="Extract the facts.", entity_types=profile.entity_types)
    return LlmExtractor(spec, llm).extract(DecodedDocument(source=src, text=text), profile)


def test_a_broken_reply_is_asked_again():
    good = json.dumps({"notes": [_NOTE], "dates": []})
    llm = _Replies('{"notes": [{"body": "a 20" hose"', good)
    res = _run(llm)
    assert llm.calls == 2 and [n.body for n in res.nodes] == ["Lot 42 passed release."]


def test_a_reply_that_never_parses_still_fails_the_document():
    llm = _Replies('{"notes": [{"body": "broken')
    with pytest.raises(json.JSONDecodeError):
        _run(llm)
    assert llm.calls == 3


def test_a_reply_that_parses_is_asked_once():
    llm = _Replies(json.dumps({"notes": [_NOTE], "dates": []}))
    _run(llm)
    assert llm.calls == 1
