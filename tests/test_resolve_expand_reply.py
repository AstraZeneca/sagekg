"""`expand` takes its answer only from a single `NAME:` line of the model's reply."""

import pytest

from ekg.resolve import adjudicator
from ekg.resolve.adjudicator import ClaudeAdjudicator, _expanded_name


@pytest.mark.parametrize("reply,name", [
    ("NAME: Oropharyngeal squamous cell carcinoma", "Oropharyngeal squamous cell carcinoma"),
    ("name: `Hexokinase 2`\n", "Hexokinase 2"),
    ("The mention is an acronym.\nNAME: National Clinical Trials Network", "National Clinical Trials Network"),
    ("NONE", None),
    ("NAME: NONE", None),
    ("OPSCC expands to oropharyngeal squamous cell carcinoma", None),        # no NAME line
    ("NAME: Oxycodone hydrochloride\nhmm, wait\nNAME: Roxicodone", None),     # two answers
    ("", None),
])
def test_only_one_name_line_is_an_answer(reply, name):
    assert _expanded_name(reply) == name


def test_expand_uses_the_parsed_name(monkeypatch):
    monkeypatch.setattr(adjudicator, "call_claude",
                        lambda *a, **k: "Reasoning first.\nNAME: Becton Dickinson")
    assert ClaudeAdjudicator().expand("BD", "organization") == "Becton Dickinson"
