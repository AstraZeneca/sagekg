"""The profile vocabulary: what a domain may declare, and the guards that keep a declaration
from becoming corpus tuning.

`entity_types` and `note_types` are profile enums, declared by the domain and validated at
runtime. Two properties are checked:

1. **Adding a type is safe.** A type with no resolver binding resolves via the alias DB, and an
   undeclared note-type label degrades rather than raises.
2. **Growth is additive, and the names are domain language**, not one source's field names.
"""

from __future__ import annotations

import pytest

from ekg.core import DomainProfile, UnknownEntityTypeError
from ekg.profiles import get_profile, list_profiles

# A frozen baseline of the pharma vocabulary. The test below is a ratchet: dropping a type
# such as `conference` or `platform` fails it.
_PHARMA_ENTITY_TYPES_SEED3 = (
    "asset", "target", "indication", "trial", "company", "conference", "platform",
)
_PHARMA_NOTE_TYPES_SEED3 = (
    "trial_result", "safety", "enrollment", "mechanism", "guidance", "regulatory",
)


def test_the_vocabulary_only_ever_grows():
    """Every baseline pharma type is still declared; a type unused on one corpus is not removed,
    since the vocabulary describes a domain, not a dataset."""
    pharma = get_profile("pharma")
    for t in _PHARMA_ENTITY_TYPES_SEED3:
        assert t in pharma.entity_types, f"entity type {t!r} was removed"
    for t in _PHARMA_NOTE_TYPES_SEED3:
        assert t in pharma.note_types, f"note type {t!r} was removed"


def test_pharma_declares_an_entity_type_for_the_notes_it_already_claimed():
    """Note types `trial_result` and `safety` have matching entity types (`endpoint`,
    `adverse_event`) an extractor can tag."""
    pharma = get_profile("pharma")
    assert "trial_result" in pharma.note_types and "endpoint" in pharma.entity_types
    assert "safety" in pharma.note_types and "adverse_event" in pharma.entity_types
    # Three regulatory genres, so: an author of them, and a thing they act on.
    assert {"agency", "application"} <= set(pharma.entity_types)


def test_every_declared_entity_type_resolves():
    """Every declared entity type has a resolver; unbound types fall back to the alias DB."""
    for name in list_profiles():
        p = get_profile(name)
        for t in p.entity_types:
            b = p.resolver_for(t)
            assert b.entity_type == t
            assert b.strategy in {"alias", "enum", "tree", "rag"}


def test_the_pharma_types_carry_no_vocabulary_they_cannot_load():
    """These pharma types resolve by alias, since their controlled vocabularies (e.g.
    MedDRA, CTCAE) are licensed and not shipped."""
    pharma = get_profile("pharma")
    for t in ("endpoint", "adverse_event", "regimen", "agency", "application"):
        assert pharma.resolver_for(t).strategy == "alias"


def test_an_undeclared_entity_type_is_still_rejected():
    """An undeclared entity type is still rejected; declared ones validate."""
    pharma = get_profile("pharma")
    with pytest.raises(UnknownEntityTypeError):
        pharma.validate_entity_type("biomarker_panel")
    for t in ("endpoint", "adverse_event", "regimen", "agency", "application"):
        assert pharma.validate_entity_type(t) == t


def test_the_new_types_survive_a_real_extraction():
    """Through the extract registry, an `adverse_event` mention does not quarantine its note,
    and an undeclared note-type label degrades to the genre name instead of raising."""
    from ekg.core import DocFormat, Source
    from ekg.decode.types import DecodedDocument, DecodedUnit
    from ekg.extract import build_default_registry

    from _fakes import FakeExtractLLM

    pharma = get_profile("pharma")
    src = Source(doc_id="d_l", filename="label.pdf", rel_path="label.pdf",
                 content_hash="h", format=DocFormat.PDF)
    text = "Grade 3 neutropenia was reported in 12% of patients."
    doc = DecodedDocument(source=src, text=text,
                          units=[DecodedUnit(kind="page", index=1, text=text)])
    reg = build_default_registry(pharma, llm=FakeExtractLLM([
        {"body": "Grade 3 neutropenia in 12% of patients on the 200 mg regimen.",
         "note_type": "label_change", "page": 1,
         "entity_refs": [{"surface": "neutropenia", "entity_type": "adverse_event"}]},
        {"body": "Same finding, filed under a label the profile does not declare.",
         "note_type": "not_a_declared_label", "page": 1,
         "entity_refs": [{"surface": "200 mg q3w", "entity_type": "regimen"}]},
    ]))
    notes = reg.extract("drug_label", doc, pharma).nodes
    assert len(notes) == 2, "an adverse_event mention no longer quarantines the note"
    assert notes[0].type == "label_change"          # declared -> kept
    assert notes[1].type == "drug_label"            # undeclared -> genre name
    assert notes[0].entity_refs[0].entity_type == "adverse_event"


def test_declared_types_are_domain_language_not_one_sources_fields():
    """Type names are lowercase domain terms, not a source's serialized keys or identifier
    formats."""
    forbidden_substrings = ("**", "_module", "struct", "_id", "id_", "://", "{", "}")
    for name in list_profiles():
        p = get_profile(name)
        for t in (*p.entity_types, *p.note_types):
            assert t == t.lower(), f"{name}: {t!r} is not lowercase"
            assert not any(ch.isdigit() for ch in t), f"{name}: {t!r} carries a number"
            for bad in forbidden_substrings:
                assert bad not in t, f"{name}: {t!r} looks like a source field, not a type"


def test_the_other_seed_profile_is_untouched():
    """Pharma vocabulary additions do not appear in the manufacturing profile."""
    mfg = get_profile("manufacturing")
    assert "endpoint" not in mfg.entity_types
    assert "approval" not in mfg.note_types


def test_pharma_guard_pairs_are_oppositions_and_all_of_them_can_fire():
    """Each declared pharma guard pair fires the profile veto, and is not already caught by a
    universal signal."""
    from ekg.harmonize import veto_reason

    pairs = get_profile("pharma").guard_token_pairs
    assert pairs, "pharma declares oppositions the universal signals cannot see"
    for x, y in pairs:
        a, b = f"marker {x} cohort", f"marker {y} cohort"
        assert veto_reason(a, None, b, None, guard_token_pairs=pairs) == "profile-guard-token", \
            f"the declared pair ({x}, {y}) cannot fire"
        # the profile pair does the work, not a universal signal
        assert veto_reason(a, None, b, None) is None, \
            f"({x}, {y}) is already caught by the engine — it does not belong in a profile"


def test_the_other_seed_profile_declares_no_guard_pairs():
    """An empty `guard_token_pairs` is a valid default; the universal signals still apply."""
    assert get_profile("manufacturing").guard_token_pairs == ()


def test_a_profile_must_declare_at_least_one_entity_type():
    """A profile with no entity types is rejected."""
    with pytest.raises(ValueError):
        DomainProfile(name="empty", version="v1", entity_types=())


# --------------------------------------------------------------------------------------
# Genre cues: the same additive and domain-language properties, applied to the per-genre
# text cues, plus coverage of non-US regulatory wording.
# --------------------------------------------------------------------------------------

#: Frozen baseline of the US-origin pharma cues; a ratchet so non-US additions do not
#: replace the US wording.
_PHARMA_CUES_SEED5 = {
    "trial_registration": (
        "eligibility criteria", "inclusion criteria", "exclusion criteria",
        "primary outcome", "secondary outcome", "primary purpose", "study type",
        "intervention model", "allocation", "masking", "healthy volunteers",
        "arms and interventions", "estimated enrollment", "recruitment status",
    ),
    "drug_label": (
        "indications and usage", "dosage and administration",
        "dosage forms and strengths", "warnings and precautions", "adverse reactions",
        "contraindications", "mechanism of action",
    ),
    "regulatory_review": (
        "clinical review", "statistical review", "medical review", "pharmacology review",
        "pharmacology/toxicology review", "chemistry review", "microbiology review",
        "summary review", "multi-disciplinary review", "biopharmaceutics",
        "application number", "team leader", "office director", "signatory authority",
        "medical officer", "proposed indication", "recommendation on regulatory action",
        "benefit-risk",
    ),
    "regulatory_letter": (
        "we have completed our review", "complete response letter", "is approved",
        "supplement approval", "prior approval supplement", "we acknowledge receipt",
        "reference id", "this letter", "sincerely", "dear dr", "marketing authorisation",
    ),
}


def _cues(profile, genre: str) -> tuple[str, ...]:
    from ekg.classify.classify import _cues_for

    return _cues_for(next(g for g in profile.genres if g.name == genre))


def test_the_cue_vocabulary_only_ever_grows():
    """Every baseline cue is still declared alongside any non-US wording."""
    pharma = get_profile("pharma")
    for genre, frozen in _PHARMA_CUES_SEED5.items():
        have = {c.lower() for c in _cues(pharma, genre)}
        for c in frozen:
            assert c in have, f"{genre}: cue {c!r} was removed"


def test_the_regulatory_genres_are_not_single_jurisdiction():
    """Each regulatory genre includes at least one non-US cue (an EU SmPC heading, a public
    assessment report, an EU-CTR field, a non-US decision-letter action)."""
    pharma = get_profile("pharma")
    non_us = {
        "drug_label": "therapeutic indications",            # SmPC 4.1, not "indications and usage"
        "regulatory_review": "public assessment report",    # not "<discipline> review"
        "trial_registration": "date of first enrolment",    # not "estimated enrollment"
        "regulatory_letter": "notice of compliance",        # not "is approved"
    }
    for genre, cue in non_us.items():
        have = {c.lower() for c in _cues(pharma, genre)}
        assert cue in have, f"{genre} recognizes only US wording"


def test_no_cue_names_an_agency_a_registry_or_a_committee():
    """A cue may be jurisdictional wording (`posology`, `rapporteur`) but never names an
    agency, registry or committee."""
    named_bodies = (
        "fda", "ema", "emea", "mhra", "pmda", "cder", "chmp", "health canada",
        "clinicaltrials", "ct.gov", "drugs@fda", "eudract", "nct", "ich",
    )
    for name in list_profiles():
        if name == "drug_regulatory_review":   # measured on an FDA corpus for the paper: shipped as measured
            continue
        p = get_profile(name)
        for g in p.genres:
            for cue in _cues(p, g.name):
                for body in named_bodies:
                    assert body not in cue.lower(), \
                        f"{name}/{g.name}: cue {cue!r} names {body!r}"


def test_no_cue_contains_another_cue():
    """No cue, including the engine's built-in cues, is a substring of another.

    Cues are lowercased substring tests, so a containing cue would score one phrase twice,
    possibly toward a different genre.
    """
    for name in list_profiles():
        p = get_profile(name)
        seen: dict[str, str] = {}
        for g in p.genres:
            for cue in _cues(p, g.name):
                seen.setdefault(cue.lower(), g.name)
        for a in seen:
            for b in seen:
                if a != b and a in b:
                    raise AssertionError(
                        f"{name}: cue {b!r} ({seen[b]}) contains {a!r} ({seen[a]})")


def test_a_non_us_document_classifies_on_the_profiles_cues_alone():
    """Non-US documents with content-addressed filenames and `llm=None` classify on text cues
    alone."""
    from ekg.classify import classify
    from ekg.core import DocFormat, Source
    from ekg.decode.types import DecodedDocument

    pharma = get_profile("pharma")
    docs = {
        "drug_label": (
            "2. QUALITATIVE AND QUANTITATIVE COMPOSITION\nEach tablet contains 50 mg.\n"
            "3. PHARMACEUTICAL FORM\nFilm-coated tablet.\n"
            "4.1 THERAPEUTIC INDICATIONS\nTreatment of adults.\n"
            "4.2 POSOLOGY AND METHOD OF ADMINISTRATION\nOne tablet daily.\n"
            "4.8 UNDESIRABLE EFFECTS\nNausea, fatigue.\n"
            "6.1 LIST OF EXCIPIENTS\nLactose monohydrate.\n"
        ),
        "regulatory_review": (
            "PUBLIC ASSESSMENT REPORT\nRapporteur: Member State A\n"
            "The list of questions adopted at day 120 included one major objection "
            "concerning the non-clinical assessment. The quality assessment was "
            "considered acceptable.\n"
        ),
        "regulatory_letter": (
            "NOTICE OF COMPLIANCE\nA notice of decision has been issued and the "
            "authorisation is granted for the product named above. There are no grounds "
            "for refusal.\n"
        ),
        "trial_registration": (
            "Medical condition to be studied: advanced solid tumours\n"
            "Trial acronym: EXAMPLE-1\nSponsor's protocol code: XY-2026-001\n"
            "Date of first enrolment: 2026-01-15\nTherapeutic area: Oncology\n"
        ),
    }
    for expected, text in docs.items():
        src = Source(doc_id="d_deadbeef", filename="d_deadbeef.txt",
                     rel_path="d_deadbeef.txt", content_hash="d_deadbeef",
                     format=DocFormat.TXT)
        got = classify(DecodedDocument(source=src, text=text, units=[]), pharma, llm=None)
        assert got.genre == expected, f"non-US {expected} read as {got.genre}"


def test_cues_that_match_unrelated_phrases_stay_out_of_the_pharma_profile():
    """Cues that match unrelated phrases stay out of the pharma profile.

    For example, `blinding` matches "unblinding" and a bare `assessment report` matches
    "REMS assessment reporting period".
    """
    pharma = get_profile("pharma")
    everything = {c.lower() for g in pharma.genres for c in _cues(pharma, g.name)}
    for tried_and_rejected in ("blinding", "assessment report", "open label",
                               "informed consent", "principal investigator", "assessor",
                               "pharmacovigilance", "shelf life", "trial design"):
        assert tried_and_rejected not in everything, \
            f"{tried_and_rejected!r} was measured and rejected — see pharma.json"
