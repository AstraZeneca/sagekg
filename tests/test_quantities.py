"""One quantity, two spellings: the write-side prompt rule and the read-side query expansion.

FTS matches literally, so without expansion a note saying "two hundred milligrams" is not found
by a query for "200 mg".
"""

from __future__ import annotations

from ekg.core import Node, SourceLocus, Tier, int_to_words, numeral_variants, words_to_int
from ekg.extract.llm_extractor import _EXTRACT_SYSTEM
from ekg.store import SqliteStore


def _note(node_id: str, body: str) -> Node:
    return Node(node_id=node_id, tier=Tier.PRIMARY, type="trial_result", title=node_id, body=body,
                source_provenance=SourceLocus(doc_id="d_a", page=1))


# --------------------------------------------------------------- the two conversions

def test_int_to_words_reads_as_prose_writes_it():
    assert int_to_words(2) == "two"
    assert int_to_words(15) == "fifteen"
    assert int_to_words(45) == "forty five"
    assert int_to_words(200) == "two hundred"
    assert int_to_words(250) == "two hundred fifty"
    assert int_to_words(1200) == "one thousand two hundred"


def test_int_to_words_declines_outside_its_range():
    # 0 and 1 are ordinary function words; past a million prose stops spelling numbers out.
    assert int_to_words(0) is None
    assert int_to_words(1) is None
    assert int_to_words(1_000_000) is None
    assert int_to_words(-5) is None


def test_words_to_int_round_trips_every_number_it_claims():
    for n in list(range(2, 200)) + [250, 400, 999, 1000, 1200, 12_500, 999_999]:
        words = int_to_words(n)
        assert words is not None
        assert words_to_int(words.split()) == n, words


def test_a_bare_multiplier_is_not_a_number():
    # "hundreds of sites" — the word used loosely, not a quantity.
    assert words_to_int(["hundred"]) is None
    assert words_to_int(["thousand"]) is None
    assert words_to_int(["milligrams"]) is None
    assert words_to_int([]) is None


# --------------------------------------------------------------- the query expansion

def test_variants_go_both_ways():
    assert numeral_variants("volnaratinib 200 mg once daily") == [["two", "hundred"]]
    assert numeral_variants("two hundred milligrams once daily") == [["200"]]


def test_a_group_is_a_conjunction_so_a_house_style_and_still_matches():
    # The 250 variant is the two words, not the phrase, so "two hundred AND fifty" is reached
    # whatever sits between them.
    assert numeral_variants("250 mg") == [["two", "hundred", "fifty"]]
    assert numeral_variants("two hundred and fifty milligrams") == [["250"]]


def test_nothing_is_added_when_the_text_already_carries_both_spellings():
    assert numeral_variants("a dose of 200 mg (two hundred milligrams)") == []
    assert numeral_variants("progression-free survival") == []
    assert numeral_variants("") == []


def test_small_numbers_are_left_alone():
    # "one" and "zero" as terms would join almost every query and discriminate nothing.
    assert numeral_variants("one of the two arms") == [["2"]]
    assert numeral_variants("1 mg") == []
    assert numeral_variants("0 events") == []


def test_one_query_cannot_grow_without_bound():
    many = " ".join(str(n) for n in range(100, 130))
    assert len(numeral_variants(many)) <= 8


# --------------------------------------------------------------- the retrieval effect

def test_a_dose_written_in_words_is_reachable_by_its_digits():
    store = SqliteStore(":memory:")
    store.add_nodes([
        _note("N_words", "TRIAL-1 gave volnaratinib at a dose of two hundred milligrams once daily."),
        _note("N_other", "TRIAL-2 reported an overall-survival hazard ratio of 0.58."),
    ])
    assert [h.node.node_id for h in store.search("volnaratinib 200 mg dose")] == ["N_words"]
    # and with no drug name to fall back on, so the number is the only thing that can match
    assert [h.node.node_id for h in store.search("200 mg")] == ["N_words"]


def test_a_dose_written_in_digits_is_reachable_by_its_words():
    store = SqliteStore(":memory:")
    store.add_nodes([_note("N_digits", "TRIAL-1 gave volnaratinib at a dose of 200 mg once daily.")])
    assert [h.node.node_id for h in store.search("two hundred milligrams")] == ["N_digits"]


def test_the_expansion_does_not_reach_a_different_number_sharing_a_word():
    # Every group is matched as a conjunction, so `400`'s expansion needs "four" and "hundred";
    # the note saying "two hundred" shares one of those words and is not a match.
    store = SqliteStore(":memory:")
    store.add_nodes([
        _note("N_200", "The dose was two hundred milligrams once daily."),
        _note("N_400", "The dose was four hundred milligrams once daily."),
    ])
    assert [h.node.node_id for h in store.search("400 mg")] == ["N_400"]


# --------------------------------------------------------------- the write-side rules

def test_the_base_prompt_asks_for_the_documents_own_surface_form():
    # The extract prompt asks for the document's own number form and the measured attribute.
    assert "DOCUMENT'S OWN surface form" in _EXTRACT_SYSTEM
    assert "200 mg" in _EXTRACT_SYSTEM
    assert "the attribute it measures" in _EXTRACT_SYSTEM


def test_the_base_prompt_says_a_genre_enumeration_is_not_a_whitelist():
    # An item the genre does not list is still extracted as a note.
    assert "not an exhaustive" in _EXTRACT_SYSTEM
    assert "is still a note" in _EXTRACT_SYSTEM


def test_loosening_the_genre_list_does_not_loosen_the_closed_ones():
    """The prompt pairs "not an exhaustive list" (genre subject matter) with a statement that the
    entity-type lists stay closed, since an invented entity type quarantines the document."""
    assert "SUBJECT MATTER only" in _EXTRACT_SYSTEM
    assert "CLOSED lists" in _EXTRACT_SYSTEM
    assert "leave it untagged" in _EXTRACT_SYSTEM
    # the permission precedes the constraint
    assert _EXTRACT_SYSTEM.index("not an exhaustive") < _EXTRACT_SYSTEM.index("CLOSED lists")
