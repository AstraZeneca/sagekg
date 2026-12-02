"""Stage 2 (normative leaves): put the decisions no corpus can settle to a human.

Four leaves are not measurable in principle:

  `genres[].authority`          how much the institution trusts a kind of document. A corpus
                               shows frequency and consistency, not authority.
  `date_rules.role_priority`    which date means "when this was true". A role left out of the
                               tuple cannot win at all, so this is both an ordering and a
                               definition of validity.
  `date_rules.source_priority`  the engine calls its default "a judgment, not a law".
  `guard_token_pairs`          which distinctions must never be merged; only a domain expert
                               knows when conflating two tokens is an error rather than a synonym.

Five further questions:

  `merge_types:genres`        do any of these genres name one kind of document? Asked first,
                              because the `authority:<genre>` questions are keyed by genre name.
  `merge_types:entity_types`  do any of these entity types name one kind of thing?
  `merge_types:note_types`    do any of these note types name one kind of statement?
  `admit_reviewable_cues`     which cues parked as `reviewable` by the leak scan should ship anyway?
  `genre:<genre>`             is this grouped genre one kind of document: keep, rename or drop?
                              Asked when Stage 1 recorded the genre's member labels (`children`).

All three merges share one shape: one question per set, `kind="pairs"`,
`<name to keep>|<name to drop>`, `default=[]`, and one Stage 3 rule. Candidate pairs are ranked
evidence inside the question, never a gate on asking it. The consequence differs: a type's support
was measured corpus-wide, so a type merge needs no re-measurement, while a genre merge cannot
recover cues the two genres condemned in each other. `admit_reviewable_cues` is asked only when
there are parked rows. Resolver vocabulary is not asked; see "Resolvers are not a leaf" in
`leaves.py`.

Each brief can be answered without reading the corpus: it carries the measurement behind it, the
engine default, what declining means, and for `role_priority` the roles the accepted patterns
produce.

This stage makes no model call, and validates every answer against the engine's live enums when
the answers file is read. Answers arrive only as a hand-edited JSON file; no decider name is
recorded, since the pipeline cannot verify one.

Binding and carry-forward
-------------------------
The rulings artefact records the measurables digest it was answered against, and Stage 3 refuses
any other. Within that, `carry_forward` may reuse a previous human answer per question when its
`inputs_digest` (`_answer_space`) is unchanged, the value still validates, and this run declined
it. Each reuse is recorded in `carried_forward`, each non-reuse in `not_carried`, and the ruling's
source is `operator_carried`. How each question behaves as the corpus grows:

  `authority:<genre>`        space is the `Authority` enum and the genre name; usually carries.
  `role_priority`            space includes the presets in full, so revising an engine preset
                             re-asks. A newly produced role lands in evidence, not the space.
  `source_priority`          space is the `date_source` enum; usually carries.
  `guard_token_pairs`        space includes the measured candidates, so a new attested pair
                             re-asks.
  `merge_types:*`            space is the set of names, so a new name re-asks.
  `genre:<genre>`            space is the genre's member labels and the other genre names, so a
                             regrouping re-asks.
  `admit_reviewable_cues`    space is the set of parked `(genre, phrase)` rows; carries only when
                             that set is unchanged.

Stage 2 is the only stage that needs this, because its input is a person: Stages 1 and 3 resume
from the content-addressed cassette, and Stage 4 is stateless. Previous answers are read from the
materialized `rulings.json`, never a bookkeeping file.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..contract import canonical_hash
from .artefact import ArtefactError, link, utc_now, write_artefact

#: How a decided value came to be. `measured`: the operator accepted the measured recommendation;
#: `operator`: answered this run; `operator_carried`: an answer reused from an earlier rulings
#: artefact (see `carry_forward`); `engine_default`: declined or equal to the default. On a
#: `merge_types:` question `engine_default` means "no change".
SOURCES = ("measured", "operator", "operator_carried", "engine_default")

#: The answer shapes a question may take. Stage 2 never mints a `ratified` status.
DECISION_KINDS = ("choice", "ranking", "map", "pairs", "text")


class Stage2Error(RuntimeError):
    """An answer the engine would reject, or a brief that cannot be built."""


# ------------------------------------------------------------------------------ briefs

def _accepted(leaves: Mapping, leaf_id: str) -> list[dict]:
    return [e for e in leaves.get(leaf_id, {}).get("entries", []) if e.get("accepted")]


#: How many candidate pairs a merge question shows; the rest are counted in `n_pairs_not_shown`.
MERGE_PAIRS_SHOWN = 20

#: Pair signals that come from a Stage 1 measurement rather than the names (genres only).
#: `_same_class_signals` ranks these above lexical signals.
MEASURED_PAIR_SIGNALS = ("corpus_vocabulary_collision", "probe_called_them_one_class")

#: What each signal means. A merge question carries only the entries for signals that fired.
SIGNALS_MEAN: dict[str, str] = {
    "shared_word": "the two names share a word, so they may name one class at two grains "
                   "(`safety` and `safety_information`)",
    "name_contains": "every word of one name is in the other — the narrower name is a special "
                     "case of the wider one, or the same thing",
    "shared_instance": "the SAME surface string was attested for both names, which is the corpus "
                       "saying one thing has two classes",
    "corpus_vocabulary_collision": "each condemns the other's proposed cue language under this "
                                   "run's own leak rule, so the two are competing to describe "
                                   "one kind of document",
    "probe_called_them_one_class": "the probe read documents from both groups and called them "
                                   "one form and function",
}

#: The `why` for the entity-type and note-type merge questions. The genre question has its own,
#: because a genre merge invalidates measurements.
_TYPE_MERGE_WHY = (
    "{a_what} is matched BY EXACT STRING: {cite}. So two names for one class break nothing — they "
    "SPLIT. The extractor tags {thing} under whichever of the two names the prompt led it to in "
    "that document, and everything keyed by type downstream then sees two half-populated classes "
    "instead of one. Merging costs no re-measurement, which is the difference from a genre merge: "
    "a type's support was measured against the whole corpus, not relative to a partition, so "
    "nothing becomes stale when two of them become one."
)

_SUPPORT_FIELDS = ("stability", "n_evidence", "n_docs", "n_held_out_docs", "n_attested",
                   "n_instances_claimed")


def _type_support(entry: Mapping) -> dict:
    """The measured support behind one type, whichever of the two verifiers produced it.

    Entity types are verified by held-out attestation and note types by round stability, so the
    fields differ. Absent fields are omitted rather than written as 0, which would read as a
    measurement that came back empty.
    """
    out = {k: entry[k] for k in _SUPPORT_FIELDS if entry.get(k) is not None}
    if entry.get("attested"):
        out["attested_examples"] = [str(a) for a in entry["attested"]][:4]
    return out


def _words(value: str) -> frozenset[str]:
    return frozenset(t for t in str(value).replace("_", " ").split() if t)


def _same_class_signals(names: Sequence[str], *,
                        surfaces: Mapping[str, Sequence[str]] | None = None,
                        measured: Mapping[frozenset, Mapping] | None = None,
                        ) -> tuple[list[dict], int]:
    """Rank the pairs of names that MIGHT be one class. Returns (shown, n_not_shown).

    Shared by all three merge questions. Optional inputs:

      `surfaces`  the strings attested for each name (entity types only); enables
                  `shared_instance`.
      `measured`  pair -> {"signals": [...], "detail": {...}} for pairs Stage 1 measured
                  (genres only, from `genres[]merge_candidates`).

    The lexical signals (`shared_word`, `name_contains`, `shared_instance`) use no model call and
    no tuned cutoff. A pair is listed if any signal fires. Order: pairs with a measured signal
    first, then by signal count, shared-word count, and name. This is a reading order, not a
    verdict.
    """
    names = [str(n) for n in names]
    words = {v: _words(v) for v in names}
    surf = {str(k): {str(a).strip().lower() for a in (v or ())}
            for k, v in (surfaces or {}).items()}
    measured = dict(measured or {})
    out: list[dict] = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pre = measured.get(frozenset((a, b))) or {}
            mes = [str(s) for s in (pre.get("signals") or ())]
            shared = sorted(words[a] & words[b])
            both = sorted(surf.get(a, set()) & surf.get(b, set()))
            signals = []
            if shared:
                signals.append("shared_word")
            if words[a] and words[b] and (words[a] <= words[b] or words[b] <= words[a]):
                signals.append("name_contains")
            if both:
                signals.append("shared_instance")
            if not signals and not mes:
                continue
            out.append({"pair": [a, b], "signals": [*mes, *signals], "shared_words": shared,
                        **({"shared_instances": both[:4]} if both else {}),
                        **dict(pre.get("detail") or {})})
    out.sort(key=lambda p: (-sum(1 for s in p["signals"] if s in MEASURED_PAIR_SIGNALS),
                            -len(p["signals"]), -len(p["shared_words"]), p["pair"]))
    return out[:MERGE_PAIRS_SHOWN], max(0, len(out) - MERGE_PAIRS_SHOWN)


#: What each number on a parked-cue row means, shown on the `admit_reviewable_cues` question.
CUE_NUMBERS_MEAN: dict[str, str] = {
    "own_docs": "documents of THIS genre that contain the phrase",
    "own_rate": "that count as a share of the genre's documents — how often the cue fires when it "
                "should",
    "other_docs": "documents of every OTHER genre that contain it",
    "other_rate": "that count as a share of the rest of the corpus",
    "lift": "own_rate / other_rate — how much more this genre says it than the rest of the corpus",
    "q": "the Fisher-exact p after Benjamini-Hochberg correction. The concentration is not chance",
    "leaks_into": "the other genres that contain the phrase, each with its rate, the Wilson LOWER "
                  "bound on that rate, its document count, and whether that genre has too few "
                  "documents to carry a rate at all (`underpowered`)",
    "worst_leak_rate_lcb": "the highest lower-bound leak rate among genres that are NOT "
                           "underpowered — the one number the reject rule is compared against",
    "stability": "the share of proposal rounds that named this phrase (1.0 = every round)",
}


def _cues_parked_for_review(leaves: Mapping, *, genres: Sequence[str],
                            n_cues_by_genre: Mapping[str, int]) -> list[dict]:
    """The `genres[].cues` rows the verifier ruled `review`, ranked for reading, uncapped.

    A row is included iff `reviewable` and not `accepted`: it cleared support and FDR but the
    leak scan was sub-threshold rather than clean. Per-genre leaks are kept with their
    `underpowered` flags, since `worst_leak_rate_lcb` alone hides how many genres a phrase
    leaks into.
    """
    known = set(str(g) for g in genres)
    rows: list[dict] = []
    for e in leaves.get("genres[].cues", {}).get("entries", []):
        if not e.get("reviewable") or e.get("accepted"):
            continue
        genre = str(e.get("group") or "")
        if genre not in known:
            continue
        leaks = {g: {"rate": v.get("rate"), "rate_lcb": v.get("rate_lcb"),
                     "n_docs": v.get("n"), "underpowered": bool(v.get("underpowered"))}
                 for g, v in sorted((e.get("leak_by_genre") or {}).items())
                 if float(v.get("rate") or 0.0) > 0.0}
        rows.append({
            "pair": [genre, str(e["value"])],
            "own_docs": e.get("own_docs"), "own_rate": e.get("own_rate"),
            "other_docs": e.get("other_docs"), "other_rate": e.get("other_rate"),
            "lift": e.get("lift"), "q": e.get("q"), "stability": e.get("stability"),
            "worst_leak_rate_lcb": e.get("worst_leak_rate_lcb"),
            "leaks_into": leaks,
            "n_other_genres_it_leaks_into": len(leaks),
            "n_other_genres": max(0, len(known) - 1),
            "this_genre_already_has_n_cues": int(n_cues_by_genre.get(genre, 0) or 0),
            "the_verifier_said": (e.get("verdict") or {}).get("reason", ""),
        })
    rows.sort(key=lambda r: (r["this_genre_already_has_n_cues"],
                             r["n_other_genres_it_leaks_into"],
                             float(r["worst_leak_rate_lcb"] or 0.0),
                             -float(r["lift"] or 0.0),
                             r["pair"]))
    return rows


def _answer_space(question: Mapping) -> dict:
    """The closed set this question's answer must be drawn from, and nothing else.

    Hashed into `inputs_digest`, which `carry_forward` compares. It covers the leaf, group, kind
    and the closed answer set (enum options, presets, merge names, parked cue rows, measured guard
    candidates), not the evidence: evidence counts change whenever the corpus grows, while the
    answer space changes only when the old answer may no longer apply. Presets are included in
    full, so revising an engine preset re-asks a ranking answered by its name.
    """
    ev = question.get("evidence") or {}
    qid = str(question.get("id", ""))
    space: dict = {"leaf": question["leaf"], "group": question.get("group", ""),
                   "kind": question["kind"],
                   "options": sorted(str(o) for o in (question.get("options") or []))}
    if question.get("presets"):
        space["presets"] = {str(k): [str(x) for x in v]
                            for k, v in question["presets"].items()}
    if qid.startswith("merge_types:"):
        space["names"] = sorted(str(n) for n in (ev.get("names") or {}))
    elif qid == "admit_reviewable_cues":
        space["parked_rows"] = sorted([str(t) for t in (p.get("pair") or [])]
                                      for p in (ev.get("cues_worth_a_look") or []))
    elif qid.startswith("genre:"):
        space["children"] = sorted(str(c.get("key")) for c in (ev.get("children") or []))
        space["other_genres"] = sorted(str(g) for g in (ev.get("other_genres") or []))
    elif qid == "guard_token_pairs":
        space["measured_candidates"] = sorted(
            sorted(str(t) for t in (c or [])) for c in (question.get("default") or []))
    return space


def build_questions(content: Mapping, *, vocab: Mapping[str, Sequence[str]],
                    default_role_priority: Sequence[str],
                    role_priority_presets: Mapping[str, Sequence[str]] | None = None) -> list[dict]:
    """One brief per normative decision, built from Stage 1's evidence only.

    `role_priority_presets` holds the engine's named orderings, read by `run_stage2`. If absent,
    only the engine default ordering is offered; no preset is invented.
    """
    leaves = content.get("leaves", {})
    presets = dict(role_priority_presets or {"engine_default": list(default_role_priority)})
    questions: list[dict] = []

    def add(**kw) -> None:
        kw.setdefault("evidence", {})
        kw["digest"] = canonical_hash({k: v for k, v in kw.items()
                                       if k in ("leaf", "group", "kind", "options", "evidence")})
        kw["inputs_digest"] = canonical_hash(_answer_space(kw))
        questions.append(kw)

    fmt_leaf = leaves.get("genres[].formats", {}).get("measurement", {}).get("by_genre", {})
    cues_by_genre: dict[str, list[str]] = {}
    for e in _accepted(leaves, "genres[].cues"):
        cues_by_genre.setdefault(e.get("group", ""), []).append(str(e["value"]))

    def _docs(genre: str) -> int:
        return int((fmt_leaf.get(genre) or {}).get("n_docs", 0) or 0)

    # -- 0. MERGES: one mechanism, three leaves ----------------------------------------
    # One question per set (genres, entity types, note types), always asked when the set has at
    # least two names. Candidate pairs are ranked evidence inside the question, never a gate:
    # Stage 1's genre merge measurements set the rank only. One question per pair would not
    # scale (n names give n*(n-1)/2 pairs).
    #
    # Genres are asked first: every `authority:<genre>` question is keyed by a genre name, and a
    # merge decides which names survive. No question is keyed by a type name.
    #
    # No `recommendation`: the signals are lexical and corpus-side, while whether two names are
    # one class is institutional (e.g. `invoice` vs `bill`).

    # The genre leaf's measured pairs: all rows of `genres[]merge_candidates`, shortlisted or not.
    genre_names = [str(g) for g in content.get("genres", [])]
    measured_genre_pairs: dict[frozenset, dict] = {}
    unusable_probe_votes: list[dict] = []
    for cand in leaves.get("genres[]merge_candidates", {}).get("entries", []):
        pair = [str(x) for x in (cand.get("genres") or [])]
        if len(set(pair)) != 2 or not set(pair) <= set(genre_names):
            # A probe answer that is not two known genre names. Reported rather than dropped.
            unusable_probe_votes.append({"the_probe_named": pair,
                                         "stage_1_said": cand.get("reason")})
            continue
        sig = cand.get("signals") or []
        col = cand.get("collision") or {}
        detail = {
            "terms_condemned_by_the_other": col.get("by_genre") or {},
            "shared_name_tokens": col.get("shared_name_tokens") or [],
            "the_probe_said": cand.get("same_kind_because"),
            "the_probe_kept_this_doubt": cand.get("distinction_if_any"),
            "probe_stability": cand.get("stability"),
            "shortlisted_by_stage_1": bool(cand.get("accepted")),
            "stage_1_said": cand.get("reason"),
        }
        measured_genre_pairs[frozenset(pair)] = {
            "signals": [s for s, fired in (("corpus_vocabulary_collision", "corpus" in sig),
                                           ("probe_called_them_one_class", "model" in sig)) if fired],
            "detail": {k: v for k, v in detail.items() if v not in (None, {}, [], "")},
        }

    ent_rows = _accepted(leaves, "entity_types")
    note_rows = _accepted(leaves, "note_types")
    merge_targets = (
        {
            "key": "genres", "leaf": "genres[]merge_candidates",
            "what": "genre", "thing": "kind of document",
            "names": genre_names,
            # Support is document count and verified-cue count, which a merge moves. A genre with
            # no verified cue can never show the corpus signal.
            "support": {g: {"n_docs": _docs(g), "n_verified_cues": len(cues_by_genre.get(g, []))}
                        for g in genre_names},
            "measured": measured_genre_pairs,
            "why": ("a genre is a partition of the corpus, and the whole profile is scored INSIDE "
                    "it: cues are tested against the other genres, so two genres that hold one "
                    "kind of document condemn each other's language and both end up with no cues. "
                    "Merging gives the surviving name both cue sets, both filename tokens and both "
                    "formats. It does NOT bring back the cues the two condemned in each other: "
                    "those were tested against the split partition, and only a fresh measurement "
                    "could recover them. Keeping them apart is free in the profile and costs at "
                    "classification time: `_confidence` is bounded by the margin over the "
                    "runner-up, so two genres that read alike cap each other's confidence no "
                    "matter which wins."),
            "extra": {"probe_answers_that_are_not_a_pair": unusable_probe_votes},
        },
        {
            "key": "entity_types", "leaf": "entity_types",
            "what": "entity type", "thing": "kind of thing",
            "names": [str(e["value"]) for e in ent_rows],
            "support": {str(e["value"]): _type_support(e) for e in ent_rows},
            "surfaces": {str(e["value"]): [str(a) for a in (e.get("attested") or [])]
                         for e in ent_rows},
            "why": _TYPE_MERGE_WHY.format(
                a_what="an entity type", thing="a kind of thing",
                cite="`ekg/core/profile.py`:223 `validate_entity_type` raises on a class the "
                     "profile does not declare"),
        },
        {
            "key": "note_types", "leaf": "note_types",
            "what": "note type", "thing": "kind of statement",
            "names": [str(e["value"]) for e in note_rows],
            "support": {str(e["value"]): _type_support(e) for e in note_rows},
            "why": _TYPE_MERGE_WHY.format(
                a_what="a note type", thing="a kind of statement",
                cite="`extract/base.py`:134 DISCARDS a note whose `note_type` is not declared"),
        },
    )
    for t in merge_targets:
        names = list(t["names"])
        if len(names) < 2:
            continue
        pairs, hidden = _same_class_signals(names, surfaces=t.get("surfaces"),
                                            measured=t.get("measured"))
        fired = {s for p in pairs for s in p["signals"]}
        add(id=f"merge_types:{t['key']}", leaf=t["leaf"], group="", kind="pairs",
            prompt=(f"Do any of these {len(names)} {t['what']}s name ONE {t['thing']}?\n"
                    f"Answer with a list of pairs, each written `<name to keep>|<name to drop>`. "
                    f"An empty list keeps all {len(names)}."),
            options=[], default=[], recommendation=None,
            why=t["why"],
            if_declined=(f"recorded as a decline, which leaves the {t['what']} set exactly as "
                         f"Stage 1 measured it — all {len(names)} names ship"),
            evidence={
                "names": t["support"],
                "pairs_worth_a_look": pairs,
                "n_pairs_not_shown": hidden,
                "signals_mean": {k: v for k, v in SIGNALS_MEAN.items() if k in fired},
                "note": ("these signals rank the list, they do not decide it: a pair that shows "
                         "none of them can still be one class, and the full name list above is "
                         "there to be read rather than just the ranked pairs"),
                **t.get("extra", {}),
            })

    # -- 0b. Cues the verifier parked for a human --------------------------------------
    # A cue is `reviewable` when it cleared support and FDR but the leak scan was sub-threshold.
    # The reject rule compares the single worst lower-bound leak rate, but a leaked cue only costs
    # margin against the genres it leaks into, so whether to admit it is a policy call. Cues
    # matter most where filename tokens and formats do not discriminate between genres.
    #
    # Read `underpowered`: a genre with fewer than `min_leak_support` documents is exempt from
    # rejection, so a row can be parked while leaking into a small genre at a high rate. Exempt
    # means unmeasured, not clean.
    #
    # Asked only when rows exist: admitting a cue rules on its measured numbers, so there is
    # nothing to ask without a row (`validate_answer` refuses unparked pairs). Rows are uncapped,
    # and there is no recommendation.
    parked = _cues_parked_for_review(
        leaves, genres=genre_names,
        n_cues_by_genre={g: len(cues_by_genre.get(g, [])) for g in genre_names})
    if parked:
        cue_leaf = leaves.get("genres[].cues", {})
        claimed: dict[str, list[str]] = {}
        for r in parked:
            claimed.setdefault(r["pair"][1], []).append(r["pair"][0])
        shared = {cue: sorted(gs) for cue, gs in sorted(claimed.items()) if len(gs) > 1}
        rule = next((dict(e["leak_rule"]) for e in cue_leaf.get("entries", [])
                     if e.get("leak_rule")), {})
        add(id="admit_reviewable_cues", leaf="genres[].cues", group="", kind="pairs",
            prompt=(f"{len(parked)} measured phrases concentrate in one genre AND occur in at "
                    f"least one other. Which of them should ship as cues anyway?\n"
                    f"Answer with a list of pairs, each written `<genre>|<phrase>`, copied from "
                    f"`cues_worth_a_look`. An empty list admits none of them."),
            options=[], default=[], recommendation=None,
            why=("each of these cleared support and cleared FDR — the phrase really is "
                 "concentrated in that genre — and was held back only by the leak scan, which "
                 "rejects on the WORST other genre. That is deliberately conservative and it is "
                 "not what a leak costs: a cue only fires in documents that contain it, so it "
                 "spends the margin between its genre and the genres it leaks into, and nothing "
                 "against the rest of the frame. Read `leaks_into` and decide whether those "
                 "particular confusions are ones you can afford. Two things bound the answer. "
                 "Admitting nothing is a real answer: cues are one of three genre signals, and a "
                 "genre with no cue still classifies on filename tokens and format — unless "
                 "neither discriminates, as when files carry generated names: check how many "
                 "`genres[].filename_tokens` this run accepted. And "
                 "a genre whose leak target is UNDERPOWERED was never measured against it: that "
                 "row was exempted from rejection, not cleared by it."),
            if_declined=(f"recorded as a decline, which admits none of the {len(parked)} — every "
                         f"genre ships exactly the cues that cleared the leak rule on their own"),
            evidence={
                "cues_worth_a_look": parked,
                "cues_this_genre_already_has": {g: len(cues_by_genre.get(g, []))
                                                for g in genre_names},
                "the_rule_that_parked_them": {
                    **rule,
                    "means": ("a phrase is rejected outright when its highest lower-bound leak "
                              "rate reaches `reject_leak_rate` in a genre holding at least "
                              "`min_leak_support` documents. Below that it comes here"),
                },
                "what_the_numbers_mean": dict(CUE_NUMBERS_MEAN),
                "ranked_by": ("genres with the fewest already-verified cues first, because that is "
                              "where admitting one changes an outcome; then the phrases that leak "
                              "into the fewest other genres; then the cleanest lower-bound leak "
                              "rate; then the highest lift. A reading order, not a verdict"),
                "read_this_next_to_the_merge_question": (
                    "a leak into a genre you are about to merge away is not a leak. Every rate in "
                    "`leaks_into` was measured against the genre set Stage 1 induced, so if the "
                    "genre eating a phrase is one you answered `merge_types:genres` with, the two "
                    "are one class and the phrase never crossed a boundary. Stage 3 applies this "
                    "question BEFORE the merge for exactly that reason: the cue lands on the genre "
                    "named here and the merge then carries it onto the survivor. What it does NOT "
                    "do is re-run the arithmetic — a phrase this run REJECTED outright for leaking "
                    "into a genre you merged away stays rejected, because it was tested against "
                    "the split partition and only a fresh measurement can retest it"),
                "n_phrases_measured": cue_leaf.get("n_tested", 0),
                "n_phrases_already_admitted": cue_leaf.get("n_accepted", 0),
                **({"same_phrase_parked_for_more_than_one_genre": shared,
                    "and_that_matters_because": (
                        "a phrase parked for two genres separates the PAIR from the rest of the "
                        "corpus, not the two from each other. Admit it for both and it adds the "
                        "same amount to both scores, so whichever wins does so on its other cues. "
                        "If those two genres are one kind of document, `merge_types:genres` in "
                        "this same brief is the question to answer instead — the survivor absorbs "
                        "both cue sets")} if shared else {}),
            })

    # -- 0c. Each genre as grouped: keep, rename or drop -------------------------------
    # Asked only when Stage 1 recorded each genre's member labels (`children`), i.e. when P0b or
    # its fallback grouped the labels into parents. Merging two genres is `merge_types:genres`,
    # above; splitting one is not offered here, because a split changes which documents each cue
    # was tested against and only a fresh Stage 1 could measure it (drop the genre and
    # re-profile instead).
    clusters = {str(c.get("genre")): c
                for c in (content.get("grouping") or {}).get("clusters") or []}
    grouping = content.get("grouping") or {}
    for genre in genre_names:
        c = clusters.get(genre) or {}
        if "children" not in c:
            continue
        kids = list(c.get("children") or [])
        uni = c.get("uniformity") or {}
        add(id=f"genre:{genre}", leaf="genres[].name", group=genre, kind="text",
            prompt=(f"Is '{genre}' ONE kind of document? It holds {len(kids)} label(s), listed "
                    f"in `children`. Answer with a new snake_case name to rename it, or `drop` "
                    f"to send its documents to `?`. Leaving it blank keeps it as it is. To fold "
                    f"it into another genre, answer `merge_types:genres` instead."),
            options=[], default=genre, recommendation=None,
            why=("a genre is the unit every cue, filename token and format was measured in, and "
                 "the name the extractor is briefed with. Stage 1 grouped these labels into one "
                 "parent; `uniformity.flags` names what a person should check before accepting "
                 "it (`layout_mixed`, `versioned_mixed`, `status_folders_differ`, "
                 "`children_head_nouns_differ`). A rename changes the name only; a drop removes "
                 "the genre and its signals, so its documents classify as no genre at ingest."),
            if_declined=f"the genre ships as '{genre}', with the documents Stage 1 gave it",
            evidence={
                "n_docs": c.get("n_docs"),
                "children": kids,
                "grouped_by": grouping.get("grouped_by"),
                **({"from_catalogue": c["from_catalogue"],
                    "catalogue_match": c.get("catalogue_match")}
                   if c.get("from_catalogue") else {"from_catalogue": None}),
                "uniformity": uni,
                "other_genres": [g for g in genre_names if g != genre],
            })

    # -- 1. genre authority ------------------------------------------------------------
    for genre in content.get("genres", []):
        add(id=f"authority:{genre}", leaf="genres[].authority", group=genre, kind="choice",
            prompt=f"How much does the institution TRUST the genre '{genre}'?",
            options=list(vocab["authority"]), default="low",
            recommendation=None,
            why=("`authority` feeds `confidence_for` (`profile.py`:256-268): a single "
                 "high-authority source can raise a claim's confidence on its own, where a "
                 "single low-authority source cannot. Setting everything to `high` removes "
                 "the distinction and every claim becomes confident."),
            if_declined=("the engine's `Authority.LOW` default stands, which is the "
                         "conservative choice — claims need corroboration to rise"),
            evidence={
                "n_docs": _docs(genre),
                "formats": (fmt_leaf.get(genre) or {}).get("formats", []),
                "verified_cues": sorted(cues_by_genre.get(genre, []))[:12],
                **({"status_folders": status}
                   if (status := ((clusters.get(genre) or {}).get("uniformity") or {})
                       .get("status_folders")) else {}),
                "note": "frequency and cue consistency are measurable; trust is not",
            })

    # -- 2. role_priority --------------------------------------------------------------
    roles_seen: Counter = Counter()
    for leaf_id in ("date_rules.path_patterns", "date_rules.filename_patterns",
                    "date_rules.content_patterns", "date_rules.venues"):
        for e in _accepted(leaves, leaf_id):
            if e.get("role"):
                roles_seen[str(e["role"])] += 1
    missing = [r for r in roles_seen if r not in set(default_role_priority)]
    # Recomputed from the regex, as Stage 3 does; it is a pure function of the pattern.
    from . import checks as _CK
    unanchored: Counter = Counter()
    for leaf_id in ("date_rules.path_patterns", "date_rules.filename_patterns",
                    "date_rules.content_patterns"):
        for e in _accepted(leaves, leaf_id):
            role = str(e.get("role") or "").strip().lower()
            if not role:
                continue
            if (not _CK.role_anchor(str(e.get("value") or ""))["anchored"]
                    and role not in _CK.surface_entailed_roles(leaf_id, vocab["date_role"])):
                unanchored[role] += 1
    add(id="role_priority", leaf="date_rules.role_priority", group="", kind="ranking",
        prompt=("Rank the date roles that may decide valid time, best first — or answer with "
                "the NAME of one of the engine's presets below. Any role you leave out is "
                "DISABLED, not merely deprioritised."),
        options=list(vocab["date_role"]), default=list(default_role_priority),
        recommendation=list(default_role_priority),
        # The engine's named orderings, offered as answers (see `engine_role_priority_presets`).
        presets={k: list(v) for k, v in presets.items()},
        why=("`profile.py`:106-111 — a role absent from this tuple cannot win at all. So "
             "this single answer defines both the ordering and which roles count as "
             "valid-time roles. Earliest in the list wins (T4). Naming a preset is a "
             "stronger answer than a hand-ranking: it is an ordering the engine ships with a "
             "documented reason, and the reason is quoted below."),
        if_declined=("the engine's general enterprise ordering stands. It already encodes the "
                     "2026-08-20 `sent_at` above `filed_at` correction, so it is a defensible "
                     "default rather than a placeholder"),
        evidence={
            "presets_you_can_answer_by_name": {k: list(v) for k, v in presets.items()},
            "how_to_choose_a_preset": (
                "`engine_default` leads with the dates a document TALKS ABOUT, which is right "
                "for one-off documents about events. "
                "`versioned_record_role_priority` leads with the record's OWN revision date, "
                "and its docstring names the failure it prevents: when documents are revisions "
                "of a subject that outlives them, the dates they mention are properties of the "
                "subject and identical in every version, so every version resolves to the same "
                "valid time, the supersedence chain flattens, and revisions become mutually "
                "`contested` instead of ordered. Answer by name if your corpus is versioned "
                "records; the assay cannot decide that for you, which is why it is here."),
            "roles_your_accepted_patterns_produce": dict(roles_seen),
            "roles_produced_but_absent_from_the_default": missing,
            # An unanchored role is one Stage 3 will drop, so it must not be read as evidence
            # that the corpus carries that role. Shown so the two are never confused.
            "roles_claimed_by_patterns_that_did_not_earn_them": dict(unanchored),
            "consequence": ("a role in `roles_produced_but_absent_from_the_default` that you "
                            "do not add here yields patterns that look active and are dead — "
                            "Stage 3 treats that as a hard stop, not a warning"),
        })

    # -- 3. source_priority ------------------------------------------------------------
    per_source = {
        "path": len(_accepted(leaves, "date_rules.path_patterns")),
        "filename": len(_accepted(leaves, "date_rules.filename_patterns")),
        "content": len(_accepted(leaves, "date_rules.content_patterns")),
        "registry": len(_accepted(leaves, "date_rules.venues")),
    }
    precision = {}
    for name, leaf_id in (("path", "date_rules.path_patterns"),
                          ("filename", "date_rules.filename_patterns"),
                          ("content", "date_rules.content_patterns")):
        rows = _accepted(leaves, leaf_id)
        if rows:
            precision[name] = round(sum(r.get("precision", 0.0) for r in rows) / len(rows), 3)
    add(id="source_priority", leaf="date_rules.source_priority", group="", kind="map",
        prompt=("Within one role, which SOURCE of a date do you trust more? Higher number "
                "wins. Leave empty to keep the engine's default."),
        options=list(vocab["date_source"]), default={},
        recommendation={},
        why=("the engine's own comment at :130-134 calls its default \"a JUDGMENT, not a "
             "law\" and names the case that overrides it: a domain whose filenames are "
             "rigorously dated may put filename above content."),
        if_declined=("the engine default stands — a stated content or registry date beats a "
                     "coarse path year, metadata last"),
        evidence={
            "accepted_patterns_per_source": per_source,
            "measured_match_precision_per_source": precision,
            "read_this_as": ("precision here is the fraction of a pattern's matches that "
                             "resolve to a real calendar date — it is evidence about the "
                             "PATTERN's reliability, which is the closest measurable proxy "
                             "for how much that surface can be trusted in this corpus"),
        })

    # -- 4. resolver vocabulary: not asked -------------------------------------------
    # Out of scope; see "Resolvers are not a leaf" in `leaves.py`. Stage 1 reports
    # `vocabulary_advice` instead.

    # -- 5. guard token pairs ----------------------------------------------------------
    cands = _accepted(leaves, "guard_token_pairs[]candidates")
    add(id="guard_token_pairs", leaf="guard_token_pairs", group="", kind="pairs",
        prompt=("Confirm the token pairs that must NEVER be merged into one entity. Remove "
                "any that are really synonyms; add any the assay missed."),
        options=[], default=[list(c["value"]) for c in cands],
        recommendation=[list(c["value"]) for c in cands],
        why=("the engine already guards `X+`/`X-` and `non-X`/`X` universally "
             "(`profile.py`:206-213), so anything listed here is a distinction the engine "
             "cannot infer. A missed pair merges two entities silently; a spurious pair only "
             "keeps two names apart, so the asymmetry favours keeping a doubtful pair."),
        if_declined=(f"the {len(cands)} measured pair(s) ship as measured, with the engine's "
                     f"universal guards; a pair the assay missed is not guarded, and two names "
                     f"it separates may be merged"),
        evidence={
            "candidates": [{"pair": c["value"], "docs_with_first": c.get("n_docs_a"),
                            "docs_with_second": c.get("n_docs_z"),
                            "docs_with_both": c.get("n_docs_both")} for c in cands],
            "rejected_as_redundant": [
                e["value"] for e in leaves.get("guard_token_pairs[]candidates", {})
                .get("entries", []) if e.get("redundant_with_engine_guard")],
        })

    return questions


# ------------------------------------------------------------------------------ answers

def validate_answer(question: Mapping, value: Any, *,
                    vocab: Mapping[str, Sequence[str]]) -> Any:
    """Coerce and check one answer against the engine's live vocabulary. Raises on a bad one.

    Strict and early, so a bad answer is caught while the answers file is open rather than at
    Stage 4.
    """
    kind = question["kind"]
    if kind == "choice":
        v = str(value).strip().lower()
        if v not in set(question["options"]):
            raise Stage2Error(f"{question['id']}: {v!r} is not one of "
                              f"{', '.join(question['options'])}")
        return v
    if kind == "ranking":
        if isinstance(value, str):
            value = [x.strip() for x in value.replace(",", " ").split()]
        seq = [str(x).strip().lower() for x in value if str(x).strip()]
        # A preset name is a legal answer and expands to its ordering. Only a lone token is
        # expanded, so a real ranking is never replaced by a preset.
        presets = {str(k).strip().lower(): list(v)
                   for k, v in (question.get("presets") or {}).items()}
        if len(seq) == 1 and seq[0] in presets:
            seq = [str(x).strip().lower() for x in presets[seq[0]]]
        allowed = set(vocab["date_role"])
        bad = [x for x in seq if x not in allowed]
        if bad:
            raise Stage2Error(f"{question['id']}: not date roles: {bad}. "
                              f"Valid: {', '.join(sorted(allowed))}")
        if len(set(seq)) != len(seq):
            raise Stage2Error(f"{question['id']}: duplicate roles in the ranking")
        if not seq:
            raise Stage2Error(f"{question['id']}: an empty ranking would disable EVERY role, "
                              f"so no document could ever get a valid time. Decline instead.")
        return seq
    if kind == "map":
        if isinstance(value, str):
            value = json.loads(value) if value.strip().startswith("{") else {}
        if not isinstance(value, Mapping):
            raise Stage2Error(f"{question['id']}: expected a source -> integer mapping")
        allowed = set(vocab["date_source"])
        out = {}
        for k, v in value.items():
            key = str(k).strip().lower()
            if key not in allowed:
                raise Stage2Error(f"{question['id']}: {key!r} is not a date source. "
                                  f"Valid: {', '.join(sorted(allowed))}")
            out[key] = int(v)
        return out
    if kind == "pairs":
        if isinstance(value, str):
            value = [p.split("|") for p in value.split(";") if p.strip()]
        # A `merge_types:` pair must name two different names this run measured. Stage 3 checks
        # again, since a rulings file can be hand-edited after this point.
        #
        # `admit_reviewable_cues` pairs must be one of the parked `(genre, phrase)` rows: admitting
        # a cue rules on that row's measured numbers. Stage 3 also re-checks this.
        qid = str(question["id"])
        ev = question.get("evidence") or {}
        declared = {k.lower(): k for k in (ev.get("names") or {})} \
            if qid.startswith("merge_types:") else None
        offered = ({tuple(str(t).strip().lower() for t in (p.get("pair") or []))
                    for p in (ev.get("cues_worth_a_look") or [])}
                   if qid == "admit_reviewable_cues" else None)
        out_pairs = []
        for pair in value or []:
            toks = [str(t).strip().lower() for t in pair if str(t).strip()]
            if len(toks) != 2:
                raise Stage2Error(f"{question['id']}: {pair!r} is not a pair of two tokens")
            if offered is not None and tuple(toks) not in offered:
                raise Stage2Error(
                    f"{question['id']}: `{toks[0]}|{toks[1]}` is not one of the {len(offered)} "
                    f"(genre, phrase) rows this run parked for review, and a cue cannot be "
                    f"invented here — admitting one rules on ITS measured own/other/leak numbers. "
                    f"Valid: " + "; ".join(f"{g}|{c}" for g, c in sorted(offered)))
            if declared is not None:
                unknown = [t for t in toks if t not in declared]
                if unknown:
                    raise Stage2Error(
                        f"{question['id']}: {', '.join(repr(u) for u in unknown)} is not one of "
                        f"the {len(declared)} names this run measured. Valid: "
                        f"{', '.join(sorted(declared))}")
                if toks[0] == toks[1]:
                    raise Stage2Error(f"{question['id']}: {toks[0]!r} paired with itself; a merge "
                                      f"needs two different names, written "
                                      f"`<name to keep>|<name to drop>`")
            out_pairs.append(toks)
        return out_pairs
    if kind == "text":
        if str(question["id"]).startswith("genre:"):
            return _genre_ruling(question, value)
        return str(value).strip()
    raise Stage2Error(f"{question['id']}: unknown decision kind {kind!r}")


_GENRE_NAME = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")


def _genre_ruling(question: Mapping, value: Any) -> str:
    """A `genre:` answer: `drop`, the genre's own name (keep), or a new snake_case name that no
    other genre already has (a name another genre holds is a merge, asked separately)."""
    v = "_".join(str(value).strip().lower().split())
    if v == "drop":
        return v
    if not _GENRE_NAME.fullmatch(v):
        raise Stage2Error(f"{question['id']}: {value!r} is not a snake_case genre name "
                          f"(lower-case letters, digits and `_`), nor `drop`")
    others = {str(g).lower() for g in ((question.get("evidence") or {}).get("other_genres") or [])}
    if v in others:
        raise Stage2Error(f"{question['id']}: {v!r} is another genre's name. To make the two one "
                          f"genre, answer `merge_types:genres` with `{v}|{question['group']}`")
    return v


def classify_source(question: Mapping, value: Any, *, declined: bool) -> str:
    """Which of `SOURCES` this freshly decided value is. Computed, never asked."""
    if declined:
        return "engine_default"
    rec = question.get("recommendation")
    if rec is not None and _same(value, rec):
        return "measured"
    if _same(value, question.get("default")):
        return "engine_default"
    return "operator"


def _same(a: Any, b: Any) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True,
                                                                    default=str)


def apply_answers(questions: Sequence[Mapping], answers: Mapping, *,
                  vocab: Mapping[str, Sequence[str]]) -> dict:
    """Turn a filled-in answers file into rulings. Raises on the first invalid answer."""
    rulings, declined = {}, []
    by_id = {q["id"]: q for q in questions}
    unknown = [k for k in answers if k not in by_id]
    if unknown:
        raise Stage2Error(
            f"answers name questions that do not exist in this brief: {unknown}. "
            f"The brief is built from Stage 1's measurements, so an unknown id usually means "
            f"the answers were written against a different Stage 1 run.")
    for q in questions:
        raw = answers.get(q["id"])
        if raw is None or (isinstance(raw, Mapping) and raw.get("value") in (None, "")):
            declined.append(q["id"])
            rulings[q["id"]] = _ruling(q, q["default"], source="engine_default",
                                       declined=True,
                                       rationale="declined; engine default applies")
            continue
        payload = raw if isinstance(raw, Mapping) else {"value": raw}
        value = validate_answer(q, payload["value"], vocab=vocab)
        source = payload.get("source") or classify_source(q, value, declined=False)
        if source not in SOURCES:
            raise Stage2Error(f"{q['id']}: source must be one of {SOURCES}, got {source!r}")
        rulings[q["id"]] = _ruling(q, value, source=source, declined=False,
                                   rationale=str(payload.get("rationale", "")))
    return {"rulings": rulings, "declined": declined}


def _ruling(question: Mapping, value: Any, *, source: str,
            declined: bool, rationale: str, answered_at: str | None = None,
            carried_from: Mapping | None = None) -> dict:
    r = {
        "leaf": question["leaf"], "group": question.get("group", ""),
        "value": value, "source": source,
        "declined": declined, "rationale": rationale,
        "answered_at": answered_at or utc_now(),
        # Binds the answer to the exact brief it was answered against, so a re-run of Stage 1
        # that changes a question's evidence cannot silently keep the old answer.
        "question_digest": question["digest"],
        # Binds it to the answer space only (`_answer_space`); `carry_forward` compares this.
        "inputs_digest": question.get("inputs_digest", ""),
    }
    if carried_from is not None:
        # On a carried ruling `answered_at` keeps the original timestamp.
        r["carried_from"] = dict(carried_from)
    return r


#: What a carried ruling's `rationale` says when the operator wrote none of their own.
_CARRIED_RATIONALE = ("carried forward from the previous rulings artefact: the same question, the "
                      "same closed set of answers, and no fresh answer in this run")


def carry_forward(questions: Sequence[Mapping], got: Mapping, *,
                  previous: Mapping | None, vocab: Mapping[str, Sequence[str]]) -> dict:
    """Reuse a human answer at a later reading of a corpus that grew, and account for every one.

    A fresh answer always wins, and a previous decline is never carried. A previous answer is
    carried only when this run declined the question, its `inputs_digest` is unchanged, and the
    value still passes `validate_answer`. Carried rulings get `source="operator_carried"` and a
    `carried_from` block; their evidence is this run's.

    The artefact chain is unaffected: the rulings still declare this run's measurables digest.
    Every previous non-declined ruling ends up in `carried_forward` or `not_carried`, including
    ones whose question no longer exists.
    """
    prev_content = (previous or {}).get("content") or {}
    prev_rulings = prev_content.get("rulings") or {}
    from_digest = str((previous or {}).get("digest") or "")
    from_generation = int((prev_content.get("corpus") or {}).get("generation", 1) or 1)
    rulings = dict(got["rulings"])
    declined = list(got["declined"])
    carried: list[dict] = []
    not_carried: list[dict] = []
    by_id = {str(q["id"]): q for q in questions}

    for q in questions:
        qid = str(q["id"])
        prev = prev_rulings.get(qid)
        if not prev or prev.get("declined"):
            continue
        if qid not in declined:
            not_carried.append({"question_id": qid, "why": "answered again in this run, and a "
                                                           "fresh answer always wins"})
            continue
        prev_inputs = str(prev.get("inputs_digest") or "")
        if not prev_inputs:
            not_carried.append({
                "question_id": qid,
                "why": "the previous rulings artefact predates the answer-space digest, so there "
                       "is nothing to compare; the question is re-asked rather than assumed"})
            continue
        if prev_inputs != str(q.get("inputs_digest") or ""):
            not_carried.append({
                "question_id": qid,
                "why": "the answer space moved (options, presets, names, parked rows or measured "
                       "candidates), so the previous answer is an answer to a different question"})
            continue
        try:
            value = validate_answer(q, prev.get("value"), vocab=vocab)
        except Stage2Error as exc:
            not_carried.append({"question_id": qid,
                                "why": f"the previous value no longer validates: {exc}"})
            continue
        rulings[qid] = _ruling(
            q, value, source="operator_carried", declined=False,
            rationale=str(prev.get("rationale") or "") or _CARRIED_RATIONALE,
            answered_at=str(prev.get("answered_at") or "") or None,
            carried_from={"digest": from_digest, "generation": from_generation,
                          "question_digest": str(prev.get("question_digest") or ""),
                          "inputs_digest": prev_inputs, "source": str(prev.get("source") or "")})
        declined.remove(qid)
        carried.append({"question_id": qid, "from_digest": from_digest,
                        "from_source": str(prev.get("source") or ""),
                        "why": "same question, same closed set of answers, value still valid; "
                               "declined in this run, so the earlier ruling stands"})

    for qid in sorted(prev_rulings):
        if qid in by_id or prev_rulings[qid].get("declined"):
            continue
        not_carried.append({
            "question_id": qid,
            "why": "no question with this id in this brief — the thing it ruled on is not in this "
                   "run's measurements (a merged-away genre takes its question with it)"})

    return {"rulings": rulings, "declined": declined,
            "carried_forward": carried, "not_carried": not_carried,
            "carried_from": ({"digest": from_digest, "generation": from_generation}
                             if from_digest else {}),
            "means": ("`carried_forward` is every human answer reused from the previous rulings "
                      "artefact; `not_carried` is every previous answer that was NOT reused, with "
                      "the reason. A carried answer keeps the operator's ruling and is evidenced by "
                      "THIS run's measurements, which is why it is `operator_carried` and not "
                      "`operator`" if prev_rulings else
                      "no previous rulings artefact was materialized beside this one, so nothing "
                      "was carried and nothing was dropped")}


def sign(*, rulings: Mapping, measurables_digest: str) -> dict:
    """Bind these answers to these measurements.

    Not cryptography and not a personal attestation: a tamper-evident record that stops
    matching if a ruling changes or Stage 1 is re-run.
    """
    payload = {qid: {k: v for k, v in r.items() if k != "answered_at"}
               for qid, r in sorted(rulings.items())}
    return {
        "decided_at": utc_now(),
        "measurables_digest": measurables_digest,
        "n_decided": sum(1 for r in rulings.values() if not r["declined"]),
        "n_declined": sum(1 for r in rulings.values() if r["declined"]),
        "by_source": dict(Counter(r["source"] for r in rulings.values())),
        "sig": canonical_hash({"answers": payload, "against": measurables_digest}),
        "means": ("these answers — to the four normative leaves, to the three merges, and to any "
                  "cue the verifier parked for review — were made against these exact "
                  "measurements; it does not attest that the measurements are right, nor who "
                  "made the answers"),
    }


# ------------------------------------------------------------------------------ the template

# `_accepts` restates each question's own vocabulary on its row, and `_how` explains the answer
# shapes once. `_`-prefixed fields are hints: `apply_answers` reads only `value` (and an optional
# `rationale`, which the template does not ask for).
_TEMPLATE_HOW: tuple[str, ...] = (
    "Set `value` on the questions you want to decide. To decline one, leave `value` as null or "
    "delete the whole row — `_default_if_declined` is then what applies.",
    "WHAT TO FILL IN: read `_accepts` on the row. `_accepts.kind` says which of the four shapes "
    "below the answer takes, and `_accepts.options` is the closed list it must come from.",
    "  kind `choice`  -> exactly one string from `_accepts.options`, lower-case, copied verbatim.",
    "  kind `ranking` -> either the full ordering as a list drawn from `_accepts.options`, or the "
    "NAME of one entry in `_accepts.presets`. An option you leave out of a list is DISABLED, not "
    "ranked last, so a preset name is the safer answer.",
    "  kind `map`     -> an object whose keys come from `_accepts.options` and whose values are "
    "integers (higher wins).",
    "  kind `pairs`   -> a list of two-item lists. `_accepts.options` is empty for this shape "
    "because the answer is not drawn from a closed list. On `guard_token_pairs` "
    "`_default_if_declined` holds what was measured, so editing that list in place is the usual "
    "answer. On a `merge_types:` question it is EMPTY — nothing is merged unless you say so — and "
    "the order inside each pair carries the decision: `<name to keep>|<name to drop>`. That row "
    "carries two extra hints instead: `_names` is the closed set each half of a pair must come "
    "from, and `_pairs_worth_a_look` is the ranked shortlist — a suggestion to read, never a "
    "default. On `admit_reviewable_cues` the answer is a CLOSED list: each pair must be one of "
    "`_rows_the_verifier_parked`, written `<genre>|<phrase>`, because admitting a cue rules on that "
    "row's measured numbers and a phrase with no row has none.",
)


def _accepts(q: Mapping) -> dict:
    """The question's own vocabulary, restated on the row that has to answer it."""
    hint = {"kind": q["kind"], "options": q.get("options") or []}
    if q.get("presets"):
        hint["presets"] = sorted(q["presets"])
    return hint


# A `merge_types:` row also carries `_names` (the closed set each half of a pair must come from)
# and `_pairs_worth_a_look` (the ranked pairs from the brief's evidence), so the template is
# answerable on its own. The pairs are not pre-filled into `value`: a merge must be a human call.
def _template_row(q: Mapping, *, previous: Mapping | None = None) -> dict:
    """One answer-template row: blank `value` plus the hints needed to fill it in.

    `previous` is this question's ruling in the previous rulings artefact, if any. It marks the
    row (`_carries_forward`, `_previous_value`) but leaves `value` null, because a null value is
    what lets `carry_forward` reuse the earlier ruling as `operator_carried`.
    """
    row = {"value": None, "_accepts": _accepts(q), "_default_if_declined": q["default"]}
    if previous and not previous.get("declined"):
        same = (str(previous.get("inputs_digest") or "")
                and str(previous.get("inputs_digest")) == str(q.get("inputs_digest") or ""))
        row["_carries_forward"] = bool(same)
        row["_previous_value"] = previous.get("value")
        row["_previous_note"] = (
            "this question was answered at an earlier reading of the corpus and the answer still "
            "applies: leave `value` null and the earlier ruling stands, recorded as "
            "`operator_carried`. Setting `value` overrides it." if same else
            "this question was answered at an earlier reading, but what the answer may BE has since "
            "changed (options, names, parked rows or measured candidates), so the earlier answer is "
            "NOT carried. `_previous_value` is shown to read, not to copy blindly.")
    if str(q["id"]).startswith("merge_types:"):
        ev = q.get("evidence") or {}
        row["_names"] = sorted((ev.get("names") or {}))
        row["_pairs_worth_a_look"] = [p["pair"] for p in (ev.get("pairs_worth_a_look") or [])]
        row["_note"] = ("`_pairs_worth_a_look` is NOT a default and NOT a recommendation — it is "
                        "same ranked shortlist that questions.json carries, copied here so this "
                        "file is answerable on its own. Copy into `value` only the pairs you "
                        "agree with, each ordered `<name to keep>|<name to drop>`, and add any "
                        "pair of `_names` the ranking missed. Leaving `value` null merges nothing.")
    if str(q["id"]).startswith("genre:"):
        ev = q.get("evidence") or {}
        row["_children"] = [f"{c.get('label')} ({c.get('n_docs')})"
                            for c in (ev.get("children") or [])]
        row["_flags"] = list((ev.get("uniformity") or {}).get("flags") or [])
        if ev.get("from_catalogue"):
            row["_from_catalogue"] = ev["from_catalogue"]
        row["_note"] = ("leave `value` null to keep this genre as Stage 1 grouped it; write a new "
                        "snake_case name to rename it, or `drop` to remove it. To join it to "
                        "another genre, answer `merge_types:genres`.")
    if str(q["id"]) == "admit_reviewable_cues":
        ev = q.get("evidence") or {}
        row["_rows_the_verifier_parked"] = [list(p["pair"])
                                            for p in (ev.get("cues_worth_a_look") or [])]
        row["_note"] = ("each entry is `[genre, phrase]`, and unlike a merge this list is CLOSED — "
                        "copy the rows you want admitted into `value` and nothing else, since a "
                        "phrase not listed here has no measured leak numbers to rule on. The full "
                        "numbers behind each row, including WHICH genres it leaks into and whether "
                        "they were underpowered, are in this question's `evidence` in "
                        "questions.json. Leaving `value` null admits none of them.")
    return row


# ------------------------------------------------------------------------------ orchestration

def previous_rulings(out_dir: str | Path) -> dict | None:
    """The rulings artefact this run is about to overwrite, or None.

    Read from the `rulings.json` already in this stage's out dir: the same out dir carries
    answers forward, a fresh one asks everything. An unreadable or stage-mismatched file returns
    None, since re-asking is always safe.
    """
    p = Path(out_dir) / "rulings.json"
    if not p.exists():
        return None
    from .artefact import read_artefact

    try:
        return read_artefact(p, expect_stage=2)
    except Exception:                                                   # noqa: BLE001
        return None


def run_stage2(measurables: Mapping, *, mode: str, out_dir: str | Path,
               reviews_path: str | Path | None = None) -> dict:
    """Build the briefs, read the rulings, write the artefact.

    Three modes, named after the engine's review flags:

      `review`  write `questions.json` (the WHY) and return the queue for the caller to print.
      `export`  write the blank answer template to `reviews_path`, for hand editing.
      `apply`   read a filled-in template from `reviews_path` and write `rulings.json`.
    """
    from ..ports.profile import (engine_default_role_priority, engine_role_priority_presets,
                                     engine_vocabularies)

    vocab = engine_vocabularies()
    content = measurables["content"]
    questions = build_questions(content, vocab=vocab,
                               default_role_priority=engine_default_role_priority(),
                               role_priority_presets=engine_role_priority_presets())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Read BEFORE anything is written, since `apply` overwrites the very file this reads.
    previous = previous_rulings(out_dir)

    if mode == "review":
        brief_path = out_dir / "questions.json"
        brief_path.write_text(json.dumps(
            {"_is": ("READ BY PEOPLE ONLY — no code reads this file back. It is the WHY behind "
                     "each question (`why`, `evidence`, `recommendation`, `if_declined`); the "
                     "answer template that `--export-reviews` writes is the WHAT-TO-FILL-IN and "
                     "the only input to `--apply-reviews`. This file is regenerated by re-running "
                     "`--review`, and the same question list is embedded verbatim in "
                     "`rulings.json`, so deleting it loses nothing."),
             "assay": measurables["assay"], "kind": "questions",
             "measurables_digest": measurables["digest"], "questions": questions},
            indent=2, sort_keys=True, default=str), encoding="utf-8")
        return {"mode": "review", "n_questions": len(questions), "questions": questions,
                "questions_path": str(brief_path),
                "note": "no rulings artefact was written — nothing has been decided yet"}

    if mode == "export":
        if reviews_path is None:
            raise Stage2Error("--export-reviews needs a FILE to write the template to")
        tmpl_path = Path(reviews_path)
        tmpl_path.parent.mkdir(parents=True, exist_ok=True)
        prev_rulings = ((previous or {}).get("content") or {}).get("rulings") or {}
        rows = {q["id"]: _template_row(q, previous=prev_rulings.get(q["id"])) for q in questions}
        n_carries = sum(1 for r in rows.values() if r.get("_carries_forward"))
        tmpl_path.write_text(json.dumps({
            "_how": _TEMPLATE_HOW + ((
                f"{n_carries} of these {len(rows)} rows already carry a previous answer "
                f"(`_carries_forward: true`). Leave those alone — leaving `value` null keeps the "
                f"earlier ruling, recorded as `operator_carried`. Answer the rest.",) if n_carries
                else ()),
            "answers": rows,
        }, indent=2, sort_keys=True, default=str), encoding="utf-8")
        return {"mode": "export", "n_questions": len(questions),
                "n_carries_forward": n_carries,
                "template_path": str(tmpl_path),
                "note": "no rulings artefact was written — nothing has been decided yet"}

    if mode != "apply":
        raise Stage2Error(f"unknown mode {mode!r}; use review, export or apply")
    if reviews_path is None:
        raise Stage2Error("--apply-reviews needs the FILE holding the filled-in template")
    payload = load_answers(reviews_path)
    got = apply_answers(questions, payload.get("answers", {}), vocab=vocab)
    carried = carry_forward(questions, got, previous=previous, vocab=vocab)

    ruling_content = {
        "questions": questions,
        "rulings": carried["rulings"],
        "declined": carried["declined"],
        # Which previous human answers were reused and which were not, with reasons.
        "carried_forward": carried["carried_forward"],
        "not_carried": carried["not_carried"],
        "carried_from": carried["carried_from"],
        "carry_means": carried["means"],
        "signature": sign(rulings=carried["rulings"],
                          measurables_digest=measurables["digest"]),
        "corpus": content.get("corpus", {}),
        "engine_vocabularies": vocab,
    }
    art = write_artefact(out_dir / "rulings.json", stage=2, content=ruling_content,
                         inputs=[link(measurables)])
    return {"mode": mode, "artefact": art, "n_questions": len(questions),
            "n_declined": len(carried["declined"]),
            "n_carried": len(carried["carried_forward"]),
            "n_not_carried": len(carried["not_carried"]),
            "by_source": ruling_content["signature"]["by_source"]}


def load_answers(path: str | Path) -> dict:
    """Read an answers file, with a clearer error than a raw JSONDecodeError."""
    p = Path(path)
    if not p.exists():
        raise ArtefactError(f"no such answers file: {p}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtefactError(f"{p.name}: not valid JSON ({exc})") from None
