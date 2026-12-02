"""The 18 leaves the assay owns, and which stage owns each one.

17 of the 18 are keys in the emitted profile file. `genres[]merge_candidates` is the one leaf that
is not a key: it proposes a change to the genre set, which Stage 2 rules on and Stage 3 applies.

Leaves, not fields
------------------
Stage assignment works at the leaf, not the `DomainProfile` field: `genres` holds a
corpus-derivable `name` next to a policy-only `authority`, and `date_rules` holds three measurable
pattern lists next to two normative priority orders.

The count
---------
13 measurable (11 prompts, P1-P9, P11 and P12, + 2 direct measurements M1-M2) + 4 normative
+ 1 synthesized = 18. P0 is a prerequisite, not a leaf: it induces the grouping that P3/P4/P5 fan
out over. P10 and M3 are unused ids; ids are never reused. `name` is not a leaf either: it
describes the whole assembled profile and has no measurement.

`guard_token_pairs` appears in both stages: P11 proposes attested candidates (Stage 1), and the
human ratifies which ones mean "never the same entity" (Stage 2).

Genre merges (Stage 1)
----------------------
Every other leaf is scored inside its own genre, so nothing else detects that two proposed genres
name the same document class. Over-split genres leak cues into each other (the cue verifier then
rejects them) and cap each other's classifier confidence, since `_confidence` is bounded by
`(leader - runner_up) / _MARGIN_SCALE` (`ekg/classify/classify.py`).

Candidates are measured in Stage 1 because Stage 2's questions are keyed by genre name and hashed
into the rulings' signature; a merge applied after Stage 2 would orphan the ruling on the
discarded name. Stage 2 rules on the merge and Stage 3 applies it.

Two signals feed the leaf, and neither is a verdict: `checks.genre_collisions` reads the cue leak
map (no model call), and P12 asks the model once per round which labels name one form and
function. Only a P12 pair that clears `adapt.min_stability` is `accepted`; the corpus signal is
recorded with its arithmetic but does not shortlist alone, since it compares proposed (not
accepted) cue terms and fires on most pairs. `accepted` ranks rather than gates: Stage 2 always
asks `merge_types:genres` and carries every row as ranked evidence (see `stage2.build_questions`).

Resolvers are not a leaf
------------------------
`DomainProfile.resolvers` binds an entity type to a controlled vocabulary. The assay does not
produce it:

1. The binding depends on deployment, not the corpus: `_default_vocabularies`
   (`orchestrate/drivers.py`) reads ontology files from `$EKG_VOCAB_DIR` on the host that runs
   resolve, which Stage 1 never sees.
2. A wrong binding is fail-fast: declaring a binding whose backend did not load makes
   `run_resolve` raise `FatalError` unless `--allow-missing-vocab` is passed.
3. `load_vocabulary` builds the backend from the registry's strategy, not the binding's
   (`resolve/loader.py`), so a proposed `strategy` would be overwritten anyway.

Omitting it costs nothing observable: `resolvers` defaults to `()` and `resolver_for()` returns an
`alias/alias` binding for any unlisted type (`core/profile.py`). Stage 1 still reports the per-type
surface statistics (`checks.surface_shape`) as `vocabulary_advice`: where a controlled vocabulary
would help if the deployment has one.

`genres[].extract_prompt` lives in the profile file
---------------------------------------------------
`genres[].extract_prompt` is the per-genre extraction instruction that `llm_extractor.py` puts in
front of the document. The assay writes it into the profile, plus a computed profile-level
`extract_prompt_generic` fallback, and emits no sibling `.md` file, because:

1. `compute_version` digests the profile JSON only, so prose in a sibling file would not be
   covered by `version` (`versioning.py`, `VERSION_COVERS`).
2. One file means a handover cannot lose half the artefact; the sidecars are evidence, not content.

The engine reads `genres[].extract_prompt`, then `extract_prompt_generic`, then
`prompts/extract/<genre>.md` (`extract/registry.py`). Stage 4 decides from the engine's
`model_fields` whether each key is compared, and reports any key the engine lacks as
`round_trip.not_yet_carried`. `extract_prompt_generic` is not a leaf: it is
computed from ratified `note_types` with no model call, like `version`.

The leaf matters because it is the only channel from `note_types` to the model: the assembled
extract prompt does not otherwise include them, and `note_to_node` (`extract/base.py`) keeps
`raw.note_type` only when the profile declares it. Without it, measured genre names miss the
engine's prompt files and fall back to `_generic.md`.

It is not a measurement: nothing in the corpus proposes prose, and Stage 1's `note_types` carry
`group: ""` (corpus-wide). So the leaf is `synthesized`, and its check is membership: every
identifier it names must be one the corpus verified. No claim is made that it extracts better than
`_generic.md`.

What "empty" means
------------------
Only `entity_types` must be non-empty (`ekg/core/profile.py`). Every other leaf has a valid empty
default. "Measured, found nothing" and "never attempted" are different claims; `Outcome` keeps
them apart, and the manifest reports it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

#: How a leaf's value is arrived at. Drives which stage runs it and what the record must say.
#: `prompt` and `measurement` are Stage 1's two ways of reading the corpus; `normative` is the
#: human's; `synthesized` is a model call over already-ratified content, so it belongs to Stage 3
#: and may produce only prose.
Kind = Literal["prompt", "measurement", "normative", "synthesized"]

#: What the leaf is produced once per. Sets the fan-out, hence the call count.
Fanout = Literal["corpus", "genre", "entity_type"]

#: Distinguishes the two kinds of empty. `not_attempted` is never reported as measured.
Outcome = Literal["measured", "measured_empty", "not_attempted", "ruled", "skipped"]


@dataclass(frozen=True)
class Leaf:
    """One addressable leaf of the profile."""

    #: Dotted path into the profile, with `[]` marking a per-item leaf.
    id: str
    stage: int
    kind: Kind
    fanout: Fanout
    #: `P*` for prompts, `M*` for measurements, a word id for a Stage 3 synthesis
    #: (`EXTRACT_PROMPT`), `None` for normative leaves. A P-number always means a Stage 1
    #: corpus probe.
    probe: str | None
    #: Soft cap CONSOLIDATE cuts to. None = no cap (structural or single-valued).
    target: int | None
    why: str


LEAVES: tuple[Leaf, ...] = (
    # ---------------------------------------------------------------- Stage 1 MEASURABLE
    Leaf("entity_types", 1, "prompt", "corpus", "P1", 20,
         "the ONE leaf that reaches the model at extraction time "
         "(`ekg/extract/llm_extractor.py`:111 injects it into the prompt)"),
    Leaf("note_types", 1, "prompt", "corpus", "P2", 15,
         "names the kind of note. ★ It reaches the model through ONE path only, and that path "
         "is `genres[].extract_prompt` below: nothing in `extract/` injects `note_types` into "
         "a prompt, and `extract/base.py`:134 keeps `raw.note_type` only on an exact match "
         "against this list, substituting the genre otherwise"),
    Leaf("genres[].name", 1, "prompt", "genre", "P3", None,
         "the classifier's output label, and the key every cue hangs off"),
    Leaf("genres[].cues", 1, "prompt", "genre", "P4", 30,
         "the leaf v1 got wrong: it admitted serializer keys, which `GenreSpec`:48-50 forbids. "
         "★ The only Stage 1 leaf with a Stage 2 question over it (2026-08-28): a row the leak "
         "scan marked `reviewable` rather than rejecting is offered to the operator by "
         "`admit_reviewable_cues` and applied by Stage 3's RULE 9. The verdict text already said "
         "a human decides; until then nothing asked one"),
    Leaf("genres[].filename_tokens", 1, "prompt", "genre", "P5", 10,
         "classification signal available without opening the file"),
    Leaf("genres[].formats", 1, "measurement", "genre", "M1", None,
         "no prompt needed — a cross-tab of P(genre | format) over the corpus"),
    Leaf("date_rules.path_patterns", 1, "prompt", "corpus", "P6", None,
         "directory layout often encodes the date more reliably than the text does"),
    Leaf("date_rules.filename_patterns", 1, "prompt", "corpus", "P7", None,
         "same, over names"),
    Leaf("date_rules.content_patterns", 1, "prompt", "corpus", "P8", None,
         "the most verifiable leaf in the profile: a regex either matches a real date or it "
         "does not, so the verifier is execution rather than judgement"),
    Leaf("date_rules.venues", 1, "prompt", "corpus", "P9", None,
         "weakest leaf, optional — a named event with a resolvable date"),
    Leaf("date_rules.content_scan_chars", 1, "measurement", "corpus", "M2", None,
         "no prompt needed — a percentile of the byte offset of the first date found"),
    Leaf("guard_token_pairs[]candidates", 1, "prompt", "corpus", "P11", None,
         "candidates only; excludes the `X+`/`X-` and `non-X`/`X` cases "
         "`ekg/core/profile.py`:206-213 already handles universally"),
    Leaf("genres[]merge_candidates", 1, "prompt", "corpus", "P12", None,
         "pairs of PROPOSED genres that may be one document class. The only leaf id that is not "
         "a path into the profile, and the missing dot says so: what it proposes is a change to "
         "the genre SET, which Stage 2 rules on and Stage 3 applies to `genres[].name`. Two "
         "signals per pair — the cue leak map (free) and P12 (one call per round) — and neither "
         "is a verdict; only a P12 pair is put to the operator. See `WHY A MERGE IS MEASURED IN "
         "STAGE 1`"),
    # ---------------------------------------------------------------- Stage 2 NORMATIVE
    Leaf("genres[].authority", 2, "normative", "genre", None, None,
         "becomes claim strength and derives `supersedes` (`ekg/claims/stage.py`:390,400) — "
         "it decides which document wins"),
    Leaf("date_rules.role_priority", 2, "normative", "corpus", None, None,
         "both the ordering AND the definition of valid roles: a role left OUT cannot win at "
         "all (`ekg/core/profile.py`:106-111)"),
    Leaf("date_rules.source_priority", 2, "normative", "corpus", None, None,
         "the tiebreak within a role — `ekg/core/profile.py`:130-134 calls it "
         "'a JUDGMENT, not a law'"),
    Leaf("guard_token_pairs", 2, "normative", "corpus", None, None,
         "ratifies P11: 'these two words mean it is never the same entity'"),
    # ---------------------------------------------------------------- Stage 3 SYNTHESIZED
    Leaf("genres[].extract_prompt", 3, "synthesized", "genre", "EXTRACT_PROMPT", None,
         "the text `llm_extractor.py`:109-116 puts in front of the document, and the only "
         "channel by which `note_types` reaches the model at all. A key in the profile file, "
         "covered by `version`, and dropped on load until `GenreSpec` declares the field"),
)

BY_ID: dict[str, Leaf] = {leaf.id: leaf for leaf in LEAVES}
BY_PROBE: dict[str, Leaf] = {leaf.probe: leaf for leaf in LEAVES if leaf.probe}

MEASURABLE: tuple[Leaf, ...] = tuple(x for x in LEAVES if x.stage == 1)
NORMATIVE: tuple[Leaf, ...] = tuple(x for x in LEAVES if x.stage == 2)
SYNTHESIZED: tuple[Leaf, ...] = tuple(x for x in LEAVES if x.stage == 3)

#: The leaves that end up as keys in `<name>@<version>.json` (17 of 18).
#: `genres[]merge_candidates` is the only exclusion: it is a proposal about the genre set whose
#: answer lands in `genres[].name`; the evidence sidecar carries it.
IN_PROFILE_FILE: tuple[Leaf, ...] = tuple(x for x in LEAVES
                                          if x.id != "genres[]merge_candidates")


def leaf(leaf_id: str) -> Leaf:
    try:
        return BY_ID[leaf_id]
    except KeyError:
        raise KeyError(f"unknown leaf {leaf_id!r}; known: {sorted(BY_ID)}") from None


def fanout_count(n_genres: int, n_types: int,
                 include_optional: bool = True) -> dict[str, int]:
    """Model calls per sample round, by fan-out class, computed from `MEASURABLE`.

    No measurable prompt currently fans out over entity types, so `entity_type_calls` is 0 and
    `n_types` has no effect. `include_optional` mirrors the run's flag: `propose_rounds` skips a
    prompt whose spec is `optional` unless it is set, and the spec (not a list here) decides
    which prompts are optional.
    """
    from . import prompts as PR       # local: prompts is the owner of `optional`

    per = {"corpus": 0, "genre": 0, "entity_type": 0}
    for x in MEASURABLE:
        if x.kind != "prompt":
            continue  # measurements are not model calls
        if not include_optional and getattr(getattr(PR, x.probe or "", None),
                                            "optional", False):
            continue
        per[x.fanout] += 1
    return {
        "corpus_calls": per["corpus"],
        "genre_calls": per["genre"] * n_genres,
        "entity_type_calls": per["entity_type"] * n_types,
        "total_per_round": per["corpus"] + per["genre"] * n_genres
        + per["entity_type"] * n_types,
    }
