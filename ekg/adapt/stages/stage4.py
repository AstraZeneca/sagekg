"""Stage 4, COMPUTED: emit the profile file, the result of the profile adaptation assay.

This stage computes (a version over content it did not choose), checks (that what Stage 3
decided is what reached the file), and emits. It decides nothing; any choice belongs in Stage 3.

The artefact is JSON that `DomainProfile.model_validate_json` loads directly, so no code
generator is needed. Two consequences:

  * Validation is not evidence the content arrived. `DomainProfile` uses pydantic's default
    `extra="ignore"`, so a misspelled leaf name is dropped silently and the file still
    validates. This stage therefore compares the loaded object against the handoff leaf by
    leaf; that comparison is the real check.
  * Whether the file can be bound by path (`EKG_PROJECT_<NAME>_PROFILE`) is measured against
    the running engine (`_path_binding_disclosure`) and written into the manifest's `limits`.
    The assay never writes into `ekg/profiles/`, so a corpus-derived profile cannot replace a
    ratified seed.

Every leaf carries its own outcome from the measurement, distinguishing "measured, nothing
found" from "never probed", and every normative leaf carries a three-valued `source`, tallied
in the manifest, so an operator-authored leaf never reads as corpus-derived.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..contract import canonical_hash
from ..versioning import MAX_STATUS, STATUS_LADDER, VERSION_COVERS, compute_version
from .artefact import ArtefactError, link, utc_now, verify_chain, write_artefact


class EmitRefused(RuntimeError):
    """Emission stopped because a governance rule was not met. Never a warning.

    A profile with a bad provenance claim is worse than no profile, because the claim is what
    a reader trusts.
    """


# ------------------------------------------------------------------------------ the profile

#: The fields of a resolver row, all blank, as the single row an otherwise-empty `resolvers`
#: carries. Names match the engine's `ResolverBinding`
#: (`test_the_resolver_placeholder_matches_the_engines_own_fields`). No value is filled in, so
#: the placeholder carries no undecided configuration.
#:
#: The engine's `drivers._controlled_types` requires a non-empty `entity_type`, so this row is
#: inert; `_blank_row_safety_disclosure` measures that against the running engine and records it
#: in the manifest.
_RESOLVER_ROW_PLACEHOLDER: dict[str, str] = {"entity_type": "", "vocabulary": "", "strategy": ""}


def build_profile(handoff: Mapping) -> dict:
    """Stage 3's content, shaped for the engine, with `version` computed last.

    The only transformation is structural: Stage 3 stores date patterns and venues in the
    handoff's shape and the engine wants `DatePattern`/`VenueEntry` field names. No value is
    chosen, defaulted or dropped here; anything that would need choosing raises.

    The two prompt keys are copied only when non-empty, so a profile assembled with
    `--no-extract-prompts` has neither key.

    `resolvers` with no binding declared carries a single blank row rather than nothing. The
    row is hashed by `compute_version` and is inert (see `_RESOLVER_ROW_PLACEHOLDER`).
    """
    src = handoff["content"]["profile"]
    date_rules = dict(src.get("date_rules") or {})

    def pats(key: str) -> list[dict]:
        out = []
        for spec in date_rules.get(key, []):
            row = {"regex": spec["regex"]}
            for opt in ("role", "precision", "confidence"):
                if spec.get(opt) is not None:
                    row[opt] = spec[opt]
            out.append(row)
        return out

    dr: dict[str, Any] = {}
    for key in ("path_patterns", "filename_patterns", "content_patterns"):
        if date_rules.get(key):
            dr[key] = pats(key)
    if date_rules.get("venues"):
        dr["venues"] = [
            {"name": v["value"], "aliases": list(v.get("aliases") or ()),
             **{k: v[k] for k in ("start", "end", "role", "precision") if v.get(k)}}
            for v in date_rules["venues"]]
    for key in ("role_priority", "source_priority", "content_scan_chars"):
        if date_rules.get(key) is not None:
            dr[key] = date_rules[key]

    profile = {
        "name": src["name"],
        "version": "",                       # stamped below, over everything else
        "entity_types": list(src["entity_types"]),
        "note_types": list(src.get("note_types") or []),
        "genres": [
            {"name": g["name"], "authority": g["authority"],
             "cues": list(g.get("cues") or []),
             "filename_tokens": list(g.get("filename_tokens") or []),
             "formats": list(g.get("formats") or []),
             **({"extract_prompt": g["extract_prompt"]} if g.get("extract_prompt") else {})}
            for g in src.get("genres") or []],
        # With no binding declared, a single blank row instead of an empty list: an empty list
        # would read as a measurement that came back empty (resolvers are not measured; see
        # `leaves.py`), and the blank row shows a reader the field names. The engine ignores it.
        "resolvers": [
            {"entity_type": r["entity_type"], "vocabulary": r["vocabulary"],
             "strategy": r["strategy"]}
            for r in src.get("resolvers") or []] or [dict(_RESOLVER_ROW_PLACEHOLDER)],
        "date_rules": dr or None,
        "guard_token_pairs": [list(p) for p in src.get("guard_token_pairs") or []],
    }
    if src.get("extract_prompt_generic"):
        profile["extract_prompt_generic"] = src["extract_prompt_generic"]
    # `version` is what the pipeline keys idempotency on. The engine's
    # `core.profile.profile_digest` covers every field of a bound profile and is stamped beside
    # it, so the same version arriving with different content is detectable.
    profile["version"] = compute_version(profile)
    return profile


# ------------------------------------------------------------------------------ the checks

class _Unwritten:
    """Sentinel: Stage 3 did not write this leaf at all, as distinct from writing it empty.

    An omitted leaf lets the engine's default apply. Coercing it to `[]` / `{}` would make the
    round-trip check read a non-empty engine default (e.g. `role_priority`) as a leaf that did
    not survive, so the distinction is made once, for every leaf, where the value is read.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "<not written by stage 3>"


UNWRITTEN = _Unwritten()


def _plain(value):
    """JSON-safe form for the report: the sentinel becomes a string."""
    return repr(value) if value is UNWRITTEN else value


#: Leaf name -> comparable value. Named leaves on both sides: a key-set comparison would miss a
#: leaf that loaded as a different value, and a whole-object comparison would report engine
#: defaults never set.
def _comparable(profile: Mapping) -> dict:
    dr = profile.get("date_rules") or {}
    genres = {g["name"]: g for g in profile.get("genres") or []}

    def leaf(mapping: Mapping, key: str, coerce=lambda x: x):
        """The value as written, or `UNWRITTEN`. `None` counts as unwritten, as in the engine."""
        raw = mapping.get(key)
        return UNWRITTEN if raw is None else coerce(raw)

    out = {
        "name": leaf(profile, "name"),
        "entity_types": leaf(profile, "entity_types", sorted),
        "note_types": leaf(profile, "note_types", sorted),
        "genre_names": sorted(genres) if profile.get("genres") is not None else UNWRITTEN,
        "guard_token_pairs": leaf(profile, "guard_token_pairs",
                                  lambda v: sorted(tuple(p) for p in v)),
        "resolvers": leaf(profile, "resolvers",
                          lambda v: sorted((r["entity_type"], r["vocabulary"], r["strategy"])
                                           for r in v)),
        "date_role_priority": leaf(dr, "role_priority", list),
        "date_source_priority": leaf(dr, "source_priority", dict),
        "content_scan_chars": leaf(dr, "content_scan_chars"),
    }
    # The prompt keys appear only when present, on either side, so a profile without prompts
    # and an engine without the field produce no prompt lines.
    if profile.get("extract_prompt_generic"):
        out["extract_prompt_generic"] = profile["extract_prompt_generic"]
    for name, g in genres.items():
        out[f"genre:{name}:authority"] = leaf(g, "authority")
        out[f"genre:{name}:cues"] = leaf(g, "cues", sorted)
        out[f"genre:{name}:filename_tokens"] = leaf(g, "filename_tokens", sorted)
        out[f"genre:{name}:formats"] = leaf(g, "formats", sorted)
        if g.get("extract_prompt"):
            out[f"genre:{name}:extract_prompt"] = g["extract_prompt"]
    for key in ("path_patterns", "filename_patterns", "content_patterns"):
        out[f"date:{key}"] = leaf(dr, key, lambda v: sorted(p["regex"] for p in v))
    out["date:venues"] = leaf(dr, "venues",
                              lambda v: sorted(x.get("name", x.get("value")) for x in v))
    return out


def _normalise_loaded(obj) -> dict:
    """A loaded `DomainProfile` reduced to the same shape `_comparable` produces."""
    def val(x):
        return getattr(x, "value", x)

    dr = obj.date_rules
    return _comparable({
        "name": obj.name,
        "entity_types": list(obj.entity_types),
        "note_types": list(obj.note_types),
        # `getattr` with a default: the engine may not declare the prompt fields. See
        # `_uncarried_leaves`.
        "extract_prompt_generic": getattr(obj, "extract_prompt_generic", None),
        "genres": [{"name": g.name, "authority": val(g.authority), "cues": list(g.cues),
                    "filename_tokens": list(g.filename_tokens),
                    "formats": [val(f) for f in g.formats],
                    "extract_prompt": getattr(g, "extract_prompt", None)} for g in obj.genres],
        "resolvers": [{"entity_type": r.entity_type, "vocabulary": r.vocabulary,
                       "strategy": val(r.strategy)} for r in obj.resolvers],
        "guard_token_pairs": [list(p) for p in obj.guard_token_pairs],
        "date_rules": None if dr is None else {
            "path_patterns": [{"regex": p.regex} for p in dr.path_patterns],
            "filename_patterns": [{"regex": p.regex} for p in dr.filename_patterns],
            "content_patterns": [{"regex": p.regex} for p in dr.content_patterns],
            "venues": [{"name": v.name} for v in dr.venues],
            "role_priority": [val(r) for r in dr.role_priority],
            "source_priority": dict(dr.source_priority),
            "content_scan_chars": dr.content_scan_chars,
        },
    })


#: Leaf keys written that name a field the engine may not declare. A bare key is a
#: `DomainProfile` field, a `genre:<name>:<field>` key a `GenreSpec` field. Whether the exemption
#: applies is measured in `_uncarried_leaves`.
_PROPOSED_PROFILE_FIELDS: tuple[str, ...] = ("extract_prompt_generic",)
_PROPOSED_GENRE_FIELDS: tuple[str, ...] = ("extract_prompt",)


def _uncarried_leaves(ours: Mapping) -> set[str]:
    """Which of our leaf keys this checkout's engine has no field for.

    With `extra="ignore"`, a prompt key the engine does not declare validates and is dropped on
    load; the round-trip check would otherwise report it as a leaf that did not survive. The
    exemption is decided from the engine's `model_fields` at check time, so once the engine
    declares a field its key is compared like any other leaf.
    """
    from ekg.core.profile import DomainProfile, GenreSpec

    out = set()
    for key in ours:
        if key.startswith("genre:"):
            field, fields = key.rsplit(":", 1)[-1], GenreSpec.model_fields
            proposed = _PROPOSED_GENRE_FIELDS
        else:
            field, fields = key, DomainProfile.model_fields
            proposed = _PROPOSED_PROFILE_FIELDS
        if field in proposed and field not in fields:
            out.add(key)
    return out


def _prompt_reading_disclosure() -> str:
    """Whether the engine reads the carried prompts, measured from `model_fields`.

    The disclosure text is chosen from the running engine so it is never stale.
    """
    from ekg.core.profile import DomainProfile, GenreSpec

    missing = [n for n, m in (("GenreSpec.extract_prompt", "extract_prompt" in GenreSpec.model_fields),
                              ("DomainProfile.extract_prompt_generic",
                               "extract_prompt_generic" in DomainProfile.model_fields))
               if not m]
    if missing:
        return (
            f"NOT READ. This checkout's engine does not declare {', '.join(missing)}, and "
            "`model_config` is `{}` so `extra=\"ignore\"` drops the key on load — the file "
            "validates and the engine does not see the prose. `round_trip.not_yet_carried` "
            "above lists exactly which keys that applies to, measured from `model_fields` "
            "rather than asserted. Three lines in the engine close it: `extract_prompt` on "
            "`GenreSpec`, `extract_prompt_generic` on `DomainProfile`, and "
            "`prompt=g.extract_prompt or profile.extract_prompt_generic or load_prompt(g.name)` "
            "in `ekg/extract/registry.py`. The middle term is not optional: without it a "
            "genre whose prompt was refused falls past the profile's own fallback to the "
            "engine's static `_generic.md`, which knows none of this domain's note types.")
    return (
        "READ. `GenreSpec.extract_prompt` and `DomainProfile.extract_prompt_generic` are "
        "declared in this checkout, and `build_default_registry` (`ekg/extract/registry.py`) "
        "resolves the prompt as "
        "`g.extract_prompt or profile.extract_prompt_generic or load_prompt(g.name)` — so the "
        "prose in this file is what the extractor is actually given, and "
        "`round_trip.not_yet_carried` is empty. Two consequences worth stating: a genre whose "
        "prompt was REFUSED still falls through to the profile's own generic and only then to "
        "the engine's static `_generic.md`; and because the prose now reaches the model, a "
        "version minted here is not comparable with one minted while the fields were absent, "
        "even for identical leaves.")


def _path_binding_disclosure() -> str:
    """Whether a project can bind this file by path, measured against the running engine.

    The probe is in `ports/profile.py`; this function only words the manifest entry.
    """
    from ..ports.profile import engine_binds_profile_by_path

    if not engine_binds_profile_by_path():
        return (
            "NOT BINDABLE BY PATH. This checkout resolves `EKG_PROJECT_<NAME>_PROFILE` as a "
            "shelf NAME only, so a project cannot point at this file and the emitted profile "
            "has no way into a run. That is a gap in the ENGINE; it is disclosed here rather "
            "than worked around by writing into `ekg/profiles/`, which would make the assay a "
            "producer of engine source.")
    return (
        "BINDABLE BY PATH. `Project.profile` (`ekg/orchestrate/project.py`) reads "
        "`EKG_PROJECT_<NAME>_PROFILE` as a shelf name or, when it ends in `.json`, as a path "
        "loaded through `ekg.profiles.load_profile` — so this file is bound straight out of "
        "the run directory it was emitted into, with no copy into the shelf and no name "
        "collision with the seed it was measured against. Two editions of one profile stay "
        "distinct, which is what makes `version` usable downstream at all.")


def round_trip(profile: Mapping, text: str) -> dict:
    """Acceptance test: emit -> load -> register -> get, then compare leaf by leaf.

    The three assertions, in the order they catch things:
      1. the loaded object equals what we wrote, leaf by leaf   (catches `extra="ignore"` drops)
      2. recomputing `version` from the file alone reproduces the filename
      3. registering and fetching by name returns the same object

    Check 1 sorts every written leaf into `differences` (refuses), `defaulted` (nothing
    written, the engine chose) or `not_yet_carried` (written, but this engine has no field for
    it). Only the first is a failure.
    """
    from ..ports.profile import validate_profile_json

    ok, message, keys = validate_profile_json(text)
    result: dict[str, Any] = {"validates": ok, "message": message, "keys": keys,
                              "differences": [], "defaulted": [], "not_yet_carried": [],
                              "version_reproduced": None, "registry_round_trip": None}
    if not ok:
        return result

    from ekg.core.profile import DomainProfile

    loaded = DomainProfile.model_validate_json(text)
    ours, theirs = _comparable(profile), _normalise_loaded(loaded)
    # Iterate over our keys only: the question is whether everything written survived. Engine
    # defaults for unset leaves are not losses.
    #
    # An unwritten leaf is listed in `defaulted`, not compared; its absence is already recorded
    # as a decision (Stage 2 signs the decline, Stage 3 labels the empty).
    uncarried = _uncarried_leaves(ours)
    for key in sorted(ours):
        a, b = ours[key], theirs.get(key, UNWRITTEN)
        if key in uncarried:
            result["not_yet_carried"].append({
                "leaf": key, "chars": len(a) if isinstance(a, str) else None,
                "why": "written into the profile file, and dropped on load because this "
                       "checkout's engine does not declare the field (`extra=\"ignore\"`). The "
                       "text is in the file and covered by `version`; nothing reads it yet."})
            continue
        if a is UNWRITTEN:
            result["defaulted"].append({"leaf": key, "engine_value": _plain(b)})
            continue
        if json.dumps(_plain(a), sort_keys=True, default=str) != json.dumps(
                _plain(b), sort_keys=True, default=str):
            result["differences"].append({"leaf": key, "written": _plain(a),
                                          "loaded_back": _plain(b)})

    # Recompute `version` from the file, not the in-memory dict.
    from_file = json.loads(text)
    recomputed = compute_version({**from_file, "version": ""})
    result["version_reproduced"] = (recomputed == profile["version"])
    result["version_recomputed"] = recomputed

    # Registration is not performed: `register_profile` mutates a process-global registry with
    # no collision guard. Stage 3 already refused on collision, and `get_profile` keys on
    # `profile.name`, which check 1 compares.
    result["registry_round_trip"] = {
        "performed": False,
        "why": ("`register_profile` mutates a process-global `_REGISTRY` with no collision "
                "guard; Stage 3 already refused on a name collision against `list_profiles()`, "
                "and `get_profile` keys on `profile.name`, which leaf 1 of this comparison "
                "already checks"),
        "name_as_loaded": loaded.name,
    }
    return result


def _status(handoff: Mapping, *, requested: str) -> tuple[str, list[str]]:
    """Compute the status from the state of the evidence, then cap it. Never granted by a flag."""
    reasons: list[str] = []
    content = handoff["content"]
    sig = content.get("signature") or {}
    checks = content.get("checks") or {}

    if requested not in STATUS_LADDER:
        raise EmitRefused(f"unknown status {requested!r}; one of {list(STATUS_LADDER)}")
    if STATUS_LADDER.index(requested) > STATUS_LADDER.index(MAX_STATUS):
        raise EmitRefused(
            f"refusing to emit at status {requested!r}. {MAX_STATUS!r} is the ceiling a "
            f"machine may reach; the step above it is a developer's commit (§16.6), which is "
            f"the ratification signature and cannot be granted by a flag.")

    effective = requested
    # The `n_decided == 0` cap below tests whether any normative question was answered.
    if checks.get("failed"):
        effective = "draft"
        reasons.append("Stage 1's required checks did not pass ("
                       + ", ".join(checks["failed"]) + "), so the measurements behind this "
                       "profile do not meet §1.7's bar")
    if sig.get("n_decided", 0) == 0 and sig.get("n_declined", 0):
        effective = "draft"
        reasons.append(f"all {sig['n_declined']} normative questions were declined: the "
                       f"profile is entirely engine defaults on its normative leaves")
    if effective != requested:
        reasons.insert(0, f"requested {requested!r}, emitted as {effective!r}")
    return effective, reasons


#: What every emitted profile's manifest says about `resolvers`. The assay declares no bindings
#: (see `leaves.py`), and silence would read as "measured, found none".
_RESOLVERS_LIMIT = (
    "`resolvers` is OUT OF SCOPE for this assay and carries one BLANK row on purpose — the field "
    "names of a binding, unfilled, so nothing was measured empty and nothing is hidden. A filled "
    "row would say: look this entity type's names up in this reference list, so one thing written "
    "many ways across documents becomes one entry. Which controlled vocabulary applies to an "
    "entity type is decided by "
    "`$EKG_VOCAB_DIR` on the host that runs resolve (`orchestrate/drivers.py`:983-1007), which "
    "no corpus measurement can see, and a declared binding whose backend does not load makes "
    "`run_resolve` raise `FatalError`. Empty is behaviourally "
    "identical to binding every type to `alias`, because `resolver_for()` returns a writable "
    "`alias/alias` default for any type not listed (`core/profile.py`:246-251). Where a "
    "vocabulary would pay is reported, without a verdict, as `vocabulary_advice` in the "
    "evidence sidecar."
)


def _blank_row_safety_disclosure() -> str:
    """Whether the blank row survives a `resolve` run, measured by asking the engine.

    Hands the engine's `_controlled_types` the row this stage emits (via `ports/profile.py`).
    No vocabulary is loaded and no corpus is read.
    """
    from ..ports.profile import engine_ignores_a_resolver_row_naming_no_entity_type

    if not engine_ignores_a_resolver_row_naming_no_entity_type(_RESOLVER_ROW_PLACEHOLDER):
        return (
            "★ NOT YET SAFE TO BIND: this checkout's `_controlled_types` "
            "(`orchestrate/drivers.py`) counts the blank row as a CONTROLLED binding for the "
            "entity type `\"\"`. Nothing can load a backend for that, so `run_resolve` raises "
            "`FatalError` unless `--allow-missing-vocab` is passed — and passing it disables "
            "the guard for every real entity type at once. The fix is one line in the ENGINE, a "
            "row naming no entity type is not a binding; filling `strategy` with `alias` here "
            "instead would hide the defect behind a value the assay invented.")
    return (
        "The blank row is inert on this checkout: `_controlled_types` "
        "(`orchestrate/drivers.py`) requires a non-empty `entity_type`, so a row naming no type "
        "is not a binding and `resolve` neither enforces nor reports it. Measured here by "
        "handing the engine the row this stage emits, not by reading its source.")


def _resolver_disclosure(profile: Mapping) -> list[str]:
    """The hand-edit path. Stage 3 emits no bindings, so any binding here was written by hand.

    `build_profile` passes a handoff-supplied `resolvers` block straight through, and it is the
    only leaf that can stop a later stage on another host. A non-alias binding is therefore
    disclosed by name in the manifest and in `status_reasons`.
    """
    rows = [r for r in profile.get("resolvers") or []
            if str(r.get("strategy") or "").strip().lower() not in ("", "alias")]
    if not rows:
        return []
    named = ", ".join(f"{r.get('entity_type')}->{r.get('vocabulary')} ({r.get('strategy')})"
                      for r in rows)
    return [
        f"{len(rows)} resolver binding(s) are declared with a non-`alias` strategy: {named}. "
        f"The assay produces no bindings, so these were HAND-AUTHORED into the handoff and no "
        f"measurement or ruling stands behind them. `run_resolve` will raise `FatalError` on "
        f"any host where the backend does not load (`orchestrate/drivers.py`:1036-1045) unless "
        f"`--allow-missing-vocab` is passed; loading depends on `$EKG_VOCAB_DIR` at that host, "
        f"not on anything in this file."
    ]


# ------------------------------------------------------------------------------ the sidecars

def _prompt_manifest_block(handoff: Mapping, profile: Mapping) -> dict:
    """What the manifest says about the extraction prompts, per genre, with refusals named.

    The text itself is in the profile file. The manifest adds which genres got a prompt, which
    were refused and why, and what was never measured.
    """
    prompts = handoff["content"].get("extract_prompts")
    genres = {g["name"]: g for g in profile.get("genres") or []}
    if not prompts:
        return {
            "attempted": False,
            "why": "Stage 3 ran with --no-extract-prompts. The profile "
                   "carries no prompt, so every genre extracts under whatever the engine's own "
                   "`load_prompt` returns.",
        }
    return {
        "attempted": True,
        "leaf": "genres[].extract_prompt",
        "kind": "synthesized",
        "probe": "EXTRACT_PROMPT",
        "exposure": "aggregate",
        "where": "IN the profile file: `genres[].extract_prompt`, plus the computed "
                 "profile-level `extract_prompt_generic`. There are no sibling `.md` files: as of "
                 "2026-08-27 the whole profile is ONE artefact, so a handover cannot lose half of "
                 "it and `version` covers the prose (`VERSION_COVERS`).",
        "n_genres_with_a_prompt": sum(1 for g in genres.values() if g.get("extract_prompt")),
        "n_genres_without_one": sum(1 for g in genres.values() if not g.get("extract_prompt")),
        "generic_chars": len(profile.get("extract_prompt_generic") or ""),
        "per_genre": {
            name: {"in_profile": bool(genres.get(name, {}).get("extract_prompt")),
                   "note_types": row.get("note_types", []),
                   "n_note_types_rejected": len(row.get("note_types_rejected", [])),
                   "chars": row.get("chars"),
                   "runs_long": row.get("runs_long", False),
                   "schema_shaped": row.get("schema_shaped", False),
                   "uncertain": row.get("uncertain", False),
                   "refused_because": row.get("why", [])}
            for name, row in sorted(prompts.get("by_genre", {}).items())},
        "how_the_engine_will_find_them": prompts.get("how_the_engine_will_find_them", ""),
        "not_measured": prompts.get("not_measured", ""),
        "not_yet_read": _prompt_reading_disclosure(),
    }


def build_manifest(handoff: Mapping, profile: Mapping, *, status: str,
                   status_reasons: Sequence[str],
                   round_trip_result: Mapping, evidence_ref: str) -> dict:
    """The provenance record, built so every claim in it is checkable."""
    content = handoff["content"]
    prov = content.get("provenance", {})
    rec = content.get("reconciliation", {})
    # A handoff without a review block is reported as `attempted: false`, never as clean.
    review = content.get("genre_set_review") or {
        "attempted": False, "n_findings": 0, "by_kind": {},
        "why_not": "this handoff was written by a Stage 3 that had no genre-set review",
    }
    # Which leaves came from where, by name, so a reader can tell whether a given leaf was
    # decided by a person or defaulted.
    by_source: dict[str, list[str]] = {}
    for path, rowp in sorted(prov.items()):
        by_source.setdefault(rowp.get("source", "?"), []).append(path)

    # Per-leaf outcomes from the measurement, distinguishing "probed, found nothing" from
    # "never probed".
    outcomes = {}
    for path, rowp in sorted(prov.items()):
        if "outcome" in rowp:
            outcomes[path] = rowp["outcome"]
    for leaf_id, blob in sorted((rec.get("empties") or {}).items()):
        outcomes.setdefault(leaf_id, blob["outcome"])

    return {
        "assay": "profile_v2",
        "name": profile["name"],
        "version": profile["version"],
        "created": utc_now(),
        "status": status,
        "status_ladder": list(STATUS_LADDER),
        "status_is_capped_at": MAX_STATUS,
        "status_reasons": list(status_reasons),
        "chain": {
            "handoff_digest": handoff["digest"],
            "inputs": list(handoff.get("inputs", [])),
            # The chain is absolute; individual human answers may be reused per question when
            # the answer space is identical. `provenance_counts` shows the split.
            "note": ("each stage recorded the digest of what it was built from, so this profile "
                     "is attached to exactly one measurement and one set of rulings, and Stage 3 "
                     "refuses any other. A HUMAN ANSWER inside those rulings may have been reused "
                     "from an earlier reading of a corpus that grew — that is per-question, "
                     "decided by the answer space's own `inputs_digest`, and disclosed as "
                     "`operator_carried` in `provenance_by_source` rather than folded into "
                     "`operator`"),
        },
        "version_algorithm": {
            "prefix": "a1",
            "digest": "canonical_hash of the fields below, first 12 hex chars",
            "covers": list(VERSION_COVERS),
            "carried_from": "assay/render.py (v1) unchanged — identical content therefore "
                            "yields an identical version under v1 and v2, which is what makes "
                            "the two comparable",
            "relation_to_the_engines_digest": (
                "`core/profile.py::profile_digest` (the engine's own number) covers EVERY field "
                "of a bound profile, so it is the wider of the two; this version is what the "
                "pipeline keys idempotency on. A store stamps both, which is how the same "
                "version name carrying different content is caught. This key formerly claimed "
                "to be wider than `induce/induction.py`'s `profile_version`; that module is "
                "retired and the claim is withdrawn, not merely re-pathed"),
        },
        # Per-leaf outcomes, as data.
        "leaf_outcomes": outcomes,
        "outcome_vocabulary": {
            "measured": "probed, and the corpus supported at least one value",
            "measured_empty": "probed, and nothing cleared the statistics",
            "not_attempted": "never probed in this run",
            "skipped": "a human was asked and declined; the engine default applies",
        },
        # Operator-supplied values are disclosed, not just inherited ones.
        "provenance_by_source": by_source,
        "provenance_counts": {k: len(v) for k, v in sorted(by_source.items())},
        "source_vocabulary": {
            "measured": "derived from the corpus and verified against it",
            "operator": "supplied by a person; the corpus did not propose it",
            # A carried ruling is a person's answer from an earlier reading; the evidence under
            # it is this run's. Counted and named only; nothing branches on it.
            "operator_carried": ("supplied by a person at an EARLIER reading of this corpus and "
                                 "carried forward: the same question with the same closed set of "
                                 "answers, unanswered in this run. The ruling is theirs, the "
                                 "evidence under it is this run's — see `carried_forward` in the "
                                 "rulings artefact for the digest it came from"),
            "engine_default": "nobody decided; the engine's own default applies",
            "synthesized": "produced by the naming call over assembled content (name only)",
            "human_authored": "supplied with --name after the naming call was unusable",
        },
        "provenance": prov,
        "reconciliation": {"actions": rec.get("actions", []),
                           "n_empties": len(rec.get("empties") or {})},
        "signature": content.get("signature", {}),
        "checks": content.get("checks", {}),
        "corpus": content.get("corpus", {}),
        "round_trip": round_trip_result,
        "evidence": evidence_ref,
        # The prompt text is in the profile; this records how it got there.
        "extract_prompts": _prompt_manifest_block(handoff, profile),
        # Counts only; the findings are prose and live in the evidence sidecar. The review does
        # not affect `status`, since it has no consequence in the profile.
        "genre_set_review": {
            k: review[k] for k in ("attempted", "n_findings", "by_kind", "means", "why_not")
            if k in review
        },
        "limits": [
            "Binding: " + _path_binding_disclosure(),
            "`DomainProfile.model_config` is `{}`, so `extra=\"ignore\"` applies and a "
            "misspelled leaf name would validate clean while being dropped. The `round_trip` "
            "block above is the check that catches that; validation alone does not.",
            "Two things in this file reach the LLM: `entity_types` (`llm_extractor.py`:111) and "
            "the per-genre `extract_prompt` (`llm_extractor.py`:109-116). Every other leaf is "
            "deterministic engine configuration.",
            "The extraction prompts: " + _prompt_reading_disclosure(),
            "`version` DOES cover the extraction prompts, as of 2026-08-27: `genres` is digested "
            "whole and `extract_prompt_generic` is named in `VERSION_COVERS`. So the version "
            "string identifies the prose the extractor would be given, and round-trip check 2 "
            "still recomputes it from the emitted file alone. The cost of that: this version is "
            "NOT comparable with one minted before the prompts moved into the profile, even for "
            "identical leaves. A profile emitted with `--no-extract-prompts` carries neither key "
            "and is comparable.",
            "Nothing here elevates a profile above `reviewed`. The step above it is a "
            "developer's commit.",
            _RESOLVERS_LIMIT + " " + _blank_row_safety_disclosure(),
            *_resolver_disclosure(profile),
        ],
    }


def build_evidence(handoff: Mapping, profile: Mapping) -> dict:
    """Per-leaf evidence, kept out of the profile so the profile stays a clean data file."""
    content = handoff["content"]
    return {
        "assay": "profile_v2",
        "name": profile["name"],
        "version": profile["version"],
        "handoff_digest": handoff["digest"],
        "provenance": content.get("provenance", {}),
        "checks": content.get("checks", {}),
        "reconciliation": content.get("reconciliation", {}),
        "naming": content.get("naming", {}),
        # Verdict-free: surface counts per entity type and the registry this checkout can see.
        # Saying which type needs a vocabulary would require a threshold tuned on this corpus.
        "vocabulary_advice": content.get("vocabulary_advice", {}),
        # The full findings, for the profile owner. Nothing in the profile depends on them; see
        # `reconciliation.actions` for the merges that were applied.
        "genre_set_review": content.get("genre_set_review", {}),
        "note": ("the profile file carries everything an extraction run is GIVEN, including the "
                 "per-genre prompts. Everything a reader needs to CHECK it lives here and in the "
                 "manifest — which is why there are two sidecars and not one big file"),
    }


def _refuse_a_stale_handoff(handoff: Mapping, profile: Mapping) -> None:
    """Refuse when Stage 3 reported prompts but none is in the profile.

    A handoff whose prompt text is not under `content["profile"]` would emit a profile with no
    prompts and a manifest claiming some. Re-running Stage 3 replays from the cassette.
    """
    report = handoff["content"].get("extract_prompts") or {}
    if not report.get("n_written"):
        return
    if any(g.get("extract_prompt") for g in profile.get("genres") or []):
        return
    raise EmitRefused(
        f"the handoff reports {report['n_written']} extraction prompt(s), and none of them is in "
        f"`content['profile']`. This handoff was written by a Stage 3 that emitted the prompts as "
        f"sibling `.md` files (before 2026-08-27); they now live in the profile as "
        f"`genres[].extract_prompt`. Emitting this would produce a profile with no prompts and a "
        f"manifest claiming there are some. Re-run `profile-assemble` — with the same cassette it "
        f"makes no model calls.")


def _configured_only(text: str) -> dict | None:
    """The top-level keys of an emitted profile that configure the engine, for comparing two
    files that carry the same `version`.

    `_`-prefixed documentation keys are dropped: `compute_version` does not hash them, so they
    can be reworded without a new version.

    Returns None when the text is not a JSON object (hand-edited or truncated); the caller
    treats that as an unexplained difference.
    """
    try:
        obj = json.loads(text)
    except Exception:                                               # noqa: BLE001
        return None
    if not isinstance(obj, dict):
        return None
    return {k: v for k, v in obj.items() if not k.startswith("_")}


# ------------------------------------------------------------------------------ orchestration

def run_stage4(handoff: Mapping, *, out_dir: str | Path,
               status: str = MAX_STATUS, upstream: Mapping[str, Mapping] | None = None,
               allow_round_trip_failure: bool = False) -> dict:
    """Compute the version, check the round trip, write the three files. Refuses, never warns.

    No author is collected: the file is attributable through the digest chain back to the
    measurements.
    """
    if handoff["content"].get("decisions_remaining"):
        raise EmitRefused(
            "the handoff still lists decisions: "
            f"{handoff['content']['decisions_remaining']}. Stage 4 computes and emits; it does "
            "not decide. Resolve these in Stage 3.")
    if upstream:
        problems = verify_chain(handoff, upstream)
        if problems:
            raise ArtefactError("the handoff does not match the upstream artefacts "
                                "supplied:\n  - " + "\n  - ".join(problems))

    profile = build_profile(handoff)
    _refuse_a_stale_handoff(handoff, profile)
    text = json.dumps(profile, indent=2, sort_keys=True, default=str)

    rt = round_trip(profile, text)
    if not rt["validates"]:
        raise EmitRefused(
            f"the assembled profile does not load as a `DomainProfile`: {rt['message']}\n"
            f"This is a Stage 3 bug, not an operator error — Stage 3's own validate() should "
            f"have caught it before the handoff was written.")
    if rt["differences"] and not allow_round_trip_failure:
        lines = [f"  - {d['leaf']}: wrote {json.dumps(d['written'], default=str)[:120]}, "
                 f"loaded back {json.dumps(d['loaded_back'], default=str)[:120]}"
                 for d in rt["differences"]]
        raise EmitRefused(
            f"{len(rt['differences'])} leaf/leaves did not survive the round trip:\n"
            + "\n".join(lines)
            + "\n\nThis is what `extra=\"ignore\"` hides: the file validated cleanly and does "
              "not say what Stage 3 decided. Emitting it would ship a profile whose manifest "
              "claims content the engine will never see.")
    if not rt["version_reproduced"]:
        raise EmitRefused(
            f"`version` recomputed from the written file is {rt['version_recomputed']}, but "
            f"the file is stamped {profile['version']}. The filename would then name a "
            f"different profile than the one inside it.")

    effective, reasons = _status(handoff, requested=status)
    # Disclosed, not refused: the operator may have a `$EKG_VOCAB_DIR` this host cannot see.
    # Added to `status_reasons` so it is visible first.
    reasons = list(reasons) + _resolver_disclosure(profile)
    stem = f"{profile['name']}@{profile['version']}"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    profile_path = out / f"{stem}.json"
    evidence_path = out / f"{stem}.evidence.json"
    manifest_path = out / f"{stem}.manifest.json"

    if profile_path.exists():
        # Identical configuration yields an identical version, so a name clash means the same
        # profile was emitted twice. The comparison covers configured keys only: `_`-prefixed
        # documentation keys are outside `compute_version`, so a difference confined to them is
        # permitted and announced. Any other difference refuses.
        existing = profile_path.read_text(encoding="utf-8")
        if existing.strip() != text.strip():
            before, after = _configured_only(existing), _configured_only(text)
            if before is None or before != after:
                raise EmitRefused(
                    f"{profile_path.name} exists and its CONFIGURATION differs from what Stage 4 "
                    f"just built, which should be impossible — `version` covers every configured "
                    f"field, and `_`-prefixed documentation keys were excluded from this "
                    f"comparison. Do not overwrite it; investigate."
                    + ("" if before is not None else
                       "\n(The file on disk is not readable as a JSON object, so it was compared "
                       "as text — it may have been hand-edited.)"))
            reasons = list(reasons) + [
                f"rewrote {profile_path.name} in place: the configuration is identical (same "
                f"`version`) and only `_`-prefixed documentation keys changed"]

    evidence = build_evidence(handoff, profile)
    manifest = build_manifest(handoff, profile, status=effective, status_reasons=reasons,
                              round_trip_result=rt, evidence_ref=evidence_path.name)
    evidence["status"] = effective

    profile_path.write_text(text, encoding="utf-8")
    evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True, default=str),
                             encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str),
                             encoding="utf-8")

    # A stage-4 artefact too, so the chain is complete on disk and the emitted file is
    # addressable by digest like every other stage's output.
    art = write_artefact(out / "profile.artefact.json", stage=4,
                         content={"profile": profile, "status": effective,
                                  "status_reasons": reasons,
                                  "files": {"profile": profile_path.name,
                                            "evidence": evidence_path.name,
                                            "manifest": manifest_path.name},
                                  "round_trip": rt,
                                  "sha256_of_profile_file": canonical_hash(profile)},
                         inputs=[link(handoff)])
    n_with = sum(1 for g in profile["genres"] if g.get("extract_prompt"))
    return {
        "name": profile["name"], "version": profile["version"], "status": effective,
        "status_reasons": reasons,
        "profile_path": str(profile_path), "evidence_path": str(evidence_path),
        "manifest_path": str(manifest_path), "artefact": art,
        "n_entity_types": len(profile["entity_types"]),
        "n_genres": len(profile["genres"]),
        "n_prompts": n_with,
        "n_prompts_missing": len(profile["genres"]) - n_with,
        "generic_prompt_chars": len(profile.get("extract_prompt_generic") or ""),
        # Written into the profile but dropped on load by `extra="ignore"` when the engine does
        # not declare the fields. Surfaced for the CLI.
        "prompt_leaves_not_yet_carried": [d["leaf"] for d in rt["not_yet_carried"]],
        "round_trip_clean": not rt["differences"],
        # Reported, not refused: these leaves take the engine's values because the operator
        # declined them or nothing was measurable.
        "defaulted_leaves": [d["leaf"] for d in rt["defaulted"]],
        # So the CLI reports what the manifest measured about this checkout (binding, prompt
        # reading) rather than keeping its own copy.
        "limits": manifest["limits"],
    }
