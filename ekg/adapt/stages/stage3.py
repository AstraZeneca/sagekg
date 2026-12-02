"""Stage 3 — synthesized. Join, reconcile, name, brief, validate, review; every decision is
made here.

Six jobs, three of them model calls:
  1. JOIN        assemble the profile leaves into a `DomainProfile`-shaped object.
  2. RECONCILE   apply the reconciliation rules to residual conflicts. Deterministic. RULE 7
                 applies any merge Stage 2 ruled on (genre, entity type or note type) and runs
                 before RULES 1-6, because it decides which names those rules are keyed by.
  3. NAME        one LLM call: the only field no other stage can produce.
  4. VALIDATE    the object must satisfy the engine's type contract before it leaves.
  5. BRIEF       one LLM call per genre, producing the per-genre extraction prompt. Runs after
                 VALIDATE and writes `genres[].extract_prompt`.
  6. REVIEW      one LLM call over the finished genre set, side by side. Writes nothing to the
                 profile; it is a report in the handoff. See `review_genre_set`.

Model calls here run after the human's Stage 2 ratification, so they are limited to things
no earlier stage could produce, and none can change a ratified value:

  * `name` describes the whole assembled profile; no earlier stage holds it.
  * an extraction prompt is prose about a genre, which no corpus proposes and Stage 2 did
    not ask for. Prompts are checked to name only identifiers Stage 1 verified.
  * the genre set as a set is visible nowhere else, and the review writes no key.

See `leaves.py` ("`genres[].extract_prompt` lives in the profile file") for why the prompt is
not a leaf in the profile file.

Join rule: neither side may silently overwrite the other. A conflict is either resolved by a
stated rule below or it stops the stage.

By the end of Stage 3 every decision is made. Stage 4 computes, checks and emits; if Stage 4
has to choose something, the choice belonged here.

This stage has no knobs. A knob added here must be read here and reported in the handoff the
way Stage 1 does it (`cfg.report()` under `knobs`), with its CLI flag.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping, Sequence

from . import checks as CK
from . import prompts as PR
from .artefact import ArtefactError, link, verify_chain, write_artefact
from .workers import Breaker, fan_out

#: Everything `DomainProfile` declares except `version`, which Stage 4 computes over `name`.
PROFILE_KEYS = ("name", "entity_types", "note_types", "genres", "date_rules", "resolvers",
                "guard_token_pairs")

_SLUG = re.compile(r"^[a-z][a-z0-9_]{1,31}$")

#: Attached to every hand-authored resolver binding RULE 6 sees. The assay produces none, so
#: any binding here came from an edited handoff.
_VOCAB_DEPLOYMENT_WARNING = (
    "a declared binding whose backend does not load makes `run_resolve` raise `FatalError` "
    "(`ekg/orchestrate/drivers.py`:1036-1045), and whether it loads is decided by "
    "`$EKG_VOCAB_DIR` on the host that runs resolve — not by anything in this profile or the "
    "corpus it was measured on. That is why the assay declares no bindings at all."
)


class Stage3Error(RuntimeError):
    """A conflict Stage 3 is not permitted to resolve on its own."""


# ------------------------------------------------------------------------------ join

def _accepted(leaves: Mapping, leaf_id: str) -> list[dict]:
    return [e for e in leaves.get(leaf_id, {}).get("entries", []) if e.get("accepted")]


def _by_group(leaves: Mapping, leaf_id: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for e in _accepted(leaves, leaf_id):
        out.setdefault(str(e.get("group", "")), []).append(e)
    return out


def _ruling(rulings: Mapping, qid: str) -> dict | None:
    r = rulings.get(qid)
    return r if isinstance(r, Mapping) else None


def join(measurables: Mapping, rulings_art: Mapping) -> dict:
    """Assemble the profile content and a per-leaf provenance record. No decisions here."""
    content = measurables["content"]
    leaves = content.get("leaves", {})
    rulings = rulings_art["content"]["rulings"]
    prov: dict[str, dict] = {}

    def note(path: str, *, source: str, leaf_id: str | None = None,
             ruling: Mapping | None = None, extra: Mapping | None = None) -> None:
        blob = leaves.get(leaf_id or "", {})
        rec: dict[str, Any] = {"source": source}
        if leaf_id:
            rec.update({"outcome": blob.get("outcome", "not_attempted"),
                        "verifier": blob.get("verifier", ""),
                        "n_tested": blob.get("n_tested", 0),
                        "n_accepted": blob.get("n_accepted", 0)})
        if ruling:
            rec.update({"declined": ruling["declined"],
                        "rationale": ruling["rationale"],
                        "ruling_source": ruling["source"]})
        if extra:
            rec.update(extra)
        prov[path] = rec

    # -- entity types and note types ---------------------------------------------------
    ents = _accepted(leaves, "entity_types")
    entity_types = [str(e["value"]) for e in ents]
    note(  # noqa: E501
        "entity_types", source="measured", leaf_id="entity_types",
        extra={"per_item": {str(e["value"]): {"m": e.get("m"), "M": e.get("M"),
                                              "stability": e.get("stability"),
                                              "n_attested": e.get("n_attested"),
                                              "n_docs": e.get("n_docs"),
                                              "n_held_out_docs": e.get("n_held_out_docs")}
                            for e in ents}})
    note_types = [str(e["value"]) for e in _accepted(leaves, "note_types")]
    note("note_types", source="measured", leaf_id="note_types")

    # -- genres -------------------------------------------------------------------------
    cues = _by_group(leaves, "genres[].cues")
    toks = _by_group(leaves, "genres[].filename_tokens")
    fmts = _by_group(leaves, "genres[].formats")
    genres = []
    for name in content.get("genres", []):
        auth = _ruling(rulings, f"authority:{name}")
        genres.append({
            "name": name,
            "cues": [str(e["value"]) for e in cues.get(name, [])],
            "filename_tokens": [str(e["value"]) for e in toks.get(name, [])],
            "formats": list((fmts.get(name) or [{}])[0].get("value") or []),
            "authority": (auth["value"] if auth else "low"),
        })
        note(f"genres[{name}].cues", source="measured", leaf_id="genres[].cues")
        note(f"genres[{name}].filename_tokens", source="measured",
             leaf_id="genres[].filename_tokens")
        note(f"genres[{name}].formats", source="measured", leaf_id="genres[].formats")
        note(f"genres[{name}].authority",
             source=(auth["source"] if auth else "engine_default"), ruling=auth)

    # -- date rules ---------------------------------------------------------------------
    # Closed value sets come from the engine, as in the Stage 2 briefs. `DatePattern` fields
    # are enums: `role` is a `DateRole`, `precision` a `DatePrecision`, and `confidence` an
    # `Ordinal` (low/medium/high, not a probability). A value outside the set is dropped to the
    # engine default and the drop is recorded; otherwise Stage 4 would refuse the profile.
    from ..ports.profile import engine_vocabularies

    vocab = engine_vocabularies()

    def enum_or_drop(raw, kind: str, *, where: str, dropped: list) -> str | None:
        if raw is None or raw == "":
            return None
        val = str(raw).strip().lower()
        if val in set(vocab[kind]):
            return val
        dropped.append({"field": kind, "at": where, "proposed": raw,
                        "why": f"not one of the engine's {kind} values "
                               f"({', '.join(vocab[kind])}); the engine default applies"})
        return None

    def role_or_drop(entry: Mapping, regex: str, *, leaf_id: str, where: str,
                     dropped: list) -> bool:
        """Is this pattern's `role` claim anchored? See `checks.role_anchor`.

        A second gate on the same field: `enum_or_drop` asks whether the role name is one the
        engine has; this asks whether the pattern produced any evidence for it. A bare
        `\\d{4}-\\d{2}-\\d{2}` cannot tell an `event_date` from an `updated_at`.

        Recomputed from the regex rather than read from the entry; it is a pure function of the
        regex, so the two cannot disagree.
        """
        anch = CK.role_anchor(regex)
        entailed = CK.surface_entailed_roles(leaf_id, vocab["date_role"])
        if anch["anchored"] or str(entry.get("role") or "").strip().lower() in entailed:
            return True
        dropped.append({
            "field": "date_role", "at": where, "proposed": entry.get("role"),
            "why": (f"the role is not anchored in the pattern: {anch['why']}. A role is a claim "
                    f"about which date this is, and only literal text in the match can carry "
                    f"that claim — so the engine's `unknown` default applies, which "
                    f"`profile.py`:106-111 makes safe (a role outside `role_priority` cannot "
                    f"win valid time). The PATTERN is kept: it finds real dates."),
            "anchor_tokens": anch["anchor_tokens"],
        })
        return False

    def patterns(leaf_id: str) -> list[dict]:
        out = []
        for e in _accepted(leaves, leaf_id):
            spec = {"regex": str(e["value"])}
            dropped: list[dict] = []
            where = f"{leaf_id}[{spec['regex'][:32]}]"
            # Only asked when a role was claimed; a pattern with no role has nothing to support.
            anchored = (role_or_drop(e, spec["regex"], leaf_id=leaf_id, where=where,
                                     dropped=dropped)
                        if e.get("role") not in (None, "") else None)
            for key, kind, src in (("role", "date_role", e.get("role") if anchored else None),
                                   ("precision", "date_precision",
                                    e.get("precision_declared")),
                                   ("confidence", "ordinal", e.get("confidence"))):
                val = enum_or_drop(src, kind, where=where, dropped=dropped)
                if val is not None:
                    spec[key] = val
            out.append(spec)
            note(where, source="measured", leaf_id=leaf_id,
                 extra={"n_valid": e.get("n_valid"), "n_matches": e.get("n_matches"),
                        "match_precision": e.get("precision"),
                        "role_anchored": anchored,
                        **({"dropped_fields": dropped} if dropped else {})})
        return out

    def venues() -> list[dict]:
        # Same enum handling as `patterns`. `start` is not re-checked: Stage 1 only accepts a
        # venue with a parseable ISO `start` (`VenueEntry.start` is required).
        out = []
        for e in _accepted(leaves, "date_rules.venues"):
            row = {"value": str(e["value"]), "aliases": list(e.get("aliases") or ()),
                   "start": e.get("start"), "end": e.get("end")}
            dropped: list[dict] = []
            where = f"date_rules.venues[{row['value'][:32]}]"
            for key, kind in (("role", "date_role"), ("precision", "date_precision")):
                val = enum_or_drop(e.get(key), kind, where=where, dropped=dropped)
                if val is not None:
                    row[key] = val
            out.append(row)
            if dropped:
                note(where, source="measured", leaf_id="date_rules.venues",
                     extra={"dropped_fields": dropped})
        return out

    rp = _ruling(rulings, "role_priority")
    sp = _ruling(rulings, "source_priority")
    scan = _accepted(leaves, "date_rules.content_scan_chars")
    date_rules: dict[str, Any] = {
        "path_patterns": patterns("date_rules.path_patterns"),
        "filename_patterns": patterns("date_rules.filename_patterns"),
        "content_patterns": patterns("date_rules.content_patterns"),
        "venues": venues(),
    }
    if rp and not rp["declined"]:
        date_rules["role_priority"] = list(rp["value"])
    if sp and not sp["declined"] and sp["value"]:
        date_rules["source_priority"] = dict(sp["value"])
    if scan:
        date_rules["content_scan_chars"] = int(scan[0]["value"])
    note("date_rules.role_priority", source=(rp["source"] if rp else "engine_default"),
         ruling=rp)
    note("date_rules.source_priority", source=(sp["source"] if sp else "engine_default"),
         ruling=sp)
    note("date_rules.content_scan_chars", source="measured",
         leaf_id="date_rules.content_scan_chars",
         extra=leaves.get("date_rules.content_scan_chars", {}).get("measurement", {}))
    note("date_rules.venues", source="measured", leaf_id="date_rules.venues")

    # -- resolvers: none --------------------------------------------------------------------
    # The assay does not bind entity types to controlled vocabularies; this leaf is out of
    # scope, not measured empty. `resolver_for()` returns a writable `alias/alias` binding for
    # every unlisted type (`core/profile.py`). See "Resolvers are not a leaf" in `leaves.py`;
    # `measurables.json`'s `vocabulary_advice` carries the corpus-answerable part.
    resolvers: list[dict] = []
    note("resolvers", source="engine_default", extra={
        "out_of_scope": True,
        "engine_default_applied": "alias/alias per type, via resolver_for()",
        "why": ("which vocabulary applies depends on $EKG_VOCAB_DIR on the host that runs "
                "resolve, and a declared binding whose backend does not load makes run_resolve "
                "RAISE (orchestrate/drivers.py:1036-1045) — so the assay leaves it to the "
                "deployment rather than guessing"),
        "where_the_evidence_is": "measurables.json -> content.vocabulary_advice",
    })

    # -- guard pairs --------------------------------------------------------------------
    gp = _ruling(rulings, "guard_token_pairs")
    pairs = [list(p) for p in (gp["value"] if gp and gp["value"] else [])]
    note("guard_token_pairs", source=(gp["source"] if gp else "engine_default"), ruling=gp,
         leaf_id="guard_token_pairs[]candidates")

    profile = {
        "name": None,                      # set by `name_profile`
        "entity_types": entity_types,
        "note_types": note_types,
        "genres": genres,
        "date_rules": date_rules,
        "resolvers": resolvers,
        "guard_token_pairs": pairs,
    }
    return {"profile": profile, "provenance": prov}


# ------------------------------------------------------------------------------ reconcile

def _merge_families(pairs: Sequence[Sequence[str]]) -> tuple[list[set], dict[str, set]]:
    """Group `<keep>|<drop>` pairs into families. Returns (families of 2+, name -> keeps claimed).

    Union-find rather than applying pairs in sequence: `a|b` and `b|c` describe one class, and
    sequential application would either lose `c` or depend on pair order. Components are
    computed first and applied once.

    `keeps` records, for every name in a family, which names were written on the keep side of a
    pair that touched it. One name means the family agrees on its survivor; two means the
    operator asked for two, which the caller refuses. This function decides nothing.
    """
    parent: dict[str, str] = {}

    def root(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = x = parent[parent[x]]
        return x

    keeps: dict[str, set] = {}
    for keep, drop in pairs:
        rk, rd = root(keep), root(drop)
        if rk != rd:
            parent[rd] = rk
        keeps.setdefault(keep, set()).add(keep)
        keeps.setdefault(drop, set()).add(keep)
    fams: dict[str, set] = {}
    for member in parent:
        fams.setdefault(root(member), set()).add(member)
    return [f for f in sorted(fams.values(), key=lambda s: sorted(s)) if len(f) > 1], keeps


def reconcile(profile: dict, *, measurables: Mapping, rulings_art: Mapping,
              provenance: dict) -> dict:
    """The reconciliation rules. Returns actions taken, refusals raised, and empties recorded.

    Order: RULE 9, then RULE 7, then RULE 1, then RULE 10, then RULES 2-6. There is no RULE 8.
      * RULE 9 admits a cue the verifier parked for review. It runs first because its answer
        is keyed by a pre-merge genre name, the name the Stage 2 brief showed.
      * RULE 7 applies every merge the operator ruled (genres, entity types, note types). It
        runs before RULES 1-6 because it decides which names they are keyed by.
      * RULE 10 renames a genre (`genre:<genre>`). It runs after every rule keyed by the names
        the Stage 2 brief showed.
      * RULE 6 corrects or flags a resolver binding the engine would skip. The assay emits no
        bindings, so it fires only on a hand-edited handoff.

    Refusals are returned rather than raised so the caller can report all of them at once.
    """
    content = measurables["content"]
    leaves = content.get("leaves", {})
    rulings = rulings_art["content"]["rulings"]
    actions: list[dict] = []
    refusals: list[dict] = []

    # RULE 9 — a cue the verifier parked for review and the human admitted.
    #
    # Moves a fully measured phrase from the parked set into the genre's `cues`. It cannot mint
    # a cue or admit a rejected one.
    #
    # Runs before RULE 7 because each pair names a genre as the brief showed it (pre-merge).
    # Applied first, the cue lands on the pre-merge genre and RULE 7's union carries it onto the
    # survivor; RULE 7 then replaces `admitted_by_ruling` provenance with `merged_from`.
    #
    # A pair that was not parked is a refusal. `stage2.validate_answer` already rejects one; it
    # is re-checked here because a rulings file can be hand-edited after Stage 2.
    r9 = _ruling(rulings, "admit_reviewable_cues")
    if r9 and not r9.get("declined") and (r9.get("value") or []):
        genres_by_lower = {str(g["name"]).lower(): g for g in profile["genres"]}
        parked = {(str(e.get("group") or "").lower(), str(e["value"]).strip().lower()): e
                  for e in leaves.get("genres[].cues", {}).get("entries", [])
                  if e.get("reviewable") and not e.get("accepted")}
        admitted: dict[str, list[dict]] = {}
        for pair in (r9.get("value") or []):
            toks = [str(t).strip().lower() for t in pair if str(t).strip()]
            row = parked.get(tuple(toks)) if len(toks) == 2 else None
            genre = genres_by_lower.get(toks[0]) if len(toks) == 2 else None
            if row is None or genre is None:
                refusals.append({
                    "rule": "admitted_cue_was_not_offered", "question": "admit_reviewable_cues",
                    "leaf": "genres[].cues", "pair": list(pair),
                    "why": ("a cue can only be admitted from a row THIS RUN parked for review, "
                            "because admitting one is a ruling on that row's measured own/other/"
                            "leak numbers and this pair has none. Either the genre is not one this "
                            "run declared, or the phrase was never parked for it — the ruling was "
                            "answered against a different Stage 1 run, or hand-edited"),
                    "resolve_by": ("re-run Stage 2 against these measurables and copy the pair from "
                                   "`cues_worth_a_look`, or drop it from the answer"),
                })
                continue
            cue = str(row["value"])
            if cue in genre["cues"]:
                continue
            genre["cues"] = sorted({*genre["cues"], cue})
            admitted.setdefault(str(genre["name"]), []).append({
                "cue": cue, "own_docs": row.get("own_docs"),
                "other_docs": row.get("other_docs"), "lift": row.get("lift"), "q": row.get("q"),
                "worst_leak_rate_lcb": row.get("worst_leak_rate_lcb"),
                "leaks_into": {g: v.get("rate")
                               for g, v in sorted((row.get("leak_by_genre") or {}).items())
                               if float(v.get("rate") or 0.0) > 0.0},
                "the_verifier_said": (row.get("verdict") or {}).get("reason", ""),
            })
        for name, rows in sorted(admitted.items()):
            actions.append({
                "rule": "reviewable_cues_admitted_by_ruling", "genre": name,
                "n_admitted": len(rows), "admitted": rows,
                "n_cues_now": len(genres_by_lower[name.lower()]["cues"]),
                "why": ("each of these cleared support and cleared FDR and was held back only by "
                        "the leak scan, which rejects on the WORST other genre; the human ruled "
                        "that those particular confusions are affordable"),
                "what_it_costs": ("a leaked cue also fires in the leaked-into genre's documents, so "
                                  "it spends the margin between this genre and the genres listed in "
                                  "`leaks_into` — and nothing against the rest of the frame. "
                                  "`_confidence` is bounded by that margin"),
            })
            provenance.setdefault(f"genres[{name}].cues", {})["admitted_by_ruling"] = [
                r["cue"] for r in rows]

    # RULE 7 — the human ruled that two names are one class, on any of three leaves.
    #
    # Runs before RULES 1-6 because they are keyed by names: RULE 1 by genre name, RULE 2 by
    # declared entity type, and `synthesize_extract_prompts` names note types by identifier.
    #
    # The survivor is the first name in each pair (`<name to keep>|<name to drop>`; `kind="pairs"`
    # preserves order in `stage2.validate_answer`). Pairs that disagree about a family's survivor
    # are a refusal.
    #
    # What a merge carries differs by leaf:
    #   genres  — the survivor absorbs the others' cues, filename tokens and formats. It does not
    #             recover cues the merged genres condemned in each other: those were rejected
    #             against the split partition, and Stage 1 induces its own genres, so a re-run
    #             would re-induce the split.
    #   types   — the merged-away types' measurements are recorded in the action, not summed
    #             into the survivor's: Stage 1 stores per-instance document counts, not ids, so
    #             a sum could double-count a document attesting both types.
    #
    # A merge that contradicts a ratified `guard_token_pairs` entry (which says the two words
    # never denote the same entity) is a refusal; this is the only place both answers are held.
    guards = {tuple(sorted(str(t).strip().lower() for t in pair))
              for pair in ((_ruling(rulings, "guard_token_pairs") or {}).get("value") or [])
              if len(pair) == 2}
    for leaf_id, what in (("genres", "genre"), ("entity_types", "entity type"),
                          ("note_types", "note type")):
        r = _ruling(rulings, f"merge_types:{leaf_id}")
        if not r or r.get("declined"):
            continue
        by_lower = ({str(g["name"]).lower(): g for g in profile["genres"]} if leaf_id == "genres"
                    else {})
        declared = ({k: str(g["name"]) for k, g in by_lower.items()} if leaf_id == "genres"
                    else {str(t).lower(): str(t) for t in profile[leaf_id]})
        ok_pairs: list[list[str]] = []
        for pair in (r.get("value") or []):
            names = [str(t).strip().lower() for t in pair if str(t).strip()]
            unknown = [n for n in names if n not in declared]
            if len(set(names)) != 2 or unknown:
                refusals.append({
                    "rule": "merge_names_something_the_profile_does_not_declare",
                    "question": f"merge_types:{leaf_id}", "leaf": leaf_id, "pair": list(pair),
                    "unknown": unknown,
                    "why": (f"a merge can only name {what}s this profile declares, and the two "
                            f"names must differ; the ruling was answered against a different "
                            f"Stage 1 run, or hand-edited"),
                    "resolve_by": ("re-run Stage 2 against these measurables, or correct the pair "
                                   "to two of: " + ", ".join(sorted(declared))),
                })
                continue
            if tuple(sorted(names)) in guards:
                refusals.append({
                    "rule": "merge_contradicts_a_ratified_guard_pair",
                    "question": f"merge_types:{leaf_id}", "leaf": leaf_id, "pair": sorted(names),
                    "why": ("`guard_token_pairs` ratified this exact pair as a distinction that "
                            "must NEVER be merged into one entity, and this answer merges it. "
                            "Stage 3 will not decide which of the operator's two answers stands"),
                    "resolve_by": ("drop the pair from one of the two answers — either remove it "
                                   "from `guard_token_pairs` or from this merge list"),
                })
                continue
            ok_pairs.append(names)

        families, keeps = _merge_families(ok_pairs)
        for members in families:
            named = {v for m in members for v in keeps.get(m, ())} & members
            if len(named) != 1:
                refusals.append({
                    "rule": "merged_family_has_two_survivors", "leaf": leaf_id,
                    "names": sorted(declared[m] for m in members),
                    "survivors_named": sorted(declared[n] for n in named),
                    "why": (f"these {len(members)} {what}s were merged into one family by the "
                            f"answer, and the pairs name {len(named)} different names to keep for "
                            f"it. Stage 3 will not pick one: which name a merged class carries is "
                            f"the same judgement the question asked for"),
                    "resolve_by": ("write the SAME name on the left of every pair that touches "
                                   "this family, or drop the pair that does not belong"),
                })
                continue
            keep = declared[next(iter(named))]
            gone = [declared[m] for m in sorted(members) if declared[m] != keep]

            if leaf_id == "genres":
                survivor = by_lower[keep.lower()]
                gone_genres = [by_lower[g.lower()] for g in gone]
                for key in ("cues", "filename_tokens", "formats"):
                    survivor[key] = sorted({*survivor[key],
                                            *(v for g in gone_genres for v in g[key])})
                profile["genres"] = [g for g in profile["genres"] if g not in gone_genres]
                actions.append({
                    "rule": "genres_merged_by_ruling", "survivor": keep, "merged_away": gone,
                    "absorbed": {k: len(survivor[k])
                                 for k in ("cues", "filename_tokens", "formats")},
                    "authority_kept": survivor["authority"],
                    "authority_rulings_discarded": [
                        {"genre": g["name"], "authority": g["authority"],
                         "ruling_source": (_ruling(rulings, f"authority:{g['name']}") or {})
                         .get("source", "")}
                        for g in gone_genres],
                    "why": "the human ruled these name one kind of document; the survivor absorbs "
                           "the others' measured signals so nothing measured is discarded",
                    "not_recovered": ("cues these genres condemned in EACH OTHER stay rejected: "
                                      "they were tested against the split partition. Stage 1 "
                                      "induces its own genres and takes no partition as input, so "
                                      "re-running it would re-induce the split rather than "
                                      "re-measure the merged class"),
                })
                for g in gone:
                    for suffix in ("cues", "filename_tokens", "formats", "authority"):
                        provenance.pop(f"genres[{g}].{suffix}", None)
                for suffix in ("cues", "filename_tokens", "formats"):
                    provenance.setdefault(f"genres[{keep}].{suffix}", {})["merged_from"] = gone
                continue

            profile[leaf_id] = [t for t in profile[leaf_id] if t not in gone]
            per_item = (provenance.get(leaf_id) or {}).get("per_item") or {}
            actions.append({
                "rule": f"{leaf_id}_merged_by_ruling", "survivor": keep, "merged_away": gone,
                "measurements_recorded_not_summed": {g: per_item.get(g, {}) for g in gone},
                "why": ("the human ruled these name one class; the extractor now has one "
                        "identifier for it instead of two that split the same evidence"),
                "not_summed": ("the survivor keeps its OWN measured support. Stage 1 recorded "
                               "per-instance document counts, not document ids, so the counts "
                               "cannot be unioned — two types can be attested in one document, "
                               "and a sum would publish a number nobody measured"),
            })
            for g in gone:
                per_item.pop(g, None)
            provenance.setdefault(leaf_id, {}).setdefault("merged_from", {})[keep] = gone

    # RULE 1 — a genre the human dropped takes its cues, tokens and formats with it.
    # A cue keyed to a genre that no longer exists is unreachable configuration that still
    # hashes into `version`. A drop comes from the `genre:<genre>` question (`drop`), or from a
    # hand-edited `authority:<genre>` ruling.
    kept, dropped_genres = [], []
    for g in profile["genres"]:
        r = _ruling(rulings, f"authority:{g['name']}")
        rg = _ruling(rulings, f"genre:{g['name']}")
        if ((r and str(r["value"]).strip().lower() in ("drop", "none", "reject"))
                or (rg and not rg.get("declined") and str(rg["value"]).strip().lower() == "drop")):
            dropped_genres.append(g)
            continue
        kept.append(g)
    if dropped_genres:
        profile["genres"] = kept
        for g in dropped_genres:
            actions.append({
                "rule": "genre_dropped_sweeps_its_signals", "genre": g["name"],
                "swept": {"cues": len(g["cues"]), "filename_tokens": len(g["filename_tokens"]),
                          "formats": len(g["formats"])},
                "why": "a cue keyed to a removed genre is unreachable and would still hash "
                       "into `version`",
            })
            for suffix in ("cues", "filename_tokens", "formats", "authority"):
                provenance.pop(f"genres[{g['name']}].{suffix}", None)

    # RULE 10 — the human renamed a genre (`genre:<genre>`).
    #
    # Runs after RULES 9, 7 and 1, which are keyed by the names the Stage 2 brief showed, so
    # every name-keyed ruling (cues admitted, merges, `authority:<genre>`) has already landed.
    # The genre keeps its measured name as `measured_as`, which the extractor briefing reads its
    # measurements by; Stage 4 does not emit it. A rename onto a name another genre holds is a
    # refusal (that is a merge), and a rename of a genre merged away is moot and recorded.
    names_now = {str(g["name"]) for g in profile["genres"]}
    for qid, r in sorted(rulings.items()):
        if not qid.startswith("genre:") or r.get("declined"):
            continue
        old, new = qid.split(":", 1)[1], str(r.get("value") or "").strip().lower()
        if new in ("", "drop", old):
            continue
        g = next((x for x in profile["genres"] if str(x["name"]) == old), None)
        if g is None:
            actions.append({"rule": "genre_rename_not_applied", "genre": old, "to": new,
                            "why": "the genre is no longer in the profile (merged away or "
                                   "dropped), so there is nothing to rename"})
            continue
        if new in names_now:
            refusals.append({
                "rule": "genre_renamed_onto_another_genre", "question": qid,
                "leaf": "genres[].name", "genre": old, "to": new,
                "why": (f"`{new}` is already a genre in this profile, so the rename would make two "
                        f"genres one — that is a merge, with its own question"),
                "resolve_by": (f"answer `merge_types:genres` with `{new}|{old}`, or choose a "
                               f"name no genre holds"),
            })
            continue
        g["measured_as"], g["name"] = old, new
        names_now = (names_now - {old}) | {new}
        for suffix in ("cues", "filename_tokens", "formats", "authority"):
            if f"genres[{old}].{suffix}" in provenance:
                provenance[f"genres[{new}].{suffix}"] = provenance.pop(f"genres[{old}].{suffix}")
        provenance.setdefault(f"genres[{new}].name", {}).update(
            {"source": r.get("source", "operator"), "renamed_from": old})
        actions.append({"rule": "genre_renamed_by_ruling", "genre": old, "to": new,
                        "why": "the human ruled the grouped genre's name; its measurements are "
                               "unchanged"})

    # RULE 2 — a resolver binding for a type the profile does not declare.
    # `resolver_for()` (`profile.py`) would otherwise route an undeclared type.
    declared = set(profile["entity_types"])
    orphan_bindings = [r for r in profile["resolvers"] if r["entity_type"] not in declared]
    if orphan_bindings:
        profile["resolvers"] = [r for r in profile["resolvers"]
                                if r["entity_type"] in declared]
        for r in orphan_bindings:
            actions.append({
                "rule": "resolver_binding_dropped", "entity_type": r["entity_type"],
                "why": "the type was cut before this point, and `resolver_for()` would "
                       "otherwise route a type the profile does not declare",
            })
            provenance.pop(f"resolvers[{r['entity_type']}].vocabulary", None)
            provenance.pop(f"resolvers[{r['entity_type']}].strategy", None)

    # RULE 3 — refusal. A verified pattern whose role the human's `role_priority` omits: a role
    # left out cannot win at all (`profile.py`), so the pattern would look active and be dead.
    from ..ports.profile import engine_default_role_priority

    rp = _ruling(rulings, "role_priority")
    if rp and not rp["declined"]:
        active = set(rp["value"])
        priority_source = "the ranking you gave in Stage 2"
    else:
        active = set(engine_default_role_priority())
        priority_source = "the engine's default ranking (you declined the question)"
    for field in ("path_patterns", "filename_patterns", "content_patterns"):
        for spec in profile["date_rules"][field]:
            role = spec.get("role")
            if role and role not in active:
                refusals.append({
                    "rule": "pattern_role_not_in_role_priority",
                    "leaf": f"date_rules.{field}", "regex": spec["regex"], "role": role,
                    "why": (f"role `{role}` is absent from {priority_source}, and "
                            f"`profile.py`:106-111 means an absent role cannot win at all — "
                            f"this pattern would look active and be dead"),
                    "resolve_by": (f"either add `{role}` to `role_priority` in Stage 2, or "
                                   f"re-run Stage 1 with the pattern excluded. Stage 3 will "
                                   f"not drop it for you: dropping a verified pattern is a "
                                   f"decision about what the corpus means"),
                })
    for v in profile["date_rules"]["venues"]:
        if v.get("role") and v["role"] not in active:
            refusals.append({
                "rule": "venue_role_not_in_role_priority", "leaf": "date_rules.venues",
                "venue": v["value"], "role": v["role"],
                "why": f"role `{v['role']}` is absent from {priority_source}",
                "resolve_by": "add the role in Stage 2, or drop the venue there",
            })

    # RULE 4 — a guard pair the engine already handles universally (`profile.py`).
    redundant, clean = [], []
    for pair in profile["guard_token_pairs"]:
        a, z = (list(pair) + ["", ""])[:2]
        base = a.rstrip("+-")
        if a == f"non-{z}" or z == f"non-{a}" or {a, z} == {f"{base}+", f"{base}-"}:
            redundant.append([a, z])
        else:
            clean.append([a, z])
    if redundant:
        profile["guard_token_pairs"] = clean
        actions.append({
            "rule": "redundant_guard_pairs_dropped", "pairs": redundant,
            "why": "`profile.py`:206-213 harmonizes `X+`/`X-` and `non-X`/`X` universally; a "
                   "duplicate adds noise and hash churn without changing behaviour",
        })

    # RULE 5 — an empty leaf is kept, and which kind of empty is recorded: "measured, nothing
    # found" and "not attempted" are different claims.
    empties = {}
    for leaf_id, blob in leaves.items():
        if blob.get("outcome") in ("measured_empty", "not_attempted"):
            empties[leaf_id] = {
                "outcome": blob["outcome"],
                "n_tested": blob.get("n_tested", 0),
                "means": ("we looked and the corpus did not support anything"
                          if blob["outcome"] == "measured_empty"
                          else "this leaf was never probed in this run"),
            }
    # A decline empties a leaf only if the leaf accepted nothing. Declining a question that
    # decides the value (`role_priority`, `authority:<genre>`) falls back to an engine default
    # and is recorded as "skipped". Declining a question that would modify a measurement (the
    # merges, `admit_reviewable_cues`, `guard_token_pairs`) leaves the measurement standing; it
    # is disclosed as an action instead.
    left_standing = []
    for qid, r in sorted(rulings.items()):
        if not r.get("declined"):
            continue
        leaf_id = r["leaf"] + (f"[{r['group']}]" if r.get("group") else "")
        if int((leaves.get(r["leaf"]) or {}).get("n_accepted") or 0) > 0:
            left_standing.append({"question": qid, "leaf": leaf_id,
                                  "n_accepted_and_kept": int(leaves[r["leaf"]]["n_accepted"])})
            continue
        empties[leaf_id] = {
            "outcome": "skipped",
            "means": "a human was asked and declined; the engine default applies",
            "ruling_source": r["source"],
        }
    if empties:
        actions.append({"rule": "empty_leaves_kept_and_labelled",
                        "n_leaves": len(empties),
                        "why": "an empty default is a working configuration, but the KIND of "
                               "empty is a different claim and the manifest must carry it"})
    if left_standing:
        actions.append({
            "rule": "declines_that_left_the_measurement_standing",
            "n_questions": len(left_standing), "questions": left_standing,
            "why": ("these questions asked whether to CHANGE something Stage 1 had already "
                    "measured, and the answer was no. The leaf ships what was measured, so it is "
                    "not recorded as an empty or a skip — no engine default was substituted"),
        })

    # RULE 6 — a resolver binding the engine would skip is not shipped claiming otherwise.
    #
    # `join()` emits no `resolvers`, so on an unedited artefact chain this loop does nothing. It
    # guards hand-edited handoffs, which `stage4.build_profile` passes straight through. A
    # non-alias binding can make `run_resolve` raise `FatalError` if its backend does not load,
    # which depends on `$EKG_VOCAB_DIR` on the resolve host; every action says so.
    #
    # `resolve/loader.py` skips a binding when `b.strategy == "alias"` or the vocabulary is not
    # in the registry. `alias` is the reserved name for the writable default, never a registry
    # key (`profile.py`).
    #
    # Two sub-rules:
    #   (a) vocabulary == `alias` -> strategy must be `alias`. Registry-independent, and changes
    #       no behaviour: the file then says what the engine already does.
    #   (b) vocabulary is a registry name -> take the registry's strategy, because
    #       `load_vocabulary` uses `config.strategy` and never the binding's.
    # An unknown name is not coerced (the registry may be unreadable, or a deployment may pass
    # its own `config_path`); the mismatch is recorded and the answer stands.
    from ..ports.profile import ALIAS_VOCABULARY, engine_vocabulary_registry

    registry = engine_vocabulary_registry()
    reg_strategy = {str(k).lower(): str(v)
                    for k, v in (registry.get("strategies") or {}).items()}
    for r in profile.get("resolvers", []):
        vname = str(r.get("vocabulary") or "").strip().lower()
        strategy = str(r.get("strategy") or "").strip().lower()
        pkey = f"resolvers[{r['entity_type']}].strategy"
        if pkey not in provenance:
            # No measurement produced this binding; no probe produces bindings.
            actions.append({
                "rule": "resolver_binding_is_hand_authored", "changed": False,
                "entity_type": r["entity_type"], "vocabulary": vname or "(unset)",
                "strategy": strategy or "(unset)",
                "why": "the assay emits no `resolvers`, so this binding entered through a "
                       "hand-edited handoff and carries no measurement or ruling behind it.",
                "warning": _VOCAB_DEPLOYMENT_WARNING,
            })
        if vname in ("", ALIAS_VOCABULARY):
            if strategy and strategy != ALIAS_VOCABULARY:
                r["strategy"] = ALIAS_VOCABULARY
                actions.append({
                    "rule": "resolver_strategy_coerced_to_alias",
                    "entity_type": r["entity_type"], "vocabulary": vname or "(unset)",
                    "was": strategy, "now": ALIAS_VOCABULARY,
                    "why": "`alias` is the reserved name for the writable default, never a "
                           "registry key, so `configs.get('alias')` at `resolve/loader.py`:113 "
                           "is always None and this binding was already being skipped. The "
                           "file now says what the engine does.",
                    "registry_independent": True,
                })
                if pkey in provenance:
                    provenance[pkey].update({"coerced_to_alias_from": strategy,
                                             "coerced_by": "reconcile RULE 6"})
        elif vname in reg_strategy:
            if strategy != reg_strategy[vname]:
                r["strategy"] = reg_strategy[vname]
                actions.append({
                    "rule": "resolver_strategy_taken_from_registry",
                    "entity_type": r["entity_type"], "vocabulary": vname,
                    "was": strategy, "now": reg_strategy[vname],
                    "why": "`load_vocabulary` builds the backend from the REGISTRY's strategy "
                           "for this vocabulary, not from the binding's, so the declared value "
                           "was decorative and disagreed with what would run.",
                    "registry": registry.get("path", ""),
                })
                if pkey in provenance:
                    provenance[pkey].update({"strategy_from_registry": reg_strategy[vname],
                                             "measured_strategy_overridden": strategy,
                                             "coerced_by": "reconcile RULE 6"})
        elif registry.get("readable"):
            actions.append({
                "rule": "resolver_vocabulary_absent_from_registry", "changed": False,
                "entity_type": r["entity_type"], "vocabulary": vname,
                "strategy": strategy, "registry": registry.get("path", ""),
                "available": list(registry.get("names") or []),
                "why": "this checkout's registry has no such vocabulary, so at run time "
                       "`configs.get()` returns None and the binding is skipped — but a "
                       "deployment may pass its own `config_path`, so the answer is kept as "
                       "given and only flagged.",
            })
            if pkey in provenance:
                provenance[pkey]["vocabulary_absent_from_registry"] = True
        else:
            if pkey in provenance:
                provenance[pkey]["registry_not_read"] = str(registry.get("reason") or "")

        # After coercion: a binding that is still not `alias` can stop resolve.
        if str(r.get("strategy") or "").strip().lower() not in ("", ALIAS_VOCABULARY):
            actions.append({
                "rule": "resolver_binding_can_halt_resolve", "changed": False,
                "entity_type": r["entity_type"], "vocabulary": vname,
                "strategy": str(r.get("strategy")),
                "why": _VOCAB_DEPLOYMENT_WARNING,
                "mitigation": "pass `--allow-missing-vocab` to `run_resolve` to downgrade the "
                              "FatalError to a warning, or drop the binding and let "
                              "`resolver_for()` return the writable `alias/alias` default.",
            })
            if pkey in provenance:
                provenance[pkey]["can_halt_resolve"] = True

    return {"actions": actions, "refusals": refusals, "empties": empties,
            "vocabulary_registry": {"path": registry.get("path", ""),
                                    "readable": bool(registry.get("readable")),
                                    "names": list(registry.get("names") or []),
                                    "reason": str(registry.get("reason") or "")}}


# ------------------------------------------------------------------------------ name

def name_profile(llm, profile: Mapping, *, taken: Sequence[str],
                 override: str | None = None, log=None) -> dict:
    """Name the profile with one call; a collision is a refusal rather than a rename.

    The call sees only the assembled vocabulary, never the corpus, the acquisition script or
    directory names (a name read off the folder layout would be contamination). The payload is
    built from profile content alone.
    """
    if override:
        slug = override.strip().lower()
        if not _SLUG.match(slug):
            raise Stage3Error(
                f"--name {override!r} is not a usable profile name. Needs lower-case "
                f"snake_case, starting with a letter, at most 32 characters.")
        if slug in set(taken):
            raise Stage3Error(_collision_message(slug, taken))
        return {"value": slug, "source": "human_authored", "uncertain": False,
                "reason": "supplied by the operator with --name",
                "collision_checked_against": list(taken)}

    payload = "\n".join([
        "classes of thing recognised:",
        *(f"  - {t}" for t in profile["entity_types"]),
        "",
        "kinds of document distinguished:",
        *(f"  - {g['name']} (trust: {g['authority']})" for g in profile["genres"]),
        "",
        "kinds of statement recorded:",
        *([f"  - {t}" for t in profile["note_types"]] or ["  (none)"]),
    ])
    from .stage1 import ask

    items, meta, res = ask(llm, PR.NAME, payload=payload, exposure="none")
    if log is not None:
        log.record("NAME", res, ok=not meta.get("error"), error=meta.get("error"),
                   dropped=len(meta.get("dropped", [])))
    if not items:
        raise Stage3Error(
            "the naming call produced nothing usable "
            f"({meta.get('error') or 'no items returned'}). Re-run with --name <slug>; it is "
            "recorded as `human_authored`. A name is never auto-generated from the corpus "
            "path — that is the contamination §3.4 exists to prevent.")
    item = items[0]
    slug = str(item.get("value", "")).strip().lower().replace(" ", "_").replace("-", "_")
    if not _SLUG.match(slug):
        raise Stage3Error(
            f"the model proposed {item.get('value')!r}, which is not a usable profile name "
            f"(needs lower-case snake_case, <=32 chars). Re-run with --name <slug>.")
    if slug in set(taken):
        raise Stage3Error(_collision_message(slug, taken))
    return {"value": slug, "source": "synthesized", "uncertain": bool(item.get("uncertain")),
            "reason": str(item.get("reason", "")),
            "collision_checked_against": list(taken),
            "prompt_id": PR.NAME.id}


def _collision_message(slug: str, taken: Sequence[str]) -> str:
    return (
        f"the name {slug!r} is already registered ({', '.join(taken)}).\n"
        f"This is a REFUSAL, not a rename. `register_profile` does "
        f"`_REGISTRY[profile.name] = profile` with no collision guard, so importing this "
        f"profile would silently REPLACE the existing {slug!r} for everything downstream in "
        f"the same process — a corpus-derived profile quietly becoming the seed profile.\n"
        f"Re-run with --name <a different slug>.")


# --------------------------------------------------------------- extraction prompts

#: A snake_case identifier anywhere in a generated prompt. Each must be a name the corpus
#: verified: `note_to_node` (`ekg/extract/base.py`) keeps `raw.note_type` only on an exact
#: match against `profile.note_types`, so an undeclared identifier yields a discarded label.
_IDENT = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")

#: Phrases that mean the generated prompt restates the output contract `_EXTRACT_SYSTEM` owns
#: ("a genre prompt may add its own CONVENTION on top, never restate these"). A second wording
#: of the contract is a conflict the extractor must resolve at run time.
_FORBIDDEN = (
    "entity_refs", "json", "allowed entity types", "allowed date roles", "```",
    "one of the allowed", "keywords (list)",
)

#: Length. Only the floor refuses: a prompt shorter than `_generic.md` adds nothing over the
#: fallback. There is no refusing ceiling, since refusal drops the whole
#: briefing; length past the budget is reported (`length_report`, `chars` and `runs_long` per
#: genre). Budget and target come from the ask (`prompts.py`) and move with its sentence budget.
MIN_PROMPT_CHARS = 400
BUDGET_PROMPT_CHARS = PR.EXTRACT_PROMPT_BUDGET_CHARS
HOUSE_STYLE_CHARS = PR.EXTRACT_PROMPT_TARGET_CHARS

#: The one sentence in a generated prompt that is fixed rather than model-written. It is the
#: only place `note_types` reaches the extractor.
_NOTE_TYPE_LEAD = "Label each note with one of these note types, copied exactly: "
_NOTE_TYPE_TAIL = ("If none of them fits, leave the label off; the genre name is recorded "
                   "instead.")


def _flat(text: Any) -> str:
    """One field, as one paragraph. Newlines and runs of spaces collapse to single spaces."""
    return " ".join(str(text or "").split())


#: The prompt asks for "one line saying WHEN to use it", so models answer "Use when ...", and
#: the joiner already supplies "when". The echoed lead-in is stripped before the join; a
#: clause that does not open with one is left as written.
_WHEN_LEAD = re.compile(
    r"^(?:use\s+(?:this\s+|it\s+)?(?:when|where|for|if)|apply\s+(?:when|where|if)|"
    r"choose\s+(?:this\s+)?(?:when|if)|when|if)\b[\s,:;-]*", re.IGNORECASE)


def _when_clause(text: Any) -> str:
    """One note type's `when` line, as the tail of "`<note_type>` when ...".

    Drops the echoed lead-in and the terminal punctuation, and lower-cases a leading capital
    that only existed because the model was writing a standalone sentence. An identifier or an
    acronym keeps its case: `SKU` and `payment_terms_rule` are names, not sentence openings.
    """
    s = _WHEN_LEAD.sub("", _flat(text)).rstrip(".;, ")
    head = s.split(" ", 1)[0] if s else ""
    if head and head[:1].isupper() and head == head.capitalize() and "_" not in head:
        s = s[:1].lower() + s[1:]
    return s


def genre_briefing_payload(genre: Mapping, *, measurables: Mapping,
                           entity_types: Sequence[str],
                           note_types: Sequence[str]) -> str:
    """What the EXTRACT_PROMPT call is shown for one genre. Artefact-derived, corpus-blind.

    Stage 3 opens no document; the payload is what Stage 1 verified and Stage 2 ratified. The
    cue list is literal corpus phrases verified to concentrate in this genre.

    The call is logged at `exposure="aggregate"`, not `none`, because verbatim corpus phrases
    are in the payload (see `accept.py`'s exposure ladder).
    """
    name = str(genre["name"])
    # A renamed genre (RULE 10) is measured under its Stage 1 name.
    measured = str(genre.get("measured_as") or name)
    cluster = next((c for c in measurables["content"].get("grouping", {}).get("clusters", [])
                    if c.get("genre") == measured), {})
    rates = {}
    for e in _accepted(measurables["content"].get("leaves", {}), "genres[].cues"):
        if str(e.get("group")) == measured:
            rates[str(e["value"])] = (e.get("own_rate"), e.get("other_rate"))

    lines = [f"kind of document: {name}"]
    surface = str(cluster.get("label_surface") or "").strip()
    if surface:
        lines.append(f'people who file these call it: "{surface}"')
    others = [v for v in cluster.get("variants", []) if v != surface]
    if others:
        lines.append("  also called: " + ", ".join(f'"{v}"' for v in others))
    if cluster.get("n_docs"):
        lines.append(f"documents of this kind in the sample: {cluster['n_docs']}")
    if genre.get("formats"):
        lines.append("file formats they arrive in: " + ", ".join(genre["formats"]))
    lines.append(f"trust a reviewer assigned this kind of document: {genre['authority']}")

    cues = list(genre.get("cues") or [])
    if cues:
        lines += ["", "phrases verified to appear in this kind of document, with the share of",
                  "documents of this kind containing the phrase and the share of all OTHER",
                  "documents containing it:"]
        for cue in cues:
            own, other = rates.get(cue, (None, None))
            if own is None:
                lines.append(f'  - "{cue}"')
            else:
                lines.append(f'  - "{cue}"  {own:.0%} of this kind, {other:.0%} of the rest')
    else:
        lines += ["", "no phrase cleared verification for this kind of document, so what it is "
                  "has to be read from its name alone."]

    lines += ["", "classes of thing the reader is asked to tag:",
              "  " + ", ".join(entity_types)]
    lines += ["", "kinds of statement the reader may label a note with — copy one of these",
              "identifiers exactly, or none:",
              "  " + (", ".join(note_types) or "(none declared)")]
    return "\n".join(lines)


def assemble_extract_prompt(genre_name: str, fields: Mapping, *,
                            kept_note_types: Sequence[Mapping]) -> str:
    """The model's genre-specific fields plus our one paragraph, as the file's text.

    The fixed part is only the note-type sentence, because `_EXTRACT_SYSTEM` already states
    the rest of the output contract (numbers in the sentence, verbatim entity surfaces,
    citing the locus). Everything else is specific to this kind of document.
    """
    import textwrap

    paras = [_flat(fields.get("value"))]
    body = " ".join(x for x in (_flat(fields.get("note_rule")), _flat(fields.get("tag"))) if x)
    if body:
        paras.append(body)
    if kept_note_types:
        clauses = "; ".join(
            f"`{nt['note_type']}` when {_when_clause(nt.get('when'))}"
            for nt in kept_note_types)
        paras.append(f"{_NOTE_TYPE_LEAD}{clauses}. {_NOTE_TYPE_TAIL}")
    conv = _flat(fields.get("convention"))
    if conv:
        paras.append(f"Convention for this genre: {conv}")
    # Wrapped at 78 like the engine's own prompt files, for human review.
    return "\n\n".join(textwrap.fill(p, width=78) for p in paras) + "\n"


def check_extract_prompt(text: str, *, vocabulary: Sequence[str],
                         n_note_types: int) -> list[str]:
    """Every way a generated prompt can be wrong that a machine can see. Returns problems.

    Three problems make a prompt harmful rather than weak: an identifier the profile does not
    declare (the label is replaced by the genre name), a restated output contract (conflicting
    instructions), and a text shorter than the engine's fallback. Naming no note type is not
    one: the extractor lists the profile's note types in every call (`llm_extractor.py`).

    Excess length is reported by `length_report`, not refused here.
    """
    problems: list[str] = []
    allowed = set(vocabulary)
    unknown = sorted({m for m in _IDENT.findall(text) if m not in allowed})
    if unknown:
        problems.append(
            f"names identifier(s) the profile does not declare: {unknown}. "
            f"`extract/base.py` relabels a `note_type` that is not in `note_types` as the genre "
            f"name, so an invented identifier instructs the extractor to produce a label that "
            f"is lost")
    low = text.lower()
    hits = [p for p in _FORBIDDEN if p in low]
    if hits:
        problems.append(
            f"restates the output contract `_EXTRACT_SYSTEM` already sets ({hits}). That "
            f"system prompt's own comment says a genre prompt 'may add its own CONVENTION on "
            f"top, never restate these'")
    if len(text) < MIN_PROMPT_CHARS:
        problems.append(
            f"is {len(text)} characters, under the {MIN_PROMPT_CHARS} floor: `_generic.md` is "
            f"430, so a prompt this short adds nothing the engine's own fallback does not "
            f"already carry, and writing it into the profile would claim a measurement that is "
            f"not there")
    return problems


def length_report(text: str) -> str | None:
    """A note when the prompt exceeds the ask's character budget; `None` when it fits.

    Reported, never refused: the thresholds are `prompts.py`'s
    `EXTRACT_PROMPT_{TARGET,BUDGET}_CHARS`, and an overlong briefing is still better than the
    generic fallback.
    """
    n = len(text)
    if n <= BUDGET_PROMPT_CHARS:
        return None
    return (f"is {n} characters, past the {BUDGET_PROMPT_CHARS} the ask budgets and "
            f"{n / HOUSE_STYLE_CHARS:.1f}x the ~{HOUSE_STYLE_CHARS} the engine's own genre "
            f"prompts run to. KEPT: it is in the profile, and the extractor pays for it once "
            f"per document of this kind. Shorten it by hand if it repeats itself")


#: Schema-shaped tokens the engine's layering guards refuse (over genre cues, declared type
#: names and hand-written extract prompts, in `tests/test_classify.py`,
#: `tests/test_profile_vocab.py` and `tests/test_temporal.py`), applied here to generated
#: prompts. A prompt should be the language of a human author of the genre, not a serializer
#: key or a vendor field label.
#:
#: The list is the intersection of the three guards' lists: `<`/`>` appear in prose about
#: ranges, `_id`/`id_` occur inside ratified identifiers, and `_date`/`date_` would flag a
#: note type such as `invoice_date`.
_SCHEMA_SHAPED = ("**", "_module", "struct", "{", "}", "://")


def schema_shaped_report(text: str) -> str | None:
    """Schema-shaped tokens in a generated prompt, as a report and never a refusal.

    Like `length_report`: refusing would drop the genre to the generic fallback over one token.

    Known false positive: `struct` matches "structure", which is ordinary English, so a
    `struct` hit means look, not a confirmed schema leak.
    """
    low = text.lower()
    hits = [t for t in _SCHEMA_SHAPED if t in low]
    if not hits:
        return None
    return (f"contains schema-shaped token(s) {hits}. The engine's layering guards refuse these "
            f"in a cue, a type name and a hand-written extract prompt: a genre prompt should be "
            f"language an author of this kind of document writes, not a field label from one "
            f"rendering of it. KEPT: it is in the profile. Note `struct` also matches "
            f"'structure', which is ordinary English — read the text before rewording it")


def generic_extract_prompt(profile: Mapping) -> str:
    """The profile's own fallback briefing. Computed: no model call, no genre knowledge.

    The in-profile counterpart of the engine's `prompts/extract/_generic.md` (read by
    `load_prompt` for any genre with no file). Unlike that static file, it names this
    profile's note types, so a refused or later-added genre still gets them.

    `extract_prompt_generic` is a computed field, not a leaf (see `leaves.py`); it changes only
    when the ratified `note_types` change.
    """
    import textwrap

    note_types = list(profile.get("note_types") or [])
    paras = [
        "This document's kind was not one this profile has a briefing for. Read it and write "
        "down the discrete factual assertions it makes.",
        "Write one note per distinct assertion, stating the fact in full. Where the document "
        "asserts nothing — a cover page, a form with no answers, a list of file names — return "
        "no notes rather than describing the document.",
    ]
    if note_types:
        paras.append(
            _NOTE_TYPE_LEAD + ", ".join(f"`{t}`" for t in note_types) + ". " + _NOTE_TYPE_TAIL)
    return "\n\n".join(textwrap.fill(p, width=78) for p in paras) + "\n"


def synthesize_extract_prompts(llm, profile: MutableMapping, *, measurables: Mapping,
                               log=None, progress=None, workers: int = 1) -> dict:
    """One call per genre, checked, written into the profile. Returns the report.

    Prompts live in the profile (`genres[].extract_prompt`, plus `extract_prompt_generic`)
    rather than sibling `.md` files, so `version` covers them and one file is handed over. The
    engine reads them in the order given below (`extract/registry.py`).

    Fallback order: the genre's own prompt, the profile's generic prompt, then the engine's
    `prompts/extract/`. A genre whose prompt fails its checks gets no field, the reason is
    recorded per genre, and Stage 3 continues.

    `workers`: genres are independent, so this uses Stage 1's fan-out (build payloads on the
    main thread, call, fold in submission order); `--workers N` changes only wall-clock time.
    Default 1, serial.
    """
    from .stage1 import ask

    entity_types = list(profile.get("entity_types") or [])
    note_types = list(profile.get("note_types") or [])
    # An identifier in the text may be an entity type, a note type or a genre name. All three
    # are names this run verified or the human ratified; nothing else is.
    vocabulary = [*entity_types, *note_types, *(g["name"] for g in profile.get("genres") or [])]

    # -- phase 1: every payload built here, on this thread. A thunk holds a model call and a
    # parse and nothing else (`workers.py`, property 1).
    genres = list(profile.get("genres") or [])
    names = [str(g["name"]) for g in genres]
    thunks = [
        (lambda p=genre_briefing_payload(g, measurables=measurables, entity_types=entity_types,
                                         note_types=note_types), n=n:
         ask(llm, PR.EXTRACT_PROMPT, payload=p, label=n, exposure="aggregate"))
        for g, n in zip(genres, names)
    ]

    # -- phase 2: call. Results come back in submission order, so the fold below is the order
    # the genres are declared in whatever N is.
    answers = fan_out(thunks, workers=workers, breaker=Breaker(), progress=progress,
                      label="genre prompt(s)", every=1)

    # -- phase 3: fold, in declaration order
    by_genre: dict[str, dict] = {}
    for i, (genre, name, answer) in enumerate(zip(genres, names, answers), start=1):
        items, meta, res = answer
        if log is not None:
            log.record("EXTRACT_PROMPT", res, ok=not meta.get("error"), error=meta.get("error"),
                       dropped=len(meta.get("dropped", [])))
        if not items:
            by_genre[name] = {"written": False, "why": [
                f"the call produced nothing usable ({meta.get('error') or 'no items returned'})"
            ]}
            if progress:
                progress(f"[{i}/{len(genres)}] {name}: no usable answer")
            continue
        fields = items[0]

        # Filter the note-type selection before assembly, so one invented identifier costs its
        # own line and not the whole prompt.
        raw = fields.get("note_types")
        raw = raw if isinstance(raw, list) else []
        declared, seen, kept, rejected = set(note_types), set(), [], []
        for nt in raw:
            if not isinstance(nt, Mapping):
                rejected.append({"note_type": str(nt), "why": "not an object"})
                continue
            ident = _flat(nt.get("note_type")).strip("`")
            if ident not in declared:
                rejected.append({"note_type": ident,
                                 "why": "not one of the profile's declared note types"})
            elif ident in seen:
                rejected.append({"note_type": ident, "why": "named twice"})
            elif not _flat(nt.get("when")):
                rejected.append({"note_type": ident, "why": "no `when` line"})
            else:
                seen.add(ident)
                kept.append({"note_type": ident, "when": _flat(nt.get("when"))})

        text = assemble_extract_prompt(name, fields, kept_note_types=kept)
        problems = check_extract_prompt(text, vocabulary=vocabulary, n_note_types=len(kept))
        long_note = length_report(text)
        schema_note = schema_shaped_report(text)
        row = {
            "written": not problems, "note_types": [nt["note_type"] for nt in kept],
            "note_types_rejected": rejected, "chars": len(text),
            "runs_long": bool(long_note), "length_note": long_note,
            "schema_shaped": bool(schema_note), "schema_note": schema_note,
            "uncertain": bool(fields.get("uncertain")),
            "reason": _flat(fields.get("reason"))[:300],
            "has_convention": bool(_flat(fields.get("convention"))),
            "prompt_id": PR.EXTRACT_PROMPT.id, "exposure": "aggregate",
        }
        if problems:
            row["why"] = problems
            # Kept so a reader can see what was refused; accepted text lives only in the profile.
            row["rejected_text"] = text
        else:
            genre["extract_prompt"] = text
        by_genre[name] = row
        if progress:
            # Reported after the checks, so the line states the outcome.
            progress(f"[{i}/{len(genres)}] {name}: "
                     f"{'written' if row['written'] else 'refused'}, {row['chars']} chars")

    # Computed unconditionally: the fallback for any genre without its own prompt.
    profile["extract_prompt_generic"] = generic_extract_prompt(profile)

    return {
        "by_genre": by_genre,
        "generic_chars": len(profile["extract_prompt_generic"]),
        "n_written": sum(1 for r in by_genre.values() if r["written"]),
        "n_refused": sum(1 for r in by_genre.values() if not r["written"]),
        "n_long": sum(1 for r in by_genre.values() if r.get("runs_long")),
        "n_schema_shaped": sum(1 for r in by_genre.values() if r.get("schema_shaped")),
        "what_schema_shaped_means": (
            "`schema_shaped` is the engine's own layering guard, run over the text this stage "
            "GENERATED: a token shaped like a serializer key rather than language an author of "
            "this kind of document writes. A REPORT, not a refusal — the prompt is in the "
            "profile. `struct` also matches 'structure', so read the text before rewording it."),
        "what_long_means": (
            f"`runs_long` is past the {BUDGET_PROMPT_CHARS} characters the ask itself budgets "
            f"and states. It is a REPORT, not a refusal: the prompt is in the profile. Shorten "
            f"one by hand and the version digest moves, which is the intended way to act on it."),
        "where_they_live": (
            "IN the profile: `genres[].extract_prompt` per genre, plus the profile-level "
            "`extract_prompt_generic`. Both are hashed into `version`, so the version string "
            "identifies the text an extraction run was given."),
        "how_the_engine_will_find_them": (
            "`ekg/extract/registry.py`:49-55 is the only caller of `load_prompt`; it builds "
            "`ExtractorSpec(prompt=load_prompt(g.name))` for each of `profile.genres`, and "
            "`llm_extractor.py`:109-116 puts that text in front of the document. Three lines make "
            "it read the profile instead: `extract_prompt: str = \"\"` on `GenreSpec` "
            "(`ekg/core/profile.py`:36-64), `extract_prompt_generic: str = \"\"` on "
            "`DomainProfile` (:190), and `prompt=g.extract_prompt or "
            "profile.extract_prompt_generic or load_prompt(g.name)` at `registry.py`:52 — the "
            "middle term is what stops a refused genre falling all the way to the engine's static "
            "`_generic.md`. Until then `extra=\"ignore\"` carries the fields harmlessly — see the "
            "round trip's `not_yet_carried`."),
        "not_measured": (
            "SYNTHESIZED, and generated-but-unevaluated. Every identifier named is one the "
            "corpus verified, but WHICH note types suit WHICH genre was not measured — Stage "
            "1's `note_types` entries carry `group: \"\"`, i.e. they were proposed over the "
            "whole corpus. No claim is made that these prompts extract better than "
            "`_generic.md`; that needs an extraction run nobody has done."),
    }


# ------------------------------------------------------------------- genre-set review

#: The four finding kinds the review asks for. Any other kind is kept and filed as `other`.
REVIEW_KINDS = ("same_kind", "unclear_boundary", "thin", "naming")
REVIEW_SEVERITIES = ("high", "medium", "low")


def genre_set_payload(profile: Mapping) -> str:
    """Every genre in the assembled profile, side by side. Artefact-derived, corpus-blind.

    Every other call sees one genre or one item; this is the only place the finished genre set
    is viewed as a set.

    Each genre shows its identifying language and the opening paragraph of its briefing
    (`EXTRACT_PROMPT`'s `value` field, its description of the document kind). Nothing is
    truncated by character count; a genre with no briefing says so.
    """
    lines: list[str] = []
    for genre in profile.get("genres") or []:
        lines += ["", f"=== {genre['name']} ==="]
        cues = list(genre.get("cues") or [])
        if cues:
            lines.append("phrases verified to identify it: "
                         + ", ".join(f'"{c}"' for c in cues))
        else:
            lines.append("phrases verified to identify it: NONE cleared verification")
        if genre.get("filename_tokens"):
            lines.append("words in its file names: " + ", ".join(genre["filename_tokens"]))
        if genre.get("formats"):
            lines.append("file formats: " + ", ".join(genre["formats"]))
        lines.append(f"trust: {genre.get('authority')}")
        brief = str(genre.get("extract_prompt") or "").strip()
        lines.append("how its own briefing opens: "
                     + (brief.split("\n\n")[0].replace("\n", " ") if brief
                        else "(no briefing was written for it)"))
    return "\n".join(lines).lstrip("\n")


def review_genre_set(llm, profile: Mapping, *, log=None) -> dict:
    """One call over the finished genre set. A report; it changes nothing.

    The genre set changes only through a Stage 2 `merge_types:genres` ruling, applied by RULE 7
    and measured by `genres[]merge_candidates`. Changing it here would strand `authority:<genre>`
    rulings and briefings written against the old names, after `validate` has run.
    """
    from .stage1 import ask

    genres = list(profile.get("genres") or [])
    stance = ("REPORTED, never applied. Nothing in `profile` was added, removed or renamed "
              "because of these findings. The only path by which the genre set changes is a "
              "human answering the `merge_types:genres` question in Stage 2, which RULE 7 "
              "applies — see `reconciliation.actions`.")
    if len(genres) < 2:
        return {"attempted": False, "findings": [], "n_findings": 0, "by_kind": {},
                "why_not": f"{len(genres)} genre(s) in the profile; a set review needs 2",
                "means": stance}

    items, meta, res = ask(llm, PR.GENRE_SET_REVIEW, payload=genre_set_payload(profile),
                           exposure="aggregate")
    if log is not None:
        log.record(PR.GENRE_SET_REVIEW.id, res, ok=not meta.get("error"), error=meta.get("error"),
                   dropped=len(meta.get("dropped", [])))

    known = {str(g["name"]).lower(): str(g["name"]) for g in genres}
    findings: list[dict] = []
    for item in items:
        raw = item.get("genres")
        named = [_flat(n).strip() for n in raw] if isinstance(raw, list) else []
        kind = _flat(item.get("kind")).strip().lower()
        sev = _flat(item.get("severity")).strip().lower()
        row = {
            "finding": _flat(item.get("value")),
            # Names the profile does not carry are kept in their own field, so drift off the
            # payload stays visible.
            "genres": [known[n.lower()] for n in named if n.lower() in known],
            "genres_not_in_the_profile": [n for n in named if n.lower() not in known],
            "kind": kind if kind in REVIEW_KINDS else "other",
            "severity": sev if sev in REVIEW_SEVERITIES else "unrated",
            "what_a_reader_should_do": _flat(item.get("what_a_reader_should_do")),
            "prompt_id": PR.GENRE_SET_REVIEW.id, "exposure": "aggregate",
        }
        if row["kind"] != kind:
            row["kind_as_given"] = kind
        findings.append(row)

    findings.sort(key=lambda r: (REVIEW_SEVERITIES.index(r["severity"])
                                 if r["severity"] in REVIEW_SEVERITIES else len(REVIEW_SEVERITIES),
                                 r["kind"], r["finding"]))
    by_kind: dict[str, int] = {}
    for row in findings:
        by_kind[row["kind"]] = by_kind.get(row["kind"], 0) + 1
    return {
        "attempted": True,
        "findings": findings,
        "n_findings": len(findings),
        "by_kind": by_kind,
        "n_genres_reviewed": len(genres),
        "n_briefings_shown": sum(1 for g in genres if str(g.get("extract_prompt") or "").strip()),
        "refused": bool(meta.get("refused")),
        "error": meta.get("error"),
        "means": stance,
        "not_measured": (
            "SYNTHESIZED, and unverified. The call reads what the profile SAYS about each genre "
            "— names, verified cues, file-name words, formats and the opening of each briefing "
            "— and never a document. A finding is one model's reading of that text, at "
            "`exposure=\"aggregate\"` because cues are verbatim corpus phrases. Two genres it "
            "calls the same kind may still be two, and a set it calls sound may still "
            "over-split: `genres[]merge_candidates` is where that question is MEASURED."),
    }


# ------------------------------------------------------------------------------ validate

def validate(profile: Mapping) -> list[str]:
    """The engine's type contract, checked before the handoff leaves. Returns problems."""
    problems: list[str] = []
    if not profile.get("name"):
        problems.append("`name` is unset — Stage 3 must not hand Stage 4 an unnamed profile")
    if not profile.get("entity_types"):
        problems.append(
            "`entity_types` is empty, and `profile.py`:217 has a non-empty validator on it. "
            "This is the one leaf that may not be empty: a profile with no entity types "
            "declares no vocabulary at all, and it is also the only field that reaches the "
            "LLM extractor (`llm_extractor.py`:111)")
    for key in ("entity_types", "note_types"):
        vals = [str(v) for v in profile.get(key, [])]
        dupes = sorted({v for v in vals if vals.count(v) > 1})
        if dupes:
            problems.append(f"`{key}` has duplicates: {dupes}")
    names = [g["name"] for g in profile.get("genres", [])]
    if len(set(names)) != len(names):
        problems.append(f"duplicate genre names: "
                        f"{sorted({n for n in names if names.count(n) > 1})}")
    bound = [r["entity_type"] for r in profile.get("resolvers", [])]
    if len(set(bound)) != len(bound):
        problems.append(f"two resolver bindings for the same entity type: "
                        f"{sorted({b for b in bound if bound.count(b) > 1})}")
    undeclared = sorted(set(bound) - set(profile.get("entity_types", [])))
    if undeclared:
        problems.append(f"resolver bindings for undeclared types: {undeclared}")
    for pair in profile.get("guard_token_pairs", []):
        if len(pair) != 2:
            problems.append(f"guard pair {pair!r} is not a pair")
    return problems


# ------------------------------------------------------------------------------ orchestration

def run_stage3(measurables: Mapping, rulings_art: Mapping, llm, *,
               out_dir: str | Path, name_override: str | None = None,
               allow_check_failure: bool = False, extract_prompts: bool = True,
               progress: Callable[[str], None] | None = None, workers: int = 1) -> dict:
    """Join, reconcile, name, brief the extractor, validate, review, write `handoff.json`.

    `progress` is a callable sink for per-step lines (as in Stage 1, `cli._profile_progress`
    logs them at INFO under `--verbose`); stdout is kept for counts and paths.
    """
    from .stage1 import CallLog

    # Check the chain first: rulings made against one set of measurements must not be applied
    # to another.
    chain = verify_chain(rulings_art, {"measurables": measurables})
    if chain:
        raise ArtefactError(
            "the rulings do not belong to these measurables:\n  - " + "\n  - ".join(chain)
            + "\nStage 2's answers were given against specific numbers. Re-run Stage 2 "
              "against the current measurables, or pass the measurables Stage 2 saw.")

    checks = measurables["content"].get("checks", {})
    if checks.get("failed") and not allow_check_failure:
        raise Stage3Error(
            "Stage 1's required checks did not pass: " + ", ".join(checks["failed"])
            + ".\nThese are the four gating checks of the six (§1.7). Pass "
              "--allow-check-failure to proceed anyway; the failure is recorded in the "
              "handoff and Stage 4 will cap the profile's status because of it.")

    joined = join(measurables, rulings_art)
    profile, prov = joined["profile"], joined["provenance"]
    rec = reconcile(profile, measurables=measurables, rulings_art=rulings_art, provenance=prov)
    if rec["refusals"]:
        lines = [f"  - [{r['rule']}] {r['why']}\n    resolve by: {r['resolve_by']}"
                 for r in rec["refusals"]]
        raise Stage3Error(
            f"{len(rec['refusals'])} conflict(s) Stage 3 is not permitted to resolve:\n"
            + "\n".join(lines)
            + "\n\n§3.1: neither side may silently overwrite the other. Stage 3 has no "
              "discretion to split a difference.")

    from ..ports.profile import registry_names

    log = CallLog()
    naming = name_profile(llm, profile, taken=registry_names(), override=name_override,
                          log=log)
    profile["name"] = naming["value"]
    prov["name"] = {"source": naming["source"], "uncertain": naming["uncertain"],
                    "reason": naming["reason"],
                    "note": "hashed into `version`, so it cannot be revised without minting a "
                            "different profile — which is what forces the 1->2->3->4 order"}

    problems = validate(profile)
    if problems:
        raise Stage3Error("the assembled profile does not satisfy the engine's contract:\n  - "
                          + "\n  - ".join(problems))

    # Extract prompts run after `validate` because they name note types by identifier and need
    # final content. They add `genres[].extract_prompt` and `extract_prompt_generic`, so they
    # move `version`.
    eps = (synthesize_extract_prompts(llm, profile, measurables=measurables, log=log,
                                      progress=progress, workers=workers)
           if extract_prompts else None)
    if eps is None:
        prov["genres[].extract_prompt"] = {
            "source": "engine_default", "outcome": "not_attempted",
            "why": "--no-extract-prompts was passed; the profile carries no prompt, so every "
                   "genre extracts under the engine's own `prompts/extract/` files, which is "
                   "what a measured profile gets today anyway",
        }
    else:
        for gname, row in eps["by_genre"].items():
            prov[f"genres[{gname}].extract_prompt"] = {
                "source": "synthesized" if row["written"] else "engine_default",
                "outcome": "ruled" if row["written"] else "skipped",
                "prompt_id": PR.EXTRACT_PROMPT.id, "exposure": "aggregate",
                "note_types": row.get("note_types", []),
                "note_types_rejected": row.get("note_types_rejected", []),
                "uncertain": row.get("uncertain", False),
                "why": row.get("why", []),
                "note": "carried in the profile as `genres[].extract_prompt`; a genre with no "
                        "field falls through to the engine's `load_prompt` fallback",
            }
        prov["extract_prompt_generic"] = {
            "source": "computed", "outcome": "computed",
            "why": "the profile's own fallback briefing, derived from the ratified `note_types` "
                   "with no model call. Not a leaf — there is no decision in it",
        }

    # Genre-set review runs last: it is shown each genre's briefing. It writes nothing into
    # `profile`, so it moves no digest and gates nothing. One call.
    if progress:
        progress("reviewing the genre set")
    review = review_genre_set(llm, profile, log=log)

    content = {
        "profile": profile,
        # The report only; prompt text lives in `profile`. The one text carried here is
        # `rejected_text` for a refused prompt.
        "extract_prompts": eps,
        # Advisory; nothing downstream branches on it.
        "genre_set_review": review,
        "provenance": prov,
        "reconciliation": rec,
        "naming": naming,
        "checks": checks,
        "signature": rulings_art["content"]["signature"],
        "corpus": measurables["content"].get("corpus", {}),
        # Carried forward from Stage 1; Stage 4 puts it in the evidence sidecar.
        "vocabulary_advice": measurables["content"].get("vocabulary_advice", {}),
        "llm": {"origin": getattr(llm, "origin", "?"), **log.as_dict()},
        "decisions_remaining": [],
        "property": ("by the end of Stage 3 every decision is made. If Stage 4 has to choose "
                     "something, the choice belonged here."),
    }
    art = write_artefact(Path(out_dir) / "handoff.json", stage=3, content=content,
                         inputs=[link(measurables), link(rulings_art)])
    return {"artefact": art, "name": profile["name"],
            "n_actions": len(rec["actions"]), "n_empties": len(rec["empties"]),
            "checks_failed": list(checks.get("failed", [])),
            "n_prompts": (eps or {}).get("n_written", 0),
            "n_prompts_refused": (eps or {}).get("n_refused", 0),
            "prompts_refused": {g: r.get("why", []) for g, r in
                                (eps or {}).get("by_genre", {}).items() if not r["written"]},
            "prompts_long": {g: r["length_note"] for g, r in
                             (eps or {}).get("by_genre", {}).items() if r.get("length_note")},
            "prompts_schema_shaped": {g: r["schema_note"] for g, r in
                                      (eps or {}).get("by_genre", {}).items()
                                      if r.get("schema_note")},
            "n_review_findings": review["n_findings"],
            "review_by_kind": review["by_kind"]}
