# profile

> **Setup path · 2 of 2** · 🟦 LLM + 🟩 statistics + 🟧 expert gate · ← [`decode`](decode.md) · next → [`ingest`](ingest.md)

## What it does

Reads a sample of the collection and works out what kinds of documents it holds and what kinds of
things they mention, then writes this down as a settings file called a profile. A person reviews and
approves the profile before it is used. Every later stage reads it to know what to look for.

---

## The profile
<details>
<br>

| Profile key | Holds |
|---|---|
| `name`, `version` | identity |
| `entity_types` | the only required key |
| `note_types` | labels for notes |
| `genres` | `name`, `authority`, `cues`, `filename_tokens`, `formats`, `extract_prompt`, `tabular`, `structured`, `field_entity_types`, `vision` |
| `resolvers` | `entity_type` → `vocabulary` (a built-in name, a file such as `instruments.csv`, or `alias`), optional `strategy`. A measured profile leaves this empty; add a row per entity type that has a list ([`resolve`](resolve.md)). |
| `date_rules` | path / filename / content patterns, venues, `role_priority`, `source_priority`, `verify_extracted_dates`, `event_roles`, `no_date_order_supersedes_roles` (see [`claims`](claims.md)); after changing the last two, run [`claims --rebuild`](claims.md) |
| `guard_token_pairs` | token pairs that veto a [harmonize](harmonize.md) merge |
| `extract_prompt_generic` | the fallback extraction prompt |
| `source_metadata_fields` | optional: for a document that is one record of a table (a one-row CSV or Excel file), which column fills which document field, e.g. `{"sender": "SENDER", "subject": "MAILSUBJECT"}`. Add it by hand to the emitted profile, as you add `resolvers` rows; re-add it after a re-measure. Absent leaves stored fields as they are; `{}` clears them at the next [`lint`](lint.md). Values are as decoded: a leading zero or `NA` may already be gone. |
| `exclusive_entity_types` | optional: groups of entity types one name is only one of, e.g. `[["drug", "clinical_trial"]]`. A name the corpus types as two types of a group is never learned as an alias, and each of its mentions is confirmed by the model in its own note (one call per mention); without a model it stays unresolved. A manual answer (`resolve --answers`) is not checked against these groups. Add it in the project's own profile. |
| `timeline_row_notes` | optional, default `false`: each Gantt bar in a deck's timeline table (read by the PPTX decoder) also becomes a note, by rule, with no model call; a bar the decoder marks as misread is skipped. It adds notes, and claims calls, to every deck with a Gantt table, at that deck's next extraction ([`ingest`](ingest.md)). |

A project binds a profile with `EKG_PROJECT_<P>_PROFILE`: a shelf name (`drug_regulatory_review` in `ekg/profiles/`)
or a path ending in `.json`. There is no default.

</details>

---

## Run it
<details>
<br>

```bash
uv run sagekg profile --project P [flags]        # advance to the next missing artefact, stop at the gate
uv run sagekg run --project P --through profile  # the same, inside the chain
```

| Flag | Default | Effect |
|---|---|---|
| `--apply-reviews F` | — | Answer the expert gate with a filled answers file. |
| `--doc-types N[,N]` | `EKG_PROJECT_<P>_DOC_TYPES` | Document-type catalogue(s) offered to the grouping probe: built-ins from `sagekg vocab list`, or `.csv` files in `EKG_VOCAB_DIR` (see [`vocab`](vocab.md)). |
| `--limit N` | — | Cap documents measured. |
| `--workers N` | 1 | Parallel probe calls. |
| `--llm-retry S` · `--llm-timeout S` | 120 · 900 | Backoff base · per-call timeout. |
| `--run-label L` | `run-<UTC>` | Names this pass in the token and cost accounting; reuse it to resume a stopped run. |
| `--verbose` · `--log-file F` | off | Show the progress log on screen · append it, timestamped, to F. |

The granular commands are the same handlers, one per artefact:

| Command | Produces | Key flags |
|---|---|---|
| `profile-measure` | `measurables.json` (the only paid step) | `--out DIR` (required), `--project` / `--folder` / `--corpus`, `--set KNOB=V`, `--prereg F`, `--seed`, `--cassette DIR` |
| `profile-decide` | `rulings.json` (human only, no model calls) | `--measurables F`, one of `--review` / `--export-reviews F` / `--apply-reviews F` |
| `profile-assemble` | `handoff.json` | `--measurables F --rulings F`, `--name SLUG`, `--no-extract-prompts`, `--allow-check-failure` |
| `profile-emit` | `<name>@<version>.json` | `--handoff F`, `--status draft\|reviewed`, `--allow-round-trip-failure` |
| `profile-fit` | stdout only | `--profile NAME\|FILE`: does a bound profile still fit this corpus? Prints `!` warnings; exits 0 either way. |
| `profile-knobs` · `profile-verify` | stdout | the assay knobs · the assay's assumptions about engine code |

`--project` here resolves `_SOURCES` and `_DATA` only, **never** `_PROFILE`: measurement cannot
see the profile it is measuring.

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes (in `<data_dir>/profile/` under `sagekg profile`; in `--out DIR` under the granular commands) |
|---|---|
| the corpus, through the engine's own `discover()` + decode | `measurables.json` — MEASURED |
| | `questions.json`, `answers.template.json` — for the operator |
| | `rulings.json` — NORMATIVE |
| | `handoff.json` — SYNTHESIZED |
| | `<name>@<version>.json`, `.evidence.json`, `.manifest.json`, `profile.artefact.json` — COMPUTED |

Model replies are cached under `$EKG_DATA_DIR/adapt/cassettes`. If a store exists, each probe
writes `llm_usage` (stage `profile`).

</details>

---

## How it works
<details>
<br>

The chain runs the first artefact that is missing, then the next, until it reaches the expert gate.

1. **Measure** (Stage 1, LLM at `EKG_MODEL_PROFILE`): over rounds of samples, the model labels
   each document's kind and groups the labels into genres. Small groups are folded into a kept
   genre, pooled, or left unassigned (`?`). A bound document-type catalogue is offered as a
   reference list. The model then proposes entity types, note types, cues, filename tokens, date
   patterns, venues, guard-token pairs and genre merges, and statistical tests keep only what holds
   up. Required checks: `1_held_out_productivity`, `2_coverage`, `4_agreement`, `6_stability`.
2. **Decide** (Stage 2, human): writes the questions and stops with `STOPPED AT THE EXPERT GATE`.
3. **Assemble** (Stage 3, LLM): verify the chain, gate on the checks, reconcile, name the profile,
   write per-genre extraction prompts, review the genre set.
4. **Emit** (Stage 4, deterministic): build, round-trip, compute the version, write the files.

Inside `sagekg run`, the stage is a no-op if a profile is already bound, and binds the one emitted
profile if exactly one exists in `<data_dir>/profile/`.

</details>

---

## Manual steps
<details>
<br>

The operator fills `answers.template.json` (`"answers": {qid: {"value": …}}`); a null `value`
declines and the engine default applies. The operator rules on:

- each genre as grouped (`genre:<name>`): keep it, rename it, or `drop` it;
- `genres[].authority`, `date_rules.role_priority`, `date_rules.source_priority`, `guard_token_pairs`;
- merges of near-duplicate genres, entity types and note types;
- whether to admit reviewable cues.

A `genre:` card lists the genre's labels with their document counts, whether it matches a
catalogue entry, and flags to check before accepting it (`layout_mixed`, `versioned_mixed`,
`status_folders_differ`, `children_head_nouns_differ`). To split a genre, drop it and re-profile.

Each value records its `source`: `measured`, `operator`, `operator_carried` or `engine_default`.
Status climbs `draft` → `reviewed` (the machine maximum) → `ratified` (human only).

**Shelving a profile** is a manual developer act and is not needed to use one (bind it by path):
copy it to `ekg/profiles/<name>.json`, add a `_SEEDS` row in `ekg/profiles/__init__.py`, and pass
`tests/test_profile_vocab.py` and `tests/test_classify.py`.

</details>

---

## Failure modes
<details>
<br>

| Message | Exit | Cause |
|---|---|---|
| `STAGE 3 STOPPED` | 2 | failed checks (without `--allow-check-failure`), reconcile refusal, naming collision |
| `EMISSION REFUSED` | 2 | profile already in the default dir, decisions remaining, chain mismatch, round-trip differences |
| `no profile bound and none measured yet…` | 1 | `sagekg run` reached a profile-reading stage with no profile |
| more than one emitted profile | 1 | ambiguous binding; set `EKG_PROJECT_<P>_PROFILE` |

Stage 4 caps the status at `draft` if checks failed or every question was declined.

How to find each failure: [Auditing a run](running.md#10-auditing-a-run).

</details>

---

## Code
<details>
<br>

| Module | Responsibility |
|---|---|
| `ekg/core/profile.py` | `DomainProfile`, `GenreSpec`, `compute_confidence` |
| `ekg/profiles/` | the shelf |
| `ekg/adapt/stages/stage1–4.py` | the four stages |
| `ekg/adapt/stages/{leaves,prompts,checks,artefact}.py` | leaves, probes, checks, artefact envelope |
| `ekg/adapt/{stats,corpus,knobs,fit,verify,versioning}.py` | statistics, generations, knobs, fit, engine facts, version |
| `ekg/adapt/ports/` | model (cassettes), corpus, store, classifier and document-type catalogue seams |
| `ekg/cli.py` (`_profile_chain`, `_ensure_profile`) | the chain and its binding |

</details>
