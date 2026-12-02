# harmonize

> **Build path · 3 of 6** · 🟩 rules + 🟦 LLM · ← [`resolve`](resolve.md) · next → [`claims`](claims.md)

## What it does

Finds entries that are really the same thing but were kept apart, such as "Pfizer" and "Pfizer
Inc.", and merges them. It merges on its own only when an AI model is confident and a set of fixed
safety rules agrees; every other case waits for a person to decide.

---

## Run it
<details>
<br>

```bash
uv run sagekg harmonize --project P [flags]
```

| Flag | Default | Effect |
|---|---|---|
| `--dry-run` | off | Decide every cluster but merge nothing: the proposals only. Without it the stage merges the auto-applicable clusters, as `sagekg run` does. |
| `--apply` | off | With `--merge-file` / `--merge`: write the manual merges (without it they are a dry run). |
| `--no-llm` | off | Blocking and guard only; no model calls and no merges. |
| `--workers N` | 1 | Clusters decided at once. |
| `--review [N] [high\|medium\|low]` · `--approve KEY` · `--reject KEY` · `--export-reviews F` · `--apply-reviews F` | — | The review queue (see Manual steps); each returns without running the stage. |
| `--merge-file F` · `--merge KEEP=ID[,ID...] --reason TEXT [--override-veto]` · `--survivors-out F` | - | Merge entities you name (see Manual merge); a dry run unless `--apply`. Returns without running the stage. |
| `--rebuild` | off | Undo every recorded merge and delete every decision, reviews included, then decide every cluster again. Refused when the store holds a merge with no `entity_merges` row; use `resolve --rebuild`. |
| `--sources DIR` · `--data DIR` · `--profile NAME\|FILE` | the `EKG_PROJECT_<NAME>_*` variables | The project's corpus folder, data folder and profile; each wins over its variable. |
| `--run-label L` | `run-<UTC>` | Names this pass in the token and cost accounting; reuse it to resume a stopped run. |
| `--result-json FILE` | — | When the command ends, write its outcome, exit code, counts, the journal rows it wrote and its LLM usage to FILE as JSON. |
| `--verbose` · `--log-file F` | off | Show the progress log on screen · append it, timestamped, to F. |

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes |
|---|---|
| `entities` and the nodes that reference them | `harmonize_decisions` (`cluster_key`, members, verdict, status) |
| `harmonize_decisions` (cache) | on merge: `node_entity_refs`, `aliases`, `entities`, the loser's page rows, and one `entity_merges` row recording what moved and the page rows deleted |
| the profile's `guard_token_pairs` | `journal`, `llm_usage`, `stage_progress`, `runs` |
| with `--merge-file`, the merge TSV | |

</details>

---

## How it works
<details>
<br>

1. **Block** candidates within each entity type. Two entities join a cluster if they share a
   normalized name or alias, a grounding id, a similar name, a rare identifier token, an
   abbreviation (`GSK`/GlaxoSmithKline, `J&J`/Johnson & Johnson), or a source document linking a
   single-doc entity to a multi-doc one.
2. **Guard** each pair; the first veto wins:

   | Veto | Rule |
   |---|---|
   | `distinct-grounding` | both have vocabulary ids that name different things |
   | `sign-flip` | the names differ only by a sign or comparison direction (`X+`/`X-`, `≥50%`/`<50%`) |
   | `non-flip` | one name is the other with `non` added (`non-squamous` vs `squamous`) |
   | `enumerator-flip` | the names differ only by a number (`BRCA1`/`BRCA2`, `v4.0`/`v5.0`), a trailing letter or a roman numeral (`Phase I`/`Phase II`) |
   | `id-flip` | digit runs (≥ 3) differ |
   | `profile-guard-token` | a profile `guard_token_pairs` pair |

   Subtype-vs-parent and part-vs-whole are rules in the LLM prompt, not deterministic vetoes.
3. **Cache**: a cluster whose members, names, aliases and grounding are unchanged skips the LLM.
4. **Adjudicate**: one LLM call per cluster (`EKG_MODEL_HARMONIZE`) returns `merges`,
   `keep_separate` and `flags`.
5. **Decide**: a merge auto-applies only at confidence `high` with no guard veto between two of the entities it merges;
   anything else goes to review. Status is `auto` or `pending`. Vetoes are recomputed every run.
6. **Apply** (unless `--dry-run`): move the loser's mentions, aliases and name to the survivor,
   record provenance `harmonize:<confidence>:<reason>`, and delete the loser and its page. Every
   merge path does this; undoing a merge puts the page back. `claims` and `generate` then rebuild
   the survivor's claims and page.
7. **Print** `applied N / needs_review N / failed N / adjudicated N · X cache-hit of Y clusters`.

</details>

---

## Manual steps
<details>
<br>

| Command | Does |
|---|---|
| `--review [N] [conf]` | Read-only list of pending clusters (default 10), guard vetoes first. |
| `--approve KEY` · `--reject KEY` | Merge now (`harmonize:human-approved`) · never ask again unless the cluster changes. |
| `--export-reviews F` | TSV, one row per deferred merge: `cluster_key, entity_type, survivor, merge, confidence, guard, recommendation, decision, note, reason, survivor_id, merge_ids`. |
| `--apply-reviews F` | Apply each `decision`: `approve`, `reject`, or `skip` / `review` / blank (stays pending). A cluster whose rows all agree is approved or rejected as a whole. A cluster whose rows differ merges only each approved row's own entities (from `survivor_id` and `merge_ids`) and stays pending for the rest; without those columns it is left untouched with a warning. |

A human approval does not re-run claims; run `claims` and `generate` after a review session.

</details>

---

## Manual merge
<details>
<br>

Harmonize merges only what it proposed. Two entities that blocking never put in one cluster, such
as a short form with a letter its long name lacks ("ROG" and "Roche"), can be merged by hand in a
built store, with no re-ingest.

```bash
uv run sagekg harmonize --project P --merge-file merges.tsv            # dry run: what each row would do
uv run sagekg harmonize --project P --merge-file merges.tsv --apply    # merge
uv run sagekg harmonize --project P --merge E1=E2 --reason "same company" [--apply]
```

The file is a TSV with a header row; start from
[`harmonize_merges.template.tsv`](harmonize_merges.template.tsv). Other columns are ignored, so you
can keep names beside the ids. To find an entity's id:

```bash
sqlite3 data/kb/P/store.sqlite "SELECT entity_id, type, canonical_name FROM entities WHERE canonical_name LIKE '%Roche%'"
```

| Column | Required | Meaning |
|---|---|---|
| `keep` | yes | The entity id that survives. |
| `merge` | yes | The entity id to merge into it; several ids separated by `,`. |
| `reason` | yes | Why they are one thing. It goes into the merge provenance. |
| `override_veto` | no | `yes` merges a pair the guard vetoes; blank does not. |

The dry run opens the store read-only and changes nothing. Per row it prints both names, the
type, the mentions that move, the aliases the survivor gains and the pages the merge removes,
or why the row is refused:

| Refused when | |
|---|---|
| an id does not exist | it says when the id was already merged, and into what |
| `keep` and `merge` are the same id | |
| the two types differ | |
| the guard vetoes the pair | unless `override_veto` is `yes` |
| the row has no reason | |
| an earlier row merges one of the ids away, or keeps the `merge` id | |

A refused row is skipped and the others still merge; the command then exits 1. Applying a file
twice changes nothing.

The guard is the review's: the profile's `guard_token_pairs` and vocabulary ids, or only the
universal rules when no profile is bound. Manual merges record provenance
`harmonize:manual:<reason>` (or `…:override-veto=<veto>:<reason>`) in `entity_merges`, so
`harmonize --rebuild` undoes them; apply the file again after a rebuild. `--run-label` names the
merges' pass.

A merge does not re-run claims or pages. The command prints the surviving ids;
`--survivors-out F` also writes them one per line. Then run
`sagekg claims --entity-ids @F` and `sagekg generate --entity-ids @F`.

</details>

---

## Failure modes
<details>
<br>

| Message / reason | Cause |
|---|---|
| `llm_error` (journal, keyed by `cluster_key`) | adjudication failed; retried next run |
| `model_refusal` (journal, keyed by `cluster_key`) | the model declined the cluster |
| `_parse_error` | unparseable model reply; the cluster counts as failed |
| `unknown cluster_key` | `--reject` or TSV row names no cluster |
| `REFUSED …` (manual merge) | the row cannot merge as written; the line says why |
| `missing column(s) …` (manual merge) | the merge file has no `keep`, `merge` or `reason` column |
| `missing required column (cluster_key/decision/note)` | the TSV is not an export |
| `[ABORTED: …]` | `EKG_STAGE_FAIL_ABORT_CONSEC` (default 20) failures in a row |

How to find each failure: [Auditing a run](running.md#10-auditing-a-run).

</details>

---

## Code
<details>
<br>

| Module | Responsibility |
|---|---|
| `ekg/harmonize/blocking.py` | candidate clusters, grounding parse |
| `ekg/resolve/identity.py` | which vocabulary ids name one thing |
| `ekg/harmonize/guard.py` | veto rules |
| `ekg/harmonize/stage.py` | cache key, LLM, decide, apply, report |
| `ekg/harmonize/review.py` | queue, approve, reject, TSV |
| `ekg/harmonize/manual.py` | manual merges: plan, apply |
| `ekg/store/sqlite_store.py` (`merge_entity`) | the merge itself |

</details>
