# claims

> **Build path · 4 of 6** · 🟦 LLM + 🟩 rules · ← [`harmonize`](harmonize.md) · next → [`generate`](generate.md)

## What it does

For each entity, compares what different documents say about it and combines notes that state the
same fact into one claim. It records which documents support each claim, where sources disagree, and
when a newer document replaces an older statement, and gives each claim a confidence level.

---

## Run it
<details>
<br>

```bash
uv run sagekg claims --project P [flags]
```

| Flag | Default | Effect |
|---|---|---|
| `--workers N` | 1 | Parallel entity builds. |
| `--entity-ids ID[,ID...]\|@FILE` | — | Build exactly these entities' claims now, fresh or not and parked or not (`@FILE`: one id per line); other entities are left as they are. Not with `--rebuild`. |
| `--rebuild` | off | Delete every claim and lineage relation, and build them all again. |
| `--sources DIR` · `--data DIR` · `--profile NAME\|FILE` | the `EKG_PROJECT_<NAME>_*` variables | The project's corpus folder, data folder and profile; each wins over its variable. |
| `--run-label L` | `run-<UTC>` | Names this pass in the token and cost accounting; reuse it to resume a stopped run. |
| `--result-json FILE` | — | Write the outcome as JSON ([running.md](running.md#10-auditing-a-run)). |
| `--verbose` · `--log-file F` | off | Show the progress log on screen · append it, timestamped, to F. |

`EKG_CLAIMS_CHUNK_NOTES` (default 50): the most notes one judge call reads.

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes |
|---|---|
| primary notes per entity; `sources` (authority, `valid_time`) | `nodes`: tier `derived`, type `claim`, id `claim_<entity>_<notetype>_<i>` |
| `claims_input` (what the last build consumed) | `edges` (below), `claims_input` |
| `source_lineage`; the corpus's lineage manifest (`<sources>/_lineage.jsonl`) | `source_lineage` (new revision pairs, declared pairs), `journal`, `llm_usage`, `runs` |
| each document's decoded text (its first 1,500 characters), entity names and aliases | `document_subjects` |

| Edge | Direction | Strength |
|---|---|---|
| `supports` | note → claim | the source's authority |
| `derived_from` | claim → note | medium, with `consumed_version` |
| `contradicts` | claim ↔ claim | medium, `provenance` = the judge's basis |
| `supersedes` | newer → older | high |

</details>

---

## How it works
<details>
<br>

1. **Worklist**: entities whose current (note, version) set differs from `claims_input`.
2. **Lineage**, once per run: store the pairs the lineage manifest declares (below), as given.
   Propose other pairs that look like revisions of one document, veto impossible ones, and have an
   LLM (`EKG_MODEL_HARMONIZE`) rule `REVISION` / `DISTINCT` / `UNSURE`. A `REVISION` needs a
   second agreeing call (`EKG_LINEAGE_CONFIRM=0` turns that off). A pair declared after both
   documents were built adds `supersedes` edges only when the entity's claims are built again
   (`--entity-ids` or `--rebuild`).
3. **Anchor**: a note belongs to its first resolved entity. A note that names none, or names its
   document's main record only by its kind or title, belongs to the document's **subject**: the
   entity of the first record identifier in its first 1,500 characters. Subjects are kept in
   `document_subjects`; `EKG_DOCUMENT_SUBJECTS=0` turns them off.
4. **Cluster** an entity's notes by note type; one judge call per cluster (`EKG_MODEL_CLAIMS`).
   A larger cluster is judged in chunks of similar notes. Notes no claim cites are asked once
   more on their own, then become claims of their own; claims restating each other merge. A chunk
   whose reply runs past the model's output limit is asked again as two halves.
5. **Judge**: split the notes into agreeing claims (`proposition` + supporting notes) and flag
   contradiction pairs. A contradiction needs the same subject, attribute, scope and conditions,
   and incompatible values.
6. **Cross-type pass**: the judge re-runs over the claim propositions of all note types; its chunks
   are asked at once, up to `--workers`.
7. **Revision pass**: claim pairs from lineage-linked documents get `REPLACES` / `SAME` /
   `DIFFERENT_ASPECT`; only `REPLACES` writes edges. Lineage relations form **chains** (the
   revisions of one artifact); a pair is directed by each claim's newest document in the chain.
   Its batches are asked at once, up to `--workers`. A verdict is kept (`revision_verdicts`) and
   reused while the two statements, the model and the revision prompt are unchanged, so a re-run
   asks only new or changed pairs; an edge's basis says when its verdict was reached.
   `claims --rebuild` forgets them.
8. **Supersession**: two claims resting on one chain are ordered by it. Otherwise the newer claim
   supersedes only if both dates are known at ≥ medium confidence, the newer is strictly later,
   not both in one of the profile's `no_date_order_supersedes_roles`, and its authority is ≥ the
   older's. Otherwise both stay `contested`. A changed `event_roles` or
   `no_date_order_supersedes_roles` changes no existing edge until the claims are built again with
   `--rebuild`.
9. **Confidence**: `high` if ≥ 3 supporting sources or any
   high-authority source; `medium` if 2 or any medium-authority; else `low`. Revisions of one
   chain count as one source, and so do copies of one file (identical bytes, `sources.work_id`).
   A live contradiction (one no `supersedes` edge settles in this claim's favour) lowers it one
   step; being superseded lowers it one more. `contested` = has a live contradiction.
10. **Print** `entities N / claims N / failed N`.

An entity with more than 50 judge calls logs each pass as it starts and about every 5% of its
calls, at most every 10 min (`claims: <entity> — cross-type 340/1190 chunks, 2.1 h`).

</details>

---

## Declared replacements
<details>
<br>

A corpus that comes as a series (a monthly update replaces last month's issue) can say which
document replaces which, in a **lineage manifest** next to the corpus, `<sources>/_lineage.jsonl`.
Whoever produces the corpus writes it, one JSON object per pair, paths relative to the corpus folder:

```json
{"rel_path": "updates/2026-02.pptx", "supersedes": "updates/2026-01.pptx", "declared_at": "2026-02-01T09:00:00+00:00"}
```

`EKG_CORPUS_LINEAGE` names the manifest file instead, which is how a corpus that is not a local
folder (a Box corpus read through rclone) declares replacements; without it such a corpus's manifest
is not read, and the stored declared relations stay as they are, with a warning. Every `claims` run
reads the manifest (step 2). A fact that only replaced documents state then shows as
**last seen** rather than current, in pages ([`generate`](generate.md)) and answers
([`query`](query.md)); the replaced document stays in the knowledge base as history. To add the new
issue and its declaration together, write the line, then run the pipeline on the new file
(`sagekg run --filter`).

- A line that cannot be read (not UTF-8, not JSON, a missing or bad field), or that repeats or
  reverses an earlier pair, is skipped, and the skipped lines are counted in one warning. A
  manifest that cannot be read at all changes nothing: the stored declared relations stay, with a
  warning.
- A pair that names one document twice (after a rebind) or that closes a cycle is not stored, with
  a warning, and is never sent to the model.
- **One source per series.** Declared issues form one revision chain, so a fact restated in every
  issue counts as one source, and its confidence can be lower than before the declaration.
- **Model calls.** Each declared pair adds revision-pass judge calls between the two documents'
  claims of one note type.

</details>

---

## Manual steps
<details>
<br>

Optional: the lineage manifest ([Declared replacements](#declared-replacements), above).

</details>

---

## Failure modes
<details>
<br>

| Message / reason | Cause |
|---|---|
| `llm_error` · `internal_error` | one entity failed (journal, stage `claims`) |
| `model_refusal` | the model declined the entity (journal, stage `claims`) |
| `[ABORTED: systemic failure — re-run when healthy]` | `EKG_STAGE_FAIL_ABORT_CONSEC` (default 20) failures in a row |
| `claims worker thread failed — aborting the run …` | a worker crashed; the run stops rather than drop entities |
| `claims: source lineage unavailable, skipping the revision pass` | the lineage check failed; non-fatal, claims are built without revision edges |
| `claims: judge reply unreadable for N note(s) …` | that cluster falls back to one claim per note, no contradictions |
| `claims: the judge's reply for N note(s) ran past the output limit; asking the two halves` | the reply passed the model's output-token limit; one note that still overflows fails the entity (`llm_error`) |
| `claims: cited note ids — N shortened and matched, M matched nothing; K claim(s) … not stored` | the judge cited note ids it was not given; a claim left citing no note is not stored |
| `claims: revision reply covered N of M pair(s); asking again for the rest` | the missing pairs are asked again |
| `claims: no revision verdict for … — no edge this run` | one pair never got a verdict; it adds no edge |
| `claims: revision sweep — N pair(s): K kept from earlier runs, M asked` | only the M new or changed pairs cost model calls |
| `judge_fallback` | at least one judge call failed after its retries; the entity's claims are written and rebuilt on the next run or `lint` |

How to find each failure: [Auditing a run](running.md#10-auditing-a-run).

</details>

---

## Code
<details>
<br>

| Module | Responsibility |
|---|---|
| `ekg/claims/stage.py` | worklist, passes, edges, confidence, persistence |
| `ekg/claims/judge.py` | LLM judge, numeric fallback judge, revision verdicts |
| `ekg/lineage/signals.py`, `guard.py`, `adjudicate.py`, `resolve.py` | propose, veto, adjudicate and store revision pairs |
| `ekg/core/profile.py` (`compute_confidence`) | the confidence rule |

</details>
