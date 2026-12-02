# generate

> **Build path · 5 of 6** · 🟦 LLM · ← [`claims`](claims.md) · next → [`lint`](lint.md)

## What it does

Writes one short article per entity from its claims, so a reader can see in one place what the
knowledge base knows about it. Every statement in the article cites the claims and documents behind
it.

---

## Run it
<details>
<br>

```bash
uv run sagekg generate --project P [flags]
```

| Flag | Default | Effect |
|---|---|---|
| `--workers N` | 1 | Parallel page builds. |
| `--entity-ids ID[,ID...]\|@FILE` | — | Write exactly these entities' pages now, fresh or not and parked or not (`@FILE`: one id per line); other pages are left as they are. Not with `--rebuild`. |
| `--rebuild` | off | Delete every entity page and write them all again. |
| `--sources DIR` · `--data DIR` · `--profile NAME\|FILE` | the `EKG_PROJECT_<NAME>_*` variables | The project's corpus folder, data folder and profile; each wins over its variable. |
| `--run-label L` | `run-<UTC>` | Names this pass in the token and cost accounting; reuse it to resume a stopped run. |
| `--result-json FILE` | — | Write the outcome as JSON ([running.md](running.md#10-auditing-a-run)). |
| `--verbose` · `--log-file F` | off | Show the progress log on screen · append it, timestamped, to F. |

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes |
|---|---|
| each entity's claims; `entities` (name, type) | `nodes`: tier `derived`, type `page`, id `page_<entity_id>` |
| the existing page and its `derived_from` edges; `supersedes` edges; `source_lineage` | `edges`: `derived_from` page → claim, with `consumed_version` and the claim's state in `provenance` |
| `prompts/generate/page.md` | `journal`, `llm_usage` |

</details>

---

## How it works
<details>
<br>

1. **Worklist**: every entity referenced by a claim, minus parked ones.
2. **Skip** a page that is not stale: same prompt and profile version, same claims at the same
   version and state (superseded, last seen), and a body that is a complete page.
3. **Prompt** (`page.md`, `EKG_MODEL_GENERATE`): one line per claim, current claims first, each
   with its confidence, status and source dates; it asks for the current value and the value it
   replaced. **Last-seen** claims ([`claims`](claims.md)) stay out of the prompt and are listed
   under `## Last seen` after the page text. An entity whose claims are all last seen gets only
   that list, with no model call.
4. **Tree-reduce** entities with more than 200 claims: summarize in chunks of 200, level by level.
   With `--workers N`, a level's chunks are asked at once, at most N calls across all entities;
   a summary that does not fit one call is asked as its two halves.
5. **Persist**: replace the old page node and its `derived_from` edges.
6. **Print** `generated N / skipped N / failed N`.

Export to markdown is a separate helper: [`export`](export.md).

</details>

---

## Manual steps
<details>
<br>

None.

</details>

---

## Failure modes
<details>
<br>

| Message / reason | Cause |
|---|---|
| `llm_error` · `internal_error` | one entity failed (journal, stage `generate`) |
| `model_refusal` | the model declined the page (journal, stage `generate`) |
| `generate: <entity> SKIPPED (…) — its previous page is left in place` | the same, logged |
| `[ABORTED: systemic failure — re-run when healthy]` | `EKG_STAGE_FAIL_ABORT_CONSEC` (default 20) failures in a row |

How to find each failure: [Auditing a run](running.md#10-auditing-a-run).

</details>

---

## Code
<details>
<br>

| Module | Responsibility |
|---|---|
| `ekg/generate/generator.py` | staleness, sharding, tree-reduce, persistence |
| `prompts/generate/page.md` | the page system prompt |
| `ekg/orchestrate/drivers.py` | the generate driver |

</details>
