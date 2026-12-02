# lint

> **Build path · 6 of 6** · 🟩 rules + 🟦 LLM · ← [`generate`](generate.md)

## What it does

Checks the whole knowledge base for anything out of date or broken, such as an article whose facts
have changed or a link to something that no longer exists, and rebuilds only those parts. It also
adds any missing entries to the search index.

---

## Run it
<details>
<br>

```bash
uv run sagekg lint --project P [--workers N] [--log-file F]
uv run sagekg run  --project P --through lint                 # the build, then lint
```

Lint has no model of its own: its rebuilds use `EKG_MODEL_CLAIMS` and `EKG_MODEL_GENERATE`, and
its names fill uses `EKG_MODEL_INGEST`.
`--workers` sets how many model and embedding calls run at once.
`--sources DIR`, `--data DIR` and `--profile NAME|FILE` set the project's corpus folder, data folder and
profile, each winning over its `EKG_PROJECT_<NAME>_*` variable. `--result-json FILE` writes the
outcome as JSON ([running.md](running.md#10-auditing-a-run)).

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes |
|---|---|
| `entities`, `nodes`, `node_entity_refs`, `edges`, `sources` | claims and pages (through the claims and generate code) |
| `<text_root>/<doc_id>.md` or `.txt` (coverage sample) | deletes claimless pages, stale answers, unhealable danglers |
| `node_vectors` | `node_vectors`: one per node missing a current vector (embedding on) |
| `source_inventory_documents`, the decoded text | `source_inventory_documents`, `source_inventory_mentions`: the names of each document missing them |
| `source_inventory_mentions`, `sources.metadata` | the names' lookup keys and indexes; `doc_fts` |

stdout is the report's counts; the coverage residue (up to 40 passages) goes to the log.

</details>

---

## How it works
<details>
<br>

1. **Sweep**:

   | Finding | Means | Action |
   |---|---|---|
   | `stale_claim_entities` | the entity's (note, version) set changed | rebuild claims, then the page |
   | `stale_pages` | prompt/profile version or claim set changed | regenerate |
   | `broken_pages` | the body is a raw model reply, not page text | regenerate; a filed answer is deleted |
   | `claimless_pages` | the page's entity has no claims | delete |
   | `stale_answers` | a filed answer's note changed or vanished | delete |
   | `dangling` | a `derived_from` target is gone | heal, else delete the source |
   | `orphan_entities` | no node references the entity | report only |
   | `duplicate_candidates` | same type + same normalized name | report only |
   | `duplicate_files` | a file stored more than once (identical bytes), and copies that disagree on date, genre or authority | report only |
   | `missing_vectors` | a node has no current vector | embed |
   | `missing_names` | a document has no names read from its current bytes (e.g. a table reader read it) | read its names; a part whose reply never parses is skipped |
   | `missing_metadata` | a one-record table's metadata does not match the profile's `source_metadata_fields` and its text (never read, or the mapping changed) | read it from the decoded text, or clear it when the mapping is `{}` |
   | `missing_sections` | a slide note has no slide title | read it from the decoded text; the note then also matches its slide title in search |
   | `missing_inventory_keys` | stored names lack the keys `query` looks them up by | write the keys and their indexes |
   | `missing_doc_fts` | `query`'s metadata search index (`doc_fts`) does not match the stored metadata | rebuild it |

2. **Measure source coverage** on a sample of documents: the share of passages most of whose
   distinctive words appear in that document's notes. Below 20 % logs a WARNING. It is a
   measurement, never pass/fail.
3. **Act**: rebuild stale claims → delete claimless pages and stale answers →
   regenerate stale pages → heal each remaining dangler (rebuild its anchor's claims and page) or
   delete it → embed every node still missing a vector → read the names of every document missing
   them, with ingest's instruction; notes are not touched, and a document whose reply does not
   parse is recorded `failed` and read again by the next lint → read or clear the metadata of every
   table missing it, from its decoded text, with no model call.
4. **Report** `claims_recomputed`, `pages_regenerated`, `pages_purged`, `danglers_healed`,
   `danglers_remaining`, `vectors_filled`, `names_filled`, `metadata_filled`, `failed`.

A store loaded from its JSONL dump (`store.dump`) has no vectors; lint embeds them.

</details>

---

## Manual steps
<details>
<br>

None. `orphan_entities` and `duplicate_candidates` are left for a person (or
[`harmonize`](harmonize.md)) to act on.

</details>

---

## Failure modes
<details>
<br>

| Message | Cause |
|---|---|
| `project 'P': no profile bound — set EKG_PROJECT_P_PROFILE …` | no profile; raised as a traceback |
| `lint: N dangling links remain after heal …` | danglers that could not be healed or purged |
| `lint: N node(s) not embedded (…)` | an embedding chunk failed; the next lint retries it |
| `EKG_EMBED_MODEL=… is set but … is empty` | embedding half-configured; raised at start |
| `failed` > 0 in the report | per-entity failures; counted, not raised |

How to find each failure: [Auditing a run](running.md#10-auditing-a-run).

</details>

---

## Code
<details>
<br>

| Module | Responsibility |
|---|---|
| `ekg/lint/stage.py` | sweep, dangling-link check, actions, dangler healing, vector fill |
| `ekg/lint/coverage.py` | source-coverage measurement |
| `ekg/claims/stage.py`, `ekg/generate/generator.py` | the recompute paths lint calls |
| `ekg/embed.py`, `ekg/store/sqlite_store.py` (`node_vectors`) | the embedder, the vector table |

</details>
