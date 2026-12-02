# ingest

> **Build path · 1 of 6** · 🟦 LLM + 🟩 rules · ← [`profile`](profile.md) · next → [`resolve`](resolve.md)

## What it does

Reads each document's text and has an AI model write down each fact it states as a short note, tied
to the page it came from. It also records what kind of document it is, its date, and how
authoritative a source it is.

---

## Run it
<details>
<br>

```bash
uv run sagekg ingest --project P [flags]
```

| Flag | Default | Effect |
|---|---|---|
| `--workers N` | 1 | Parallel extractions. |
| `--filter RE` / `--exclude RE` | — | Keep / drop documents whose path (relative to the corpus root) matches RE; exclude applies after filter. `--filter @FILE` keeps exactly the relative paths listed in FILE, one per line. |
| `--limit N` | — | First N documents in sorted order. |
| `--no-rebind` | off | Skip the moved-file check. |
| `--llm-retry S` | 120 | Base retry backoff (`EKG_RETRY_BACKOFF_S`). |
| `--llm-timeout S` | 900 | Per-call timeout (`EKG_LLM_TIMEOUT_S`). |
| `--sources DIR` · `--data DIR` · `--profile NAME\|FILE` | the `EKG_PROJECT_<NAME>_*` variables | The project's corpus folder, data folder and profile; each wins over its variable. |
| `--run-label L` | `run-<UTC>` | Names this pass in the token and cost accounting; reuse it to resume a stopped run. |
| `--result-json FILE` | — | When the command ends, write its outcome, exit code, counts, the journal rows it wrote and its LLM usage to FILE as JSON. |
| `--rebuild` | off | Delete the selected documents' notes and extract them all again. |
| `--verbose` · `--log-file F` | off | Show the progress log on screen · append it, timestamped, to F. |

Retries of a document after a transient model failure, in one pass: `EKG_INGEST_MAX_RETRIES`
(default 3), then it is quarantined `transient_exhausted`. `--no-ocr` and `--decode-timeout` are
accepted but ignored here.

A document longer than `EKG_EXTRACT_WINDOW_CHARS` (default 20,000) is extracted in parts, split at
page, slide or sheet markers. Raise it to read long documents in fewer calls.

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes |
|---|---|
| `<text_root>/<doc_id>.md` or `.txt` and `sources` (from decode) | `sources` (adds authority, `valid_time`) |
| the bound profile | `nodes`, `node_refs`, `nodes_fts` |
| `journal` (quality rulings) | `source_date_candidates`, `source_date_resolution` |
| `prompts/extract/` | `journal` stages `classify`, `extract`, `load`, `ingest`; `llm_usage`, `runs` |
| | `source_inventory_documents`, `source_inventory_mentions`: the document's names |

Models: `EKG_MODEL_INGEST`, and `EKG_MODEL_INGEST_CLASSIFY` for the classify call if set. See
[`running.md`](running.md) §7.

</details>

---

## How it works
<details>
<br>

1. **Discover**, then run the rebind check.
2. **Skip** a document whose notes were extracted from its current bytes.
3. **Honour quality rulings**: a document still waiting for decode review, or ruled `drop`, is
   skipped; one ruled `keep` bypasses the quality gate.
4. **Load** the text. A missing row or file → `no_decoded_text`; a hash or decoder mismatch →
   `stale_decoded_text`. Never a fallback to decoding.
5. **Classify** the genre:
   - rule signals (filename tokens, format, text cues) score each genre, and a clear leader is
     accepted at confidence ≥ 0.5;
   - otherwise the LLM reads the first 8,000 characters and names a declared genre or `other`. At
     ≥ 0.5 its answer stands; at ≥ 0.3 the document is extracted as `other`. `other` is every
     profile's implicit genre: no cues, `low` authority, the generic extraction prompt;
   - authority comes from the genre.
6. **Route** by genre: `tabular` genres (and `tracker`, `work_order`, `supplier_sheet`) go to a
   deterministic table reader; every other genre goes to the LLM. The table reader makes one note
   per row and tags a column's values as entities when its header names an entity type, or when
   the genre's `field_entity_types` maps the header (`{"TRIAL ACRONYM": "trial"}`); a mapped cell
   listing several names (`GMAB, ROG`, `FOLR1 + PD1`) gives one mention per name, and a placeholder
   (`n/a`, `TBD`, `Not disclosed`) gives none.
7. **Pick the prompt**, first match wins: genre `extract_prompt` → profile `extract_prompt_generic`
   → `prompts/extract/<genre>.md` → `prompts/extract/_generic.md`.
8. **Extract** notes. Each note keeps its prose, its note type (if the profile declares it, else
   the genre), its entity mentions and the page, slide, sheet or cell it came from. A note with no
   valid locus gets the document's first page or slide. The same call returns dates, and the
   document's **names**: every name of a declared type, with how the document relates to it
   (`direct`, `mention`, `uncertain`), its year, its words and its page or slide, including
   names on title slides, headers and reference lists that carry no fact. A name the text does
   not support is dropped; a document with names and no notes keeps its names and is still
   quarantined `empty_extract`. A document with no names stored gets them from
   [`lint`](lint.md). For a one-record table, the fields the profile's `source_metadata_fields`
   names are copied from the decoded text into the document's row; a file that is not one record,
   or lacks a column, is marked so and skipped, never stopping the run. With the profile's
   `timeline_row_notes` on, each Gantt bar a slide's timeline table holds also becomes a note, by
   rule, at the deck's next extraction. The
   document's `valid_time` comes from the corpus date manifest (`<sources>/_dates.jsonl` or
   `EKG_CORPUS_DATES`) if listed, else the highest role in the genre's `role_priority`. A numeric
   date that reads either way (03/04/2024) takes its order from the document's other dates, else it
   is marked undecided. A pick more than 90 days after the run date, or with an undecided order,
   goes to the classify model: if it agrees with the rule pick, the date stands at MEDIUM confidence
   at most, otherwise the rule pick stays LOW with `needs_review`. Usage is recorded under stage
   `date`. [`sagekg redate`](redate.md) applies the same dating to a built store without
   re-extracting.
9. **Store** source, dates, notes and journal rows in one transaction. A coverage line prints every
   25 documents; the last reads `ingested N / skipped M / quarantined K (reasons)`,
   then `/ decode review-needed R` when any document awaits decode review.

</details>

---

## Manual steps
<details>
<br>

None. Ingest honours the quality rulings made at [`decode`](decode.md#manual-steps).

</details>

---

## Failure modes
<details>
<br>

`journal` row with stage `ingest`, status `quarantined`, and one reason:

| Reason | Cause |
|---|---|
| `no_decoded_text` · `stale_decoded_text` | text missing · text from other bytes or decoder; re-run decode |
| `empty_text_layer` | fewer than 10 meaningful characters |
| `low_confidence_genre` | rules below 0.5 and the LLM named a declared genre below 0.3 |
| `unreadable_text` | rules below 0.5 and the LLM answered `other` below 0.3 (usually garbled OCR text) |
| `empty_extract` | extraction returned zero notes |
| `llm_error` · `transient_exhausted` | non-transient model error · retries ran out |
| `model_refusal` | the model declined the document (journal, stage `ingest`) |
| `error` | anything else, including model output that still does not parse after three calls for one window |

A mention whose entity type the profile does not declare is dropped from its note; the document is
kept, and the log names the dropped types.

A database write failure (other than a lock) aborts the run.

How to find each failure: [Auditing a run](running.md#10-auditing-a-run).

</details>

---

## Code
<details>
<br>

| Module | Responsibility |
|---|---|
| `ekg/orchestrate/drivers.py` | `run_ingest`, serial path, worker + writer threads |
| `ekg/classify/classify.py` | rule signals, LLM fallback, authority |
| `ekg/extract/registry.py` | genre → extractor routing |
| `ekg/extract/prompts.py`, `llm_extractor.py`, `tracker.py`, `base.py` | prompt lookup, LLM and tabular extractors, note → `Node` |
| `ekg/temporal/` | resolve the document's `valid_time` |
| `ekg/llm.py` | model tiers, `claude -p` calls, timeout, retry |

</details>
