# redate

> **Helper** · 🟩 rules, 🟦 LLM for flagged dates · run `sagekg redate` on demand; calls the classify model only for flagged documents

## What it does

Dates every document in a built store again with the same dating code ingest uses, without
re-extracting notes. Use it after the dating rules change, after the corpus date manifest changes,
or when documents have lost their date, genre or authority (see [`decode`](decode.md)).

Without `--apply` it reports what would change and changes nothing.

---

## Run it
<details>
<br>

```bash
uv run sagekg check --project P --through ingest                    # the classify model answers
uv run sagekg redate --project P --workers 24 --diff redate_diff.tsv # report and list what would change
uv run sagekg redate --project P --workers 24 --diff redate_diff.tsv --run-label redate_1 --apply
uv run sagekg redate --project P --from-columns SENT_DATE --date-role sent_at        # dates from a column
```

| Flag | Default | What it does |
|---|---|---|
| `--apply` | off | Write the new dates, genres and authorities, and clear revision relations. Without it the command changes nothing. |
| `--diff FILE` | — | Write one tab-separated line per document whose date changes: path, genre, old and new date, `needs_review`, reason. |
| `--workers N` | 1 | Classify-model calls at once, for flagged documents. |
| `--run-label LABEL` | UTC timestamp | Label for token and cost accounting; usage is recorded under stage `date`. |
| `--from-columns COL[,COL...]` | — | Date the corpus's CSV and Excel documents from these columns (first column holding a date wins; earliest date, or latest for `--date-role updated_at`); with `--apply`, write them to the corpus date manifest. A remote corpus is refused. |
| `--date-role ROLE` | none | With `--from-columns`, what the column's date is (a date role such as `sent_at`), which decides how it ranks against the corpus's other dates. |
| `--force` | off | With `--from-columns`, replace an existing corpus date manifest; without it an existing one is kept and the command stops. |
| `--sources DIR` · `--data DIR` · `--profile NAME\|FILE` | the `EKG_PROJECT_<NAME>_*` variables | The project's corpus folder, data folder and profile. |

With `--apply` it holds the store's write lock for the whole run, so run no other writer (`decode`, `ingest`) at the same time.

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes |
|---|---|
| each document's decoded text; stored date candidates; `<sources>/_dates.jsonl` (or `EKG_CORPUS_DATES`); `classify` journal rows; with `--from-columns`, the corpus's CSV and Excel files | with `--apply`: `source_date_candidates`, `source_date_resolution`, `sources` date, genre and authority, the search card of each document whose date changed, `llm_usage`, and with `--from-columns` the corpus date manifest; with `--diff`: the diff file; always: the decision file |

</details>

---

## How it works
<details>
<br>

1. **Candidates.** Read the path, filename and content dates again from the decoded text. Keep
   the dates the extraction model reported at ingest and any dates a person entered. Add the corpus manifest date, read again.
2. **Rules.** Pick a date by the ingest rules ([`ingest`](ingest.md), dating step).
3. **Judge.** A flagged pick (more than 90 days after the run date, or a day/month order the
   document does not settle) goes to the classify model, `--workers` at a time, as at ingest.
4. **Decision file.** Each model decision goes to `<diff>.judged.jsonl`, or to
   `redate_judged.jsonl` beside the store without `--diff`. A later run with the same document
   bytes and candidates reuses the decision, so `--apply` after a dry run makes no new calls for
   those documents.
5. **Genre and authority.** A document with no genre takes it from its matching `classify`
   journal row, else from file signals when unambiguous. Authority is set again from the genre. A genre the profile no
   longer has keeps its authority.
6. **Write** (`--apply`): all documents in one transaction, so a failure leaves the store as it
   was. Revision relations are ordered
   by dates, so they are cleared; claims and pages are stale until `claims` and `generate` run
   again. Declared replacements ([`claims`](claims.md)) come back at the next `claims` run, from the
   lineage manifest.

</details>

---

## Manual steps
<details>
<br>

The corpus date manifest `<sources>/_dates.jsonl` (or `EKG_CORPUS_DATES`) gives a document's date outright; a date there outranks every date read from the text. `--from-columns` writes it from a column of the corpus's tables. Stored `MANUAL` date candidates are kept by every redate.

</details>

---

## Failure modes
<details>
<br>

| What | Effect |
|---|---|
| A model call fails after its retries, the model's two readings (candidates in document order, then reversed) disagree, or none fits | The rule pick stays, at LOW confidence with `needs_review`. |
| A failure during `--apply` | The transaction rolls back; the store is unchanged. |
| No decoded text for a document | Its stored content dates are used. |

How to find each failure: [Auditing a run](running.md#10-auditing-a-run).

</details>

---

## Code
<details>
<br>

| File | Holds |
|---|---|
| `ekg/temporal/redate.py` | `redate`, the decision file, the diff |
| `ekg/temporal/resolve.py` | `resolve_valid_time`, `flags`, `judge_resolution` (shared with ingest) |
| `ekg/temporal/judge.py` | `LlmDateJudge` |
| `ekg/cli.py` (`_cmd_redate`) | the command |

</details>
