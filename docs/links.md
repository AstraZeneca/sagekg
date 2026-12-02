# links

> **Helper** · 🟩 rules · run `sagekg links` on demand; calls no model

## What it does

Gives each document a link back to where it came from: the press release a feed row cites, the
Box file a PDF was synced from, the registry record a JSON export describes. A note's provenance
otherwise ends at the corpus file. The link reaches the reader in the query Sources footer, the
report and the markdown export.

The corpus producer writes them next to the corpus in a **link manifest**, `<sources>/_links.jsonl`,
and the engine reads it whenever decode, ingest or rebind registers a document. `sagekg links` sets them on a
store whose documents are already registered, and can write the manifest from named columns.

---

## The manifest
<details>
<br>

One JSON object per line, one line per document:

```json
{"rel_path": "alerts/A-123.csv",
 "url": "https://www.fda.gov/news-events/…",
 "links": {"press release": ["https://www.fda.gov/news-events/…"],
           "record page":   ["https://intel.example/record/123"],
           "attachments":   [{"url": "https://box.example/f/9", "name": "deck.pdf"}]}}
```

| Field | Required | Meaning |
|---|---|---|
| `rel_path` | yes | The document's path relative to the corpus folder, as `decode` sees it. |
| `url` | no | The one link to cite. Without it, the first link of the first role. |
| `links` | no | Every link, by a role the producer names. A link is a URL string or `{url, name}`. |

Only `http` and `https` links are kept. A line naming no document or no web link is skipped and
counted. A later line for the same document wins. A missing or unreadable manifest gives every document no links; it never stops a
stage.

</details>

---

## Run it
<details>
<br>

```bash
uv run sagekg links --project P                                    # report what would change
uv run sagekg links --project P --apply                            # set the links in place
uv run sagekg links --project P --from-columns SOURCELINK,CITELINEURL,ATTACHMENTS --apply
```

| Flag | Default | What it does |
|---|---|---|
| `--apply` | off | Set the links. Without it the command reports what would change and changes nothing. |
| `--from-columns COL[,COL...]` | — | First write the manifest from these columns of the corpus's tabular documents (CSV, Excel), every row. A cell may hold a URL, text with URLs, or JSON (a list, an object with a URL field, JSON encoded more than once). The column order is the citation order; each column becomes a role. |
| `--force` | off | With `--from-columns`, replace an existing manifest; without it an existing one is kept. |
| `--clear-unlisted` | off | Clear the links of registered documents the manifest does not list. |
| `--result-json FILE` | — | Write the outcome and the counts as JSON (schema `ekg-result/1`, see [`running.md`](running.md)). |
| `--sources DIR` · `--data DIR` · `--profile NAME\|FILE` | the `EKG_PROJECT_<NAME>_*` variables | The project's corpus folder, data folder and profile; each wins over its variable. |

Excel needs the `spreadsheet` extra.

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes |
|---|---|
| `<sources>/_links.jsonl`; with `--from-columns`, the corpus's CSV and Excel files | with `--from-columns`, `<sources>/_links.jsonl`; with `--apply`, `sources.source_url` and `sources.source_links` |

</details>

---

## How it works
<details>
<br>

1. Read the manifest and every registered document.
2. For each document the manifest lists, compare its links with the stored ones; list the
   differences. A listed path that is not a registered document is reported (not decoded yet, or a
   typo). An unlisted document keeps its links unless `--clear-unlisted`.
3. With `--apply`, update `source_url` and `source_links` in one transaction. Nothing else
   changes, so nothing goes stale.

</details>

---

## Manual steps
<details>
<br>

The links manifest is the manual input: whoever produces the corpus writes it (see [The manifest](#the-manifest)).

</details>

---

## Failure modes
<details>
<br>

| What | Effect |
|---|---|
| No manifest | `links: no link manifest …; nothing to do`; documents keep the links they have. |
| An unreadable manifest line | Skipped and counted in the report. |
| `--from-columns` with an existing manifest | Refused (exit 4) unless `--force`. |
| A file `--from-columns` cannot read | Counted as unreadable; the manifest is written without it. |

How to find each failure: [Auditing a run](running.md#10-auditing-a-run).

</details>

---

## Code
<details>
<br>

| File | Holds |
|---|---|
| `ekg/decode/source_links.py` | the manifest reader (`links_for`, called by `mint_source`), the cell reader, `write_manifest_from_columns` |
| `ekg/links.py` | `plan_links`, `apply_links` |
| `ekg/store/sqlite_store.py` | the `source_url` / `source_links` columns, `set_source_links` |

</details>
