# decode

> **Setup path · 1 of 2** · 🟩 rules · next → [`profile`](profile.md)

## What it does

Turns every file in the collection (PDFs, slides, spreadsheets, images, text) into plain text, once
per version of each file. It flags files whose text came out unusable, such as a scanned page with
no readable text, so a person can look at them. No AI model is involved.

---

## Run it
<details>
<br>

```bash
uv run sagekg decode --project P [flags]
```

| Flag | Default | Effect |
|---|---|---|
| `--workers N` | 1 | Parallel decodes. |
| `--filter RE` / `--exclude RE` | — | Keep / drop paths (relative to the corpus root) by `re.search`; exclude applies after filter. |
| `--limit N` | — | First N files in sorted order. |
| `--no-ocr` | off | PDF text layer only. Scanned PDFs then decode empty and the quality check tags them `empty_text`. |
| `--decode-timeout S` | 600 | Kill a decode subprocess after S seconds (`decode_timeout`). |
| `--out DIR` | recorded root | Write text to `DIR/decoded_text/md/`. The store records this root and later stages read from it; a later `--out` moves it. |
| `--to-txt` | off | Write `<doc_id>.txt` under `decoded_text/txt/` instead: the same markdown bytes, with a `.txt` extension. Refused on a store whose text is already `md`. |
| `--no-rebind` | off | Skip the moved-file check ([`rebind`](rebind.md)). |
| `--sources DIR` · `--data DIR` · `--profile NAME\|FILE` | the `EKG_PROJECT_<NAME>_*` variables | The project's corpus folder, data folder and profile; each wins over its variable. |
| `--run-label L` | `run-<UTC>` | Names this pass in the token and cost accounting; reuse it to resume a stopped run. |
| `--result-json FILE` | — | When the command ends, write its outcome, exit code, counts, the journal rows it wrote and its LLM usage to FILE as JSON. |
| `--rebuild` | off | Clear decode's record of the selected files, reviewed quality verdicts included, and decode them all again. |
| `--review [N]` · `--export-reviews F` · `--apply-reviews F` | — | The quality-check review queue (see Manual steps). |
| `--verbose` · `--log-file F` | off | Show the progress log on screen · append it, timestamped, to F. |

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes |
|---|---|
| the corpus (`EKG_PROJECT_<P>_SOURCES`), and its link manifest `_links.jsonl` when it has one | `<text_root>/<doc_id>.md` (`.txt` under `--to-txt`) |
| `sources`, `journal` (gigo rulings), `artefacts`, `source_rebinds` | `sources`; `journal` stages `dump_text`, `gigo`, `decode`; `artefacts` (kind `decoded_text`); `runs` |

Text root: `<data_dir>/decoded_text/md/` (`txt/` with `--to-txt`) unless `--out` names another.
The store records it and every later stage reads it from there.

**Remote corpora.** `EKG_PROJECT_<P>_SOURCES=rclone:<fs>` names a corpus on any rclone remote
(e.g. `rclone:box,root_folder_id=123456789:`). The remote listing gives each file's hash, so only
decode reads bytes: each file is fetched to `$EKG_SCRATCH_DIR`, decoded and deleted. `source_url`
defaults to the file's storage link when the link manifest names none. Run `decode` before
`profile`; `links --from-columns` does not work on a remote corpus.

</details>

---

## How it works
<details>
<br>

1. **Discover**: recursive, sorted, by extension — `.pdf .pptx .docx .xlsx .xlsm .csv .txt .md
   .markdown .html .htm .json .jpg .jpeg .png .tif .tiff .bmp`.
2. **Rebind check** runs first, so a moved file keeps its old identity.
3. **Identity**: the document's web links (`source_url`, `source_links`) come from the corpus's
   link manifest (see [`links.md`](links.md)); a document it does not list has none.
4. **Skip** if the `sources` row matches `(content_hash, decoder_version)` and the text file exists,
   or if the quality check parked or dropped this content hash.
5. **Decode**:

   | Format | Runs |
   |---|---|
   | PDF, images (always OCR) · PPTX · DOCX · XLSX/XLSM/CSV | subprocess, killed after `--decode-timeout` |
   | TXT/MD/HTML · JSON (`lws.text@1` · `lws.json@1`) | in-process |

   **Slide timelines.** A PPTX slide drawn as a Gantt chart also gets a `### Timeline: <slide
   title>` table, one row per bar, with start and end months read from the bar's position and a
   confidence, `high` or `low` (a `low` row says why). No model is involved.
6. **Quality check**, first match wins: `empty_text` (no meaningful text) → `decode_garbage`
   (U+FFFD or control characters ≥ 10 % of non-space text) → `near_empty_text` (a paged PDF averaging
   < 50 alphanumerics per page).
7. **Write** the text even when the quality check flags it; the flag only parks it for review. A
   re-decode of unchanged bytes keeps the document's date, genre and authority. If a file changed
   and changed back with no ingest between, run [`sagekg redate --apply`](redate.md) to restore them.
8. **Print** one coverage line: `decoded N / skipped N / quarantined N …`.

</details>

---

## Manual steps
<details>
<br>

The quality-check queue holds `journal` rows with stage `gigo`, status `quarantined`.

| Command | Does |
|---|---|
| `decode --review [N]` | Read-only: count per reason, first N items (default 10). |
| `decode --export-reviews F` | TSV: `doc_id, filename, rel_path, reason, detail, decision, note`. |
| `decode --apply-reviews F` | Apply each `decision`. |

| Decision | Effect |
|---|---|
| `keep` | ingest uses the text anyway (`reviewed_keep`) |
| `drop` | never ingested (`reviewed_drop`) |
| `reprocess` | clears the decode stamp; the next run decodes it again |
| blank / `skip` / `review` | stays pending |

A ruling applies only to the content hash it was made on.

</details>

---

## Failure modes
<details>
<br>

| Reason | Cause |
|---|---|
| `decode_timeout` | subprocess exceeded `--decode-timeout` |
| `decode_fail` | the decoder failed or is not installed |
| `error` | anything else, including an unreadable file |
| `fetch_failed` | a remote file did not arrive; nothing is written, so the next pass tries it again |
| `empty_text` · `decode_garbage` · `near_empty_text` | quality-check flags (stage `gigo`) |

A failed decode still registers a `sources` row and quarantines both `dump_text` and `gigo`.

How to find each failure: [Auditing a run](running.md#10-auditing-a-run).

</details>

---

## Code
<details>
<br>

| Module | Responsibility |
|---|---|
| `ekg/decode/__init__.py` | dispatch, `decoder_version_for` |
| `ekg/decode/formats.py` | subprocess decoders |
| `ekg/decode/text.py`, `json.py` | in-process decoders |
| `ekg/decode/source.py` | `doc_id`, hashing, `mint_source` |
| `ekg/decode/provider.py` | where the bytes are: local folder, or remote through rclone |
| `ekg/decode/artefact.py` | text layout, recorded root, `load_decoded` |
| `ekg/decoders/{pdf,pptx,docx,spreadsheet}/` | the `to-md` decoders (see their README) |
| `ekg/decoders/pptx/timeline.py` | Gantt timeline tables for PPTX slides |
| `ekg/gigo/assess.py`, `review.py` | quality check, review queue |
| `ekg/orchestrate/drivers.py` | `run_decode` |

</details>
