# Running the pipeline

The runbook: set up, configure a project, build its knowledge base, then query it. Every command is
scoped to one **project** (`--project <name>`), and every stage can be resumed: re-running a stage
skips work already done. On a new corpus, run a small smoke first (§8).

To see how the stages connect and what each one saves, open the [code map](code_map.html) (download it and open it in a browser).

## 1. Prerequisites
<details>
<br>

```bash
git clone https://github.com/AstraZeneca/sagekg.git && cd sagekg
uv sync   # from the repository root: creates .venv/ with the engine and every decoder
```

You need Python ≥ 3.12.2 and [`uv`](https://docs.astral.sh/uv/), which fetches the pinned Python
itself.

- **The `claude` CLI** on `PATH`. Every model call is a `claude -p` subprocess.
- **Provider settings**: a Claude Code settings file whose `env` block holds the model provider's
  endpoint and credentials; with an Anthropic API key, `{"env": {"ANTHROPIC_API_KEY": "<your-key>"}}`
  is enough. Keep it outside the repository. Name it with
  `CLAUDE_SETTINGS`; when unset, `sagekg` passes `~/.claude/settings.json` if it exists.
- **Tesseract OCR** (optional) for scanned PDFs and images. Without it, decode with `--no-ocr`.
- **A corpus**: a directory of documents (PDF, PPTX, DOCX, XLSX/XLSM/CSV, TXT, MD, HTML, JSON,
  and JPG/PNG/TIFF/BMP images).
- **Vocabulary files** (only if the profile uses vocabularies): one folder named by
  `EKG_VOCAB_DIR`, holding the files the profile's `resolvers` name. The built-ins (MONDO, HGNC,
  ChEMBL, ROR, used by `drug_regulatory_review`) come from `sagekg vocab fetch`; your own
  lists are files you place there (§2).

</details>

---

## 2. Configure a project
<details>
<br>

Start from `.env_example` and put everything in `.env`: `CLAUDE_SETTINGS`, `EKG_VOCAB_DIR`, the `EKG_MODEL_*` ids (§7),
and one block per project:

```bash
EKG_DATA_DIR=./data/kb                             # KBs: data/kb/<project>/store.sqlite
EKG_VOCAB_DIR=${HOME}/path/to/vocabularies         # vocabulary files the profile names (if it uses any)
EKG_PROJECT_SMOKE_SOURCES=${HOME}/path/to/corpus   # the project's input documents
EKG_PROJECT_SMOKE_PROFILE=drug_regulatory_review   # required: a shelf name, or a path to a .json
```

Every build command that takes `--project` also takes the corpus, data folder and profile as
arguments, which win over the variables (`query` and `export` read only the store and take `--data`
only):

| What | Argument | Env var | Fallback |
|---|---|---|---|
| corpus dir | `--sources DIR` | `EKG_PROJECT_<NAME>_SOURCES` or `EKG_SOURCES_DIR` | `$EKG_DATA_DIR/<name>/source` |
| store/data dir | `--data DIR` | `EKG_PROJECT_<NAME>_DATA` | `$EKG_DATA_DIR/<name>` |
| domain profile | `--profile NAME\|FILE` | `EKG_PROJECT_<NAME>_PROFILE` | **none — required** |

The profile is **either** a shelf name (`drug_regulatory_review`, in `ekg/profiles/`) **or a path to a profile `.json`**. A path is how you bind a profile measured
against your corpus; `profile-emit --project` writes it to `<data_dir>/profile/`, beside the store:

```bash
EKG_PROJECT_SMOKE_PROFILE=drug_regulatory_review
EKG_PROJECT_ACME_PROFILE=${EKG_DATA_DIR}/acme/profile/acme_documents@a1-12db82382025.json
```

A `.json` suffix means a path. There is **no default profile**: the engine is domain-blind, and a
default would bind the wrong vocabulary and produce plausible but wrong knowledge with no error.
An unset variable, an unknown name and an unreadable path all stop the run with a message. To
measure a profile for a domain no shelf profile covers, see [§9](#9-measure-a-profile-for-a-new-domain).

**Vocabularies.** The profile's `resolvers` bind each entity type to a list, or to none:

```jsonc
{"entity_type": "indication", "vocabulary": "mondo"}            // a built-in: sagekg vocab fetch mondo
{"entity_type": "instrument", "vocabulary": "instruments.csv"}  // your own file in EKG_VOCAB_DIR
{"entity_type": "trial",      "vocabulary": "alias"}            // no list: names kept as written
```

For the file format, see [`resolve.md`](resolve.md#vocabularies). An entity type with no row uses no list.

Projects never share knowledge; they can share only profiles.

</details>

---

## 3. Run the pipeline
<details>
<br>

One command builds the knowledge base:

```bash
uv run sagekg run --project smoke --workers 8
```

It first checks that everything the run needs is in place, and stops before any work if not
(`sagekg check` runs the same checks on their own; `--no-preflight` skips them). Then it runs the
setup path (decode → profile) and the build path (ingest → resolve → harmonize → claims →
generate), in that order, and prints one result line per stage. It ends by rewriting
`report.html` beside the store (`--no-report` skips it). Every stage command does the same check
before and report after. `--through <stage>` stops
after a stage:
`--through decode` is a decode-only pass (no LLM, no profile needed), and `--through lint` adds the
maintenance pass as a last stage. `profile` does nothing when the project already binds one; for a
project without one it measures a profile and stops at its expert gate (§9).

**Bounding a test run.** `run`, `decode` and `ingest` take `--filter <regex>` and `--exclude <regex>`
(matched with `re.search` on each path *relative to* the corpus root, so `2026` matches a substring;
`--exclude` applies after `--filter`) and `--limit N` (the first N matches). Each prints its count.
For example, an 80-document smoke from the 2026 files:

```bash
uv run sagekg run --project smoke --filter 2026 --limit 80 --workers 8
```

**The eight stages** (two setup, six build). `--through` can name each of them, and each runs on
its own to redo just one (idempotent; it resumes from the store):

```bash
uv run sagekg decode    --project smoke --workers 8   # documents → decoded_text/md/<doc_id>.md (no LLM, no profile needed)
uv run sagekg profile   --project smoke --workers 8   # measure a profile for this corpus; stops at the expert gate
uv run sagekg ingest    --project smoke --workers 8   # decoded text → classify → extract → load notes
uv run sagekg resolve   --project smoke --workers 8   # canonicalize entity mentions against the vocabularies
uv run sagekg harmonize --project smoke --workers 8   # merge duplicate entities (--dry-run = propose only; --no-llm = guard only)
uv run sagekg claims    --project smoke --workers 8   # cluster notes → claims + evidence edges (incremental)
uv run sagekg generate  --project smoke --workers 8   # cited prose pages, sharded by entity
uv run sagekg lint      --project smoke --workers 8   # maintenance: stale sweep, recompute, purge/regenerate, fill vectors
```

**A document that replaces another.** Write the pair in the corpus's lineage manifest, then run the
pipeline on the new file (`--filter`); what only the old document states then shows as last seen,
not current. See [`claims`](claims.md) (Declared replacements).

**Exit codes.** Every stage command, and `run`, exits with one of:

| Code | Meaning |
|---|---|
| 0 | Finished. Quarantined documents and failed units are in the result line, not in the code. |
| 1 | Refused: the command declined rows it was given (an approval it could not apply, a purge it would not run). The result line names them. |
| 2 | Usage error: an unknown or missing argument, or flags that do not go together. Also a refused profile command (`STAGE 3 STOPPED`, `EMISSION REFUSED`). |
| 3 | The systemic-failure breaker stopped the stage after repeated failures (e.g. the model provider is unreachable). Re-run when the cause is fixed; finished work is kept. |
| 4 | The run cannot proceed as configured: no profile bound, a declared vocabulary that did not load, a failed preflight, `--to-txt` on a store whose decoded text is `.md`. The message is on stderr; retrying will not help. |
| 143 / 130 | Stopped by SIGTERM (a cancelled job) / Ctrl-C. Running `claude` calls end first; finished work is kept. |

`--result-json FILE` on any stage command, `run`, `purge`, `redate`, `rebind` or `export` writes
the outcome as JSON for a scheduler (§10).

**Helpers, not stages.** `--through` cannot name these; run one when you need it:

```bash
uv run sagekg check  --project smoke                  # what a run needs, and whether it is in place
uv run sagekg vocab  list | fetch NAMES               # the built-in vocabularies
uv run sagekg rebind --project smoke                  # the moved-file check (§4); decode and ingest already run it first
uv run sagekg purge  --project smoke [--apply]        # remove deleted documents and the knowledge only they supported
uv run sagekg report --project smoke                  # one HTML page showing what is inside the knowledge base
uv run sagekg inventory /path/to/corpus [--name NAME]  # one HTML page showing what is under a source folder
uv run sagekg decode --project smoke --review         # the decode-quality queue (§5)
uv run sagekg query  --project smoke "overall survival" --search-only   # the retrieval hits only, no LLM
uv run sagekg query  --project smoke "..." --file-back            # ask the store; save the answer (§6)
uv run sagekg export --project smoke --out DIR        # Obsidian markdown export
uv run sagekg profile-measure|decide|assemble|emit    # the profile stage's granular entry points (§9)
uv run sagekg profile-fit|knobs|verify                # profile diagnostics
```

</details>

---

## 4. Large runs
<details>
<br>

**Flags that matter at scale.** `run` and `ingest` take all of these; `decode` takes the first five.

| Flag | Default | What it does |
|---|---|---|
| `--workers N` | 1 | Parallel workers. `run` uses N for every stage. The real ceiling is the model provider's concurrency and tokens-per-minute quota, not local cores. |
| `--decode-timeout S` | 600 | Seconds before a decode subprocess is killed; the document is quarantined as `decode_timeout`. Large OCR'd PDFs can need hours. |
| `--no-ocr` | off | Read only the PDF text layer. Fast, but decode quarantines scanned PDFs as `empty_text`. |
| `--no-rebind` | off | Skip the moved-file check. |
| `--run-label L` | UTC timestamp | Names the pass for token and cost accounting. Reuse the label on a resume so its usage adds to the same pass. |
| `--llm-retry S` | 120 | Base seconds of retry backoff after a transient failure (throttling, timeout, overload, dropped connection). Also `EKG_RETRY_BACKOFF_S`. |
| `--llm-timeout S` | 900 | Seconds one model call may take before it is killed and retried. Also `EKG_LLM_TIMEOUT_S`. |
| `--allow-missing-vocab` | off | Let resolve run when a vocabulary the profile declares failed to load. Those entity types are then resolved by alias only, as if the profile named `alias`. Without the flag, resolve stops with an error. |

**Resuming.** Re-run the same command. Each stage skips what the store says is done, so a resumed
run decodes nothing already decoded and extracts nothing already extracted. A document quarantined
in ingest (for example `transient_exhausted` after its retries ran out) has no notes, so the next
ingest pass tries it again.

**Decode once.** `decode` is the only stage that decodes; `ingest` quarantines a document whose
text is missing or stale (`no_decoded_text` / `stale_decoded_text`). Name the text location once
and every later pass finds it:

```bash
uv run sagekg decode --project smoke --out /big/disk/smoke   # say WHERE once — the store records it
uv run sagekg decode --project smoke                         # a later top-up writes to the same directory
uv run sagekg run    --project smoke --through lint          # so does the whole pipeline
```

**When the corpus is reorganised**, `decode` and `ingest` first run the `sagekg rebind` check, so
a moved file keeps its identity and is not decoded twice; see [`rebind.md`](rebind.md).

**Output: stdout for the result, `--log-file` / `--verbose` for the progress.** stdout carries one
result line per stage (counts, paths, digests) and always prints. `ingest`'s line, for example, is
`ingested N / skipped M / quarantined K (reasons)`. The progress narrative (which document, which
cluster, how far through) is logging at INFO. `--log-file FILE` appends it there, timestamped;
`--verbose` also shows it on the terminal. A bad document never stalls the run: it is quarantined
with a reason code and the rest continue.

```bash
uv run sagekg run --project smoke --through lint --workers 8 --log-file run.log   # record it
uv run sagekg run --project smoke --through lint --workers 8 --verbose            # watch it
```

</details>

---

## 5. Review queues
<details>
<br>

Three commands keep a human review queue, and all three use the same flags: `--review` lists the
queue and decides nothing, `--export-reviews FILE` writes it to an editable TSV, and
`--apply-reviews FILE` applies the edited file.

| Queue | Decisions in the TSV | Extra |
|---|---|---|
| `harmonize`: merges the guard or confidence held back | `approve` · `reject` · `skip` | `--review 25 high` filters by count and confidence; `--approve KEY` / `--reject KEY` decide one cluster. After approving, re-run `claims` (and `lint`). |
| `decode`: documents quarantined for decode quality | `keep` · `drop` · `reprocess` | `reprocess` re-decodes the document on the next run |
| `rebind`: moves the check would not decide alone | `rebind` · `new` | A `new` is remembered and never asked again |

To merge two entities harmonize never proposed, name them in a TSV and pass
`harmonize --merge-file F` (a dry run), then add `--apply` ([`harmonize.md`](harmonize.md#manual-merge)).

</details>

---

## 6. Query
<details>
<br>

```bash
uv run sagekg query --project smoke "What is the TRIAL-1 hazard ratio?" --file-back
```

Retrieval is keyword search over the stored prose. With `EKG_EMBED_MODEL` set, it is hybrid:
every stage that writes a node also writes its embedding, and query fuses the keyword and vector
rankings (see [`query.md`](query.md)). Unset, it is keyword-only; the variables are in
`.env_example`.

A store built with embedding off gets its vectors from `sagekg lint`.

Hallucination guardrails are on by default: the answer may only use the retrieved provenance,
and a second model call (`EKG_MODEL_QUERY_VERIFY`, else `EKG_MODEL_QUERY`) checks its grounding
and citations. `--no-guard` turns them off. With `--file-back`, the answer is saved as a
**derived** page whose provenance points at the **primary notes** it used, so a later change to
those notes marks it stale. Later questions can retrieve the saved answer, so the store grows with
use.

Export the pages for a human tool (Obsidian):

```bash
uv run sagekg export --project smoke --out ./export
```

</details>

---

## 7. Models
<details>
<br>

The engine ships no model ids: `.env` sets one per stage, in the form your provider accepts. A
stage whose id is unset stops at the check before the run and names the variable to set.

| Variable | Used by |
|---|---|
| `EKG_MODEL_PROFILE` | `profile` |
| `EKG_MODEL_INGEST` | `ingest`: notes, and page images when a genre asks for them |
| `EKG_MODEL_RESOLVE` | `resolve` |
| `EKG_MODEL_HARMONIZE` | `harmonize`, and source lineage in `claims` |
| `EKG_MODEL_CLAIMS` | `claims`, and the claims `lint` rebuilds |
| `EKG_MODEL_GENERATE` | `generate`, and the pages `lint` rebuilds |
| `EKG_MODEL_QUERY` | `query` answers |
| `EKG_MODEL_REPORT` | the report's Contents reading, once resolve has run; without it the report has no reading |
| `EKG_MODEL_INGEST_CLASSIFY` (optional) | ingest's genre and date call; else `EKG_MODEL_INGEST` |
| `EKG_MODEL_QUERY_VERIFY` (optional) | query's check that the answer rests on its sources; else `EKG_MODEL_QUERY` |

`lint` has no model of its own: its rebuilds use the claims, harmonize and generate models, and it
fills a document's missing names (ingest step 8) with the ingest model.

</details>

---

## 8. First smoke on a new corpus
<details>
<br>

Before a large run, point a project at a ~50-document sample with mixed genres and run §3 and §6
against the live model provider. A smoke catches provider and credential wiring, missing vocabulary
files, prompt-output and parsing failures, and gives real per-stage timings to size the large run.
The deterministic equivalent, with no model calls, is `uv run python scripts/verify.py`.

</details>

---

## 9. Measure a profile for a new domain
<details>
<br>

`EKG_PROJECT_<NAME>_PROFILE` needs a profile. For a corpus
none of the shelf profiles covers, the **profile adaptation assay** (`ekg/adapt/`) measures one against the
corpus itself and emits the `.json` that §2 binds. `sagekg run --through profile` (or `sagekg profile`)
runs the whole chain and stops at the expert gate; answer it with `--apply-reviews FILE` and the
chain continues. The four granular commands below do the same, step by step. Each writes an
artefact that carries the previous one's digest:

```bash
uv run sagekg profile-measure  --project acme --out runs/acme
uv run sagekg profile-decide   --measurables runs/acme/measurables.json --review
uv run sagekg profile-decide   --measurables runs/acme/measurables.json \
    --export-reviews runs/acme/answers.template.json
cp runs/acme/answers.template.json runs/acme/answers.json    # then fill in a `value` per question
uv run sagekg profile-decide   --measurables runs/acme/measurables.json \
    --apply-reviews runs/acme/answers.json
uv run sagekg profile-assemble --measurables runs/acme/measurables.json \
    --rulings runs/acme/rulings.json
uv run sagekg profile-emit     --project acme --handoff runs/acme/handoff.json
```

`--project NAME` reads the corpus and the data folder from the project's variables. Without it,
name the corpus with `--folder DIR`, and the profile is emitted into the run directory instead.

`profile-measure` decodes again rather than reusing `decoded_text/`, so on a large PDF corpus it
pays decode twice; `--limit N` bounds it. It makes many paid model calls; pass `--cassette DIR` so
a re-run replays them.

**Where the profile lands.** `profile-emit` writes to `$EKG_PROJECT_<NAME>_DATA/profile/` with
`--project`, else to `<handoff dir>/profile`. It refuses if that directory already holds an emitted
profile, unless you pass `--out DIR`.

Then bind it (§2), add a `resolvers` row for each entity type that has a list (§2,
Vocabularies), and run the pipeline (§3):

```bash
EKG_PROJECT_ACME_PROFILE=${EKG_DATA_DIR}/acme/profile/acme_documents@a1-12db82382025.json
```

**When the corpus has grown**, `profile-fit` re-scores it with the bound profile and re-tests the
profile's declared cues. It makes no model calls, so it is cheap to run often:

```bash
uv run sagekg profile-fit --project acme \
    --profile ${EKG_DATA_DIR}/acme/profile/acme_documents@a1-12db82382025.json \
    --store ${EKG_DATA_DIR}/acme/store.sqlite
```

With `--store`, it also reads (never writes) what ingest quarantined, and reports how much of that
queue a profile change could admit.

**If the fit check says re-measure**, re-run the four `profile-*` commands with the same `--out`
directory: earlier answers that still apply carry forward, and only new questions are asked.

See [`profile.md`](profile.md) for the chain, the expert gate and the diagnostics.

</details>

---

## 10. Auditing a run
<details>
<br>

Every failed or quarantined unit (a document, mention, cluster, entity or page) is recorded in
five places, from the quickest to the fullest:

| Where | What it holds |
|---|---|
| The result line on stdout | `<stage>: …` counts, with the failures by kind, e.g. `(llm_error=3, model_refusal=1)` |
| `--log-file FILE` | timestamped (UTC) progress lines and one WARNING line per failed unit; `--debug` adds every unit |
| `--result-json FILE` | the outcome, exit code, per-stage counts and the journal rows the command wrote, by `stage/status:reason` |
| The `journal` table in `store.sqlite` | one row per unit and stage: `status`, `reason`, `error`, `attempts`, `updated_at` |
| `report.html` | each stage's failures, and what waits for a review |

For example, to count what did not finish, then list one stage's failures:

```bash
sqlite3 data/kb/smoke/store.sqlite \
  "SELECT stage, status, reason, COUNT(*) FROM journal WHERE status != 'ok' GROUP BY 1, 2, 3"
sqlite3 data/kb/smoke/store.sqlite \
  "SELECT doc_id, attempts, error FROM journal WHERE stage = 'claims' AND reason = 'llm_error'"
```

Re-running a stage retries its failed units. A unit that fails `EKG_MAX_UNIT_ATTEMPTS` runs in a row
(default 3) is parked: later runs skip it. To run parked entities again, name them with
`--entity-ids` (`claims`, `generate`). Exit codes are in §3.

</details>

---

## See also
<details>
<br>

- [`architecture.md`](architecture.md) — the ladder, the typed spine, tiers, the store.
- One doc per stage: [`decode`](decode.md) · [`profile`](profile.md) · [`ingest`](ingest.md) ·
  [`resolve`](resolve.md) · [`harmonize`](harmonize.md) · [`claims`](claims.md) ·
  [`generate`](generate.md) · [`lint`](lint.md).
- [`query.md`](query.md), [`export.md`](export.md) — the read path.
- [`rebind.md`](rebind.md) — the moved-file helper.
- [`purge.md`](purge.md) — removing documents from the knowledge base.
- [`report.md`](report.md) — the HTML page about what is inside the knowledge base.
- [`inventory.md`](inventory.md) — the HTML page about what is under a source folder.
- [`check.md`](check.md), [`vocab.md`](vocab.md) — the preflight check; the built-in vocabularies.

</details>
