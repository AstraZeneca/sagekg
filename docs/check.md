# check

> **Helper** · 🟩 rules · runs automatically before every run; spends nothing but one short call per model

## What it does

Checks that everything a run needs is in place before any stage starts, and lists every problem
at once. It checks only what the requested stages need: a decode-only run needs no profile and no
model.

---

## Run it
<details>
<br>

```bash
uv run sagekg check --project P [--through STAGE] [--no-model-check] [--no-ocr] [--allow-missing-vocab]
```

`sagekg run` and every stage command run the same checks first and stop if one fails;
`--no-preflight` skips them.

</details>

---

## What it checks
<details>
<br>

| Item | Problem if |
|---|---|
| corpus folder | it does not exist (empty is a warning) |
| data folder | it is not writable |
| profile | it is not bound or not readable, for stages that read it |
| vocabularies (resolve) | a name is unknown, a file is missing from `EKG_VOCAB_DIR`, or a file does not start like its format; `--allow-missing-vocab` makes these warnings |
| `claude` CLI, `CLAUDE_SETTINGS` | the CLI is not on `PATH`, or the settings file is not readable JSON |
| models | a model id the stages use does not answer one short prompt |
| embeddings | `EKG_EMBED_MODEL` is set and the endpoint does not answer |
| OCR | Tesseract is missing and the corpus has PDFs or images (a warning) |

</details>

---

## Manual steps
<details>
<br>

None.

</details>

---

## Code
<details>
<br>

| Module | Responsibility |
|---|---|
| `ekg/orchestrate/preflight.py` | the checks and their wording |
| `ekg/cli.py` (`_run_preflight`, `_cmd_check`) | running them before stages, and the `check` command |

</details>
