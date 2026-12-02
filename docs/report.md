# report

> **Helper** · 🟩 rules (one model call for the Contents reading) · reads a store, never writes it

## What it does

Writes one HTML page that shows what is inside a knowledge base, one section per stage (decode,
profile, ingest, resolve, harmonize, claims, generate, lint). Each section gives a plain sentence,
a few headline numbers, a chart and a small table of totals: metrics only, never individual records. A stage that has not run yet
says so.

---

## Run it
<details>
<br>

```bash
uv run sagekg report --project P [--out FILE]
uv run sagekg report --store PATH [--out FILE]   # any store file, e.g. a running build's snapshot
uv run sagekg report --project P --prices rates.json  # cost at your provider's rates
uv run sagekg report --project P --interpret      # add the Contents tab's model-written reading
```

The page goes to `report.html` beside the store unless `--out` names another file. It is
self-contained: no script, no network, prints cleanly. `sagekg run` and every stage command also
rewrite it when they finish (`--no-report` skips that), so it always shows the latest build.

The cost panel shows cost by stage and by model, with the stages each model served. The engine
holds no prices: `--prices FILE` names a JSON file of them, or `EKG_PRICES` does for every report,
including the one a stage writes when it ends. Without one, tokens are counted and nothing is
priced. Prices are in US dollars per million tokens. A row is
`"model-id-substring": {"input": …, "output": …, "cache_read": …, "cache_write": …}` or
`[input, output]`; the longest key found in a model's id wins, and keys starting with `_` are notes.
A model with no row, or with cache tokens and no cache price, shows tokens but no dollars. The cost
tab lists the rates it used.

```json
{"model-name": {"input": 2.00, "output": 8.00, "cache_read": 0.20, "cache_write": 2.50}}
```

The Contents tab's reading is up to 6 numbered takeaways that one call on `EKG_MODEL_REPORT`
writes from the grid's counts and type names only, with no tools; the tab marks it model-written.
A stage command's report asks for it once resolve has run; `sagekg report` only with `--interpret`.
It is saved in `report_reading.json` beside the page and reused while the grid is unchanged, so a
rebuild costs nothing until the counts move (each ingest batch after resolve moves them). Its
tokens are not in the cost tab. Without the variable, or if the call fails, the tab says why in one
line and the rest of the page is unchanged.

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes |
|---|---|
| the store (opened read-only), the bound profile, the decoded-text directory's sizes | the HTML file; `report_reading.json` with the reading |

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
| `ekg/report/gather.py` | the numbers for each section |
| `ekg/report/render.py` | the HTML page and its charts |
| `ekg/store/sqlite_store.py` (`open_read_only`) | opening a store without changing it |

</details>
