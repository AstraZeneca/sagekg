# rebind

> **Helper** · 🟩 rules · runs automatically at the head of [`decode`](decode.md) and [`ingest`](ingest.md)

## What it does

Keeps a moved file's identity. A document's id is its path, so without rebind a moved file would
arrive as a new document and be decoded and ingested again.

---

## Run it
<details>
<br>

```bash
uv run sagekg rebind --project P [--filter RE] [--exclude RE] [--limit N]           # what would change
uv run sagekg rebind --project P --apply                                              # carry them over
uv run sagekg rebind --project P --review [N] | --export-reviews F | --apply-reviews F
```

Without `--apply` the command opens the store read-only and lists the moves it would make and the
ones that need a ruling; it changes nothing. With `--apply` it carries the moved documents over and
puts the ones that need a ruling in the review queue. `--apply-reviews F` is itself the decision.

`--no-rebind` skips it inside decode and ingest.

A document whose file is gone and that no other file claims is reported as vanished, and its
knowledge stays in the KB; [`purge`](purge.md) removes it.

Lineage manifest lines ([`claims`](claims.md)) that name the old path still apply.

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes |
|---|---|
| the corpus, `sources`, `source_rebinds` | `source_rebinds` (`pending` / `done` / `rejected`) |
| | on rebind: `sources`, `nodes` (`doc_id`, provenance), date tables, `journal`, `source_lineage`; the decoded text file is renamed |

</details>

---

## How it works
<details>
<br>

1. Rebinds automatically only when all four hold: identical bytes, old path gone, exactly one
   claimant, same top-level folder.
2. Anything else is stored `pending` with its reason: `two_claimants`, `folder_changed` or
   `bytes_changed` (same filename, different bytes). A vanished file with no claimant is reported.

</details>

---

## Manual steps
<details>
<br>

TSV `decision`: `rebind` (carry the identity over) or `new` (treat as a new document; recorded
`rejected`).

</details>

---

## Failure modes
<details>
<br>

Inside decode/ingest every error is caught and logged as `rebind check skipped (…)`. The bare
command raises. Re-applying a ruled row warns `no pending rebind`.

</details>

---

## Code
<details>
<br>

`ekg/rebind/plan.py` (the rule), `apply.py` (the move), `review.py` (the queue);
`SqliteStore.rebind_doc`.

</details>
