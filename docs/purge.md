# purge

> **Helper** · 🟩 rules · run on demand; never runs inside another command; calls no model

## What it does

Removes documents from the knowledge base, together with the knowledge that rested only on them.
Knowledge that other documents also support stays.

---

## Run it
<details>
<br>

```bash
uv run sagekg purge --project P                              # list the documents whose file is gone
uv run sagekg purge --project P --apply                      # remove them
uv run sagekg purge --project P --docs DOC[,DOC...]|@FILE [--apply]   # remove exactly these documents
```

| Flag | Default | What it does |
|---|---|---|
| `--docs DOC[,DOC...]\|@FILE` | every document whose file is gone | Purge exactly these documents, each a `doc_id` or a path relative to the corpus folder (`@FILE`: one per line). A name the KB does not hold stops the command with nothing purged. |
| `--apply` | off | Purge. Without it the command opens the store read-only, lists what would go and changes nothing. |
| `--allow-mass-purge` | off | Proceed when the purge removes more than half the knowledge base's documents. |
| `--result-json FILE` | — | Write the outcome and the counts as JSON (schema `ekg-result/1`, see [`running.md`](running.md)). |
| `--sources DIR` · `--data DIR` · `--profile NAME\|FILE` | the `EKG_PROJECT_<NAME>_*` variables | The project's corpus folder, data folder and profile; each wins over its variable. |

A document whose file is gone counts only if no other file claims it as a move (the
[`rebind`](rebind.md) rule): a moved file is never purged. A named document whose file is still in
the corpus folder is flagged, because the next `decode` adds it back as a new document unless the
file is deleted or excluded (`--exclude`).

After a purge, run `sagekg claims` and then `sagekg generate` to rebuild the knowledge the purged
documents shared with others.

A purged document's line in the lineage manifest ([`claims`](claims.md)) stays; `claims` then warns that
the pair waits. Delete the line to retire the declaration.

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes |
|---|---|
| the corpus folder, `sources`, `source_rebinds`, the documents' notes and their entity links | deletes, per document: its notes with their links, vectors, edges and date rows; its `sources`, `journal`, `source_lineage` and `source_rebinds` rows; its decoded text file (`.md`, or `.txt` under `--to-txt`) |
| | deletes, per entity left with no notes: its claims, its page, its `claims_input` row and its claims and generate `journal` rows |

</details>

---

## How it works
<details>
<br>

1. **Choose the documents**: `--docs`, or every document whose file is gone and not moved.
2. **Refuse** an empty corpus folder or a mass purge (exit 4, on a dry run too).
3. **Purge each document in one transaction:** its notes and records, then each entity its notes
   referred to:

   | The entity after the purge | Its claims and page |
   |---|---|
   | has notes from other documents | stay, and go stale: the claims stage sees the notes changed |
   | has no notes left | are removed; nothing remains to rebuild them from |

   The entity row itself stays, so a later document that names it gets the same id.
4. **Delete the decoded text file.**

Claims and pages that cited the purged notes keep those evidence links until they are rebuilt;
[`lint`](lint.md) also repairs any that remain.

</details>

---

## Manual steps
<details>
<br>

The command is the manual step: without `--apply` it lists what would be removed and changes nothing.

</details>

---

## Failure modes
<details>
<br>

| Message | Meaning |
|---|---|
| `purge: the corpus folder … has no documents; is it mounted?` | exit 4; mount the corpus folder |
| `purge: N of M documents are more than half the knowledge base …` | exit 4; check the corpus folder, or add `--allow-mass-purge` |
| `purge: N name(s) are not documents in this KB …` | exit 4; check each `doc_id` or path |

A stop part way leaves each document either fully purged or untouched. Running the same command
again purges the rest.

How to find each failure: [Auditing a run](running.md#10-auditing-a-run).

</details>

---

## Code
<details>
<br>

| Module | Responsibility |
|---|---|
| `ekg/purge.py` | choosing the documents, and purging them with the knowledge that rested on them |
| `ekg/store/sqlite_store.py` (`purge_source`, `doc_note_refs`) | one document's rows |
| `ekg/rebind/plan.py` (`plan_rebinds`) | which missing files are moves, not deletions |

</details>
