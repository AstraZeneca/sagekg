# query

> **Read path** · 🟦 LLM + 🟩 rules · reads the built store · next → [`export`](export.md)

## What it does

Answers a question from the built store, with citations, behind five guardrail layers.
`--file-back` saves the answer as derived knowledge.

---

## Run it
<details>
<br>

```bash
uv run sagekg query --project P [--data DIR] "QUESTION" [--file-back] [--no-guard] [--record-state] [--search-only] [--log-file F]
```

| Flag | Default | Effect |
|---|---|---|
| `--file-back` | off | Save the answer as node `answer_<sha1(question)[:12]>`, stamped with the version of the profile the store was built with. |
| `--no-guard` | off | Skip the guardrails; plain answer. |
| `--record-state` | off | For each identifier the question names, add that record's current claims from its latest document (step 3). |
| `--search-only` | off | Print the top 20 retrieval hits as `score  node_id  title`; no LLM. |

Semantic retrieval is on when `EKG_EMBED_MODEL` is set and the store holds vectors
([running.md](running.md)); each question then costs one embedding call.

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes (only with `--file-back`) |
|---|---|
| `nodes_fts`, `node_vectors`, `nodes`, `edges`, `sources`, `source_lineage`, `source_inventory_mentions`, `doc_fts` | `nodes`: tier `derived`, type `page`, `prompt_version` `answer@1` |
| | `edges`: `derived_from` answer → the **primary notes** it used |

</details>

---

## How it works
<details>
<br>

1. **Terms**: the question's rare words (each in at most 30 % of nodes), led by the names of
   entities it mentions.
2. **Retrieve** 8 hits, pages first, by keyword search; with vectors, also by semantic search, and
   the two rankings are merged.
3. **Assemble context**: the named entities' pages and relevant claims, the hits, and claims that
   supersede or contradict them. Each item carries a `SOURCE:` card and a `STATUS:` label
   (`SUPERSEDED`, `NOT IN THE LATEST DOCUMENT`, `FROM A SUPERSEDED REVISION`, `CONTESTED`); a
   claim quotes up to 3 of its notes.
   A name the question uses that only a document's names list holds (a title slide, a header), or
   a value of its metadata ([`profile.md`](profile.md) `source_metadata_fields`), adds up to 3 of
   its documents' best notes, direct documents first, then newest. Each such item starts with a
   `NAMES:` or `METADATA:` line. A year beside the name must match; a name in more than
   max(5, 1 %) of documents adds one note with a count line instead. If the store has no names
   lists, run `lint` once first. Names are matched as `normalize_surface` keys, so "HER2-" and
   "HER2" meet.
4. **Evidence gate**: if no question term is in the context and no node's semantic score
   stands out from the rest, answer "The SAGE knowledge base contains no evidence to answer this."
   with no model call.
5. **Grounded answer** (`EKG_MODEL_QUERY`): context only, `[n]` citation on every factual
   sentence, no number, name or date that is not in the cited item.
6. **Verify** (`EKG_MODEL_QUERY_VERIFY`, else `EKG_MODEL_QUERY`): each sentence is `GROUNDED` / `UNSUPPORTED` /
   `CONTRADICTED`. Below 50 % grounded → refuse with the measured percentage.
7. **Number check**: each number must appear within 240 characters of the claim's terms in a cited
   body; failures lose their citation and add a provenance warning.
8. **Footer**: `Sources (cited):`, one entry per citation `[k]` in the answer, in order: a cited note
   gives `filename [doc_id] (p. …)` and `<url>` when the document has a web link
   ([`links.md`](links.md)); a cited claim or page gives up to four of the documents it was built
   from and how many there are. Copies of one file show `· N copies`; a citation whose figures the
   number check did not find is marked `⚠ figures not found in its source`; a last line counts
   everything the answer rests on. An answer with no `[k]` markers lists every document it rests
   on instead.

</details>

---

## Manual steps
<details>
<br>

None.

</details>

---

## Failure modes
<details>
<br>

The evidence-gate and verify refusals above.

</details>

---

## Code
<details>
<br>

`ekg/query/query.py` (retrieval, context, file-back, staleness), `ekg/query/guardrails.py` (the guardrails),
`ekg/embed.py` (the embedding client and the write-time hook).

</details>
