# resolve

> **Build path · 2 of 6** · 🟩 rules + 🟦 LLM for the tail · ← [`ingest`](ingest.md) · next → [`harmonize`](harmonize.md)

## What it does

Links every name the notes mention to a single entry for the real-world thing it means, so "ASA"
and "acetylsalicylic acid" point to the same drug. It looks names up in reference lists first,
such as drug or disease dictionaries, and asks an AI model only when a name is ambiguous or
abbreviated.

---

## Run it
<details>
<br>

```bash
uv run sagekg resolve --project P [flags]
```

| Flag | Default | Effect |
|---|---|---|
| `--workers N` | 1 | Precompute the LLM `expand` calls, and the per-mention checks of doubtful vocabulary hits, in parallel; the main loop stays serial. |
| `--allow-missing-vocab` | off | Run even if a declared vocabulary failed to load (its types fall back to the alias DB). |
| `--rebuild` | off | Delete every mention link, entity and alias, and resolve every mention again. |
| `--answers FILE` · `--apply` · `--entities-out FILE` | — | Link the mentions a person's answer file names; a dry run unless `--apply` ([Manual steps](#manual-steps)). Not with `--rebuild` or `--entity-ids`. |
| `--entity-ids ID[,ID...]\|@FILE` | — | Resolve again the mentions linked to these entities (`@FILE`: one id per line). Their note links, aliases and entity rows are deleted first; an entity left with no notes loses its claims and page. Unknown ids, and ids harmonize merged, are refused: run it before `harmonize`. Not with `--rebuild`. |
| `--sources DIR` · `--data DIR` · `--profile NAME\|FILE` | the `EKG_PROJECT_<NAME>_*` variables | The project's corpus folder, data folder and profile; each wins over its variable. |
| `--run-label L` | `run-<UTC>` | Names this pass in the token and cost accounting; reuse it to resume a stopped run. |
| `--result-json FILE` | — | When the command ends, write its outcome, exit code, counts, the journal rows it wrote and its LLM usage to FILE as JSON. |
| `--verbose` · `--log-file F` | off | Show the progress log on screen · append it, timestamped, to F. |

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes |
|---|---|
| `node_refs` without an `entity_id`; note bodies for context | `node_entity_refs` (`entity_id`, `resolution`, `resolver_provenance`) |
| `ekg/resolve/vocabularies.yaml` + files in `EKG_VOCAB_DIR` | `entities`, `aliases` |
| the profile's `resolvers` | `journal`, `llm_usage`, `stage_progress`, `runs` |

Parsed vocabularies are cached in `<data_dir>/vocab_cache/`, reused while newer than the source
file. A `rag` vocabulary's vectors (8 KB per label or synonym) are cached beside them and embedded
again when the vocabulary changes.

</details>

---

## Vocabularies
<details>
<br>

Each profile `resolvers` row binds an entity type to one of three things:

| `"vocabulary":` | Means | Search method |
|---|---|---|
| a built-in name: `mondo`, `hgnc`, `chembl`, `ror` | the registry entry in `ekg/resolve/vocabularies.yaml`; its file comes from [`sagekg vocab fetch`](vocab.md) | the registry's (a profile `strategy` that differs is an error) |
| a file with its suffix: `"instruments.csv"` | that file in `EKG_VOCAB_DIR`, no registry entry | the profile's `strategy` if set, else `tree` for a hierarchy or a list of up to 5,000 terms and `rag` for a larger flat list |
| `alias` | no list: names kept as written, duplicates merged by the alias DB and [`harmonize`](harmonize.md) | — |

Files are read by suffix: `.csv` and `.tsv` with columns `id,label,synonyms` (synonyms separated
by `|`; optional `parents`), `.obo`, and `.json` as a list of `{id, label, synonyms}` objects or
OBO-Graphs JSON.

The search methods: `tree` and `enum` match a name or synonym exactly, then by substring, then
fuzzily; `tree` also knows parents. `rag` finds the nearest names by spelling (character
trigrams), not by meaning.

</details>

---

## How it works
<details>
<br>

1. **Bind**: each profile `resolvers` row maps an entity type to a vocabulary (see above).
   A type whose vocabulary did not load stops the run (unless `--allow-missing-vocab`);
   [`sagekg check`](check.md) reports this before any stage starts.
2. **Worklist**: mentions with no `entity_id`, minus parked ones. A mention that only names its
   kind ("the trial" for a `clinical_trial`) is a pointer, not a name: it is left unresolved and
   no entity is minted for it; its note anchors on its document's subject ([`claims`](claims.md)).
3. **Alias DB first**: one candidate → method `alias`; several → ambiguous (step 6).
4. **Controlled vocabulary** (no alias candidate): accept a label-exact, synonym-exact or close
   fuzzy match among the top 5; a surface of 3 characters or fewer that matches only a synonym is
   rejected and goes to step 5. One hit is linked (`enum` / `tree` / `rag`) and learned as an
   entity + alias. With a model configured, risky hits (short surfaces, loose fuzzy matches, `rag`
   synonym-only hits) go to the LLM `disambiguate` call instead; its pick is linked as `llm` and
   not learned, and "none" goes to step 5.
5. **No hit**: the LLM `expand`s the surface (e.g. an abbreviation) and the search repeats,
   exact-only. Still nothing → a new entity from the expanded name, method `llm`.
6. **Ambiguous**: the LLM `disambiguate`s with the note body and sibling surfaces. Failing that,
   the mention stays unresolved (`ambiguous`).
7. **Open-ended types** (no vocabulary): the alias DB mints one entity per distinct name;
   [`harmonize`](harmonize.md) catches what it misses. Signs and comparison marks stay in the
   name's identity, so "HER2+", "HER2-" and "HER2" get separate entities. A mention whose id already
   belongs to an entity with other marks is left unresolved and counted as a mark conflict.
8. **Reap** entities created this run that no node references.
9. **Print** `resolved N / created N / ambiguous N / failed N` (and `mark conflicts N`, and with
   `--entity-ids` `cleared N (entities with no notes left N)`, when any).

</details>

---

## Manual steps
<details>
<br>

**Manual answers.** After a review of the store finds mentions linked to the wrong entity, or left
unlinked, write the answers in a tab-separated file (template:
[`resolve_answers.template.tsv`](resolve_answers.template.tsv)) and apply it once:

```bash
uv run sagekg resolve --project P --answers fix.tsv           # what each row would do; changes nothing
uv run sagekg resolve --project P --answers fix.tsv --apply   # link them
```

| Column | Holds |
|---|---|
| `entity_type` | an entity type of the profile |
| `surface` | the name as the notes write it; matched on the alias key, so case and spacing do not matter but signs do (`HER2+` ≠ `HER2-`) |
| `to_id` | the entity the mentions belong to: an entity of the KB, a term of the type's vocabulary, or `new` (the name's own entity, as resolve mints for a name no vocabulary has) |
| `from_id` | the entity the mentions are on now, or `NA` for the name's unlinked mentions |
| `reason` | why; required, and recorded in the link's provenance `resolve:manual:<reason>` |

Without `--apply` the store opens read-only and each row prints the mentions and documents it
would move, or why it is refused. With `--apply` each good row links the name's mentions to
`to_id` and updates its alias, so later mentions follow the answer. A `from_id` left with no notes
loses its claims and page. The command exits 1 if any row is refused. It does not rebuild claims
or pages; it prints the `claims`/`generate --entity-ids` commands to run (`--entities-out FILE`
writes the ids). Apply the file again after a `--rebuild`.

Parked mentions (`llm_error` or `model_refusal` ≥ `EKG_MAX_UNIT_ATTEMPTS`, default 3) are excluded from later runs.

</details>

---

## Failure modes
<details>
<br>

| Message / reason | Cause |
|---|---|
| `resolve: N id(s) are not entities in this KB` · `… have merge records` | `--entity-ids` named an unknown id, or one harmonize merged |
| `resolve: the profile declares controlled vocabularies for [...] but their backends did not load` | `EKG_VOCAB_DIR` unset or files missing |
| `llm_error` · `internal_error` | one mention failed (journal, stage `resolve`) |
| `model_refusal` | the model declined the mention (journal, stage `resolve`) |
| `[ABORTED: systemic failure — re-run when healthy]` | 20 consecutive failures (`EKG_STAGE_FAIL_ABORT_CONSEC`) |
| `no parser for source format …` | an unknown `format` in `vocabularies.yaml` |
| `unknown vocabulary '…'` · `… is not in …` · `… is searched by …` | a binding names no built-in or file, its file is missing, or it contradicts a built-in's strategy (reported by `sagekg check`) |

How to find each failure: [Auditing a run](running.md#10-auditing-a-run).

</details>

---

## Code
<details>
<br>

| Module | Responsibility |
|---|---|
| `ekg/resolve/stage.py` | orchestration, match ranking |
| `ekg/resolve/alias.py` | writable alias DB |
| `ekg/resolve/strategy.py`, `backends.py` | `Strategy` protocol; `enum`, `tree`, `rag` backends |
| `ekg/resolve/loader.py`, `parsers.py` | registry, file bindings, strategy inference, cache; format readers |
| `ekg/resolve/fetch.py` | fetching the built-ins (`sagekg vocab`) |
| `ekg/resolve/embedder.py` | hash embedder + vector store |
| `ekg/resolve/adjudicator.py` | LLM `disambiguate` and `expand` (`EKG_MODEL_RESOLVE`) |
| `ekg/resolve/manual.py` | manual answers: read, plan, apply |
| `ekg/orchestrate/drivers.py` (`run_resolve`) | `--entity-ids`: the refusals, the clear (`SqliteStore.clear_entity_links`) and the after-run sweep |

</details>
