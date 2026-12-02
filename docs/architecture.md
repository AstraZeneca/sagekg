# Architecture

> The concepts every stage doc assumes: the knowledge ladder, the typed spine and the store. Read
> this first; then [`running.md`](running.md). The rules a code change follows are in
> [`CONTRIBUTING.md`](../CONTRIBUTING.md).

## The ladder
<details>
<br>

Knowledge is markdown prose in a `TEXT` field. The database is only the index and graph over it.

| Node | Scope | Tier · type | Written by |
|---|---|---|---|
| **Note** | one document × one fact | `primary` · a profile note-type | [`ingest`](ingest.md) |
| **Claim** | all documents × one fact | `derived` · `claim` (+ `proposition`, `confidence`, `contested`) | [`claims`](claims.md) |
| **Page** | all documents × one entity | `derived` · `page` | [`generate`](generate.md) |
| **Answer** | one question | `derived` · `page` (id `answer_…`) | [`query --file-back`](query.md) |

Source → Note → Claim → Page is one derivation chain. All four are the same `Node` class.

</details>

---

## The typed spine
<details>
<br>

The classes in `ekg/core/models.py` give documents, entities, nodes, mentions and edges a fixed shape. The knowledge itself, a node's prose, has none.

| Class | Key fields | Notes |
|---|---|---|
| `Source` | `doc_id`, `rel_path`, `content_hash`, `format`, `decoder_version`, `valid_time`, `authority` | `doc_id = "d_" + sha1(rel_path)[:16]`: path-addressed, so a corpus revision keeps its ids. `content_hash` is sha256 of the bytes. |
| `Entity` | `entity_id`, `type`, `canonical_name`, `aliases`, `resolver_provenance` | `type` is a profile enum. |
| `Node` | `node_id`, `tier`, `type`, `title`, `summary`, `keywords`, `body`, `entity_refs`, `source_provenance`, `version` | `version` hashes body + mention surfaces + provenance, never the resolved `entity_id`, so resolve never bumps it. |
| `EntityRef` | `surface`, `entity_type`, `role`, `entity_id`, `resolution` | Two-phase: ingest writes the surface, resolve fills `entity_id` and never rewrites the surface. |
| `Edge` | `type`, `src`, `dst`, `strength`, `consumed_version`, `provenance` | `consumed_version` is the endpoint's version at build time; staleness is a set-equality check. |
| `SourceLocus` | `doc_id`, `page`, `slide`, `sheet`, `cell` | Where in the source a note came from. |

**Evidence edges** form a closed engine enum, `EdgeType`:

| Edge | Direction | Meaning |
|---|---|---|
| `supports` | note → claim | this source asserts the claim |
| `contradicts` | claim ↔ claim | same subject and attribute, incompatible values |
| `supersedes` | newer claim → older claim | a later, at-least-as-authoritative source replaces it |
| `derived_from` | claim → note, page → claim, answer → note | provenance of derived prose |

Domain relations ("trial evaluates drug") are not edges. They live in a note's prose and its entity refs.

Three kinds of value, typed differently:

| Kind of value | Typed as | Examples |
|---|---|---|
| The engine's own structure (the graph) | a fixed list in the code (`ekg/core/enums.py`) | node tier, edge type, journal status, low / medium / high |
| Domain categories | a list the [profile](profile.md) declares; an undeclared value is an error | entity type, genre, note type |
| The knowledge itself | free text | a note's `body`, names, aliases, a claim's `proposition` |

</details>

---

## Two tiers
<details>
<br>

| Tier | Holds | Lifetime |
|---|---|---|
| `primary` | notes: one source's evidence | permanent until its source changes |
| `derived` | claims, pages, answers | recomputable; stale when a `derived_from` endpoint changes version or vanishes |

A filed answer's `derived_from` edges point at the **primary notes** it used, not at pages, so a
corrected note invalidates it directly. [`lint`](lint.md) recomputes what went stale.

</details>

---

## The store
<details>
<br>

`KnowledgeStore` (`ekg/store/base.py`) is the repository interface; no stage issues raw SQL.
`SqliteStore` is the only backend: one file per project, `<data_dir>/store.sqlite`.

To see every table, its columns, and which part of the code writes and reads it, open the
[code map](code_map.html)'s **Data flow** view (download it and open it in a browser) and click a table.

</details>

---

## Terms
<details>
<br>

| Term | Meaning |
|---|---|
| project | One corpus, its store and its profile, named by `--project` |
| corpus folder | The input documents (`EKG_PROJECT_<NAME>_SOURCES`) |
| data folder | Where the store and its files live (`$EKG_DATA_DIR/<name>`) |
| store | `store.sqlite`: the knowledge base of one project |
| profile | The domain description a project binds: genres, entity types, note types, vocabularies |
| shipped profile | A profile in `ekg/profiles/` (`drug_regulatory_review`) |
| vocabulary | A list of ids and synonyms that `resolve` links mentions to |
| mention | A name as a note writes it |
| entity | The thing a set of mentions name, with one id and its aliases |
| note | One fact from one document (primary knowledge) |
| claim | One fact across documents, scored, with its evidence edges |
| page | One cited article per entity |
| answer | A `query` answer saved with `--file-back` |
| evidence edge | `supports`, `contradicts`, `supersedes` or `derived_from` between notes and claims |
| knowledge tier | `primary` (notes) or `derived` (claims, pages, answers) |
| expert gate | 🟧 A review the build waits for (the profile's) |
| manual steps | What a person can do in a stage; each doc lists them |
| review queue | Items a stage left for a person to decide (decode, harmonize, rebind) |
| quarantined | A document a stage set aside, with a reason |
| parked | A unit a stage stopped retrying after `EKG_MAX_UNIT_ATTEMPTS` failures |
| run label | The name of a pass in the usage records (`--run-label`) |

</details>
