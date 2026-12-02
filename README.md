<p align="center">
  <a href="#"><img src="https://img.shields.io/badge/Maturity%20Level-ML--0-red" alt="Maturity level-0"/></a>
  <a href="#"><img src="https://img.shields.io/badge/made%20with-Python%203.12-830051?style=flat&logo=python&logoColor=white" alt="Made with Python"/></a>
  <a href="#"><img src="https://img.shields.io/badge/env-uv-830051?style=flat&logo=python&logoColor=white" alt="uv"/></a>
  <a href="#"><img src="https://img.shields.io/badge/store-SQLite-830051?style=flat&logo=sqlite&logoColor=white" alt="SQLite"/></a>
  <a href="docs/architecture.md"><img src="https://img.shields.io/badge/graph-evidence%20edges-830051?style=flat" alt="Graph: evidence edges"/></a>
  <a href="docs/generate.md"><img src="https://img.shields.io/badge/knowledge-cited%20prose-830051?style=flat" alt="Knowledge: cited prose"/></a>
  <a href="docs/claims.md"><img src="https://img.shields.io/badge/epistemic-claim%20states-830051?style=flat" alt="Epistemic: claim states"/></a>
  <a href="#"><img src="https://img.shields.io/badge/LLM-Claude-830051?style=flat&logo=claude&logoColor=white" alt="Claude"/></a>
  <a href="docs/code_map.html"><img src="https://img.shields.io/badge/code%20map-interactive-2563EB?style=flat" alt="Code map: interactive"/></a>
  <br>
  <a href="#"><img src="http://www.repostatus.org/badges/latest/active.svg" alt="Project Status"/></a>
  <a href="#"><img src="https://img.shields.io/badge/lifecycle-Stable-brightgreen.svg" alt="Lifecycle"/></a>
</p>

<p align="center" width="100%">
  <img width="15%" src="https://img.shields.io/badge/version-v1.0.0-4444AA.svg?style=for-the-badge" alt="Version v1.0.0"/>
</p>

<p align="center" width="100%">
  <img width="100%" src="docs/sage-data-knowledge-intelligence_git.png">
</p>

---

## Introduction
<details>
<br>

<p align="center" width="100%">
  <img width="99%" src="docs/sage_git_info.png">
</p>

**Sage** turns a large document corpus into **knowledge an LLM agent can use**, with every statement traced back to the page it came from.

In large organisations, the *rationale* behind past decisions is scattered across documents and people's memory, so teams rebuild it from scratch. Sage reads the documents once and **pre-digests** them into a persistent graph of synthesized, cited prose. At query time it retrieves this digested knowledge instead of re-reading raw documents. Good answers are filed back as *derived* knowledge, so the store grows with use.

> Knowledge climbs a three-step ladder: **Note** (one source's evidence) → **Claim** (a scored proposition across sources) → **Page** (a cited article about one entity). Four evidence edges link them: `supports`, `contradicts`, `supersedes`, `derived_from`.

**Use Sage to:**
- Turn a document corpus into one cited prose page per entity, which an agent reads instead of raw chunks.
- Record what changed: when a newer source supersedes or contradicts an older one, the engine stores the edge, lowers the older claim's confidence, and the page flags contested claims.
- Trace any statement back to the document and page it came from.
- Fit the graph vocabulary (entity types, genres, source authority) from the corpus and have an expert ratify it, rather than hand-writing a schema.
- Add documents over time: every stage resumes from the store, and `lint` recomputes only the knowledge a changed source touches.

</details>

---

## Key Features
<details>
<br>

- **Prose, not a schema**: knowledge is cited markdown; the database only indexes and links it, so the same engine works in any domain.
- **Provenance to the page**: every note records its source document and page; every claim and page cites the notes behind it.
- **Two knowledge tiers**: *primary* knowledge (source evidence) is permanent; *derived* knowledge (claims, pages, answers) can be recomputed, and the engine invalidates it when a source changes.
- **Controlled vocabularies**: `resolve` maps entity mentions onto registries (e.g. MONDO, HGNC, ChEMBL, ROR) and a growing alias DB, not hardcoded term lists.
- **Experts in the loop**: a human ratifies the domain profile; `harmonize` auto-applies only high-confidence entity merges, and a deterministic guard vetoes risky ones (sign flips, subtype vs parent, distinct ontology ids). The rest go to a review queue.
- **Built for scale**: stages run in parallel (`--workers`) and resume from the store, so a large corpus can be built in parts.

</details>

---

## Usage Intuition
<details>
<br>

The engine has three paths, each scoped to one project. 🟦 uses an LLM, 🟩 rule-based, 🟧 expert gate (the build waits for it; every stage's optional reviews are in its doc's Manual steps section).

| Stage | What it does | |
|---|---|---|
| **Setup path** | *Once per domain: turn the corpus into text and fix the graph vocabulary.* | |
| [`decode`](docs/decode.md) | Converts every document to text once (PDF, PPTX, DOCX, XLSX, images, text). Cached by content hash, so each build re-runs it only for new or changed files. | 🟩 |
| [`profile`](docs/profile.md) | Fits and ratifies a versioned domain profile: entity types, genres, source authority, resolvers. | 🟦🟩🟧 |
| **Build path** | *On every corpus update: turn text into cited knowledge.* | |
| [`ingest`](docs/ingest.md) | Classifies each document's genre and extracts source-grounded prose notes. | 🟦🟩 |
| [`resolve`](docs/resolve.md) | Canonicalizes entity mentions against controlled vocabularies. | 🟦🟩 |
| [`harmonize`](docs/harmonize.md) | Merges duplicate entities that surface matching misses (abbreviations, OCR twins, legal-name variants). | 🟦🟩 |
| [`claims`](docs/claims.md) | Clusters notes into scored claims joined by evidence edges. | 🟦🟩 |
| [`generate`](docs/generate.md) | Writes one cited prose page per entity. | 🟦 |
| [`lint`](docs/lint.md) | Detects stale knowledge and dangling links, recomputes only what changed, and fills missing vectors. | 🟦🟩 |

**Read path**, on demand: [`query`](docs/query.md) answers questions over the built prose and evidence graph, with citations, and [`export`](docs/export.md) writes one markdown page per entity (Obsidian-ready).

**Helpers**: [`check`](docs/check.md) lists what a run needs and whether it is in place, [`vocab`](docs/vocab.md) fetches the built-in vocabularies, [`rebind`](docs/rebind.md) keeps a moved file's identity, [`redate`](docs/redate.md) dates a built store again without re-extracting, [`links`](docs/links.md) sets each document's link back to its origin, [`purge`](docs/purge.md) removes documents with the knowledge only they supported, [`report`](docs/report.md) writes one HTML page showing what is inside the knowledge base, and [`inventory`](docs/inventory.md) writes one showing what is under a source folder before anything reads it.

</details>

---

## Getting Started
<details>
<br>

Five steps from a fresh clone to a first answer from your own documents. Each links to the part of the runbook,
[`running.md`](docs/running.md), that holds the details.

**1. Install** Python ≥ 3.12.2, [`uv`](https://docs.astral.sh/uv/) and the [`claude` CLI](https://docs.anthropic.com/en/docs/claude-code), then the engine ([§1](docs/running.md#1-prerequisites)):

```bash
git clone https://github.com/AstraZeneca/sagekg.git && cd sagekg
uv sync
```

**2. Configure.** Copy `.env_example` to `.env` and fill it in: where your provider's credentials are, which model ids to use, and one block per project naming its corpus and its domain profile ([§2](docs/running.md#2-configure-a-project), [§7](docs/running.md#7-models)). A profile describes your domain; use the shipped one (`drug_regulatory_review`, the paper's) or measure your own with `sagekg profile` ([`profile.md`](docs/profile.md)).

**3. Check** that everything the run needs is in place, before anything is spent ([`check.md`](docs/check.md)):

```bash
uv run sagekg check --project smoke
```

**4. Build** ([§3](docs/running.md#3-run-the-pipeline)). `run` goes from decode to generate and ends by writing `report.html`, a page showing what was built. `--limit 50` reads only the first 50 documents of your corpus, a quick check of the setup; drop it for the whole corpus:

```bash
uv run sagekg run --project smoke --limit 50
```

**5. Ask a question** ([`query.md`](docs/query.md)):

```bash
uv run sagekg query --project smoke "What is the TRIAL-1 hazard ratio?"
```

Then review what the stages left for an expert, and grow the run to the whole corpus ([§4](docs/running.md#4-large-runs), [§5](docs/running.md#5-review-queues)).

</details>

---

## What you get
<details>
<br>

Each project gets one directory: `$EKG_DATA_DIR/<project>/`, or `EKG_PROJECT_<NAME>_DATA` when set. The corpus is only read, never copied.

```
$EKG_DATA_DIR/<project>/        (default ./data/kb/<project>/)
├── store.sqlite                 # the knowledge and its index, in one file
│   ├── sources                  #   one row per document: path, content hash, date, authority
│   ├── nodes                    #   notes (primary) · claims, pages, answers (derived) — all prose
│   ├── edges                    #   supports · contradicts · supersedes · derived_from
│   ├── entities, aliases        #   canonical entities and the growing alias DB
│   ├── nodes_fts                #   the keyword index, updated on every write
│   ├── node_vectors             #   the semantic index (when EKG_EMBED_MODEL is set), written with each node
│   └── journal, runs, llm_usage #   per-document and per-entity outcomes, run history, model cost
├── decoded_text/md/<doc_id>.md # decode: one text file per document (`--to-txt`: txt/<doc_id>.txt)
├── vocab_cache/<name>.json      # resolve: parsed vocabularies, reused while newer than the source
└── profile/                     # profile: only when you measure one from the corpus
    ├── measurables.json         #   what the corpus showed
    ├── rulings.json             #   the expert's decisions
    ├── handoff.json             #   the two joined
    └── <name>@<version>.json    #   the profile you bind in .env (+ .evidence/.manifest .json)

<export --out DIR>/
└── page_<entity_id>.md          # export: one markdown page per entity, plus answer_<id>.md per filed answer
```

The pages are also in `store.sqlite` (`nodes`, type `page`), so `query` and `lint` read them without an export.

</details>

---

## Documentation
<details>
<br>

<!-- one <tbody> per row: GitHub stripes every 2nd row of a tbody, so this keeps all rows unshaded -->
<table>
<thead><tr><th>Doc</th><th>Covers</th></tr></thead>
<tbody><tr><td><strong>Start here</strong></td><td></td></tr></tbody>
<tbody><tr><td><a href="docs/architecture.md"><code>architecture</code></a></td><td>Core concepts: the ladder, the typed spine, the store.</td></tr></tbody>
<tbody><tr><td><a href="docs/running.md"><code>running</code></a></td><td>Configure a project, run, resume, models, review queues.</td></tr></tbody>
<tbody><tr><td><a href="docs/code_map.html"><code>code map</code></a></td><td>Interactive map of the engine: each part, what it saves and reads, every store table and its columns. Download the file and open it in a browser.</td></tr></tbody>
<tbody><tr><td><strong>Setup path</strong></td><td><em>once per domain</em></td></tr></tbody>
<tbody><tr><td><a href="docs/decode.md"><code>decode</code></a></td><td>Files → text, the cache key, the quality-check review queue.</td></tr></tbody>
<tbody><tr><td><a href="docs/profile.md"><code>profile</code></a></td><td>Measuring and ratifying a domain profile.</td></tr></tbody>
<tbody><tr><td><strong>Build path</strong></td><td><em>in <code>sagekg run</code> order</em></td></tr></tbody>
<tbody><tr><td><a href="docs/ingest.md"><code>ingest</code></a></td><td>Genre classification, note extraction, quarantine reasons.</td></tr></tbody>
<tbody><tr><td><a href="docs/resolve.md"><code>resolve</code></a></td><td>Mentions → canonical entities, vocabularies, the alias DB.</td></tr></tbody>
<tbody><tr><td><a href="docs/harmonize.md"><code>harmonize</code></a></td><td>Duplicate-entity merges, the guard, the review queue.</td></tr></tbody>
<tbody><tr><td><a href="docs/claims.md"><code>claims</code></a></td><td>Claims, evidence edges, supersession, confidence.</td></tr></tbody>
<tbody><tr><td><a href="docs/generate.md"><code>generate</code></a></td><td>One cited prose page per entity.</td></tr></tbody>
<tbody><tr><td><a href="docs/lint.md"><code>lint</code></a></td><td>Staleness and dangling-link sweep, targeted recompute, vector fill.</td></tr></tbody>
<tbody><tr><td><strong>Read path</strong></td><td><em>reads the built store</em></td></tr></tbody>
<tbody><tr><td><a href="docs/query.md"><code>query</code></a></td><td>Cited answers behind five guardrails; <code>--file-back</code>.</td></tr></tbody>
<tbody><tr><td><a href="docs/export.md"><code>export</code></a></td><td>Pages → markdown with frontmatter, for Obsidian.</td></tr></tbody>
<tbody><tr><td><strong>Helpers</strong></td><td><em>run on demand</em></td></tr></tbody>
<tbody><tr><td><a href="docs/rebind.md"><code>rebind</code></a></td><td>Keeps a moved file's identity; the review queue.</td></tr></tbody>
<tbody><tr><td><a href="docs/redate.md"><code>redate</code></a></td><td>Dates a built store again, as ingest does, without re-extracting; a dry run and a diff first.</td></tr></tbody>
<tbody><tr><td><a href="docs/purge.md"><code>purge</code></a></td><td>Removes documents, with the knowledge only they supported.</td></tr></tbody>
<tbody><tr><td><a href="docs/links.md"><code>links</code></a></td><td>Each document's link back to where it came from, from the corpus's link manifest.</td></tr></tbody>
<tbody><tr><td><a href="docs/report.md"><code>report</code></a></td><td>One HTML page showing what is inside the knowledge base, stage by stage.</td></tr></tbody>
<tbody><tr><td><a href="docs/inventory.md"><code>inventory</code></a></td><td>One HTML page showing what is under a source folder: files, sizes, types, dates per folder.</td></tr></tbody>
<tbody><tr><td><a href="docs/check.md"><code>check</code></a></td><td>What a run needs, checked before it spends anything.</td></tr></tbody>
<tbody><tr><td><a href="docs/vocab.md"><code>vocab</code></a></td><td>The built-in vocabularies: list and fetch them.</td></tr></tbody>
</table>

</details>

---

## Contributing
<details>
<br>

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for how to report issues, suggest enhancements and open pull requests.

</details>
