# vocab

> **Helper** · 🟩 rules · downloads from public sources into `EKG_VOCAB_DIR`

## What it does

Lists the built-in vocabularies and fetches them from their public sources. Profiles that use
them (`drug_regulatory_review`) need their files in the vocabulary folder; a profile that names
its own files, or none, needs nothing from here. The same folder holds the optional
document-type catalogues that [`profile`](profile.md) can offer its grouping probe.

Each source publishes its data under its own terms of use. Check them on the source's website
(linked in the tables below) before you use a fetched file.

---

## Run it
<details>
<br>

```bash
uv run sagekg vocab list                          # the built-ins, what uses them, which are in your folder
uv run sagekg vocab fetch mondo hgnc              # fetch named built-ins
uv run sagekg vocab fetch --for-profile drug_regulatory_review    # what a profile uses
uv run sagekg vocab fetch --all [--out DIR]       # every built-in (default folder: EKG_VOCAB_DIR)
uv run sagekg vocab check FILE.csv                # columns, duplicate ids, unknown parents, cycles
```

</details>

---

## The built-ins
<details>
<br>

| Name | File | Source | Fetched as |
|---|---|---|---|
| `mondo` | `mondo.json` | [MONDO disease ontology](https://mondo.monarchinitiative.org/) release | used as published (about 110 MB) |
| `hgnc` | `hgnc.csv` | [HGNC](https://www.genenames.org/) complete gene set | reshaped to `id,label,synonyms` (about 17 MB download) |
| `chembl` | `chembl_drugs.json` | [ChEMBL](https://www.ebi.ac.uk/chembl/) SQLite release | approved and clinical drugs extracted, each salt or hydrate linked to its parent compound (`form_of`) (about 6 GB download, 30 GB unpacked, temporary) |
| `ror` | `ror.json` | [ROR](https://ror.org/) data dump, newest Zenodo record | unzipped (about 40 MB download) |

Fetching gets the sources' current releases.

</details>

---

## Document-type catalogues
<details>
<br>

A catalogue lists kinds of document. When a project binds one, the profile stage offers it to
the probe that groups document-kind labels into genres.

| Name | File | Source | Fetched as |
|---|---|---|---|
| `ich_ectd_doc_types` | `ich_ectd_doc_types.csv` | [ICH eCTD v4.0](https://www.ich.org/page/ich-electronic-common-technical-document-ectd-v40) controlled vocabulary package, `ich-document` code list | active document types (about 0.4 MB download) |
| `ich_ectd_headings` | `ich_ectd_headings.csv` | the same package, `ich-cou` code list (CTD headings m2–m5) | active headings, each under the heading its code extends |
| `ncit_trial_documents` | `ncit_trial_documents.csv` | [NCI Thesaurus](https://ncithesaurus.nci.nih.gov/) flat release, concepts under C207067 "Clinical Trial Related Documentation" | the subtree with its synonyms (about 17 MB download, 90 MB unpacked, temporary) |

```bash
uv run sagekg vocab fetch ich_ectd_doc_types ncit_trial_documents
uv run sagekg profile --project P --doc-types ich_ectd_doc_types,ncit_trial_documents
# or bind it to the project: EKG_PROJECT_<P>_DOC_TYPES=ich_ectd_doc_types,ncit_trial_documents
```

</details>

---

## Your own vocabulary
<details>
<br>

No command is needed: put the file in the vocabulary folder and name it, with its suffix, in the
profile's `resolvers` (see [`resolve`](resolve.md)).

</details>

---

## Your own catalogue
<details>
<br>

Write a CSV with the columns `id,label,synonyms,definition,parents` (`synonyms` and `parents`
`|`-separated; only `id` is required), put it in the vocabulary folder, check it, and name it with
its suffix:

```bash
uv run sagekg vocab check my_doc_types.csv
uv run sagekg profile --project P --doc-types my_doc_types.csv
```

A built-in and your own file can be bound together (`--doc-types ich_ectd_doc_types,my_doc_types.csv`).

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
| `ekg/resolve/fetch.py` | download, unpack, reshape |
| `ekg/resolve/check.py` | `sagekg vocab check` |
| `ekg/resolve/vocabularies.yaml` | the built-ins, their `kind` and their `fetch` sources |
| `ekg/adapt/ports/catalogue.py` | which catalogues a profile run binds, and their entries |

</details>
