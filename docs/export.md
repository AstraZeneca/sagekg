# export

> **Read path** · 🟩 rules · reads the built store · ← [`query`](query.md)

## What it does

Writes every page (entity pages and filed answers) as a markdown file with YAML frontmatter,
ready for Obsidian.

---

## Run it
<details>
<br>

```bash
uv run sagekg export --project P [--data DIR] --out DIR [--log-file F]
```

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes |
|---|---|
| `nodes` with tier `derived`, type `page` | `DIR/<node_id>.md` (flat): `page_<entity_id>.md`, and `answer_<id>.md` per filed answer |

Frontmatter: `title`, `summary` and `keywords` (when set), `updated`, and `sources`: the name and
web link of each document behind the page that has one (see [`links.md`](links.md)). Then the `body`.

</details>

---

## How it works
<details>
<br>

One pass over the pages; it overwrites existing files and prints `exported N pages to DIR`.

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

None of its own.

</details>

---

## Code
<details>
<br>

`ekg/generate/export.py`.

</details>
