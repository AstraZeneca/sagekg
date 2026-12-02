# inventory

> **Helper** · 🟩 rules · reads file metadata only, opens no file; takes a folder or `--project`; `--decode-status` needs `--project`

## What it does

Walks a source folder once, before anything decodes it, and writes one interactive HTML page about
what the folder holds. The page keeps the folder's own tree. Every folder shows its size, its share
of its parent, its files and subfolders, its main file types and its newest change, counted over
the whole subtree and directly in that folder.

| Part of the page | Shows |
|---|---|
| **Cards** | Total size, files, folders, depth, file types, folders with no files, empty files, hidden files, symlinks, unreadable entries, and the decode counts (below). |
| **Tree** | One row per folder, opened level by level; children sorted by size, files, name or newest. `show files` lists each folder's largest files under it, and every file in a folder with no subfolders. |
| **Side panel** | The selected folder: totals, the range of modification dates, its types by category and by extension (whole subtree or that folder only), and the 20 largest files below it, or, for a folder with no subfolders, all its files, each with its decode status. |
| **Focus on type** | Picks one extension or category (e.g. `.pdf`, `slides`); every size and count in the tree then counts only that type. |
| **Find** | Folder names, and file names among the largest files each folder lists. |
| **Decode status** | Each file's status, per folder and on the cards; the side panel lists parked, flagged and excluded files with the reason. |

Decode status has two forms:

| When | Statuses | From |
|---|---|---|
| Before decode (always) | `decodable` · `not decodable` | the file's extension, against the list `decode` reads |
| After decode (`--decode-status`) | `decoded` · `flagged` (text kept, quality warning) · `parked` (no text; with the reason, e.g. `decode_fail`) · `excluded` (a reviewer's drop) · `not yet decoded` (nothing decoded yet: not reached, a failed fetch, reset for reprocessing, or a record whose text file is gone) · `not decodable` | the project's store, read-only |

---

## Run it
<details>
<br>

```bash
uv run sagekg inventory SOURCE [--name NAME] [--out DIR] [--files-per-dir N] [--exclude GLOB ...]
uv run sagekg inventory --project NAME [--decode-status] [--out DIR] ...
```

`--project` walks the project's corpus (`EKG_PROJECT_<NAME>_SOURCES`): a folder, or a remote corpus
(`rclone:<fs>`), which is read from its listing, so nothing is downloaded. A listing holds files
only, so a remote corpus shows no folders without files. `--decode-status` adds what
decode recorded for each file, from the project's store.

It writes three files, named after `--name` or else the source folder, into `--out` (by default
`inventory_<name>_<UTC stamp>` in the current folder), and prints the summary. `--name` also heads
the page ("Directory inventory: NAME") above the source path.

| File | Holds |
|---|---|
| `inventory_report_<name>.html` | the page; self-contained, works offline (inline script, no network) |
| `inventory_data_<name>.json` | the same data, for a script or for comparing two scans |
| `inventory_summary_<name>.txt` | the printed summary: totals, top-level folders by size, types by size |

`--files-per-dir` (default 25) sets how many of each folder's largest files the page lists and
searches; a folder with no subfolders lists every file (up to 1,000). Folder totals always count
every file. `--exclude` skips entries whose name matches a
glob, e.g. `--exclude .git --exclude __pycache__`. Symlinks are counted and not followed. A folder
or entry that cannot be read is counted as unreadable, its path is kept (up to 200) and the walk goes on.
`--log-file` records the progress.

</details>

---

## Reads → writes
<details>
<br>

| Reads | Writes |
|---|---|
| the source folder's entries and their `stat`, or a remote corpus's listing (no file content); with `--decode-status`, the project's `store.sqlite` (read-only) | the three files in `--out` |

</details>

---

## Code
<details>
<br>

| Module | Responsibility |
|---|---|
| `ekg/inventory/scan.py` | the walk, the per-folder and subtree totals, the type and category of each file |
| `ekg/inventory/__init__.py` | the summary text and writing the three files |
| `ekg/inventory/template.html` | the page and its interaction; the data is inlined into it |

</details>
