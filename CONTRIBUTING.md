# CONTRIBUTING

Thank you for your interest in contributing to **Sage**!

---

## How to Contribute

### Reporting Issues

If you encounter a bug, unexpected behavior, or documentation inconsistency:

1. **Search first** to see if your issue has already been reported.
2. If not found, [open a new issue](https://github.com/AstraZeneca/sagekg/issues/new) and provide:
   - A clear and descriptive title.
   - Steps to reproduce the problem.
   - Relevant error messages, logs, or screenshots.
   - Environment info (e.g., OS, Python version, the commit you ran).

### Suggesting Enhancements

- Describe the proposed enhancement clearly.
- Explain the use case or motivation.
- Optionally suggest a possible implementation.

### Contributing Code or Documentation

Contributions are welcome through pull requests against `main`:

1. Create a branch from the latest `main` (`git checkout -b <your-topic>`).
2. Keep each PR to one change, and add or update tests for it.
3. Run both checks; both must pass:
   ```bash
   ./scripts/test.sh                  # the pytest suite
   EKG_VOCAB_DIR=/path/to/vocabularies uv run python scripts/verify.py   # end-to-end checks with deterministic fakes, no model calls
   ```
4. Open a PR that says what changed and why. If it changes a design decision, point to the doc it affects.

Before a larger change, read [`architecture.md`](docs/architecture.md) for how the engine is built, and the design rules below. For a design question, open an issue first.

Before your first pull request, please contact [nima.nouri@astrazeneca.com](mailto:nima.nouri@astrazeneca.com).

---

## Docs and CLI conventions

Keep a change consistent with these, so the docs and the commands read as one.

- **Stage docs** follow one template: a header line (`> **<Path> · n of N** · 🟦 LLM + 🟩 rules + 🟧 expert gate · ← prev · next →`, emojis in that order), then What it does, Run it, Reads → writes, How it works, Manual steps, Failure modes, Code. An empty section says "None.". Helpers use `> **Helper** · …`.
- **Tables:** flags `Flag | Default | Effect`; failures `Message / reason | Cause`; code `Module | Responsibility`.
- **Names:** "Sage" in prose, `sagekg` for the command, `ekg/` only in paths; "store" for `store.sqlite`; "quarantined" for documents, "parked" for units a stage stopped retrying; US spelling.
- **Gates:** the 🟧 expert gate is the review a build waits for (profile). "Manual steps" lists every step a person can take in a stage.
- **Writes:** stages write. A helper that changes a built store by hand shows what it would do unless `--apply`.
- **Messages:** `<command>: <message>`, once. A follow-up hint is a full command (`sagekg claims --project P --entity-ids …`). A dry run ends `dry run: nothing changed; add --apply to <verb>`.
- **Failures:** state the count, the kinds and where to look; suggest no remedy the engine cannot guarantee.
- **Decode cache keys:** a decoder's key is `<format>@<n>`; bump `<n>` only when its output changes, since a new key re-decodes every file of that format.
- **Releases:** every release adds a `NEWS.md` entry with two headings, "Changes" and "What this redoes in an existing store".

## Design rules

1. **Knowledge is prose; the store is an index and graph over it.** The DB exists to search and
   connect at scale, not because knowledge is tabular.
2. **Separate extraction from integration.** Extraction is stateless and parallel; integration
   (pages) is sharded by entity so writers never collide.
3. **Two tiers, never confused.** Primary evidence is permanent; derived knowledge is recomputable.
4. **Don't reinvent, don't hardcode.** Decoders ship with the engine (`ekg/decoders/`); entities resolve
   through registry resolvers and the alias DB, not term lists.
5. **Preserve the essence.** Pages are synthesized, cited prose, not record dumps. Contradiction and
   supersession are written in the prose.
6. **No per-domain schema.** The profile sets only the graph vocabulary (entity types, genres,
   authority, resolvers), never per-record fields.

## Coding standards

- **Type-like values are enums; content is a string.** Engine vocabularies are static `Enum`s;
  domain vocabularies are profile enums validated at runtime.
- **No per-domain payload model.** A node's domain content is its markdown `body`. Pydantic classes
  model the spine only; `dict`/JSON is only its storage serialization.
- **stdout is the RESULT, `log.info` is the PROGRESS.** A stage prints its result (one coverage
  line, paths written) always. The narrative goes to `logging`: `--log-file` records it, `--verbose`
  also shows it. No progress bars, no `--report` files, no `print` behind `if verbose`.
- **Frontmatter → typed fields.** Never JSON or YAML inside `body`.
- **Keep the code in the repository.** Code a stage needs lives in `ekg/`, not in a sibling repo
  it would depend on.
- **Every stage is idempotent and resumes from the store.** A clean re-run does nothing.
