# ekg/decoders

The to-md decoders that `sagekg decode` runs: one package per format, each a `to-md` CLI.

| Package | Input | `decoder_version` |
|---|---|---|
| `pdf` | `.pdf`, and images (`.jpg .jpeg .png .tif .tiff .bmp`, OCR) | `pdf_tool@skills`, `pdf_tool@skills:image` |
| `pptx` | `.pptx` | `pptx_tool@skills:timeline` |
| `docx` | `.docx` | `docx_tool@skills` |
| `spreadsheet` | `.xlsx .xlsm .csv` | `spreadsheet_tool@skills` |

```bash
uv sync                                                # or: pip install sagekg
python -m ekg.decoders.pdf to-md [--no-ocr] [--pages 1-3] [--no-page-markers] [-o OUT] FILE
python -m ekg.decoders.pptx to-md [--no-slide-markers] [-o OUT] FILE
python -m ekg.decoders.docx to-md [-o OUT] FILE
python -m ekg.decoders.spreadsheet to-md [--sheet NAME] [--no-sheet-markers] [-o OUT] FILE
```

Markdown goes to stdout (or `-o`). On failure a decoder writes `Error: …` to stderr and exits 1.

**Why a subprocess.** `ekg/decode/formats.py` runs `sys.executable -m ekg.decoders.<format> to-md …`
in the engine's own `.venv`, not an in-process import. `--decode-timeout` can then kill a decode that
hangs inside PyMuPDF or OCR. A crash in a C library ends one decode, not the whole stage.

**Why `ekg/decoders/`, not inside `ekg/decode/`.** `ekg/decoders` imports nothing else from `ekg`, and
`ekg/__init__.py` is a docstring, so a decode subprocess loads no engine code. Under
`ekg/decode/` every subprocess would first import `ekg.decode`. The decoders test on their
own (`tests/decoders/`).

**Libraries.** Every format's libraries are dependencies of `sagekg`; if one is missing from the
environment, decode raises `DecoderUnavailable` naming it. Licences: pymupdf and pymupdf4llm
are AGPL-3.0, and pymupdf-layout is PolyForm Noncommercial.

**Cache keys.** Each decoder's `decoder_version` string is its decode-cache key, and changing one re-decodes every file of that format. The `:timeline` suffix on the pptx key marks the decoder that adds the timeline tables; change it whenever their output changes, so cached decodes are redone.
