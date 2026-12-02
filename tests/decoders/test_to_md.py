"""`python -m ekg.decoders.<format> to-md` on small generated files: stdout, markers, errors.

Stdout mode only; ekg does not use directory mode or split pages. Each format is skipped when
its extra is not installed.
"""

from __future__ import annotations

import subprocess
import sys

import pytest


def _run(fmt: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", f"ekg.decoders.{fmt}", "to-md", *args],
                          capture_output=True, text=True, timeout=300)


# ---- pdf / images ----------------------------------------------------------------------

@pytest.fixture
def text_pdf(tmp_path):
    fitz = pytest.importorskip("fitz")
    pytest.importorskip("pymupdf4llm")
    path = tmp_path / "two_pages.pdf"
    doc = fitz.open()
    for word in ("ALPHA", "BRAVO"):
        doc.new_page().insert_text((72, 72), f"Page {word} carries native text.", fontsize=14)
    doc.save(path)
    return path


@pytest.fixture
def orphan_widget_pdf(tmp_path):
    """A form field with two widgets: one on page 1, one whose page is a template object outside
    the page tree, as dynamic forms have. Made-up content."""
    fitz = pytest.importorskip("fitz")
    pytest.importorskip("pymupdf4llm")
    path = tmp_path / "orphan_widget.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Synthetic intake form for a made-up study.", fontsize=11)
    w = fitz.Widget()
    w.field_type, w.field_name, w.field_value = fitz.PDF_WIDGET_TYPE_TEXT, "applicant", "Jane Placeholder"
    w.rect = fitz.Rect(72, 100, 300, 120)
    page.add_widget(w)
    wx = next(page.widgets()).xref
    tpl, orphan, parent = doc.get_new_xref(), doc.get_new_xref(), doc.get_new_xref()
    doc.update_object(tpl, "<< /Type /Template >>")
    doc.update_object(orphan, f"<< /Type /Annot /Subtype /Widget /Rect [0 0 1 1] /P {tpl} 0 R "
                              f"/Parent {parent} 0 R >>")
    doc.update_object(parent, f"<< /FT /Tx /T (applicant) /V (Jane Placeholder) "
                              f"/Kids [{wx} 0 R {orphan} 0 R] >>")
    for key, val in (("T", "null"), ("FT", "null"), ("Parent", f"{parent} 0 R"),
                     ("P", f"{page.xref} 0 R")):
        doc.xref_set_key(wx, key, val)
    doc.xref_set_key(doc.pdf_catalog(), "AcroForm/Fields", f"[{parent} 0 R]")
    doc.save(path)
    return path


def test_pdf_to_md_survives_a_form_widget_off_the_page_tree(orphan_widget_pdf):
    r = _run("pdf", "--no-ocr", str(orphan_widget_pdf))
    assert r.returncode == 0, r.stderr
    assert "<!-- pdf-page: 1 -->" in r.stdout and "Jane Placeholder" in r.stdout
    assert "pdf-fallback: form-field index skipped: TypeError" in r.stderr
    assert "pdf-fallback" not in r.stdout


def test_a_form_field_index_that_works_is_passed_through(monkeypatch, capsys):
    to_md = pytest.importorskip("ekg.decoders.pdf.to_md")
    sentinel = {"applicant": [0]}
    monkeypatch.setattr(to_md, "_extract_form_fields", lambda doc, xrefs=False: sentinel)
    assert to_md._form_fields_or_empty(object()) is sentinel
    assert capsys.readouterr().err == ""


def test_pdf_to_md_emits_one_marker_per_page(text_pdf):
    r = _run("pdf", str(text_pdf))
    assert r.returncode == 0, r.stderr
    assert r.stdout.index("<!-- pdf-page: 1 -->") < r.stdout.index("ALPHA")
    assert r.stdout.index("<!-- pdf-page: 2 -->") < r.stdout.index("BRAVO")


def test_pdf_to_md_no_ocr_reads_text_layer(text_pdf):
    r = _run("pdf", "--no-ocr", str(text_pdf))
    assert r.returncode == 0, r.stderr
    assert "ALPHA" in r.stdout and "BRAVO" in r.stdout


def test_pdf_to_md_pages_and_no_markers(text_pdf):
    r = _run("pdf", "--no-page-markers", "--pages", "2", str(text_pdf))
    assert r.returncode == 0, r.stderr
    assert "BRAVO" in r.stdout and "ALPHA" not in r.stdout
    assert "pdf-page" not in r.stdout


def test_pdf_to_md_keeps_library_messages_off_stdout(text_pdf):
    # pymupdf4llm prints parser/OCR messages; stdout must carry only the markdown.
    r = _run("pdf", str(text_pdf))
    assert "Document parser messages" not in r.stdout
    assert "OCR on page" not in r.stdout


def test_pdf_to_md_opens_empty_password_encrypted_pdf(tmp_path, text_pdf):
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "locked.pdf"
    doc = fitz.open(text_pdf)
    doc.save(path, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="",
             permissions=fitz.PDF_PERM_PRINT)
    r = _run("pdf", "--no-ocr", str(path))
    assert r.returncode == 0, r.stderr
    assert "ALPHA" in r.stdout


def test_pdf_to_md_invalid_pdf_errors_cleanly(tmp_path):
    pytest.importorskip("pymupdf4llm")
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"this is not a pdf")
    r = _run("pdf", str(path))
    assert r.returncode == 1
    assert r.stdout == ""
    assert f"Error: '{path}' is not a valid PDF" in r.stderr


def test_pdf_to_md_missing_file_errors_cleanly(tmp_path):
    pytest.importorskip("pymupdf4llm")
    r = _run("pdf", str(tmp_path / "nope.pdf"))
    assert r.returncode == 1
    assert "not found" in r.stderr


def test_image_to_md_ocrs_a_one_page_pdf(tmp_path):
    fitz = pytest.importorskip("fitz")
    pytest.importorskip("pymupdf4llm")
    import shutil
    if not shutil.which("tesseract"):
        pytest.skip("tesseract not installed")
    doc = fitz.open()
    doc.new_page(width=600, height=200).insert_text((40, 110), "BREAKWATER", fontsize=64)
    png = tmp_path / "poster.png"
    doc[0].get_pixmap(dpi=150).save(png)
    r = _run("pdf", str(png))
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("<!-- pdf-page:") == 1
    assert "BREAKWATER" in r.stdout.upper()


def test_image_to_md_missing_file_errors_cleanly(tmp_path):
    pytest.importorskip("pymupdf4llm")
    r = _run("pdf", str(tmp_path / "missing.png"))
    assert r.returncode == 1
    assert "not found" in r.stderr.lower()


# ---- pptx ------------------------------------------------------------------------------

@pytest.fixture
def deck(tmp_path):
    pptx = pytest.importorskip("pptx")
    from pptx.util import Inches
    prs = pptx.Presentation()
    s1 = prs.slides.add_slide(prs.slide_layouts[5])        # title only
    s1.shapes.title.text = "Quarterly Review"
    tbl = s1.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(4), Inches(1)).table
    for (r, c), v in {(0, 0): "Arm", (0, 1): "ORR", (1, 0): "A|B", (1, 1): "42%"}.items():
        tbl.cell(r, c).text = v
    s2 = prs.slides.add_slide(prs.slide_layouts[6])        # blank: no title
    box = s2.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
    box.text_frame.text = "Body text on slide two"
    path = tmp_path / "deck.pptx"
    prs.save(path)
    return path


def test_pptx_to_md_headings_markers_and_table(deck):
    r = _run("pptx", str(deck))
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("<!-- pptx-slide: 1 -->\n\n## Quarterly Review")
    assert "| Arm | ORR |\n| --- | --- |\n| A\\|B | 42% |" in r.stdout
    assert "<!-- pptx-slide: 2 -->\n\n## Slide 02\n\nBody text on slide two" in r.stdout
    assert r.stdout.endswith("\n")


def test_pptx_to_md_no_slide_markers(deck):
    r = _run("pptx", "--no-slide-markers", str(deck))
    assert r.returncode == 0, r.stderr
    assert "pptx-slide" not in r.stdout


def test_pptx_to_md_missing_file(tmp_path):
    pytest.importorskip("pptx")
    r = _run("pptx", str(tmp_path / "nope.pptx"))
    assert r.returncode == 1
    assert "Error: input file not found" in r.stderr


# ---- docx ------------------------------------------------------------------------------

def test_docx_to_md_headings_and_collapsed_blank_lines(tmp_path):
    docx = pytest.importorskip("docx")
    pytest.importorskip("mammoth")
    d = docx.Document()
    d.add_heading("Decision Memo", level=1)
    d.add_paragraph("First paragraph.")
    d.add_paragraph("")
    d.add_paragraph("")
    d.add_paragraph("Second paragraph.")
    path = tmp_path / "memo.docx"
    d.save(path)
    r = _run("docx", str(path))
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("# Decision Memo\n")
    assert "\n\n\n" not in r.stdout
    assert r.stdout.endswith("Second paragraph.\n")


def test_docx_to_md_invalid_file(tmp_path):
    pytest.importorskip("mammoth")
    path = tmp_path / "bad.docx"
    path.write_bytes(b"not a zip")
    r = _run("docx", str(path))
    assert r.returncode == 1
    assert f"Error: '{path}' is not a valid .docx file" in r.stderr


# ---- spreadsheet -----------------------------------------------------------------------

def test_csv_to_md(tmp_path):
    pytest.importorskip("pandas")
    path = tmp_path / "sample.csv"
    path.write_text("Name,Score,City\nAlice,90,Paris\nBob,,Rome\n")
    r = _run("spreadsheet", str(path))
    assert r.returncode == 0, r.stderr
    assert r.stdout == ("<!-- xlsx-sheet: sample -->\n\n## sample\n\n"
                        "| Name | Score | City |\n| --- | --- | --- |\n"
                        "| Alice | 90.0 | Paris |\n| Bob |  | Rome |\n")


def test_xlsx_to_md_all_sheets_and_one_sheet(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    wb.active.title = "Data"
    wb.active.append(["Name", "Note"])
    wb.active.append(["Alice", "a|b\nc"])
    wb.create_sheet("Other").append(["X"])
    path = tmp_path / "book.xlsx"
    wb.save(path)
    r = _run("spreadsheet", str(path))
    assert r.returncode == 0, r.stderr
    assert "<!-- xlsx-sheet: Data -->\n\n## Data" in r.stdout
    assert "| Alice | a\\|b c |" in r.stdout
    assert "## Other" in r.stdout
    one = _run("spreadsheet", "--sheet", "Other", "--no-sheet-markers", str(path))
    assert one.returncode == 0, one.stderr
    assert "## Data" not in one.stdout and "xlsx-sheet" not in one.stdout
    missing = _run("spreadsheet", "--sheet", "Nope", str(path))
    assert missing.returncode == 1
    assert "Error: sheet 'Nope' not found (available: Data, Other)" in missing.stderr


def test_spreadsheet_helpers():
    pd = pytest.importorskip("pandas")
    from ekg.decoders.spreadsheet.to_md import _cell_to_str, _df_to_md
    assert _cell_to_str(None) == "" and _cell_to_str(float("nan")) == ""
    assert _cell_to_str("a|b") == "a\\|b" and _cell_to_str("l1\nl2") == "l1 l2"
    assert _df_to_md(pd.DataFrame()) == ""
    out = _df_to_md(pd.DataFrame([["Alice", 30]], columns=["Name", "Age"]))
    assert out == "| Name | Age |\n| --- | --- |\n| Alice | 30 |\n"
