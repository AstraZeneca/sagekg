"""`_recover_page`: the pdf decoder's per-page fallback when pymupdf4llm drops a page's text.

Covers the text-layer fallback, the OCR fallback on a mostly-image page, and pass-through. A fake page stands in for a PyMuPDF page.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pymupdf4llm")

from ekg.decoders.pdf import to_md  # noqa: E402

LONG = "The native text layer holds this whole sentence about the trial results. " * 3


class FakePage:
    def __init__(self, text: str, *, image_share: float = 0.0, ocr_text: str | None = None,
                 ocr_fails: bool = False):
        self._text, self._ocr, self._fails = text, ocr_text, ocr_fails
        self.image_share = image_share
        self.number = 0

    def get_text(self):
        return self._text


@pytest.fixture
def fake_ocr(monkeypatch):
    monkeypatch.setattr(to_md, "_image_share", lambda page: page.image_share)

    def exec_ocr(page, dpi):
        if page._fails:
            raise RuntimeError("tesseract missing")
        page._text = page._ocr

    monkeypatch.setattr(to_md.tesseract_api, "exec_ocr", exec_ocr)


def test_alnum_ignores_comments_and_picture_placeholders():
    assert to_md._alnum("<!-- pdf-page: 12 -->ab **==> picture [1 x 1] <==** c1") == 4


def test_text_layer_fallback_when_output_lost_most_of_the_page(fake_ocr):
    out = to_md._recover_page(FakePage(LONG), "Title only", use_ocr=True)
    assert out == f"<!-- pdf-fallback: text-layer -->\n{LONG.strip()}\n\n"


def test_output_that_kept_the_text_passes_through(fake_ocr):
    assert to_md._recover_page(FakePage(LONG), LONG, use_ocr=True) == LONG


def test_short_text_layer_is_not_a_reference(fake_ocr):
    # below _MIN_CHARS alphanumerics, the text layer cannot trigger a fallback
    assert to_md._recover_page(FakePage("tiny"), "", use_ocr=False) == ""


def test_ocr_fallback_on_mostly_image_page(fake_ocr):
    page = FakePage("print header", image_share=0.9, ocr_text=LONG)
    out = to_md._recover_page(page, "Title", use_ocr=True)
    assert out == f"<!-- pdf-fallback: ocr -->\n{LONG.strip()}\n\n"


def test_no_ocr_fallback_when_ocr_is_off_or_page_is_not_image(fake_ocr):
    assert to_md._recover_page(FakePage("x", image_share=0.9, ocr_text=LONG), "T",
                               use_ocr=False) == "T"
    assert to_md._recover_page(FakePage("x", image_share=0.1, ocr_text=LONG), "T",
                               use_ocr=True) == "T"


def test_long_output_skips_the_ocr_check(fake_ocr):
    body = "word " * (to_md._OCR_BELOW // 4 + 1)
    page = FakePage("x", image_share=0.9, ocr_text=LONG * 10)
    assert to_md._recover_page(page, body, use_ocr=True) == body


def test_ocr_failure_keeps_the_markdown(fake_ocr, capsys):
    page = FakePage("x", image_share=0.9, ocr_fails=True)
    assert to_md._recover_page(page, "T", use_ocr=True) == "T"
    assert "pdf-fallback: OCR failed on page 1" in capsys.readouterr().err
