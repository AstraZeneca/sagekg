"""Shared PDF open helper.

Centralizes how every command opens a (possibly encrypted) PDF so the whole
package treats permission-encrypted files the same way poppler's pdftotext
does: if the file opens, it is extractable.
"""

from pathlib import Path

from pypdf import PdfReader


def open_reader(input_path: Path, password: str | None = None) -> PdfReader:
    """Open a PDF, transparently decrypting permission-encrypted files.

    Many encrypted PDFs have an empty user password and only an owner
    restriction flag (e.g. ``copy:no``). pypdf decrypts their content streams
    only when ``decrypt()`` is called, so an encrypted file always gets
    ``reader.decrypt(password or "")``; owner copy/print/modify flags are not
    enforced.

    Errors out only when ``decrypt`` returns ``NOT_DECRYPTED`` (falsy), i.e. the
    file has a non-empty user password and none or the wrong one was supplied.
    """
    reader = PdfReader(input_path)
    if reader.is_encrypted:
        if not reader.decrypt(password or ""):
            from .cli import _error
            _error(f"'{input_path}' requires a password (use --password)")
    return reader
