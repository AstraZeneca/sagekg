"""The repository URL is written once, in `ekg/__init__.py`; the report and the code map link from it."""

from pathlib import Path

from importlib import import_module

import ekg

gather = import_module("ekg.report.gather")
render = import_module("ekg.report.render")

ROOT = Path(__file__).resolve().parent.parent


def test_the_repository_url_is_written_only_in_the_package_init():
    seen = [str(p.relative_to(ROOT)) for d in ("ekg", "scripts") for p in (ROOT / d).rglob("*")
            if p.is_file() and p.suffix in (".py", ".html", ".sh", ".toml", ".json", ".yml")
            and "__pycache__" not in p.parts and p != ROOT / "ekg" / "__init__.py"
            and ekg.REPO_URL in p.read_text(encoding="utf-8", errors="ignore")]
    assert seen == []


def test_the_report_links_start_with_it():
    for url in (gather.DOCS, render.AUDIT_URL, render.PROFILE_DOC):
        assert url.startswith(ekg.REPO_URL + "/blob/main/docs/")
