"""to-md: DOCX -> markdown via mammoth then markdownify."""

import sys
from pathlib import Path


def run_to_md(input_path: Path, output: str | None) -> None:
    """DOCX to Markdown via mammoth then markdownify."""
    import mammoth
    from markdownify import markdownify

    with open(input_path, "rb") as f:
        result = mammoth.convert_to_html(f)

    md = markdownify(result.value, heading_style="ATX", strip=["img"])
    # Clean up excessive blank lines
    lines = md.split("\n")
    cleaned: list[str] = []
    prev_blank = False
    for line in lines:
        if line.strip() == "":
            if not prev_blank:
                cleaned.append("")
            prev_blank = True
        else:
            cleaned.append(line)
            prev_blank = False
    md = "\n".join(cleaned).strip() + "\n"

    if output:
        Path(output).write_text(md, encoding="utf-8")
    else:
        sys.stdout.write(md)
