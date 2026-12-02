"""Parse page range strings like '1-3,5,8-10' into zero-based page indices."""

import re


def parse_page_ranges(spec: str, page_count: int) -> list[int]:
    """Parse a page range string into sorted, deduplicated zero-based indices.

    Raises ValueError on invalid syntax or out-of-range pages.
    """
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", part)
        if m:
            start, end = int(m.group(1)), int(m.group(2))
            if start < 1 or end < 1:
                raise ValueError(f"invalid page range '{spec}' (expected: 1-3,5)")
            if start > end:
                raise ValueError(f"invalid page range '{spec}' (expected: 1-3,5)")
            _validate_bound(end, page_count)
            pages.update(range(start - 1, end))
        elif re.fullmatch(r"\d+", part):
            n = int(part)
            if n < 1:
                raise ValueError(f"invalid page range '{spec}' (expected: 1-3,5)")
            _validate_bound(n, page_count)
            pages.add(n - 1)
        else:
            raise ValueError(f"invalid page range '{spec}' (expected: 1-3,5)")
    return sorted(pages)


def _validate_bound(page: int, page_count: int) -> None:
    if page > page_count:
        raise ValueError(f"page {page} out of range (document has {page_count} pages)")
