"""GIGO ingest gate: post-decode quality assessment and review.

Garbage-in/garbage-out guard: assess whether a decoded document is trustworthy enough to
ingest before it reaches the KB. Runs right after decode, whether or not ingest follows.
It does not auto-exclude: a suspect decode is tagged (`gigo` journal row,
QUARANTINED) for human review, mirroring the harmonize review loop. A quarantine verdict is
a journal row only, never `delete_doc`; the decoded text is still written so the reviewer
can see it. Signals are deterministic only; see `assess.py` for the signals and limits.
"""

from .assess import (
    GIGO_STAGE,
    REASON_EMPTY,
    REASON_GARBAGE,
    REASON_NEAR_EMPTY,
    GigoVerdict,
    assess,
)
from .review import (
    GigoApplyReport,
    apply_reviews,
    export_reviews,
    list_quarantined,
)

__all__ = [
    "GIGO_STAGE",
    "REASON_EMPTY",
    "REASON_GARBAGE",
    "REASON_NEAR_EMPTY",
    "GigoVerdict",
    "assess",
    "GigoApplyReport",
    "apply_reviews",
    "export_reviews",
    "list_quarantined",
]
