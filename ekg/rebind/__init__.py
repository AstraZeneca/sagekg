"""Rebind: when the corpus moves or renames a file, keep the document identity it already has.

`doc_id = "d_" + sha1(rel_path)[:16]`, so identity is the path. Without rebind, a moved file
arrives as a new document: it is decoded and extracted again, and the store holds the same
evidence twice, once under a path that no longer exists.

This is a check, not a stage. It runs at the head of `decode` and `ingest` (default on,
`--no-rebind` to skip). It reads the store's `sources` rows, and if no registered path has
vanished it stops without hashing anything.

A rebind is automatic only when all hold: identical bytes, the old path is gone, exactly one
claimant, and the first path segment is unchanged. Anything else is parked as a `pending` row for
human review (`sagekg rebind --review / --export-reviews / --apply-reviews`), because a wrong rebind
attributes one document's evidence to another document's provenance undetectably.
"""

from .apply import RebindReport, perform_rebind, run_rebind_check
from .plan import RebindCandidate, RebindPlan, plan_rebinds
from .review import RebindApplyReport, apply_reviews, export_reviews, list_pending

__all__ = [
    "RebindApplyReport",
    "RebindCandidate",
    "RebindPlan",
    "RebindReport",
    "apply_reviews",
    "export_reviews",
    "list_pending",
    "perform_rebind",
    "plan_rebinds",
    "run_rebind_check",
]
