"""Source lineage: is this document a later revision of that one?

The engine resolves three identities: which surfaces are one entity (`ekg/resolve/`,
`ekg/harmonize/`), when a source was written (`ekg/temporal/`), and, in this package, which
documents are one artifact at two points in its life. The claims stage uses the recorded
revision relations to order claims from a document and its revision.

Structure mirrors `harmonize`: `signals` propose, `guard` vetoes, `adjudicate` rules, `resolve`
orchestrates and persists. Nothing here reads or writes knowledge content or names a domain.
"""

from .adjudicate import ADJUDICATOR_VERSION, DISTINCT, REVISION, UNREACHED, UNSURE
from .resolve import REVISION_ROLES, build_views, lineage_index, resolve_lineage, revision_order
from .signals import LineageCandidate, SourceView, propose

__all__ = [
    "ADJUDICATOR_VERSION",
    "DISTINCT",
    "LineageCandidate",
    "REVISION",
    "REVISION_ROLES",
    "SourceView",
    "UNREACHED",
    "UNSURE",
    "build_views",
    "lineage_index",
    "propose",
    "resolve_lineage",
    "revision_order",
]
