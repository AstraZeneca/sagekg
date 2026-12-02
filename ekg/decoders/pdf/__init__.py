"""pdf — PDF and standalone image -> markdown (`to-md`)."""

# PyMuPDF ships SWIG-generated bindings whose builtin types (`SwigPyPacked`,
# `SwigPyObject`, `swigvarlink`) do not set `__module__`. Python >= 3.12 emits
# `DeprecationWarning: builtin type <name> has no __module__ attribute` at
# import time (from `importlib._bootstrap`) and again during interpreter
# finalization (`sys:1`). The issue is upstream, so suppress this specific
# message before any pymupdf import.
import warnings as _warnings

_warnings.filterwarnings(
    "ignore",
    message=r"builtin type (SwigPyPacked|SwigPyObject|swigvarlink) has no __module__ attribute",
    category=DeprecationWarning,
)
