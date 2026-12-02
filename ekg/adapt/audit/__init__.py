"""The audit core. Pure: no ekg imports, no filesystem, no network.

Everything here consumes `contract.py` dataclasses and an injected `ScoringPort`/`TextReader`,
so it runs on synthetic fixtures without the engine.
"""
