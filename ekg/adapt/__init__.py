"""Profile stage: measures a corpus and writes its domain profile (`docs/profile.md`).

This package has no imports and re-exports nothing. `tests/adapt/test_core.py::TestPurity`
asserts that importing the pure core loads no engine module, and a re-export here would pull
`stages/`, `ports/` and the engine into every such import. Stages are imported by their own
paths (`ekg.adapt.stages.stage1`). The `profile-*` CLI commands live in `ekg/cli.py`.
"""
