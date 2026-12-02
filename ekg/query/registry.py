"""The wiki (project) selection registry.

Querying is conversational ("ask the agent"); first the agent selects the
project/wiki, then retrieves over it. Projects are listed from `$EKG_PROJECTS`
(comma-separated) and resolved through `Project.load`.
"""

from __future__ import annotations

import os

from ..orchestrate import Project


def list_projects() -> list[str]:
    raw = os.environ.get("EKG_PROJECTS", "")
    return [p.strip() for p in raw.split(",") if p.strip()]


def select_project(name: str) -> Project:
    return Project.load(name)
