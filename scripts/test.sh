#!/usr/bin/env bash
# Run all tests.
# Usage: ./scripts/test.sh [path]   (default: tests/)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="${1:-$REPO_ROOT/tests}"

uv run pytest "$TARGET" -v
