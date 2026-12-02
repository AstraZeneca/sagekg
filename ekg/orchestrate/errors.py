"""Error classification for stage outcomes: done, transient, or fatal.

Transient errors (429/timeout) retry with backoff; fatal ones quarantine the
document with a reason code. No unhandled exception crosses the per-document
boundary.
"""

from __future__ import annotations

import subprocess

from ..core import UnknownEntityTypeError
from ..decode import DecodeError, DecoderUnavailable
from ..llm import ClaudeError, ModelNotSet, failure_reason, is_transient


#: Exit codes of a stage command. Quarantined documents are data, not failures: the stage still exits 0.
EXIT_OK = 0
#: The command line asks for something it cannot do: flags that do not go together, a missing argument.
EXIT_USAGE = 2
#: The systemic-failure breaker stopped the stage early; re-run when the cause (e.g. the gateway) is healthy.
EXIT_ABORTED = 3
#: The run cannot proceed as configured (profile, vocabulary, preflight, settings); retrying will not help.
EXIT_CONFIG = 4


class ConfigurationError(ValueError):
    """The run cannot proceed as configured, so retrying will not help. A command that raises it
    exits `EXIT_CONFIG` with the message on stderr."""


class UsageError(ConfigurationError):
    """The flags given do not go together, or one is missing. A command that raises it exits
    `EXIT_USAGE` with the message on stderr."""


class TransientError(Exception):
    """Retry with backoff (the `ERROR_TRANSIENT` signal)."""


class FatalError(Exception):
    """Quarantine with a reason code (the `ERROR_FATAL` signal)."""

    def __init__(self, reason_code: str, message: str | None = None) -> None:
        self.reason_code = reason_code
        super().__init__(message or reason_code)


def classify_exception(exc: Exception) -> Exception:
    """Map a raw stage exception to a TransientError or FatalError (with a reason)."""
    if isinstance(exc, (TransientError, FatalError)):
        return exc
    if isinstance(exc, ModelNotSet):
        raise ConfigurationError(str(exc)) from exc       # every unit would fail the same way
    if isinstance(exc, UnknownEntityTypeError):
        return FatalError(exc.reason_code, str(exc))
    if isinstance(exc, subprocess.TimeoutExpired):
        # The decode subprocess exceeded --decode-timeout. Fatal, not transient: a doc
        # too slow to decode once will be too slow on retry.
        return FatalError("decode_timeout", str(exc))
    if isinstance(exc, (DecodeError, DecoderUnavailable)):
        return FatalError("decode_fail", str(exc))
    if isinstance(exc, ClaudeError):
        # Shared transport predicate, so this classification and call_claude's internal
        # retry agree.
        if is_transient(exc):
            return TransientError(str(exc))
        return FatalError(failure_reason(exc), str(exc))
    return FatalError("error", str(exc))
