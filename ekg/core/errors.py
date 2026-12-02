"""Domain-validation errors carrying quarantine reason codes.

Profile enums (entity `type`, `genre`) are validated at runtime, not in the
domain-agnostic models. An unknown value raises here with a `reason_code` that
the LOAD/CLASSIFY stages map onto the quarantine queue.

There is no `invalid_payload` reason: the knowledge body is free prose, so there
is no payload schema to violate.
"""

from __future__ import annotations


class ProfileValidationError(Exception):
    """An induced/profile vocabulary value was not recognized."""

    #: Maps onto the quarantine reason-code taxonomy.
    reason_code: str = "profile_validation"

    def __init__(self, value: str, message: str | None = None) -> None:
        self.value = value
        super().__init__(message or f"{self.reason_code}: {value!r}")


class UnknownEntityTypeError(ProfileValidationError):
    """An entity mention's `entity_type` is not in the profile's vocabulary."""

    reason_code = "unknown_entity_type"


class UnknownGenreError(ProfileValidationError):
    """A classified genre is not declared by the profile."""

    reason_code = "unknown_genre"
