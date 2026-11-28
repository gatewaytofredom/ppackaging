from __future__ import annotations

import functools

from ppackaging._ppackaging import _register_errors


class InvalidVersion(ValueError):
    """Raised when a version string is not a valid version."""


class InvalidSpecifier(ValueError):
    """Raised when attempting to create a Specifier with an invalid specifier string."""


class InvalidRequirement(ValueError):
    """Raised when attempting to create a Requirement with an invalid PEP 508 string."""

    def __init__(
        self,
        *args: object,
        message: str | None = None,
        source: str | None = None,
        span: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(*args)
        if message is not None:
            self.message = message
        self.source: str | None = source
        self.span: tuple[int, int] | None = span

    @functools.cached_property
    def message(self) -> str:
        """The error message, without the source display."""
        return super().__str__()


class InvalidMarker(ValueError):
    """Raised when attempting to create a Marker from invalid input."""

    def __init__(
        self,
        *args: object,
        message: str | None = None,
        source: str | None = None,
        span: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(*args)
        if message is not None:
            self.message = message
        self.source: str | None = source
        self.span: tuple[int, int] | None = span

    @functools.cached_property
    def message(self) -> str:
        """The error message, without the source display."""
        return super().__str__()


class UndefinedComparison(ValueError):
    """Raised when evaluating an unsupported marker comparison."""


class UndefinedEnvironmentName(KeyError):
    """Raised when evaluating a marker that references a missing environment key."""


class InvalidName(ValueError):
    """An invalid distribution name."""


class InvalidWheelFilename(ValueError):
    """An invalid wheel filename was found."""


class InvalidSdistFilename(ValueError):
    """An invalid sdist filename was found."""


class InvalidTag(ValueError):
    """Raised when a tag is invalid."""


class UnsortedTagsError(ValueError):
    """Raised when a tag component is not in sorted order per PEP 425."""


class TooManyTagsError(ValueError):
    """Raised when a compressed tag set exceeds the configured limit."""


_register_errors(
    InvalidVersion,
    InvalidSpecifier,
    InvalidRequirement,
    InvalidMarker,
    UndefinedComparison,
    UndefinedEnvironmentName,
    InvalidName,
    InvalidWheelFilename,
    InvalidSdistFilename,
    InvalidTag,
    UnsortedTagsError,
    TooManyTagsError,
)
