from __future__ import annotations

import abc
from collections.abc import Callable, Iterable, Iterator
from typing import Any, TypeAlias, TypeVar

from ppackaging import _exceptions as _exceptions
from ppackaging._exceptions import InvalidSpecifier
from ppackaging._ppackaging import Specifier, SpecifierSet
from ppackaging.version import Version

__all__ = [
    "BaseSpecifier",
    "InvalidSpecifier",
    "Specifier",
    "SpecifierSet",
]


def __dir__() -> list[str]:
    return __all__


T = TypeVar("T")
UnparsedVersion: TypeAlias = Version | str
UnparsedVersionVar = TypeVar("UnparsedVersionVar", bound=UnparsedVersion)


class BaseSpecifier(metaclass=abc.ABCMeta):
    """Abstract base class for Specifier and SpecifierSet."""

    __slots__ = ()
    __match_args__ = ("_str",)

    @property
    def _str(self) -> str:
        return str(self)

    @abc.abstractmethod
    def __str__(self) -> str: ...

    @abc.abstractmethod
    def __hash__(self) -> int: ...

    @abc.abstractmethod
    def __eq__(self, other: object) -> bool: ...

    @property
    @abc.abstractmethod
    def prereleases(self) -> bool | None: ...

    @prereleases.setter  # noqa: B027
    def prereleases(self, value: bool) -> None: ...

    @abc.abstractmethod
    def contains(self, item: str, prereleases: bool | None = None) -> bool: ...

    @abc.abstractmethod
    def filter(
        self,
        iterable: Iterable[Any],
        prereleases: bool | None = None,
        key: Callable[[Any], UnparsedVersion] | None = None,
    ) -> Iterator[Any]: ...


BaseSpecifier.register(Specifier)
BaseSpecifier.register(SpecifierSet)
