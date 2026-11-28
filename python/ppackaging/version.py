from __future__ import annotations

import sys
from typing import Literal, NamedTuple

from ppackaging import _exceptions as _exceptions
from ppackaging._exceptions import InvalidVersion
from ppackaging._ppackaging import (
    Version,
    _BaseVersion,
    _cmpkey,
    normalize_pre,
    parse,
)

__all__ = ["VERSION_PATTERN", "InvalidVersion", "Version", "normalize_pre", "parse"]


def __dir__() -> list[str]:
    return __all__


LocalType = tuple[int | str, ...]
CmpLocalType = tuple[tuple[int, str], ...]
CmpSuffix = tuple[int, int, int, int, int, int]
CmpKey = tuple[int, tuple[int, ...], CmpSuffix] | tuple[int, tuple[int, ...], CmpSuffix, CmpLocalType]


_VERSION_PATTERN = r"""
    v?+                                                   # optional leading v
    (?a:
        (?:(?P<epoch>[0-9]++)!)?+                         # epoch
        (?P<release>[0-9]++(?:\.[0-9]++)*+)               # release segment
        (?P<pre>                                          # pre-release
            [._-]?+
            (?P<pre_l>alpha|a|beta|b|preview|pre|c|rc)
            [._-]?+
            (?P<pre_n>[0-9]++)?+
        )?+
        (?P<post>                                         # post release
            (?:-(?P<post_n1>[0-9]++))
            |
            (?:
                [._-]?+
                (?P<post_l>post|rev|r)
                [._-]?+
                (?P<post_n2>[0-9]++)?+
            )
        )?+
        (?P<dev>                                          # dev release
            [._-]?+
            (?P<dev_l>dev)
            [._-]?+
            (?P<dev_n>[0-9]++)?+
        )?+
    )
    (?a:\+
        (?P<local>                                        # local version
            [a-z0-9]++
            (?:[._-][a-z0-9]++)*+
        )
    )?+
"""


def _adapt_possessive(pattern: str) -> str:
    cpython = sys.implementation.name == "cpython"
    pypy = sys.implementation.name == "pypy"
    if (
        sys.version_info < (3, 11)
        or (cpython and sys.version_info < (3, 11, 5))
        or (pypy and sys.version_info < (3, 11, 13))
    ):
        return pattern.replace("++", "+").replace("*+", "*").replace("?+", "?")
    if not cpython and getattr(sys, "pypy_version_info", (0,)) < (7, 3, 22):
        return pattern.replace("++", "+")
    return pattern


VERSION_PATTERN: str = _adapt_possessive(_VERSION_PATTERN)


class _Version(NamedTuple):
    epoch: int
    release: tuple[int, ...]
    dev: tuple[Literal["dev"], int] | None
    pre: tuple[Literal["a", "b", "rc"], int] | None
    post: tuple[Literal["post"], int] | None
    local: LocalType | None


__all_internal__: tuple[object, ...] = (_BaseVersion, _Version, _cmpkey, _adapt_possessive)
