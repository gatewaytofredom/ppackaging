from __future__ import annotations

import os
import platform
import sys
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from typing import Literal, TypedDict, cast

from ppackaging import _exceptions as _exceptions
from ppackaging._exceptions import InvalidMarker, UndefinedComparison, UndefinedEnvironmentName
from ppackaging._parser import (
    MarkerAtom as MarkerAtom,
)
from ppackaging._parser import (
    MarkerList as MarkerList,
)
from ppackaging._parser import (
    MarkerLogical as MarkerLogical,
)
from ppackaging._parser import (
    Op as Op,
)
from ppackaging._parser import (
    Value as Value,
)
from ppackaging._parser import (
    Variable as Variable,
)
from ppackaging._ppackaging import Marker
from ppackaging.utils import canonicalize_name

__all__ = [
    "Environment",
    "EvaluateContext",
    "InvalidMarker",
    "Marker",
    "UndefinedComparison",
    "UndefinedEnvironmentName",
    "default_environment",
    "prepare_environment",
]


def __dir__() -> list[str]:
    return __all__


EvaluateContext = str


class Environment(TypedDict):
    implementation_name: str
    implementation_version: str
    os_name: str
    platform_machine: str
    platform_release: str
    platform_system: str
    platform_version: str
    python_full_version: str
    platform_python_implementation: str
    python_version: str
    sys_platform: str


def _format_full_version(info: sys._version_info) -> str:
    version = f"{info.major}.{info.minor}.{info.micro}"
    kind = info.releaselevel
    if kind != "final":
        version += kind[0] + str(info.serial)
    return version


class _CachedDefaultEnvironment:
    def __init__(self) -> None:
        self._cached: Environment | None = None

    def __call__(self) -> Environment:
        if self._cached is None:
            iver = _format_full_version(sys.implementation.version)
            implementation_name = sys.implementation.name
            self._cached = {
                "implementation_name": implementation_name,
                "implementation_version": iver,
                "os_name": os.name,
                "platform_machine": platform.machine(),
                "platform_release": platform.release(),
                "platform_system": platform.system(),
                "platform_version": platform.version(),
                "python_full_version": platform.python_version(),
                "platform_python_implementation": platform.python_implementation(),
                "python_version": ".".join(platform.python_version_tuple()[:2]),
                "sys_platform": sys.platform,
            }
        return self._cached

    def cache_clear(self) -> None:
        self._cached = None


_cached_default_environment = _CachedDefaultEnvironment()


def default_environment() -> Environment:
    return cast("Environment", dict(_cached_default_environment()))


_orig_default_environment = default_environment


def _prepare_extra(extra: str | AbstractSet[str] | None) -> str | AbstractSet[str]:
    if not extra:
        return ""
    if isinstance(extra, str):
        return canonicalize_name(extra)
    return frozenset(canonicalize_name(name) for name in extra)


def _pep440_python_full_version(python_full_version: str) -> str:
    if python_full_version.endswith("+"):
        return f"{python_full_version}local"
    return python_full_version


def _repair_python_full_version(
    env: dict[str, str | AbstractSet[str]],
) -> dict[str, str | AbstractSet[str]]:
    python_full_version = cast("str", env["python_full_version"])
    env["python_full_version"] = _pep440_python_full_version(python_full_version)
    return env


def prepare_environment(
    environment: Mapping[str, str | AbstractSet[str]] | None = None,
    context: Literal["metadata", "lock_file", "requirement"] = "metadata",
) -> dict[str, str | AbstractSet[str]]:
    current_environment = cast("dict[str, str | AbstractSet[str]]", default_environment())
    if context == "lock_file":
        current_environment |= {
            "extras": frozenset(),
            "dependency_groups": frozenset(),
        }
    elif context == "metadata":
        current_environment["extra"] = ""

    if environment is not None:
        current_environment |= environment
        if "extra" in current_environment:
            extra_val = current_environment["extra"]
            if isinstance(extra_val, (str, AbstractSet)) or extra_val is None:
                current_environment["extra"] = _prepare_extra(extra_val)

    return _repair_python_full_version(current_environment)
