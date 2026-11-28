"""PEP 656 support.

This module implements logic to detect if the currently running Python is
linked against musl, and what musl version is used.
"""

from __future__ import annotations

__lazy_modules__ = {"subprocess", f"{__spec__.parent}._elffile"}

import re
import subprocess
import sys
from typing import TYPE_CHECKING, NamedTuple

from ._elffile import ELFFile

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


class _MuslVersion(NamedTuple):
    major: int
    minor: int


def _parse_musl_version(output: str) -> _MuslVersion | None:
    lines = [n for n in (n.strip() for n in output.splitlines()) if n]
    if len(lines) < 2 or lines[0][:4] != "musl":
        return None
    m = re.match(r"Version (\d+)\.(\d+)", lines[1])
    if not m:
        return None
    return _MuslVersion(major=int(m.group(1)), minor=int(m.group(2)))


_MUSL_VERSION_CACHE: dict[str, _MuslVersion | None] = {}


def _get_musl_version(executable: str) -> _MuslVersion | None:
    """Detect currently-running musl runtime version."""
    if executable in _MUSL_VERSION_CACHE:
        return _MUSL_VERSION_CACHE[executable]
    try:
        with open(executable, "rb") as f:
            ld = ELFFile(f).interpreter
    except (OSError, TypeError, ValueError):
        _MUSL_VERSION_CACHE[executable] = None
        return None
    if ld is None or "musl" not in ld:
        _MUSL_VERSION_CACHE[executable] = None
        return None
    proc = subprocess.run([ld], check=False, stderr=subprocess.PIPE, text=True)
    res = _parse_musl_version(proc.stderr)
    _MUSL_VERSION_CACHE[executable] = res
    return res


def platform_tags(archs: Sequence[str]) -> Iterator[str]:
    """Generate musllinux tags compatible to the current platform.

    :param archs: Sequence of compatible architectures.
        The first one shall be the closest to the actual architecture and be the part of
        platform tag after the ``linux_`` prefix, e.g. ``x86_64``.
        The ``linux_`` prefix is assumed as a prerequisite for the current platform to
        be musllinux-compatible.

    :returns: An iterator of compatible musllinux tags.
    """
    sys_musl = _get_musl_version(sys.executable)
    if sys_musl is None:  # Python not dynamically linked against musl.
        return
    for arch in archs:
        for minor in range(sys_musl.minor, -1, -1):
            yield f"musllinux_{sys_musl.major}_{minor}_{arch}"
