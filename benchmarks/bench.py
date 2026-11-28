from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from typing import Any

import ppackaging.markers as pm
import ppackaging.requirements as pr
import ppackaging.specifiers as ps
import ppackaging.tags as pt
import ppackaging.utils as pu
import ppackaging.version as pv

try:
    import packaging.markers as um
    import packaging.requirements as ur
    import packaging.specifiers as us
    import packaging.tags as ut
    import packaging.utils as uu
    import packaging.version as uv

    HAS_UPSTREAM = True
except ImportError:
    HAS_UPSTREAM = False


VERSIONS = [
    "1.2.3",
    "2024.11.0",
    "1!2.3.4a1.post2.dev3+ubuntu.24.04",
    "0.1.0rc2",
    "3.12.7",
]
SPECS = ">=1.2.0,<2.0.0,!=1.5.1,~=1.4"
REQS = [
    "requests[security,socks]>=2.28.0,<3.0; python_version >= '3.9' and sys_platform == 'linux'",
    "pydantic-core==2.27.2; platform_machine == 'x86_64' or implementation_name == 'cpython'",
    "urllib3>=1.21.1,<3",
]
WHEEL = "cryptography-44.0.1-cp39-abi3-manylinux_2_28_x86_64.whl"
COMPRESSED_TAG = "cp312.cp311-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64"


def bench_fn(fn: Callable[[], Any], iterations: int) -> float:
    for _ in range(min(500, max(10, iterations // 10))):
        fn()
    times: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(iterations):
            fn()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return statistics.median(times)


def main() -> None:
    p_v1, p_v2 = pv.Version("1.2.3a1"), pv.Version("1.2.3")
    p_ss = ps.SpecifierSet(SPECS)
    p_marker = pm.Marker("python_version >= '3.9' and (sys_platform == 'linux' or os_name == 'nt')")
    p_cand_vers = [pv.Version(v) for v in VERSIONS]

    if HAS_UPSTREAM:
        u_v1, u_v2 = uv.Version("1.2.3a1"), uv.Version("1.2.3")
        u_ss = us.SpecifierSet(SPECS)
        u_marker = um.Marker("python_version >= '3.9' and (sys_platform == 'linux' or os_name == 'nt')")
        u_cand_vers = [uv.Version(v) for v in VERSIONS]

    cases: list[tuple[str, int, Callable[[], Any], Callable[[], Any] | None]] = [
        (
            "Version(simple)",
            50_000,
            lambda: pv.Version("1.2.3"),
            (lambda: uv.Version("1.2.3")) if HAS_UPSTREAM else None,
        ),
        (
            "Version(complex)",
            20_000,
            lambda: pv.Version("1!2.3.4a1.post2.dev3+ubuntu.24.04"),
            (lambda: uv.Version("1!2.3.4a1.post2.dev3+ubuntu.24.04")) if HAS_UPSTREAM else None,
        ),
        (
            "Version.__lt__",
            100_000,
            lambda: p_v1 < p_v2,
            (lambda: u_v1 < u_v2) if HAS_UPSTREAM else None,
        ),
        (
            "SpecifierSet(parse)",
            10_000,
            lambda: ps.SpecifierSet(SPECS),
            (lambda: us.SpecifierSet(SPECS)) if HAS_UPSTREAM else None,
        ),
        (
            "SpecifierSet.contains",
            30_000,
            lambda: p_ss.contains("1.4.2"),
            (lambda: u_ss.contains("1.4.2")) if HAS_UPSTREAM else None,
        ),
        (
            "SpecifierSet.filter",
            10_000,
            lambda: list(p_ss.filter(p_cand_vers)),
            (lambda: list(u_ss.filter(u_cand_vers))) if HAS_UPSTREAM else None,
        ),
        (
            "Requirement(parse)",
            5_000,
            lambda: pr.Requirement(REQS[0]),
            (lambda: ur.Requirement(REQS[0])) if HAS_UPSTREAM else None,
        ),
        (
            "Marker(parse)",
            10_000,
            lambda: pm.Marker("python_version >= '3.9' and sys_platform == 'linux'"),
            (lambda: um.Marker("python_version >= '3.9' and sys_platform == 'linux'")) if HAS_UPSTREAM else None,
        ),
        (
            "Marker.evaluate",
            20_000,
            lambda: p_marker.evaluate(),
            (lambda: u_marker.evaluate()) if HAS_UPSTREAM else None,
        ),
        (
            "canonicalize_name",
            50_000,
            lambda: pu.canonicalize_name("Oslo.Concurrency_Utils__Extra"),
            (lambda: uu.canonicalize_name("Oslo.Concurrency_Utils__Extra")) if HAS_UPSTREAM else None,
        ),
        (
            "parse_wheel_filename",
            10_000,
            lambda: pu.parse_wheel_filename(WHEEL),
            (lambda: uu.parse_wheel_filename(WHEEL)) if HAS_UPSTREAM else None,
        ),
        (
            "parse_tag(compressed)",
            10_000,
            lambda: pt.parse_tag(COMPRESSED_TAG),
            (lambda: ut.parse_tag(COMPRESSED_TAG)) if HAS_UPSTREAM else None,
        ),
    ]

    print(f"{'Benchmark':24s} {'packaging (us)':>14s} {'ppackaging (us)':>15s} {'Speedup':>10s}")
    print("-" * 67)
    for name, iters, p_fn, u_fn in cases:
        p_us = bench_fn(p_fn, iters) * 1e6 / iters
        if u_fn is not None:
            u_us = bench_fn(u_fn, iters) * 1e6 / iters
            speedup = f"{u_us / p_us:.2f}x"
            u_str = f"{u_us:.2f}"
        else:
            u_str = "N/A"
            speedup = "N/A"
        print(f"{name:24s} {u_str:>14s} {p_us:15.2f} {speedup:>10s}")


if __name__ == "__main__":
    main()
