from __future__ import annotations

import tracemalloc
from concurrent.futures import ThreadPoolExecutor

import ppackaging.markers as pm
import ppackaging.requirements as pr
import ppackaging.specifiers as ps
import ppackaging.tags as pt
import ppackaging.utils as pu
import ppackaging.version as pv


def _worker(tid: int) -> int:
    count = 0
    for i in range(1_000):
        v = pv.Version(f"1.{tid}.{i + 1}a{i % 5}")
        ss = ps.SpecifierSet(f">=1.{tid}.0,<2.0.0")
        assert ss.contains(v, prereleases=True)
        req = pr.Requirement(f"pkg_{tid}[extra_{i % 3}]>=1.0; python_version >= '3.8'")
        assert req.marker is not None
        assert isinstance(req.marker.evaluate(), bool)
        assert pu.canonicalize_name(f"Pkg_{tid}.{i}") == f"pkg-{tid}-{i}"
        tags = pt.parse_tag("py3-none-any")
        assert len(tags) == 1
        count += 1
    return count


def test_multithreaded_concurrency_8_threads() -> None:
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(8)))
    assert results == [1_000] * 8


def test_no_memory_leak_25k_iterations() -> None:
    def run_batch(n: int) -> None:
        m = pm.Marker("python_version >= '3.8' and sys_platform != 'win32'")
        ss = ps.SpecifierSet(">=1.0,<3.0,!=2.5.0")
        for i in range(n):
            v = pv.Version(f"1.2.{i % 50}a{i % 4}")
            _ = ss.contains(v)
            _ = pr.Requirement(f"requests[socks]>=2.{i % 10}; python_version >= '3.8'")
            _ = m.evaluate()
            _ = pu.canonicalize_name(f"My_Pkg.{i % 20}")
            _ = pu.parse_wheel_filename("foo-1.0-py3-none-any.whl")

    # Warm up caches before tracing
    run_batch(1_000)

    tracemalloc.start()
    snap1 = tracemalloc.take_snapshot()
    run_batch(25_000)
    snap2 = tracemalloc.take_snapshot()
    tracemalloc.stop()

    diff = snap2.compare_to(snap1, "lineno")
    total_growth = sum(stat.size_diff for stat in diff if stat.size_diff > 0)
    assert total_growth < 512 * 1024, f"Unexpected memory growth: {total_growth} bytes"
