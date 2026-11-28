from __future__ import annotations

import copy
from typing import Any

import ppackaging.licenses as pl
import ppackaging.markers as pm
import ppackaging.metadata as pmd
import ppackaging.pylock as pp
import ppackaging.requirements as pr
import ppackaging.specifiers as ps
import ppackaging.tags as pt
import ppackaging.utils as pu
import ppackaging.version as pv
import pytest


def test_pdm_reverse_version_and_pyspecset_subclassing() -> None:
    class ReverseVersion(pv.Version):
        def __lt__(self, other: Any) -> bool:
            return super().__gt__(other)

        def __le__(self, other: Any) -> bool:
            return super().__ge__(other)

        def __gt__(self, other: Any) -> bool:
            return super().__lt__(other)

        def __ge__(self, other: Any) -> bool:
            return super().__le__(other)

    assert ReverseVersion("1.0") > ReverseVersion("2.0")
    assert sorted([ReverseVersion("1.0"), ReverseVersion("2.0")]) == [
        ReverseVersion("2.0"),
        ReverseVersion("1.0"),
    ]

    class PySpecSet(ps.SpecifierSet):
        __slots__ = ("_logic", "_prereleases", "_specs")

        def __init__(self, spec: str = "") -> None:
            super().__init__(spec)
            self._logic = spec

    p = PySpecSet(">=3.9,<3.13")
    assert p._logic == ">=3.9,<3.13"
    assert len(p) == 2
    assert p.contains("3.12")
    assert not p.contains("3.13")


def test_pip_tools_marker_mutation_and_req_copy() -> None:
    req = pr.Requirement("Foo_Bar[dev]>=1.0; python_version >= '3.8' and extra == 'dev'")
    copied = copy.copy(req)
    copied.name = pu.canonicalize_name(copied.name)
    assert str(copied).startswith("foo-bar[dev]>=1.0")
    assert copied.marker is not None

    # pip-tools drop_extras mutates marker._markers in place
    assert len(copied.marker._markers) == 3
    copied.marker._markers = copied.marker._markers[:1]
    assert str(copied.marker) == 'python_version >= "3.8"'
    assert copied.marker.evaluate({"python_version": "3.12"}) is True


def test_pip_audit_patterns() -> None:
    ss = ps.SpecifierSet(">=1.0,!=1.5")
    assert pv.Version("1.2") in ss
    assert pv.Version("1.5") not in ss
    assert pu.canonicalize_name("Flask-WTF") == "flask-wtf"
    assert ps.SpecifierSet("~=1.4.2").contains("1.4.9")
    assert not ps.SpecifierSet("~=1.4.2").contains("1.5.0")


def test_submodules_metadata_licenses_ranges_tags() -> None:
    meta = pmd.Metadata.from_email("Metadata-Version: 2.1\nName: demo-pkg\nVersion: 1.0.0\n")
    assert meta.name == "demo-pkg"
    assert meta.version == pv.Version("1.0.0")
    assert pl.canonicalize_license_expression("mit OR apache-2.0") == "MIT OR Apache-2.0"

    r1 = ps.SpecifierSet(">=3.10,<3.12")
    r2 = ps.SpecifierSet(">=3.10")
    assert r1.is_subset(r2)
    assert r2.is_superset(r1)
    assert ps.SpecifierSet("<3.10").is_disjoint(r1)
    assert list(pt.pure_python_tags((3, 12)))[0] == pt.Tag("py312", "none", "any")
    assert hasattr(pp, "Pylock")


def test_shadow_discovered_regressions() -> None:
    # 1. pip-requirements-parser (via pip-audit) accesses Specifier._operators.keys()
    assert set(ps.Specifier._operators.keys()) == {"~=", "==", "!=", "<=", ">=", "<", ">", "==="}

    # 2. dep-logic (via pdm) imports AST nodes from packaging.markers directly
    assert pm.Variable("os_name").value == "os_name"
    assert pm.Op("==").value == "=="
    assert pm.Value("posix").value == "posix"

    # 3. pip-tools drop_extras unwraps 1-element nested groups without spurious parens
    m = pm.Marker("os_name == 'nt' or (os_name == 'unix' and extra == 'test')")
    assert isinstance(m._markers[2], list)
    m._markers[2] = m._markers[2][:1]
    assert str(m) == 'os_name == "nt" or os_name == "unix"'

    # 4. Marker self-alias operations (&, |, ==, _from_markers) and UTF-8 identifier boundary
    m_posix = pm.Marker("os_name == 'posix'")
    assert m_posix == m_posix
    assert (m_posix != m_posix) is False
    assert str(m_posix & m_posix) == 'os_name == "posix" and os_name == "posix"'
    assert str(m_posix | m_posix) == 'os_name == "posix" or os_name == "posix"'
    rebuilt = pm.Marker._from_markers(m_posix._markers)
    assert rebuilt == m_posix
    with pytest.raises(pm.InvalidMarker):
        pm.Marker("python_versioïn == '3.12'")

    # 5. Marker.evaluate supports non-string iterables (list/tuple/set) for extra, and
    #    raises UndefinedEnvironmentName across non-short-circuiting or/and branches
    assert pm.Marker('extra == "gpu"').evaluate({"extra": ["gpu", "cpu"]}) is True
    assert pm.Marker('extra != "gpu"').evaluate({"extra": ("gpu", "cpu")}) is False
    with pytest.raises(pm.UndefinedEnvironmentName):
        pm.Marker("os_name == 'posix' or extra == 'dev'").evaluate(context="lock_file")

    # 6. Requirement copy preserves independent SpecifierSet + inner Specifier.prereleases
    req = pr.Requirement("demo")
    req.specifier = ps.SpecifierSet([ps.Specifier(">=1", prereleases=True)])
    copied_req = copy.copy(req)
    assert copied_req.specifier is not req.specifier
    assert list(copied_req.specifier.filter(["1.1rc1", "1.1"])) == ["1.1rc1", "1.1"]

    # 7. Reject newline in wheel build tags and None passed to Specifier/SpecifierSet
    with pytest.raises(pu.InvalidWheelFilename):
        pu.parse_wheel_filename("foo-1.0-1\n-py3-none-any.whl")
    with pytest.raises(TypeError):
        ps.SpecifierSet(None)  # type: ignore[arg-type]
    with pytest.raises(ps.InvalidSpecifier):
        ps.Specifier()
