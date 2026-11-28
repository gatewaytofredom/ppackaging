from __future__ import annotations

import pickle
import time

import ppackaging.markers as pm
import ppackaging.requirements as pr
import ppackaging.specifiers as ps
import ppackaging.tags as pt
import ppackaging.utils as pu
import ppackaging.version as pv
import pytest


def test_bytes_and_bytearray_inputs() -> None:
    assert pv.Version(b"1.2.3a1") == pv.Version(bytearray(b"1.2.3a1"))
    assert pv.parse(b"2.0") == pv.Version("2.0")
    assert pv.normalize_pre(b"ALPHA") == "a"
    assert ps.Specifier(b">=1.0").contains(bytearray(b"1.5"))
    assert ps.SpecifierSet(bytearray(b">=1.0,<2.0")).contains(b"1.5")
    assert pr.Requirement(b"requests[security]>=2.0").name == "requests"
    assert pm.Marker(bytearray(b"os_name == 'posix'")).evaluate({"os_name": "posix"})
    assert pu.canonicalize_name(b"Foo_Bar.Baz") == "foo-bar-baz"
    assert pu.canonicalize_name(bytearray(b"Foo_Bar.Baz")) == "foo-bar-baz"
    assert pu.is_normalized_name(b"foo-bar") is True
    assert pu.canonicalize_version(b"1.2.0.0") == "1.2"
    assert pu.parse_wheel_filename(b"foo-1.0-py3-none-any.whl")[0] == "foo"
    assert pu.parse_sdist_filename(bytearray(b"foo-1.0.tar.gz"))[0] == "foo"
    assert str(pt.Tag(b"PY3", bytearray(b"NONE"), b"ANY")) == "py3-none-any"
    assert len(pt.parse_tag(b"py2.py3-none-any")) == 2


def test_invalid_utf8_and_type_errors() -> None:
    for bad_bytes in (b"\xff\xfe", bytearray(b"\x80abc")):
        with pytest.raises(UnicodeDecodeError):
            pv.Version(bad_bytes)
        with pytest.raises(UnicodeDecodeError):
            ps.Specifier(bad_bytes)
        with pytest.raises(UnicodeDecodeError):
            ps.SpecifierSet(bad_bytes)
        with pytest.raises(UnicodeDecodeError):
            pr.Requirement(bad_bytes)
        with pytest.raises(UnicodeDecodeError):
            pm.Marker(bad_bytes)
        with pytest.raises(UnicodeDecodeError):
            pu.canonicalize_name(bad_bytes)
        with pytest.raises(UnicodeDecodeError):
            pt.parse_tag(bad_bytes)

    for bad_type in (123, None, ["1.0"]):
        with pytest.raises(TypeError):
            pv.Version(bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ps.Specifier(bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            pr.Requirement(bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            pm.Marker(bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            pu.canonicalize_name(bad_type)  # type: ignore[arg-type]


def test_marker_nesting_dos_guard() -> None:
    ok_expr = "(" * 199 + "os_name == 'posix'" + ")" * 199
    assert pm.Marker(ok_expr).evaluate({"os_name": "posix"}) is True

    too_deep = "(" * 201 + "os_name == 'posix'" + ")" * 201
    with pytest.raises(pm.InvalidMarker) as exc_info:
        pm.Marker(too_deep)
    assert exc_info.value.source == too_deep
    assert exc_info.value.span is not None


def test_huge_version_integers() -> None:
    big1 = "1.99999999999999999999999999999999999999"
    big2 = "1.100000000000000000000000000000000000000"
    v1 = pv.Version(big1)
    v2 = pv.Version(big2)
    assert v1 < v2
    assert v1.minor == int(big1.split(".")[1])
    assert v2.minor == int(big2.split(".")[1])


def test_pathological_redos_inputs_are_linear() -> None:
    t0 = time.perf_counter()
    with pytest.raises(pv.InvalidVersion):
        pv.Version("1." * 2000 + "!")
    with pytest.raises(ps.InvalidSpecifier):
        ps.Specifier(">=" + "1." * 2000 + "!")
    with pytest.raises(pr.InvalidRequirement):
        pr.Requirement("pkg" + "[" + ",".join(["a"] * 1000))
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5


def test_error_attributes_and_hierarchy() -> None:
    with pytest.raises(pr.InvalidRequirement) as req_exc:
        pr.Requirement("foo[bar")
    assert req_exc.value.source == "foo[bar"
    assert req_exc.value.span == (3, 7)
    assert "RIGHT_BRACKET" in req_exc.value.message

    with pytest.raises(pm.InvalidMarker) as mk_exc:
        pm.Marker("os_name ==")
    assert mk_exc.value.source == "os_name =="
    assert mk_exc.value.span is not None

    with pytest.raises(pm.UndefinedEnvironmentName) as env_exc:
        pm.Marker("extra == 'dev'").evaluate(context="requirement")
    assert isinstance(env_exc.value, KeyError)


def test_pickle_roundtrips_and_replace() -> None:
    v = pv.Version("1!2.3.4a1.post2.dev3+local")
    assert pickle.loads(pickle.dumps(v)) == v
    v_cleared = v.__replace__(pre=None, post=None, dev=None, local=None)
    assert str(v_cleared) == "1!2.3.4"

    sp = ps.Specifier(">=1.2.3", prereleases=True)
    sp_rt = pickle.loads(pickle.dumps(sp))
    assert sp_rt == sp and sp_rt.prereleases is True
    assert str(sp.__replace__(prereleases=None)) == ">=1.2.3"

    ss = ps.SpecifierSet(">=1.0,<2.0", prereleases=False)
    ss_rt = pickle.loads(pickle.dumps(ss))
    assert ss_rt == ss and ss_rt.prereleases is False
    assert ss.__replace__(prereleases=None).prereleases is None

    req = pr.Requirement("pkg[a,b]>=1.0; os_name == 'posix'")
    req_rt = pickle.loads(pickle.dumps(req))
    assert req_rt == req and str(req_rt) == str(req)
    assert req.__replace__(marker=None).marker is None

    tag = pt.Tag("cp312", "abi3", "manylinux_2_17_x86_64")
    assert pickle.loads(pickle.dumps(tag)) == tag
