from __future__ import annotations

import copy
import pickle

import packaging.markers as um
import packaging.requirements as ur
import packaging.specifiers as us
import packaging.tags as ut
import packaging.utils as uu
import packaging.version as uv
import ppackaging.markers as pm
import ppackaging.requirements as pr
import ppackaging.specifiers as ps
import ppackaging.tags as pt
import ppackaging.utils as pu
import ppackaging.version as pv
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

version_strs = st.builds(
    lambda lead, ep, rel, pre, post, dev, loc: f"{lead}{ep}{rel}{pre}{post}{dev}{loc}",
    lead=st.sampled_from(["", "v", "V", "  "]),
    ep=st.one_of(st.just(""), st.integers(0, 5).map(lambda n: f"{n}!")),
    rel=st.lists(st.integers(0, 999), min_size=1, max_size=5).map(lambda xs: ".".join(map(str, xs))),
    pre=st.one_of(
        st.just(""),
        st.tuples(
            st.sampled_from(["a", "b", "c", "rc", "alpha", "beta", "pre", "preview", "A", "RC"]),
            st.sampled_from(["", ".", "_", "-"]),
            st.one_of(st.just(""), st.integers(0, 20).map(str)),
        ).map(lambda t: f"{t[1]}{t[0]}{t[2]}"),
    ),
    post=st.one_of(
        st.just(""),
        st.integers(0, 20).map(lambda n: f".post{n}"),
        st.integers(0, 20).map(lambda n: f"-{n}"),
        st.integers(0, 20).map(lambda n: f".r{n}"),
    ),
    dev=st.one_of(
        st.just(""),
        st.integers(0, 20).map(lambda n: f".dev{n}"),
        st.just(".dev"),
    ),
    loc=st.one_of(
        st.just(""),
        st.lists(
            st.one_of(st.integers(0, 99).map(str), st.sampled_from(["ubuntu", "dev1", "ABC", "rc1"])),
            min_size=1,
            max_size=3,
        ).map(lambda parts: "+" + ".".join(parts)),
    ),
)


@given(version_strs, version_strs)
@settings(max_examples=200)
def test_version_differential(s1: str, s2: str) -> None:
    p1, p2 = pv.Version(s1), pv.Version(s2)
    u1, u2 = uv.Version(s1), uv.Version(s2)

    assert str(p1) == str(u1)
    assert repr(p1) == repr(u1)
    assert p1.epoch == u1.epoch
    assert p1.release == u1.release
    assert p1.pre == u1.pre
    assert p1.post == u1.post
    assert p1.dev == u1.dev
    assert p1.local == u1.local
    assert p1.public == u1.public
    assert p1.base_version == u1.base_version
    assert p1.is_prerelease == u1.is_prerelease
    assert p1.is_postrelease == u1.is_postrelease
    assert p1.is_devrelease == u1.is_devrelease
    assert p1.major == u1.major
    assert p1.minor == u1.minor
    assert p1.micro == u1.micro

    assert (p1 < p2) == (u1 < u2)
    assert (p1 <= p2) == (u1 <= u2)
    assert (p1 == p2) == (u1 == u2)
    assert (p1 != p2) == (u1 != u2)
    assert (p1 >= p2) == (u1 >= u2)
    assert (p1 > p2) == (u1 > u2)
    if p1 == p2:
        assert hash(p1) == hash(p2)

    p1_rt = pickle.loads(pickle.dumps(p1))
    assert p1_rt == p1
    assert str(p1_rt) == str(p1)


@given(
    st.lists(
        st.one_of(
            st.tuples(
                st.sampled_from(["==", "!=", "<=", ">=", "<", ">"]),
                st.sampled_from(["1.0", "1.0.0", "1.2a1", "1.2.post1", "1.2.dev1", "2.0"]),
            ).map(lambda t: f"{t[0]}{t[1]}"),
            st.sampled_from(["~=1.2", "~=1.2.0", "==1.2.*", "!=1.2.*", "===1.2.0", "===foo-bar"]),
        ),
        min_size=0,
        max_size=4,
    ),
    st.sampled_from([None, True, False]),
    st.lists(
        st.sampled_from(["0.9", "1.0", "1.0+local", "1.2.dev0", "1.2a1", "1.2", "1.2.post1", "1.3", "2.0", "foo-bar"]),
        min_size=1,
        max_size=6,
    ),
)
@settings(max_examples=150)
def test_specifier_set_differential(spec_items: list[str], pre_flag: bool | None, candidates: list[str]) -> None:
    spec_str = ", ".join(spec_items)
    pss = ps.SpecifierSet(spec_str, prereleases=pre_flag)
    uss = us.SpecifierSet(spec_str, prereleases=pre_flag)

    assert str(pss) == str(uss)
    assert pss.prereleases == uss.prereleases
    assert pss.is_unsatisfiable() == uss.is_unsatisfiable()

    for cand in candidates:
        for call_pre in (None, True, False):
            assert pss.contains(cand, prereleases=call_pre) == uss.contains(cand, prereleases=call_pre), (
                f"spec={spec_str!r} pre={pre_flag!r} cand={cand!r} call_pre={call_pre!r}"
            )
    for call_pre in (None, True, False):
        assert list(pss.filter(candidates, prereleases=call_pre)) == list(uss.filter(candidates, prereleases=call_pre))


@given(
    st.sampled_from(["requests", "Oslo.Concurrency", "my_pkg-2"]),
    st.lists(st.sampled_from(["dev", "Security", "test_1"]), min_size=0, max_size=2),
    st.sampled_from(["", ">=1.0,<2", " (~=1.2.0,!=1.2.3)"]),
    st.sampled_from(
        [
            "",
            " ; python_version >= '3.9'",
            " ; extra == 'Security' and sys_platform != 'win32'",
            " ; (os_name == 'posix' or os_name == 'nt') and python_full_version >= '3.9.0'",
        ]
    ),
)
@settings(max_examples=80)
def test_requirement_differential(name: str, extras: list[str], spec: str, marker: str) -> None:
    ext_str = f"[{','.join(extras)}]" if extras else ""
    req_str = f"{name}{ext_str}{spec}{marker}"
    pr_obj = pr.Requirement(req_str)
    ur_obj = ur.Requirement(req_str)

    assert str(pr_obj) == str(ur_obj)
    assert pr_obj.name == ur_obj.name
    assert pr_obj.extras == ur_obj.extras
    assert str(pr_obj.specifier) == str(ur_obj.specifier)
    assert (pr_obj.marker is None) == (ur_obj.marker is None)
    if pr_obj.marker is not None and ur_obj.marker is not None:
        assert str(pr_obj.marker) == str(ur_obj.marker)
        assert pr_obj.marker.evaluate({"extra": "security"}) == ur_obj.marker.evaluate({"extra": "security"})

    copied = copy.copy(pr_obj)
    assert copied == pr_obj
    assert hash(copied) == hash(pr_obj)


@given(
    st.sampled_from(
        [
            "python_version >= '3.9'",
            "os.name == 'posix' and sys.platform == 'linux'",
            "platform_machine in 'x86_64 aarch64' or python_full_version < '3.8.0'",
            "'Security' in extras",
            "extra == 'Foo_Bar'",
            "(python_version >= '3.10' and os_name == 'posix') or extra == 'dev'",
        ]
    ),
    st.sampled_from(["metadata", "lock_file", "requirement"]),
)
@settings(max_examples=60)
def test_marker_differential(expr: str, ctx: str) -> None:
    pm_obj = pm.Marker(expr)
    um_obj = um.Marker(expr)
    assert str(pm_obj) == str(um_obj)
    assert repr(pm_obj) == repr(um_obj)

    try:
        u_res = um_obj.evaluate(context=ctx)  # type: ignore[arg-type]
    except um.UndefinedEnvironmentName as ue:
        with pytest.raises(pm.UndefinedEnvironmentName) as pe:
            pm_obj.evaluate(context=ctx)
        assert isinstance(pe.value, KeyError)
        assert str(pe.value) == str(ue)
    else:
        assert pm_obj.evaluate(context=ctx) == u_res


@given(st.text(alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-", min_size=1, max_size=40))
@settings(max_examples=150)
def test_utils_differential(name: str) -> None:
    assert pu.canonicalize_name(name) == uu.canonicalize_name(name)
    assert pu.is_normalized_name(name) == uu.is_normalized_name(name)
    try:
        u_val = uu.canonicalize_name(name, validate=True)
    except uu.InvalidName:
        with pytest.raises(pu.InvalidName):
            pu.canonicalize_name(name, validate=True)
    else:
        assert pu.canonicalize_name(name, validate=True) == u_val


@given(
    st.sampled_from(["py3", "cp312", "py2.py3", "cp311.cp312"]),
    st.sampled_from(["none", "abi3", "cp312"]),
    st.sampled_from(["any", "linux_x86_64", "manylinux_2_17_x86_64.manylinux2014_x86_64"]),
)
def test_tags_differential(interp: str, abi: str, plat: str) -> None:
    tag_s = f"{interp}-{abi}-{plat}"
    pt_set = pt.parse_tag(tag_s)
    ut_set = ut.parse_tag(tag_s)
    assert {str(t) for t in pt_set} == {str(t) for t in ut_set}
