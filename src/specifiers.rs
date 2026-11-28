use std::cmp::Ordering;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyDict, PyFrozenSet, PyList, PyString, PyTuple};

use crate::errors::invalid_specifier_err;
use crate::ffi::extract_str;
use crate::simd::{ascii_lowercase_if_ascii, find_comma};
use crate::version::{parse_version_str, ParsedVersion, Version, VersionNum};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpecOp {
    Arbitrary, // ===
    Eq,        // ==
    Ne,        // !=
    Compat,    // ~=
    Le,        // <=
    Ge,        // >=
    Lt,        // <
    Gt,        // >
}

impl SpecOp {
    pub fn as_str(self) -> &'static str {
        match self {
            SpecOp::Arbitrary => "===",
            SpecOp::Eq => "==",
            SpecOp::Ne => "!=",
            SpecOp::Compat => "~=",
            SpecOp::Le => "<=",
            SpecOp::Ge => ">=",
            SpecOp::Lt => "<",
            SpecOp::Gt => ">",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryKind {
    AfterLocals,
    AfterPosts,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoundPoint {
    NegInf,
    PosInf,
    Version(ParsedVersion),
    Boundary(ParsedVersion, BoundaryKind),
}

impl BoundPoint {
    pub fn cmp_with_version(&self, v: &ParsedVersion) -> Ordering {
        match self {
            BoundPoint::NegInf => Ordering::Less,
            BoundPoint::PosInf => Ordering::Greater,
            BoundPoint::Version(bv) => bv.cmp_core(v),
            BoundPoint::Boundary(bv, kind) => cmp_boundary_to_version(bv, *kind, v),
        }
    }

    pub fn cmp_points(&self, other: &BoundPoint) -> Ordering {
        match (self, other) {
            (BoundPoint::NegInf, BoundPoint::NegInf) => Ordering::Equal,
            (BoundPoint::NegInf, _) => Ordering::Less,
            (_, BoundPoint::NegInf) => Ordering::Greater,
            (BoundPoint::PosInf, BoundPoint::PosInf) => Ordering::Equal,
            (BoundPoint::PosInf, _) => Ordering::Greater,
            (_, BoundPoint::PosInf) => Ordering::Less,
            (BoundPoint::Version(a), BoundPoint::Version(b)) => a.cmp_core(b),
            (BoundPoint::Boundary(a, ka), BoundPoint::Version(b)) => {
                cmp_boundary_to_version(a, *ka, b)
            }
            (BoundPoint::Version(a), BoundPoint::Boundary(b, kb)) => {
                cmp_boundary_to_version(b, *kb, a).reverse()
            }
            (BoundPoint::Boundary(a, ka), BoundPoint::Boundary(b, kb)) => {
                cmp_boundaries(a, *ka, b, *kb)
            }
        }
    }
}

fn cmp_boundary_to_version(b: &ParsedVersion, kind: BoundaryKind, v: &ParsedVersion) -> Ordering {
    let base_ord = b
        .epoch
        .cmp(&v.epoch)
        .then_with(|| b.trimmed_release().cmp(v.trimmed_release()));
    if base_ord != Ordering::Equal {
        return base_ord;
    }
    let (b_pr, b_pn) = pre_rank_parts(b);
    let (v_pr, v_pn) = pre_rank_parts(v);
    let pre_ord = b_pr.cmp(&v_pr).then_with(|| b_pn.cmp(&v_pn));
    if pre_ord != Ordering::Equal {
        return pre_ord;
    }
    match kind {
        BoundaryKind::AfterPosts => {
            // AfterPosts sits after all post-releases of (epoch, release, pre)
            Ordering::Greater
        }
        BoundaryKind::AfterLocals => {
            let b_post = post_rank_parts(b);
            let v_post = post_rank_parts(v);
            let post_ord = b_post.cmp(&v_post);
            if post_ord != Ordering::Equal {
                return post_ord;
            }
            let b_dev = dev_rank_parts(b);
            let v_dev = dev_rank_parts(v);
            let dev_ord = b_dev.cmp(&v_dev);
            if dev_ord != Ordering::Equal {
                return dev_ord;
            }
            // Same post & dev: AfterLocals > any finite or None local.
            Ordering::Greater
        }
    }
}

fn cmp_boundaries(
    a: &ParsedVersion,
    ka: BoundaryKind,
    b: &ParsedVersion,
    kb: BoundaryKind,
) -> Ordering {
    let base_ord = a
        .epoch
        .cmp(&b.epoch)
        .then_with(|| a.trimmed_release().cmp(b.trimmed_release()));
    if base_ord != Ordering::Equal {
        return base_ord;
    }
    let pre_ord = pre_rank_parts(a).cmp(&pre_rank_parts(b));
    if pre_ord != Ordering::Equal {
        return pre_ord;
    }
    match (ka, kb) {
        (BoundaryKind::AfterPosts, BoundaryKind::AfterPosts) => Ordering::Equal,
        (BoundaryKind::AfterPosts, BoundaryKind::AfterLocals) => Ordering::Greater,
        (BoundaryKind::AfterLocals, BoundaryKind::AfterPosts) => Ordering::Less,
        (BoundaryKind::AfterLocals, BoundaryKind::AfterLocals) => post_rank_parts(a)
            .cmp(&post_rank_parts(b))
            .then_with(|| dev_rank_parts(a).cmp(&dev_rank_parts(b))),
    }
}

#[inline]
fn pre_rank_parts(v: &ParsedVersion) -> (i8, VersionNum) {
    if v.pre.is_none() && v.post.is_none() && v.dev.is_some() {
        (-1, VersionNum::Small(0))
    } else if let Some((tag, n)) = &v.pre {
        (*tag as i8, n.clone())
    } else {
        (3, VersionNum::Small(0))
    }
}

#[inline]
fn post_rank_parts(v: &ParsedVersion) -> (u8, VersionNum) {
    match &v.post {
        Some(n) => (1, n.clone()),
        None => (0, VersionNum::Small(0)),
    }
}

#[inline]
fn dev_rank_parts(v: &ParsedVersion) -> (u8, VersionNum) {
    match &v.dev {
        Some(n) => (0, n.clone()),
        None => (1, VersionNum::Small(0)),
    }
}

#[derive(Clone, Debug)]
pub struct RangeBound {
    pub point: BoundPoint,
    pub inclusive: bool,
    pub is_lower: bool,
}

impl RangeBound {
    pub fn lower(point: BoundPoint, inclusive: bool) -> Self {
        let inc = !matches!(point, BoundPoint::NegInf | BoundPoint::PosInf) && inclusive;
        RangeBound {
            point,
            inclusive: inc,
            is_lower: true,
        }
    }

    pub fn upper(point: BoundPoint, inclusive: bool) -> Self {
        let inc = !matches!(point, BoundPoint::NegInf | BoundPoint::PosInf) && inclusive;
        RangeBound {
            point,
            inclusive: inc,
            is_lower: false,
        }
    }

    pub fn cmp_lower(&self, other: &Self) -> Ordering {
        let ord = self.point.cmp_points(&other.point);
        if ord != Ordering::Equal {
            return ord;
        }
        // [v < (v
        match (self.inclusive, other.inclusive) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            _ => Ordering::Equal,
        }
    }

    pub fn cmp_upper(&self, other: &Self) -> Ordering {
        let ord = self.point.cmp_points(&other.point);
        if ord != Ordering::Equal {
            return ord;
        }
        // v) < v]
        match (self.inclusive, other.inclusive) {
            (false, true) => Ordering::Less,
            (true, false) => Ordering::Greater,
            _ => Ordering::Equal,
        }
    }

    #[inline]
    pub fn admits_lower(&self, v: &ParsedVersion) -> bool {
        match self.point.cmp_with_version(v) {
            Ordering::Less => true,
            Ordering::Equal => self.inclusive,
            Ordering::Greater => false,
        }
    }

    #[inline]
    pub fn admits_upper(&self, v: &ParsedVersion) -> bool {
        match self.point.cmp_with_version(v) {
            Ordering::Greater => true,
            Ordering::Equal => self.inclusive,
            Ordering::Less => false,
        }
    }
}

pub type Interval = (RangeBound, RangeBound);

fn min_version() -> ParsedVersion {
    ParsedVersion {
        epoch: VersionNum::Small(0),
        release: vec![VersionNum::Small(0)],
        pre: None,
        post: None,
        dev: Some(VersionNum::Small(0)),
        local: None,
    }
}

fn min_release() -> ParsedVersion {
    ParsedVersion {
        epoch: VersionNum::Small(0),
        release: vec![VersionNum::Small(0)],
        pre: None,
        post: None,
        dev: None,
        local: None,
    }
}

fn first_version_after_locals(v: &ParsedVersion) -> ParsedVersion {
    if let Some(dev) = &v.dev {
        let mut out = v.clone();
        out.dev = Some(dev.succ());
        out.local = None;
        return out;
    }
    let next_post = match &v.post {
        Some(p) => p.succ(),
        None => VersionNum::Small(0),
    };
    let mut out = v.clone();
    out.post = Some(next_post);
    out.dev = Some(VersionNum::Small(0));
    out.local = None;
    out
}

fn boundary_successor(v: &ParsedVersion, kind: BoundaryKind) -> Option<ParsedVersion> {
    match kind {
        BoundaryKind::AfterLocals => Some(first_version_after_locals(v)),
        BoundaryKind::AfterPosts => {
            if let Some((tag, num)) = &v.pre {
                let mut out = v.clone();
                out.pre = Some((*tag, num.succ()));
                out.post = None;
                out.dev = Some(VersionNum::Small(0));
                out.local = None;
                Some(out)
            } else {
                None
            }
        }
    }
}

fn range_is_empty(lower: &RangeBound, upper: &RangeBound) -> bool {
    let up_pt = &upper.point;
    if matches!(up_pt, BoundPoint::PosInf) {
        return false;
    }
    if matches!(lower.point, BoundPoint::NegInf) {
        return match up_pt {
            BoundPoint::NegInf => true,
            BoundPoint::Version(uv) => {
                !upper.inclusive && uv.cmp_core(&min_version()) != Ordering::Greater
            }
            _ => false,
        };
    }
    if let BoundPoint::Boundary(bv, bk) = &lower.point {
        if let Some(succ) = boundary_successor(bv, *bk) {
            return match up_pt.cmp_with_version(&succ) {
                Ordering::Equal => !upper.inclusive,
                Ordering::Less => true,
                Ordering::Greater => false,
            };
        }
    }
    match lower.point.cmp_points(up_pt) {
        Ordering::Equal => !(lower.inclusive && upper.inclusive),
        Ordering::Greater => true,
        Ordering::Less => false,
    }
}

pub fn intersect_intervals(left: &[Interval], right: &[Interval]) -> Vec<Interval> {
    let mut result = Vec::new();
    let mut li = 0;
    let mut ri = 0;
    while li < left.len() && ri < right.len() {
        let (ll, lu) = &left[li];
        let (rl, ru) = &right[ri];
        let lower = if ll.cmp_lower(rl) == Ordering::Greater {
            ll.clone()
        } else {
            rl.clone()
        };
        let upper = if ru.cmp_upper(lu) == Ordering::Less {
            ri += 1;
            ru.clone()
        } else {
            li += 1;
            lu.clone()
        };
        if !range_is_empty(&lower, &upper) {
            result.push((lower, upper));
        }
    }
    result
}

fn base_dev0(v: &ParsedVersion) -> ParsedVersion {
    ParsedVersion {
        epoch: v.epoch.clone(),
        release: v.release.clone(),
        pre: None,
        post: None,
        dev: Some(VersionNum::Small(0)),
        local: None,
    }
}

fn next_prefix_dev0(v: &ParsedVersion) -> ParsedVersion {
    let mut rel = v.release.clone();
    if let Some(last) = rel.last_mut() {
        *last = last.succ();
    }
    ParsedVersion {
        epoch: v.epoch.clone(),
        release: rel,
        pre: None,
        post: None,
        dev: Some(VersionNum::Small(0)),
        local: None,
    }
}

pub fn bounds_for_spec(op: SpecOp, ver_str: &str, spec_ver: &ParsedVersion) -> Vec<Interval> {
    let neg_inf = RangeBound::lower(BoundPoint::NegInf, false);
    let pos_inf = RangeBound::upper(BoundPoint::PosInf, false);

    if ver_str.ends_with(".*") {
        let lower = base_dev0(spec_ver);
        let upper = next_prefix_dev0(spec_ver);
        return if op == SpecOp::Eq {
            vec![(
                RangeBound::lower(BoundPoint::Version(lower), true),
                RangeBound::upper(BoundPoint::Version(upper), false),
            )]
        } else {
            vec![
                (
                    neg_inf,
                    RangeBound::upper(BoundPoint::Version(lower), false),
                ),
                (RangeBound::lower(BoundPoint::Version(upper), true), pos_inf),
            ]
        };
    }

    match op {
        SpecOp::Arbitrary => vec![(neg_inf, pos_inf)],
        SpecOp::Ge => vec![(
            RangeBound::lower(BoundPoint::Version(spec_ver.clone()), true),
            pos_inf,
        )],
        SpecOp::Le => vec![(
            neg_inf,
            RangeBound::upper(
                BoundPoint::Boundary(spec_ver.clone(), BoundaryKind::AfterLocals),
                true,
            ),
        )],
        SpecOp::Gt => {
            if let Some(d) = &spec_ver.dev {
                let mut lb = spec_ver.clone();
                lb.dev = Some(d.succ());
                lb.local = None;
                vec![(RangeBound::lower(BoundPoint::Version(lb), true), pos_inf)]
            } else if let Some(p) = &spec_ver.post {
                let mut lb = spec_ver.clone();
                lb.post = Some(p.succ());
                lb.dev = Some(VersionNum::Small(0));
                lb.local = None;
                vec![(RangeBound::lower(BoundPoint::Version(lb), true), pos_inf)]
            } else {
                vec![(
                    RangeBound::lower(
                        BoundPoint::Boundary(spec_ver.clone(), BoundaryKind::AfterPosts),
                        false,
                    ),
                    pos_inf,
                )]
            }
        }
        SpecOp::Lt => {
            let bound = if spec_ver.is_prerelease() {
                spec_ver.clone()
            } else {
                let mut b = spec_ver.clone();
                b.dev = Some(VersionNum::Small(0));
                b.local = None;
                b
            };
            if bound.cmp_core(&min_version()) != Ordering::Greater {
                return Vec::new();
            }
            vec![(
                neg_inf,
                RangeBound::upper(BoundPoint::Version(bound), false),
            )]
        }
        SpecOp::Compat => {
            let mut prefix = spec_ver.clone();
            if prefix.release.len() > 1 {
                prefix.release.pop();
            }
            let upper = next_prefix_dev0(&prefix);
            vec![(
                RangeBound::lower(BoundPoint::Version(spec_ver.clone()), true),
                RangeBound::upper(BoundPoint::Version(upper), false),
            )]
        }
        SpecOp::Eq => {
            let has_local = ver_str.contains('+');
            let upper_pt = if has_local {
                BoundPoint::Version(spec_ver.clone())
            } else {
                BoundPoint::Boundary(spec_ver.clone(), BoundaryKind::AfterLocals)
            };
            vec![(
                RangeBound::lower(BoundPoint::Version(spec_ver.clone()), true),
                RangeBound::upper(upper_pt, true),
            )]
        }
        SpecOp::Ne => {
            let has_local = ver_str.contains('+');
            let upper_pt = if has_local {
                BoundPoint::Version(spec_ver.clone())
            } else {
                BoundPoint::Boundary(spec_ver.clone(), BoundaryKind::AfterLocals)
            };
            vec![
                (
                    neg_inf,
                    RangeBound::upper(BoundPoint::Version(spec_ver.clone()), false),
                ),
                (RangeBound::lower(upper_pt, false), pos_inf),
            ]
        }
    }
}

#[inline]
pub fn matches_intervals(intervals: &[Interval], v: &ParsedVersion) -> bool {
    for (lo, up) in intervals {
        if !lo.admits_lower(v) {
            return false;
        }
        if up.admits_upper(v) {
            return true;
        }
    }
    false
}

fn nearest_release_above_prerelease(v: &ParsedVersion) -> ParsedVersion {
    if v.pre.is_some() {
        ParsedVersion {
            epoch: v.epoch.clone(),
            release: v.release.clone(),
            pre: None,
            post: None,
            dev: None,
            local: None,
        }
    } else {
        ParsedVersion {
            epoch: v.epoch.clone(),
            release: v.release.clone(),
            pre: None,
            post: v.post.clone(),
            dev: None,
            local: None,
        }
    }
}

fn lowest_release_at_or_above(point: &BoundPoint) -> ParsedVersion {
    match point {
        BoundPoint::NegInf => min_release(),
        BoundPoint::PosInf => min_release(),
        BoundPoint::Boundary(inner, _) => {
            if inner.is_prerelease() {
                nearest_release_above_prerelease(inner)
            } else {
                let next_post = match &inner.post {
                    Some(p) => p.succ(),
                    None => VersionNum::Small(0),
                };
                ParsedVersion {
                    epoch: inner.epoch.clone(),
                    release: inner.release.clone(),
                    pre: None,
                    post: Some(next_post),
                    dev: None,
                    local: None,
                }
            }
        }
        BoundPoint::Version(v) => {
            if !v.is_prerelease() {
                v.clone()
            } else {
                nearest_release_above_prerelease(v)
            }
        }
    }
}

fn ranges_are_prerelease_only(intervals: &[Interval]) -> bool {
    for (lo, up) in intervals {
        let nearest = lowest_release_at_or_above(&lo.point);
        match up.point.cmp_with_version(&nearest) {
            Ordering::Greater => return false,
            Ordering::Equal if up.inclusive => return false,
            _ => {}
        }
    }
    true
}

pub fn parse_single_specifier(input: &str) -> Option<(SpecOp, String, Option<ParsedVersion>)> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (op, rest) = if let Some(r) = trimmed.strip_prefix("===") {
        (SpecOp::Arbitrary, r.trim())
    } else if let Some(r) = trimmed.strip_prefix("~=") {
        (SpecOp::Compat, r.trim())
    } else if let Some(r) = trimmed.strip_prefix("==") {
        (SpecOp::Eq, r.trim())
    } else if let Some(r) = trimmed.strip_prefix("!=") {
        (SpecOp::Ne, r.trim())
    } else if let Some(r) = trimmed.strip_prefix("<=") {
        (SpecOp::Le, r.trim())
    } else if let Some(r) = trimmed.strip_prefix(">=") {
        (SpecOp::Ge, r.trim())
    } else if let Some(r) = trimmed.strip_prefix('<') {
        (SpecOp::Lt, r.trim())
    } else {
        let r = trimmed.strip_prefix('>')?;
        (SpecOp::Gt, r.trim())
    };

    if rest.is_empty() {
        return None;
    }

    if op == SpecOp::Arbitrary {
        // [^\s;)]+
        if rest
            .chars()
            .any(|c| c.is_whitespace() || c == ';' || c == ')')
        {
            return None;
        }
        let parsed = parse_version_str(rest);
        return Some((op, rest.to_owned(), parsed));
    }

    // Standard operators: version cannot contain internal whitespace (check trimmed already).
    if rest.chars().any(char::is_whitespace) {
        return None;
    }

    match op {
        SpecOp::Eq | SpecOp::Ne => {
            if let Some(base) = rest.strip_suffix(".*") {
                // Must be v?(\d+!)?\d+(.\d+)* only (no pre/post/dev/local!)
                let b_str = base.strip_prefix(['v', 'V']).unwrap_or(base);
                if b_str.is_empty() || !is_epoch_release_only(b_str) {
                    return None;
                }
                let pv = parse_version_str(base)?;
                Some((op, rest.to_owned(), Some(pv)))
            } else {
                let pv = parse_version_str(rest)?;
                Some((op, rest.to_owned(), Some(pv)))
            }
        }
        SpecOp::Compat => {
            if rest.ends_with(".*") || rest.contains('+') {
                return None;
            }
            let pv = parse_version_str(rest)?;
            if pv.release.len() < 2 {
                return None;
            }
            Some((op, rest.to_owned(), Some(pv)))
        }
        SpecOp::Le | SpecOp::Ge | SpecOp::Lt | SpecOp::Gt => {
            if rest.ends_with(".*") || rest.contains('+') {
                return None;
            }
            let pv = parse_version_str(rest)?;
            Some((op, rest.to_owned(), Some(pv)))
        }
        SpecOp::Arbitrary => unreachable!(),
    }
}

#[inline]
fn is_epoch_release_only(s: &str) -> bool {
    let body = if let Some((ep, rel)) = s.split_once('!') {
        if ep.is_empty() || !ep.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        rel
    } else {
        s
    };
    if body.is_empty() {
        return false;
    }
    body.split('.')
        .all(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit()))
}

#[inline]
fn fast_match_spec(
    op: SpecOp,
    ver_str: &str,
    spec_ver: Option<&ParsedVersion>,
    parsed: &ParsedVersion,
) -> Option<bool> {
    if parsed.local.is_some()
        || matches!(op, SpecOp::Compat | SpecOp::Arbitrary)
        || ver_str.ends_with(".*")
    {
        return None;
    }
    let sv = spec_ver?;
    let ord = parsed.cmp_core(sv);
    match op {
        SpecOp::Ge => Some(ord != Ordering::Less),
        SpecOp::Le => Some(ord != Ordering::Greater),
        SpecOp::Eq => Some(ord == Ordering::Equal),
        SpecOp::Ne => Some(ord != Ordering::Equal),
        SpecOp::Lt | SpecOp::Gt => {
            if parsed.epoch != sv.epoch || parsed.trimmed_release() != sv.trimmed_release() {
                return Some(if op == SpecOp::Lt {
                    ord == Ordering::Less
                } else {
                    ord == Ordering::Greater
                });
            }
            if op == SpecOp::Lt {
                if sv.pre.is_some() || sv.dev.is_some() {
                    return Some(ord == Ordering::Less);
                }
                if sv.post.is_none() {
                    return Some(false);
                }
                return None;
            }
            // Gt
            if sv.dev.is_some() || sv.post.is_some() {
                return Some(ord == Ordering::Greater);
            }
            Some(ord == Ordering::Greater && parsed.pre != sv.pre)
        }
        _ => None,
    }
}

#[inline]
fn resolve_prereleases(configured: Option<bool>, autodetected: Option<bool>) -> Option<bool> {
    if configured.is_some() {
        configured
    } else if autodetected == Some(true) {
        Some(true)
    } else {
        None
    }
}

#[derive(Clone)]
pub struct SpecData {
    pub op: SpecOp,
    pub version: String,
    pub spec_version: Option<ParsedVersion>,
    pub prereleases: Option<bool>,
    pub intervals: Option<Vec<Interval>>,
}

impl SpecData {
    pub fn canonical_pair(&self) -> (SpecOp, String) {
        if self.op == SpecOp::Arbitrary || self.version.ends_with(".*") {
            return (self.op, self.version.clone());
        }
        if let Some(sv) = &self.spec_version {
            let canon = if self.op == SpecOp::Compat {
                sv.format_str()
            } else {
                sv.trim_release_keep_one().format_str()
            };
            (self.op, canon)
        } else {
            (self.op, self.version.clone())
        }
    }

    pub fn effective_prereleases(&self) -> Option<bool> {
        if self.prereleases.is_some() {
            return self.prereleases;
        }
        if self.op == SpecOp::Ne {
            return Some(false);
        }
        if self.op == SpecOp::Eq && self.version.ends_with(".*") {
            return Some(false);
        }
        self.spec_version.as_ref().map(|v| v.is_prerelease())
    }

    pub fn get_intervals(&mut self) -> &[Interval] {
        if self.intervals.is_none() {
            let ivs = if self.op == SpecOp::Arbitrary {
                vec![(
                    RangeBound::lower(BoundPoint::NegInf, false),
                    RangeBound::upper(BoundPoint::PosInf, false),
                )]
            } else if let Some(sv) = &self.spec_version {
                bounds_for_spec(self.op, &self.version, sv)
            } else {
                Vec::new()
            };
            self.intervals = Some(ivs);
        }
        self.intervals.as_deref().unwrap_or(&[])
    }

    pub fn contains_parsed(&mut self, parsed: &ParsedVersion, prereleases: Option<bool>) -> bool {
        let pre = match prereleases {
            Some(b) => Some(b),
            None => resolve_prereleases(self.prereleases, self.effective_prereleases()),
        };
        if pre == Some(false) && parsed.is_prerelease() {
            return false;
        }
        if let Some(b) = fast_match_spec(self.op, &self.version, self.spec_version.as_ref(), parsed)
        {
            return b;
        }
        let ivs = self.get_intervals();
        matches_intervals(ivs, parsed)
    }
}

#[pyclass(subclass, module = "ppackaging.specifiers")]
pub struct Specifier {
    pub data: SpecData,
}

impl Specifier {
    pub fn from_data(data: SpecData) -> Self {
        Specifier { data }
    }
}

fn unpack_spec_init_args<'py>(
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
    arg_name: &str,
    cls_name: &str,
) -> PyResult<(Option<Bound<'py, PyAny>>, Option<bool>)> {
    let nargs = args.len();
    if nargs > 2 {
        return Err(PyTypeError::new_err(format!(
            "{cls_name}.__init__() takes from 1 to 3 positional arguments but {} were given",
            nargs + 1
        )));
    }
    let mut first = if nargs >= 1 {
        Some(args.get_item(0)?)
    } else {
        None
    };
    let mut second = if nargs == 2 {
        Some(args.get_item(1)?)
    } else {
        None
    };
    if let Some(kw) = kwargs {
        for (k, v) in kw.iter() {
            let key_cow = k.cast::<PyString>()?.to_cow()?;
            let key = key_cow.as_ref();
            if key == arg_name {
                if first.is_some() {
                    return Err(PyTypeError::new_err(format!(
                        "{cls_name}.__init__() got multiple values for argument '{arg_name}'"
                    )));
                }
                first = Some(v);
            } else if key == "prereleases" {
                if second.is_some() {
                    return Err(PyTypeError::new_err(format!(
                        "{cls_name}.__init__() got multiple values for argument 'prereleases'"
                    )));
                }
                second = Some(v);
            } else {
                return Err(PyTypeError::new_err(format!(
                    "{cls_name}.__init__() got an unexpected keyword argument '{key}'"
                )));
            }
        }
    }
    let prereleases = match second {
        None => None,
        Some(val) => val.extract::<Option<bool>>()?,
    };
    Ok((first, prereleases))
}

#[pymethods]
impl Specifier {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        Specifier {
            data: SpecData {
                op: SpecOp::Eq,
                version: "0".to_owned(),
                spec_version: parse_version_str("0"),
                prereleases: None,
                intervals: None,
            },
        }
    }

    #[pyo3(name = "__init__")]
    #[pyo3(signature = (*args, **kwargs))]
    fn init(
        &mut self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let (spec, prereleases) = unpack_spec_init_args(args, kwargs, "spec", "Specifier")?;
        let borrowed;
        let s = match &spec {
            None => "",
            Some(sp_obj) => {
                borrowed = extract_str(sp_obj, "spec")?;
                borrowed.as_str()
            }
        };
        let Some((op, version, spec_version)) = parse_single_specifier(s) else {
            let repr = match &spec {
                Some(sp_obj) => sp_obj
                    .repr()
                    .map(|r| r.to_string())
                    .unwrap_or_else(|_| format!("{s:?}")),
                None => "''".to_owned(),
            };
            return Err(invalid_specifier_err(
                py,
                format!("Invalid specifier: {repr}"),
            ));
        };
        self.data = SpecData {
            op,
            version,
            spec_version,
            prereleases,
            intervals: None,
        };
        Ok(())
    }

    #[classattr]
    #[pyo3(name = "__match_args__")]
    const MATCH_ARGS: (&'static str,) = ("_str",);

    #[classattr]
    #[pyo3(name = "_specifier_regex_str")]
    const SPECIFIER_REGEX_STR: &'static str = r"(?:(?:===\s*[^\s;)]+)|(?:(?:==|!=)\s*v?(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*(?:\.\*|(?a:[-_\.]?(?:alpha|beta|preview|pre|a|b|c|rc)[-_\.]?[0-9]*)?(?a:(?:-[0-9]+)|(?:[-_\.]?(?:post|rev|r)[-_\.]?[0-9]*))?(?a:[-_\.]?dev[-_\.]?[0-9]*)?(?a:\+[a-z0-9]+(?:[-_\.][a-z0-9]+)*)?)?)|(?:~=\s*v?(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)+(?a:[-_\.]?(?:alpha|beta|preview|pre|a|b|c|rc)[-_\.]?[0-9]*)?(?a:(?:-[0-9]+)|(?:[-_\.]?(?:post|rev|r)[-_\.]?[0-9]*))?(?a:[-_\.]?dev[-_\.]?[0-9]*)?)|(?:(?:<=|>=|<|>)\s*v?(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*(?a:[-_\.]?(?:alpha|beta|preview|pre|a|b|c|rc)[-_\.]?[0-9]*)?(?a:(?:-[0-9]+)|(?:[-_\.]?(?:post|rev|r)[-_\.]?[0-9]*))?(?a:[-_\.]?dev[-_\.]?[0-9]*)?))";

    #[classattr]
    #[pyo3(name = "_operators")]
    fn operators(py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("~=", "compatible")?;
        d.set_item("==", "equal")?;
        d.set_item("!=", "not_equal")?;
        d.set_item("<=", "less_than_equal")?;
        d.set_item(">=", "greater_than_equal")?;
        d.set_item("<", "less_than")?;
        d.set_item(">", "greater_than")?;
        d.set_item("===", "arbitrary")?;
        Ok(d.unbind())
    }

    #[getter]
    fn _str(&self) -> String {
        format!("{}{}", self.data.op.as_str(), self.data.version)
    }

    #[getter]
    fn operator(&self) -> &str {
        self.data.op.as_str()
    }

    #[getter]
    fn version(&self) -> &str {
        &self.data.version
    }

    #[getter]
    fn _spec(&self) -> (&str, &str) {
        (self.data.op.as_str(), &self.data.version)
    }

    #[getter]
    fn _prereleases(&self) -> Option<bool> {
        self.data.prereleases
    }

    #[setter(_prereleases)]
    fn set_prereleases_py(&mut self, value: Option<bool>) {
        self.data.prereleases = value;
    }

    #[getter]
    fn prereleases(&self) -> Option<bool> {
        self.data.effective_prereleases()
    }

    #[setter]
    fn set_prereleases(&mut self, value: Option<bool>) {
        self.data.prereleases = value;
    }

    #[getter]
    fn _canonical_spec(&self) -> (String, String) {
        let (op, v) = self.data.canonical_pair();
        (op.as_str().to_owned(), v)
    }

    fn _get_spec_version(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.data.spec_version {
            None => Ok(py.None()),
            Some(pv) => Ok(Py::new(py, Version::from_parsed(pv.clone()))?.into_any()),
        }
    }

    fn _to_intervals(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ranges_mod = py.import("ppackaging._ranges")?;
        if self.data.op == SpecOp::Arbitrary {
            return Ok(ranges_mod.getattr("FULL_RANGE")?.unbind());
        }
        let sv = self._get_spec_version(py)?;
        Ok(ranges_mod
            .call_method1(
                "bounds_for_spec",
                (self.data.op.as_str(), self.data.version.as_str(), sv),
            )?
            .unbind())
    }

    fn __str__(&self) -> String {
        format!("{}{}", self.data.op.as_str(), self.data.version)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let cls_name = slf.get_type().name()?;
        let b = slf.borrow();
        let s = format!("{}{}", b.data.op.as_str(), b.data.version);
        let s_repr = PyString::new(py, &s).repr()?;
        if b.data.prereleases.is_some() {
            let eff = b.data.effective_prereleases();
            let pre_str = match eff {
                Some(true) => ", prereleases=True",
                Some(false) => ", prereleases=False",
                None => ", prereleases=None",
            };
            Ok(format!("<{cls_name}({s_repr}{pre_str})>"))
        } else {
            Ok(format!("<{cls_name}({s_repr})>"))
        }
    }

    fn __hash__(&self) -> u64 {
        let (op, ver) = self.data.canonical_pair();
        let mut h = DefaultHasher::new();
        op.hash(&mut h);
        ver.hash(&mut h);
        h.finish()
    }

    fn __richcmp__(
        slf: &Bound<'_, Self>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Ok(py.NotImplemented());
        }
        let other_pair = if let Ok(o) = other.cast::<Specifier>() {
            o.borrow().data.canonical_pair()
        } else if let Ok(s_cow) = extract_str(other, "other") {
            if let Some((sop, ver, sv)) = parse_single_specifier(s_cow.as_str()) {
                SpecData {
                    op: sop,
                    version: ver,
                    spec_version: sv,
                    prereleases: None,
                    intervals: None,
                }
                .canonical_pair()
            } else {
                return Ok(py.NotImplemented());
            }
        } else {
            return Ok(py.NotImplemented());
        };
        let eq = slf.borrow().data.canonical_pair() == other_pair;
        let res = if matches!(op, CompareOp::Eq) { eq } else { !eq };
        Ok(PyBool::new(py, res).to_owned().into_any().unbind())
    }

    #[pyo3(signature = (**kwargs))]
    fn __replace__(
        slf: &Bound<'_, Self>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let cur = &slf.borrow().data;
        let mut new_op = cur.op.as_str().to_owned();
        let mut new_ver = cur.version.clone();
        let mut new_pre = cur.prereleases;
        if let Some(kw) = kwargs {
            for (k_obj, v_obj) in kw.iter() {
                let k = k_obj.extract::<String>()?;
                match k.as_str() {
                    "operator" => new_op = extract_str(&v_obj, "operator")?.into_owned(),
                    "version" => new_ver = extract_str(&v_obj, "version")?.into_owned(),
                    "prereleases" => {
                        new_pre = if v_obj.is_none() {
                            None
                        } else {
                            Some(v_obj.extract::<bool>()?)
                        };
                    }
                    _ => {
                        return Err(PyTypeError::new_err(format!(
                            "Specifier.__replace__() got an unexpected keyword argument {k:?}"
                        )));
                    }
                }
            }
        }
        if new_op == cur.op.as_str() && new_ver == cur.version && new_pre == cur.prereleases {
            return Ok(slf.clone().into_any().unbind());
        }
        let cls = slf.get_type();
        let spec_str = format!("{new_op}{new_ver}");
        let d = PyDict::new(py);
        d.set_item("prereleases", new_pre)?;
        Ok(cls.call((spec_str,), Some(&d))?.unbind())
    }

    fn __contains__(&mut self, item: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.contains(item, None)
    }

    #[pyo3(signature = (item, prereleases=None))]
    pub fn contains(
        &mut self,
        item: &Bound<'_, PyAny>,
        prereleases: Option<bool>,
    ) -> PyResult<bool> {
        if self.data.op == SpecOp::Arbitrary {
            let item_str: String = if let Ok(v) = item.cast::<Version>() {
                v.borrow().parsed.format_str()
            } else {
                extract_str(item, "item")?.into_owned()
            };
            let matches_str = if let Some(l1) = ascii_lowercase_if_ascii(item_str.as_bytes()) {
                if let Some(l2) = ascii_lowercase_if_ascii(self.data.version.as_bytes()) {
                    l1 == l2
                } else {
                    item_str.to_lowercase() == self.data.version.to_lowercase()
                }
            } else {
                item_str.to_lowercase() == self.data.version.to_lowercase()
            };
            if !matches_str {
                return Ok(false);
            }
            let pre = match prereleases {
                Some(b) => Some(b),
                None => {
                    resolve_prereleases(self.data.prereleases, self.data.effective_prereleases())
                }
            };
            if pre == Some(false) {
                if let Ok(v) = item.cast::<Version>() {
                    if v.borrow().parsed.is_prerelease() {
                        return Ok(false);
                    }
                } else if let Some(pv) = parse_version_str(&item_str) {
                    if pv.is_prerelease() {
                        return Ok(false);
                    }
                }
            }
            return Ok(true);
        }

        let parsed_owned: Option<ParsedVersion>;
        let parsed: &ParsedVersion = if let Ok(v) = item.cast::<Version>() {
            parsed_owned = Some(v.borrow().parsed.clone());
            parsed_owned.as_ref().expect("just set")
        } else if let Ok(s_cow) = extract_str(item, "item") {
            parsed_owned = parse_version_str(s_cow.as_str());
            match parsed_owned.as_ref() {
                Some(p) => p,
                None => return Ok(false),
            }
        } else {
            return Ok(false);
        };

        Ok(self.data.contains_parsed(parsed, prereleases))
    }

    #[pyo3(signature = (iterable, prereleases=None, key=None))]
    fn filter<'py>(
        &mut self,
        py: Python<'py>,
        iterable: &Bound<'py, PyAny>,
        prereleases: Option<bool>,
        key: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let pre = match prereleases {
            Some(b) => Some(b),
            None => resolve_prereleases(self.data.prereleases, self.data.effective_prereleases()),
        };

        let key_opt = key.filter(|k| !k.is_none());
        let mut results: Vec<Py<PyAny>> = Vec::new();
        let mut prerelease_buffer: Vec<Py<PyAny>> = Vec::new();
        let mut arbitrary_strings: Vec<Py<PyAny>> = Vec::new();
        let mut found_final = false;

        let is_arb = self.data.op == SpecOp::Arbitrary;
        let spec_lower = if is_arb {
            self.data.version.to_lowercase()
        } else {
            String::new()
        };
        if !is_arb {
            let _ = self.data.get_intervals();
        }
        let intervals = self.data.intervals.as_deref().unwrap_or(&[]);

        let iter = iterable.try_iter()?;
        for item_res in iter {
            let item = item_res?;
            let target = if let Some(kf) = key_opt {
                kf.call1((&item,))?
            } else {
                item.clone()
            };

            if is_arb {
                let s = target.str()?.to_cow()?.into_owned();
                if s.to_lowercase() != spec_lower {
                    continue;
                }
                let parsed = if let Ok(v) = target.cast::<Version>() {
                    Some(v.borrow().parsed.clone())
                } else {
                    parse_version_str(&s)
                };
                match pre {
                    Some(true) => results.push(item.unbind()),
                    Some(false) => {
                        if parsed.as_ref().is_none_or(|p| !p.is_prerelease()) {
                            results.push(item.unbind());
                        }
                    }
                    None => match parsed {
                        None => {
                            if found_final {
                                results.push(item.unbind());
                            } else {
                                arbitrary_strings.push(item.clone().unbind());
                                prerelease_buffer.push(item.unbind());
                            }
                        }
                        Some(p) if !p.is_prerelease() => {
                            if !found_final {
                                results.append(&mut arbitrary_strings);
                                prerelease_buffer.clear();
                                found_final = true;
                            }
                            results.push(item.unbind());
                        }
                        Some(_) => {
                            if !found_final {
                                prerelease_buffer.push(item.unbind());
                            }
                        }
                    },
                }
                continue;
            }

            let parsed_owned: Option<ParsedVersion> = if let Ok(v) = target.cast::<Version>() {
                Some(v.borrow().parsed.clone())
            } else if let Ok(s_cow) = extract_str(&target, "item") {
                parse_version_str(s_cow.as_str())
            } else {
                None
            };
            let Some(parsed) = parsed_owned else {
                continue;
            };
            if pre == Some(false) && parsed.is_prerelease() {
                continue;
            }
            if !matches_intervals(intervals, &parsed) {
                continue;
            }
            if pre.is_some() {
                results.push(item.unbind());
            } else if !parsed.is_prerelease() {
                found_final = true;
                results.push(item.unbind());
            } else if !found_final {
                prerelease_buffer.push(item.unbind());
            }
        }

        if pre.is_none() && !found_final && !prerelease_buffer.is_empty() {
            results.extend(prerelease_buffer);
        }

        let list = PyList::new(py, results)?;
        Ok(list.try_iter()?.into_any())
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let spec_pair = PyTuple::new(py, [self.data.op.as_str(), self.data.version.as_str()])?;
        PyTuple::new(
            py,
            [
                spec_pair.into_any().unbind(),
                self.data.prereleases.into_pyobject(py)?.into_any().unbind(),
            ],
        )
    }

    fn __setstate__(&mut self, state: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(tup) = state.cast::<PyTuple>() {
            if tup.len() == 2 {
                let first = tup.get_item(0)?;
                let second = tup.get_item(1)?;
                if let Ok(spec_tup) = first.cast::<PyTuple>() {
                    if spec_tup.len() == 2 {
                        let op_s: String = spec_tup.get_item(0)?.extract()?;
                        let ver_s: String = spec_tup.get_item(1)?.extract()?;
                        let pre: Option<bool> = second.extract()?;
                        let full = format!("{op_s}{ver_s}");
                        if let Some((op, version, spec_version)) = parse_single_specifier(&full) {
                            self.data = SpecData {
                                op,
                                version,
                                spec_version,
                                prereleases: pre,
                                intervals: None,
                            };
                            return Ok(());
                        }
                    }
                } else if let Ok(slot_dict) = second.cast::<PyDict>() {
                    if let Some(spec_val) = slot_dict.get_item("_spec")? {
                        let spec_tup = spec_val.cast::<PyTuple>()?;
                        let op_s: String = spec_tup.get_item(0)?.extract()?;
                        let ver_s: String = spec_tup.get_item(1)?.extract()?;
                        let pre: Option<bool> = match slot_dict.get_item("_prereleases")? {
                            Some(p) => p.extract()?,
                            None => None,
                        };
                        let full = format!("{op_s}{ver_s}");
                        if let Some((op, version, spec_version)) = parse_single_specifier(&full) {
                            self.data = SpecData {
                                op,
                                version,
                                spec_version,
                                prereleases: pre,
                                intervals: None,
                            };
                            return Ok(());
                        }
                    }
                }
            }
        }
        if let Ok(d) = state.cast::<PyDict>() {
            if let Some(spec_val) = d.get_item("_spec")? {
                let spec_tup = spec_val.cast::<PyTuple>()?;
                let op_s: String = spec_tup.get_item(0)?.extract()?;
                let ver_s: String = spec_tup.get_item(1)?.extract()?;
                let pre: Option<bool> = match d.get_item("_prereleases")? {
                    Some(p) => p.extract()?,
                    None => None,
                };
                let full = format!("{op_s}{ver_s}");
                if let Some((op, version, spec_version)) = parse_single_specifier(&full) {
                    self.data = SpecData {
                        op,
                        version,
                        spec_version,
                        prereleases: pre,
                        intervals: None,
                    };
                    return Ok(());
                }
            }
        }
        Err(PyTypeError::new_err(format!(
            "Cannot restore Specifier from {state:?}"
        )))
    }
}

#[pyclass(subclass, module = "ppackaging.specifiers")]
pub struct SpecifierSet {
    pub specs: Vec<Py<Specifier>>,
    pub prereleases: Option<bool>,
    pub has_arbitrary: bool,
    pub canonicalized: bool,
    pub intervals: Option<Vec<Interval>>,
    pub is_unsat_cache: Option<bool>,
}

impl SpecifierSet {
    pub fn empty() -> Self {
        SpecifierSet {
            specs: Vec::new(),
            prereleases: None,
            has_arbitrary: false,
            canonicalized: true,
            intervals: None,
            is_unsat_cache: None,
        }
    }

    pub fn deep_clone(&self, py: Python<'_>) -> PyResult<Self> {
        let mut cloned_specs = Vec::with_capacity(self.specs.len());
        for sp in &self.specs {
            let data = sp.borrow(py).data.clone();
            cloned_specs.push(Py::new(py, Specifier::from_data(data))?);
        }
        Ok(SpecifierSet {
            specs: cloned_specs,
            prereleases: self.prereleases,
            has_arbitrary: self.has_arbitrary,
            canonicalized: self.canonicalized,
            intervals: self.intervals.clone(),
            is_unsat_cache: self.is_unsat_cache,
        })
    }

    pub fn from_str_internal(py: Python<'_>, s: &str, prereleases: Option<bool>) -> PyResult<Self> {
        let mut specs = Vec::new();
        let mut has_arbitrary = false;
        let mut pos = 0usize;
        let bytes = s.as_bytes();
        let len = bytes.len();

        while pos < len {
            let comma_rel = find_comma(&bytes[pos..]);
            let end = pos + comma_rel;
            let raw_part = &s[pos..end];
            let part = raw_part.trim();
            if !part.is_empty() {
                let Some((op, version, spec_version)) = parse_single_specifier(part) else {
                    return Err(invalid_specifier_err(
                        py,
                        format!("Invalid specifier: {part:?}"),
                    ));
                };
                if op == SpecOp::Arbitrary {
                    has_arbitrary = true;
                }
                let sp = Py::new(
                    py,
                    Specifier::from_data(SpecData {
                        op,
                        version,
                        spec_version,
                        prereleases: None,
                        intervals: None,
                    }),
                )?;
                specs.push(sp);
            }
            pos = if end < len { end + 1 } else { len };
        }
        let canonicalized = specs.len() <= 1;
        Ok(SpecifierSet {
            specs,
            prereleases,
            has_arbitrary,
            canonicalized,
            intervals: None,
            is_unsat_cache: None,
        })
    }

    fn ensure_canonicalized(&mut self, py: Python<'_>) {
        if self.canonicalized {
            return;
        }
        let mut items: Vec<(String, Py<Specifier>)> = self
            .specs
            .iter()
            .map(|sp| {
                let b = sp.borrow(py);
                let s = format!("{}{}", b.data.op.as_str(), b.data.version);
                (s, sp.clone_ref(py))
            })
            .collect();
        items.sort_by(|a, b| a.0.cmp(&b.0));
        // Deduplicate preserving order of canonical equality (matching dict.fromkeys)
        let mut deduped: Vec<Py<Specifier>> = Vec::with_capacity(items.len());
        let mut seen: Vec<(SpecOp, String)> = Vec::with_capacity(items.len());
        for (_, sp) in items {
            let pair = sp.borrow(py).data.canonical_pair();
            if !seen.contains(&pair) {
                seen.push(pair);
                deduped.push(sp);
            }
        }
        self.specs = deduped;
        self.canonicalized = true;
    }

    fn ensure_intervals(&mut self, py: Python<'_>) -> &[Interval] {
        if self.intervals.is_none() {
            if self.specs.is_empty() {
                self.intervals = Some(vec![(
                    RangeBound::lower(BoundPoint::NegInf, false),
                    RangeBound::upper(BoundPoint::PosInf, false),
                )]);
            } else {
                let mut cur = self.specs[0].borrow_mut(py).data.get_intervals().to_vec();
                for sp in &self.specs[1..] {
                    let mut sp_ref = sp.borrow_mut(py);
                    let rhs = sp_ref.data.get_intervals();
                    cur = intersect_intervals(&cur, rhs);
                    if cur.is_empty() {
                        break;
                    }
                }
                self.intervals = Some(cur);
            }
        }
        self.intervals.as_deref().unwrap_or(&[])
    }

    fn effective_prereleases(&self, py: Python<'_>) -> Option<bool> {
        if self.prereleases.is_some() {
            return self.prereleases;
        }
        if self.specs.is_empty() {
            return None;
        }
        for sp in &self.specs {
            if sp.borrow(py).data.effective_prereleases() == Some(true) {
                return Some(true);
            }
        }
        None
    }

    pub fn canonical_string(&mut self, py: Python<'_>) -> String {
        self.ensure_canonicalized(py);
        let mut out = String::new();
        for (idx, sp) in self.specs.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let b = sp.borrow(py);
            out.push_str(b.data.op.as_str());
            out.push_str(&b.data.version);
        }
        out
    }
}

#[pymethods]
impl SpecifierSet {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        SpecifierSet::empty()
    }

    #[pyo3(name = "__init__")]
    #[pyo3(signature = (*args, **kwargs))]
    fn init(
        &mut self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let (specifiers, prereleases) =
            unpack_spec_init_args(args, kwargs, "specifiers", "SpecifierSet")?;
        let Some(spec_obj) = specifiers.as_ref() else {
            *self = SpecifierSet::empty();
            self.prereleases = prereleases;
            return Ok(());
        };
        if spec_obj.is_instance_of::<PyString>()
            || spec_obj.is_instance_of::<PyBytes>()
            || spec_obj.is_instance_of::<PyByteArray>()
        {
            let s_cow = extract_str(spec_obj, "specifiers")?;
            *self = SpecifierSet::from_str_internal(py, s_cow.as_str(), prereleases)?;
            return Ok(());
        }
        // Iterable of Specifier | str
        let mut specs = Vec::new();
        let mut has_arbitrary = false;
        let iter = spec_obj.try_iter()?;
        for elem_res in iter {
            let elem = elem_res?;
            if let Ok(sp) = elem.cast::<Specifier>() {
                if sp.borrow().data.op == SpecOp::Arbitrary {
                    has_arbitrary = true;
                }
                specs.push(sp.clone().unbind());
            } else {
                let s_cow = extract_str(&elem, "specifier")?;
                let s = s_cow.as_str();
                let Some((op, version, spec_version)) = parse_single_specifier(s) else {
                    let repr = elem
                        .repr()
                        .map(|r| r.to_string())
                        .unwrap_or_else(|_| format!("{s:?}"));
                    return Err(invalid_specifier_err(
                        py,
                        format!("Invalid specifier: {repr}"),
                    ));
                };
                if op == SpecOp::Arbitrary {
                    has_arbitrary = true;
                }
                specs.push(Py::new(
                    py,
                    Specifier::from_data(SpecData {
                        op,
                        version,
                        spec_version,
                        prereleases: None,
                        intervals: None,
                    }),
                )?);
            }
        }
        let canonicalized = specs.len() <= 1;
        *self = SpecifierSet {
            specs,
            prereleases,
            has_arbitrary,
            canonicalized,
            intervals: None,
            is_unsat_cache: None,
        };
        Ok(())
    }

    #[classattr]
    #[pyo3(name = "__match_args__")]
    const MATCH_ARGS: (&'static str,) = ("_str",);

    #[classattr]
    #[pyo3(name = "_specifier_regex_str")]
    const SPECIFIER_REGEX_STR: &'static str = r"(?:(?:===\s*[^\s;)]+)|(?:(?:==|!=)\s*v?(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*(?:\.\*|(?a:[-_\.]?(?:alpha|beta|preview|pre|a|b|c|rc)[-_\.]?[0-9]*)?(?a:(?:-[0-9]+)|(?:[-_\.]?(?:post|rev|r)[-_\.]?[0-9]*))?(?a:[-_\.]?dev[-_\.]?[0-9]*)?(?a:\+[a-z0-9]+(?:[-_\.][a-z0-9]+)*)?)?)|(?:~=\s*v?(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)+(?a:[-_\.]?(?:alpha|beta|preview|pre|a|b|c|rc)[-_\.]?[0-9]*)?(?a:(?:-[0-9]+)|(?:[-_\.]?(?:post|rev|r)[-_\.]?[0-9]*))?(?a:[-_\.]?dev[-_\.]?[0-9]*)?)|(?:(?:<=|>=|<|>)\s*v?(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*(?a:[-_\.]?(?:alpha|beta|preview|pre|a|b|c|rc)[-_\.]?[0-9]*)?(?a:(?:-[0-9]+)|(?:[-_\.]?(?:post|rev|r)[-_\.]?[0-9]*))?(?a:[-_\.]?dev[-_\.]?[0-9]*)?))";

    #[getter]
    fn _str(&mut self, py: Python<'_>) -> String {
        self.canonical_string(py)
    }

    #[getter]
    fn _specs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<Py<PyAny>> = self
            .specs
            .iter()
            .map(|s| s.clone_ref(py).into_any())
            .collect();
        PyTuple::new(py, items)
    }

    #[getter]
    fn _prereleases(&self) -> Option<bool> {
        self.prereleases
    }

    #[setter(_prereleases)]
    fn set_prereleases_py(&mut self, value: Option<bool>) {
        self.prereleases = value;
        self.is_unsat_cache = None;
    }

    #[getter]
    fn prereleases(&self, py: Python<'_>) -> Option<bool> {
        self.effective_prereleases(py)
    }

    #[setter]
    fn set_prereleases(&mut self, value: Option<bool>) {
        self.prereleases = value;
        self.is_unsat_cache = None;
    }

    #[getter]
    fn _has_arbitrary(&self) -> bool {
        self.has_arbitrary
    }

    pub fn _canonical_specs<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        self.ensure_canonicalized(py);
        let items: Vec<Py<PyAny>> = self
            .specs
            .iter()
            .map(|s| s.clone_ref(py).into_any())
            .collect();
        PyTuple::new(py, items)
    }

    fn __str__(&mut self, py: Python<'_>) -> String {
        self.canonical_string(py)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let cls_name = slf.get_type().name()?;
        let mut b = slf.borrow_mut();
        let s = b.canonical_string(py);
        let s_repr = PyString::new(py, &s).repr()?;
        if b.prereleases.is_some() {
            let eff = b.effective_prereleases(py);
            let pre_str = match eff {
                Some(true) => ", prereleases=True",
                Some(false) => ", prereleases=False",
                None => ", prereleases=None",
            };
            Ok(format!("<{cls_name}({s_repr}{pre_str})>"))
        } else {
            Ok(format!("<{cls_name}({s_repr})>"))
        }
    }

    fn __len__(&self) -> usize {
        self.specs.len()
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let items: Vec<Py<PyAny>> = self
            .specs
            .iter()
            .map(|s| s.clone_ref(py).into_any())
            .collect();
        let tup = PyTuple::new(py, items)?;
        Ok(tup.try_iter()?.into_any())
    }

    fn __hash__(&mut self, py: Python<'_>) -> u64 {
        self.ensure_canonicalized(py);
        let mut h = DefaultHasher::new();
        self.specs.len().hash(&mut h);
        for sp in &self.specs {
            let (op, ver) = sp.borrow(py).data.canonical_pair();
            op.hash(&mut h);
            ver.hash(&mut h);
        }
        h.finish()
    }

    fn __and__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let other_ss: Py<SpecifierSet> = if let Ok(ss) = other.cast::<SpecifierSet>() {
            ss.clone().unbind()
        } else if let Ok(s_cow) = extract_str(other, "other") {
            Py::new(
                py,
                SpecifierSet::from_str_internal(py, s_cow.as_str(), None)?,
            )?
        } else {
            return Ok(py.NotImplemented());
        };

        let ob = other_ss.borrow(py);
        let combined_pre = if self.prereleases.is_none() || self.prereleases == ob.prereleases {
            ob.prereleases
        } else if ob.prereleases.is_none() {
            self.prereleases
        } else {
            return Err(PyValueError::new_err(
                "Cannot combine SpecifierSets with True and False prerelease overrides.",
            ));
        };

        let mut specs = Vec::with_capacity(self.specs.len() + ob.specs.len());
        for s in &self.specs {
            specs.push(s.clone_ref(py));
        }
        for s in &ob.specs {
            specs.push(s.clone_ref(py));
        }
        let canonicalized = specs.len() <= 1;
        let has_arbitrary = self.has_arbitrary || ob.has_arbitrary;
        Ok(Py::new(
            py,
            SpecifierSet {
                specs,
                prereleases: combined_pre,
                has_arbitrary,
                canonicalized,
                intervals: None,
                is_unsat_cache: None,
            },
        )?
        .into_any())
    }

    fn __richcmp__(
        slf: &Bound<'_, Self>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Ok(py.NotImplemented());
        }
        let other_ss: Py<SpecifierSet> = if let Ok(ss) = other.cast::<SpecifierSet>() {
            ss.clone().unbind()
        } else if let Ok(sp) = other.cast::<Specifier>() {
            let s = sp.borrow()._str();
            Py::new(py, SpecifierSet::from_str_internal(py, &s, None)?)?
        } else if let Ok(s_cow) = extract_str(other, "other") {
            match SpecifierSet::from_str_internal(py, s_cow.as_str(), None) {
                Ok(ss) => Py::new(py, ss)?,
                Err(_) => return Ok(py.NotImplemented()),
            }
        } else {
            return Ok(py.NotImplemented());
        };

        let mut a = slf.borrow_mut();
        a.ensure_canonicalized(py);
        let a_pairs: Vec<(SpecOp, String)> = a
            .specs
            .iter()
            .map(|s| s.borrow(py).data.canonical_pair())
            .collect();
        drop(a);

        let mut b = other_ss.borrow_mut(py);
        b.ensure_canonicalized(py);
        let b_pairs: Vec<(SpecOp, String)> = b
            .specs
            .iter()
            .map(|s| s.borrow(py).data.canonical_pair())
            .collect();

        let eq = a_pairs == b_pairs;
        let res = if matches!(op, CompareOp::Eq) { eq } else { !eq };
        Ok(PyBool::new(py, res).to_owned().into_any().unbind())
    }

    #[pyo3(signature = (**kwargs))]
    fn __replace__(
        slf: &Bound<'_, Self>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let cur_pre = slf.borrow().prereleases;
        let mut spec_override: Option<Py<PyAny>> = None;
        let mut new_pre = cur_pre;
        if let Some(kw) = kwargs {
            for (k_obj, v_obj) in kw.iter() {
                let k = k_obj.extract::<String>()?;
                match k.as_str() {
                    "specifiers" => spec_override = Some(v_obj.unbind()),
                    "prereleases" => {
                        new_pre = if v_obj.is_none() {
                            None
                        } else {
                            Some(v_obj.extract::<bool>()?)
                        };
                    }
                    _ => {
                        return Err(PyTypeError::new_err(format!(
                            "SpecifierSet.__replace__() got an unexpected keyword argument {k:?}"
                        )));
                    }
                }
            }
        }
        if spec_override.is_none() && new_pre == cur_pre {
            return Ok(slf.clone().into_any().unbind());
        }
        let cls = slf.get_type();
        let specs_arg: Py<PyAny> = match spec_override {
            Some(s) => s,
            None => {
                let items: Vec<Py<PyAny>> = slf
                    .borrow()
                    .specs
                    .iter()
                    .map(|s| s.clone_ref(py).into_any())
                    .collect();
                PyTuple::new(py, items)?.into_any().unbind()
            }
        };
        let kw = PyDict::new(py);
        kw.set_item("prereleases", new_pre)?;
        Ok(cls.call((specs_arg,), Some(&kw))?.unbind())
    }

    fn is_unsatisfiable(&mut self, py: Python<'_>) -> bool {
        if let Some(c) = self.is_unsat_cache {
            return c;
        }
        if self.specs.is_empty() {
            self.is_unsat_cache = Some(false);
            return false;
        }
        let mut unsat = self.ensure_intervals(py).is_empty();
        if !unsat && self.has_arbitrary {
            unsat = self.check_arbitrary_unsat(py);
        }
        if !unsat && self.effective_prereleases(py) == Some(false) {
            let ivs = self.ensure_intervals(py);
            unsat = ranges_are_prerelease_only(ivs);
        }
        self.is_unsat_cache = Some(unsat);
        unsat
    }

    fn _check_arbitrary_unsatisfiable(&mut self, py: Python<'_>) -> bool {
        self.check_arbitrary_unsat(py)
    }

    fn _get_ranges(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ranges_mod = py.import("ppackaging._ranges")?;
        if self.specs.len() == 1 {
            let ivs = self.specs[0].borrow(py)._to_intervals(py)?;
            return Ok(ranges_mod.call_method1("index_intervals", (ivs,))?.unbind());
        }
        let list = PyList::empty(py);
        for sp in &self.specs {
            let ivs = sp.borrow(py)._to_intervals(py)?;
            list.append(ivs)?;
        }
        let it = list.try_iter()?;
        Ok(ranges_mod
            .call_method1("intersect_specifier_bounds", (it,))?
            .unbind())
    }

    fn to_range(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let ranges_mod = py.import("ppackaging.ranges")?;
        let vr_cls = ranges_mod.getattr("VersionRange")?;
        Ok(vr_cls.call_method1("_from_specifier_set", (slf,))?.unbind())
    }

    fn is_subset(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        check_relation_operand(slf, other)?;
        let r1 = SpecifierSet::to_range(slf)?;
        let other_ss = other.cast::<SpecifierSet>()?;
        let r2 = SpecifierSet::to_range(other_ss)?;
        r1.bind(slf.py())
            .call_method1("is_subset", (r2,))?
            .extract()
    }

    fn is_superset(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        check_relation_operand(slf, other)?;
        let r1 = SpecifierSet::to_range(slf)?;
        let other_ss = other.cast::<SpecifierSet>()?;
        let r2 = SpecifierSet::to_range(other_ss)?;
        r1.bind(slf.py())
            .call_method1("is_superset", (r2,))?
            .extract()
    }

    fn is_disjoint(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        check_relation_operand(slf, other)?;
        let r1 = SpecifierSet::to_range(slf)?;
        let other_ss = other.cast::<SpecifierSet>()?;
        let r2 = SpecifierSet::to_range(other_ss)?;
        r1.bind(slf.py())
            .call_method1("is_disjoint", (r2,))?
            .extract()
    }

    fn __contains__(&mut self, py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.contains(py, item, None, None)
    }

    #[pyo3(signature = (item, prereleases=None, installed=None))]
    pub fn contains(
        &mut self,
        py: Python<'_>,
        item: &Bound<'_, PyAny>,
        prereleases: Option<bool>,
        installed: Option<bool>,
    ) -> PyResult<bool> {
        let parsed_owned: Option<ParsedVersion> = if let Ok(v) = item.cast::<Version>() {
            Some(v.borrow().parsed.clone())
        } else if let Ok(s_cow) = extract_str(item, "item") {
            parse_version_str(s_cow.as_str())
        } else {
            None
        };

        let mut pre = prereleases;
        if installed == Some(true)
            && parsed_owned
                .as_ref()
                .is_some_and(ParsedVersion::is_prerelease)
        {
            pre = Some(true);
        }

        if let Some(parsed) = &parsed_owned {
            if !self.has_arbitrary && !self.specs.is_empty() {
                if parsed.is_prerelease()
                    && (pre == Some(false) || (pre.is_none() && self.prereleases == Some(false)))
                {
                    return Ok(false);
                }
                if self.intervals.is_none() {
                    let mut all_fast = true;
                    for sp in &self.specs {
                        let b = sp.borrow(py);
                        match fast_match_spec(
                            b.data.op,
                            &b.data.version,
                            b.data.spec_version.as_ref(),
                            parsed,
                        ) {
                            Some(true) => continue,
                            Some(false) => return Ok(false),
                            None => {
                                all_fast = false;
                                break;
                            }
                        }
                    }
                    if all_fast {
                        return Ok(true);
                    }
                }
                let ivs = self.ensure_intervals(py);
                return Ok(matches_intervals(ivs, parsed));
            }
        }

        // Slow path: empty set, unparseable string, or has ===
        let effective_pre = if pre.is_none() {
            self.effective_prereleases(py)
        } else {
            pre
        };

        if self.specs.is_empty() {
            if effective_pre == Some(false)
                && parsed_owned
                    .as_ref()
                    .is_some_and(ParsedVersion::is_prerelease)
            {
                return Ok(false);
            }
            return Ok(true);
        }

        for sp in &self.specs {
            let mut sp_ref = sp.borrow_mut(py);
            if !sp_ref.contains(item, Some(true))? {
                return Ok(false);
            }
        }
        Ok(!(effective_pre == Some(false)
            && parsed_owned
                .as_ref()
                .is_some_and(ParsedVersion::is_prerelease)))
    }

    #[pyo3(signature = (iterable, prereleases=None, key=None))]
    fn filter<'py>(
        &mut self,
        py: Python<'py>,
        iterable: &Bound<'py, PyAny>,
        prereleases: Option<bool>,
        key: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut pre = prereleases;
        if pre.is_none() {
            pre = self.effective_prereleases(py);
        }

        let key_opt = key.filter(|k| !k.is_none());
        let mut results: Vec<Py<PyAny>> = Vec::new();
        let mut prerelease_buffer: Vec<Py<PyAny>> = Vec::new();
        let mut arbitrary_strings: Vec<Py<PyAny>> = Vec::new();
        let mut found_final = false;

        let is_empty = self.specs.is_empty();
        let has_arb = self.has_arbitrary;
        if !is_empty && !has_arb {
            let _ = self.ensure_intervals(py);
        }

        let iter = iterable.try_iter()?;
        for item_res in iter {
            let item = item_res?;
            let target = if let Some(kf) = key_opt {
                kf.call1((&item,))?
            } else {
                item.clone()
            };

            if is_empty {
                let parsed: Option<ParsedVersion> = if let Ok(v) = target.cast::<Version>() {
                    Some(v.borrow().parsed.clone())
                } else if let Ok(s_cow) = extract_str(&target, "item") {
                    parse_version_str(s_cow.as_str())
                } else {
                    None
                };
                match pre {
                    Some(true) => results.push(item.unbind()),
                    Some(false) => {
                        if parsed.as_ref().is_none_or(|p| !p.is_prerelease()) {
                            results.push(item.unbind());
                        }
                    }
                    None => match parsed {
                        None => {
                            if found_final {
                                results.push(item.unbind());
                            } else {
                                arbitrary_strings.push(item.clone().unbind());
                                prerelease_buffer.push(item.unbind());
                            }
                        }
                        Some(p) if !p.is_prerelease() => {
                            if !found_final {
                                results.append(&mut arbitrary_strings);
                                prerelease_buffer.clear();
                                found_final = true;
                            }
                            results.push(item.unbind());
                        }
                        Some(_) => {
                            if !found_final {
                                prerelease_buffer.push(item.unbind());
                            }
                        }
                    },
                }
                continue;
            }

            if has_arb {
                let mut all_match = true;
                for sp in &self.specs {
                    if !sp.borrow_mut(py).contains(&target, Some(true))? {
                        all_match = false;
                        break;
                    }
                }
                if !all_match {
                    continue;
                }
                let parsed: Option<ParsedVersion> = if let Ok(v) = target.cast::<Version>() {
                    Some(v.borrow().parsed.clone())
                } else if let Ok(s_cow) = extract_str(&target, "item") {
                    parse_version_str(s_cow.as_str())
                } else {
                    None
                };
                match pre {
                    Some(true) => results.push(item.unbind()),
                    Some(false) => {
                        if parsed.as_ref().is_none_or(|p| !p.is_prerelease()) {
                            results.push(item.unbind());
                        }
                    }
                    None => match parsed {
                        None => {
                            if found_final {
                                results.push(item.unbind());
                            } else {
                                arbitrary_strings.push(item.clone().unbind());
                                prerelease_buffer.push(item.unbind());
                            }
                        }
                        Some(p) if !p.is_prerelease() => {
                            if !found_final {
                                results.append(&mut arbitrary_strings);
                                prerelease_buffer.clear();
                                found_final = true;
                            }
                            results.push(item.unbind());
                        }
                        Some(_) => {
                            if !found_final {
                                prerelease_buffer.push(item.unbind());
                            }
                        }
                    },
                }
                continue;
            }

            let parsed_owned: Option<ParsedVersion> = if let Ok(v) = target.cast::<Version>() {
                Some(v.borrow().parsed.clone())
            } else if let Ok(s_cow) = extract_str(&target, "item") {
                parse_version_str(s_cow.as_str())
            } else {
                None
            };
            let Some(parsed) = parsed_owned else {
                continue;
            };
            if pre == Some(false) && parsed.is_prerelease() {
                continue;
            }
            let ivs = self.intervals.as_deref().unwrap_or(&[]);
            if !matches_intervals(ivs, &parsed) {
                continue;
            }
            if pre.is_some() {
                results.push(item.unbind());
            } else if !parsed.is_prerelease() {
                found_final = true;
                results.push(item.unbind());
            } else if !found_final {
                prerelease_buffer.push(item.unbind());
            }
        }

        if pre.is_none() && !found_final && !prerelease_buffer.is_empty() {
            results.extend(prerelease_buffer);
        }

        let list = PyList::new(py, results)?;
        Ok(list.try_iter()?.into_any())
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<Py<PyAny>> = self
            .specs
            .iter()
            .map(|s| s.clone_ref(py).into_any())
            .collect();
        let specs_tup = PyTuple::new(py, items)?;
        PyTuple::new(
            py,
            [
                specs_tup.into_any().unbind(),
                self.prereleases.into_pyobject(py)?.into_any().unbind(),
            ],
        )
    }

    fn __setstate__(&mut self, py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut restored_specs: Option<Vec<Py<Specifier>>> = None;
        let mut restored_pre: Option<bool> = None;

        if let Ok(tup) = state.cast::<PyTuple>() {
            if tup.len() == 2 {
                let first = tup.get_item(0)?;
                let second = tup.get_item(1)?;
                if let Ok(specs_tup) = first.cast::<PyTuple>() {
                    let mut vec = Vec::with_capacity(specs_tup.len());
                    let mut ok = true;
                    for item in specs_tup.iter() {
                        if let Ok(sp) = item.cast::<Specifier>() {
                            vec.push(sp.clone().unbind());
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        restored_specs = Some(vec);
                        restored_pre = second.extract()?;
                    }
                } else if let Ok(slot_dict) = second.cast::<PyDict>() {
                    if let Some(sv) = slot_dict.get_item("_specs")? {
                        restored_specs = extract_specs_collection(py, &sv)?;
                        if let Some(pv) = slot_dict.get_item("_prereleases")? {
                            restored_pre = pv.extract()?;
                        }
                    }
                }
            }
        } else if let Ok(d) = state.cast::<PyDict>() {
            if let Some(sv) = d.get_item("_specs")? {
                restored_specs = extract_specs_collection(py, &sv)?;
                if let Some(pv) = d.get_item("_prereleases")? {
                    restored_pre = pv.extract()?;
                }
            }
        }

        let Some(specs) = restored_specs else {
            return Err(PyTypeError::new_err(format!(
                "Cannot restore SpecifierSet from {state:?}"
            )));
        };

        let has_arbitrary = specs
            .iter()
            .any(|s| s.borrow(py).data.op == SpecOp::Arbitrary);
        let canonicalized = specs.len() <= 1;
        *self = SpecifierSet {
            specs,
            prereleases: restored_pre,
            has_arbitrary,
            canonicalized,
            intervals: None,
            is_unsat_cache: None,
        };
        Ok(())
    }
}

impl SpecifierSet {
    fn check_arbitrary_unsat(&mut self, py: Python<'_>) -> bool {
        let mut arb_versions: Vec<String> = Vec::new();
        let mut standard_indices: Vec<usize> = Vec::new();
        for (idx, sp) in self.specs.iter().enumerate() {
            let b = sp.borrow(py);
            if b.data.op == SpecOp::Arbitrary {
                arb_versions.push(b.data.version.clone());
            } else {
                standard_indices.push(idx);
            }
        }
        if arb_versions.is_empty() {
            return false;
        }
        let first_lower = arb_versions[0].to_lowercase();
        if arb_versions[1..]
            .iter()
            .any(|v| v.to_lowercase() != first_lower)
        {
            return true;
        }
        let candidate = parse_version_str(&arb_versions[0]);
        if self.effective_prereleases(py) == Some(false)
            && candidate.as_ref().is_some_and(ParsedVersion::is_prerelease)
        {
            return true;
        }
        if standard_indices.is_empty() {
            return false;
        }
        let Some(cand) = candidate else {
            return true;
        };
        for idx in standard_indices {
            let mut sp = self.specs[idx].borrow_mut(py);
            if !sp.data.contains_parsed(&cand, None) {
                return true;
            }
        }
        false
    }
}

fn check_relation_operand(slf: &Bound<'_, SpecifierSet>, other: &Bound<'_, PyAny>) -> PyResult<()> {
    let Ok(other_ss) = other.cast::<SpecifierSet>() else {
        return Err(PyTypeError::new_err("expected a SpecifierSet"));
    };
    if slf.borrow().has_arbitrary || other_ss.borrow().has_arbitrary {
        return Err(PyValueError::new_err(
            "set relations do not support === specifiers",
        ));
    }
    Ok(())
}

fn extract_specs_collection(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<Option<Vec<Py<Specifier>>>> {
    if let Ok(tup) = obj.cast::<PyTuple>() {
        let mut vec = Vec::with_capacity(tup.len());
        for item in tup.iter() {
            let Ok(sp) = item.cast::<Specifier>() else {
                return Ok(None);
            };
            vec.push(sp.clone().unbind());
        }
        return Ok(Some(vec));
    }
    if let Ok(fs) = obj.cast::<PyFrozenSet>() {
        let mut items: Vec<(String, Py<Specifier>)> = Vec::with_capacity(fs.len());
        for item in fs.iter() {
            let Ok(sp) = item.cast::<Specifier>() else {
                return Ok(None);
            };
            items.push((sp.borrow().__str__(), sp.clone().unbind()));
        }
        items.sort_by(|a, b| a.0.cmp(&b.0));
        return Ok(Some(items.into_iter().map(|(_, s)| s).collect()));
    }
    let _ = py;
    Ok(None)
}
