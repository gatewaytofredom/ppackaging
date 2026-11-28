use std::cmp::Ordering;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyInt, PyString, PyTuple, PyType};

use crate::errors::invalid_version_err;
use crate::ffi::extract_str;
use crate::simd::{find_non_digit, is_simple_version_bytes};

static NAMED_VERSION_CLS: PyOnceLock<Py<PyType>> = PyOnceLock::new();

#[derive(Clone, Debug)]
pub enum VersionNum {
    Small(u64),
    Big(String), // canonical decimal without leading zeros (e.g. "0" or "12345...")
}

impl VersionNum {
    pub fn from_digits(digits: &str) -> Self {
        let trimmed = digits.trim_start_matches('0');
        let canon = if trimmed.is_empty() { "0" } else { trimmed };
        if let Ok(v) = canon.parse::<u64>() {
            VersionNum::Small(v)
        } else {
            VersionNum::Big(canon.to_owned())
        }
    }

    pub fn from_u64(v: u64) -> Self {
        VersionNum::Small(v)
    }

    pub fn is_zero(&self) -> bool {
        match self {
            VersionNum::Small(v) => *v == 0,
            VersionNum::Big(_) => false,
        }
    }

    pub fn succ(&self) -> Self {
        match self {
            VersionNum::Small(v) => match v.checked_add(1) {
                Some(n) => VersionNum::Small(n),
                None => {
                    let s = v.to_string();
                    VersionNum::Big(add_one_decimal(&s))
                }
            },
            VersionNum::Big(s) => VersionNum::Big(add_one_decimal(s)),
        }
    }

    pub fn format_into(&self, out: &mut String) {
        use std::fmt::Write;
        match self {
            VersionNum::Small(v) => {
                let _ = write!(out, "{v}");
            }
            VersionNum::Big(s) => out.push_str(s),
        }
    }

    pub fn to_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self {
            VersionNum::Small(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
            VersionNum::Big(s) => {
                let builtins = py.import("builtins")?;
                let int_fn = builtins.getattr("int")?;
                Ok(int_fn.call1((s.as_str(),))?.unbind())
            }
        }
    }

    pub fn from_py(obj: &Bound<'_, PyAny>) -> Option<Self> {
        if obj.is_instance_of::<PyBool>() {
            return None;
        }
        if !obj.is_instance_of::<PyInt>() {
            return None;
        }
        if let Ok(v) = obj.extract::<u64>() {
            return Some(VersionNum::Small(v));
        }
        let s = obj.str().ok()?.to_cow().ok()?.into_owned();
        if s.starts_with('-') || !s.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        Some(VersionNum::from_digits(&s))
    }
}

fn add_one_decimal(s: &str) -> String {
    let mut bytes = s.as_bytes().to_vec();
    let mut i = bytes.len();
    while i > 0 {
        i -= 1;
        if bytes[i] < b'9' {
            bytes[i] += 1;
            return String::from_utf8(bytes).unwrap_or_default();
        }
        bytes[i] = b'0';
    }
    let mut out = Vec::with_capacity(bytes.len() + 1);
    out.push(b'1');
    out.extend_from_slice(&bytes);
    String::from_utf8(out).unwrap_or_default()
}

impl PartialEq for VersionNum {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for VersionNum {}

impl PartialOrd for VersionNum {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for VersionNum {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (VersionNum::Small(a), VersionNum::Small(b)) => a.cmp(b),
            (VersionNum::Small(_), VersionNum::Big(_)) => Ordering::Less,
            (VersionNum::Big(_), VersionNum::Small(_)) => Ordering::Greater,
            (VersionNum::Big(a), VersionNum::Big(b)) => {
                a.len().cmp(&b.len()).then_with(|| a.cmp(b))
            }
        }
    }
}

impl Hash for VersionNum {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            VersionNum::Small(v) => {
                0u8.hash(state);
                v.hash(state);
            }
            VersionNum::Big(s) => {
                1u8.hash(state);
                s.hash(state);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PreTag {
    A = 0,
    B = 1,
    Rc = 2,
}

impl PreTag {
    pub fn as_str(self) -> &'static str {
        match self {
            PreTag::A => "a",
            PreTag::B => "b",
            PreTag::Rc => "rc",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LocalPart {
    Num(VersionNum),
    Str(String),
}

impl PartialOrd for LocalPart {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for LocalPart {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (LocalPart::Num(a), LocalPart::Num(b)) => a.cmp(b),
            (LocalPart::Num(_), LocalPart::Str(_)) => Ordering::Greater,
            (LocalPart::Str(_), LocalPart::Num(_)) => Ordering::Less,
            (LocalPart::Str(a), LocalPart::Str(b)) => a.cmp(b),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ParsedVersion {
    pub epoch: VersionNum,
    pub release: Vec<VersionNum>,
    pub pre: Option<(PreTag, VersionNum)>,
    pub post: Option<VersionNum>,
    pub dev: Option<VersionNum>,
    pub local: Option<Vec<LocalPart>>,
}

impl ParsedVersion {
    pub fn trimmed_release(&self) -> &[VersionNum] {
        let mut end = self.release.len();
        while end > 0 && self.release[end - 1].is_zero() {
            end -= 1;
        }
        &self.release[..end]
    }

    pub fn is_prerelease(&self) -> bool {
        self.dev.is_some() || self.pre.is_some()
    }

    pub fn is_postrelease(&self) -> bool {
        self.post.is_some()
    }

    pub fn is_devrelease(&self) -> bool {
        self.dev.is_some()
    }

    fn pre_rank_and_num(&self) -> (i8, Option<&VersionNum>) {
        if self.pre.is_none() && self.post.is_none() && self.dev.is_some() {
            (-1, None)
        } else if let Some((tag, n)) = &self.pre {
            (*tag as i8, Some(n))
        } else {
            (3, None)
        }
    }

    fn cmp_suffix(&self, other: &Self) -> Ordering {
        let (pr1, pn1) = self.pre_rank_and_num();
        let (pr2, pn2) = other.pre_rank_and_num();
        pr1.cmp(&pr2)
            .then_with(|| cmp_opt_num(pn1, pn2))
            .then_with(|| {
                let (po1, pon1) = match &self.post {
                    Some(n) => (1u8, Some(n)),
                    None => (0u8, None),
                };
                let (po2, pon2) = match &other.post {
                    Some(n) => (1u8, Some(n)),
                    None => (0u8, None),
                };
                po1.cmp(&po2).then_with(|| cmp_opt_num(pon1, pon2))
            })
            .then_with(|| {
                let (dr1, dn1) = match &self.dev {
                    Some(n) => (0u8, Some(n)),
                    None => (1u8, None),
                };
                let (dr2, dn2) = match &other.dev {
                    Some(n) => (0u8, Some(n)),
                    None => (1u8, None),
                };
                dr1.cmp(&dr2).then_with(|| cmp_opt_num(dn1, dn2))
            })
    }

    pub fn cmp_core(&self, other: &Self) -> Ordering {
        self.epoch
            .cmp(&other.epoch)
            .then_with(|| self.trimmed_release().cmp(other.trimmed_release()))
            .then_with(|| self.cmp_suffix(other))
            .then_with(|| match (&self.local, &other.local) {
                (None, None) => Ordering::Equal,
                (None, Some(_)) => Ordering::Less,
                (Some(_), None) => Ordering::Greater,
                (Some(a), Some(b)) => a.cmp(b),
            })
    }

    pub fn format_str(&self) -> String {
        let mut out = String::with_capacity(24);
        if !self.epoch.is_zero() {
            self.epoch.format_into(&mut out);
            out.push('!');
        }
        for (idx, seg) in self.release.iter().enumerate() {
            if idx > 0 {
                out.push('.');
            }
            seg.format_into(&mut out);
        }
        if let Some((tag, n)) = &self.pre {
            out.push_str(tag.as_str());
            n.format_into(&mut out);
        }
        if let Some(n) = &self.post {
            out.push_str(".post");
            n.format_into(&mut out);
        }
        if let Some(n) = &self.dev {
            out.push_str(".dev");
            n.format_into(&mut out);
        }
        if let Some(loc) = &self.local {
            out.push('+');
            for (idx, part) in loc.iter().enumerate() {
                if idx > 0 {
                    out.push('.');
                }
                match part {
                    LocalPart::Num(n) => n.format_into(&mut out),
                    LocalPart::Str(s) => out.push_str(s),
                }
            }
        }
        out
    }

    pub fn base_version_str(&self) -> String {
        let mut out = String::with_capacity(16);
        if !self.epoch.is_zero() {
            self.epoch.format_into(&mut out);
            out.push('!');
        }
        for (idx, seg) in self.release.iter().enumerate() {
            if idx > 0 {
                out.push('.');
            }
            seg.format_into(&mut out);
        }
        out
    }

    pub fn public_str(&self) -> String {
        let mut out = String::with_capacity(20);
        if !self.epoch.is_zero() {
            self.epoch.format_into(&mut out);
            out.push('!');
        }
        for (idx, seg) in self.release.iter().enumerate() {
            if idx > 0 {
                out.push('.');
            }
            seg.format_into(&mut out);
        }
        if let Some((tag, n)) = &self.pre {
            out.push_str(tag.as_str());
            n.format_into(&mut out);
        }
        if let Some(n) = &self.post {
            out.push_str(".post");
            n.format_into(&mut out);
        }
        if let Some(n) = &self.dev {
            out.push_str(".dev");
            n.format_into(&mut out);
        }
        out
    }

    pub fn trim_release_keep_one(&self) -> ParsedVersion {
        let mut end = self.release.len();
        while end > 1 && self.release[end - 1].is_zero() {
            end -= 1;
        }
        let mut cloned = self.clone();
        cloned.release.truncate(end);
        cloned
    }
}

#[inline]
fn cmp_opt_num(a: Option<&VersionNum>, b: Option<&VersionNum>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(bn)) => VersionNum::Small(0).cmp(bn),
        (Some(an), None) => an.cmp(&VersionNum::Small(0)),
        (Some(an), Some(bn)) => an.cmp(bn),
    }
}

impl PartialEq for ParsedVersion {
    fn eq(&self, other: &Self) -> bool {
        self.cmp_core(other) == Ordering::Equal
    }
}

impl Eq for ParsedVersion {}

impl PartialOrd for ParsedVersion {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ParsedVersion {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cmp_core(other)
    }
}

impl Hash for ParsedVersion {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.epoch.hash(state);
        self.trimmed_release().hash(state);
        let (pr, pn) = self.pre_rank_and_num();
        pr.hash(state);
        if let Some(n) = pn {
            n.hash(state);
        } else {
            0u64.hash(state);
        }
        match &self.post {
            Some(n) => {
                1u8.hash(state);
                n.hash(state);
            }
            None => {
                0u8.hash(state);
                0u64.hash(state);
            }
        }
        match &self.dev {
            Some(n) => {
                0u8.hash(state);
                n.hash(state);
            }
            None => {
                1u8.hash(state);
                0u64.hash(state);
            }
        }
        self.local.hash(state);
    }
}

pub fn normalize_pre_str(letter: &str) -> String {
    let lower = letter.to_ascii_lowercase();
    match lower.as_str() {
        "alpha" => "a".to_owned(),
        "beta" => "b".to_owned(),
        "c" | "pre" | "preview" => "rc".to_owned(),
        "rev" | "r" => "post".to_owned(),
        _ => {
            if letter.is_ascii() {
                lower
            } else {
                letter.to_lowercase()
            }
        }
    }
}

#[inline]
fn is_sep(b: u8) -> bool {
    b == b'.' || b == b'_' || b == b'-'
}

fn match_ascii_ci(bytes: &[u8], pos: usize, kw: &[u8]) -> bool {
    if pos + kw.len() > bytes.len() {
        return false;
    }
    bytes[pos..pos + kw.len()].eq_ignore_ascii_case(kw)
}

#[inline]
fn parse_u64_fast(digits: &str) -> VersionNum {
    if digits.len() <= 19 {
        let mut acc: u64 = 0;
        for b in digits.bytes() {
            acc = acc * 10 + (b - b'0') as u64;
        }
        VersionNum::Small(acc)
    } else {
        VersionNum::from_digits(digits)
    }
}

pub fn parse_version_str(input: &str) -> Option<ParsedVersion> {
    let bytes = input.as_bytes();
    if is_simple_version_bytes(bytes) {
        return parse_simple_version(input);
    }

    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let b = trimmed.as_bytes();
    if !b.is_ascii() {
        return None;
    }
    let mut pos = 0usize;
    let len = b.len();

    // Optional leading 'v' or 'V'
    if pos < len && (b[pos] == b'v' || b[pos] == b'V') {
        pos += 1;
    }

    // Parse first digit run (could be epoch or first release segment)
    let first_start = pos;
    let d_len = find_non_digit(&b[pos..]);
    if d_len == 0 {
        return None;
    }
    pos += d_len;

    let mut epoch = VersionNum::Small(0);
    let mut release = Vec::with_capacity(4);
    if pos < len && b[pos] == b'!' {
        epoch = parse_u64_fast(&trimmed[first_start..pos]);
        pos += 1;
        let seg_len = find_non_digit(&b[pos..]);
        if seg_len == 0 {
            return None;
        }
        release.push(parse_u64_fast(&trimmed[pos..pos + seg_len]));
        pos += seg_len;
    } else {
        release.push(parse_u64_fast(&trimmed[first_start..pos]));
    }

    // Remaining .digits release segments
    while pos < len && b[pos] == b'.' {
        let next_pos = pos + 1;
        let seg_len = find_non_digit(&b[next_pos..]);
        if seg_len == 0 {
            break;
        }
        release.push(parse_u64_fast(&trimmed[next_pos..next_pos + seg_len]));
        pos = next_pos + seg_len;
    }

    // Optional pre-release: [._-]?+(alpha|a|beta|b|preview|pre|c|rc)[._-]?+([0-9]++)?+
    let mut pre: Option<(PreTag, VersionNum)> = None;
    {
        let mut p = pos;
        if p < len && is_sep(b[p]) {
            p += 1;
        }
        let pre_match = if match_ascii_ci(b, p, b"alpha") {
            Some((PreTag::A, 5))
        } else if match_ascii_ci(b, p, b"a") {
            Some((PreTag::A, 1))
        } else if match_ascii_ci(b, p, b"beta") {
            Some((PreTag::B, 4))
        } else if match_ascii_ci(b, p, b"b") {
            Some((PreTag::B, 1))
        } else if match_ascii_ci(b, p, b"preview") {
            Some((PreTag::Rc, 7))
        } else if match_ascii_ci(b, p, b"pre") {
            Some((PreTag::Rc, 3))
        } else if match_ascii_ci(b, p, b"rc") {
            Some((PreTag::Rc, 2))
        } else if match_ascii_ci(b, p, b"c") {
            Some((PreTag::Rc, 1))
        } else {
            None
        };
        if let Some((tag, kw_len)) = pre_match {
            p += kw_len;
            if p < len && is_sep(b[p]) {
                p += 1;
            }
            let num_len = find_non_digit(&b[p..]);
            let num = if num_len > 0 {
                let v = parse_u64_fast(&trimmed[p..p + num_len]);
                p += num_len;
                v
            } else {
                VersionNum::Small(0)
            };
            pre = Some((tag, num));
            pos = p;
        }
    }

    // Optional post-release: (-\d+) | ([._-]?(post|rev|r)[._-]?\d*)
    let mut post: Option<VersionNum> = None;
    if pos < len {
        if b[pos] == b'-' && pos + 1 < len && b[pos + 1].is_ascii_digit() {
            let p = pos + 1;
            let num_len = find_non_digit(&b[p..]);
            post = Some(parse_u64_fast(&trimmed[p..p + num_len]));
            pos = p + num_len;
        } else {
            let mut p = pos;
            if p < len && is_sep(b[p]) {
                p += 1;
            }
            let kw_len = if match_ascii_ci(b, p, b"post") {
                Some(4)
            } else if match_ascii_ci(b, p, b"rev") {
                Some(3)
            } else if match_ascii_ci(b, p, b"r") {
                Some(1)
            } else {
                None
            };
            if let Some(kl) = kw_len {
                p += kl;
                if p < len && is_sep(b[p]) {
                    p += 1;
                }
                let num_len = find_non_digit(&b[p..]);
                let num = if num_len > 0 {
                    let v = parse_u64_fast(&trimmed[p..p + num_len]);
                    p += num_len;
                    v
                } else {
                    VersionNum::Small(0)
                };
                post = Some(num);
                pos = p;
            }
        }
    }

    // Optional dev-release: [._-]?dev[._-]?\d*
    let mut dev: Option<VersionNum> = None;
    if pos < len {
        let mut p = pos;
        if p < len && is_sep(b[p]) {
            p += 1;
        }
        if match_ascii_ci(b, p, b"dev") {
            p += 3;
            if p < len && is_sep(b[p]) {
                p += 1;
            }
            let num_len = find_non_digit(&b[p..]);
            let num = if num_len > 0 {
                let v = parse_u64_fast(&trimmed[p..p + num_len]);
                p += num_len;
                v
            } else {
                VersionNum::Small(0)
            };
            dev = Some(num);
            pos = p;
        }
    }

    // Optional local version: \+[a-z0-9]+(?:[._-][a-z0-9]+)*
    let mut local: Option<Vec<LocalPart>> = None;
    if pos < len && b[pos] == b'+' {
        pos += 1;
        if pos >= len {
            return None;
        }
        let mut parts = Vec::with_capacity(4);
        loop {
            let seg_start = pos;
            while pos < len && b[pos].is_ascii_alphanumeric() {
                pos += 1;
            }
            if pos == seg_start {
                return None;
            }
            let seg = &trimmed[seg_start..pos];
            if seg.bytes().all(|ch| ch.is_ascii_digit()) {
                parts.push(LocalPart::Num(parse_u64_fast(seg)));
            } else {
                parts.push(LocalPart::Str(seg.to_ascii_lowercase()));
            }
            if pos < len && is_sep(b[pos]) {
                pos += 1;
                if pos >= len {
                    return None;
                }
            } else {
                break;
            }
        }
        local = Some(parts);
    }

    if pos != len {
        return None;
    }

    Some(ParsedVersion {
        epoch,
        release,
        pre,
        post,
        dev,
        local,
    })
}

#[inline]
fn parse_simple_version(input: &str) -> Option<ParsedVersion> {
    let b = input.as_bytes();
    let len = b.len();
    let mut release = Vec::with_capacity(4);
    let mut pos = 0usize;
    loop {
        let seg_len = find_non_digit(&b[pos..]);
        if seg_len == 0 {
            return None;
        }
        release.push(parse_u64_fast(&input[pos..pos + seg_len]));
        pos += seg_len;
        if pos == len {
            break;
        }
        // Only '.' can be present in simple version bytes.
        pos += 1;
        if pos == len {
            return None;
        }
    }
    Some(ParsedVersion {
        epoch: VersionNum::Small(0),
        release,
        pre: None,
        post: None,
        dev: None,
        local: None,
    })
}

pub fn parse_local_str(local: &str) -> Option<Vec<LocalPart>> {
    let b = local.as_bytes();
    if b.is_empty() || !b.is_ascii() {
        return None;
    }
    let mut pos = 0;
    let len = b.len();
    let mut parts = Vec::with_capacity(4);
    loop {
        let seg_start = pos;
        while pos < len && b[pos].is_ascii_alphanumeric() {
            pos += 1;
        }
        if pos == seg_start {
            return None;
        }
        let seg = &local[seg_start..pos];
        if seg.bytes().all(|ch| ch.is_ascii_digit()) {
            parts.push(LocalPart::Num(parse_u64_fast(seg)));
        } else {
            parts.push(LocalPart::Str(seg.to_ascii_lowercase()));
        }
        if pos < len && is_sep(b[pos]) {
            pos += 1;
            if pos == len {
                return None;
            }
        } else {
            break;
        }
    }
    if pos != len {
        return None;
    }
    Some(parts)
}

#[pyclass(subclass, module = "ppackaging.version")]
pub struct _BaseVersion;

#[pymethods]
impl _BaseVersion {
    #[new]
    fn new() -> Self {
        _BaseVersion
    }

    fn __hash__(slf: &Bound<'_, Self>) -> PyResult<isize> {
        let key = slf.getattr("_key")?;
        key.hash()
    }

    fn __richcmp__(
        slf: &Bound<'_, Self>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if !other.is_instance_of::<_BaseVersion>() {
            return Ok(py.NotImplemented());
        }
        let k1 = slf.getattr("_key")?;
        let k2 = other.getattr("_key")?;
        let res = match op {
            CompareOp::Lt => k1.lt(&k2)?,
            CompareOp::Le => k1.le(&k2)?,
            CompareOp::Eq => k1.eq(&k2)?,
            CompareOp::Ne => k1.ne(&k2)?,
            CompareOp::Gt => k1.gt(&k2)?,
            CompareOp::Ge => k1.ge(&k2)?,
        };
        Ok(PyBool::new(py, res).to_owned().into_any().unbind())
    }
}

#[pyclass(extends = _BaseVersion, subclass, module = "ppackaging.version")]
pub struct Version {
    pub parsed: ParsedVersion,
}

impl Version {
    pub fn from_parsed(parsed: ParsedVersion) -> (Self, _BaseVersion) {
        (Version { parsed }, _BaseVersion)
    }
}

fn default_parsed_version() -> ParsedVersion {
    ParsedVersion {
        epoch: VersionNum::Small(0),
        release: vec![VersionNum::Small(0)],
        pre: None,
        post: None,
        dev: None,
        local: None,
    }
}

#[pymethods]
impl Version {
    #[new]
    #[pyo3(signature = (*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<(Self, _BaseVersion)> {
        let nargs = args.len();
        let nkwargs = kwargs.map_or(0, |d| d.len());
        if nargs == 0 && nkwargs == 0 {
            return Ok((
                Version {
                    parsed: default_parsed_version(),
                },
                _BaseVersion,
            ));
        }
        let v_obj: Bound<'_, PyAny> = if nargs == 1 && nkwargs == 0 {
            args.get_item(0)?
        } else if nargs == 0 && nkwargs == 1 {
            let d = kwargs.unwrap();
            match d.get_item("version")? {
                Some(val) => val,
                None => {
                    return Err(PyTypeError::new_err(
                        "Version() got an unexpected keyword argument",
                    ));
                }
            }
        } else if nargs > 1 {
            return Err(PyTypeError::new_err(format!(
                "Version() takes 1 positional argument but {nargs} were given"
            )));
        } else {
            return Err(PyTypeError::new_err(
                "Version() got invalid arguments; expected 'version'",
            ));
        };
        let v = &v_obj;
        let borrowed = extract_str(v, "version")?;
        let s = borrowed.as_str();
        let parsed = parse_version_str(s).ok_or_else(|| {
            let repr = v
                .repr()
                .map(|r| r.to_string())
                .unwrap_or_else(|_| format!("{s:?}"));
            invalid_version_err(py, format!("Invalid version: {repr}"))
        })?;
        Ok((Version { parsed }, _BaseVersion))
    }

    #[classattr]
    #[pyo3(name = "__match_args__")]
    const MATCH_ARGS: (&'static str,) = ("_str",);

    #[classmethod]
    #[pyo3(signature = (*, epoch=None, release, pre=None, post=None, dev=None, local=None))]
    fn from_parts(
        cls: &Bound<'_, PyType>,
        epoch: Option<&Bound<'_, PyAny>>,
        release: &Bound<'_, PyAny>,
        pre: Option<&Bound<'_, PyAny>>,
        post: Option<&Bound<'_, PyAny>>,
        dev: Option<&Bound<'_, PyAny>>,
        local: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let py = cls.py();
        let parsed = build_parsed_from_parts(py, epoch, Some(release), pre, post, dev, local)?;
        let obj = Py::new(py, Version::from_parsed(parsed))?;
        if !cls.is(py.get_type::<Version>()) {
            let inst = cls.call0()?;
            let mut ver_ref = inst.cast::<Version>()?.borrow_mut();
            ver_ref.parsed = obj.borrow(py).parsed.clone();
            drop(ver_ref);
            return Ok(inst.unbind());
        }
        Ok(obj.into_any())
    }

    #[pyo3(signature = (**kwargs))]
    fn __replace__(
        slf: &Bound<'_, Self>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let cur = &slf.borrow().parsed;
        let mut new_epoch = cur.epoch.clone();
        let mut new_release = cur.release.clone();
        let mut new_pre = cur.pre.clone();
        let mut new_post = cur.post.clone();
        let mut new_dev = cur.dev.clone();
        let mut new_local = cur.local.clone();

        if let Some(kw) = kwargs {
            for (k_obj, v_obj) in kw.iter() {
                let k = k_obj.extract::<String>()?;
                match k.as_str() {
                    "epoch" => new_epoch = validate_epoch(py, &v_obj)?,
                    "release" => new_release = validate_release(py, &v_obj)?,
                    "pre" => {
                        new_pre = if v_obj.is_none() {
                            None
                        } else {
                            Some(validate_pre(py, &v_obj)?)
                        };
                    }
                    "post" => {
                        new_post = if v_obj.is_none() {
                            None
                        } else {
                            Some(validate_nonneg_int(py, &v_obj, "post")?)
                        };
                    }
                    "dev" => {
                        new_dev = if v_obj.is_none() {
                            None
                        } else {
                            Some(validate_nonneg_int(py, &v_obj, "dev")?)
                        };
                    }
                    "local" => {
                        new_local = if v_obj.is_none() {
                            None
                        } else {
                            Some(validate_local(py, &v_obj)?)
                        };
                    }
                    _ => {
                        return Err(PyTypeError::new_err(format!(
                            "Version.__replace__() got an unexpected keyword argument {k:?}"
                        )));
                    }
                }
            }
        }

        let next = ParsedVersion {
            epoch: new_epoch,
            release: new_release,
            pre: new_pre,
            post: new_post,
            dev: new_dev,
            local: new_local,
        };
        if next.epoch == cur.epoch
            && next.release == cur.release
            && next.pre == cur.pre
            && next.post == cur.post
            && next.dev == cur.dev
            && next.local == cur.local
        {
            return Ok(slf.clone().into_any().unbind());
        }
        let cls = slf.get_type();
        let inst = cls.call0()?;
        inst.cast::<Version>()?.borrow_mut().parsed = next;
        Ok(inst.unbind())
    }

    #[getter]
    fn epoch(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.parsed.epoch.to_py(py)
    }

    #[getter]
    fn _epoch(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.parsed.epoch.to_py(py)
    }

    #[getter]
    fn release<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let mut items = Vec::with_capacity(self.parsed.release.len());
        for seg in &self.parsed.release {
            items.push(seg.to_py(py)?);
        }
        PyTuple::new(py, items)
    }

    #[getter]
    fn _release<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        self.release(py)
    }

    #[getter]
    fn pre(&self, py: Python<'_>) -> PyResult<Option<(String, Py<PyAny>)>> {
        match &self.parsed.pre {
            None => Ok(None),
            Some((tag, n)) => Ok(Some((tag.as_str().to_owned(), n.to_py(py)?))),
        }
    }

    #[getter]
    fn _pre(&self, py: Python<'_>) -> PyResult<Option<(String, Py<PyAny>)>> {
        self.pre(py)
    }

    #[getter]
    fn post(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.parsed.post {
            None => Ok(None),
            Some(n) => Ok(Some(n.to_py(py)?)),
        }
    }

    #[getter]
    fn _post(&self, py: Python<'_>) -> PyResult<Option<(String, Py<PyAny>)>> {
        match &self.parsed.post {
            None => Ok(None),
            Some(n) => Ok(Some(("post".to_owned(), n.to_py(py)?))),
        }
    }

    #[getter]
    fn dev(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.parsed.dev {
            None => Ok(None),
            Some(n) => Ok(Some(n.to_py(py)?)),
        }
    }

    #[getter]
    fn _dev(&self, py: Python<'_>) -> PyResult<Option<(String, Py<PyAny>)>> {
        match &self.parsed.dev {
            None => Ok(None),
            Some(n) => Ok(Some(("dev".to_owned(), n.to_py(py)?))),
        }
    }

    #[getter]
    fn local(&self) -> Option<String> {
        self.parsed.local.as_ref().map(|loc| {
            let mut out = String::new();
            for (idx, part) in loc.iter().enumerate() {
                if idx > 0 {
                    out.push('.');
                }
                match part {
                    LocalPart::Num(n) => n.format_into(&mut out),
                    LocalPart::Str(s) => out.push_str(s),
                }
            }
            out
        })
    }

    #[getter]
    fn _local<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        match &self.parsed.local {
            None => Ok(None),
            Some(loc) => {
                let mut items = Vec::with_capacity(loc.len());
                for part in loc {
                    match part {
                        LocalPart::Num(n) => items.push(n.to_py(py)?),
                        LocalPart::Str(s) => items.push(s.into_pyobject(py)?.into_any().unbind()),
                    }
                }
                Ok(Some(PyTuple::new(py, items)?))
            }
        }
    }

    #[getter]
    fn public(&self) -> String {
        self.parsed.public_str()
    }

    #[getter]
    fn base_version(&self) -> String {
        self.parsed.base_version_str()
    }

    #[getter]
    fn is_prerelease(&self) -> bool {
        self.parsed.is_prerelease()
    }

    #[getter]
    fn is_postrelease(&self) -> bool {
        self.parsed.is_postrelease()
    }

    #[getter]
    fn is_devrelease(&self) -> bool {
        self.parsed.is_devrelease()
    }

    #[getter]
    fn major(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(v) = self.parsed.release.first() {
            v.to_py(py)
        } else {
            Ok(0u64.into_pyobject(py)?.into_any().unbind())
        }
    }

    #[getter]
    fn minor(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(v) = self.parsed.release.get(1) {
            v.to_py(py)
        } else {
            Ok(0u64.into_pyobject(py)?.into_any().unbind())
        }
    }

    #[getter]
    fn micro(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(v) = self.parsed.release.get(2) {
            v.to_py(py)
        } else {
            Ok(0u64.into_pyobject(py)?.into_any().unbind())
        }
    }

    #[getter]
    fn _str(&self) -> String {
        self.parsed.format_str()
    }

    #[getter]
    fn _key<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        parsed_to_cmpkey(py, &self.parsed)
    }

    #[getter]
    fn _key_cache<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        parsed_to_cmpkey(py, &self.parsed)
    }

    #[getter]
    fn _version(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let warnings = py.import("warnings")?;
        let dep_warn = py.import("builtins")?.getattr("DeprecationWarning")?;
        warnings.call_method1(
            "warn",
            (
                "Version._version is private and will be removed soon",
                dep_warn,
                2,
            ),
        )?;
        let cls = NAMED_VERSION_CLS
            .get_or_try_init(py, || {
                let m = py.import("ppackaging.version")?;
                let c = m.getattr("_Version")?.cast_into::<PyType>()?;
                Ok::<_, PyErr>(c.unbind())
            })?
            .bind(py);
        let pre = self.pre(py)?;
        let post = self._post(py)?;
        let dev = self._dev(py)?;
        let loc = self._local(py)?;
        Ok(cls
            .call1((self.epoch(py)?, self.release(py)?, dev, pre, post, loc))?
            .unbind())
    }

    #[setter(_version)]
    fn set_version_py(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let warnings = py.import("warnings")?;
        let dep_warn = py.import("builtins")?.getattr("DeprecationWarning")?;
        warnings.call_method1(
            "warn",
            (
                "Version._version is private and will be removed soon",
                dep_warn,
                2,
            ),
        )?;
        let epoch = validate_epoch(py, &value.getattr("epoch")?)?;
        let release = validate_release(py, &value.getattr("release")?)?;
        let dev_obj = value.getattr("dev")?;
        let dev = if dev_obj.is_none() {
            None
        } else {
            let tup = dev_obj.cast::<PyTuple>()?;
            Some(validate_nonneg_int(py, &tup.get_item(1)?, "dev")?)
        };
        let pre_obj = value.getattr("pre")?;
        let pre = if pre_obj.is_none() {
            None
        } else {
            Some(validate_pre(py, &pre_obj)?)
        };
        let post_obj = value.getattr("post")?;
        let post = if post_obj.is_none() {
            None
        } else {
            let tup = post_obj.cast::<PyTuple>()?;
            Some(validate_nonneg_int(py, &tup.get_item(1)?, "post")?)
        };
        let loc_obj = value.getattr("local")?;
        let local = if loc_obj.is_none() {
            None
        } else {
            let tup = loc_obj.cast::<PyTuple>()?;
            let mut parts = Vec::with_capacity(tup.len());
            for item in tup.iter() {
                if let Some(n) = VersionNum::from_py(&item) {
                    parts.push(LocalPart::Num(n));
                } else {
                    parts.push(LocalPart::Str(item.extract::<String>()?));
                }
            }
            Some(parts)
        };
        self.parsed = ParsedVersion {
            epoch,
            release,
            pre,
            post,
            dev,
            local,
        };
        Ok(())
    }

    fn _trim_release(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let trimmed = slf.borrow().parsed.trim_release_keep_one();
        if trimmed.release.len() == slf.borrow().parsed.release.len() {
            return Ok(slf.clone().into_any().unbind());
        }
        Ok(Py::new(py, Version::from_parsed(trimmed))?.into_any())
    }

    fn __str__(&self) -> String {
        self.parsed.format_str()
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let cls_name = slf.get_type().name()?;
        let s = slf.borrow().parsed.format_str();
        let s_repr = PyString::new(py, &s).repr()?;
        Ok(format!("<{cls_name}({s_repr})>"))
    }

    fn __hash__(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.parsed.hash(&mut h);
        h.finish()
    }

    fn __richcmp__(
        slf: &Bound<'_, Self>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if let Ok(other_ver) = other.cast::<Version>() {
            let ord = slf.borrow().parsed.cmp_core(&other_ver.borrow().parsed);
            let res = match op {
                CompareOp::Lt => ord == Ordering::Less,
                CompareOp::Le => ord != Ordering::Greater,
                CompareOp::Eq => ord == Ordering::Equal,
                CompareOp::Ne => ord != Ordering::Equal,
                CompareOp::Gt => ord == Ordering::Greater,
                CompareOp::Ge => ord != Ordering::Less,
            };
            return Ok(PyBool::new(py, res).to_owned().into_any().unbind());
        }
        if other.is_instance_of::<_BaseVersion>() {
            let k1 = parsed_to_cmpkey(py, &slf.borrow().parsed)?;
            let k2 = other.getattr("_key")?;
            let res = match op {
                CompareOp::Lt => k1.lt(&k2)?,
                CompareOp::Le => k1.le(&k2)?,
                CompareOp::Eq => k1.eq(&k2)?,
                CompareOp::Ne => k1.ne(&k2)?,
                CompareOp::Gt => k1.gt(&k2)?,
                CompareOp::Ge => k1.ge(&k2)?,
            };
            return Ok(PyBool::new(py, res).to_owned().into_any().unbind());
        }
        Ok(py.NotImplemented())
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let epoch = self.epoch(py)?;
        let release = self.release(py)?.into_any().unbind();
        let pre = self.pre(py)?.into_pyobject(py)?.into_any().unbind();
        let post = self._post(py)?.into_pyobject(py)?.into_any().unbind();
        let dev = self._dev(py)?.into_pyobject(py)?.into_any().unbind();
        let local = self
            ._local(py)?
            .map(|t| t.into_any().unbind())
            .unwrap_or_else(|| py.None());
        PyTuple::new(py, [epoch, release, pre, post, dev, local])
    }

    fn __setstate__(&mut self, py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(tup) = state.cast::<PyTuple>() {
            if tup.len() == 6 {
                let epoch = validate_epoch(py, &tup.get_item(0)?)?;
                let release = validate_release(py, &tup.get_item(1)?)?;
                let pre_obj = tup.get_item(2)?;
                let pre = if pre_obj.is_none() {
                    None
                } else {
                    Some(validate_pre(py, &pre_obj)?)
                };
                let post_obj = tup.get_item(3)?;
                let post = if post_obj.is_none() {
                    None
                } else {
                    let pt = post_obj.cast::<PyTuple>()?;
                    Some(validate_nonneg_int(py, &pt.get_item(1)?, "post")?)
                };
                let dev_obj = tup.get_item(4)?;
                let dev = if dev_obj.is_none() {
                    None
                } else {
                    let dt = dev_obj.cast::<PyTuple>()?;
                    Some(validate_nonneg_int(py, &dt.get_item(1)?, "dev")?)
                };
                let loc_obj = tup.get_item(5)?;
                let local = restore_local_from_py(&loc_obj)?;
                self.parsed = ParsedVersion {
                    epoch,
                    release,
                    pre,
                    post,
                    dev,
                    local,
                };
                return Ok(());
            }
            if tup.len() == 2 {
                if let Ok(slot_dict) = tup.get_item(1)?.cast::<PyDict>() {
                    let epoch = validate_epoch(
                        py,
                        &slot_dict
                            .get_item("_epoch")?
                            .ok_or_else(|| PyTypeError::new_err("missing _epoch"))?,
                    )?;
                    let release = validate_release(
                        py,
                        &slot_dict
                            .get_item("_release")?
                            .ok_or_else(|| PyTypeError::new_err("missing _release"))?,
                    )?;
                    let pre = match slot_dict.get_item("_pre")? {
                        Some(p) if !p.is_none() => Some(validate_pre(py, &p)?),
                        _ => None,
                    };
                    let post = match slot_dict.get_item("_post")? {
                        Some(p) if !p.is_none() => {
                            let pt = p.cast::<PyTuple>()?;
                            Some(validate_nonneg_int(py, &pt.get_item(1)?, "post")?)
                        }
                        _ => None,
                    };
                    let dev = match slot_dict.get_item("_dev")? {
                        Some(d) if !d.is_none() => {
                            let dt = d.cast::<PyTuple>()?;
                            Some(validate_nonneg_int(py, &dt.get_item(1)?, "dev")?)
                        }
                        _ => None,
                    };
                    let local = match slot_dict.get_item("_local")? {
                        Some(l) if !l.is_none() => restore_local_from_py(&l)?,
                        _ => None,
                    };
                    self.parsed = ParsedVersion {
                        epoch,
                        release,
                        pre,
                        post,
                        dev,
                        local,
                    };
                    return Ok(());
                }
            }
        }
        if let Ok(d) = state.cast::<PyDict>() {
            if let Some(v_nt) = d.get_item("_version")? {
                if !v_nt.is_none() {
                    let epoch = validate_epoch(py, &v_nt.getattr("epoch")?)?;
                    let release = validate_release(py, &v_nt.getattr("release")?)?;
                    let pre_obj = v_nt.getattr("pre")?;
                    let pre = if pre_obj.is_none() {
                        None
                    } else {
                        Some(validate_pre(py, &pre_obj)?)
                    };
                    let post_obj = v_nt.getattr("post")?;
                    let post = if post_obj.is_none() {
                        None
                    } else {
                        let pt = post_obj.cast::<PyTuple>()?;
                        Some(validate_nonneg_int(py, &pt.get_item(1)?, "post")?)
                    };
                    let dev_obj = v_nt.getattr("dev")?;
                    let dev = if dev_obj.is_none() {
                        None
                    } else {
                        let dt = dev_obj.cast::<PyTuple>()?;
                        Some(validate_nonneg_int(py, &dt.get_item(1)?, "dev")?)
                    };
                    let loc_obj = v_nt.getattr("local")?;
                    let local = restore_local_from_py(&loc_obj)?;
                    self.parsed = ParsedVersion {
                        epoch,
                        release,
                        pre,
                        post,
                        dev,
                        local,
                    };
                    return Ok(());
                }
            }
        }
        Err(PyTypeError::new_err(format!(
            "Cannot restore Version from {state:?}"
        )))
    }
}

fn restore_local_from_py(loc_obj: &Bound<'_, PyAny>) -> PyResult<Option<Vec<LocalPart>>> {
    if loc_obj.is_none() {
        return Ok(None);
    }
    let tup = loc_obj.cast::<PyTuple>()?;
    let mut parts = Vec::with_capacity(tup.len());
    for item in tup.iter() {
        if let Some(n) = VersionNum::from_py(&item) {
            parts.push(LocalPart::Num(n));
        } else {
            parts.push(LocalPart::Str(item.extract::<String>()?));
        }
    }
    Ok(Some(parts))
}

fn validate_epoch(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<VersionNum> {
    if obj.is_none() || obj.eq(0)? {
        return Ok(VersionNum::Small(0));
    }
    if let Some(n) = VersionNum::from_py(obj) {
        return Ok(n);
    }
    Err(invalid_version_err(
        py,
        format!("epoch must be non-negative integer, got {obj}"),
    ))
}

fn validate_nonneg_int(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    field: &str,
) -> PyResult<VersionNum> {
    if let Some(n) = VersionNum::from_py(obj) {
        return Ok(n);
    }
    Err(invalid_version_err(
        py,
        format!("{field} must be non-negative integer, got {obj}"),
    ))
}

fn validate_release(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<VersionNum>> {
    if let Ok(tup) = obj.cast::<PyTuple>() {
        if !tup.is_empty() {
            let mut res = Vec::with_capacity(tup.len());
            let mut ok = true;
            for item in tup.iter() {
                if let Some(n) = VersionNum::from_py(&item) {
                    res.push(n);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                return Ok(res);
            }
        }
    }
    Err(invalid_version_err(
        py,
        format!("release must be a non-empty tuple of non-negative integers, got {obj}"),
    ))
}

fn validate_pre(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<(PreTag, VersionNum)> {
    if let Ok(tup) = obj.cast::<PyTuple>() {
        if tup.len() == 2 {
            let letter_obj = tup.get_item(0)?;
            let num_obj = tup.get_item(1)?;
            if let Ok(letter_str) = letter_obj.extract::<String>() {
                let norm = normalize_pre_str(&letter_str);
                let tag = match norm.as_str() {
                    "a" => Some(PreTag::A),
                    "b" => Some(PreTag::B),
                    "rc" => Some(PreTag::Rc),
                    _ => None,
                };
                if let (Some(t), Some(n)) = (tag, VersionNum::from_py(&num_obj)) {
                    return Ok((t, n));
                }
            }
        }
    }
    Err(invalid_version_err(
        py,
        format!("pre must be a tuple of ('a'|'b'|'rc', non-negative int), got {obj}"),
    ))
}

fn validate_local(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<LocalPart>> {
    if let Ok(s) = obj.extract::<String>() {
        if let Some(loc) = parse_local_str(&s) {
            return Ok(loc);
        }
    }
    Err(invalid_version_err(
        py,
        format!("local must be a valid version string, got {obj:?}"),
    ))
}

fn build_parsed_from_parts(
    py: Python<'_>,
    epoch: Option<&Bound<'_, PyAny>>,
    release: Option<&Bound<'_, PyAny>>,
    pre: Option<&Bound<'_, PyAny>>,
    post: Option<&Bound<'_, PyAny>>,
    dev: Option<&Bound<'_, PyAny>>,
    local: Option<&Bound<'_, PyAny>>,
) -> PyResult<ParsedVersion> {
    let ep = match epoch {
        None => VersionNum::Small(0),
        Some(e) => validate_epoch(py, e)?,
    };
    let rel = match release {
        None => vec![VersionNum::Small(0)],
        Some(r) => validate_release(py, r)?,
    };
    let pr = match pre {
        None => None,
        Some(p) if p.is_none() => None,
        Some(p) => Some(validate_pre(py, p)?),
    };
    let po = match post {
        None => None,
        Some(p) if p.is_none() => None,
        Some(p) => Some(validate_nonneg_int(py, p, "post")?),
    };
    let dv = match dev {
        None => None,
        Some(d) if d.is_none() => None,
        Some(d) => Some(validate_nonneg_int(py, d, "dev")?),
    };
    let lc = match local {
        None => None,
        Some(l) if l.is_none() => None,
        Some(l) => Some(validate_local(py, l)?),
    };
    Ok(ParsedVersion {
        epoch: ep,
        release: rel,
        pre: pr,
        post: po,
        dev: dv,
        local: lc,
    })
}

pub fn parsed_to_cmpkey<'py>(
    py: Python<'py>,
    parsed: &ParsedVersion,
) -> PyResult<Bound<'py, PyTuple>> {
    let ep = parsed.epoch.to_py(py)?;
    let trimmed = parsed.trimmed_release();
    let mut rel_items = Vec::with_capacity(trimmed.len());
    for seg in trimmed {
        rel_items.push(seg.to_py(py)?);
    }
    let rel_tup = PyTuple::new(py, rel_items)?.into_any().unbind();

    let (pr, pn) = parsed.pre_rank_and_num();
    let (po, pon) = match &parsed.post {
        Some(n) => (1i8, Some(n)),
        None => (0i8, None),
    };
    let (dr, dn) = match &parsed.dev {
        Some(n) => (0i8, Some(n)),
        None => (1i8, None),
    };
    let pn_py = match pn {
        Some(n) => n.to_py(py)?,
        None => 0u64.into_pyobject(py)?.into_any().unbind(),
    };
    let pon_py = match pon {
        Some(n) => n.to_py(py)?,
        None => 0u64.into_pyobject(py)?.into_any().unbind(),
    };
    let dn_py = match dn {
        Some(n) => n.to_py(py)?,
        None => 0u64.into_pyobject(py)?.into_any().unbind(),
    };
    let suffix = PyTuple::new(
        py,
        [
            (pr as i64).into_pyobject(py)?.into_any().unbind(),
            pn_py,
            (po as i64).into_pyobject(py)?.into_any().unbind(),
            pon_py,
            (dr as i64).into_pyobject(py)?.into_any().unbind(),
            dn_py,
        ],
    )?
    .into_any()
    .unbind();

    if let Some(loc) = &parsed.local {
        let mut loc_items = Vec::with_capacity(loc.len());
        for part in loc {
            let pair = match part {
                LocalPart::Num(n) => PyTuple::new(
                    py,
                    [n.to_py(py)?, "".into_pyobject(py)?.into_any().unbind()],
                )?,
                LocalPart::Str(s) => PyTuple::new(
                    py,
                    [
                        (-1i64).into_pyobject(py)?.into_any().unbind(),
                        s.into_pyobject(py)?.into_any().unbind(),
                    ],
                )?,
            };
            loc_items.push(pair.into_any().unbind());
        }
        let loc_tup = PyTuple::new(py, loc_items)?.into_any().unbind();
        PyTuple::new(py, [ep, rel_tup, suffix, loc_tup])
    } else {
        PyTuple::new(py, [ep, rel_tup, suffix])
    }
}

#[pyfunction]
pub fn normalize_pre(letter: &Bound<'_, PyAny>) -> PyResult<String> {
    let borrowed = extract_str(letter, "letter")?;
    Ok(normalize_pre_str(borrowed.as_str()))
}

#[pyfunction]
pub fn parse(py: Python<'_>, version: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let borrowed = extract_str(version, "version")?;
    let s = borrowed.as_str();
    let parsed = parse_version_str(s).ok_or_else(|| {
        let repr = version
            .repr()
            .map(|r| r.to_string())
            .unwrap_or_else(|_| format!("{s:?}"));
        invalid_version_err(py, format!("Invalid version: {repr}"))
    })?;
    Ok(Py::new(py, Version::from_parsed(parsed))?.into_any())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn _cmpkey<'py>(
    py: Python<'py>,
    epoch: &Bound<'py, PyAny>,
    release: &Bound<'py, PyAny>,
    pre: Option<&Bound<'py, PyAny>>,
    post: Option<&Bound<'py, PyAny>>,
    dev: Option<&Bound<'py, PyAny>>,
    local: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let ep = validate_epoch(py, epoch)?;
    let rel = validate_release(py, release)?;
    let pr = match pre {
        None => None,
        Some(p) if p.is_none() => None,
        Some(p) => Some(validate_pre(py, p)?),
    };
    let po = match post {
        None => None,
        Some(p) if p.is_none() => None,
        Some(p) => {
            if let Ok(tup) = p.cast::<PyTuple>() {
                Some(validate_nonneg_int(py, &tup.get_item(1)?, "post")?)
            } else {
                return Err(PyValueError::new_err("invalid post tuple"));
            }
        }
    };
    let dv = match dev {
        None => None,
        Some(d) if d.is_none() => None,
        Some(d) => {
            if let Ok(tup) = d.cast::<PyTuple>() {
                Some(validate_nonneg_int(py, &tup.get_item(1)?, "dev")?)
            } else {
                return Err(PyValueError::new_err("invalid dev tuple"));
            }
        }
    };
    let lc = match local {
        None => None,
        Some(l) if l.is_none() => None,
        Some(l) => restore_local_from_py(l)?,
    };
    let parsed = ParsedVersion {
        epoch: ep,
        release: rel,
        pre: pr,
        post: po,
        dev: dv,
        local: lc,
    };
    parsed_to_cmpkey(py, &parsed)
}
