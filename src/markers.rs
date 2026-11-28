use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyAny, PyBool, PyDict, PyFrozenSet, PySet, PyString, PyTuple, PyType};

use crate::errors::{invalid_marker_syntax_err, undefined_comparison_err, undefined_env_name_err};
use crate::ffi::extract_str;
use crate::simd::skip_horizontal_ws;
use crate::specifiers::{parse_single_specifier, SpecData};
use crate::utils::canonicalize_name_str;
use crate::version::parse_version_str;

const MAX_MARKER_NESTING: usize = 200;

static MARKERS_MOD: PyOnceLock<Py<PyModule>> = PyOnceLock::new();
static DEFAULT_ENV_FN: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static CACHED_ENV_OBJ: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static CACHED_ENV_DATA: PyOnceLock<(usize, DefaultEnvSnapshot)> = PyOnceLock::new();
static PARSER_CLASSES: PyOnceLock<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> = PyOnceLock::new();

#[derive(Clone)]
pub struct DefaultEnvSnapshot {
    pub implementation_name: String,
    pub implementation_version: String,
    pub os_name: String,
    pub platform_machine: String,
    pub platform_release: String,
    pub platform_system: String,
    pub platform_version: String,
    pub python_full_version: String,
    pub platform_python_implementation: String,
    pub python_version: String,
    pub sys_platform: String,
}

impl DefaultEnvSnapshot {
    fn get_key(&self, key: &str) -> Option<&str> {
        match key {
            "implementation_name" => Some(&self.implementation_name),
            "implementation_version" => Some(&self.implementation_version),
            "os_name" => Some(&self.os_name),
            "platform_machine" => Some(&self.platform_machine),
            "platform_release" => Some(&self.platform_release),
            "platform_system" => Some(&self.platform_system),
            "platform_version" => Some(&self.platform_version),
            "python_full_version" => Some(&self.python_full_version),
            "platform_python_implementation" => Some(&self.platform_python_implementation),
            "python_version" => Some(&self.python_version),
            "sys_platform" => Some(&self.sys_platform),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MarkerVar {
    Variable(String),
    Value(String),
}

impl MarkerVar {
    pub fn serialize(&self) -> Result<String, &'static str> {
        match self {
            MarkerVar::Variable(s) => Ok(s.clone()),
            MarkerVar::Value(s) => {
                if !s.contains('"') {
                    Ok(format!("\"{s}\""))
                } else if !s.contains('\'') {
                    Ok(format!("'{s}'"))
                } else {
                    Err("Cannot serialize marker value containing both quote characters")
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkerOp {
    In,
    NotIn,
    Arbitrary,
    Eq,
    Ne,
    Compat,
    Le,
    Ge,
    Lt,
    Gt,
}

impl MarkerOp {
    pub fn as_str(self) -> &'static str {
        match self {
            MarkerOp::In => "in",
            MarkerOp::NotIn => "not in",
            MarkerOp::Arbitrary => "===",
            MarkerOp::Eq => "==",
            MarkerOp::Ne => "!=",
            MarkerOp::Compat => "~=",
            MarkerOp::Le => "<=",
            MarkerOp::Ge => ">=",
            MarkerOp::Lt => "<",
            MarkerOp::Gt => ">",
        }
    }

    pub fn from_str_op(s: &str) -> Option<Self> {
        match s {
            "in" => Some(MarkerOp::In),
            "not in" => Some(MarkerOp::NotIn),
            "===" => Some(MarkerOp::Arbitrary),
            "==" => Some(MarkerOp::Eq),
            "!=" => Some(MarkerOp::Ne),
            "~=" => Some(MarkerOp::Compat),
            "<=" => Some(MarkerOp::Le),
            ">=" => Some(MarkerOp::Ge),
            "<" => Some(MarkerOp::Lt),
            ">" => Some(MarkerOp::Gt),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoolOp {
    And,
    Or,
}

impl BoolOp {
    pub fn as_str(self) -> &'static str {
        match self {
            BoolOp::And => "and",
            BoolOp::Or => "or",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MarkerAtom {
    Item(MarkerVar, MarkerOp, MarkerVar),
    Group(Vec<MarkerElem>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MarkerElem {
    Atom(MarkerAtom),
    Bool(BoolOp),
}

pub struct SyntaxErr {
    pub message: String,
    pub span: (usize, usize),
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn skip_ws(bytes: &[u8], mut pos: usize) -> usize {
    pos += skip_horizontal_ws(&bytes[pos..]);
    pos
}

fn match_keyword_ci_or_exact(source: &str, pos: usize, kw: &str) -> bool {
    let bytes = source.as_bytes();
    let kw_bytes = kw.as_bytes();
    let end = pos + kw_bytes.len();
    if end > bytes.len() {
        return false;
    }
    if &bytes[pos..end] != kw_bytes {
        return false;
    }
    let prev_ok = pos == 0 || !is_word_byte(bytes[pos - 1]);
    let next_ok = end == bytes.len() || !is_word_byte(bytes[end]);
    prev_ok && next_ok
}

fn match_variable(source: &str, pos: usize) -> Option<(String, usize)> {
    const VARS: &[(&str, &str)] = &[
        (
            "platform_python_implementation",
            "platform_python_implementation",
        ),
        (
            "platform.python_implementation",
            "platform_python_implementation",
        ),
        ("implementation_version", "implementation_version"),
        ("python_implementation", "platform_python_implementation"),
        ("implementation_name", "implementation_name"),
        ("python_full_version", "python_full_version"),
        ("dependency_groups", "dependency_groups"),
        ("platform_release", "platform_release"),
        ("platform_version", "platform_version"),
        ("platform.version", "platform_version"),
        ("platform_machine", "platform_machine"),
        ("platform.machine", "platform_machine"),
        ("platform_system", "platform_system"),
        ("python_version", "python_version"),
        ("sys_platform", "sys_platform"),
        ("sys.platform", "sys_platform"),
        ("os_name", "os_name"),
        ("os.name", "os_name"),
        ("extras", "extras"),
        ("extra", "extra"),
    ];
    let bytes = source.as_bytes();
    if pos > 0 && is_word_byte(bytes[pos - 1]) {
        return None;
    }
    for &(pat, norm) in VARS {
        let pat_bytes = pat.as_bytes();
        let end = pos + pat_bytes.len();
        if end <= bytes.len()
            && &bytes[pos..end] == pat_bytes
            && (end == bytes.len() || !is_word_byte(bytes[end]))
        {
            return Some((norm.to_owned(), end));
        }
    }
    None
}

fn match_quoted_string(source: &str, pos: usize) -> Option<usize> {
    let bytes = source.as_bytes();
    if pos >= bytes.len() {
        return None;
    }
    let quote = bytes[pos];
    if quote != b'\'' && quote != b'"' {
        return None;
    }
    let mut i = pos + 1;
    while i < bytes.len() {
        if bytes[i] == quote {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

fn decode_python_str(
    py: Python<'_>,
    raw: &str,
    source: &str,
    span: (usize, usize),
) -> Result<String, SyntaxErr> {
    if !raw.contains('\\') && raw.chars().all(|c| !c.is_control()) {
        return Ok(raw[1..raw.len() - 1].to_owned());
    }
    let ast = py.import("ast").map_err(|_| SyntaxErr {
        message: "Invalid quoted string".to_owned(),
        span,
    })?;
    match ast.call_method1("literal_eval", (raw,)) {
        Ok(val) => Ok(val
            .str()
            .map(|s| s.to_string())
            .unwrap_or_else(|_| raw[1..raw.len() - 1].to_owned())),
        Err(_) => {
            let _ = source;
            Err(SyntaxErr {
                message: "Invalid quoted string".to_owned(),
                span,
            })
        }
    }
}

fn normalize_atom_extras(mut lhs: MarkerVar, op: MarkerOp, mut rhs: MarkerVar) -> MarkerAtom {
    match (&lhs, &rhs) {
        (MarkerVar::Variable(lv), MarkerVar::Value(rv)) if lv == "extra" => {
            rhs = MarkerVar::Value(canonicalize_name_str(rv));
        }
        (MarkerVar::Value(lv), MarkerVar::Variable(rv)) if rv == "extra" => {
            lhs = MarkerVar::Value(canonicalize_name_str(lv));
        }
        (MarkerVar::Value(lv), MarkerVar::Variable(rv))
            if rv == "extras" || rv == "dependency_groups" =>
        {
            lhs = MarkerVar::Value(canonicalize_name_str(lv));
        }
        _ => {}
    }
    MarkerAtom::Item(lhs, op, rhs)
}

fn parse_marker_var(py: Python<'_>, source: &str, pos: &mut usize) -> Result<MarkerVar, SyntaxErr> {
    if let Some((var_name, end)) = match_variable(source, *pos) {
        *pos = end;
        return Ok(MarkerVar::Variable(var_name));
    }
    if let Some(end) = match_quoted_string(source, *pos) {
        let span = (*pos, end);
        let raw = &source[*pos..end];
        let decoded = decode_python_str(py, raw, source, span)?;
        *pos = end;
        return Ok(MarkerVar::Value(decoded));
    }
    Err(SyntaxErr {
        message: "Expected a marker variable or quoted string".to_owned(),
        span: (*pos, *pos),
    })
}

fn parse_marker_op(source: &str, pos: &mut usize) -> Result<MarkerOp, SyntaxErr> {
    let bytes = source.as_bytes();
    if match_keyword_ci_or_exact(source, *pos, "in") {
        *pos += 2;
        return Ok(MarkerOp::In);
    }
    if match_keyword_ci_or_exact(source, *pos, "not") {
        *pos += 3;
        let ws_end = skip_ws(bytes, *pos);
        if ws_end == *pos {
            return Err(SyntaxErr {
                message: "Expected whitespace after 'not'".to_owned(),
                span: (*pos, *pos),
            });
        }
        *pos = ws_end;
        if !match_keyword_ci_or_exact(source, *pos, "in") {
            return Err(SyntaxErr {
                message: "Expected 'in' after 'not'".to_owned(),
                span: (*pos, *pos),
            });
        }
        *pos += 2;
        return Ok(MarkerOp::NotIn);
    }
    const OPS: &[(&str, MarkerOp)] = &[
        ("===", MarkerOp::Arbitrary),
        ("==", MarkerOp::Eq),
        ("~=", MarkerOp::Compat),
        ("!=", MarkerOp::Ne),
        ("<=", MarkerOp::Le),
        (">=", MarkerOp::Ge),
        ("<", MarkerOp::Lt),
        (">", MarkerOp::Gt),
    ];
    for &(sym, op) in OPS {
        if source[*pos..].starts_with(sym) {
            *pos += sym.len();
            return Ok(op);
        }
    }
    Err(SyntaxErr {
        message: "Expected marker operator, one of <=, <, !=, ==, >=, >, ~=, ===, in, not in"
            .to_owned(),
        span: (*pos, *pos),
    })
}

fn parse_marker_item(
    py: Python<'_>,
    source: &str,
    pos: &mut usize,
) -> Result<MarkerAtom, SyntaxErr> {
    let bytes = source.as_bytes();
    let lhs = parse_marker_var(py, source, pos)?;
    *pos = skip_ws(bytes, *pos);
    let op = parse_marker_op(source, pos)?;
    *pos = skip_ws(bytes, *pos);
    let rhs = parse_marker_var(py, source, pos)?;
    Ok(normalize_atom_extras(lhs, op, rhs))
}

fn parse_marker_atom(
    py: Python<'_>,
    source: &str,
    pos: &mut usize,
    depth: usize,
) -> Result<MarkerAtom, SyntaxErr> {
    let bytes = source.as_bytes();
    *pos = skip_ws(bytes, *pos);
    let atom = if *pos < bytes.len() && bytes[*pos] == b'(' {
        if depth >= MAX_MARKER_NESTING {
            return Err(SyntaxErr {
                message: format!(
                    "Marker expression is nested more than {MAX_MARKER_NESTING} levels deep"
                ),
                span: (*pos, *pos),
            });
        }
        let open_pos = *pos;
        *pos += 1;
        let inner = parse_marker_list(py, source, pos, depth + 1)?;
        if *pos >= bytes.len() || bytes[*pos] != b')' {
            return Err(SyntaxErr {
                message: "Expected matching RIGHT_PARENTHESIS for LEFT_PARENTHESIS, after marker expression".to_owned(),
                span: (open_pos, *pos),
            });
        }
        *pos += 1;
        MarkerAtom::Group(inner)
    } else {
        parse_marker_item(py, source, pos)?
    };
    *pos = skip_ws(bytes, *pos);
    Ok(atom)
}

pub fn parse_marker_list(
    py: Python<'_>,
    source: &str,
    pos: &mut usize,
    depth: usize,
) -> Result<Vec<MarkerElem>, SyntaxErr> {
    let mut expr = vec![MarkerElem::Atom(parse_marker_atom(py, source, pos, depth)?)];
    loop {
        let bool_op = if match_keyword_ci_or_exact(source, *pos, "and") {
            *pos += 3;
            Some(BoolOp::And)
        } else if match_keyword_ci_or_exact(source, *pos, "or") {
            *pos += 2;
            Some(BoolOp::Or)
        } else {
            None
        };
        let Some(bop) = bool_op else {
            break;
        };
        let rhs = parse_marker_atom(py, source, pos, depth)?;
        expr.push(MarkerElem::Bool(bop));
        expr.push(MarkerElem::Atom(rhs));
    }
    Ok(expr)
}

pub fn parse_full_marker(py: Python<'_>, source: &str) -> Result<Vec<MarkerElem>, SyntaxErr> {
    let mut pos = 0usize;
    let res = parse_marker_list(py, source, &mut pos, 0)?;
    if pos != source.len() {
        return Err(SyntaxErr {
            message: "Expected end of marker expression".to_owned(),
            span: (pos, pos),
        });
    }
    Ok(res)
}

fn format_marker_elems(
    elems: &[MarkerElem],
    first: bool,
    out: &mut String,
) -> Result<(), &'static str> {
    if elems.len() == 1 {
        match &elems[0] {
            MarkerElem::Atom(MarkerAtom::Group(inner)) => {
                return format_marker_elems(inner, first, out);
            }
            MarkerElem::Atom(MarkerAtom::Item(lhs, op, rhs)) => {
                out.push_str(&lhs.serialize()?);
                out.push(' ');
                out.push_str(op.as_str());
                out.push(' ');
                out.push_str(&rhs.serialize()?);
                return Ok(());
            }
            MarkerElem::Bool(_) => {}
        }
    }
    if !first {
        out.push('(');
    }
    for (idx, el) in elems.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        match el {
            MarkerElem::Bool(b) => out.push_str(b.as_str()),
            MarkerElem::Atom(MarkerAtom::Item(lhs, op, rhs)) => {
                out.push_str(&lhs.serialize()?);
                out.push(' ');
                out.push_str(op.as_str());
                out.push(' ');
                out.push_str(&rhs.serialize()?);
            }
            MarkerElem::Atom(MarkerAtom::Group(inner)) => {
                format_marker_elems(inner, false, out)?;
            }
        }
    }
    if !first {
        out.push(')');
    }
    Ok(())
}

fn splice_operand(elems: &[MarkerElem], op: BoolOp) -> Vec<MarkerElem> {
    let mut cur = elems;
    while cur.len() == 1 {
        if let MarkerElem::Atom(MarkerAtom::Group(inner)) = &cur[0] {
            cur = inner;
        } else {
            break;
        }
    }
    let same_op = cur
        .iter()
        .skip(1)
        .step_by(2)
        .all(|e| matches!(e, MarkerElem::Bool(b) if *b == op));
    if same_op {
        cur.to_vec()
    } else {
        vec![MarkerElem::Atom(MarkerAtom::Group(cur.to_vec()))]
    }
}

enum EnvVal<'a> {
    Str(&'a str),
    OwnedStr(String),
    Set(Vec<String>),
}

impl<'a> EnvVal<'a> {
    fn as_str(&self) -> Option<&str> {
        match self {
            EnvVal::Str(s) => Some(s),
            EnvVal::OwnedStr(s) => Some(s.as_str()),
            EnvVal::Set(_) => None,
        }
    }
}

fn is_version_marker_key(key: &str) -> bool {
    matches!(
        key,
        "implementation_version" | "platform_release" | "python_full_version" | "python_version"
    )
}

fn eval_op_str(py: Python<'_>, lhs: &str, op: MarkerOp, rhs: &str, key: &str) -> PyResult<bool> {
    if is_version_marker_key(key) {
        let full = format!("{}{}", op.as_str(), rhs);
        if let Some((sop, ver, sv)) = parse_single_specifier(&full) {
            let mut sd = SpecData {
                op: sop,
                version: ver,
                spec_version: sv,
                prereleases: None,
                intervals: None,
            };
            if let Some(parsed) = parse_version_str(lhs) {
                return Ok(sd.contains_parsed(&parsed, Some(true)));
            }
            if sop == crate::specifiers::SpecOp::Arbitrary {
                return Ok(lhs.to_lowercase() == sd.version.to_lowercase());
            }
            return Ok(false);
        }
    }
    match op {
        MarkerOp::In => Ok(rhs.contains(lhs)),
        MarkerOp::NotIn => Ok(!rhs.contains(lhs)),
        MarkerOp::Lt => Ok(false),
        MarkerOp::Le => Ok(lhs == rhs),
        MarkerOp::Eq => Ok(lhs == rhs),
        MarkerOp::Ne => Ok(lhs != rhs),
        MarkerOp::Ge => Ok(lhs == rhs),
        MarkerOp::Gt => Ok(false),
        MarkerOp::Compat | MarkerOp::Arbitrary => Err(undefined_comparison_err(
            py,
            format!("Undefined <Op({:?})> on {lhs:?} and {rhs:?}.", op.as_str()),
        )),
    }
}

fn eval_op_set(
    py: Python<'_>,
    lhs: &str,
    op: MarkerOp,
    rhs_set: &[String],
    key: &str,
) -> PyResult<bool> {
    if is_version_marker_key(key) {
        // InvalidSpecifier when formatted against a set -> falls through to string/set ops
    }
    match op {
        MarkerOp::In => Ok(rhs_set.iter().any(|s| s == lhs)),
        MarkerOp::NotIn => Ok(!rhs_set.iter().any(|s| s == lhs)),
        MarkerOp::Lt => Ok(false),
        MarkerOp::Gt => Ok(false),
        MarkerOp::Le | MarkerOp::Eq | MarkerOp::Ge => Ok(false),
        MarkerOp::Ne => Ok(true),
        MarkerOp::Compat | MarkerOp::Arbitrary => Err(undefined_comparison_err(
            py,
            format!(
                "Undefined <Op({:?})> on {lhs:?} and {rhs_set:?}.",
                op.as_str()
            ),
        )),
    }
}

fn eval_extra_set(
    py: Python<'_>,
    extras: &[String],
    op: MarkerOp,
    literal: &str,
) -> PyResult<bool> {
    let effective_empty = extras.is_empty();
    match op {
        MarkerOp::Eq => {
            if effective_empty {
                Ok(literal.is_empty())
            } else {
                Ok(extras.iter().any(|e| e == literal))
            }
        }
        MarkerOp::Ne => {
            if effective_empty {
                Ok(!literal.is_empty())
            } else {
                Ok(!extras.iter().any(|e| e == literal))
            }
        }
        _ => Err(undefined_comparison_err(
            py,
            format!(
                "Undefined <Op({:?})> on {extras:?} and {literal:?}.",
                op.as_str()
            ),
        )),
    }
}

fn extract_set_items(obj: &Bound<'_, PyAny>) -> PyResult<Option<Vec<String>>> {
    if let Ok(s) = obj.cast::<PySet>() {
        let mut out = Vec::with_capacity(s.len());
        for item in s.iter() {
            out.push(item.extract::<String>()?);
        }
        return Ok(Some(out));
    }
    if let Ok(fs) = obj.cast::<PyFrozenSet>() {
        let mut out = Vec::with_capacity(fs.len());
        for item in fs.iter() {
            out.push(item.extract::<String>()?);
        }
        return Ok(Some(out));
    }
    let collections_abc = obj.py().import("collections.abc")?;
    let abstract_set = collections_abc.getattr("Set")?;
    if obj.is_instance(&abstract_set)? {
        let mut out = Vec::new();
        for item in obj.try_iter()? {
            out.push(item?.extract::<String>()?);
        }
        return Ok(Some(out));
    }
    Ok(None)
}

fn eval_elems_fast(
    py: Python<'_>,
    elems: &[MarkerElem],
    snap: &DefaultEnvSnapshot,
    context: &str,
    extra_override: Option<&EnvVal<'_>>,
    overrides: Option<&Bound<'_, PyDict>>,
) -> PyResult<bool> {
    let mut any_group_true = false;
    let mut group_ok = true;
    for el in elems {
        match el {
            MarkerElem::Bool(BoolOp::Or) => {
                any_group_true |= group_ok;
                group_ok = true;
            }
            MarkerElem::Bool(BoolOp::And) => {}
            MarkerElem::Atom(MarkerAtom::Group(inner)) => {
                let sub = eval_elems_fast(py, inner, snap, context, extra_override, overrides)?;
                group_ok &= sub;
            }
            MarkerElem::Atom(MarkerAtom::Item(lhs, op, rhs)) => {
                let ok =
                    eval_atom_fast(py, lhs, *op, rhs, snap, context, extra_override, overrides)?;
                group_ok &= ok;
            }
        }
    }
    Ok(any_group_true || group_ok)
}

#[allow(clippy::too_many_arguments)]
fn eval_atom_fast(
    py: Python<'_>,
    lhs: &MarkerVar,
    op: MarkerOp,
    rhs: &MarkerVar,
    snap: &DefaultEnvSnapshot,
    context: &str,
    extra_override: Option<&EnvVal<'_>>,
    overrides: Option<&Bound<'_, PyDict>>,
) -> PyResult<bool> {
    let lookup = |key: &str| -> PyResult<EnvVal<'_>> {
        if let Some(ov) = overrides {
            if let Some(val) = ov.get_item(key)? {
                if key == "extra" {
                    if let Some(eo) = extra_override {
                        return Ok(match eo {
                            EnvVal::Str(s) => EnvVal::OwnedStr((*s).to_owned()),
                            EnvVal::OwnedStr(s) => EnvVal::OwnedStr(s.clone()),
                            EnvVal::Set(v) => EnvVal::Set(v.clone()),
                        });
                    }
                }
                if let Ok(s) = val.extract::<String>() {
                    if key == "python_full_version" && s.ends_with('+') {
                        return Ok(EnvVal::OwnedStr(format!("{s}local")));
                    }
                    return Ok(EnvVal::OwnedStr(s));
                }
                if let Some(set_v) = extract_set_items(&val)? {
                    return Ok(EnvVal::Set(set_v));
                }
                return Err(undefined_comparison_err(
                    py,
                    format!("Invalid marker environment value {val:?} for {key:?}"),
                ));
            }
        }
        if key == "extra" {
            if let Some(eo) = extra_override {
                return Ok(match eo {
                    EnvVal::Str(s) => EnvVal::OwnedStr((*s).to_owned()),
                    EnvVal::OwnedStr(s) => EnvVal::OwnedStr(s.clone()),
                    EnvVal::Set(v) => EnvVal::Set(v.clone()),
                });
            }
            if context == "metadata" {
                return Ok(EnvVal::Str(""));
            }
            return Err(undefined_env_name_err(py, key.to_owned()));
        }
        if key == "extras" || key == "dependency_groups" {
            if context == "lock_file" {
                return Ok(EnvVal::Set(Vec::new()));
            }
            return Err(undefined_env_name_err(py, key.to_owned()));
        }
        if let Some(v) = snap.get_key(key) {
            return Ok(EnvVal::Str(v));
        }
        Err(undefined_env_name_err(py, key.to_owned()))
    };

    match (lhs, rhs) {
        (MarkerVar::Variable(key), MarkerVar::Value(rhs_lit)) => {
            let lhs_val = lookup(key)?;
            match lhs_val {
                EnvVal::Set(set_v) => {
                    if key == "extra" {
                        return eval_extra_set(py, &set_v, op, rhs_lit);
                    }
                    Err(undefined_comparison_err(
                        py,
                        format!(
                            "Set-valued marker {key:?} can only be used with the membership form (e.g. \"<name>\" in {key}); it cannot appear on the left-hand side of {:?}.",
                            op.as_str()
                        ),
                    ))
                }
                EnvVal::Str(_) | EnvVal::OwnedStr(_) => {
                    let ls = lhs_val.as_str().unwrap_or("");
                    if key == "extras" || key == "dependency_groups" {
                        return Err(undefined_comparison_err(
                            py,
                            format!("Marker '{key}' must be a set, not {rhs_lit:?}."),
                        ));
                    }
                    eval_op_str(py, ls, op, rhs_lit, key)
                }
            }
        }
        (MarkerVar::Value(lhs_lit), MarkerVar::Variable(key)) => {
            let rhs_val = lookup(key)?;
            match rhs_val {
                EnvVal::Set(set_v) => {
                    if key == "extra" {
                        return eval_extra_set(py, &set_v, op, lhs_lit);
                    }
                    let norm_lhs = canonicalize_name_str(lhs_lit);
                    let norm_set: Vec<String> =
                        set_v.iter().map(|s| canonicalize_name_str(s)).collect();
                    eval_op_set(py, &norm_lhs, op, &norm_set, key)
                }
                EnvVal::Str(_) | EnvVal::OwnedStr(_) => {
                    let rs = rhs_val.as_str().unwrap_or("");
                    if key == "extras" || key == "dependency_groups" {
                        return Err(undefined_comparison_err(
                            py,
                            format!("Marker '{key}' must be a set, not {rs:?}."),
                        ));
                    }
                    eval_op_str(py, lhs_lit, op, rs, key)
                }
            }
        }
        (MarkerVar::Variable(k1), MarkerVar::Variable(k2)) => {
            let v1 = lookup(k1)?;
            let v2 = lookup(k2)?;
            let s1 = v1.as_str().ok_or_else(|| {
                undefined_comparison_err(py, format!("Marker {k1:?} must be a string"))
            })?;
            match v2 {
                EnvVal::Set(set_v) => eval_op_set(py, s1, op, &set_v, k1),
                EnvVal::Str(_) | EnvVal::OwnedStr(_) => {
                    eval_op_str(py, s1, op, v2.as_str().unwrap_or(""), k1)
                }
            }
        }
        (MarkerVar::Value(l1), MarkerVar::Value(l2)) => eval_op_str(py, l1, op, l2, ""),
    }
}

fn eval_elems_mapping(
    py: Python<'_>,
    elems: &[MarkerElem],
    env: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let mut any_group_true = false;
    let mut group_ok = true;
    for el in elems {
        match el {
            MarkerElem::Bool(BoolOp::Or) => {
                any_group_true |= group_ok;
                group_ok = true;
            }
            MarkerElem::Bool(BoolOp::And) => {}
            MarkerElem::Atom(MarkerAtom::Group(inner)) => {
                let sub = eval_elems_mapping(py, inner, env)?;
                group_ok &= sub;
            }
            MarkerElem::Atom(MarkerAtom::Item(lhs, op, rhs)) => {
                let ok = eval_atom_mapping(py, lhs, *op, rhs, env)?;
                group_ok &= ok;
            }
        }
    }
    Ok(any_group_true || group_ok)
}

fn lookup_mapping<'py>(
    py: Python<'py>,
    env: &Bound<'py, PyAny>,
    key: &str,
) -> PyResult<Bound<'py, PyAny>> {
    match env.get_item(key) {
        Ok(v) => Ok(v),
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyKeyError>(py) => {
            Err(undefined_env_name_err(py, key.to_owned()))
        }
        Err(e) => Err(e),
    }
}

fn eval_atom_mapping(
    py: Python<'_>,
    lhs: &MarkerVar,
    op: MarkerOp,
    rhs: &MarkerVar,
    env: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let (lhs_obj, rhs_obj, key): (Py<PyAny>, Py<PyAny>, String) = match (lhs, rhs) {
        (MarkerVar::Variable(k), MarkerVar::Value(rv)) => {
            let lv = lookup_mapping(py, env, k)?.unbind();
            (lv, PyString::new(py, rv).into_any().unbind(), k.clone())
        }
        (MarkerVar::Value(lv), MarkerVar::Variable(k)) => {
            let rv = lookup_mapping(py, env, k)?;
            if k == "extra" {
                if let Some(set_v) = extract_set_items(&rv)? {
                    return eval_extra_set(py, &set_v, op, lv);
                }
            }
            (
                PyString::new(py, lv).into_any().unbind(),
                rv.unbind(),
                k.clone(),
            )
        }
        (MarkerVar::Variable(k1), MarkerVar::Variable(k2)) => {
            let lv = lookup_mapping(py, env, k1)?.unbind();
            let rv = lookup_mapping(py, env, k2)?.unbind();
            (lv, rv, k1.clone())
        }
        (MarkerVar::Value(lv), MarkerVar::Value(rv)) => (
            PyString::new(py, lv).into_any().unbind(),
            PyString::new(py, rv).into_any().unbind(),
            String::new(),
        ),
    };

    let lhs_b = lhs_obj.bind(py);
    let rhs_b = rhs_obj.bind(py);
    let Ok(lhs_str) = lhs_b.extract::<String>() else {
        if key == "extra" {
            if let Some(set_v) = extract_set_items(lhs_b)? {
                let lit = rhs_b.extract::<String>()?;
                return eval_extra_set(py, &set_v, op, &lit);
            }
            return Err(undefined_comparison_err(
                py,
                format!("Marker 'extra' must be a string, not {lhs_b:?}."),
            ));
        }
        return Err(undefined_comparison_err(
            py,
            format!(
                "Set-valued marker {key:?} can only be used with the membership form (e.g. \"<name>\" in {key}); it cannot appear on the left-hand side of {:?}.",
                op.as_str()
            ),
        ));
    };

    if key == "extra" {
        let Ok(rs) = rhs_b.extract::<String>() else {
            return Err(undefined_comparison_err(
                py,
                format!("Marker 'extra' must be a string, not {rhs_b:?}."),
            ));
        };
        return eval_op_str(py, &lhs_str, op, &rs, &key);
    }

    if key == "extras" || key == "dependency_groups" {
        if let Ok(_rs) = rhs_b.extract::<String>() {
            return Err(undefined_comparison_err(
                py,
                format!("Marker '{key}' must be a set, not {rhs_b:?}."),
            ));
        }
        if let Some(set_v) = extract_set_items(rhs_b)? {
            let norm_lhs = canonicalize_name_str(&lhs_str);
            let norm_set: Vec<String> = set_v.iter().map(|s| canonicalize_name_str(s)).collect();
            return eval_op_set(py, &norm_lhs, op, &norm_set, &key);
        }
        return Err(undefined_comparison_err(
            py,
            format!("Marker '{key}' must be a set, not {rhs_b:?}."),
        ));
    }

    if let Ok(rs) = rhs_b.extract::<String>() {
        eval_op_str(py, &lhs_str, op, &rs, &key)
    } else if let Some(set_v) = extract_set_items(rhs_b)? {
        eval_op_set(py, &lhs_str, op, &set_v, &key)
    } else {
        Err(undefined_comparison_err(
            py,
            format!("Undefined comparison on {lhs_str:?} and {rhs_b:?}."),
        ))
    }
}

fn elems_to_py(py: Python<'_>, elems: &[MarkerElem]) -> PyResult<Py<PyAny>> {
    let (var_cls, val_cls, op_cls) = PARSER_CLASSES.get_or_try_init(py, || {
        let m = py.import("ppackaging._parser")?;
        Ok::<_, PyErr>((
            m.getattr("Variable")?.unbind(),
            m.getattr("Value")?.unbind(),
            m.getattr("Op")?.unbind(),
        ))
    })?;
    let list = pyo3::types::PyList::empty(py);
    for el in elems {
        match el {
            MarkerElem::Bool(b) => list.append(b.as_str())?,
            MarkerElem::Atom(MarkerAtom::Group(inner)) => {
                list.append(elems_to_py(py, inner)?)?;
            }
            MarkerElem::Atom(MarkerAtom::Item(lhs, op, rhs)) => {
                let lv = match lhs {
                    MarkerVar::Variable(s) => var_cls.bind(py).call1((s.as_str(),))?,
                    MarkerVar::Value(s) => val_cls.bind(py).call1((s.as_str(),))?,
                };
                let ov = op_cls.bind(py).call1((op.as_str(),))?;
                let rv = match rhs {
                    MarkerVar::Variable(s) => var_cls.bind(py).call1((s.as_str(),))?,
                    MarkerVar::Value(s) => val_cls.bind(py).call1((s.as_str(),))?,
                };
                let tup = PyTuple::new(py, [lv, ov, rv])?;
                list.append(tup)?;
            }
        }
    }
    Ok(list.into_any().unbind())
}

fn py_to_elems(obj: &Bound<'_, PyAny>) -> PyResult<Vec<MarkerElem>> {
    let mut out = Vec::new();
    for item_res in obj.try_iter()? {
        let item = item_res?;
        if let Ok(s) = item.extract::<String>() {
            if s == "and" {
                out.push(MarkerElem::Bool(BoolOp::And));
            } else if s == "or" {
                out.push(MarkerElem::Bool(BoolOp::Or));
            } else {
                return Err(PyTypeError::new_err(format!("Unexpected marker {s:?}")));
            }
        } else if let Ok(tup) = item.cast::<PyTuple>() {
            if tup.len() != 3 {
                return Err(PyTypeError::new_err("Marker tuple must have 3 elements"));
            }
            let lhs_o = tup.get_item(0)?;
            let op_o = tup.get_item(1)?;
            let rhs_o = tup.get_item(2)?;
            let lhs = py_node_to_var(&lhs_o)?;
            let op_s: String = op_o.getattr("value")?.extract()?;
            let op = MarkerOp::from_str_op(&op_s)
                .ok_or_else(|| PyTypeError::new_err(format!("Unknown op {op_s:?}")))?;
            let rhs = py_node_to_var(&rhs_o)?;
            out.push(MarkerElem::Atom(MarkerAtom::Item(lhs, op, rhs)));
        } else {
            out.push(MarkerElem::Atom(MarkerAtom::Group(py_to_elems(&item)?)));
        }
    }
    Ok(out)
}

fn py_node_to_var(obj: &Bound<'_, PyAny>) -> PyResult<MarkerVar> {
    let cls_name = obj.get_type().name()?.to_string();
    let val: String = obj.getattr("value")?.extract()?;
    if cls_name == "Variable" {
        Ok(MarkerVar::Variable(val))
    } else {
        Ok(MarkerVar::Value(val))
    }
}

fn get_default_env_snapshot(py: Python<'_>) -> PyResult<Option<DefaultEnvSnapshot>> {
    let markers_mod = MARKERS_MOD
        .get_or_try_init(py, || py.import("ppackaging.markers").map(Bound::unbind))?
        .bind(py);
    let current_fn = markers_mod.getattr("default_environment")?;
    let orig_fn = DEFAULT_ENV_FN.get_or_try_init(py, || {
        let f = markers_mod.getattr("_orig_default_environment")?;
        Ok::<_, PyErr>(f.unbind())
    })?;
    if !current_fn.is(orig_fn.bind(py)) {
        return Ok(None);
    }
    let cached_obj = CACHED_ENV_OBJ
        .get_or_try_init(py, || {
            Ok::<_, PyErr>(markers_mod.getattr("_cached_default_environment")?.unbind())
        })?
        .bind(py);
    let cached_inner = cached_obj.getattr("_cached")?;
    if !cached_inner.is_none() {
        let dict_ptr = cached_inner.as_ptr() as usize;
        if let Some((ptr, snap)) = CACHED_ENV_DATA.get(py) {
            if *ptr == dict_ptr {
                return Ok(Some(snap.clone()));
            }
        }
    }
    let cached_dict = cached_obj.call0()?;
    let dict_ptr = cached_dict.as_ptr() as usize;
    if let Some((ptr, snap)) = CACHED_ENV_DATA.get(py) {
        if *ptr == dict_ptr {
            return Ok(Some(snap.clone()));
        }
    }
    let d = cached_dict.cast::<PyDict>()?;
    let get_s = |k: &str| -> PyResult<String> {
        d.get_item(k)?
            .ok_or_else(|| PyTypeError::new_err(format!("missing {k}")))?
            .extract::<String>()
    };
    let mut pfv = get_s("python_full_version")?;
    if pfv.ends_with('+') {
        pfv.push_str("local");
    }
    let snap = DefaultEnvSnapshot {
        implementation_name: get_s("implementation_name")?,
        implementation_version: get_s("implementation_version")?,
        os_name: get_s("os_name")?,
        platform_machine: get_s("platform_machine")?,
        platform_release: get_s("platform_release")?,
        platform_system: get_s("platform_system")?,
        platform_version: get_s("platform_version")?,
        python_full_version: pfv,
        platform_python_implementation: get_s("platform_python_implementation")?,
        python_version: get_s("python_version")?,
        sys_platform: get_s("sys_platform")?,
    };
    let _ = CACHED_ENV_DATA.set(py, (dict_ptr, snap.clone()));
    Ok(Some(snap))
}

fn new_marker_with_elems(
    py: Python<'_>,
    cls: &Bound<'_, PyType>,
    elems: Vec<MarkerElem>,
    py_markers: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    if cls.is(py.get_type::<Marker>()) {
        return Ok(Py::new(
            py,
            Marker {
                elems,
                py_markers,
                serialized: None,
            },
        )?
        .into_any());
    }
    let inst = cls.call_method1("__new__", (cls,))?;
    {
        let mut m = inst.cast::<Marker>()?.borrow_mut();
        m.elems = elems;
        m.py_markers = py_markers;
        m.serialized = None;
    }
    Ok(inst.unbind())
}

fn join_markers_op(
    slf: &Bound<'_, Marker>,
    other: &Bound<'_, PyAny>,
    op: BoolOp,
) -> PyResult<Py<PyAny>> {
    let py = slf.py();
    let Ok(other_m) = other.cast::<Marker>() else {
        return Ok(py.NotImplemented());
    };
    let combined = if slf.as_ptr() == other_m.as_ptr() {
        let mut a = slf.borrow_mut();
        a.sync_elems_from_py(py)?;
        let mut out = splice_operand(&a.elems, op);
        out.push(MarkerElem::Bool(op));
        out.extend(splice_operand(&a.elems, op));
        out
    } else {
        let mut a = slf.borrow_mut();
        a.sync_elems_from_py(py)?;
        let mut b = other_m.borrow_mut();
        b.sync_elems_from_py(py)?;
        let mut out = splice_operand(&a.elems, op);
        out.push(MarkerElem::Bool(op));
        out.extend(splice_operand(&b.elems, op));
        out
    };
    new_marker_with_elems(py, &slf.get_type(), combined, None)
}

#[pyclass(subclass, module = "ppackaging.markers")]
pub struct Marker {
    pub elems: Vec<MarkerElem>,
    pub py_markers: Option<Py<PyAny>>,
    pub serialized: Option<String>,
}

impl Marker {
    pub fn from_elems(elems: Vec<MarkerElem>) -> Self {
        Marker {
            elems,
            py_markers: None,
            serialized: None,
        }
    }

    pub fn clone_marker(&mut self, py: Python<'_>) -> PyResult<Self> {
        self.sync_elems_from_py(py)?;
        Ok(Marker::from_elems(self.elems.clone()))
    }

    fn sync_elems_from_py(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(pm) = &self.py_markers {
            self.elems = py_to_elems(pm.bind(py))?;
            self.serialized = None;
        }
        Ok(())
    }

    pub fn format_string(&mut self, py: Python<'_>) -> PyResult<String> {
        self.sync_elems_from_py(py)?;
        if let Some(s) = &self.serialized {
            return Ok(s.clone());
        }
        let mut out = String::new();
        if let Err(msg) = format_marker_elems(&self.elems, true, &mut out) {
            return Err(PyValueError::new_err(msg));
        }
        self.serialized = Some(out.clone());
        Ok(out)
    }
}

#[pymethods]
impl Marker {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        Marker {
            elems: Vec::new(),
            py_markers: None,
            serialized: None,
        }
    }

    #[pyo3(name = "__init__")]
    fn init(&mut self, py: Python<'_>, marker: &Bound<'_, PyAny>) -> PyResult<()> {
        let borrowed = extract_str(marker, "marker")?;
        let s = borrowed.as_str();
        match parse_full_marker(py, s) {
            Ok(elems) => {
                self.elems = elems;
                self.py_markers = None;
                self.serialized = None;
                Ok(())
            }
            Err(e) => Err(invalid_marker_syntax_err(py, &e.message, s, e.span)),
        }
    }

    #[classmethod]
    fn _from_markers(cls: &Bound<'_, PyType>, markers: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let elems = py_to_elems(markers)?;
        new_marker_with_elems(cls.py(), cls, elems, Some(markers.clone().unbind()))
    }

    #[getter]
    fn _markers(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(pm) = &self.py_markers {
            return Ok(pm.clone_ref(py));
        }
        let pm = elems_to_py(py, &self.elems)?;
        self.py_markers = Some(pm.clone_ref(py));
        Ok(pm)
    }

    #[setter(_markers)]
    fn set_markers_py(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.elems = py_to_elems(value)?;
        self.py_markers = Some(value.clone().unbind());
        self.serialized = None;
        Ok(())
    }

    #[getter]
    fn _serialized(&self) -> Option<String> {
        self.serialized.clone()
    }

    #[setter(_serialized)]
    fn set_serialized_py(&mut self, value: Option<String>) {
        self.serialized = value;
    }

    fn __str__(&mut self, py: Python<'_>) -> PyResult<String> {
        self.format_string(py)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let cls_name = slf.get_type().name()?;
        let s = slf.borrow_mut().format_string(py)?;
        let s_repr = PyString::new(py, &s).repr()?;
        Ok(format!("<{cls_name}({s_repr})>"))
    }

    fn __hash__(&mut self, py: Python<'_>) -> PyResult<u64> {
        let s = self.format_string(py)?;
        let mut h = DefaultHasher::new();
        s.hash(&mut h);
        Ok(h.finish())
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
        let Ok(other_m) = other.cast::<Marker>() else {
            return Ok(py.NotImplemented());
        };
        let eq = if slf.as_ptr() == other_m.as_ptr() {
            true
        } else {
            let s1 = slf.borrow_mut().format_string(py)?;
            let s2 = other_m.borrow_mut().format_string(py)?;
            s1 == s2
        };
        let res = if matches!(op, CompareOp::Eq) { eq } else { !eq };
        Ok(PyBool::new(py, res).to_owned().into_any().unbind())
    }

    fn __and__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        join_markers_op(slf, other, BoolOp::And)
    }

    fn __or__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        join_markers_op(slf, other, BoolOp::Or)
    }

    fn __getstate__(&mut self, py: Python<'_>) -> PyResult<String> {
        self.format_string(py)
    }

    fn __setstate__(&mut self, py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<()> {
        self.serialized = None;
        self.py_markers = None;
        if let Ok(s) = state.extract::<String>() {
            match parse_full_marker(py, &s) {
                Ok(elems) => {
                    self.elems = elems;
                    return Ok(());
                }
                Err(_) => {
                    return Err(PyTypeError::new_err(format!(
                        "Cannot restore Marker from {state:?}"
                    )));
                }
            }
        }
        if let Ok(d) = state.cast::<PyDict>() {
            if let Some(mv) = d.get_item("_markers")? {
                if mv.is_instance_of::<pyo3::types::PyList>() {
                    self.elems = py_to_elems(&mv)?;
                    self.py_markers = Some(mv.unbind());
                    return Ok(());
                }
            }
        }
        if let Ok(tup) = state.cast::<PyTuple>() {
            if tup.len() == 2 {
                if let Ok(sd) = tup.get_item(1)?.cast::<PyDict>() {
                    if let Some(mv) = sd.get_item("_markers")? {
                        if mv.is_instance_of::<pyo3::types::PyList>() {
                            self.elems = py_to_elems(&mv)?;
                            self.py_markers = Some(mv.unbind());
                            return Ok(());
                        }
                    }
                }
            }
        }
        Err(PyTypeError::new_err(format!(
            "Cannot restore Marker from {state:?}"
        )))
    }

    #[pyo3(signature = (environment=None, context="metadata"))]
    pub fn evaluate(
        &mut self,
        py: Python<'_>,
        environment: Option<&Bound<'_, PyAny>>,
        context: &str,
    ) -> PyResult<bool> {
        self.sync_elems_from_py(py)?;
        if let Some(snap) = get_default_env_snapshot(py)? {
            let env_dict_opt = match environment {
                None => None,
                Some(e) if e.is_none() => None,
                Some(e) => {
                    if let Ok(d) = e.cast::<PyDict>() {
                        Some(d)
                    } else {
                        // Mapping fallback
                        let markers_mod = py.import("ppackaging.markers")?;
                        let prep = markers_mod.call_method1("prepare_environment", (e, context))?;
                        return eval_elems_mapping(py, &self.elems, &prep);
                    }
                }
            };
            let extra_override = if let Some(d) = env_dict_opt {
                if let Some(ev) = d.get_item("extra")? {
                    if ev.is_none() || (ev.is_empty().unwrap_or(false)) {
                        Some(EnvVal::Str(""))
                    } else if let Ok(s) = ev.extract::<String>() {
                        Some(EnvVal::OwnedStr(canonicalize_name_str(&s)))
                    } else if let Some(set_v) = extract_set_items(&ev)? {
                        let norm = set_v
                            .into_iter()
                            .map(|s| canonicalize_name_str(&s))
                            .collect();
                        Some(EnvVal::Set(norm))
                    } else if !ev.is_instance_of::<pyo3::types::PyBytes>()
                        && !ev.is_instance_of::<pyo3::types::PyByteArray>()
                    {
                        if let Ok(iter) = ev.try_iter() {
                            let mut norm = Vec::new();
                            for item_res in iter {
                                let item = item_res?;
                                let s = item.extract::<String>().map_err(|_| {
                                    undefined_comparison_err(
                                        py,
                                        format!("Marker 'extra' must be a string, not {ev:?}."),
                                    )
                                })?;
                                norm.push(canonicalize_name_str(&s));
                            }
                            if norm.is_empty() {
                                Some(EnvVal::Str(""))
                            } else {
                                Some(EnvVal::Set(norm))
                            }
                        } else {
                            return Err(undefined_comparison_err(
                                py,
                                format!("Marker 'extra' must be a string, not {ev:?}."),
                            ));
                        }
                    } else {
                        return Err(undefined_comparison_err(
                            py,
                            format!("Marker 'extra' must be a string, not {ev:?}."),
                        ));
                    }
                } else {
                    None
                }
            } else {
                None
            };
            return eval_elems_fast(
                py,
                &self.elems,
                &snap,
                context,
                extra_override.as_ref(),
                env_dict_opt,
            );
        }

        // Monkeypatched default_environment fallback
        let markers_mod = py.import("ppackaging.markers")?;
        let prep = markers_mod.call_method1(
            "prepare_environment",
            (
                environment
                    .map(|e| e.clone().unbind())
                    .unwrap_or_else(|| py.None()),
                context,
            ),
        )?;
        eval_elems_mapping(py, &self.elems, &prep)
    }

    fn evaluate_prepared(
        &mut self,
        py: Python<'_>,
        environment: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        self.sync_elems_from_py(py)?;
        eval_elems_mapping(py, &self.elems, environment)
    }
}
