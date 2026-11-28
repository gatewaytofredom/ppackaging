use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use pyo3::basic::CompareOp;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PySet, PyString, PyTuple};

use crate::errors::{invalid_requirement_msg_err, invalid_requirement_syntax_err};
use crate::ffi::extract_str;
use crate::markers::{parse_marker_list, Marker, MarkerElem};
use crate::simd::skip_horizontal_ws;
use crate::specifiers::{Specifier, SpecifierSet};
use crate::utils::canonicalize_name_str;

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn skip_ws(bytes: &[u8], pos: usize) -> usize {
    pos + skip_horizontal_ws(&bytes[pos..])
}

/// Match `\b[a-zA-Z0-9][a-zA-Z0-9._-]*\b` at `pos`.
fn match_identifier(source: &str, pos: usize) -> Option<&str> {
    let bytes = source.as_bytes();
    if pos >= bytes.len() || !bytes[pos].is_ascii_alphanumeric() {
        return None;
    }
    if pos > 0 && is_word_byte(bytes[pos - 1]) {
        return None;
    }
    let mut end = pos + 1;
    while end < bytes.len() {
        let b = bytes[end];
        if b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-' {
            end += 1;
        } else {
            break;
        }
    }
    // Enforce trailing `\b`: last char must be word char iff next char is NOT word char.
    while end > pos {
        let last_word = is_word_byte(bytes[end - 1]);
        let next_word = end < bytes.len() && is_word_byte(bytes[end]);
        if last_word != next_word {
            return Some(&source[pos..end]);
        }
        end -= 1;
    }
    None
}

enum ParsedReqSpec {
    Empty,
    Set(SpecifierSet),
    Raw(String),
}

struct ParsedReqData {
    name: String,
    url: Option<String>,
    extras: Vec<String>,
    spec: ParsedReqSpec,
    marker: Option<Vec<MarkerElem>>,
}

fn parse_extras_list(py: Python<'_>, source: &str, pos: &mut usize) -> Result<Vec<String>, PyErr> {
    let bytes = source.as_bytes();
    let mut extras = Vec::new();
    let Some(first) = match_identifier(source, *pos) else {
        return Ok(extras);
    };
    extras.push(first.to_owned());
    *pos += first.len();

    loop {
        *pos = skip_ws(bytes, *pos);
        if match_identifier(source, *pos).is_some() {
            return Err(invalid_requirement_syntax_err(
                py,
                "Expected comma between extra names",
                source,
                (*pos, *pos),
            ));
        }
        if *pos >= bytes.len() || bytes[*pos] != b',' {
            break;
        }
        *pos += 1;
        *pos = skip_ws(bytes, *pos);
        let Some(next_ex) = match_identifier(source, *pos) else {
            return Err(invalid_requirement_syntax_err(
                py,
                "Expected extra name after comma",
                source,
                (*pos, *pos),
            ));
        };
        extras.push(next_ex.to_owned());
        *pos += next_ex.len();
    }
    Ok(extras)
}

fn parse_extras(py: Python<'_>, source: &str, pos: &mut usize) -> Result<Vec<String>, PyErr> {
    let bytes = source.as_bytes();
    if *pos >= bytes.len() || bytes[*pos] != b'[' {
        return Ok(Vec::new());
    }
    let open_pos = *pos;
    *pos += 1;
    *pos = skip_ws(bytes, *pos);
    let extras = parse_extras_list(py, source, pos)?;
    *pos = skip_ws(bytes, *pos);
    if *pos >= bytes.len() || bytes[*pos] != b']' {
        return Err(invalid_requirement_syntax_err(
            py,
            "Expected matching RIGHT_BRACKET for LEFT_BRACKET, after extras",
            source,
            (open_pos, *pos),
        ));
    }
    *pos += 1;
    *pos = skip_ws(bytes, *pos);
    Ok(extras)
}

fn try_parse_specifier_list(py: Python<'_>, source: &str, pos: &mut usize) -> Option<SpecifierSet> {
    let bytes = source.as_bytes();
    let start = *pos;
    let mut end = start;
    // [\t\x20-\x28\x2a-\x3a\x3c-\x7e]*(?=[;)]|\Z)
    while end < bytes.len() {
        let b = bytes[end];
        if b == b';' || b == b')' {
            break;
        }
        let valid = b == b'\t'
            || (0x20..=0x28).contains(&b)
            || (0x2a..=0x3a).contains(&b)
            || (0x3c..=0x7e).contains(&b);
        if !valid {
            return None;
        }
        end += 1;
    }
    if end == start {
        return None;
    }
    let text = &source[start..end];
    let Ok(ss) = SpecifierSet::from_str_internal(py, text, None) else {
        return None;
    };
    let commas = text.bytes().filter(|&b| b == b',').count();
    let trimmed_end = text.trim_end_matches([' ', '\t']).ends_with(',');
    if ss.specs.len() != commas + 1
        && !(!ss.specs.is_empty() && ss.specs.len() == commas && trimmed_end)
    {
        return None;
    }
    *pos = end;
    Some(ss)
}

fn parse_version_many(
    py: Python<'_>,
    source: &str,
    pos: &mut usize,
) -> Result<ParsedReqSpec, PyErr> {
    if *pos == source.len() {
        return Ok(ParsedReqSpec::Empty);
    }
    if let Some(ss) = try_parse_specifier_list(py, source, pos) {
        return Ok(ParsedReqSpec::Set(ss));
    }
    // Fallback to report exact packaging syntax errors for .* or +local on disallowed ops
    let mut parsed_str = String::new();
    let bytes = source.as_bytes();
    loop {
        let span_start = *pos;
        // Scan until comma, semicolon, paren, whitespace, or end to find if a valid SPECIFIER starts here.
        let spec_opt = match_specifier_prefix(&source[*pos..]);
        let Some(spec_len) = spec_opt else {
            break;
        };
        let sp_text = &source[*pos..*pos + spec_len];
        parsed_str.push_str(sp_text);
        *pos += spec_len;

        if source[*pos..].starts_with(".*") {
            let msg = if sp_text.starts_with("!=")
                || (sp_text.starts_with("==") && !sp_text.starts_with("==="))
            {
                ".* suffix cannot be used with pre-release, post-release, dev or local versions"
            } else {
                ".* suffix can only be used with `==` or `!=` operators"
            };
            return Err(invalid_requirement_syntax_err(
                py,
                msg,
                source,
                (span_start, *pos + 1),
            ));
        }
        if let Some(local_len) = match_local_trail(&source[*pos..]) {
            let _ = local_len;
            return Err(invalid_requirement_syntax_err(
                py,
                "Local version label can only be used with `==` or `!=` operators",
                source,
                (span_start, *pos),
            ));
        }
        *pos = skip_ws(bytes, *pos);
        if *pos >= bytes.len() || bytes[*pos] != b',' {
            break;
        }
        parsed_str.push(',');
        *pos += 1;
        *pos = skip_ws(bytes, *pos);
    }
    if parsed_str.is_empty() {
        Ok(ParsedReqSpec::Empty)
    } else {
        Ok(ParsedReqSpec::Raw(parsed_str))
    }
}

fn match_local_trail(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() < 2 || b[0] != b'+' || !(b[1].is_ascii_lowercase() || b[1].is_ascii_digit()) {
        return None;
    }
    let mut i = 2;
    while i < b.len() {
        if b[i].is_ascii_lowercase() || b[i].is_ascii_digit() {
            i += 1;
        } else if (b[i] == b'-' || b[i] == b'_' || b[i] == b'.')
            && i + 1 < b.len()
            && (b[i + 1].is_ascii_lowercase() || b[i + 1].is_ascii_digit())
        {
            i += 2;
        } else {
            break;
        }
    }
    Some(i)
}

fn match_specifier_prefix(s: &str) -> Option<usize> {
    // Try longest matching prefix that satisfies parse_single_specifier.
    let bytes = s.as_bytes();
    let op_len = if s.starts_with("===") {
        3
    } else if s.starts_with("~=")
        || s.starts_with("==")
        || s.starts_with("!=")
        || s.starts_with("<=")
        || s.starts_with(">=")
    {
        2
    } else if s.starts_with('<') || s.starts_with('>') {
        1
    } else {
        return None;
    };
    let mut end = op_len;
    while end < bytes.len() && (bytes[end] == b' ' || bytes[end] == b'\t') {
        end += 1;
    }
    if op_len == 3 {
        let start = end;
        while end < bytes.len()
            && !bytes[end].is_ascii_whitespace()
            && bytes[end] != b';'
            && bytes[end] != b')'
        {
            end += 1;
        }
        return if end > start { Some(end) } else { None };
    }
    // Scan candidate specifier chars until whitespace, comma, semicolon, or paren
    let mut max_end = end;
    while max_end < bytes.len() {
        let c = bytes[max_end];
        if c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-' | b'+' | b'!' | b'*') {
            max_end += 1;
        } else {
            break;
        }
    }
    for try_end in (end + 1..=max_end).rev() {
        if crate::specifiers::parse_single_specifier(&s[..try_end]).is_some() {
            return Some(try_end);
        }
    }
    None
}

fn parse_req_specifier(
    py: Python<'_>,
    source: &str,
    pos: &mut usize,
) -> Result<ParsedReqSpec, PyErr> {
    let bytes = source.as_bytes();
    if *pos >= bytes.len() || bytes[*pos] != b'(' {
        return parse_version_many(py, source, pos);
    }
    let open_pos = *pos;
    *pos += 1;
    *pos = skip_ws(bytes, *pos);
    let parsed = parse_version_many(py, source, pos)?;
    if *pos >= bytes.len() || bytes[*pos] != b')' {
        return Err(invalid_requirement_syntax_err(
            py,
            "Expected matching RIGHT_PARENTHESIS for LEFT_PARENTHESIS, after version specifier",
            source,
            (open_pos, *pos),
        ));
    }
    *pos += 1;
    *pos = skip_ws(bytes, *pos);
    Ok(parsed)
}

fn parse_req_marker(
    py: Python<'_>,
    source: &str,
    pos: &mut usize,
    span_start: usize,
    expected: &str,
) -> Result<Vec<MarkerElem>, PyErr> {
    let bytes = source.as_bytes();
    if *pos >= bytes.len() || bytes[*pos] != b';' {
        return Err(invalid_requirement_syntax_err(
            py,
            &format!("Expected {expected} or end"),
            source,
            (span_start, *pos),
        ));
    }
    *pos += 1;
    match parse_marker_list(py, source, pos, 0) {
        Ok(m) => Ok(m),
        Err(e) => Err(invalid_requirement_syntax_err(
            py, &e.message, source, e.span,
        )),
    }
}

fn parse_requirement_str(py: Python<'_>, source: &str) -> Result<ParsedReqData, PyErr> {
    let bytes = source.as_bytes();
    let mut pos = skip_ws(bytes, 0);

    let Some(name_slice) = match_identifier(source, pos) else {
        return Err(invalid_requirement_syntax_err(
            py,
            "Expected package name at the start of dependency specifier",
            source,
            (pos, pos),
        ));
    };
    let name = name_slice.to_owned();
    pos += name_slice.len();
    pos = skip_ws(bytes, pos);

    let extras = parse_extras(py, source, &mut pos)?;

    let mut url: Option<String> = None;
    let mut spec = ParsedReqSpec::Empty;
    let mut marker: Option<Vec<MarkerElem>> = None;

    if pos < bytes.len() && bytes[pos] == b'@' {
        pos += 1;
        pos = skip_ws(bytes, pos);
        let url_start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos == url_start {
            return Err(invalid_requirement_syntax_err(
                py,
                "Expected URL after @",
                source,
                (pos, pos),
            ));
        }
        url = Some(source[url_start..pos].to_owned());
        if pos < bytes.len() {
            let ws_after = skip_ws(bytes, pos);
            if ws_after == pos {
                return Err(invalid_requirement_syntax_err(
                    py,
                    "Expected whitespace after URL",
                    source,
                    (pos, pos),
                ));
            }
            pos = ws_after;
            if pos < bytes.len() {
                marker = Some(parse_req_marker(
                    py,
                    source,
                    &mut pos,
                    url_start,
                    "semicolon (after URL and whitespace)",
                )?);
            }
        }
    } else {
        let spec_start = pos;
        spec = parse_req_specifier(py, source, &mut pos)?;
        if pos < bytes.len() {
            let has_spec = !matches!(spec, ParsedReqSpec::Empty);
            let expected = if has_spec {
                "comma (within version specifier), semicolon (after version specifier)"
            } else {
                "semicolon (after name with no version specifier)"
            };
            marker = Some(parse_req_marker(
                py, source, &mut pos, spec_start, expected,
            )?);
        }
    }

    if pos != bytes.len() {
        return Err(invalid_requirement_syntax_err(
            py,
            "Expected end of dependency specifier",
            source,
            (pos, pos),
        ));
    }

    Ok(ParsedReqData {
        name,
        url,
        extras,
        spec,
        marker,
    })
}

#[pyclass(subclass, module = "ppackaging.requirements")]
pub struct Requirement {
    pub name: String,
    pub url: Option<String>,
    pub extras: Py<PySet>,
    pub specifier: Py<SpecifierSet>,
    pub marker: Option<Py<Marker>>,
}

impl Requirement {
    fn format_string(&self, py: Python<'_>) -> PyResult<String> {
        let mut out = self.name.clone();
        let ex_set = self.extras.bind(py);
        if !ex_set.is_empty() {
            let mut ex: Vec<String> = Vec::with_capacity(ex_set.len());
            for item in ex_set.iter() {
                ex.push(item.extract::<String>()?);
            }
            ex.sort();
            out.push('[');
            out.push_str(&ex.join(","));
            out.push(']');
        }
        let spec_str = self.specifier.borrow_mut(py).canonical_string(py);
        if !spec_str.is_empty() {
            out.push_str(&spec_str);
        }
        if let Some(u) = &self.url {
            if !u.is_empty() {
                out.push_str(" @ ");
                out.push_str(u);
                if self.marker.is_some() {
                    out.push(' ');
                }
            }
        }
        if let Some(m) = &self.marker {
            let ms = m.borrow_mut(py).format_string(py)?;
            out.push_str("; ");
            out.push_str(&ms);
        }
        Ok(out)
    }

    fn normalized_extras_sorted(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        let ex_set = self.extras.bind(py);
        let mut out: Vec<String> = Vec::with_capacity(ex_set.len());
        for item in ex_set.iter() {
            let s: String = item.extract()?;
            out.push(canonicalize_name_str(&s));
        }
        out.sort();
        out.dedup();
        Ok(out)
    }
}

#[pymethods]
impl Requirement {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        py: Python<'_>,
        _args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Requirement {
            name: String::new(),
            url: None,
            extras: PySet::empty(py)?.unbind(),
            specifier: Py::new(py, SpecifierSet::empty())?,
            marker: None,
        })
    }

    #[pyo3(name = "__init__")]
    fn init(&mut self, py: Python<'_>, requirement_string: &Bound<'_, PyAny>) -> PyResult<()> {
        let borrowed = extract_str(requirement_string, "requirement_string")?;
        let s = borrowed.as_str();
        let parsed = parse_requirement_str(py, s)?;

        let extras_set = PySet::empty(py)?;
        for ex in parsed.extras {
            extras_set.add(ex)?;
        }

        let spec_py = match parsed.spec {
            ParsedReqSpec::Empty => Py::new(py, SpecifierSet::empty())?,
            ParsedReqSpec::Set(ss) => Py::new(py, ss)?,
            ParsedReqSpec::Raw(raw) => match SpecifierSet::from_str_internal(py, &raw, None) {
                Ok(ss) => Py::new(py, ss)?,
                Err(e) => return Err(invalid_requirement_msg_err(py, e.to_string())),
            },
        };

        let marker_py = match parsed.marker {
            None => None,
            Some(elems) => Some(Py::new(py, Marker::from_elems(elems))?),
        };

        self.name = parsed.name;
        self.url = parsed.url.filter(|u| !u.is_empty());
        self.extras = extras_set.unbind();
        self.specifier = spec_py;
        self.marker = marker_py;
        Ok(())
    }

    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    #[setter]
    fn set_name(&mut self, value: String) {
        self.name = value;
    }

    #[getter]
    fn url(&self) -> Option<&str> {
        self.url.as_deref()
    }

    #[setter]
    fn set_url(&mut self, value: Option<String>) {
        self.url = value.filter(|u| !u.is_empty());
    }

    #[getter]
    fn extras(&self, py: Python<'_>) -> Py<PySet> {
        self.extras.clone_ref(py)
    }

    #[setter]
    fn set_extras(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = value.cast::<PySet>() {
            self.extras = s.clone().unbind();
            return Ok(());
        }
        let new_set = PySet::empty(py)?;
        for item in value.try_iter()? {
            new_set.add(item?)?;
        }
        self.extras = new_set.unbind();
        Ok(())
    }

    #[getter]
    fn specifier(&self, py: Python<'_>) -> Py<SpecifierSet> {
        self.specifier.clone_ref(py)
    }

    #[setter]
    fn set_specifier(&mut self, value: Py<SpecifierSet>) {
        self.specifier = value;
    }

    #[getter]
    fn marker(&self, py: Python<'_>) -> Option<Py<Marker>> {
        self.marker.as_ref().map(|m| m.clone_ref(py))
    }

    #[setter]
    fn set_marker(&mut self, value: Option<Py<Marker>>) {
        self.marker = value;
    }

    fn __copy__(&self, py: Python<'_>) -> PyResult<Self> {
        let new_extras = PySet::empty(py)?;
        for item in self.extras.bind(py).iter() {
            new_extras.add(item)?;
        }
        let cloned_spec = Py::new(py, self.specifier.borrow(py).deep_clone(py)?)?;
        let cloned_marker = match &self.marker {
            None => None,
            Some(m) => Some(Py::new(py, m.borrow_mut(py).clone_marker(py)?)?),
        };
        Ok(Requirement {
            name: self.name.clone(),
            url: self.url.clone(),
            extras: new_extras.unbind(),
            specifier: cloned_spec,
            marker: cloned_marker,
        })
    }

    #[pyo3(signature = (**kwargs))]
    fn __replace__(
        slf: &Bound<'_, Self>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let copy_mod = py.import("copy")?;
        let cur = slf.borrow();
        let mut tmp_name = cur.name.clone();
        let mut tmp_url = cur.url.clone();
        let mut tmp_extras = cur.extras.clone_ref(py);
        let mut tmp_spec = cur.specifier.clone_ref(py);
        let mut tmp_marker = cur.marker.as_ref().map(|m| m.clone_ref(py));

        if let Some(kw) = kwargs {
            for (k_obj, v_obj) in kw.iter() {
                let k = k_obj.extract::<String>()?;
                match k.as_str() {
                    "name" => tmp_name = extract_str(&v_obj, "name")?.into_owned(),
                    "url" => {
                        tmp_url = if v_obj.is_none() {
                            None
                        } else {
                            let s = extract_str(&v_obj, "url")?.into_owned();
                            if s.is_empty() {
                                None
                            } else {
                                Some(s)
                            }
                        };
                    }
                    "extras" => {
                        let s = PySet::empty(py)?;
                        for it in v_obj.try_iter()? {
                            s.add(it?)?;
                        }
                        tmp_extras = s.unbind();
                    }
                    "specifier" => {
                        tmp_spec = v_obj.cast::<SpecifierSet>()?.clone().unbind();
                    }
                    "marker" => {
                        tmp_marker = if v_obj.is_none() {
                            None
                        } else {
                            Some(v_obj.cast::<Marker>()?.clone().unbind())
                        };
                    }
                    _ => {
                        return Err(PyTypeError::new_err(format!(
                            "Requirement.__replace__() got an unexpected keyword argument {k:?}"
                        )));
                    }
                }
            }
        }

        let tmp = Requirement {
            name: tmp_name.clone(),
            url: tmp_url.clone(),
            extras: tmp_extras.clone_ref(py),
            specifier: tmp_spec.clone_ref(py),
            marker: tmp_marker,
        };
        let tmp_str = tmp.format_string(py)?;
        drop(cur);

        let cls = slf.get_type();
        let result_obj = cls.call1((tmp_str.as_str(),))?;
        let res_ref = result_obj.cast::<Requirement>()?;
        let mut res_mut = res_ref.borrow_mut();

        let tmp_ex_eq = res_mut.extras.bind(py).eq(tmp_extras.bind(py))?;
        if res_mut.name != tmp_name || res_mut.url != tmp_url || !tmp_ex_eq {
            return Err(invalid_requirement_msg_err(
                py,
                format!("Replacement fields do not round-trip: {tmp_str:?}"),
            ));
        }
        let deep_spec = copy_mod.call_method1("deepcopy", (tmp_spec,))?;
        res_mut.specifier = deep_spec.cast_into::<SpecifierSet>()?.unbind();
        drop(res_mut);
        Ok(result_obj.unbind())
    }

    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        self.format_string(py)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let cls_name = slf.get_type().name()?;
        let s = slf.borrow().format_string(py)?;
        let s_repr = PyString::new(py, &s).repr()?;
        Ok(format!("<{cls_name}({s_repr})>"))
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<u64> {
        let mut h = DefaultHasher::new();
        canonicalize_name_str(&self.name).hash(&mut h);
        self.normalized_extras_sorted(py)?.hash(&mut h);
        let spec_hash = self.specifier.bind(py).hash()?;
        spec_hash.hash(&mut h);
        self.url.hash(&mut h);
        match &self.marker {
            None => 0u8.hash(&mut h),
            Some(m) => {
                1u8.hash(&mut h);
                let mh = m.bind(py).hash()?;
                mh.hash(&mut h);
            }
        }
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
        let Ok(other_req) = other.cast::<Requirement>() else {
            return Ok(py.NotImplemented());
        };
        let a = slf.borrow();
        let b = other_req.borrow();
        let eq = canonicalize_name_str(&a.name) == canonicalize_name_str(&b.name)
            && a.normalized_extras_sorted(py)? == b.normalized_extras_sorted(py)?
            && a.specifier.bind(py).eq(b.specifier.bind(py))?
            && a.url == b.url
            && match (&a.marker, &b.marker) {
                (None, None) => true,
                (Some(m1), Some(m2)) => m1.bind(py).eq(m2.bind(py))?,
                _ => false,
            };
        let res = if matches!(op, CompareOp::Eq) { eq } else { !eq };
        Ok(PyBool::new(py, res).to_owned().into_any().unbind())
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let req_str = self.format_string(py)?;
        let mut ss = self.specifier.borrow_mut(py);
        let ss_pre = ss.prereleases;
        let canon = ss._canonical_specs(py)?;
        let mut inner_pres: Vec<Option<bool>> = Vec::with_capacity(canon.len());
        for item in canon.iter() {
            let sp = item.cast::<Specifier>()?;
            inner_pres.push(sp.borrow().data.prereleases);
        }
        let inner_tup = PyTuple::new(py, inner_pres)?;
        PyTuple::new(
            py,
            [
                req_str.into_pyobject(py)?.into_any().unbind(),
                ss_pre.into_pyobject(py)?.into_any().unbind(),
                inner_tup.into_any().unbind(),
            ],
        )
    }

    fn __setstate__(&mut self, py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut req_str: Option<String> = None;
        let mut ss_pre: Option<bool> = None;
        let mut inner_opt: Option<Vec<Option<bool>>> = None;

        if let Ok(s) = state.extract::<String>() {
            req_str = Some(s);
        } else if let Ok(tup) = state.cast::<PyTuple>() {
            if tup.len() == 2 || tup.len() == 3 {
                if let (Ok(s), Ok(pre)) = (
                    tup.get_item(0)?.extract::<String>(),
                    tup.get_item(1)?.extract::<Option<bool>>(),
                ) {
                    req_str = Some(s);
                    ss_pre = pre;
                    if tup.len() == 3 {
                        let inner_obj = tup.get_item(2)?;
                        let inner_tup = inner_obj.cast::<PyTuple>().map_err(|_| {
                            PyTypeError::new_err(format!(
                                "Cannot restore Requirement from {state:?}"
                            ))
                        })?;
                        let mut v = Vec::with_capacity(inner_tup.len());
                        for it in inner_tup.iter() {
                            v.push(it.extract::<Option<bool>>().map_err(|_| {
                                PyTypeError::new_err(format!(
                                    "Cannot restore Requirement from {state:?}"
                                ))
                            })?);
                        }
                        inner_opt = Some(v);
                    }
                }
            }
        } else if let Ok(d) = state.cast::<PyDict>() {
            if d.contains("name")?
                && d.contains("url")?
                && d.contains("extras")?
                && d.contains("specifier")?
                && d.contains("marker")?
            {
                self.name = d.get_item("name")?.unwrap().extract()?;
                self.url = d.get_item("url")?.unwrap().extract()?;
                let ex_obj = d.get_item("extras")?.unwrap();
                self.set_extras(py, &ex_obj)?;
                self.specifier = d
                    .get_item("specifier")?
                    .unwrap()
                    .cast_into::<SpecifierSet>()?
                    .unbind();
                self.marker = d
                    .get_item("marker")?
                    .unwrap()
                    .extract::<Option<Py<Marker>>>()?;
                return Ok(());
            }
        }

        let Some(rs) = req_str else {
            return Err(PyTypeError::new_err(format!(
                "Cannot restore Requirement from {state:?}"
            )));
        };

        let tmp_cls = py.get_type::<Requirement>();
        let tmp_obj = tmp_cls.call1((rs.as_str(),)).map_err(|_| {
            PyTypeError::new_err(format!("Cannot restore Requirement from {state:?}"))
        })?;
        let tmp_req = tmp_obj.cast::<Requirement>()?;
        if let Some(inner) = inner_opt {
            let ss_bind = tmp_req.borrow().specifier.clone_ref(py);
            let mut ss_mut = ss_bind.borrow_mut(py);
            let specs = ss_mut._canonical_specs(py)?;
            if inner.len() != specs.len() {
                return Err(PyTypeError::new_err(format!(
                    "Cannot restore Requirement from {state:?}"
                )));
            }
            for (item, p) in specs.iter().zip(inner) {
                item.cast::<Specifier>()?.borrow_mut().data.prereleases = p;
            }
        }
        tmp_req.borrow().specifier.borrow_mut(py).prereleases = ss_pre;
        let tb = tmp_req.borrow();
        self.name = tb.name.clone();
        self.url = tb.url.clone();
        self.extras = tb.extras.clone_ref(py);
        self.specifier = tb.specifier.clone_ref(py);
        self.marker = tb.marker.as_ref().map(|m| m.clone_ref(py));
        Ok(())
    }
}
