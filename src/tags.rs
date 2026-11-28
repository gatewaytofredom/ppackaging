use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFrozenSet, PyString, PyTuple};

use crate::errors::{invalid_tag_err, too_many_tags_err, unsorted_tags_err};
use crate::ffi::extract_str;
use crate::simd::{ascii_lowercase_if_ascii, is_ascii};

#[inline]
fn lower_str(s: &str) -> String {
    if let Some(lower) = ascii_lowercase_if_ascii(s.as_bytes()) {
        lower
    } else {
        s.to_lowercase()
    }
}

#[inline]
fn compute_tag_hash(interpreter: &str, abi: &str, platform: &str) -> u64 {
    let mut h = DefaultHasher::new();
    interpreter.hash(&mut h);
    abi.hash(&mut h);
    platform.hash(&mut h);
    h.finish()
}

#[pyclass(from_py_object, module = "ppackaging.tags")]
#[derive(Clone)]
pub struct Tag {
    pub interpreter_val: String,
    pub abi_val: String,
    pub platform_val: String,
    pub hash_val: u64,
}

impl Tag {
    pub fn from_parts_raw(interpreter: &str, abi: &str, platform: &str) -> Self {
        let i = lower_str(interpreter);
        let a = lower_str(abi);
        let p = lower_str(platform);
        let h = compute_tag_hash(&i, &a, &p);
        Tag {
            interpreter_val: i,
            abi_val: a,
            platform_val: p,
            hash_val: h,
        }
    }
}

#[pymethods]
impl Tag {
    #[new]
    #[pyo3(signature = (interpreter=None, abi=None, platform=None))]
    fn new(
        interpreter: Option<&Bound<'_, PyAny>>,
        abi: Option<&Bound<'_, PyAny>>,
        platform: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let (Some(i_obj), Some(a_obj), Some(p_obj)) = (interpreter, abi, platform) else {
            return Ok(Tag {
                interpreter_val: String::new(),
                abi_val: String::new(),
                platform_val: String::new(),
                hash_val: 0,
            });
        };
        let i_b = extract_str(i_obj, "interpreter")?;
        let a_b = extract_str(a_obj, "abi")?;
        let p_b = extract_str(p_obj, "platform")?;
        Ok(Tag::from_parts_raw(
            i_b.as_str(),
            a_b.as_str(),
            p_b.as_str(),
        ))
    }

    #[getter]
    fn interpreter(&self) -> &str {
        &self.interpreter_val
    }

    #[getter]
    fn abi(&self) -> &str {
        &self.abi_val
    }

    #[getter]
    fn platform(&self) -> &str {
        &self.platform_val
    }

    #[getter]
    fn _interpreter(&self) -> &str {
        &self.interpreter_val
    }

    #[getter]
    fn _abi(&self) -> &str {
        &self.abi_val
    }

    #[getter]
    fn _platform(&self) -> &str {
        &self.platform_val
    }

    fn __str__(&self) -> String {
        format!(
            "{}-{}-{}",
            self.interpreter_val, self.abi_val, self.platform_val
        )
    }

    fn __repr__(slf: &Bound<'_, Self>) -> String {
        let b = slf.borrow();
        let ptr = slf.as_ptr() as usize;
        format!(
            "<{}-{}-{} @ {}>",
            b.interpreter_val, b.abi_val, b.platform_val, ptr
        )
    }

    fn __hash__(&self) -> u64 {
        self.hash_val
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
        let py = other.py();
        let Ok(other_tag) = other.cast::<Tag>() else {
            return Ok(py.NotImplemented());
        };
        let o = other_tag.borrow();
        let eq = self.hash_val == o.hash_val
            && self.platform_val == o.platform_val
            && self.abi_val == o.abi_val
            && self.interpreter_val == o.interpreter_val;
        match op {
            CompareOp::Eq => Ok(PyBool::new(py, eq).to_owned().into_any().unbind()),
            CompareOp::Ne => Ok(PyBool::new(py, !eq).to_owned().into_any().unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [
                self.interpreter_val.as_str(),
                self.abi_val.as_str(),
                self.platform_val.as_str(),
            ],
        )
    }

    fn __setstate__(&mut self, state: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(tup) = state.cast::<PyTuple>() {
            if tup.len() == 3 {
                if let (Ok(i), Ok(a), Ok(p)) = (
                    tup.get_item(0)?.extract::<String>(),
                    tup.get_item(1)?.extract::<String>(),
                    tup.get_item(2)?.extract::<String>(),
                ) {
                    let h = compute_tag_hash(&i, &a, &p);
                    self.interpreter_val = i;
                    self.abi_val = a;
                    self.platform_val = p;
                    self.hash_val = h;
                    return Ok(());
                }
            } else if tup.len() == 2 {
                if let Ok(slots) = tup.get_item(1)?.cast::<PyDict>() {
                    if let (Some(iv), Some(av), Some(pv)) = (
                        slots.get_item("_interpreter")?,
                        slots.get_item("_abi")?,
                        slots.get_item("_platform")?,
                    ) {
                        if let (Ok(i), Ok(a), Ok(p)) = (
                            iv.extract::<String>(),
                            av.extract::<String>(),
                            pv.extract::<String>(),
                        ) {
                            *self = Tag::from_parts_raw(&i, &a, &p);
                            return Ok(());
                        }
                    }
                }
            }
        }
        Err(PyTypeError::new_err(format!(
            "Cannot restore Tag from {state:?}"
        )))
    }
}

#[inline]
fn is_ascii_identifier(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() {
        return false;
    }
    let first = b[0];
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    b[1..]
        .iter()
        .all(|&c| c.is_ascii_alphanumeric() || c == b'_')
}

fn is_python_identifier(py: Python<'_>, s: &str) -> PyResult<bool> {
    if is_ascii(s.as_bytes()) {
        return Ok(is_ascii_identifier(s));
    }
    let py_s = PyString::new(py, s);
    py_s.call_method0("isidentifier")?.extract::<bool>()
}

#[pyfunction]
#[pyo3(signature = (tag, *, validate_order=false, limit=None))]
pub fn parse_tag<'py>(
    py: Python<'py>,
    tag: &Bound<'py, PyAny>,
    validate_order: bool,
    limit: Option<isize>,
) -> PyResult<Bound<'py, PyFrozenSet>> {
    if let Some(lim) = limit {
        if lim < 0 {
            return Err(PyValueError::new_err("limit must be non-negative"));
        }
    }
    let borrowed = extract_str(tag, "tag")?;
    let s = borrowed.as_str();
    parse_tag_str(py, s, s, validate_order, limit)
}

pub fn parse_tag_str<'py>(
    py: Python<'py>,
    s: &str,
    _repr_hint: &str,
    validate_order: bool,
    limit: Option<isize>,
) -> PyResult<Bound<'py, PyFrozenSet>> {
    if let Some(lim) = limit {
        if lim < 0 {
            return Err(PyValueError::new_err("limit must be non-negative"));
        }
    }
    let tag_repr = || format!("{s:?}");

    let components: Vec<&str> = s.split('-').collect();
    let mut component_parts: Vec<Vec<&str>> = Vec::with_capacity(components.len());
    for comp in &components {
        let parts: Vec<&str> = comp.split('.').collect();
        if parts.contains(&"") {
            return Err(invalid_tag_err(
                py,
                format!("Tag {} has an empty component: {comp:?}", tag_repr()),
            ));
        }
        if validate_order && !parts.windows(2).all(|w| w[0] <= w[1]) {
            return Err(unsorted_tags_err(
                py,
                format!("Tag component {comp:?} is not in sorted order per PEP 425"),
            ));
        }
        component_parts.push(parts);
    }

    let mut tag_count: usize = 1;
    for parts in &component_parts {
        tag_count = tag_count.saturating_mul(parts.len());
    }
    if let Some(lim) = limit {
        if tag_count > lim as usize {
            return Err(too_many_tags_err(
                py,
                format!(
                    "Compressed tag set would generate {tag_count} tags, exceeding limit {lim}"
                ),
            ));
        }
    }

    if component_parts.len() != 3 {
        return Err(invalid_tag_err(
            py,
            format!("Tag {} must have exactly three components", tag_repr()),
        ));
    }

    let interpreters = &component_parts[0];
    let abis = &component_parts[1];
    let platforms = &component_parts[2];

    for &interp in interpreters {
        if !is_python_identifier(py, interp)? {
            return Err(invalid_tag_err(
                py,
                format!("Tag {} has an invalid interpreter: {interp:?}", tag_repr()),
            ));
        }
    }

    let mut tags = Vec::with_capacity(tag_count);
    for &interp in interpreters {
        let il = lower_str(interp);
        for &abi in abis {
            let al = lower_str(abi);
            for &plat in platforms {
                let pl = lower_str(plat);
                let h = compute_tag_hash(&il, &al, &pl);
                let t = Tag {
                    interpreter_val: il.clone(),
                    abi_val: al.clone(),
                    platform_val: pl,
                    hash_val: h,
                };
                tags.push(Py::new(py, t)?.into_any());
            }
        }
    }
    PyFrozenSet::new(py, &tags)
}
