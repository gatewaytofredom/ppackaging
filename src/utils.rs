use pyo3::prelude::*;
use pyo3::types::{PyFrozenSet, PyString, PyTuple};

use crate::errors::{invalid_name_err, invalid_sdist_err, invalid_wheel_err};
use crate::ffi::extract_str;
use crate::simd::{
    canonicalize_ascii_name, is_ascii, is_normalized_name_bytes, is_valid_dist_name_bytes,
};
use crate::tags::parse_tag_str;
use crate::version::{parse_version_str, Version};

pub fn canonicalize_name_str(name: &str) -> String {
    let bytes = name.as_bytes();
    if is_ascii(bytes) {
        return canonicalize_ascii_name(bytes);
    }
    // Unicode fallback matching Python `name.lower().replace("_", "-").replace(".", "-")` + collapse `--`
    let lowered = name.to_lowercase();
    let mut out = String::with_capacity(lowered.len());
    let mut prev_dash = false;
    for ch in lowered.chars() {
        if ch == '-' || ch == '_' || ch == '.' {
            if !prev_dash {
                out.push('-');
                prev_dash = true;
            }
        } else {
            out.push(ch);
            prev_dash = false;
        }
    }
    out
}

#[pyfunction]
#[pyo3(signature = (name, *, validate=false))]
pub fn canonicalize_name(
    py: Python<'_>,
    name: &Bound<'_, PyAny>,
    validate: bool,
) -> PyResult<Py<PyAny>> {
    let borrowed = extract_str(name, "name")?;
    let s = borrowed.as_str();
    if validate && !is_valid_dist_name_bytes(s.as_bytes()) {
        let repr = name
            .repr()
            .map(|r| r.to_string())
            .unwrap_or_else(|_| format!("{s:?}"));
        return Err(invalid_name_err(py, format!("name is invalid: {repr}")));
    }
    if name.is_exact_instance_of::<PyString>() && is_normalized_name_bytes(s.as_bytes()) {
        return Ok(name.clone().unbind());
    }
    Ok(PyString::new(py, &canonicalize_name_str(s))
        .into_any()
        .unbind())
}

#[pyfunction]
pub fn is_normalized_name(name: &Bound<'_, PyAny>) -> PyResult<bool> {
    let borrowed = extract_str(name, "name")?;
    Ok(is_normalized_name_bytes(borrowed.as_str().as_bytes()))
}

#[pyfunction]
#[pyo3(signature = (version, *, strip_trailing_zero=true))]
pub fn canonicalize_version(
    version: &Bound<'_, PyAny>,
    strip_trailing_zero: bool,
) -> PyResult<String> {
    if let Ok(v) = version.cast::<Version>() {
        let p = &v.borrow().parsed;
        if strip_trailing_zero {
            return Ok(p.trim_release_keep_one().format_str());
        }
        return Ok(p.format_str());
    }
    let borrowed = extract_str(version, "version")?;
    let s = borrowed.as_str();
    if let Some(p) = parse_version_str(s) {
        if strip_trailing_zero {
            Ok(p.trim_release_keep_one().format_str())
        } else {
            Ok(p.format_str())
        }
    } else {
        Ok(s.to_owned())
    }
}

fn is_valid_wheel_name_part(py: Python<'_>, name_part: &str) -> PyResult<bool> {
    if name_part.is_empty() || name_part.contains("__") {
        return Ok(false);
    }
    let b = name_part.as_bytes();
    if is_ascii(b) {
        return Ok(b
            .iter()
            .all(|&c| c.is_ascii_alphanumeric() || c == b'_' || c == b'.'));
    }
    let s_py = PyString::new(py, name_part);
    // PEP 427 Unicode `\w._`: check char by char using str.isalnum() or '_' or '.'
    for ch in name_part.chars() {
        if ch == '_' || ch == '.' || ch.is_alphanumeric() {
            continue;
        }
        let ch_py = PyString::new(py, &ch.to_string());
        let is_alnum: bool = ch_py.call_method0("isalnum")?.extract()?;
        if !is_alnum {
            let _ = s_py;
            return Ok(false);
        }
    }
    Ok(true)
}

#[pyfunction]
#[pyo3(signature = (filename, *, validate_order=false))]
pub fn parse_wheel_filename<'py>(
    py: Python<'py>,
    filename: &Bound<'py, PyAny>,
    validate_order: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let borrowed = extract_str(filename, "filename")?;
    let s = borrowed.as_str();
    let repr_fn = || {
        filename
            .repr()
            .map(|r| r.to_string())
            .unwrap_or_else(|_| format!("{s:?}"))
    };

    let Some(stem) = s.strip_suffix(".whl") else {
        return Err(invalid_wheel_err(
            py,
            format!(
                "Invalid wheel filename (extension must be '.whl'): {}",
                repr_fn()
            ),
        ));
    };

    let dashes = stem.bytes().filter(|&b| b == b'-').count();
    if dashes != 4 && dashes != 5 {
        return Err(invalid_wheel_err(
            py,
            format!("Invalid wheel filename (wrong number of parts): {stem:?}"),
        ));
    }

    // filename.split("-", dashes - 2) -> splits into `dashes - 1` parts!
    // dashes == 4 -> splitn(3, '-') -> [name, version, tag_str]
    // dashes == 5 -> splitn(4, '-') -> [name, version, build, tag_str]
    let parts: Vec<&str> = stem.splitn(dashes - 1, '-').collect();
    let name_part = parts[0];
    if !is_valid_wheel_name_part(py, name_part)? {
        return Err(invalid_wheel_err(
            py,
            format!("Invalid project name: {stem:?}"),
        ));
    }
    let name = canonicalize_name_str(name_part);

    let Some(parsed_ver) = parse_version_str(parts[1]) else {
        return Err(invalid_wheel_err(
            py,
            format!("Invalid wheel filename (invalid version): {stem:?}"),
        ));
    };
    let ver_py = Py::new(py, Version::from_parsed(parsed_ver))?.into_any();

    let build_py: Py<PyAny> = if dashes == 5 {
        let build_part = parts[2];
        let b_bytes = build_part.as_bytes();
        let digit_end = b_bytes
            .iter()
            .position(|&c| !c.is_ascii_digit())
            .unwrap_or(b_bytes.len());
        if digit_end == 0 {
            return Err(invalid_wheel_err(
                py,
                format!("Invalid build number: {build_part} in {stem:?}"),
            ));
        }
        let num_str = &build_part[..digit_end];
        let rest_str = &build_part[digit_end..];
        if rest_str.contains('\n') || rest_str.contains('\r') {
            return Err(invalid_wheel_err(
                py,
                format!("Invalid build number: {build_part} in {stem:?}"),
            ));
        }
        let num_py: Py<PyAny> = if let Ok(v) = num_str.parse::<u64>() {
            v.into_pyobject(py)?.into_any().unbind()
        } else {
            let int_fn = py.import("builtins")?.getattr("int")?;
            int_fn.call1((num_str,))?.unbind()
        };
        PyTuple::new(
            py,
            [num_py, rest_str.into_pyobject(py)?.into_any().unbind()],
        )?
        .into_any()
        .unbind()
    } else {
        PyTuple::empty(py).into_any().unbind()
    };

    let tag_str = parts[parts.len() - 1];
    let tags: Bound<'py, PyFrozenSet> = match parse_tag_str(
        py,
        tag_str,
        tag_str,
        validate_order,
        None,
    ) {
        Ok(t) => t,
        Err(e) => {
            let err_str = e.to_string();
            if err_str.contains("sorted order") {
                return Err(invalid_wheel_err(
                    py,
                    format!(
                        "Invalid wheel filename (compressed tag set components must be in sorted order per PEP 425): {stem:?}"
                    ),
                ));
            }
            return Err(invalid_wheel_err(
                py,
                format!("Invalid wheel filename (invalid tag component): {stem:?}"),
            ));
        }
    };

    PyTuple::new(
        py,
        [
            name.into_pyobject(py)?.into_any().unbind(),
            ver_py,
            build_py,
            tags.into_any().unbind(),
        ],
    )
}

#[pyfunction]
pub fn parse_sdist_filename<'py>(
    py: Python<'py>,
    filename: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let borrowed = extract_str(filename, "filename")?;
    let s = borrowed.as_str();
    let repr_fn = || {
        filename
            .repr()
            .map(|r| r.to_string())
            .unwrap_or_else(|_| format!("{s:?}"))
    };

    let file_stem = if let Some(st) = s.strip_suffix(".tar.gz") {
        st
    } else if let Some(st) = s.strip_suffix(".zip") {
        st
    } else {
        return Err(invalid_sdist_err(
            py,
            format!(
                "Invalid sdist filename (extension must be '.tar.gz' or '.zip'): {}",
                repr_fn()
            ),
        ));
    };

    let Some((name_part, version_part)) = file_stem.rsplit_once('-') else {
        return Err(invalid_sdist_err(
            py,
            format!("Invalid sdist filename: {}", repr_fn()),
        ));
    };

    if name_part.is_empty() {
        return Err(invalid_sdist_err(
            py,
            format!("Invalid sdist filename (empty project name): {}", repr_fn()),
        ));
    }

    let name = canonicalize_name_str(name_part);
    let Some(parsed_ver) = parse_version_str(version_part) else {
        return Err(invalid_sdist_err(
            py,
            format!("Invalid sdist filename (invalid version): {}", repr_fn()),
        ));
    };
    let ver_py = Py::new(py, Version::from_parsed(parsed_ver))?.into_any();
    PyTuple::new(py, [name.into_pyobject(py)?.into_any().unbind(), ver_py])
}
