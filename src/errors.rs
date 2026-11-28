use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyTuple, PyType};

static INVALID_VERSION_CLS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static INVALID_SPECIFIER_CLS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static INVALID_REQUIREMENT_CLS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static INVALID_MARKER_CLS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static UNDEFINED_COMPARISON_CLS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static UNDEFINED_ENV_NAME_CLS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static INVALID_NAME_CLS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static INVALID_WHEEL_CLS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static INVALID_SDIST_CLS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static INVALID_TAG_CLS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static UNSORTED_TAGS_CLS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static TOO_MANY_TAGS_CLS: PyOnceLock<Py<PyType>> = PyOnceLock::new();

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn _register_errors(
    invalid_version: &Bound<'_, PyType>,
    invalid_specifier: &Bound<'_, PyType>,
    invalid_requirement: &Bound<'_, PyType>,
    invalid_marker: &Bound<'_, PyType>,
    undefined_comparison: &Bound<'_, PyType>,
    undefined_env_name: &Bound<'_, PyType>,
    invalid_name: &Bound<'_, PyType>,
    invalid_wheel: &Bound<'_, PyType>,
    invalid_sdist: &Bound<'_, PyType>,
    invalid_tag: &Bound<'_, PyType>,
    unsorted_tags: &Bound<'_, PyType>,
    too_many_tags: &Bound<'_, PyType>,
) -> PyResult<()> {
    let _ = INVALID_VERSION_CLS.set(invalid_version.py(), invalid_version.clone().unbind());
    let _ = INVALID_SPECIFIER_CLS.set(invalid_specifier.py(), invalid_specifier.clone().unbind());
    let _ = INVALID_REQUIREMENT_CLS.set(
        invalid_requirement.py(),
        invalid_requirement.clone().unbind(),
    );
    let _ = INVALID_MARKER_CLS.set(invalid_marker.py(), invalid_marker.clone().unbind());
    let _ = UNDEFINED_COMPARISON_CLS.set(
        undefined_comparison.py(),
        undefined_comparison.clone().unbind(),
    );
    let _ =
        UNDEFINED_ENV_NAME_CLS.set(undefined_env_name.py(), undefined_env_name.clone().unbind());
    let _ = INVALID_NAME_CLS.set(invalid_name.py(), invalid_name.clone().unbind());
    let _ = INVALID_WHEEL_CLS.set(invalid_wheel.py(), invalid_wheel.clone().unbind());
    let _ = INVALID_SDIST_CLS.set(invalid_sdist.py(), invalid_sdist.clone().unbind());
    let _ = INVALID_TAG_CLS.set(invalid_tag.py(), invalid_tag.clone().unbind());
    let _ = UNSORTED_TAGS_CLS.set(unsorted_tags.py(), unsorted_tags.clone().unbind());
    let _ = TOO_MANY_TAGS_CLS.set(too_many_tags.py(), too_many_tags.clone().unbind());
    Ok(())
}

fn make_simple_err(
    py: Python<'_>,
    cell: &PyOnceLock<Py<PyType>>,
    fallback_mod: &str,
    fallback_name: &str,
    msg: String,
    is_key_err: bool,
) -> PyErr {
    if let Some(cls) = cell.get(py) {
        if let Ok(err) = cls.bind(py).call1((msg.as_str(),)) {
            return PyErr::from_value(err);
        }
    }
    if let Ok(m) = py.import(fallback_mod) {
        if let Ok(cls) = m.getattr(fallback_name) {
            if let Ok(err) = cls.call1((msg.as_str(),)) {
                return PyErr::from_value(err);
            }
        }
    }
    if is_key_err {
        PyKeyError::new_err(msg)
    } else {
        PyValueError::new_err(msg)
    }
}

pub fn invalid_version_err(py: Python<'_>, msg: String) -> PyErr {
    make_simple_err(
        py,
        &INVALID_VERSION_CLS,
        "ppackaging.version",
        "InvalidVersion",
        msg,
        false,
    )
}

pub fn invalid_specifier_err(py: Python<'_>, msg: String) -> PyErr {
    make_simple_err(
        py,
        &INVALID_SPECIFIER_CLS,
        "ppackaging.specifiers",
        "InvalidSpecifier",
        msg,
        false,
    )
}

pub fn invalid_name_err(py: Python<'_>, msg: String) -> PyErr {
    make_simple_err(
        py,
        &INVALID_NAME_CLS,
        "ppackaging.utils",
        "InvalidName",
        msg,
        false,
    )
}

pub fn invalid_wheel_err(py: Python<'_>, msg: String) -> PyErr {
    make_simple_err(
        py,
        &INVALID_WHEEL_CLS,
        "ppackaging.utils",
        "InvalidWheelFilename",
        msg,
        false,
    )
}

pub fn invalid_sdist_err(py: Python<'_>, msg: String) -> PyErr {
    make_simple_err(
        py,
        &INVALID_SDIST_CLS,
        "ppackaging.utils",
        "InvalidSdistFilename",
        msg,
        false,
    )
}

pub fn invalid_tag_err(py: Python<'_>, msg: String) -> PyErr {
    make_simple_err(
        py,
        &INVALID_TAG_CLS,
        "ppackaging.tags",
        "InvalidTag",
        msg,
        false,
    )
}

pub fn unsorted_tags_err(py: Python<'_>, msg: String) -> PyErr {
    make_simple_err(
        py,
        &UNSORTED_TAGS_CLS,
        "ppackaging.tags",
        "UnsortedTagsError",
        msg,
        false,
    )
}

pub fn too_many_tags_err(py: Python<'_>, msg: String) -> PyErr {
    make_simple_err(
        py,
        &TOO_MANY_TAGS_CLS,
        "ppackaging.tags",
        "TooManyTagsError",
        msg,
        false,
    )
}

pub fn undefined_comparison_err(py: Python<'_>, msg: String) -> PyErr {
    make_simple_err(
        py,
        &UNDEFINED_COMPARISON_CLS,
        "ppackaging.markers",
        "UndefinedComparison",
        msg,
        false,
    )
}

pub fn undefined_env_name_err(py: Python<'_>, key: String) -> PyErr {
    make_simple_err(
        py,
        &UNDEFINED_ENV_NAME_CLS,
        "ppackaging.markers",
        "UndefinedEnvironmentName",
        key,
        true,
    )
}

pub fn format_syntax_error(message: &str, source: &str, span: (usize, usize)) -> String {
    let char_start = source[..span.0.min(source.len())].chars().count();
    let char_end = source[..span.1.min(source.len())].chars().count();
    let tildes = char_end.saturating_sub(char_start);
    format!(
        "{message}\n    {source}\n    {}{}^",
        " ".repeat(char_start),
        "~".repeat(tildes)
    )
}

fn make_syntax_err(
    py: Python<'_>,
    cell: &PyOnceLock<Py<PyType>>,
    fallback_mod: &str,
    fallback_name: &str,
    message: &str,
    source: &str,
    span: (usize, usize),
) -> PyErr {
    let full = format_syntax_error(message, source, span);
    let char_start = source[..span.0.min(source.len())].chars().count();
    let char_end = source[..span.1.min(source.len())].chars().count();
    let cls_opt = cell.get(py).map(|c| c.bind(py).clone()).or_else(|| {
        py.import(fallback_mod)
            .ok()
            .and_then(|m| m.getattr(fallback_name).ok())
            .and_then(|o| o.cast_into::<PyType>().ok())
    });
    if let Some(cls) = cls_opt {
        let kwargs = pyo3::types::PyDict::new(py);
        let _ = kwargs.set_item("message", message);
        let _ = kwargs.set_item("source", source);
        let _ = kwargs.set_item("span", (char_start, char_end));
        if let Ok(args) = PyTuple::new(py, [full.as_str()]) {
            if let Ok(err) = cls.call(args, Some(&kwargs)) {
                return PyErr::from_value(err);
            }
        }
    }
    PyValueError::new_err(full)
}

pub fn invalid_requirement_syntax_err(
    py: Python<'_>,
    message: &str,
    source: &str,
    span: (usize, usize),
) -> PyErr {
    make_syntax_err(
        py,
        &INVALID_REQUIREMENT_CLS,
        "ppackaging.requirements",
        "InvalidRequirement",
        message,
        source,
        span,
    )
}

pub fn invalid_requirement_msg_err(py: Python<'_>, msg: String) -> PyErr {
    make_simple_err(
        py,
        &INVALID_REQUIREMENT_CLS,
        "ppackaging.requirements",
        "InvalidRequirement",
        msg,
        false,
    )
}

pub fn invalid_marker_syntax_err(
    py: Python<'_>,
    message: &str,
    source: &str,
    span: (usize, usize),
) -> PyErr {
    make_syntax_err(
        py,
        &INVALID_MARKER_CLS,
        "ppackaging.markers",
        "InvalidMarker",
        message,
        source,
        span,
    )
}
