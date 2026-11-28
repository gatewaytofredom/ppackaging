//! Fast drop-in replacement for Python `packaging` (`cp39-abi3`, `gil_used = false`).

mod errors;
mod ffi;
mod markers;
mod requirements;
mod simd;
mod specifiers;
mod tags;
mod utils;
mod version;

use pyo3::prelude::*;

#[pymodule(gil_used = false)]
fn _ppackaging(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(errors::_register_errors, m)?)?;

    // version
    m.add_class::<version::_BaseVersion>()?;
    m.add_class::<version::Version>()?;
    m.add_function(wrap_pyfunction!(version::parse, m)?)?;
    m.add_function(wrap_pyfunction!(version::normalize_pre, m)?)?;
    m.add_function(wrap_pyfunction!(version::_cmpkey, m)?)?;

    // specifiers
    m.add_class::<specifiers::Specifier>()?;
    m.add_class::<specifiers::SpecifierSet>()?;

    // markers
    m.add_class::<markers::Marker>()?;

    // requirements
    m.add_class::<requirements::Requirement>()?;

    // tags
    m.add_class::<tags::Tag>()?;
    m.add_function(wrap_pyfunction!(tags::parse_tag, m)?)?;

    // utils
    m.add_function(wrap_pyfunction!(utils::canonicalize_name, m)?)?;
    m.add_function(wrap_pyfunction!(utils::is_normalized_name, m)?)?;
    m.add_function(wrap_pyfunction!(utils::canonicalize_version, m)?)?;
    m.add_function(wrap_pyfunction!(utils::parse_wheel_filename, m)?)?;
    m.add_function(wrap_pyfunction!(utils::parse_sdist_filename, m)?)?;

    Ok(())
}
