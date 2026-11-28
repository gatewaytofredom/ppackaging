use std::borrow::Cow;

use pyo3::exceptions::{PyTypeError, PyUnicodeDecodeError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyString};

/// Borrow `&str` zero-copy when `obj` is an ASCII/UTF-8 `PyString`, or decode
/// `bytes` / `bytearray` raising `UnicodeDecodeError` on invalid UTF-8 and
/// `TypeError` on any other type.
pub enum StrBorrow<'a> {
    Borrowed(&'a str),
    Owned(String),
}

impl<'a> StrBorrow<'a> {
    #[inline]
    pub fn as_str(&self) -> &str {
        match self {
            StrBorrow::Borrowed(s) => s,
            StrBorrow::Owned(s) => s.as_str(),
        }
    }

    #[inline]
    pub fn into_owned(self) -> String {
        match self {
            StrBorrow::Borrowed(s) => s.to_owned(),
            StrBorrow::Owned(s) => s,
        }
    }
}

#[inline]
fn utf8_decode_err(bytes: &[u8], err: std::str::Utf8Error) -> PyErr {
    let start = err.valid_up_to();
    let end = start + err.error_len().unwrap_or(1).min(bytes.len() - start);
    PyUnicodeDecodeError::new_err(("utf-8", bytes.to_vec(), start, end, "invalid utf-8"))
}

#[inline]
pub fn extract_str<'a>(obj: &'a Bound<'_, PyAny>, arg_name: &str) -> PyResult<StrBorrow<'a>> {
    if let Ok(s) = obj.cast::<PyString>() {
        return match s.to_cow()? {
            Cow::Borrowed(b) => Ok(StrBorrow::Borrowed(b)),
            Cow::Owned(o) => Ok(StrBorrow::Owned(o)),
        };
    }
    if let Ok(b) = obj.cast::<PyBytes>() {
        let slice = b.as_bytes();
        let s = std::str::from_utf8(slice).map_err(|e| utf8_decode_err(slice, e))?;
        return Ok(StrBorrow::Owned(s.to_owned()));
    }
    if let Ok(ba) = obj.cast::<PyByteArray>() {
        // SAFETY: We hold the GIL and validate/copy the slice before returning.
        let slice = unsafe { ba.as_bytes() };
        let s = std::str::from_utf8(slice).map_err(|e| utf8_decode_err(slice, e))?;
        return Ok(StrBorrow::Owned(s.to_owned()));
    }
    Err(PyTypeError::new_err(format!(
        "{arg_name} must be str, bytes, or bytearray, got {}",
        obj.get_type()
            .name()
            .map(|n| n.to_string())
            .unwrap_or_else(|_| "unknown".to_string())
    )))
}
