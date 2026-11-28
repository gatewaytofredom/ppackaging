//! Runtime-dispatched SIMD primitives (AVX2 / SSE2 / ARM64 NEON / scalar fallback)
//! for ASCII scanning, validation, normalization, and digit scanning.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Return true if all bytes are ASCII (`< 0x80`).
#[inline]
pub fn is_ascii(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was checked via is_x86_feature_detected!("avx2").
            return unsafe { is_ascii_avx2(bytes) };
        }
        if bytes.len() >= 16 {
            // SAFETY: SSE2 is guaranteed on x86_64.
            return unsafe { is_ascii_sse2(bytes) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bytes.len() >= 16 {
            // SAFETY: NEON is guaranteed on aarch64.
            return unsafe { is_ascii_neon(bytes) };
        }
    }
    is_ascii_scalar(bytes)
}

#[inline]
pub fn is_ascii_scalar(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b < 0x80)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn is_ascii_avx2(bytes: &[u8]) -> bool {
    let mut i = 0;
    let len = bytes.len();
    while i + 32 <= len {
        // SAFETY: i + 32 <= len ensures 32 valid bytes at bytes.as_ptr().add(i).
        let chunk = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(i) as *const __m256i) };
        if _mm256_movemask_epi8(chunk) != 0 {
            return false;
        }
        i += 32;
    }
    is_ascii_scalar(&bytes[i..])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn is_ascii_sse2(bytes: &[u8]) -> bool {
    let mut i = 0;
    let len = bytes.len();
    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes at bytes.as_ptr().add(i).
        let chunk = unsafe { _mm_loadu_si128(bytes.as_ptr().add(i) as *const __m128i) };
        if _mm_movemask_epi8(chunk) != 0 {
            return false;
        }
        i += 16;
    }
    is_ascii_scalar(&bytes[i..])
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn is_ascii_neon(bytes: &[u8]) -> bool {
    let mut i = 0;
    let len = bytes.len();
    let high = vdupq_n_u8(0x80);
    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes at bytes.as_ptr().add(i).
        let chunk = unsafe { vld1q_u8(bytes.as_ptr().add(i)) };
        let masked = vandq_u8(chunk, high);
        if vmaxvq_u8(masked) != 0 {
            return false;
        }
        i += 16;
    }
    is_ascii_scalar(&bytes[i..])
}

/// Return true if non-empty and every byte is `'0'..='9'` or `'.'`.
#[inline]
pub fn is_simple_version_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was checked via is_x86_feature_detected!("avx2").
            return unsafe { is_simple_version_avx2(bytes) };
        }
        if bytes.len() >= 16 {
            // SAFETY: SSE2 is guaranteed on x86_64.
            return unsafe { is_simple_version_sse2(bytes) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bytes.len() >= 16 {
            // SAFETY: NEON is guaranteed on aarch64.
            return unsafe { is_simple_version_neon(bytes) };
        }
    }
    is_simple_version_scalar(bytes)
}

#[inline]
pub fn is_simple_version_scalar(bytes: &[u8]) -> bool {
    !bytes.is_empty() && bytes.iter().all(|&b| b.is_ascii_digit() || b == b'.')
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn is_simple_version_avx2(bytes: &[u8]) -> bool {
    let mut i = 0;
    let len = bytes.len();
    let lo_digit = _mm256_set1_epi8((b'0' as i8).wrapping_sub(1));
    let hi_digit = _mm256_set1_epi8((b'9' as i8).wrapping_add(1));
    let dot = _mm256_set1_epi8(b'.' as i8);
    while i + 32 <= len {
        // SAFETY: i + 32 <= len ensures 32 valid bytes.
        let chunk = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(i) as *const __m256i) };
        let gt_lo = _mm256_cmpgt_epi8(chunk, lo_digit);
        let lt_hi = _mm256_cmpgt_epi8(hi_digit, chunk);
        let is_digit = _mm256_and_si256(gt_lo, lt_hi);
        let is_dot = _mm256_cmpeq_epi8(chunk, dot);
        let valid = _mm256_or_si256(is_digit, is_dot);
        if _mm256_movemask_epi8(valid) != -1 {
            return false;
        }
        i += 32;
    }
    i == len || is_simple_version_scalar(&bytes[i..])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn is_simple_version_sse2(bytes: &[u8]) -> bool {
    let mut i = 0;
    let len = bytes.len();
    let lo_digit = _mm_set1_epi8((b'0' as i8).wrapping_sub(1));
    let hi_digit = _mm_set1_epi8((b'9' as i8).wrapping_add(1));
    let dot = _mm_set1_epi8(b'.' as i8);
    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes.
        let chunk = unsafe { _mm_loadu_si128(bytes.as_ptr().add(i) as *const __m128i) };
        let gt_lo = _mm_cmpgt_epi8(chunk, lo_digit);
        let lt_hi = _mm_cmpgt_epi8(hi_digit, chunk);
        let is_digit = _mm_and_si128(gt_lo, lt_hi);
        let is_dot = _mm_cmpeq_epi8(chunk, dot);
        let valid = _mm_or_si128(is_digit, is_dot);
        if _mm_movemask_epi8(valid) != 0xFFFF {
            return false;
        }
        i += 16;
    }
    i == len || is_simple_version_scalar(&bytes[i..])
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn is_simple_version_neon(bytes: &[u8]) -> bool {
    let mut i = 0;
    let len = bytes.len();
    let v_zero = vdupq_n_u8(b'0');
    let v_nine = vdupq_n_u8(b'9');
    let v_dot = vdupq_n_u8(b'.');
    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes.
        let chunk = unsafe { vld1q_u8(bytes.as_ptr().add(i)) };
        let is_digit = vandq_u8(vcgeq_u8(chunk, v_zero), vcleq_u8(chunk, v_nine));
        let is_dot = vceqq_u8(chunk, v_dot);
        let valid = vorrq_u8(is_digit, is_dot);
        if vminvq_u8(valid) == 0 {
            return false;
        }
        i += 16;
    }
    i == len || is_simple_version_scalar(&bytes[i..])
}

/// Return true if `bytes` matches `[a-z0-9]+(?:-[a-z0-9]+)*` (normalized package name).
#[inline]
pub fn is_normalized_name_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let first = bytes[0];
    let last = bytes[bytes.len() - 1];
    if !(first.is_ascii_lowercase() || first.is_ascii_digit())
        || !(last.is_ascii_lowercase() || last.is_ascii_digit())
    {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was checked via is_x86_feature_detected!("avx2").
            return unsafe { is_normalized_name_avx2(bytes) };
        }
        if bytes.len() >= 16 {
            // SAFETY: SSE2 is guaranteed on x86_64.
            return unsafe { is_normalized_name_sse2(bytes) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bytes.len() >= 16 {
            // SAFETY: NEON is guaranteed on aarch64.
            return unsafe { is_normalized_name_neon(bytes) };
        }
    }
    is_normalized_name_scalar(bytes)
}

#[inline]
pub fn is_normalized_name_scalar(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    is_normalized_name_tail(bytes, true)
}

#[inline]
fn is_normalized_name_tail(bytes: &[u8], initial_prev_hyphen: bool) -> bool {
    let mut prev_hyphen = initial_prev_hyphen;
    for &b in bytes {
        if b.is_ascii_lowercase() || b.is_ascii_digit() {
            prev_hyphen = false;
        } else if b == b'-' && !prev_hyphen {
            prev_hyphen = true;
        } else {
            return false;
        }
    }
    !prev_hyphen
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn is_normalized_name_avx2(bytes: &[u8]) -> bool {
    let mut i = 0;
    let len = bytes.len();
    let lo_d = _mm256_set1_epi8((b'0' as i8).wrapping_sub(1));
    let hi_d = _mm256_set1_epi8((b'9' as i8).wrapping_add(1));
    let lo_a = _mm256_set1_epi8((b'a' as i8).wrapping_sub(1));
    let hi_a = _mm256_set1_epi8((b'z' as i8).wrapping_add(1));
    let dash = _mm256_set1_epi8(b'-' as i8);
    let mut prev_tail_dash = false;
    while i + 32 <= len {
        // SAFETY: i + 32 <= len ensures 32 valid bytes.
        let chunk = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(i) as *const __m256i) };
        let is_d = _mm256_and_si256(
            _mm256_cmpgt_epi8(chunk, lo_d),
            _mm256_cmpgt_epi8(hi_d, chunk),
        );
        let is_a = _mm256_and_si256(
            _mm256_cmpgt_epi8(chunk, lo_a),
            _mm256_cmpgt_epi8(hi_a, chunk),
        );
        let is_dash = _mm256_cmpeq_epi8(chunk, dash);
        let valid = _mm256_or_si256(_mm256_or_si256(is_d, is_a), is_dash);
        if _mm256_movemask_epi8(valid) != -1 {
            return false;
        }
        let dash_mask = _mm256_movemask_epi8(is_dash) as u32;
        if (dash_mask & (dash_mask << 1)) != 0 {
            return false;
        }
        if prev_tail_dash && (dash_mask & 1) != 0 {
            return false;
        }
        prev_tail_dash = (dash_mask >> 31) != 0;
        i += 32;
    }
    if i == len {
        return !prev_tail_dash;
    }
    is_normalized_name_tail(&bytes[i..], prev_tail_dash)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn is_normalized_name_sse2(bytes: &[u8]) -> bool {
    let mut i = 0;
    let len = bytes.len();
    let lo_d = _mm_set1_epi8((b'0' as i8).wrapping_sub(1));
    let hi_d = _mm_set1_epi8((b'9' as i8).wrapping_add(1));
    let lo_a = _mm_set1_epi8((b'a' as i8).wrapping_sub(1));
    let hi_a = _mm_set1_epi8((b'z' as i8).wrapping_add(1));
    let dash = _mm_set1_epi8(b'-' as i8);
    let mut prev_tail_dash = false;
    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes.
        let chunk = unsafe { _mm_loadu_si128(bytes.as_ptr().add(i) as *const __m128i) };
        let is_d = _mm_and_si128(_mm_cmpgt_epi8(chunk, lo_d), _mm_cmpgt_epi8(hi_d, chunk));
        let is_a = _mm_and_si128(_mm_cmpgt_epi8(chunk, lo_a), _mm_cmpgt_epi8(hi_a, chunk));
        let is_dash = _mm_cmpeq_epi8(chunk, dash);
        let valid = _mm_or_si128(_mm_or_si128(is_d, is_a), is_dash);
        if _mm_movemask_epi8(valid) != 0xFFFF {
            return false;
        }
        let dash_mask = _mm_movemask_epi8(is_dash) as u16;
        if (dash_mask & (dash_mask << 1)) != 0 {
            return false;
        }
        if prev_tail_dash && (dash_mask & 1) != 0 {
            return false;
        }
        prev_tail_dash = (dash_mask >> 15) != 0;
        i += 16;
    }
    if i == len {
        return !prev_tail_dash;
    }
    is_normalized_name_tail(&bytes[i..], prev_tail_dash)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn is_normalized_name_neon(bytes: &[u8]) -> bool {
    let mut i = 0;
    let len = bytes.len();
    let v_0 = vdupq_n_u8(b'0');
    let v_9 = vdupq_n_u8(b'9');
    let v_a = vdupq_n_u8(b'a');
    let v_z = vdupq_n_u8(b'z');
    let v_dash = vdupq_n_u8(b'-');
    let mut prev_tail_dash = false;
    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes.
        let chunk = unsafe { vld1q_u8(bytes.as_ptr().add(i)) };
        let is_d = vandq_u8(vcgeq_u8(chunk, v_0), vcleq_u8(chunk, v_9));
        let is_a = vandq_u8(vcgeq_u8(chunk, v_a), vcleq_u8(chunk, v_z));
        let is_dash = vceqq_u8(chunk, v_dash);
        let valid = vorrq_u8(vorrq_u8(is_d, is_a), is_dash);
        if vminvq_u8(valid) == 0 {
            return false;
        }
        // Check adjacent dashes if any dash is present in this chunk.
        if vmaxvq_u8(is_dash) != 0 {
            let start = if prev_tail_dash { i - 1 } else { i };
            let end = i + 16;
            for j in start..end - 1 {
                if bytes[j] == b'-' && bytes[j + 1] == b'-' {
                    return false;
                }
            }
            prev_tail_dash = bytes[end - 1] == b'-';
        } else {
            prev_tail_dash = false;
        }
        i += 16;
    }
    if i == len {
        return !prev_tail_dash;
    }
    is_normalized_name_tail(&bytes[i..], prev_tail_dash)
}

/// Validate PEP 508 distribution name: `[A-Za-z0-9]|[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]`.
#[inline]
pub fn is_valid_dist_name_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let first = bytes[0];
    let last = bytes[bytes.len() - 1];
    if !first.is_ascii_alphanumeric() || !last.is_ascii_alphanumeric() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was checked via is_x86_feature_detected!("avx2").
            return unsafe { is_valid_dist_name_avx2(bytes) };
        }
        if bytes.len() >= 16 {
            // SAFETY: SSE2 is guaranteed on x86_64.
            return unsafe { is_valid_dist_name_sse2(bytes) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bytes.len() >= 16 {
            // SAFETY: NEON is guaranteed on aarch64.
            return unsafe { is_valid_dist_name_neon(bytes) };
        }
    }
    is_valid_dist_name_scalar(bytes)
}

#[inline]
pub fn is_valid_dist_name_scalar(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let first = bytes[0];
    let last = bytes[bytes.len() - 1];
    if !first.is_ascii_alphanumeric() || !last.is_ascii_alphanumeric() {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn is_valid_dist_name_avx2(bytes: &[u8]) -> bool {
    let mut i = 0;
    let len = bytes.len();
    let lo_d = _mm256_set1_epi8((b'0' as i8).wrapping_sub(1));
    let hi_d = _mm256_set1_epi8((b'9' as i8).wrapping_add(1));
    let lo_a = _mm256_set1_epi8((b'a' as i8).wrapping_sub(1));
    let hi_a = _mm256_set1_epi8((b'z' as i8).wrapping_add(1));
    let lo_au = _mm256_set1_epi8((b'A' as i8).wrapping_sub(1));
    let hi_au = _mm256_set1_epi8((b'Z' as i8).wrapping_add(1));
    let dot = _mm256_set1_epi8(b'.' as i8);
    let under = _mm256_set1_epi8(b'_' as i8);
    let dash = _mm256_set1_epi8(b'-' as i8);
    while i + 32 <= len {
        // SAFETY: i + 32 <= len ensures 32 valid bytes.
        let chunk = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(i) as *const __m256i) };
        let is_d = _mm256_and_si256(
            _mm256_cmpgt_epi8(chunk, lo_d),
            _mm256_cmpgt_epi8(hi_d, chunk),
        );
        let is_a = _mm256_and_si256(
            _mm256_cmpgt_epi8(chunk, lo_a),
            _mm256_cmpgt_epi8(hi_a, chunk),
        );
        let is_au = _mm256_and_si256(
            _mm256_cmpgt_epi8(chunk, lo_au),
            _mm256_cmpgt_epi8(hi_au, chunk),
        );
        let is_sep = _mm256_or_si256(
            _mm256_cmpeq_epi8(chunk, dot),
            _mm256_or_si256(
                _mm256_cmpeq_epi8(chunk, under),
                _mm256_cmpeq_epi8(chunk, dash),
            ),
        );
        let valid = _mm256_or_si256(_mm256_or_si256(is_d, is_a), _mm256_or_si256(is_au, is_sep));
        if _mm256_movemask_epi8(valid) != -1 {
            return false;
        }
        i += 32;
    }
    bytes[i..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn is_valid_dist_name_sse2(bytes: &[u8]) -> bool {
    let mut i = 0;
    let len = bytes.len();
    let lo_d = _mm_set1_epi8((b'0' as i8).wrapping_sub(1));
    let hi_d = _mm_set1_epi8((b'9' as i8).wrapping_add(1));
    let lo_a = _mm_set1_epi8((b'a' as i8).wrapping_sub(1));
    let hi_a = _mm_set1_epi8((b'z' as i8).wrapping_add(1));
    let lo_au = _mm_set1_epi8((b'A' as i8).wrapping_sub(1));
    let hi_au = _mm_set1_epi8((b'Z' as i8).wrapping_add(1));
    let dot = _mm_set1_epi8(b'.' as i8);
    let under = _mm_set1_epi8(b'_' as i8);
    let dash = _mm_set1_epi8(b'-' as i8);
    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes.
        let chunk = unsafe { _mm_loadu_si128(bytes.as_ptr().add(i) as *const __m128i) };
        let is_d = _mm_and_si128(_mm_cmpgt_epi8(chunk, lo_d), _mm_cmpgt_epi8(hi_d, chunk));
        let is_a = _mm_and_si128(_mm_cmpgt_epi8(chunk, lo_a), _mm_cmpgt_epi8(hi_a, chunk));
        let is_au = _mm_and_si128(_mm_cmpgt_epi8(chunk, lo_au), _mm_cmpgt_epi8(hi_au, chunk));
        let is_sep = _mm_or_si128(
            _mm_cmpeq_epi8(chunk, dot),
            _mm_or_si128(_mm_cmpeq_epi8(chunk, under), _mm_cmpeq_epi8(chunk, dash)),
        );
        let valid = _mm_or_si128(_mm_or_si128(is_d, is_a), _mm_or_si128(is_au, is_sep));
        if _mm_movemask_epi8(valid) != 0xFFFF {
            return false;
        }
        i += 16;
    }
    bytes[i..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn is_valid_dist_name_neon(bytes: &[u8]) -> bool {
    let mut i = 0;
    let len = bytes.len();
    let v_0 = vdupq_n_u8(b'0');
    let v_9 = vdupq_n_u8(b'9');
    let v_a = vdupq_n_u8(b'a');
    let v_z = vdupq_n_u8(b'z');
    let v_au = vdupq_n_u8(b'A');
    let v_zu = vdupq_n_u8(b'Z');
    let v_dot = vdupq_n_u8(b'.');
    let v_under = vdupq_n_u8(b'_');
    let v_dash = vdupq_n_u8(b'-');
    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes.
        let chunk = unsafe { vld1q_u8(bytes.as_ptr().add(i)) };
        let is_d = vandq_u8(vcgeq_u8(chunk, v_0), vcleq_u8(chunk, v_9));
        let is_a = vandq_u8(vcgeq_u8(chunk, v_a), vcleq_u8(chunk, v_z));
        let is_au = vandq_u8(vcgeq_u8(chunk, v_au), vcleq_u8(chunk, v_zu));
        let is_sep = vorrq_u8(
            vceqq_u8(chunk, v_dot),
            vorrq_u8(vceqq_u8(chunk, v_under), vceqq_u8(chunk, v_dash)),
        );
        let valid = vorrq_u8(vorrq_u8(is_d, is_a), vorrq_u8(is_au, is_sep));
        if vminvq_u8(valid) == 0 {
            return false;
        }
        i += 16;
    }
    bytes[i..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
}

/// Canonicalize an ASCII distribution name: lowercase and collapse runs of `[-_.]+` into `-`.
/// Caller must ensure `bytes` is valid ASCII (`< 0x80`).
#[inline]
pub fn canonicalize_ascii_name(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was checked via is_x86_feature_detected!("avx2").
            return unsafe { canonicalize_ascii_name_avx2(bytes) };
        }
        if bytes.len() >= 16 {
            // SAFETY: SSE2 is guaranteed on x86_64.
            return unsafe { canonicalize_ascii_name_sse2(bytes) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bytes.len() >= 16 {
            // SAFETY: NEON is guaranteed on aarch64.
            return unsafe { canonicalize_ascii_name_neon(bytes) };
        }
    }
    canonicalize_ascii_name_scalar(bytes)
}

#[inline]
pub fn canonicalize_ascii_name_scalar(bytes: &[u8]) -> String {
    let mut out = Vec::with_capacity(bytes.len());
    let mut prev_dash = false;
    for &b in bytes {
        if b == b'-' || b == b'_' || b == b'.' {
            if !prev_dash {
                out.push(b'-');
                prev_dash = true;
            }
        } else {
            out.push(b.to_ascii_lowercase());
            prev_dash = false;
        }
    }
    // SAFETY: input is ASCII and every emitted byte is ASCII (< 0x80).
    unsafe { String::from_utf8_unchecked(out) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn canonicalize_ascii_name_avx2(bytes: &[u8]) -> String {
    let mut out = vec![0u8; bytes.len()];
    let mut i = 0;
    let len = bytes.len();
    let lo_au = _mm256_set1_epi8((b'A' as i8).wrapping_sub(1));
    let hi_au = _mm256_set1_epi8((b'Z' as i8).wrapping_add(1));
    let case_bit = _mm256_set1_epi8(0x20);
    let dot = _mm256_set1_epi8(b'.' as i8);
    let under = _mm256_set1_epi8(b'_' as i8);
    let dash = _mm256_set1_epi8(b'-' as i8);
    let mut has_dup_dash = false;
    let mut prev_tail_dash = false;

    while i + 32 <= len {
        // SAFETY: i + 32 <= len ensures 32 valid bytes for load and store.
        let chunk = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(i) as *const __m256i) };
        let is_upper = _mm256_and_si256(
            _mm256_cmpgt_epi8(chunk, lo_au),
            _mm256_cmpgt_epi8(hi_au, chunk),
        );
        let lowered = _mm256_or_si256(chunk, _mm256_and_si256(is_upper, case_bit));
        let is_sep = _mm256_or_si256(
            _mm256_cmpeq_epi8(chunk, dot),
            _mm256_cmpeq_epi8(chunk, under),
        );
        let normalized = _mm256_blendv_epi8(lowered, dash, is_sep);
        // SAFETY: i + 32 <= out.len().
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, normalized) };
        let is_any_dash = _mm256_or_si256(is_sep, _mm256_cmpeq_epi8(chunk, dash));
        let mask = _mm256_movemask_epi8(is_any_dash) as u32;
        if (mask & (mask << 1)) != 0 || (prev_tail_dash && (mask & 1) != 0) {
            has_dup_dash = true;
        }
        prev_tail_dash = (mask >> 31) != 0;
        i += 32;
    }
    while i < len {
        let b = bytes[i];
        let nb = if b == b'.' || b == b'_' || b == b'-' {
            if prev_tail_dash {
                has_dup_dash = true;
            }
            prev_tail_dash = true;
            b'-'
        } else {
            prev_tail_dash = false;
            b.to_ascii_lowercase()
        };
        out[i] = nb;
        i += 1;
    }
    if has_dup_dash {
        let mut write = 0;
        let mut prev = false;
        for read in 0..len {
            let b = out[read];
            if b == b'-' {
                if !prev {
                    out[write] = b'-';
                    write += 1;
                    prev = true;
                }
            } else {
                out[write] = b;
                write += 1;
                prev = false;
            }
        }
        out.truncate(write);
    }
    // SAFETY: input was ASCII and output contains only ASCII bytes.
    unsafe { String::from_utf8_unchecked(out) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn canonicalize_ascii_name_sse2(bytes: &[u8]) -> String {
    let mut out = vec![0u8; bytes.len()];
    let mut i = 0;
    let len = bytes.len();
    let lo_au = _mm_set1_epi8((b'A' as i8).wrapping_sub(1));
    let hi_au = _mm_set1_epi8((b'Z' as i8).wrapping_add(1));
    let case_bit = _mm_set1_epi8(0x20);
    let dot = _mm_set1_epi8(b'.' as i8);
    let under = _mm_set1_epi8(b'_' as i8);
    let dash = _mm_set1_epi8(b'-' as i8);
    let mut has_dup_dash = false;
    let mut prev_tail_dash = false;

    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes for load and store.
        let chunk = unsafe { _mm_loadu_si128(bytes.as_ptr().add(i) as *const __m128i) };
        let is_upper = _mm_and_si128(_mm_cmpgt_epi8(chunk, lo_au), _mm_cmpgt_epi8(hi_au, chunk));
        let lowered = _mm_or_si128(chunk, _mm_and_si128(is_upper, case_bit));
        let is_sep = _mm_or_si128(_mm_cmpeq_epi8(chunk, dot), _mm_cmpeq_epi8(chunk, under));
        let normalized = _mm_or_si128(
            _mm_and_si128(is_sep, dash),
            _mm_andnot_si128(is_sep, lowered),
        );
        // SAFETY: i + 16 <= out.len().
        unsafe { _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, normalized) };
        let is_any_dash = _mm_or_si128(is_sep, _mm_cmpeq_epi8(chunk, dash));
        let mask = _mm_movemask_epi8(is_any_dash) as u16;
        if (mask & (mask << 1)) != 0 || (prev_tail_dash && (mask & 1) != 0) {
            has_dup_dash = true;
        }
        prev_tail_dash = (mask >> 15) != 0;
        i += 16;
    }
    while i < len {
        let b = bytes[i];
        let nb = if b == b'.' || b == b'_' || b == b'-' {
            if prev_tail_dash {
                has_dup_dash = true;
            }
            prev_tail_dash = true;
            b'-'
        } else {
            prev_tail_dash = false;
            b.to_ascii_lowercase()
        };
        out[i] = nb;
        i += 1;
    }
    if has_dup_dash {
        let mut write = 0;
        let mut prev = false;
        for read in 0..len {
            let b = out[read];
            if b == b'-' {
                if !prev {
                    out[write] = b'-';
                    write += 1;
                    prev = true;
                }
            } else {
                out[write] = b;
                write += 1;
                prev = false;
            }
        }
        out.truncate(write);
    }
    // SAFETY: input was ASCII and output contains only ASCII bytes.
    unsafe { String::from_utf8_unchecked(out) }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn canonicalize_ascii_name_neon(bytes: &[u8]) -> String {
    let mut out = vec![0u8; bytes.len()];
    let mut i = 0;
    let len = bytes.len();
    let v_au = vdupq_n_u8(b'A');
    let v_zu = vdupq_n_u8(b'Z');
    let v_case = vdupq_n_u8(0x20);
    let v_dot = vdupq_n_u8(b'.');
    let v_under = vdupq_n_u8(b'_');
    let v_dash = vdupq_n_u8(b'-');
    let mut has_dup_dash = false;
    let mut prev_tail_dash = false;

    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes for load and store.
        let chunk = unsafe { vld1q_u8(bytes.as_ptr().add(i)) };
        let is_upper = vandq_u8(vcgeq_u8(chunk, v_au), vcleq_u8(chunk, v_zu));
        let lowered = vorrq_u8(chunk, vandq_u8(is_upper, v_case));
        let is_sep = vorrq_u8(vceqq_u8(chunk, v_dot), vceqq_u8(chunk, v_under));
        let normalized = vbslq_u8(is_sep, v_dash, lowered);
        // SAFETY: i + 16 <= out.len().
        unsafe { vst1q_u8(out.as_mut_ptr().add(i), normalized) };
        let is_any_dash = vceqq_u8(normalized, v_dash);
        if vmaxvq_u8(is_any_dash) != 0 {
            if prev_tail_dash && out[i] == b'-' {
                has_dup_dash = true;
            }
            for j in i..i + 15 {
                if out[j] == b'-' && out[j + 1] == b'-' {
                    has_dup_dash = true;
                    break;
                }
            }
            prev_tail_dash = out[i + 15] == b'-';
        } else {
            prev_tail_dash = false;
        }
        i += 16;
    }
    while i < len {
        let b = bytes[i];
        let nb = if b == b'.' || b == b'_' || b == b'-' {
            if prev_tail_dash {
                has_dup_dash = true;
            }
            prev_tail_dash = true;
            b'-'
        } else {
            prev_tail_dash = false;
            b.to_ascii_lowercase()
        };
        out[i] = nb;
        i += 1;
    }
    if has_dup_dash {
        let mut write = 0;
        let mut prev = false;
        for read in 0..len {
            let b = out[read];
            if b == b'-' {
                if !prev {
                    out[write] = b'-';
                    write += 1;
                    prev = true;
                }
            } else {
                out[write] = b;
                write += 1;
                prev = false;
            }
        }
        out.truncate(write);
    }
    // SAFETY: input was ASCII and output contains only ASCII bytes.
    unsafe { String::from_utf8_unchecked(out) }
}

/// Fast SIMD lowercase for ASCII strings (returns `None` if non-ASCII byte encountered).
#[inline]
pub fn ascii_lowercase_if_ascii(bytes: &[u8]) -> Option<String> {
    if !is_ascii(bytes) {
        return None;
    }
    Some(ascii_lowercase_unchecked(bytes))
}

#[inline]
pub fn ascii_lowercase_unchecked(bytes: &[u8]) -> String {
    let mut out = vec![0u8; bytes.len()];
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was checked via is_x86_feature_detected!("avx2").
            unsafe { ascii_lowercase_avx2(bytes, &mut out) };
            // SAFETY: input is ASCII so output is ASCII.
            return unsafe { String::from_utf8_unchecked(out) };
        }
        if bytes.len() >= 16 {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe { ascii_lowercase_sse2(bytes, &mut out) };
            // SAFETY: input is ASCII so output is ASCII.
            return unsafe { String::from_utf8_unchecked(out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bytes.len() >= 16 {
            // SAFETY: NEON is guaranteed on aarch64.
            unsafe { ascii_lowercase_neon(bytes, &mut out) };
            // SAFETY: input is ASCII so output is ASCII.
            return unsafe { String::from_utf8_unchecked(out) };
        }
    }
    ascii_lowercase_scalar(bytes, &mut out);
    // SAFETY: input is ASCII so output is ASCII.
    unsafe { String::from_utf8_unchecked(out) }
}

#[inline]
pub fn ascii_lowercase_scalar(bytes: &[u8], out: &mut [u8]) {
    for (src, dst) in bytes.iter().zip(out.iter_mut()) {
        *dst = src.to_ascii_lowercase();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ascii_lowercase_avx2(bytes: &[u8], out: &mut [u8]) {
    let mut i = 0;
    let len = bytes.len();
    let lo_au = _mm256_set1_epi8((b'A' as i8).wrapping_sub(1));
    let hi_au = _mm256_set1_epi8((b'Z' as i8).wrapping_add(1));
    let case_bit = _mm256_set1_epi8(0x20);
    while i + 32 <= len {
        // SAFETY: i + 32 <= len == out.len().
        let chunk = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(i) as *const __m256i) };
        let is_upper = _mm256_and_si256(
            _mm256_cmpgt_epi8(chunk, lo_au),
            _mm256_cmpgt_epi8(hi_au, chunk),
        );
        let lowered = _mm256_or_si256(chunk, _mm256_and_si256(is_upper, case_bit));
        // SAFETY: i + 32 <= out.len().
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, lowered) };
        i += 32;
    }
    ascii_lowercase_scalar(&bytes[i..], &mut out[i..]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn ascii_lowercase_sse2(bytes: &[u8], out: &mut [u8]) {
    let mut i = 0;
    let len = bytes.len();
    let lo_au = _mm_set1_epi8((b'A' as i8).wrapping_sub(1));
    let hi_au = _mm_set1_epi8((b'Z' as i8).wrapping_add(1));
    let case_bit = _mm_set1_epi8(0x20);
    while i + 16 <= len {
        // SAFETY: i + 16 <= len == out.len().
        let chunk = unsafe { _mm_loadu_si128(bytes.as_ptr().add(i) as *const __m128i) };
        let is_upper = _mm_and_si128(_mm_cmpgt_epi8(chunk, lo_au), _mm_cmpgt_epi8(hi_au, chunk));
        let lowered = _mm_or_si128(chunk, _mm_and_si128(is_upper, case_bit));
        // SAFETY: i + 16 <= out.len().
        unsafe { _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, lowered) };
        i += 16;
    }
    ascii_lowercase_scalar(&bytes[i..], &mut out[i..]);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn ascii_lowercase_neon(bytes: &[u8], out: &mut [u8]) {
    let mut i = 0;
    let len = bytes.len();
    let v_au = vdupq_n_u8(b'A');
    let v_zu = vdupq_n_u8(b'Z');
    let v_case = vdupq_n_u8(0x20);
    while i + 16 <= len {
        // SAFETY: i + 16 <= len == out.len().
        let chunk = unsafe { vld1q_u8(bytes.as_ptr().add(i)) };
        let is_upper = vandq_u8(vcgeq_u8(chunk, v_au), vcleq_u8(chunk, v_zu));
        let lowered = vorrq_u8(chunk, vandq_u8(is_upper, v_case));
        // SAFETY: i + 16 <= out.len().
        unsafe { vst1q_u8(out.as_mut_ptr().add(i), lowered) };
        i += 16;
    }
    ascii_lowercase_scalar(&bytes[i..], &mut out[i..]);
}

/// Find index of first non-ASCII-digit byte in `bytes`.
#[inline]
pub fn find_non_digit(bytes: &[u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was checked via is_x86_feature_detected!("avx2").
            return unsafe { find_non_digit_avx2(bytes) };
        }
        if bytes.len() >= 16 {
            // SAFETY: SSE2 is guaranteed on x86_64.
            return unsafe { find_non_digit_sse2(bytes) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bytes.len() >= 16 {
            // SAFETY: NEON is guaranteed on aarch64.
            return unsafe { find_non_digit_neon(bytes) };
        }
    }
    find_non_digit_scalar(bytes)
}

#[inline]
pub fn find_non_digit_scalar(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(bytes.len())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_non_digit_avx2(bytes: &[u8]) -> usize {
    let mut i = 0;
    let len = bytes.len();
    let lo = _mm256_set1_epi8((b'0' as i8).wrapping_sub(1));
    let hi = _mm256_set1_epi8((b'9' as i8).wrapping_add(1));
    while i + 32 <= len {
        // SAFETY: i + 32 <= len ensures 32 valid bytes.
        let chunk = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(i) as *const __m256i) };
        let is_digit = _mm256_and_si256(_mm256_cmpgt_epi8(chunk, lo), _mm256_cmpgt_epi8(hi, chunk));
        let mask = _mm256_movemask_epi8(is_digit);
        if mask != -1 {
            return i + (!mask as u32).trailing_zeros() as usize;
        }
        i += 32;
    }
    i + find_non_digit_scalar(&bytes[i..])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn find_non_digit_sse2(bytes: &[u8]) -> usize {
    let mut i = 0;
    let len = bytes.len();
    let lo = _mm_set1_epi8((b'0' as i8).wrapping_sub(1));
    let hi = _mm_set1_epi8((b'9' as i8).wrapping_add(1));
    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes.
        let chunk = unsafe { _mm_loadu_si128(bytes.as_ptr().add(i) as *const __m128i) };
        let is_digit = _mm_and_si128(_mm_cmpgt_epi8(chunk, lo), _mm_cmpgt_epi8(hi, chunk));
        let mask = _mm_movemask_epi8(is_digit) as u32;
        if mask != 0xFFFF {
            return i + (!mask & 0xFFFF).trailing_zeros() as usize;
        }
        i += 16;
    }
    i + find_non_digit_scalar(&bytes[i..])
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn find_non_digit_neon(bytes: &[u8]) -> usize {
    let mut i = 0;
    let len = bytes.len();
    let v_0 = vdupq_n_u8(b'0');
    let v_9 = vdupq_n_u8(b'9');
    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes.
        let chunk = unsafe { vld1q_u8(bytes.as_ptr().add(i)) };
        let is_digit = vandq_u8(vcgeq_u8(chunk, v_0), vcleq_u8(chunk, v_9));
        if vminvq_u8(is_digit) == 0 {
            return i + find_non_digit_scalar(&bytes[i..i + 16]);
        }
        i += 16;
    }
    i + find_non_digit_scalar(&bytes[i..])
}

/// Find index of first byte not in `{b' ', b'\t'}`.
#[inline]
pub fn skip_horizontal_ws(bytes: &[u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was checked via is_x86_feature_detected!("avx2").
            return unsafe { skip_horizontal_ws_avx2(bytes) };
        }
        if bytes.len() >= 16 {
            // SAFETY: SSE2 is guaranteed on x86_64.
            return unsafe { skip_horizontal_ws_sse2(bytes) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bytes.len() >= 16 {
            // SAFETY: NEON is guaranteed on aarch64.
            return unsafe { skip_horizontal_ws_neon(bytes) };
        }
    }
    skip_horizontal_ws_scalar(bytes)
}

#[inline]
pub fn skip_horizontal_ws_scalar(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .position(|&b| b != b' ' && b != b'\t')
        .unwrap_or(bytes.len())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn skip_horizontal_ws_avx2(bytes: &[u8]) -> usize {
    let mut i = 0;
    let len = bytes.len();
    let sp = _mm256_set1_epi8(b' ' as i8);
    let tab = _mm256_set1_epi8(b'\t' as i8);
    while i + 32 <= len {
        // SAFETY: i + 32 <= len ensures 32 valid bytes.
        let chunk = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(i) as *const __m256i) };
        let is_ws = _mm256_or_si256(_mm256_cmpeq_epi8(chunk, sp), _mm256_cmpeq_epi8(chunk, tab));
        let mask = _mm256_movemask_epi8(is_ws);
        if mask != -1 {
            return i + (!mask as u32).trailing_zeros() as usize;
        }
        i += 32;
    }
    i + skip_horizontal_ws_scalar(&bytes[i..])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn skip_horizontal_ws_sse2(bytes: &[u8]) -> usize {
    let mut i = 0;
    let len = bytes.len();
    let sp = _mm_set1_epi8(b' ' as i8);
    let tab = _mm_set1_epi8(b'\t' as i8);
    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes.
        let chunk = unsafe { _mm_loadu_si128(bytes.as_ptr().add(i) as *const __m128i) };
        let is_ws = _mm_or_si128(_mm_cmpeq_epi8(chunk, sp), _mm_cmpeq_epi8(chunk, tab));
        let mask = _mm_movemask_epi8(is_ws) as u32;
        if mask != 0xFFFF {
            return i + (!mask & 0xFFFF).trailing_zeros() as usize;
        }
        i += 16;
    }
    i + skip_horizontal_ws_scalar(&bytes[i..])
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn skip_horizontal_ws_neon(bytes: &[u8]) -> usize {
    let mut i = 0;
    let len = bytes.len();
    let sp = vdupq_n_u8(b' ');
    let tab = vdupq_n_u8(b'\t');
    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes.
        let chunk = unsafe { vld1q_u8(bytes.as_ptr().add(i)) };
        let is_ws = vorrq_u8(vceqq_u8(chunk, sp), vceqq_u8(chunk, tab));
        if vminvq_u8(is_ws) == 0 {
            return i + skip_horizontal_ws_scalar(&bytes[i..i + 16]);
        }
        i += 16;
    }
    i + skip_horizontal_ws_scalar(&bytes[i..])
}

/// Find index of first comma `,` in `bytes`.
#[inline]
pub fn find_comma(bytes: &[u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was checked via is_x86_feature_detected!("avx2").
            return unsafe { find_comma_avx2(bytes) };
        }
        if bytes.len() >= 16 {
            // SAFETY: SSE2 is guaranteed on x86_64.
            return unsafe { find_comma_sse2(bytes) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bytes.len() >= 16 {
            // SAFETY: NEON is guaranteed on aarch64.
            return unsafe { find_comma_neon(bytes) };
        }
    }
    find_comma_scalar(bytes)
}

#[inline]
pub fn find_comma_scalar(bytes: &[u8]) -> usize {
    bytes.iter().position(|&b| b == b',').unwrap_or(bytes.len())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_comma_avx2(bytes: &[u8]) -> usize {
    let mut i = 0;
    let len = bytes.len();
    let comma = _mm256_set1_epi8(b',' as i8);
    while i + 32 <= len {
        // SAFETY: i + 32 <= len ensures 32 valid bytes.
        let chunk = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(i) as *const __m256i) };
        let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, comma)) as u32;
        if mask != 0 {
            return i + mask.trailing_zeros() as usize;
        }
        i += 32;
    }
    i + find_comma_scalar(&bytes[i..])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn find_comma_sse2(bytes: &[u8]) -> usize {
    let mut i = 0;
    let len = bytes.len();
    let comma = _mm_set1_epi8(b',' as i8);
    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes.
        let chunk = unsafe { _mm_loadu_si128(bytes.as_ptr().add(i) as *const __m128i) };
        let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(chunk, comma)) as u32;
        if mask != 0 {
            return i + mask.trailing_zeros() as usize;
        }
        i += 16;
    }
    i + find_comma_scalar(&bytes[i..])
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn find_comma_neon(bytes: &[u8]) -> usize {
    let mut i = 0;
    let len = bytes.len();
    let comma = vdupq_n_u8(b',');
    while i + 16 <= len {
        // SAFETY: i + 16 <= len ensures 16 valid bytes.
        let chunk = unsafe { vld1q_u8(bytes.as_ptr().add(i)) };
        let eq = vceqq_u8(chunk, comma);
        if vmaxvq_u8(eq) != 0 {
            return i + find_comma_scalar(&bytes[i..i + 16]);
        }
        i += 16;
    }
    i + find_comma_scalar(&bytes[i..])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn aligned_buf(len: usize, offset: usize, fill: u8) -> Vec<u8> {
        vec![fill; offset + len + 64]
    }

    #[test]
    fn test_is_ascii_alignment_matrix() {
        for offset in 0..=32 {
            for len in 0..=128 {
                let mut buf = aligned_buf(len, offset, b'a');
                let slice = &mut buf[offset..offset + len];
                assert_eq!(is_ascii(slice), is_ascii_scalar(slice));
                for pos in 0..len {
                    slice[pos] = 0x80;
                    assert_eq!(is_ascii(slice), is_ascii_scalar(slice));
                    assert!(!is_ascii(slice));
                    slice[pos] = b'z';
                }
            }
        }
    }

    #[test]
    fn test_is_simple_version_alignment_matrix() {
        for offset in 0..=32 {
            for len in 0..=128 {
                let mut buf = aligned_buf(len, offset, b'1');
                if len > 2 {
                    buf[offset + len / 2] = b'.';
                }
                let slice = &mut buf[offset..offset + len];
                assert_eq!(
                    is_simple_version_bytes(slice),
                    is_simple_version_scalar(slice)
                );
                for pos in 0..len {
                    let orig = slice[pos];
                    for &bad in &[b'a', b'-', b'_', b' ', b'/', b':', 0xFF] {
                        slice[pos] = bad;
                        assert_eq!(
                            is_simple_version_bytes(slice),
                            is_simple_version_scalar(slice)
                        );
                    }
                    slice[pos] = orig;
                }
            }
        }
    }

    #[test]
    fn test_is_normalized_name_alignment_matrix() {
        for offset in 0..=32 {
            for len in 0..=128 {
                let mut buf = aligned_buf(len, offset, b'a');
                let slice = &mut buf[offset..offset + len];
                assert_eq!(
                    is_normalized_name_bytes(slice),
                    is_normalized_name_scalar(slice)
                );
                for pos in 0..len {
                    let orig = slice[pos];
                    for &ch in &[b'-', b'_', b'.', b'A', b'0', 0xFF] {
                        slice[pos] = ch;
                        assert_eq!(
                            is_normalized_name_bytes(slice),
                            is_normalized_name_scalar(slice),
                            "offset={offset} len={len} pos={pos} ch={ch}"
                        );
                    }
                    if pos + 1 < len {
                        slice[pos] = b'-';
                        let next_orig = slice[pos + 1];
                        slice[pos + 1] = b'-';
                        assert_eq!(
                            is_normalized_name_bytes(slice),
                            is_normalized_name_scalar(slice),
                            "double dash offset={offset} len={len} pos={pos}"
                        );
                        slice[pos + 1] = next_orig;
                    }
                    slice[pos] = orig;
                }
            }
        }
    }

    #[test]
    fn test_is_valid_dist_name_alignment_matrix() {
        for offset in 0..=32 {
            for len in 0..=128 {
                let mut buf = aligned_buf(len, offset, b'A');
                let slice = &mut buf[offset..offset + len];
                assert_eq!(
                    is_valid_dist_name_bytes(slice),
                    is_valid_dist_name_scalar(slice)
                );
                for pos in 0..len {
                    let orig = slice[pos];
                    for &ch in &[b'.', b'_', b'-', b'z', b'5', b' ', b'@', 0x80] {
                        slice[pos] = ch;
                        assert_eq!(
                            is_valid_dist_name_bytes(slice),
                            is_valid_dist_name_scalar(slice)
                        );
                    }
                    slice[pos] = orig;
                }
            }
        }
    }

    #[test]
    fn test_canonicalize_ascii_name_alignment_matrix() {
        for offset in 0..=32 {
            for len in 0..=128 {
                let mut buf = aligned_buf(len, offset, b'A');
                let slice = &mut buf[offset..offset + len];
                for (i, dst) in slice.iter_mut().enumerate() {
                    *dst = match i % 7 {
                        0 => b'A',
                        1 => b'z',
                        2 => b'0',
                        3 => b'_',
                        4 => b'.',
                        5 => b'-',
                        _ => b'M',
                    };
                }
                assert_eq!(
                    canonicalize_ascii_name(slice),
                    canonicalize_ascii_name_scalar(slice),
                    "offset={offset} len={len}"
                );
                for pos in 0..len {
                    let orig = slice[pos];
                    slice[pos] = b'_';
                    assert_eq!(
                        canonicalize_ascii_name(slice),
                        canonicalize_ascii_name_scalar(slice)
                    );
                    if pos + 1 < len {
                        let next_orig = slice[pos + 1];
                        slice[pos + 1] = b'.';
                        assert_eq!(
                            canonicalize_ascii_name(slice),
                            canonicalize_ascii_name_scalar(slice)
                        );
                        slice[pos + 1] = next_orig;
                    }
                    slice[pos] = orig;
                }
            }
        }
    }

    #[test]
    fn test_ascii_lowercase_and_finders_alignment_matrix() {
        for offset in 0..=32 {
            for len in 0..=128 {
                let mut buf = aligned_buf(len, offset, b'5');
                let slice = &mut buf[offset..offset + len];
                for pos in 0..len {
                    slice[pos] = b'A';
                    assert_eq!(find_non_digit(slice), find_non_digit_scalar(slice));
                    assert_eq!(
                        ascii_lowercase_if_ascii(slice),
                        Some(
                            String::from_utf8(
                                slice.iter().map(|b| b.to_ascii_lowercase()).collect()
                            )
                            .unwrap()
                        )
                    );
                    slice[pos] = b'5';
                }
                let mut ws_buf = aligned_buf(len, offset, b' ');
                let ws_slice = &mut ws_buf[offset..offset + len];
                if len > 0 {
                    ws_slice[0] = b'\t';
                }
                for pos in 0..len {
                    let orig = ws_slice[pos];
                    ws_slice[pos] = b'x';
                    assert_eq!(
                        skip_horizontal_ws(ws_slice),
                        skip_horizontal_ws_scalar(ws_slice)
                    );
                    ws_slice[pos] = b',';
                    assert_eq!(find_comma(ws_slice), find_comma_scalar(ws_slice));
                    ws_slice[pos] = orig;
                }
            }
        }
    }
}
