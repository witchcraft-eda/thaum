//! AVX-512BW / AVX2 64-byte/cycle ASCII lexer, delimiter, and whitespace scanning kernels.

use core::arch::x86_64::*;

use super::{has_avx2, has_avx512_bw_vl};

// ---------------------------------------------------------------------------
// AVX-512BW 64-byte/cycle ASCII lexer / delimiter / whitespace scanner
// ---------------------------------------------------------------------------

pub(crate) fn lex_is_ascii(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    if has_avx512_bw_vl() {
        // SAFETY: `has_avx512_bw_vl()` verified AVX-512BW + VL support.
        unsafe { lex_is_ascii_avx512bw(bytes) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { lex_is_ascii_avx2(bytes) }
    } else {
        bytes.is_ascii()
    }
}

#[target_feature(enable = "avx512bw,avx512vl")]
unsafe fn lex_is_ascii_avx512bw(bytes: &[u8]) -> bool {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;

    while i + 256 <= n {
        // SAFETY: `i + 256 <= n` guarantees 256 bytes are readable.
        let any_hi = unsafe {
            let v0 = _mm512_loadu_si512(ptr.add(i).cast());
            let v1 = _mm512_loadu_si512(ptr.add(i + 64).cast());
            let v2 = _mm512_loadu_si512(ptr.add(i + 128).cast());
            let v3 = _mm512_loadu_si512(ptr.add(i + 192).cast());
            let acc = _mm512_or_si512(_mm512_or_si512(v0, v1), _mm512_or_si512(v2, v3));
            _mm512_movepi8_mask(acc)
        };
        if any_hi != 0 {
            return false;
        }
        i += 256;
    }

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 bytes are readable.
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        if _mm512_movepi8_mask(v) != 0 {
            return false;
        }
        i += 64;
    }

    let rem = n - i;
    if rem > 0 {
        let k = (1u64 << rem) - 1;
        // SAFETY: zero-masked load reads only `i..n`; inactive lanes are `0` (ASCII).
        let v = unsafe { _mm512_maskz_loadu_epi8(k, ptr.add(i).cast()) };
        if _mm512_movepi8_mask(v) != 0 {
            return false;
        }
    }

    true
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn lex_is_ascii_avx2(bytes: &[u8]) -> bool {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 bytes are readable.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        if _mm256_movemask_epi8(v) != 0 {
            return false;
        }
        i += 32;
    }
    bytes[i..].is_ascii()
}

pub(crate) fn lex_skip_ascii_whitespace(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    if has_avx512_bw_vl() {
        // SAFETY: `has_avx512_bw_vl()` verified AVX-512BW + VL support.
        unsafe { lex_skip_ascii_whitespace_avx512bw(bytes) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { lex_skip_ascii_whitespace_avx2(bytes) }
    } else {
        let mut i = 0usize;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        }
        i
    }
}

#[target_feature(enable = "avx512bw,avx512vl")]
#[inline]
unsafe fn avx512bw_ws_lut() -> __m512i {
    // 2-instruction ASCII whitespace classifier (`vpshufb` + `vpcmpeqb`):
    // Low-nibble table mapping: 0x0 -> 0x20 (' '), 0x9 -> 0x09 ('\t'),
    // 0xA -> 0x0A ('\n'), 0xD -> 0x0D ('\r'), all other nibbles -> 0x00.
    // Any byte with low nibble != 0 cannot equal 0x00, any byte >= 0x80 yields
    // 0x00 from `vpshufb` (and cannot equal 0x00), and among low-nibble-0 bytes
    // only 0x20 equals 0x20. Exact across all 256 byte values!
    let lane = _mm_setr_epi8(
        0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x09, 0x0A, 0x00, 0x00, 0x0D, 0x00,
        0x00,
    );
    _mm512_broadcast_i32x4(lane)
}

#[target_feature(enable = "avx512bw,avx512vl")]
unsafe fn lex_skip_ascii_whitespace_avx512bw(bytes: &[u8]) -> usize {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    // SAFETY: AVX-512BW + VL enabled in this function.
    let ws_lut = unsafe { avx512bw_ws_lut() };
    let mut i = 0usize;

    while i + 256 <= n {
        // SAFETY: `i + 256 <= n` guarantees 256 bytes are readable.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm512_loadu_si512(ptr.add(i).cast()),
                _mm512_loadu_si512(ptr.add(i + 64).cast()),
                _mm512_loadu_si512(ptr.add(i + 128).cast()),
                _mm512_loadu_si512(ptr.add(i + 192).cast()),
            )
        };
        let m0 = _mm512_cmpeq_epi8_mask(v0, _mm512_shuffle_epi8(ws_lut, v0));
        let m1 = _mm512_cmpeq_epi8_mask(v1, _mm512_shuffle_epi8(ws_lut, v1));
        let m2 = _mm512_cmpeq_epi8_mask(v2, _mm512_shuffle_epi8(ws_lut, v2));
        let m3 = _mm512_cmpeq_epi8_mask(v3, _mm512_shuffle_epi8(ws_lut, v3));
        if (m0 & m1 & m2 & m3) != u64::MAX {
            if m0 != u64::MAX {
                return i + (!m0).trailing_zeros() as usize;
            }
            if m1 != u64::MAX {
                return i + 64 + (!m1).trailing_zeros() as usize;
            }
            if m2 != u64::MAX {
                return i + 128 + (!m2).trailing_zeros() as usize;
            }
            return i + 192 + (!m3).trailing_zeros() as usize;
        }
        i += 256;
    }

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 bytes are readable.
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        let ws = _mm512_cmpeq_epi8_mask(v, _mm512_shuffle_epi8(ws_lut, v));
        if ws != u64::MAX {
            return i + (!ws).trailing_zeros() as usize;
        }
        i += 64;
    }

    let rem = n - i;
    if rem > 0 {
        let k = (1u64 << rem) - 1;
        // SAFETY: zero-masked load reads only `i..n`; inactive lanes are `0` (non-ws), masked by `k`.
        let v = unsafe { _mm512_maskz_loadu_epi8(k, ptr.add(i).cast()) };
        let ws = _mm512_mask_cmpeq_epi8_mask(k, v, _mm512_shuffle_epi8(ws_lut, v));
        let non_ws = (!ws) & k;
        if non_ws != 0 {
            return i + non_ws.trailing_zeros() as usize;
        }
    }

    n
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn lex_skip_ascii_whitespace_avx2(bytes: &[u8]) -> usize {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let v_sp = _mm256_set1_epi8(b' ' as i8);
    let v_tab = _mm256_set1_epi8(b'\t' as i8);
    let v_cr = _mm256_set1_epi8(b'\r' as i8);
    let v_nl = _mm256_set1_epi8(b'\n' as i8);
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 bytes are readable.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let eq = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_sp), _mm256_cmpeq_epi8(v, v_tab)),
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_cr), _mm256_cmpeq_epi8(v, v_nl)),
        );
        let ws = _mm256_movemask_epi8(eq) as u32;
        if ws != u32::MAX {
            return i + (!ws).trailing_zeros() as usize;
        }
        i += 32;
    }

    while i < n && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

pub(crate) fn lex_find_byte(bytes: &[u8], needle: u8) -> Option<usize> {
    if bytes.is_empty() {
        return None;
    }
    if has_avx512_bw_vl() {
        // SAFETY: `has_avx512_bw_vl()` verified AVX-512BW + VL support.
        unsafe { lex_find_byte_avx512bw(bytes, needle) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { lex_find_byte_avx2(bytes, needle) }
    } else {
        bytes.iter().position(|&b| b == needle)
    }
}

#[target_feature(enable = "avx512bw,avx512vl")]
unsafe fn lex_find_byte_avx512bw(bytes: &[u8], needle: u8) -> Option<usize> {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let vn = _mm512_set1_epi8(needle as i8);
    let mut i = 0usize;

    while i + 256 <= n {
        // SAFETY: `i + 256 <= n` guarantees 256 bytes are readable.
        let (m0, m1, m2, m3) = unsafe {
            (
                _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(i).cast()), vn),
                _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(i + 64).cast()), vn),
                _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(i + 128).cast()), vn),
                _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(i + 192).cast()), vn),
            )
        };
        if (m0 | m1 | m2 | m3) != 0 {
            if m0 != 0 {
                return Some(i + m0.trailing_zeros() as usize);
            }
            if m1 != 0 {
                return Some(i + 64 + m1.trailing_zeros() as usize);
            }
            if m2 != 0 {
                return Some(i + 128 + m2.trailing_zeros() as usize);
            }
            return Some(i + 192 + m3.trailing_zeros() as usize);
        }
        i += 256;
    }

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 bytes are readable.
        let m = unsafe { _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(i).cast()), vn) };
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 64;
    }

    let rem = n - i;
    if rem > 0 {
        let k = (1u64 << rem) - 1;
        // SAFETY: masked load + masked compare touches only `i..n`.
        let v = unsafe { _mm512_maskz_loadu_epi8(k, ptr.add(i).cast()) };
        let m = _mm512_mask_cmpeq_epi8_mask(k, v, vn);
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
    }

    None
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn lex_find_byte_avx2(bytes: &[u8], needle: u8) -> Option<usize> {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let vn = _mm256_set1_epi8(needle as i8);
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 bytes are readable.
        let m = unsafe {
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i).cast()), vn))
        } as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 32;
    }
    bytes[i..].iter().position(|&b| b == needle).map(|o| i + o)
}

pub(crate) fn lex_find_any_byte4(bytes: &[u8], needles: [u8; 4]) -> Option<usize> {
    if bytes.is_empty() {
        return None;
    }
    if has_avx512_bw_vl() {
        // SAFETY: `has_avx512_bw_vl()` verified AVX-512BW + VL support.
        unsafe { lex_find_any_byte4_avx512bw(bytes, needles) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { lex_find_any_byte4_avx2(bytes, needles) }
    } else {
        let [n0, n1, n2, n3] = needles;
        bytes
            .iter()
            .position(|&b| b == n0 || b == n1 || b == n2 || b == n3)
    }
}

#[target_feature(enable = "avx512bw,avx512vl")]
unsafe fn lex_find_any_byte4_avx512bw(bytes: &[u8], needles: [u8; 4]) -> Option<usize> {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let v0 = _mm512_set1_epi8(needles[0] as i8);
    let v1 = _mm512_set1_epi8(needles[1] as i8);
    let v2 = _mm512_set1_epi8(needles[2] as i8);
    let v3 = _mm512_set1_epi8(needles[3] as i8);
    let mut i = 0usize;

    while i + 128 <= n {
        // SAFETY: `i + 128 <= n` guarantees 128 bytes are readable.
        let (a, b) = unsafe {
            (
                _mm512_loadu_si512(ptr.add(i).cast()),
                _mm512_loadu_si512(ptr.add(i + 64).cast()),
            )
        };
        let ma = (_mm512_cmpeq_epi8_mask(a, v0) | _mm512_cmpeq_epi8_mask(a, v1))
            | (_mm512_cmpeq_epi8_mask(a, v2) | _mm512_cmpeq_epi8_mask(a, v3));
        let mb = (_mm512_cmpeq_epi8_mask(b, v0) | _mm512_cmpeq_epi8_mask(b, v1))
            | (_mm512_cmpeq_epi8_mask(b, v2) | _mm512_cmpeq_epi8_mask(b, v3));
        if (ma | mb) != 0 {
            if ma != 0 {
                return Some(i + ma.trailing_zeros() as usize);
            }
            return Some(i + 64 + mb.trailing_zeros() as usize);
        }
        i += 128;
    }

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 bytes are readable.
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        let m = (_mm512_cmpeq_epi8_mask(v, v0) | _mm512_cmpeq_epi8_mask(v, v1))
            | (_mm512_cmpeq_epi8_mask(v, v2) | _mm512_cmpeq_epi8_mask(v, v3));
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 64;
    }

    let rem = n - i;
    if rem > 0 {
        let k = (1u64 << rem) - 1;
        // SAFETY: masked load + masked compares touch only `i..n`.
        let v = unsafe { _mm512_maskz_loadu_epi8(k, ptr.add(i).cast()) };
        let m = _mm512_mask_cmpeq_epi8_mask(k, v, v0)
            | _mm512_mask_cmpeq_epi8_mask(k, v, v1)
            | _mm512_mask_cmpeq_epi8_mask(k, v, v2)
            | _mm512_mask_cmpeq_epi8_mask(k, v, v3);
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
    }

    None
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn lex_find_any_byte4_avx2(bytes: &[u8], needles: [u8; 4]) -> Option<usize> {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let v0 = _mm256_set1_epi8(needles[0] as i8);
    let v1 = _mm256_set1_epi8(needles[1] as i8);
    let v2 = _mm256_set1_epi8(needles[2] as i8);
    let v3 = _mm256_set1_epi8(needles[3] as i8);
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 bytes are readable.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let eq = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v0), _mm256_cmpeq_epi8(v, v1)),
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v2), _mm256_cmpeq_epi8(v, v3)),
        );
        let m = _mm256_movemask_epi8(eq) as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 32;
    }

    let [n0, n1, n2, n3] = needles;
    bytes[i..]
        .iter()
        .position(|&b| b == n0 || b == n1 || b == n2 || b == n3)
        .map(|o| i + o)
}

pub(crate) fn lex_scan_ascii_digits(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    if has_avx512_bw_vl() {
        // SAFETY: `has_avx512_bw_vl()` verified AVX-512BW + VL support.
        unsafe { lex_scan_ascii_digits_avx512bw(bytes) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { lex_scan_ascii_digits_avx2(bytes) }
    } else {
        let mut i = 0usize;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        i
    }
}

#[target_feature(enable = "avx512bw,avx512vl")]
unsafe fn lex_scan_ascii_digits_avx512bw(bytes: &[u8]) -> usize {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let v_zero = _mm512_set1_epi8(b'0' as i8);
    let v_nine = _mm512_set1_epi8(9);
    let mut i = 0usize;

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 bytes are readable.
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        let non_digit = _mm512_cmpgt_epu8_mask(_mm512_sub_epi8(v, v_zero), v_nine);
        if non_digit != 0 {
            return i + non_digit.trailing_zeros() as usize;
        }
        i += 64;
    }

    let rem = n - i;
    if rem > 0 {
        let k = (1u64 << rem) - 1;
        // SAFETY: masked load + masked unsigned compare touches only `i..n`.
        let v = unsafe { _mm512_maskz_loadu_epi8(k, ptr.add(i).cast()) };
        let non_digit = _mm512_mask_cmpgt_epu8_mask(k, _mm512_sub_epi8(v, v_zero), v_nine);
        if non_digit != 0 {
            return i + non_digit.trailing_zeros() as usize;
        }
    }

    n
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn lex_scan_ascii_digits_avx2(bytes: &[u8]) -> usize {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    // Map [b'0'..=b'9'] to [-128..=-119] so signed `cmpgt(v_lo, -119)` flags non-digits.
    let v_bias = _mm256_set1_epi8((b'0'.wrapping_add(128)) as i8);
    let v_lim = _mm256_set1_epi8((-128_i8) + 9);
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 bytes are readable.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let shifted = _mm256_sub_epi8(v, v_bias);
        let non_digit = _mm256_movemask_epi8(_mm256_cmpgt_epi8(shifted, v_lim)) as u32;
        if non_digit != 0 {
            return i + non_digit.trailing_zeros() as usize;
        }
        i += 32;
    }

    while i < n && bytes[i].is_ascii_digit() {
        i += 1;
    }
    i
}

pub(crate) fn lex_split_whitespace_ranges(bytes: &[u8], out: &mut [(usize, usize)]) -> usize {
    if bytes.is_empty() || out.is_empty() {
        return 0;
    }
    if has_avx512_bw_vl() {
        // SAFETY: `has_avx512_bw_vl()` verified AVX-512BW + VL support.
        unsafe { lex_split_whitespace_ranges_avx512bw(bytes, out) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { lex_split_whitespace_ranges_avx2(bytes, out) }
    } else {
        lex_split_whitespace_ranges_scalar(bytes, out)
    }
}

pub(super) fn lex_split_whitespace_ranges_scalar(
    bytes: &[u8],
    out: &mut [(usize, usize)],
) -> usize {
    let mut count = 0usize;
    let mut i = 0usize;
    let n = bytes.len();
    while i < n && count < out.len() {
        while i < n && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        }
        if i >= n {
            break;
        }
        let start = i;
        while i < n && !matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        }
        out[count] = (start, i);
        count += 1;
    }
    count
}

#[target_feature(enable = "avx512bw,avx512vl")]
unsafe fn lex_split_whitespace_ranges_avx512bw(bytes: &[u8], out: &mut [(usize, usize)]) -> usize {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let cap = out.len();
    // SAFETY: AVX-512BW + VL enabled in this function.
    let ws_lut = unsafe { avx512bw_ws_lut() };

    let mut count = 0usize;
    let mut in_token = false;
    let mut tok_start = 0usize;
    let mut i = 0usize;

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n` guarantees 64 bytes are readable.
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        let ws = _mm512_cmpeq_epi8_mask(v, _mm512_shuffle_epi8(ws_lut, v));
        let non_ws = !ws;
        let prev = (non_ws << 1) | u64::from(in_token);
        let mut starts = non_ws & !prev;
        let mut ends = (!non_ws) & prev;

        if in_token {
            if ends == 0 {
                i += 64;
                continue;
            }
            let e = ends.trailing_zeros() as usize;
            ends &= ends - 1;
            out[count] = (tok_start, i + e);
            count += 1;
            in_token = false;
            if count == cap {
                return count;
            }
        }

        while starts != 0 {
            let s = starts.trailing_zeros() as usize;
            starts &= starts - 1;
            if ends != 0 {
                let e = ends.trailing_zeros() as usize;
                ends &= ends - 1;
                out[count] = (i + s, i + e);
                count += 1;
                if count == cap {
                    return count;
                }
            } else {
                tok_start = i + s;
                in_token = true;
                break;
            }
        }

        i += 64;
    }

    let rem = n - i;
    if rem > 0 {
        let k = (1u64 << rem) - 1;
        // SAFETY: zero-masked load reads only `i..n`.
        let v = unsafe { _mm512_maskz_loadu_epi8(k, ptr.add(i).cast()) };
        let ws = _mm512_mask_cmpeq_epi8_mask(k, v, _mm512_shuffle_epi8(ws_lut, v));
        let non_ws = (!ws) & k;
        let prev = (non_ws << 1) | u64::from(in_token);
        let mut starts = non_ws & !prev;
        let mut ends = (!non_ws) & prev;

        if in_token {
            let e = ends.trailing_zeros() as usize;
            ends &= ends - 1;
            out[count] = (tok_start, i + e);
            count += 1;
            if count == cap {
                return count;
            }
        }

        while starts != 0 {
            let s = starts.trailing_zeros() as usize;
            starts &= starts - 1;
            let e = ends.trailing_zeros() as usize;
            ends &= ends - 1;
            out[count] = (i + s, i + e);
            count += 1;
            if count == cap {
                return count;
            }
        }
    } else if in_token && count < cap {
        out[count] = (tok_start, n);
        count += 1;
    }

    count
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn lex_split_whitespace_ranges_avx2(
    bytes: &[u8],
    out: &mut [(usize, usize)],
) -> usize {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let cap = out.len();
    let v_sp = _mm256_set1_epi8(b' ' as i8);
    let v_tab = _mm256_set1_epi8(b'\t' as i8);
    let v_cr = _mm256_set1_epi8(b'\r' as i8);
    let v_nl = _mm256_set1_epi8(b'\n' as i8);

    let mut count = 0usize;
    let mut in_token = false;
    let mut tok_start = 0usize;
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 32 bytes are readable.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let eq = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_sp), _mm256_cmpeq_epi8(v, v_tab)),
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_cr), _mm256_cmpeq_epi8(v, v_nl)),
        );
        let non_ws = !(_mm256_movemask_epi8(eq) as u32);
        let prev = (non_ws << 1) | u32::from(in_token);
        let mut starts = non_ws & !prev;
        let mut ends = (!non_ws) & prev;

        if in_token {
            if ends == 0 {
                i += 32;
                continue;
            }
            let e = ends.trailing_zeros() as usize;
            ends &= ends - 1;
            out[count] = (tok_start, i + e);
            count += 1;
            in_token = false;
            if count == cap {
                return count;
            }
        }

        while starts != 0 {
            let s = starts.trailing_zeros() as usize;
            starts &= starts - 1;
            if ends != 0 {
                let e = ends.trailing_zeros() as usize;
                ends &= ends - 1;
                out[count] = (i + s, i + e);
                count += 1;
                if count == cap {
                    return count;
                }
            } else {
                tok_start = i + s;
                in_token = true;
                break;
            }
        }

        i += 32;
    }

    while i < n && count < cap {
        let is_ws = matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n');
        if in_token {
            if is_ws {
                out[count] = (tok_start, i);
                count += 1;
                in_token = false;
            }
        } else if !is_ws {
            tok_start = i;
            in_token = true;
        }
        i += 1;
    }
    if in_token && count < cap {
        out[count] = (tok_start, n);
        count += 1;
    }

    count
}
