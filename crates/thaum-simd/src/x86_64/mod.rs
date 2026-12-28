//! Runtime-dispatched `x86_64` AVX-512 (F / DQ / VL / BW + non-temporal streaming stores)
//! and AVX2 SIMD kernels for `thaum-simd` and `thaum-series` waveform decimation.
//!
//! All `unsafe` intrinsics in `thaum-simd` are strictly quarantined inside this module
//! with `#![deny(unsafe_op_in_unsafe_fn)]`, runtime feature gating (`avx512f`/`avx512dq`/
//! `avx512vl`, `avx512bw`/`avx512vl`, pure `avx512f`, `avx2`, and portable fallback),
//! zero heap allocations, and exact IEEE-754 bit / `NaN` / signed-zero parity with scalar
//! reference implementations.

#![deny(unsafe_op_in_unsafe_fn)]

mod argmin_argmax;
mod classify;
mod elementwise;
mod elementwise_avx2;
mod elementwise_avx512;
mod extrema;
mod lex;
mod norms;
mod nt_copy;
#[cfg(all(test, feature = "std"))]
mod tests;

pub(crate) use argmin_argmax::{
    argmin_argmax_chunks_f32, argmin_argmax_chunks_f32_checked, argmin_argmax_chunks_f64,
    argmin_argmax_chunks_f64_checked, argmin_argmax_f32, argmin_argmax_f64,
    argmin_argmax_ranges_f32, argmin_argmax_ranges_f64,
};
pub(crate) use classify::{
    all_finite_f32, all_finite_f64, is_strictly_increasing_finite_f32,
    is_strictly_increasing_finite_f64,
};
pub(crate) use elementwise::{
    abs_f32, abs_f64, add_f32, add_f64, axpy_inplace_f32, axpy_inplace_f64, axpy_out_f32,
    axpy_out_f64, clamp_f32, clamp_f64, sub_f32, sub_f64,
};
pub(crate) use extrema::{max_abs_f32, max_abs_f64, min_max_f32, min_max_f64};
pub(crate) use lex::{
    lex_find_any_byte4, lex_find_byte, lex_is_ascii, lex_scan_ascii_digits,
    lex_skip_ascii_whitespace, lex_split_whitespace_ranges,
};
pub(crate) use norms::{norm_l2_f32, norm_l2_f64, sum_abs_f32, sum_abs_f64};
pub(crate) use nt_copy::{copy_f32, copy_f64};

// Safe unscaled magnitude bounds for single-pass f64 L2 norm:
// - HI_SAFE = 2^480 => HI_SAFE^2 = 2^960 (safe against overflow even for huge slices)
// - LO_SAFE = 2^-400 => any term < 2^-511 contributes < 2^-222 relative to LO_SAFE^2
pub(super) const F64_NORM_HI_SAFE: f64 = f64::from_bits((1023 + 480) << 52);
pub(super) const F64_NORM_LO_SAFE: f64 = f64::from_bits((1023 - 400) << 52);

pub(super) const F64_ABS_MASK: i64 = 0x7FFF_FFFF_FFFF_FFFF_u64 as i64;
pub(super) const F32_ABS_MASK: i32 = 0x7FFF_FFFF_u32 as i32;

// Imm8 class masks for AVX-512DQ `vfpclasspd` / `vfpclassps`:
// bit 0: QNaN, bit 1: +0.0, bit 2: -0.0, bit 3: +Inf, bit 4: -Inf, bit 7: SNaN.
pub(super) const FPCLASS_POS_ZERO: i32 = 0x02;
pub(super) const FPCLASS_NEG_ZERO: i32 = 0x04;
pub(super) const FPCLASS_NON_FINITE: i32 = 0x99;

// Non-temporal streaming store threshold (`48 MiB`, half of Zen 5 9800X3D's 96 MiB 3D V-Cache).
// Above this output slice size, `vmovntpd` / `vmovntps` + `sfence` bypasses cache write-allocate
// (RFO) traffic and avoids evicting L3 cache lines.
const NT_STORE_THRESHOLD_BYTES: usize = 48 * 1024 * 1024;
pub(super) const NT_F64_MIN_LEN: usize = NT_STORE_THRESHOLD_BYTES / core::mem::size_of::<f64>();
pub(super) const NT_F32_MIN_LEN: usize = NT_STORE_THRESHOLD_BYTES / core::mem::size_of::<f32>();

#[inline(always)]
pub(super) fn has_avx512_dq_vl() -> bool {
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512vl"
    ))]
    {
        true
    }
    #[cfg(all(
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512dq",
            target_feature = "avx512vl"
        )),
        feature = "std"
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(all(
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512dq",
            target_feature = "avx512vl"
        )),
        not(feature = "std")
    ))]
    {
        false
    }
}

#[inline(always)]
pub(super) fn has_avx512_bw_vl() -> bool {
    #[cfg(all(target_feature = "avx512bw", target_feature = "avx512vl"))]
    {
        true
    }
    #[cfg(all(
        not(all(target_feature = "avx512bw", target_feature = "avx512vl")),
        feature = "std"
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(all(
        not(all(target_feature = "avx512bw", target_feature = "avx512vl")),
        not(feature = "std")
    ))]
    {
        false
    }
}

#[inline(always)]
pub(super) fn has_avx512f() -> bool {
    #[cfg(target_feature = "avx512f")]
    {
        true
    }
    #[cfg(all(not(target_feature = "avx512f"), feature = "std"))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(all(not(target_feature = "avx512f"), not(feature = "std")))]
    {
        false
    }
}

#[inline(always)]
pub(super) fn has_avx2() -> bool {
    #[cfg(target_feature = "avx2")]
    {
        true
    }
    #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(all(not(target_feature = "avx2"), not(feature = "std")))]
    {
        false
    }
}

#[inline(always)]
pub(super) fn scalar_min_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
pub(super) fn scalar_max_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a > b {
        a
    } else {
        b
    }
}

#[inline(always)]
pub(super) fn scalar_min_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
pub(super) fn scalar_max_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a > b {
        a
    } else {
        b
    }
}
