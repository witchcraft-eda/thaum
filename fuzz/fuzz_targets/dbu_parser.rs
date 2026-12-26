#![no_main]

use libfuzzer_sys::fuzz_target;
use thaum::dbu::{DbuCoord, DbuLength, DbuScale};
use thaum::f64::Length;
use thaum::{Coordinate, Rounding};

const PRESET_SCALES: [DbuScale; 6] = [
    DbuScale::FEMTOMETER,
    DbuScale::PICOMETER,
    DbuScale::TENTH_NANOMETER,
    DbuScale::NANOMETER,
    DbuScale::FIVE_NANOMETER,
    DbuScale::MICROMETER,
];

const ALL_ROUNDINGS: [Rounding; 5] = [
    Rounding::Nearest,
    Rounding::NearestEven,
    Rounding::Floor,
    Rounding::Ceil,
    Rounding::TowardZero,
];

fn read_u64_padded(bytes: &[u8]) -> u64 {
    let mut buf = [0_u8; 8];
    let n = bytes.len().min(8);

    buf[..n].copy_from_slice(&bytes[..n]);

    u64::from_le_bytes(buf)
}

fn read_i64_at(bytes: &[u8], offset: usize) -> i64 {
    let mut buf = [0_u8; 8];

    buf.copy_from_slice(&bytes[offset..offset + 8]);

    i64::from_le_bytes(buf)
}

fn check_orient2d_invariants(a: DbuCoord, b: DbuCoord, c: DbuCoord) {
    if let (Ok(abc), Ok(acb)) = (
        DbuCoord::orient2d_exact(a, b, c),
        DbuCoord::orient2d_exact(a, c, b),
    ) {
        assert_eq!(Some(abc), acb.checked_neg());
    }

    if let (Ok(abc), Ok(bca)) = (
        DbuCoord::orient2d_exact(a, b, c),
        DbuCoord::orient2d_exact(b, c, a),
    ) {
        assert_eq!(abc, bca);
    }

    if let Ok(degenerate) = DbuCoord::orient2d_exact(a, a, b) {
        assert_eq!(degenerate, 0);
    }
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > 512 {
        return;
    }

    let scale = PRESET_SCALES[(data[0] as usize) % PRESET_SCALES.len()];
    let payload = &data[1..];

    // Exercise custom femtometer scale validation (including 0 and u64::MAX).
    let fm = read_u64_padded(payload);
    let custom_scale = DbuScale::from_femtometers(fm).ok();

    // 1. UTF-8 string parsing across exact and rounded DBU parsers.
    if let Ok(text) = core::str::from_utf8(payload) {
        if let Ok(exact) = DbuLength::parse_dbu(text, scale) {
            assert!(exact.to_length().into_si().is_finite());

            if let Ok(rounded) = DbuLength::parse_dbu_rounded(text, scale, Rounding::Nearest) {
                assert_eq!(rounded, exact);
            }
        }

        for rounding in ALL_ROUNDINGS {
            if let Ok(q) = DbuLength::parse_dbu_rounded(text, scale, rounding) {
                assert!(q.to_length().into_si().is_finite());
            }
        }

        if let Some(cs) = custom_scale {
            let _ = DbuLength::parse_dbu(text, cs);
            let _ = DbuLength::parse_dbu_rounded(text, cs, Rounding::Nearest);
        }
    }

    // 2. Structured f64 -> DbuLength quantization across all 5 rounding modes.
    if payload.len() >= 8 {
        let raw_meters = f64::from_le_bytes(payload[..8].try_into().unwrap());
        let len = Length::from_si(raw_meters);

        let floor = DbuLength::from_length_rounded(len, scale, Rounding::Floor);
        let ceil = DbuLength::from_length_rounded(len, scale, Rounding::Ceil);

        if let (Ok(lo), Ok(hi)) = (floor, ceil) {
            assert!(lo.to_length().into_si() <= hi.to_length().into_si());
        }

        for rounding in ALL_ROUNDINGS {
            if let Ok(q) = DbuLength::from_length_rounded(len, scale, rounding) {
                assert!(q.to_length().into_si().is_finite());
            }
        }

        if let Some(cs) = custom_scale {
            let _ = DbuLength::from_length_rounded(len, cs, Rounding::Nearest);
        }
    }

    // 3. Structured i64 -> DbuCoord exact 2D orientation antisymmetry & cyclic symmetry.
    if payload.len() >= 48 {
        let ax = read_i64_at(payload, 0);
        let ay = read_i64_at(payload, 8);
        let bx = read_i64_at(payload, 16);
        let by = read_i64_at(payload, 24);
        let cx = read_i64_at(payload, 32);
        let cy = read_i64_at(payload, 40);

        // Full-range i64 coordinates (exercising checked i128 overflow handling).
        let a_full = DbuCoord::new(ax, ay, scale);
        let b_full = DbuCoord::new(bx, by, scale);
        let c_full = DbuCoord::new(cx, cy, scale);

        check_orient2d_invariants(a_full, b_full, c_full);

        // Mid-range coordinates guaranteed not to overflow i128 determinants.
        let a_mid = DbuCoord::new(ax >> 32, ay >> 32, scale);
        let b_mid = DbuCoord::new(bx >> 32, by >> 32, scale);
        let c_mid = DbuCoord::new(cx >> 32, cy >> 32, scale);

        check_orient2d_invariants(a_mid, b_mid, c_mid);
    }
});
