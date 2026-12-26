//! Integration tests for dbu bridge.

use thaum_core::dbu::{
    DbuArea, DbuBox, DbuCoord, DbuError, DbuLength, DbuScale, polygon_area_exact,
    polygon_signed_double_area_exact,
};
use thaum_core::f64::{
    Area, Length, angstrom, femtometer, meter, micrometer, nanometer, picometer, square_micrometer,
    square_nanometer,
};
use thaum_core::{Coordinate, Rounding};

#[test]
fn dbu_scale_constructors_constants_and_accessors() {
    assert_eq!(DbuScale::FEMTOMETER.fm_per_dbu(), 1);
    assert_eq!(DbuScale::PICOMETER.fm_per_dbu(), 1_000);
    assert_eq!(DbuScale::ANGSTROM.fm_per_dbu(), 100_000);
    assert_eq!(DbuScale::TENTH_NANOMETER, DbuScale::ANGSTROM);
    assert_eq!(DbuScale::NANOMETER.fm_per_dbu(), 1_000_000);
    assert_eq!(DbuScale::FIVE_NANOMETER.fm_per_dbu(), 5_000_000);
    assert_eq!(DbuScale::MICROMETER.fm_per_dbu(), 1_000_000_000);

    assert_eq!(DbuScale::from_femtometers(0), Err(DbuError::InvalidScale));
    assert_eq!(DbuScale::from_picometers(0), Err(DbuError::InvalidScale));
    assert_eq!(DbuScale::from_nanometers(0), Err(DbuError::InvalidScale));
    assert_eq!(DbuScale::from_picometers(u64::MAX), Err(DbuError::Overflow));
    assert_eq!(DbuScale::from_nanometers(u64::MAX), Err(DbuError::Overflow));

    assert_eq!(DbuScale::from_picometers(100), Ok(DbuScale::ANGSTROM));
    assert_eq!(DbuScale::from_nanometers(5), Ok(DbuScale::FIVE_NANOMETER));

    assert_eq!(DbuScale::FEMTOMETER.pm_per_dbu_exact(), None);
    assert_eq!(DbuScale::PICOMETER.pm_per_dbu_exact(), Some(1));
    assert_eq!(DbuScale::PICOMETER.nm_per_dbu_exact(), None);
    assert_eq!(DbuScale::FIVE_NANOMETER.nm_per_dbu_exact(), Some(5));
    assert_eq!(
        DbuScale::NANOMETER.dbu_per_meter_exact(),
        Some(1_000_000_000)
    );
    assert_eq!(
        DbuScale::FIVE_NANOMETER.dbu_per_meter_exact(),
        Some(200_000_000)
    );

    let three_nm = DbuScale::from_nanometers(3).unwrap();

    assert_eq!(three_nm.dbu_per_meter_exact(), None);
    assert!((three_nm.meters_per_dbu() - 3.0e-9).abs() < 1e-24);

    assert_eq!(DbuScale::NANOMETER.length_per_dbu(), 1.0 * nanometer);
    assert_eq!(DbuScale::PICOMETER.length_per_dbu(), 1.0 * picometer);
    assert_eq!(DbuScale::ANGSTROM.length_per_dbu(), 1.0 * angstrom);
    assert_eq!(DbuScale::FEMTOMETER.length_per_dbu(), 1.0 * femtometer);
    assert_eq!(DbuScale::MICROMETER.length_per_dbu(), 1.0 * micrometer);

    assert_eq!(DbuScale::NANOMETER.area_per_dbu2(), 1.0 * square_nanometer);
    assert_eq!(
        DbuScale::MICROMETER.area_per_dbu2(),
        1.0 * square_micrometer
    );

    // Bridge directly into root `thaum_core::DbuScale` used by `thaum-geometry::planar`.
    let grid_scale: thaum_core::DbuScale = DbuScale::NANOMETER.to_grid_scale();

    assert_eq!(grid_scale.unit_per_dbu(), 1.0 * nanometer);

    // Verify crate-root re-exports alongside `thaum_core::dbu::DbuScale`.
    let root_len: thaum_core::DbuLength = DbuLength::from_nm(140);
    let root_area: thaum_core::DbuArea = root_len.checked_area(root_len).unwrap();
    let root_coord: thaum_core::DbuCoord = DbuCoord::origin(DbuScale::NANOMETER);
    let root_box: thaum_core::DbuBox = DbuBox::new(root_coord, root_coord).unwrap();
    let root_err: thaum_core::DbuError = DbuError::OffGrid;

    assert_eq!(root_area.ticks_sq(), 19_600);
    assert_eq!(root_box.width(), Ok(DbuLength::zero(DbuScale::NANOMETER)));
    assert_eq!(root_err, DbuError::OffGrid);
    assert_eq!(
        thaum_core::polygon_signed_double_area_exact(&[root_coord]),
        Err(DbuError::InvalidBounds)
    );
    assert_eq!(
        thaum_core::polygon_area_exact(&[root_coord]),
        Err(DbuError::InvalidBounds)
    );
}

#[test]
fn zero_drift_roundtrips_across_standard_scales_up_to_1e15() {
    let scales = [
        DbuScale::PICOMETER,
        DbuScale::TENTH_NANOMETER,
        DbuScale::NANOMETER,
        DbuScale::FIVE_NANOMETER,
        DbuScale::MICROMETER,
    ];

    let sample_ticks: [i64; 15] = [
        0,
        1,
        -1,
        7,
        -29,
        140,
        -140,
        999_999,
        -999_999,
        1_000_000_000,
        -1_000_000_000,
        123_456_789_012_345,
        -123_456_789_012_345,
        1_000_000_000_000_000,
        -1_000_000_000_000_000,
    ];

    let modes = [
        Rounding::Nearest,
        Rounding::NearestEven,
        Rounding::Floor,
        Rounding::Ceil,
        Rounding::TowardZero,
    ];

    for scale in scales {
        for ticks in sample_ticks {
            let dbu = DbuLength::new(ticks, scale);
            let phys = dbu.to_length();

            assert_eq!(DbuLength::from_length_exact(phys, scale), Ok(dbu));

            for mode in modes {
                assert_eq!(
                    DbuLength::from_length_rounded(phys, scale, mode),
                    Ok(dbu),
                    "drift for ticks={ticks}, scale={scale}, mode={mode:?}"
                );
            }
        }
    }

    // Verify `0.14 * micrometer` round-trips cleanly to 140 nm under exact and f32 bridge.
    let from_um = DbuLength::from_length_exact(0.14 * micrometer, DbuScale::NANOMETER).unwrap();

    assert_eq!(from_um, DbuLength::from_nm(140));
    assert_eq!(from_um.to_length(), 140.0 * nanometer);
    assert_eq!(
        from_um.to_length_f32(),
        140.0_f32 * thaum_core::f32::nanometer
    );

    // Off-grid, non-finite, and overflow rejection.
    assert_eq!(
        DbuLength::from_length_exact(140.5 * nanometer, DbuScale::NANOMETER),
        Err(DbuError::OffGrid)
    );
    assert_eq!(
        DbuLength::from_length_exact(140.000_1 * nanometer, DbuScale::NANOMETER),
        Err(DbuError::OffGrid)
    );
    assert_eq!(
        DbuLength::from_length_exact(Length::from_si(f64::NAN), DbuScale::NANOMETER),
        Err(DbuError::NonFinite)
    );
    assert_eq!(
        DbuLength::from_length_rounded(
            Length::from_si(f64::INFINITY),
            DbuScale::NANOMETER,
            Rounding::Nearest
        ),
        Err(DbuError::NonFinite)
    );
    assert_eq!(
        DbuLength::from_length_rounded(1.0e20 * meter, DbuScale::NANOMETER, Rounding::Nearest),
        Err(DbuError::Overflow)
    );
}

#[test]
fn parse_dbu_exact_and_rounded_zero_float_drift() {
    // Classic IEEE-754 decimal drift traps (`0.14 um`, `0.29 um`, `-25.5 nm`, `1.5 Å`, `140000 pm`).
    assert_eq!(
        DbuLength::parse_dbu("0.14 um", DbuScale::NANOMETER),
        Ok(DbuLength::from_nm(140))
    );
    assert_eq!(
        DbuLength::parse_dbu("0.14 µm", DbuScale::NANOMETER),
        Ok(DbuLength::from_nm(140))
    );
    assert_eq!(
        DbuLength::parse_dbu("0.14 μm", DbuScale::NANOMETER),
        Ok(DbuLength::from_nm(140))
    );
    assert_eq!(
        DbuLength::parse_dbu("  +140 nm  ", DbuScale::NANOMETER),
        Ok(DbuLength::from_nm(140))
    );
    assert_eq!(
        DbuLength::parse_dbu("-25.5 nm", DbuScale::PICOMETER),
        Ok(DbuLength::from_pm(-25_500))
    );
    assert_eq!(
        DbuLength::parse_dbu("140000 pm", DbuScale::NANOMETER),
        Ok(DbuLength::from_nm(140))
    );
    assert_eq!(
        DbuLength::parse_dbu("1.5 Å", DbuScale::PICOMETER),
        Ok(DbuLength::from_pm(150))
    );
    assert_eq!(
        DbuLength::parse_dbu("1.5 A", DbuScale::PICOMETER),
        Ok(DbuLength::from_pm(150))
    );
    assert_eq!(
        DbuLength::parse_dbu("42 dbu", DbuScale::FIVE_NANOMETER),
        Ok(DbuLength::new(42, DbuScale::FIVE_NANOMETER))
    );
    assert_eq!(
        DbuLength::parse_dbu("42 DBU", DbuScale::FIVE_NANOMETER),
        Ok(DbuLength::new(42, DbuScale::FIVE_NANOMETER))
    );
    assert_eq!(
        DbuLength::parse_dbu("-42", DbuScale::FIVE_NANOMETER),
        Ok(DbuLength::new(-42, DbuScale::FIVE_NANOMETER))
    );
    assert_eq!(
        DbuLength::parse_dbu("0.001 mm", DbuScale::NANOMETER),
        Ok(DbuLength::from_nm(1_000))
    );
    assert_eq!(
        DbuLength::parse_dbu("1 m", DbuScale::NANOMETER),
        Ok(DbuLength::from_nm(1_000_000_000))
    );
    assert_eq!(
        DbuLength::parse_dbu("1000 fm", DbuScale::PICOMETER),
        Ok(DbuLength::from_pm(1))
    );

    // Exact i64::MIN and i64::MAX parsing without overflow.
    assert_eq!(
        DbuLength::parse_dbu("-9223372036854775808 dbu", DbuScale::NANOMETER),
        Ok(DbuLength::from_nm(i64::MIN))
    );
    assert_eq!(
        DbuLength::parse_dbu("9223372036854775807 dbu", DbuScale::NANOMETER),
        Ok(DbuLength::from_nm(i64::MAX))
    );
    assert_eq!(
        DbuLength::parse_dbu("9223372036854775808 dbu", DbuScale::NANOMETER),
        Err(DbuError::Overflow)
    );

    // Off-grid strict rejection.
    assert_eq!(
        DbuLength::parse_dbu("-25.5 nm", DbuScale::NANOMETER),
        Err(DbuError::OffGrid)
    );
    assert_eq!(
        DbuLength::parse_dbu("0.0000000000000000000001 fm", DbuScale::FEMTOMETER),
        Err(DbuError::OffGrid)
    );

    // Case-sensitive SI units and malformed input rejection.
    assert_eq!(
        DbuLength::parse_dbu("140 NM", DbuScale::NANOMETER),
        Err(DbuError::InvalidFormat)
    );
    assert_eq!(
        DbuLength::parse_dbu("", DbuScale::NANOMETER),
        Err(DbuError::InvalidFormat)
    );
    assert_eq!(
        DbuLength::parse_dbu(".", DbuScale::NANOMETER),
        Err(DbuError::InvalidFormat)
    );
    assert_eq!(
        DbuLength::parse_dbu("1.2.3 nm", DbuScale::NANOMETER),
        Err(DbuError::InvalidFormat)
    );

    // Exact tie-breaking across all 5 rounding modes in `parse_dbu_rounded`.
    for (input, nearest, even, floor, ceil, trunc) in [
        ("2.5 nm", 3, 2, 2, 3, 2),
        ("3.5 nm", 4, 4, 3, 4, 3),
        ("-2.5 nm", -3, -2, -3, -2, -2),
        ("-25.5 nm", -26, -26, -26, -25, -25),
        ("-24.5000000000000000000001 nm", -25, -25, -25, -24, -24),
        ("1.5 fm", 1, 0, 0, 1, 0),
    ] {
        let scale = if input.ends_with("fm") {
            DbuScale::from_femtometers(3).unwrap()
        } else {
            DbuScale::NANOMETER
        };

        assert_eq!(
            DbuLength::parse_dbu_rounded(input, scale, Rounding::Nearest),
            Ok(DbuLength::new(nearest, scale))
        );
        assert_eq!(
            DbuLength::parse_dbu_rounded(input, scale, Rounding::NearestEven),
            Ok(DbuLength::new(even, scale))
        );
        assert_eq!(
            DbuLength::parse_dbu_rounded(input, scale, Rounding::Floor),
            Ok(DbuLength::new(floor, scale))
        );
        assert_eq!(
            DbuLength::parse_dbu_rounded(input, scale, Rounding::Ceil),
            Ok(DbuLength::new(ceil, scale))
        );
        assert_eq!(
            DbuLength::parse_dbu_rounded(input, scale, Rounding::TowardZero),
            Ok(DbuLength::new(trunc, scale))
        );
    }

    // Display formatting.
    assert_eq!(format!("{}", DbuLength::from_nm(140)), "140 nm");
    assert_eq!(format!("{}", DbuLength::from_pm(1250)), "1250 pm");
    assert_eq!(
        format!("{}", DbuLength::new(42, DbuScale::FIVE_NANOMETER)),
        "42 dbu"
    );
}

#[test]
fn exact_i128_cross_scale_conversion_and_tie_breaking() {
    let two_nm = DbuScale::from_nanometers(2).unwrap();

    // Exact rescaling without rounding.
    assert_eq!(
        DbuLength::from_nm(140).rescale_exact(DbuScale::PICOMETER),
        Ok(DbuLength::from_pm(140_000))
    );
    assert_eq!(
        DbuLength::from_nm(140).rescale_exact(DbuScale::FIVE_NANOMETER),
        Ok(DbuLength::new(28, DbuScale::FIVE_NANOMETER))
    );
    assert_eq!(
        DbuLength::from_nm(141).rescale_exact(DbuScale::FIVE_NANOMETER),
        Err(DbuError::OffGrid)
    );

    // Exact tie-breaking for 1 nm -> 2 nm grid (half-ticks at odd nm counts).
    for (nm, nearest, even, floor, ceil, trunc) in [
        (5, 3, 2, 2, 3, 2),
        (7, 4, 4, 3, 4, 3),
        (-5, -3, -2, -3, -2, -2),
        (-7, -4, -4, -4, -3, -3),
        (1, 1, 0, 0, 1, 0),
        (-1, -1, 0, -1, 0, 0),
    ] {
        assert_eq!(
            DbuScale::NANOMETER.convert_ticks_rounded(nm, two_nm, Rounding::Nearest),
            Ok(nearest)
        );
        assert_eq!(
            DbuScale::NANOMETER.convert_ticks_rounded(nm, two_nm, Rounding::NearestEven),
            Ok(even)
        );
        assert_eq!(
            DbuScale::NANOMETER.convert_ticks_rounded(nm, two_nm, Rounding::Floor),
            Ok(floor)
        );
        assert_eq!(
            DbuScale::NANOMETER.convert_ticks_rounded(nm, two_nm, Rounding::Ceil),
            Ok(ceil)
        );
        assert_eq!(
            DbuScale::NANOMETER.convert_ticks_rounded(nm, two_nm, Rounding::TowardZero),
            Ok(trunc)
        );
    }

    // Odd denominator (5 nm grid): 12 nm / 5 = 2.4, 13 nm / 5 = 2.6, -12 nm / 5 = -2.4, -13 nm / 5 = -2.6.
    assert_eq!(
        DbuLength::from_nm(12).rescale_rounded(DbuScale::FIVE_NANOMETER, Rounding::Nearest),
        Ok(DbuLength::new(2, DbuScale::FIVE_NANOMETER))
    );
    assert_eq!(
        DbuLength::from_nm(13).rescale_rounded(DbuScale::FIVE_NANOMETER, Rounding::Nearest),
        Ok(DbuLength::new(3, DbuScale::FIVE_NANOMETER))
    );
    assert_eq!(
        DbuLength::from_nm(-12).rescale_rounded(DbuScale::FIVE_NANOMETER, Rounding::Floor),
        Ok(DbuLength::new(-3, DbuScale::FIVE_NANOMETER))
    );
    assert_eq!(
        DbuLength::from_nm(-13).rescale_rounded(DbuScale::FIVE_NANOMETER, Rounding::Ceil),
        Ok(DbuLength::new(-2, DbuScale::FIVE_NANOMETER))
    );
}

#[test]
fn checked_overflow_and_scale_mismatch_handling() {
    let max_nm = DbuLength::from_nm(i64::MAX);
    let min_nm = DbuLength::from_nm(i64::MIN);
    let one_nm = DbuLength::from_nm(1);
    let one_pm = DbuLength::from_pm(1);

    assert_eq!(max_nm.checked_add(one_nm), Err(DbuError::Overflow));
    assert_eq!(min_nm.checked_sub(one_nm), Err(DbuError::Overflow));
    assert_eq!(min_nm.checked_neg(), Err(DbuError::Overflow));
    assert_eq!(min_nm.checked_abs(), Err(DbuError::Overflow));
    assert_eq!(max_nm.checked_mul_scalar(2), Err(DbuError::Overflow));
    assert_eq!(one_nm.checked_div_scalar(0), Err(DbuError::Overflow));
    assert_eq!(min_nm.checked_div_scalar(-1), Err(DbuError::Overflow));
    assert_eq!(
        max_nm.rescale_exact(DbuScale::PICOMETER),
        Err(DbuError::Overflow)
    );

    assert_eq!(
        one_nm.checked_add(one_pm),
        Err(DbuError::ScaleMismatch {
            expected: DbuScale::NANOMETER,
            actual: DbuScale::PICOMETER,
        })
    );

    // `i64::MAX * i64::MAX` fits cleanly into `i128` `DbuArea`.
    let huge_area = max_nm.checked_area(max_nm).unwrap();

    assert_eq!(
        huge_area.ticks_sq(),
        i128::from(i64::MAX) * i128::from(i64::MAX)
    );
    assert_eq!(huge_area.scale(), DbuScale::NANOMETER);

    // Area overflow and round-trip checks.
    let max_area = DbuArea::new(i128::MAX, DbuScale::NANOMETER);
    let min_area = DbuArea::new(i128::MIN, DbuScale::NANOMETER);

    assert_eq!(
        max_area.checked_add(DbuArea::new(1, DbuScale::NANOMETER)),
        Err(DbuError::Overflow)
    );
    assert_eq!(min_area.checked_abs(), Err(DbuError::Overflow));

    let gate_area = DbuLength::from_nm(140)
        .checked_area(DbuLength::from_nm(280))
        .unwrap();

    assert_eq!(gate_area.ticks_sq(), 39_200);
    assert_eq!(gate_area.to_area(), 39_200.0 * square_nanometer);
    assert_eq!(
        DbuArea::from_area_rounded(gate_area.to_area(), DbuScale::NANOMETER, Rounding::Nearest),
        Ok(gate_area)
    );
    assert_eq!(
        DbuArea::from_area_rounded(
            Area::from_si(f64::NAN),
            DbuScale::NANOMETER,
            Rounding::Nearest
        ),
        Err(DbuError::NonFinite)
    );
}

#[test]
fn orient2d_extreme_coordinates_dbu_box_and_polygon_area() {
    let scale = DbuScale::NANOMETER;

    // Extreme 10^15 coordinates where naive `f64` orientation fails catastrophically:
    // `(0, 0) -> (10^15, 10^15)` vs `(10^15 + 1, 10^15)`: exact determinant is `-10^15` (CW),
    // while in `f64` `10^15 + 1` loses precision in products `(10^30)`.
    let big: i64 = 1_000_000_000_000_000;
    let p0 = DbuCoord::new(0, 0, scale);
    let p1 = DbuCoord::new(big, big, scale);
    let p2_cw = DbuCoord::new(big + 1, big, scale);
    let p2_ccw = DbuCoord::new(big, big + 1, scale);
    let p2_collinear = DbuCoord::new(big, big, scale);

    assert_eq!(
        DbuCoord::orient2d_exact(p0, p1, p2_cw),
        Ok(-i128::from(big))
    );
    assert_eq!(
        DbuCoord::orient2d_exact(p0, p1, p2_ccw),
        Ok(i128::from(big))
    );
    assert_eq!(DbuCoord::orient2d_exact(p0, p1, p2_collinear), Ok(0));

    // Coordinate translation, delta, Manhattan and squared Euclidean distance.
    let a = DbuCoord::new(100, 200, scale);
    let b = a
        .checked_translate(DbuLength::from_nm(30), DbuLength::from_nm(-40))
        .unwrap();

    assert_eq!(b, DbuCoord::new(130, 160, scale));
    assert_eq!(
        b.checked_delta(a),
        Ok((DbuLength::from_nm(30), DbuLength::from_nm(-40)))
    );
    assert_eq!(a.manhattan_distance(b), Ok(DbuLength::from_nm(70)));
    assert_eq!(a.squared_distance_dbu2(b), Ok(2_500));

    let (bx_len, by_len) = b.to_lengths();

    assert_eq!(
        DbuCoord::from_lengths_rounded(bx_len, by_len, scale, Rounding::Nearest),
        Ok(b)
    );

    // Axis-aligned DbuBox operations.
    let box_a = DbuBox::from_coords(0, 0, 100, 200, scale).unwrap();
    let box_b = DbuBox::from_coords(50, 150, 250, 300, scale).unwrap();
    let box_disjoint = DbuBox::from_coords(300, 300, 400, 400, scale).unwrap();

    assert_eq!(
        DbuBox::from_coords(10, 0, 5, 10, scale),
        Err(DbuError::InvalidBounds)
    );
    assert_eq!(box_a.width(), Ok(DbuLength::from_nm(100)));
    assert_eq!(box_a.height(), Ok(DbuLength::from_nm(200)));
    assert_eq!(box_a.area(), Ok(DbuArea::new(20_000, scale)));
    assert_eq!(box_a.contains(DbuCoord::new(50, 100, scale)), Ok(true));
    assert_eq!(box_a.contains(DbuCoord::new(101, 100, scale)), Ok(false));
    assert_eq!(box_a.intersects(box_b), Ok(true));
    assert_eq!(box_a.intersects(box_disjoint), Ok(false));
    assert_eq!(
        box_a.union(box_b),
        Ok(DbuBox::from_coords(0, 0, 250, 300, scale).unwrap())
    );
    assert_eq!(
        box_a.intersection(box_b),
        Ok(Some(DbuBox::from_coords(50, 150, 100, 200, scale).unwrap()))
    );
    assert_eq!(box_a.intersection(box_disjoint), Ok(None));

    let expanded = box_a.checked_expand(DbuLength::from_nm(15)).unwrap();

    assert_eq!(
        expanded,
        DbuBox::from_coords(-15, -15, 115, 215, scale).unwrap()
    );
    assert_eq!(
        box_a.checked_expand(DbuLength::from_nm(-60)),
        Err(DbuError::InvalidBounds)
    );

    // Exact polygon signed double area and physical Area (L-shaped rectilinear mask polygon).
    let l_poly = [
        DbuCoord::new(0, 0, scale),
        DbuCoord::new(200, 0, scale),
        DbuCoord::new(200, 50, scale),
        DbuCoord::new(50, 50, scale),
        DbuCoord::new(50, 150, scale),
        DbuCoord::new(0, 150, scale),
    ];

    // Area = 200*50 + 50*100 = 15_000 nm^2 => signed double area = +30_000.
    assert_eq!(polygon_signed_double_area_exact(&l_poly), Ok(30_000));
    assert_eq!(polygon_area_exact(&l_poly), Ok(15_000.0 * square_nanometer));

    // Reversed winding gives negative signed double area, identical unsigned physical area.
    let mut l_poly_cw = l_poly;
    l_poly_cw.reverse();

    assert_eq!(polygon_signed_double_area_exact(&l_poly_cw), Ok(-30_000));
    assert_eq!(
        polygon_area_exact(&l_poly_cw),
        Ok(15_000.0 * square_nanometer)
    );

    // Half-integer triangle area (0.5 nm^2) is preserved without integer truncation.
    let unit_tri = [
        DbuCoord::new(0, 0, scale),
        DbuCoord::new(1, 0, scale),
        DbuCoord::new(0, 1, scale),
    ];

    assert_eq!(polygon_signed_double_area_exact(&unit_tri), Ok(1));
    assert_eq!(polygon_area_exact(&unit_tri), Ok(0.5 * square_nanometer));

    // Reject < 3 vertices and mixed scales.
    assert_eq!(
        polygon_signed_double_area_exact(&l_poly[..2]),
        Err(DbuError::InvalidBounds)
    );

    let mixed_poly = [
        DbuCoord::new(0, 0, DbuScale::NANOMETER),
        DbuCoord::new(10, 0, DbuScale::NANOMETER),
        DbuCoord::new(0, 10, DbuScale::PICOMETER),
    ];

    assert_eq!(
        polygon_signed_double_area_exact(&mixed_poly),
        Err(DbuError::ScaleMismatch {
            expected: DbuScale::NANOMETER,
            actual: DbuScale::PICOMETER,
        })
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_json_roundtrips_and_invariant_validation() {
    let scale = DbuScale::FIVE_NANOMETER;
    let len = DbuLength::new(140, scale);
    let area = DbuArea::new(19_600, scale);
    let coord = DbuCoord::new(-500, 1_250, scale);
    let bbox = DbuBox::from_coords(-100, -200, 300, 400, scale).unwrap();

    let scale_json = serde_json::to_string(&scale).unwrap();
    let len_json = serde_json::to_string(&len).unwrap();
    let area_json = serde_json::to_string(&area).unwrap();
    let coord_json = serde_json::to_string(&coord).unwrap();
    let box_json = serde_json::to_string(&bbox).unwrap();

    assert_eq!(
        serde_json::from_str::<DbuScale>(&scale_json).unwrap(),
        scale
    );
    assert_eq!(serde_json::from_str::<DbuLength>(&len_json).unwrap(), len);
    assert_eq!(serde_json::from_str::<DbuArea>(&area_json).unwrap(), area);
    assert_eq!(
        serde_json::from_str::<DbuCoord>(&coord_json).unwrap(),
        coord
    );
    assert_eq!(serde_json::from_str::<DbuBox>(&box_json).unwrap(), bbox);

    // Zero femtometer scale and inverted box bounds must fail deserialization.
    assert!(serde_json::from_str::<DbuScale>(r#"{"fm_per_dbu":0}"#).is_err());
    assert!(
        serde_json::from_str::<DbuBox>(
            r#"{"min_x":10,"min_y":0,"max_x":5,"max_y":10,"scale":{"fm_per_dbu":1000000}}"#
        )
        .is_err()
    );
}
