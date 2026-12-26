//! Integration tests for norms and scans.

use thaum::ShapeError;
use thaum_simd::{axpy_into, clamp_into, max_abs, norm_l2, prefix_sum_into, sum_abs};

#[test]
fn axpy_into_heterogeneous_units_f64() {
    use thaum::f64::*;

    // ElectricalConductance * Voltage + Current -> Current
    let g = 250.0 * millisiemens;
    let voltages = [4.0 * volt, 8.0 * volt, -12.0 * volt, 0.0 * volt];
    let bias = [0.5 * ampere, 1.0 * ampere, 5.0 * ampere, -0.25 * ampere];
    let mut currents = [Current::ZERO; 4];

    axpy_into(g, &voltages, &bias, &mut currents).unwrap();

    assert_eq!(
        currents,
        [1.5 * ampere, 3.0 * ampere, 2.0 * ampere, -0.25 * ampere]
    );

    // Frequency * Length + Velocity -> Velocity
    let freq = 2.0 * hertz;
    let wavelengths = [3.0 * meter, 5.0 * meter, -1.5 * meter];
    let drift = [
        1.0 * meter_per_second,
        -2.0 * meter_per_second,
        4.0 * meter_per_second,
    ];
    let mut velocities = [Velocity::ZERO; 3];

    axpy_into(freq, &wavelengths, &drift, &mut velocities).unwrap();

    assert_eq!(
        velocities,
        [
            7.0 * meter_per_second,
            8.0 * meter_per_second,
            1.0 * meter_per_second,
        ]
    );

    // Frequency * Time + Number -> Number
    let times = [0.25 * second, 0.5 * second];
    let phase0 = [Number::from(1.0), Number::from(-0.5)];
    let mut cycles = [Number::ZERO; 2];

    axpy_into(4.0 * hertz, &times, &phase0, &mut cycles).unwrap();

    assert_eq!(cycles, [Number::from(2.0), Number::from(1.5)]);

    // Dimensionless f64 * Voltage + Voltage -> Voltage
    let v_in = [2.0 * volt, -4.0 * volt, 0.5 * volt];
    let v_offset = [1.0 * volt, 3.0 * volt, -0.25 * volt];
    let mut v_out = [Voltage::ZERO; 3];

    axpy_into(2.5_f64, &v_in, &v_offset, &mut v_out).unwrap();

    assert_eq!(v_out, [6.0 * volt, -7.0 * volt, 1.0 * volt]);

    // Empty slices succeed with no writes.
    let mut empty: [Voltage; 0] = [];
    axpy_into(2.0_f64, &[] as &[Voltage], &[], &mut empty).unwrap();
}

#[test]
fn axpy_into_heterogeneous_units_f32() {
    use thaum::f32::*;

    // ElectricalConductance * Voltage + Current -> Current
    let g = 0.25_f32 * siemens;
    let voltages = [4.0_f32 * volt, 8.0_f32 * volt, -12.0_f32 * volt];
    let bias = [0.5_f32 * ampere, 1.0_f32 * ampere, 5.0_f32 * ampere];
    let mut currents = [Current::ZERO; 3];

    axpy_into(g, &voltages, &bias, &mut currents).unwrap();

    assert_eq!(
        currents,
        [1.5_f32 * ampere, 3.0_f32 * ampere, 2.0_f32 * ampere]
    );

    // Frequency * Length + Velocity -> Velocity
    let freq = 2.0_f32 * hertz;
    let lengths = [3.0_f32 * meter, -1.5_f32 * meter];
    let drift = [1.0_f32 * meter_per_second, 4.0_f32 * meter_per_second];
    let mut velocities = [Velocity::ZERO; 2];

    axpy_into(freq, &lengths, &drift, &mut velocities).unwrap();

    assert_eq!(
        velocities,
        [7.0_f32 * meter_per_second, 1.0_f32 * meter_per_second]
    );

    // Dimensionless f32 * Voltage + Voltage -> Voltage
    let v_in = [2.0_f32 * volt, -4.0_f32 * volt];
    let v_offset = [1.0_f32 * volt, 3.0_f32 * volt];
    let mut v_out = [Voltage::ZERO; 2];

    axpy_into(2.5_f32, &v_in, &v_offset, &mut v_out).unwrap();

    assert_eq!(v_out, [6.0_f32 * volt, -7.0_f32 * volt]);
}

#[test]
fn axpy_into_length_mismatch_is_atomic() {
    use thaum::f64::*;

    let g = 0.5 * siemens;
    let x = [2.0 * volt, 4.0 * volt];
    let y_short = [1.0 * ampere];
    let y_ok = [1.0 * ampere, 2.0 * ampere];
    let sentinel = [99.0 * ampere, -99.0 * ampere];
    let mut out = sentinel;

    let err_xy = axpy_into(g, &x, &y_short, &mut out);

    assert_eq!(
        err_xy,
        Err(ShapeError::LengthMismatch {
            expected: 2,
            actual: 1,
        })
    );
    assert_eq!(out, sentinel);

    let mut out_long = [99.0 * ampere, -99.0 * ampere, 42.0 * ampere];
    let sentinel_long = out_long;

    let err_out = axpy_into(g, &x, &y_ok, &mut out_long);

    assert_eq!(
        err_out,
        Err(ShapeError::LengthMismatch {
            expected: 2,
            actual: 3,
        })
    );
    assert_eq!(out_long, sentinel_long);
}

#[test]
fn prefix_sum_into_compensated_f64_and_f32() {
    {
        use thaum::f64::*;

        let steps = [1e16 * meter, 1.0 * meter, -1e16 * meter, 2.0 * meter];
        let mut totals = [Length::ZERO; 4];

        prefix_sum_into(&steps, &mut totals).unwrap();

        assert_eq!(
            totals,
            [1e16 * meter, 1e16 * meter, 1.0 * meter, 3.0 * meter]
        );

        let mixed = [1.5 * volt, -0.5 * volt, 2.0 * volt, -4.0 * volt, 1.0 * volt];
        let mut scan = [Voltage::ZERO; 5];

        prefix_sum_into(&mixed, &mut scan).unwrap();

        assert_eq!(
            scan,
            [1.5 * volt, 1.0 * volt, 3.0 * volt, -1.0 * volt, 0.0 * volt]
        );

        let mut empty: [Length; 0] = [];
        prefix_sum_into(&[] as &[Length], &mut empty).unwrap();
    }

    {
        use thaum::f32::*;

        let steps = [
            1e8_f32 * meter,
            1.0_f32 * meter,
            -1e8_f32 * meter,
            2.0_f32 * meter,
        ];
        let mut totals = [Length::ZERO; 4];

        prefix_sum_into(&steps, &mut totals).unwrap();

        assert_eq!(
            totals,
            [
                1e8_f32 * meter,
                1e8_f32 * meter,
                1.0_f32 * meter,
                3.0_f32 * meter,
            ]
        );

        let mut empty: [Length; 0] = [];
        prefix_sum_into(&[] as &[Length], &mut empty).unwrap();
    }
}

#[test]
fn prefix_sum_into_non_finite_and_mismatch_atomicity() {
    use thaum::f64::*;

    let with_inf = [2.0 * meter, f64::INFINITY * meter, 3.0 * meter];
    let mut dst_inf = [Length::ZERO; 3];

    prefix_sum_into(&with_inf, &mut dst_inf).unwrap();

    assert_eq!(dst_inf[0], 2.0 * meter);
    assert_eq!(dst_inf[1], f64::INFINITY * meter);
    assert_eq!(dst_inf[2], f64::INFINITY * meter);

    let with_nan = [1.0 * meter, f64::NAN * meter, 5.0 * meter];
    let mut dst_nan = [Length::ZERO; 3];

    prefix_sum_into(&with_nan, &mut dst_nan).unwrap();

    assert_eq!(dst_nan[0], 1.0 * meter);
    assert!(dst_nan[1].is_nan());
    assert!(dst_nan[2].is_nan());

    let src = [1.0 * meter, 2.0 * meter, 3.0 * meter];
    let sentinel = [77.0 * meter, -77.0 * meter];
    let mut dst = sentinel;

    let err = prefix_sum_into(&src, &mut dst);

    assert_eq!(
        err,
        Err(ShapeError::LengthMismatch {
            expected: 3,
            actual: 2,
        })
    );
    assert_eq!(dst, sentinel);
}

#[test]
fn sum_abs_and_max_abs_f64_and_f32() {
    {
        use thaum::f64::*;

        // Empty slices
        assert_eq!(sum_abs::<Length>(&[]), Length::ZERO);
        assert_eq!(max_abs::<Length>(&[]), None);

        // Signed quantities + compensated absorption recovery
        let values = [-2.5 * meter, 1.5 * meter, -4.0 * meter, 0.5 * meter];

        assert_eq!(sum_abs(&values), 8.5 * meter);
        assert_eq!(max_abs(&values), Some(4.0 * meter));

        let absorbed = [
            -1e16 * meter,
            1.0 * meter,
            -1.0 * meter,
            1.0 * meter,
            -1.0 * meter,
        ];

        assert_eq!(sum_abs(&absorbed), (1e16 + 4.0) * meter);
        assert_eq!(max_abs(&absorbed), Some(1e16 * meter));

        // Signed zeros become +0.0
        let neg_zeros = [-0.0 * volt, -0.0 * volt];

        assert_eq!(sum_abs(&neg_zeros).to_bits(), 0_u64);
        assert_eq!(max_abs(&neg_zeros).unwrap().to_bits(), 0_u64);

        // NaN and Infinity semantics
        let mixed_nan = [f64::NAN * volt, -5.0 * volt, f64::NAN * volt, 2.0 * volt];

        assert!(sum_abs(&mixed_nan).is_nan());
        assert_eq!(max_abs(&mixed_nan), Some(5.0 * volt));

        let all_nan = [f64::NAN * volt, f64::NAN * volt];

        assert!(sum_abs(&all_nan).is_nan());
        assert!(max_abs(&all_nan).unwrap().is_nan());

        let inf_and_nan = [f64::NAN * volt, f64::NEG_INFINITY * volt];

        assert!(sum_abs(&inf_and_nan).is_nan());
        assert_eq!(max_abs(&inf_and_nan), Some(f64::INFINITY * volt));

        let only_inf = [1.0 * volt, f64::NEG_INFINITY * volt];

        assert_eq!(sum_abs(&only_inf), f64::INFINITY * volt);
        assert_eq!(max_abs(&only_inf), Some(f64::INFINITY * volt));
    }

    {
        use thaum::f32::*;

        assert_eq!(sum_abs::<Current>(&[]), Current::ZERO);
        assert_eq!(max_abs::<Current>(&[]), None);

        let values = [-3.0_f32 * ampere, 1.5_f32 * ampere, -4.5_f32 * ampere];

        assert_eq!(sum_abs(&values), 9.0_f32 * ampere);
        assert_eq!(max_abs(&values), Some(4.5_f32 * ampere));

        let absorbed = [
            -1e8_f32 * meter,
            2.0_f32 * meter,
            -2.0_f32 * meter,
            2.0_f32 * meter,
            -2.0_f32 * meter,
        ];

        assert_eq!(sum_abs(&absorbed), (1e8_f32 + 8.0_f32) * meter);

        let mixed_nan = [f32::NAN * second, -7.0_f32 * second, 3.0_f32 * second];

        assert!(sum_abs(&mixed_nan).is_nan());
        assert_eq!(max_abs(&mixed_nan), Some(7.0_f32 * second));

        let all_nan = [f32::NAN * second];

        assert!(max_abs(&all_nan).unwrap().is_nan());
    }
}

#[test]
fn norm_l2_pythagorean_extremes_and_specials_f64() {
    use thaum::f64::*;

    // Empty and zero slices
    assert_eq!(norm_l2::<Length>(&[]), Length::ZERO);
    assert_eq!(norm_l2(&[-0.0 * meter, -0.0 * meter]).to_bits(), 0_u64);

    // Pythagorean triples
    assert_eq!(norm_l2(&[3.0 * meter, 4.0 * meter]), 5.0 * meter);
    assert_eq!(norm_l2(&[-3.0 * meter, -4.0 * meter]), 5.0 * meter);

    let triple_5_12 = norm_l2(&[5.0 * meter, -12.0 * meter]).in_unit(meter);

    assert!((triple_5_12 - 13.0).abs() <= 2.0 * f64::EPSILON * 13.0);

    // Extreme magnitudes: no overflow at 1e200, no underflow at 1e-200
    let huge = norm_l2(&[3.0e200 * volt, -4.0e200 * volt]);

    assert!(huge.is_finite());
    assert!((huge.in_unit(volt) / 5.0e200 - 1.0).abs() <= 2.0 * f64::EPSILON);

    let huge_pair = norm_l2(&[1.0e200 * volt, 1.0e200 * volt]);

    assert!(huge_pair.is_finite());
    assert!(
        (huge_pair.in_unit(volt) / (core::f64::consts::SQRT_2 * 1.0e200) - 1.0).abs()
            <= 2.0 * f64::EPSILON
    );

    let tiny = norm_l2(&[3.0e-200 * ampere, 4.0e-200 * ampere]);

    assert!(tiny.is_finite());
    assert!((tiny.in_unit(ampere) / 5.0e-200 - 1.0).abs() <= 2.0 * f64::EPSILON);

    let tiny_pair = norm_l2(&[1.0e-200 * ampere, -1.0e-200 * ampere]);

    assert!(tiny_pair.is_finite());
    assert!(
        (tiny_pair.in_unit(ampere) / (core::f64::consts::SQRT_2 * 1.0e-200) - 1.0).abs()
            <= 2.0 * f64::EPSILON
    );

    // Subnormal preservation
    let subnormal = f64::from_bits(1) * meter;

    assert_eq!(norm_l2(&[subnormal]), subnormal);

    // Compensated accumulation retains small squared terms next to 1.0
    let mut compensated_input = [1e-8 * meter; 101];
    compensated_input[0] = 1.0 * meter;

    let comp_norm = norm_l2(&compensated_input).in_unit(meter);
    let expected = (1.0_f64 + 100.0 * 1e-16).sqrt();

    assert!(comp_norm > 1.0);
    assert!((comp_norm - expected).abs() <= 2.0 * f64::EPSILON);

    // NaN takes precedence over infinity regardless of element order
    assert!(norm_l2(&[f64::NAN * volt]).is_nan());
    assert!(norm_l2(&[1.0 * volt, f64::NAN * volt]).is_nan());
    assert!(norm_l2(&[f64::INFINITY * volt, f64::NAN * volt]).is_nan());
    assert!(norm_l2(&[f64::NAN * volt, f64::NEG_INFINITY * volt]).is_nan());

    // Infinity without NaN returns +inf
    assert_eq!(
        norm_l2(&[1.0 * volt, f64::NEG_INFINITY * volt]),
        f64::INFINITY * volt
    );
    assert_eq!(
        norm_l2(&[f64::INFINITY * volt, 2.0 * volt]),
        f64::INFINITY * volt
    );
}

#[test]
fn norm_l2_pythagorean_extremes_and_specials_f32() {
    use thaum::f32::*;

    assert_eq!(norm_l2::<Length>(&[]), Length::ZERO);
    assert_eq!(norm_l2(&[-0.0_f32 * meter]).to_bits(), 0_u32);
    assert_eq!(
        norm_l2(&[3.0_f32 * meter, 4.0_f32 * meter]),
        5.0_f32 * meter
    );

    // Extreme f32 magnitudes: no overflow at 1e30, no underflow at 1e-30
    let huge = norm_l2(&[3.0e30_f32 * meter, 4.0e30_f32 * meter]);

    assert!(huge.is_finite());
    assert!((huge.in_unit(meter) / 5.0e30_f32 - 1.0_f32).abs() <= 2.0 * f32::EPSILON);

    let huge_pair = norm_l2(&[1.0e30_f32 * meter, -1.0e30_f32 * meter]);

    assert!(huge_pair.is_finite());
    assert!(
        (huge_pair.in_unit(meter) / (core::f32::consts::SQRT_2 * 1.0e30_f32) - 1.0_f32).abs()
            <= 2.0 * f32::EPSILON
    );

    let tiny = norm_l2(&[3.0e-30_f32 * second, -4.0e-30_f32 * second]);

    assert!(tiny.is_finite());
    assert!((tiny.in_unit(second) / 5.0e-30_f32 - 1.0_f32).abs() <= 2.0 * f32::EPSILON);

    let tiny_pair = norm_l2(&[1.0e-30_f32 * second, 1.0e-30_f32 * second]);

    assert!(tiny_pair.is_finite());
    assert!(
        (tiny_pair.in_unit(second) / (core::f32::consts::SQRT_2 * 1.0e-30_f32) - 1.0_f32).abs()
            <= 2.0 * f32::EPSILON
    );

    // Subnormal preservation
    let subnormal = f32::from_bits(1) * second;

    assert_eq!(norm_l2(&[subnormal]), subnormal);

    // NaN and Infinity
    assert!(norm_l2(&[f32::INFINITY * meter, f32::NAN * meter]).is_nan());
    assert_eq!(
        norm_l2(&[1.0_f32 * meter, f32::NEG_INFINITY * meter]),
        f32::INFINITY * meter
    );
}

#[test]
fn clamp_into_linear_quantities_f64_and_f32() {
    {
        use thaum::f64::*;

        let voltages = [
            f64::NEG_INFINITY * volt,
            -5.0 * volt,
            0.0 * volt,
            2.5 * volt,
            5.0 * volt,
            12.0 * volt,
            f64::INFINITY * volt,
            f64::NAN * volt,
        ];
        let mut clamped = [Voltage::ZERO; 8];

        clamp_into(&voltages, 0.0 * volt, 5.0 * volt, &mut clamped).unwrap();

        assert_eq!(
            clamped[..7],
            [
                0.0 * volt,
                0.0 * volt,
                0.0 * volt,
                2.5 * volt,
                5.0 * volt,
                5.0 * volt,
                5.0 * volt,
            ]
        );
        assert!(clamped[7].is_nan());

        let lengths = [-200.0 * millimeter, 50.0 * millimeter, 2.0 * meter];
        let mut clamped_len = [Length::ZERO; 3];

        clamp_into(&lengths, 0.0 * meter, 1.0 * meter, &mut clamped_len).unwrap();

        assert_eq!(clamped_len, [0.0 * meter, 50.0 * millimeter, 1.0 * meter]);

        let mut empty: [Length; 0] = [];
        clamp_into(&[] as &[Length], 0.0 * meter, 1.0 * meter, &mut empty).unwrap();
    }

    {
        use thaum::f32::*;

        let voltages = [
            -2.0_f32 * volt,
            0.5_f32 * volt,
            3.3_f32 * volt,
            5.0_f32 * volt,
            f32::NAN * volt,
        ];
        let mut clamped = [Voltage::ZERO; 5];

        clamp_into(&voltages, 0.0_f32 * volt, 3.3_f32 * volt, &mut clamped).unwrap();

        assert_eq!(
            clamped[..4],
            [
                0.0_f32 * volt,
                0.5_f32 * volt,
                3.3_f32 * volt,
                3.3_f32 * volt
            ]
        );
        assert!(clamped[4].is_nan());

        let lengths = [-1.0_f32 * meter, 0.25_f32 * meter, 4.0_f32 * meter];
        let mut clamped_len = [Length::ZERO; 3];

        clamp_into(&lengths, 0.0_f32 * meter, 1.0_f32 * meter, &mut clamped_len).unwrap();

        assert_eq!(
            clamped_len,
            [0.0_f32 * meter, 0.25_f32 * meter, 1.0_f32 * meter]
        );
    }
}

#[test]
fn clamp_into_affine_temperature_f64_and_f32() {
    {
        use thaum::f64::*;

        let temps = [
            celsius.at(-40.0),
            celsius.at(0.0),
            celsius.at(25.0),
            celsius.at(100.0),
            celsius.at(150.0),
            celsius.at(f64::NAN),
        ];
        let mut clamped = [kelvin.at(0.0); 6];

        clamp_into(&temps, celsius.at(0.0), celsius.at(100.0), &mut clamped).unwrap();

        assert_eq!(
            clamped[..5],
            [
                celsius.at(0.0),
                celsius.at(0.0),
                celsius.at(25.0),
                celsius.at(100.0),
                celsius.at(100.0),
            ]
        );
        assert!(clamped[5].is_nan());
    }

    {
        use thaum::f32::*;

        let temps = [
            celsius.at(-20.0_f32),
            celsius.at(20.0_f32),
            celsius.at(110.0_f32),
            celsius.at(f32::NAN),
        ];
        let mut clamped = [kelvin.at(0.0_f32); 4];

        clamp_into(
            &temps,
            celsius.at(0.0_f32),
            celsius.at(85.0_f32),
            &mut clamped,
        )
        .unwrap();

        assert_eq!(
            clamped[..3],
            [
                celsius.at(0.0_f32),
                celsius.at(20.0_f32),
                celsius.at(85.0_f32),
            ]
        );
        assert!(clamped[3].is_nan());
    }
}

#[test]
fn clamp_into_mismatch_is_atomic() {
    use thaum::f64::*;

    let src = [1.0 * volt, 2.0 * volt, 3.0 * volt];
    let sentinel = [42.0 * volt, -42.0 * volt];
    let mut dst = sentinel;

    // Even with inverted bounds, length mismatch is reported before checking bounds or writing.
    let err = clamp_into(&src, 5.0 * volt, 0.0 * volt, &mut dst);

    assert_eq!(
        err,
        Err(ShapeError::LengthMismatch {
            expected: 3,
            actual: 2,
        })
    );
    assert_eq!(dst, sentinel);
}

#[test]
#[should_panic(expected = "clamp bounds must satisfy min <= max")]
fn clamp_into_panics_on_inverted_bounds() {
    use thaum::f64::*;

    let src = [1.0 * volt];
    let mut dst = [Voltage::ZERO];

    let _ = clamp_into(&src, 5.0 * volt, 1.0 * volt, &mut dst);
}

#[test]
#[should_panic(expected = "clamp bounds must satisfy min <= max")]
fn clamp_into_panics_on_nan_bound() {
    use thaum::f64::*;

    let src = [celsius.at(25.0)];
    let mut dst = [kelvin.at(0.0)];

    let _ = clamp_into(&src, celsius.at(f64::NAN), celsius.at(100.0), &mut dst);
}
