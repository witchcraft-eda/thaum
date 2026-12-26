//! Integration tests for simd reductions.

use thaum::ShapeError;
use thaum::accumulation::{BlockedNeumaier, Neumaier, SumExt};
use thaum::f64::imperial::{degree_fahrenheit, inch};
use thaum::f64::*;
#[cfg(feature = "dot")]
use thaum_arrays::{QuantityVectorViewExt, VectorView};
use thaum_simd as simd;

fn ulp_distance_f64(a: f64, b: f64) -> u64 {
    assert!(a.is_finite() && b.is_finite());
    if a == b {
        return 0;
    }
    let to_ordered = |x: f64| -> i64 {
        let bits = x.to_bits() as i64;
        if bits < 0 { i64::MIN ^ bits } else { bits }
    };
    to_ordered(a).abs_diff(to_ordered(b))
}

fn ulp_distance_f32(a: f32, b: f32) -> u32 {
    assert!(a.is_finite() && b.is_finite());
    if a == b {
        return 0;
    }
    let to_ordered = |x: f32| -> i32 {
        let bits = x.to_bits() as i32;
        if bits < 0 { i32::MIN ^ bits } else { bits }
    };
    to_ordered(a).abs_diff(to_ordered(b))
}

#[test]
fn simd_unit_slice_conversions_are_bit_identical_to_scalar_conversions() {
    for len in [0usize, 1, 2, 3, 4, 7, 16, 35, 129] {
        let lengths: Vec<Length> = (0..len)
            .map(|i| ((i as f64) * 1.375 - 19.25) * millimeter)
            .collect();

        // Sub-unit exact power-of-10 (`inv_scale = Some(1000.0)`), super-unit (`kilometer`),
        // and non-decimal (`inch = 0.0254 m`).
        for unit in [
            millimeter.erase(),
            micrometer.erase(),
            kilometer.erase(),
            inch.erase(),
        ] {
            let mut out = vec![0.0_f64; len];
            simd::to_unit_slice(&lengths, unit, &mut out).unwrap();
            for (i, (&q, &actual)) in lengths.iter().zip(&out).enumerate() {
                let expected = q.in_unit(unit);
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "to_unit_slice bit mismatch at len={len} i={i}"
                );
            }

            let mut roundtrip = vec![Length::ZERO; len];
            simd::from_unit_slice(&out, unit, &mut roundtrip).unwrap();
            for (i, (&raw, &q_rt)) in out.iter().zip(&roundtrip).enumerate() {
                let expected = raw * unit;
                assert_eq!(
                    q_rt.in_unit(meter).to_bits(),
                    expected.in_unit(meter).to_bits(),
                    "from_unit_slice bit mismatch at len={len} i={i}"
                );
            }
        }
    }

    // Mismatched output slice length returns ShapeError::LengthMismatch without writing.
    let src = [1.0 * meter, 2.0 * meter];
    let mut bad_out = [0.0; 3];
    assert_eq!(
        simd::to_unit_slice(&src, millimeter, &mut bad_out),
        Err(ShapeError::LengthMismatch {
            expected: 2,
            actual: 3,
        })
    );

    // Single-precision `f32` bit parity with scalar `.in_unit` and `* unit`:
    {
        use thaum::f32 as u32_ns;
        let caps: Vec<u32_ns::Capacitance> = (0..31)
            .map(|i| ((i as f32) * 2.5 + 0.125) * u32_ns::picofarad)
            .collect();
        let vec_pf = simd::to_unit_vec(&caps, u32_ns::picofarad);
        for (q, actual) in caps.iter().zip(&vec_pf) {
            assert_eq!(actual.to_bits(), q.in_unit(u32_ns::picofarad).to_bits());
        }
        let rebuilt = simd::from_unit_vec(&vec_pf, u32_ns::picofarad);
        for (raw, q) in vec_pf.iter().zip(&rebuilt) {
            assert_eq!(
                q.in_unit(u32_ns::farad).to_bits(),
                (*raw * u32_ns::picofarad).in_unit(u32_ns::farad).to_bits()
            );
        }
    }
}

#[test]
fn simd_affine_kelvin_celsius_conversions_match_scalar_temperature_exactly() {
    let readings_c: Vec<f64> = (-50..=85).map(|i| (i as f64) * 1.25 + 0.15).collect();
    let mut temps = vec![kelvin.at(0.0); readings_c.len()];
    simd::temperatures_from_celsius_slice(&readings_c, &mut temps).unwrap();

    for (&c, &t) in readings_c.iter().zip(&temps) {
        let expected = celsius.at(c);
        assert_eq!(
            t.in_unit(kelvin).to_bits(),
            expected.in_unit(kelvin).to_bits()
        );
    }

    let mut recovered_c = vec![0.0_f64; temps.len()];
    simd::temperatures_to_celsius_slice(&temps, &mut recovered_c).unwrap();
    for (&t, &c_out) in temps.iter().zip(&recovered_c) {
        assert_eq!(c_out.to_bits(), t.in_unit(celsius).to_bits());
    }

    let mut k_slice = vec![0.0_f64; readings_c.len()];
    let mut c_round = vec![0.0_f64; readings_c.len()];
    simd::celsius_to_kelvin_slice(&readings_c, &mut k_slice).unwrap();
    simd::kelvin_to_celsius_slice(&k_slice, &mut c_round).unwrap();
    for (&orig, &rt) in readings_c.iter().zip(&c_round) {
        assert!((orig - rt).abs() <= 1e-12);
    }

    // f32 Temperature parity (widening through f64 offset 273.15):
    {
        use thaum::f32 as u32_ns;
        let c32: Vec<f32> = (-20..25).map(|i| (i as f32) * 3.1 - 0.35).collect();
        let mut t32 = vec![u32_ns::kelvin.at(0.0); c32.len()];
        simd::temperatures_from_unit_slice(&c32, u32_ns::celsius, &mut t32).unwrap();
        let mut out32 = vec![0.0_f32; c32.len()];
        simd::temperatures_to_unit_slice(&t32, u32_ns::celsius, &mut out32).unwrap();
        for ((&c, &t), &o) in c32.iter().zip(&t32).zip(&out32) {
            assert_eq!(
                t.in_unit(u32_ns::kelvin).to_bits(),
                u32_ns::celsius.at(c).in_unit(u32_ns::kelvin).to_bits()
            );
            assert_eq!(o.to_bits(), t.in_unit(u32_ns::celsius).to_bits());
        }
    }
}

#[test]
fn simd_all_finite_and_min_max_preserve_exact_nan_and_float_classification_rules() {
    let empty: &[Voltage] = &[];
    assert!(simd::all_finite(empty));
    assert_eq!(simd::min_max(empty), None);

    // Finite values across non-multiple-of-4 lengths:
    let samples = [
        3.5 * volt,
        -12.25 * volt,
        0.0 * volt,
        42.0 * volt,
        1.25 * volt,
        -3.0 * volt,
        19.75 * volt,
    ];
    assert!(simd::all_finite(&samples));
    assert_eq!(simd::min_max(&samples), Some((-12.25 * volt, 42.0 * volt)));

    // Single NaN is rejected by `all_finite` at any lane offset (0..9),
    // while `min_max` ignores isolated NaNs just like `Voltage::min` / `Voltage::max`!
    for len in 1..=11 {
        for bad_idx in 0..len {
            let mut arr: Vec<Voltage> = (0..len).map(|i| ((i as f64) - 4.0) * volt).collect();
            arr[bad_idx] = f64::NAN * volt;
            assert!(
                !simd::all_finite(&arr),
                "NaN missed at len={len} idx={bad_idx}"
            );

            let (lo, hi) = simd::min_max(&arr).unwrap();
            if len == 1 {
                assert!(lo.is_nan() && hi.is_nan());
            } else {
                let scalar_lo = arr.iter().copied().reduce(Voltage::min).unwrap();
                let scalar_hi = arr.iter().copied().reduce(Voltage::max).unwrap();
                assert_eq!(lo, scalar_lo);
                assert_eq!(hi, scalar_hi);
            }

            arr[bad_idx] = f64::INFINITY * volt;
            assert!(
                !simd::all_finite(&arr),
                "+Inf missed at len={len} idx={bad_idx}"
            );
            arr[bad_idx] = f64::NEG_INFINITY * volt;
            assert!(
                !simd::all_finite(&arr),
                "-Inf missed at len={len} idx={bad_idx}"
            );
        }
    }

    // All-NaN non-empty slice produces (NaN, NaN):
    let all_nans = [f64::NAN * meter; 9];
    assert!(!simd::all_finite(&all_nans));
    let (lo_nan, hi_nan) = simd::min_max(&all_nans).unwrap();
    assert!(lo_nan.is_nan() && hi_nan.is_nan());

    // Signed zero ordering: min(-0.0, +0.0) is -0.0 and max(-0.0, +0.0) is +0.0!
    let zeros = [0.0_f64, 0.0, -0.0, 0.0, 0.0];
    let (z_min, z_max) = simd::min_max(&zeros).unwrap();
    assert!(z_min.is_sign_negative());
    assert!(z_max.is_sign_positive());

    // Affine Temperature points participate in `all_finite` and `min_max`:
    let temps = [celsius.at(85.0), celsius.at(-40.0), celsius.at(25.0)];
    assert!(simd::all_finite(&temps));
    assert_eq!(
        simd::min_max(&temps),
        Some((celsius.at(-40.0), celsius.at(85.0)))
    );
}

#[test]
fn blocked_neumaier_sum_and_dot_stay_within_2_ulp_of_sequential_neumaier() {
    // 1. Extreme cross-lane cancellation recovered identically:
    let cancelled = [
        1e16 * newton,
        1.0 * newton,
        -1e16 * newton,
        2.0 * newton,
        1e16 * newton,
        3.0 * newton,
        -1e16 * newton,
    ];
    let simd_total = simd::sum_blocked_neumaier(&cancelled);
    let iter_blocked = cancelled.iter().sum_with::<BlockedNeumaier>();
    let seq_neumaier = cancelled.iter().sum_with::<Neumaier>();
    assert_eq!(simd_total, 6.0 * newton);
    assert_eq!(iter_blocked, 6.0 * newton);
    assert_eq!(seq_neumaier, 6.0 * newton);

    // 2. Smooth deterministic multi-scale series across lengths 0..=257:
    //    `simd::sum_blocked_neumaier` == `iter.sum_with::<BlockedNeumaier>()` bit-for-bit,
    //    and within <= 2 ULP of sequential `Neumaier`!
    for len in [0usize, 1, 3, 4, 15, 64, 131, 257] {
        let forces: Vec<Force> = (0..len)
            .map(|i| {
                let phase = (i as f64) * 0.37;
                ((phase.sin() * 100.0) + ((i as f64) * 1e-4)) * newton
            })
            .collect();

        let s_simd = simd::sum_blocked_neumaier(&forces);
        let s_iter = forces.iter().sum_with::<BlockedNeumaier>();
        let s_seq = forces.iter().sum_with::<Neumaier>();
        assert_eq!(
            s_simd.in_unit(newton).to_bits(),
            s_iter.in_unit(newton).to_bits(),
            "SIMD vs iterator BlockedNeumaier mismatch at len={len}"
        );
        let sum_ulps = ulp_distance_f64(s_simd.in_unit(newton), s_seq.in_unit(newton));
        assert!(
            sum_ulps <= 2,
            "BlockedNeumaier sum exceeded 2 ULP vs Neumaier at len={len}: ulps={sum_ulps} ({s_simd:?} vs {s_seq:?})"
        );

        #[cfg(feature = "dot")]
        {
            let displacements: Vec<Length> = (0..len)
                .map(|i| {
                    let phase = (i as f64) * 0.53;
                    ((phase.cos() * 10.0) + 0.25) * meter
                })
                .collect();
            let d_simd: Energy = simd::dot_blocked_neumaier(&forces, &displacements).unwrap();
            let f_view = VectorView::from_slice(&forces);
            let d_view = VectorView::from_slice(&displacements);
            let d_iter: Energy = f_view.dot_with::<BlockedNeumaier, _>(d_view).unwrap();
            let d_seq: Energy = f_view.dot_with::<Neumaier, _>(d_view).unwrap();
            assert_eq!(
                d_simd.in_unit(joule).to_bits(),
                d_iter.in_unit(joule).to_bits(),
                "SIMD vs view dot_with::<BlockedNeumaier> mismatch at len={len}"
            );
            let dot_ulps = ulp_distance_f64(d_simd.in_unit(joule), d_seq.in_unit(joule));
            assert!(
                dot_ulps <= 2,
                "BlockedNeumaier dot exceeded 2 ULP vs Neumaier at len={len}: ulps={dot_ulps} ({d_simd:?} vs {d_seq:?})"
            );
        }
    }

    // 3. Single-precision `f32` BlockedNeumaier <= 2 ULP vs sequential Neumaier:
    {
        use thaum::f32 as u32_ns;
        let f32_forces: Vec<u32_ns::Force> = (0..149)
            .map(|i| (((i as f32) * 0.29).sin() * 25.0 + 0.125) * u32_ns::newton)
            .collect();

        let s_simd = simd::sum_blocked_neumaier(&f32_forces);
        let s_seq = f32_forces.iter().sum_with::<Neumaier>();
        assert!(
            ulp_distance_f32(
                s_simd.in_unit(u32_ns::newton),
                s_seq.in_unit(u32_ns::newton)
            ) <= 2
        );

        #[cfg(feature = "dot")]
        {
            let f32_disp: Vec<u32_ns::Length> = (0..149)
                .map(|i| (((i as f32) * 0.41).cos() * 4.0 + 0.5) * u32_ns::meter)
                .collect();
            let d_simd = simd::dot_blocked_neumaier(&f32_forces, &f32_disp).unwrap();
            let d_seq = VectorView::from_slice(&f32_forces)
                .dot_with::<Neumaier, _>(VectorView::from_slice(&f32_disp))
                .unwrap();
            assert!(
                ulp_distance_f32(d_simd.in_unit(u32_ns::joule), d_seq.in_unit(u32_ns::joule)) <= 2
            );
        }
    }
}

#[test]
fn prefixed_celsius_preserves_decimal_divisors_across_conversions() {
    let raw = [-273150., -19.1, 0.0, 1000., 3333.];
    let mut temperatures = [kelvin.at(0.); 5];
    simd::temperatures_from_unit_slice(&raw, millidegree_celsius, &mut temperatures).unwrap();
    assert_eq!(temperatures[0].as_kelvin(), 0.0);
    assert_eq!(temperatures, raw.map(|v| millidegree_celsius.at(v)));
    assert_eq!(
        "-273150 mdegC".parse::<Temperature>().unwrap(),
        temperatures[0]
    );
    let mut out = [0.; 5];
    simd::temperatures_to_unit_slice(&temperatures, millidegree_celsius, &mut out).unwrap();
    assert_eq!(out, temperatures.map(|v| v.in_unit(millidegree_celsius)));
}

#[test]
fn simd_fahrenheit_special_floats_and_slice_arithmetic() {
    // Bulk Fahrenheit round-trip including freezing, boiling, crossover (-40), NaN, Inf, -0.0
    let f_readings = [
        -40.0_f64,
        32.0,
        212.0,
        77.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let mut temps = vec![kelvin.at(0.0); f_readings.len()];
    simd::temperatures_from_unit_slice(&f_readings, degree_fahrenheit, &mut temps).unwrap();
    for (&raw, &t) in f_readings.iter().zip(&temps) {
        let expected = degree_fahrenheit.at(raw);
        if raw.is_nan() {
            assert!(t.as_kelvin().is_nan());
        } else {
            assert_eq!(t.as_kelvin().to_bits(), expected.as_kelvin().to_bits());
        }
    }
    let mut roundtrip = vec![0.0_f64; temps.len()];
    simd::temperatures_to_unit_slice(&temps, degree_fahrenheit, &mut roundtrip).unwrap();
    for (&t, &actual) in temps.iter().zip(&roundtrip) {
        let expected = t.in_unit(degree_fahrenheit);
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }

    // Special floats in all_finite & min_max
    let with_nan = [1.0 * volt, f64::NAN * volt, -0.0 * volt, 0.0 * volt];
    assert!(!simd::all_finite(&with_nan));
    let (lo, hi) = simd::min_max(&with_nan).unwrap();
    assert_eq!(lo.in_unit(volt).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(hi, 1.0 * volt);
    let with_inf = [1.0 * volt, f64::INFINITY * volt];
    assert!(!simd::all_finite(&with_inf));
    assert_eq!(
        simd::min_max(&with_inf),
        Some((1.0 * volt, f64::INFINITY * volt))
    );

    // Slice arithmetic + norm2 + rms
    let a = [3.0 * volt, -4.0 * volt, 0.0 * volt, 12.0 * volt];
    let b = [1.0 * volt, 2.0 * volt, -5.0 * volt, -2.0 * volt];
    let mut out = [Voltage::ZERO; 4];
    simd::add_slice(&a, &b, &mut out).unwrap();
    assert_eq!(out, [4.0 * volt, -2.0 * volt, -5.0 * volt, 10.0 * volt]);
    simd::sub_slice(&a, &b, &mut out).unwrap();
    assert_eq!(out, [2.0 * volt, -6.0 * volt, 5.0 * volt, 14.0 * volt]);
    simd::scale_slice(&a, 0.5, &mut out).unwrap();
    assert_eq!(out, [1.5 * volt, -2.0 * volt, 0.0 * volt, 6.0 * volt]);
    simd::abs_slice(&a, &mut out).unwrap();
    assert_eq!(out, [3.0 * volt, 4.0 * volt, 0.0 * volt, 12.0 * volt]);

    let mut y = [1.0 * volt; 4];
    simd::axpy_slice(2.0, &a, &mut y).unwrap();
    assert_eq!(y, [7.0 * volt, -7.0 * volt, 1.0 * volt, 25.0 * volt]);

    let n = simd::norm2(&[3.0 * meter, 4.0 * meter]);
    assert_eq!(n, 5.0 * meter);
    let r = simd::rms(&[3.0 * volt, 3.0 * volt, -3.0 * volt, -3.0 * volt]).unwrap();
    assert!((r.in_unit(volt) - 3.0).abs() < 1e-14);
    assert_eq!(simd::rms::<Voltage>(&[]), None);

    #[cfg(feature = "views")]
    {
        let mut raw = [0.0_f64; 4];
        simd::to_unit_view(
            thaum_arrays::VectorView::from_slice(&a),
            millivolt,
            thaum_arrays::VectorViewMut::from_slice(&mut raw),
        )
        .unwrap();
        assert_eq!(raw, [3000.0, -4000.0, 0.0, 12000.0]);
        assert!(simd::all_finite_view(thaum_arrays::VectorView::from_slice(
            &a
        )));
    }
}
