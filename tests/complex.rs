//! Integration tests for complex.

#![cfg(feature = "linear")]

macro_rules! suite {
    ($module:ident,$scalar:ty) => {
        mod $module {
            use thaum::$module::*;
            #[test]
            fn circuit_and_polar_arithmetic_preserve_quantity_kinds() {
                let impedance: Impedance = Complex::new(3.0 * ohm, 4.0 * ohm);
                let voltage = Complex::new(10.0 * volt, Voltage::ZERO);
                let current: Complex<Current> = voltage / impedance;
                assert!((current.re.in_unit(ampere) - 1.2).abs() < 1e-6);
                assert!((current.im.in_unit(ampere) + 1.6).abs() < 1e-6);
                let recovered = current * impedance;
                assert!((recovered - voltage).magnitude() < 1e-5 * volt);
                assert_eq!(impedance.magnitude(), 5.0 * ohm);
                let polar = Complex::from_polar(impedance.magnitude(), impedance.phase());
                assert!((polar - impedance).magnitude() < 1e-5 * ohm);
                let power: Complex<Power> = voltage * current.conj();
                assert!((power.re.in_unit(watt) - 12.0).abs() < 1e-5);
                assert!((power.im.in_unit(watt) - 16.0).abs() < 1e-5);
                assert_eq!((impedance * 2.0) / 2.0, impedance);
                assert_eq!(2.0 * impedance, impedance * 2.0);
                let raw = Complex::new(3.0, 4.0);
                assert_eq!(
                    std::mem::size_of_val(&raw),
                    2 * std::mem::size_of::<$scalar>()
                );
                assert_eq!(ohm * raw, impedance);
                let mut adjusted = impedance;
                adjusted += impedance;
                adjusted /= 2.0;
                assert_eq!(adjusted, impedance);
                assert_eq!(
                    impedance + (-impedance),
                    Complex::new(Resistance::ZERO, Resistance::ZERO)
                );
            }

            #[test]
            fn ac_series_circuit_resonance_has_zero_reactance() {
                let l = 100.0 * millihenry;
                let c = 100.0 * microfarad;
                let rate = 1.0 / (l * c).sqrt();
                let x = rate * l - 1.0 / (rate * c);
                assert!(x.abs() < 1e-4 * ohm);
            }

            #[cfg(feature = "serde")]
            #[test]
            fn complex_serde_keeps_component_units() {
                let z = Complex::new(3.0 * ohm, 4.0 * ohm);
                let encoded = serde_json::to_string(&z).unwrap();
                assert_eq!(
                    serde_json::from_str::<Complex<Resistance>>(&encoded).unwrap(),
                    z
                );
                assert!(
                    serde_json::from_str::<Complex<Resistance>>(r#"{"re":"1ohm","im":"1m"}"#)
                        .is_err()
                );
            }

            #[test]
            fn extracting_numeric_components_preserves_precision() {
                let z = Complex::new(3.0 * ohm, 4.0 * ohm).in_unit(ohm);
                let parts: [$scalar; 2] = z.into_parts();
                assert_eq!(parts, [3.0, 4.0]);
            }
        }
    };
}
suite!(f32, f32);
suite!(f64, f64);

#[test]
fn extremes_do_not_overflow_or_erase_small_components_unnecessarily() {
    use thaum::f64::*;
    let z = Complex::new(1e308, 1e308);
    assert_eq!(z / z, Complex::new(1.0, 0.0));
    let z = Complex::new(1e-308, 1e-308);
    assert_eq!(z / z, Complex::new(1.0, 0.0));
    let z = Complex::new(1e308, 1e-308);
    assert_eq!(z / Complex::new(1.0, 0.0), z);
    let z = Complex::new(1e200, 1e200) * Complex::new(1e200, 1e200);
    assert_eq!(z.re, 0.0);
    assert_eq!(z.im, f64::INFINITY);
    let q: Complex<f64> = Complex::new(2.0, 3.0) / Complex::new(1e300, 1e300);
    assert!((q.re / 2.5e-300 - 1.0).abs() < 1e-14);
    assert!((q.im / 5e-301 - 1.0).abs() < 1e-14);
    let tiny = f64::from_bits(1);
    assert_eq!(
        Complex::new(tiny, 0.0) / Complex::new(1.0, 0.0),
        Complex::new(tiny, 0.0)
    );
    assert!(!(Complex::new(1.0, 2.0) / Complex::new(0.0, 0.0)).is_finite());
}

#[test]
fn extreme_complex_arithmetic_matches_exact_rational_reference() {
    use thaum::f64::*;
    fn close(actual: f64, expected: f64, row: usize) {
        if expected.is_infinite() || expected == 0.0 {
            assert_eq!(actual, expected, "reference row {row}");
        } else {
            let allowed = (expected.abs() * 2e-15).max(4.0 * f64::from_bits(1));
            assert!(
                (actual - expected).abs() <= allowed,
                "reference row {row}: {actual:e} != {expected:e}"
            );
        }
    }

    for (i, row) in include_str!("fixtures/complex_reference.txt")
        .lines()
        .enumerate()
    {
        if row.starts_with('#') {
            continue;
        }

        let v: Vec<f64> = row.split_whitespace().map(|x| x.parse().unwrap()).collect();
        let a = Complex::new(v[0], v[1]);
        let b = Complex::new(v[2], v[3]);
        let product = a * b;
        let quotient = a / b;

        for (actual, expected) in [product.re, product.im, quotient.re, quotient.im]
            .into_iter()
            .zip(&v[4..])
        {
            close(actual, *expected, i + 1);
        }
    }
}
