//! Integration tests for derivative range.

use thaum_autodiff::{Dual, RealFunctions};

#[test]
fn exponential_derivative_survives_primal_underflow() {
    let result = Dual::new(-104.0_f32, 1e8_f32).try_exp().unwrap();
    let expected = 6.813_557e-38_f32;
    assert_eq!(result.value, 0.0);
    assert!(expected.is_normal());
    assert!((result.tangent / expected - 1.0).abs() < 4.0 * f32::EPSILON);

    // Decimal.exp at 80-digit precision, applied to the exact binary input seed.
    let expected = 3.667_874_584_177_687e-48_f64;
    for sign in [-1.0, 1.0] {
        let result = Dual::new(-800.0_f64, sign * 1e300).try_exp().unwrap();
        assert_eq!(result.value, 0.0);
        assert!((result.tangent / (sign * expected) - 1.0).abs() < 4.0 * f64::EPSILON);
    }
}

#[test]
fn exponential_values_and_derivatives_match_independent_decimal_references() {
    macro_rules! check {
        ($f:ident, $parts:expr, $row:expr) => {{
            let [x, seed, value, tangent] = $parts.map(|s| s.parse::<$f>().unwrap());
            let result = Dual::new(x, seed).try_exp();
            if tangent.is_infinite() {
                assert_eq!(result, Err(thaum::DifferentiationError::NonFinite));
            } else {
                let result = result.unwrap();
                for (actual, expected) in [(result.value, value), (result.tangent, tangent)] {
                    if expected == 0.0 {
                        assert_eq!(
                            actual.to_bits(),
                            expected.to_bits(),
                            "reference row {}",
                            $row
                        );
                    } else {
                        assert!(actual != 0.0 && actual.signum() == expected.signum());
                        assert!(
                            actual.abs().to_bits().abs_diff(expected.abs().to_bits()) <= 4,
                            "reference row {}: {actual:e} != {expected:e}",
                            $row,
                        );
                    }
                }
            }
        }};
    }
    for (row, line) in include_str!("fixtures/derivative_reference.txt")
        .lines()
        .enumerate()
    {
        if line.starts_with('#') {
            continue;
        }
        let mut fields = line.split_whitespace();
        let precision = fields.next().unwrap();
        let parts = std::array::from_fn::<_, 4, _>(|_| fields.next().unwrap());
        assert!(fields.next().is_none());
        match precision {
            "f32" => check!(f32, parts, row),
            "f64" => check!(f64, parts, row),
            _ => panic!("unknown precision {precision}"),
        }
    }
}
