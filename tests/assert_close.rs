//! Integration tests for assert close.

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(feature = "model")]
use thaum::QuantitySpace;
use thaum::assert_close;
use thaum::f64::*;

fn failure_message(f: impl FnOnce()) -> String {
    let panic = catch_unwind(AssertUnwindSafe(f)).expect_err("assertion should fail");
    if let Some(message) = panic.downcast_ref::<String>() {
        message.clone()
    } else {
        panic.downcast_ref::<&str>().unwrap().to_string()
    }
}

macro_rules! precision_suite {
    ($precision:ident) => {
        mod $precision {
            use super::failure_message;
            use thaum::prelude::*;
            use thaum::$precision::*;

            #[test]
            fn accepts_compatible_units_and_explicit_relative_tolerance() {
                let tolerance = Tolerance::new(1.0 * millimeter, 1e-6).unwrap();
                assert_close!(1.0 * meter, 100.05 * centimeter, tolerance);
                assert_close!(1e6 * meter, (1e6 + 0.5) * meter, &tolerance,);
                assert_close!(
                    2.0 * meter,
                    200.0 * centimeter,
                    Tolerance::new(Length::ZERO, 0.0).unwrap()
                );
            }

            #[test]
            fn rejects_nonfinite_values_even_when_identical() {
                let tolerance = Tolerance::new(1.0 * millimeter, 1e-6).unwrap();
                for value in [
                    <$precision>::NAN,
                    <$precision>::INFINITY,
                    <$precision>::NEG_INFINITY,
                ] {
                    let message = failure_message(|| {
                        assert_close!(value * meter, value * meter, tolerance);
                    });
                    assert!(message.contains("scaled error (must be <= 1): inf"));
                }
            }
        }
    };
}

precision_suite!(f32);
precision_suite!(f64);

#[test]
fn reports_values_tolerance_error_and_custom_context() {
    let tolerance = Tolerance::new(1.0 * millimeter, 0.0).unwrap();
    let actual = 1.0 * meter;
    let expected = 2.0 * meter;
    let message = failure_message(|| {
        assert_close!(actual, expected, tolerance, "sample {}", 7);
    });
    for detail in [
        "`actual` ≈ `expected`".to_string(),
        format!("actual: {actual:?}"),
        format!("expected: {expected:?}"),
        format!("tolerance: {tolerance:?}"),
        format!(
            "scaled error (must be <= 1): {:?}",
            tolerance.scaled_error(actual, expected)
        ),
        "sample 7".to_string(),
    ] {
        assert!(message.contains(&detail), "missing {detail:?} in {message}");
    }
}

#[test]
fn evaluates_inputs_once_and_formats_context_only_on_failure() {
    let calls = Cell::new(0);
    let messages = Cell::new(0);
    for expected in [1.0, 2.0] {
        calls.set(0);
        let result = catch_unwind(AssertUnwindSafe(|| {
            assert_close!(
                {
                    calls.set(calls.get() + 1);
                    1.0
                },
                {
                    calls.set(calls.get() + 1);
                    expected
                },
                {
                    calls.set(calls.get() + 1);
                    Tolerance::new(0.1, 0.0).unwrap()
                },
                "context {}",
                {
                    messages.set(messages.get() + 1);
                    42
                },
            );
        }));
        assert_eq!(calls.get(), 3);
        assert_eq!(result.is_ok(), expected == 1.0);
        assert_eq!(messages.get(), usize::from(expected != 1.0));
    }
}

#[test]
#[cfg(feature = "model")]
fn space_tolerances_are_reusable_and_report_coordinate_limits() {
    #[derive(Clone, Copy, Debug, QuantitySpace)]
    struct State {
        position: Length,
        angle: Angle,
    }
    let tolerance = SpaceTolerance::new(
        State {
            position: 1.0 * millimeter,
            angle: 0.1 * degree,
        },
        0.0,
    )
    .unwrap();
    let actual = State {
        position: 1.0 * meter,
        angle: 30.0 * degree,
    };
    assert_close!(actual, actual, tolerance);
    assert_close!(
        actual,
        State {
            position: actual.position + 0.5 * millimeter,
            angle: actual.angle
        },
        tolerance
    );
    let message = failure_message(|| {
        assert_close!(
            actual,
            State {
                angle: actual.angle + 1.0 * degree,
                ..actual
            },
            tolerance
        );
    });
    for detail in [
        "State",
        "position",
        "angle",
        "SpaceTolerance",
        "absolute_si",
        "relative",
        "scaled error",
    ] {
        assert!(message.contains(detail), "missing {detail} in {message}");
    }
}
