//! Integration tests for assert contains.

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use thaum::prelude::*;

macro_rules! precision_suite {
    ($precision:ident) => {
        mod $precision {
            use thaum::assert_contains;
            use thaum::$precision::*;

            #[test]
            fn typed_ranges_accept_compatible_units_and_inclusive_bounds() {
                let range = (1.0..=2.0) * meter;
                assert_contains!(range, 100.0 * centimeter);
                assert_contains!(range, 200.0 * centimeter,);
                assert_contains!(range, 1.5 * meter, "precision {}", stringify!($precision));
                assert_contains!((1.0 * meter).., 3.0 * meter);
                assert_contains!(..(2.0 * meter), 1.0 * meter);
            }
        }
    };
}

precision_suite!(f32);
precision_suite!(f64);

#[test]
fn preserves_exclusive_empty_and_nan_range_semantics() {
    let reversed = std::ops::RangeInclusive::new(2.0, 1.0);
    for (range, value) in [
        (1.0..2.0, 2.0),
        (1.0..1.0, 1.0),
        (1.0..2.0, f64::NAN),
        (f64::NAN..2.0, 1.5),
    ] {
        assert!(catch_unwind(|| assert_contains!(range, value)).is_err());
    }
    assert!(catch_unwind(|| assert_contains!(reversed, 1.5)).is_err());
}

#[test]
fn reports_value_bounds_and_custom_context() {
    let range = 0.0..=0.5;
    let value = 0.6;
    let panic = catch_unwind(|| assert_contains!(range, value, "step {}", 7)).unwrap_err();
    let message = panic.downcast_ref::<String>().unwrap();
    for detail in [
        "`range` contains `value`",
        "range: 0.0..=0.5",
        "value: 0.6",
        "step 7",
    ] {
        assert!(message.contains(detail), "missing {detail} in {message}");
    }
}

#[test]
fn evaluates_arguments_once_and_formats_context_only_on_failure() {
    let calls = Cell::new(0);
    let messages = Cell::new(0);
    for value in [1, 3] {
        calls.set(0);
        let result = catch_unwind(AssertUnwindSafe(|| {
            assert_contains!(
                {
                    calls.set(calls.get() + 1);
                    0..=2
                },
                {
                    calls.set(calls.get() + 1);
                    value
                },
                "context {}",
                {
                    messages.set(messages.get() + 1);
                    42
                },
            );
        }));
        assert_eq!(calls.get(), 2);
        assert_eq!(result.is_ok(), value == 1);
        assert_eq!(messages.get(), usize::from(value == 3));
    }
}

#[test]
fn borrows_noncopy_values_and_ranges_for_reuse() {
    #[derive(Debug, PartialEq, PartialOrd)]
    struct NonCopy(u32);

    let range = String::from("a")..=String::from("z");
    let value = String::from("m");
    assert_contains!(range, value);
    assert_contains!(&range, value);
    assert!(range.contains(&value));

    let nc_range = NonCopy(1)..=NonCopy(10);
    let nc_value = NonCopy(5);
    assert_contains!(nc_range, nc_value);
    assert_contains!(&nc_range, &nc_value);
    assert!(nc_range.contains(&nc_value));
}
