use core::fmt;
use core::ops::{Bound, RangeBounds};

/// Assert that a range contains a value, using the range's `contains` method.
/// Both the range and value must implement `Debug`.
///
/// Each argument is evaluated once and borrowed. On failure, reports the value
/// and range, including whether the bounds are inclusive or exclusive. An
/// optional message is formatted only on failure.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::{assert_contains, f64::*};
/// let length = 30.0 * centimeter;
/// assert_contains!((4.0..=80.0) * centimeter, length);
/// assert_contains!(0.0..=0.5, 0.1, "diffusion stability");
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{assert_contains, f64::*};
/// assert_contains!((1.0..=2.0) * meter, 1.5 * second);
/// ```
#[macro_export]
macro_rules! assert_contains {
    ($range:expr, $value:expr $(,)?) => {
        $crate::assert_contains!($range, $value, "")
    };
    ($range:expr, $value:expr, $($message:tt)+) => {{
        match (&$range, &$value) {
            (range, value) => {
                if !range.contains(value) {
                    ::core::panic!(
                        "assert_contains! failed: `{}` contains `{}`\nrange: {:?}\nvalue: {:?}\n{}",
                        ::core::stringify!($range),
                        ::core::stringify!($value),
                        range,
                        value,
                        ::core::format_args!($($message)+),
                    );
                }
            }
        }
    }};
}

/// A rejected quantity and the range it was checked against.
#[derive(Clone, Debug, PartialEq)]
pub struct RangeError<Q> {
    /// The rejected quantity that fell outside the checked bounds.
    pub value: Q,
    /// Lower bound of the checked range.
    pub lower: Bound<Q>,
    /// Upper bound of the checked range.
    pub upper: Bound<Q>,
}

impl<Q: fmt::Display> fmt::Display for RangeError<Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} is outside ", self.value)?;

        match &self.lower {
            Bound::Included(value) => write!(f, "[{value}, ")?,
            Bound::Excluded(value) => write!(f, "({value}, ")?,
            Bound::Unbounded => f.write_str("(-infinity, ")?,
        }

        match &self.upper {
            Bound::Included(value) => write!(f, "{value}]"),
            Bound::Excluded(value) => write!(f, "{value})"),
            Bound::Unbounded => f.write_str("infinity)"),
        }
    }
}

impl<Q: fmt::Display + fmt::Debug> core::error::Error for RangeError<Q> {}

pub(crate) fn ensure_within<Q: Copy + PartialOrd>(
    value: Q,
    range: impl RangeBounds<Q>,
) -> Result<(), RangeError<Q>> {
    let lower = range.start_bound().map(|bound| *bound);
    let upper = range.end_bound().map(|bound| *bound);
    let above_lower = match lower {
        Bound::Included(bound) => value >= bound,
        Bound::Excluded(bound) => value > bound,
        Bound::Unbounded => true,
    };

    let below_upper = match upper {
        Bound::Included(bound) => value <= bound,
        Bound::Excluded(bound) => value < bound,
        Bound::Unbounded => true,
    };

    if value.partial_cmp(&value).is_some() && above_lower && below_upper {
        Ok(())
    } else {
        Err(RangeError {
            value,
            lower,
            upper,
        })
    }
}
