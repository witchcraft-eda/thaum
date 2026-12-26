//! Integration tests for coordinates.

use thaum_model::{CoordinateCountError, SpaceValue};

#[test]
fn checked_slice_operations_require_a_complete_record() {
    let mut buffer = [1.0, 2.0];
    let wrong_size = CoordinateCountError {
        expected: 1,
        actual: 2,
    };

    assert_eq!(3.0_f64.try_write_coordinates(&mut buffer), Err(wrong_size));
    assert_eq!(buffer, [1.0, 2.0]);
    assert_eq!(f64::try_read_coordinates(&buffer), Err(wrong_size));

    3.0_f64.try_write_coordinates(&mut buffer[..1]).unwrap();
    assert_eq!(f64::try_read_coordinates(&buffer[..1]), Ok(3.0));
    assert_eq!(buffer[1], 2.0);
}
