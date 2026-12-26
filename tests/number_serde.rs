//! Integration tests for number serde.

#[cfg(feature = "serde")]
#[test]
fn numbers_serialize_as_numbers_without_silently_encoding_nonfinite_values() {
    let single: thaum::f32::Number = serde_json::from_str("1.25").unwrap();
    let double: thaum::f64::Number = serde_json::from_str("1.25").unwrap();
    assert_eq!(single.into_inner(), 1.25_f32);
    assert_eq!(double.into_inner(), 1.25_f64);
    assert_eq!(serde_json::to_string(&single).unwrap(), "1.25");
    assert_eq!(serde_json::to_string(&double).unwrap(), "1.25");
    assert!(serde_json::from_str::<thaum::f32::Number>("1e100").is_err());
    assert!(serde_json::to_string(&thaum::Number::from(f64::INFINITY)).is_err());
}
