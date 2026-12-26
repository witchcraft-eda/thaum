//! Integration tests for enclosure reference.

use thaum_interval::{Enclosure, EnclosureValue};

macro_rules! reference {
    ($module:ident,$f:ident,$bits:ty) => {
        mod $module {
            use super::*;
            use thaum::$f::*;
            fn decode(s: &str) -> $f {
                $f::from_bits(<$bits>::from_str_radix(s, 16).unwrap())
            }
            fn assert_conversion<Q: EnclosureValue<Scalar = $f>>(
                x: Enclosure<Q>,
                lo: &str,
                hi: &str,
                case: &str,
            ) {
                let reference = Enclosure::from_bounds(
                    Q::from_endpoint(decode(lo)),
                    Q::from_endpoint(decode(hi)),
                )
                .unwrap();
                assert!(
                    reference.is_subset_of(x),
                    "{case}: reference {reference} outside {x}"
                );
                let (a, b) = x.bounds().unwrap();
                let (a, b) = (a.into_endpoint(), b.into_endpoint());
                if decode(lo) == 0.0 && decode(hi) == 0.0 {
                    assert_eq!(
                        (a.to_bits(), b.to_bits()),
                        (decode(lo).to_bits(), decode(hi).to_bits()),
                        "exact affine cancellation: {case}"
                    );
                } else {
                    let ordered = |x: $f| {
                        let bits = x.to_bits();
                        if bits & (1 << (<$bits>::BITS - 1)) != 0 {
                            !bits
                        } else {
                            bits | (1 << (<$bits>::BITS - 1))
                        }
                    };
                    assert!(
                        ordered(decode(lo)) - ordered(a) <= 32,
                        "lower widening: {case}: {x}"
                    );
                    assert!(
                        ordered(b) - ordered(decode(hi)) <= 32,
                        "upper widening: {case}: {x}"
                    );
                }
            }
            #[test]
            fn exact_decimals_and_conversions() {
                for line in include_str!("fixtures/enclosure_conversion_reference.txt")
                    .lines()
                    .filter(|s| !s.starts_with('#'))
                {
                    let c: Vec<_> = line.split('|').collect();
                    if c[0] != stringify!($bits).trim_start_matches('u') {
                        continue;
                    }
                    macro_rules! check {
                        ($q:ty) => {
                            assert_conversion(
                                Enclosure::<$q>::parse_bounds(c[2], c[2]).unwrap(),
                                c[3],
                                c[4],
                                line,
                            )
                        };
                    }
                    match c[1] {
                        "Length" => check!(Length),
                        "Velocity" => check!(Velocity),
                        "Volume" => check!(Volume),
                        "Temperature" => check!(Temperature),
                        "TemperatureDifference" => check!(TemperatureDifference),
                        "scalar" => check!($f),
                        _ => unreachable!(),
                    }
                }
            }
        }
    };
}
reference!(single, f32, u32);
reference!(double, f64, u64);
