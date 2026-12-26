//! Integration tests for accuracy.

use thaum::accumulation::*;
use thaum::f64::*;
#[cfg(feature = "model")]
use thaum::{QuantitySpace, linear_map};

#[test]
fn typed_tolerances_check_units_relative_error_and_invalid_values() {
    let tolerance = Tolerance::new(1.0 * millimeter, 1e-6).unwrap();
    assert!(tolerance.is_close(1.0 * meter, 100.05 * centimeter));
    assert!(!tolerance.is_close(1.0 * meter, 101.0 * centimeter));
    assert!(tolerance.is_close(1e6 * meter, (1e6 + 0.5) * meter));
    assert!(!tolerance.is_close(f64::NAN * meter, 1.0 * meter));
    assert!(!tolerance.is_close(f64::INFINITY * meter, f64::INFINITY * meter));

    for value in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(Tolerance::new(value * meter, 0.0).is_err());
        assert!(Tolerance::new(Length::ZERO, value).is_err());
    }

    let exact = Tolerance::new(Length::ZERO, 0.0).unwrap();
    assert!(exact.is_close(1.0 * meter, 1.0 * meter));
    assert!(!exact.is_close(1.0 * meter, 1.00000001 * meter));
    assert!(
        Tolerance::new(Length::ZERO, 2.0)
            .unwrap()
            .is_close(f64::MAX * meter, -f64::MAX * meter)
    );
    assert!(
        !Tolerance::new(Length::ZERO, 1.0)
            .unwrap()
            .is_close(f64::MAX * meter, -f64::MAX * meter)
    );
    let warm = celsius.at(20.0);
    assert!(warm.is_close(
        warm + 0.0005 * delta_kelvin,
        Tolerance::new(0.001 * delta_kelvin, 0.0).unwrap()
    ));
}

#[cfg(feature = "model")]
#[derive(Clone, Copy, QuantitySpace)]
struct State {
    position: Length,
    angle: Angle,
}

#[test]
#[cfg(feature = "model")]
fn mixed_space_tolerances_use_each_fields_own_units() {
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
    assert!(tolerance.is_close(actual, actual));
    assert!(tolerance.is_close(
        actual,
        State {
            position: actual.position + 0.5 * millimeter,
            angle: actual.angle + 0.05 * degree
        }
    ));
    assert!(!tolerance.is_close(
        actual,
        State {
            position: actual.position,
            angle: actual.angle + 0.2 * degree
        }
    ));
    assert!(
        SpaceTolerance::new(
            State {
                position: -1.0 * meter,
                angle: 1.0 * degree
            },
            0.0
        )
        .is_err()
    );
}

#[test]
#[cfg(feature = "model")]
fn compensated_sums_and_products_recover_cancellation() {
    let values = [1e16 * meter, 1.0 * meter, -1e16 * meter];
    assert_eq!(values.into_iter().sum::<Length>(), 1.0 * meter);
    assert_eq!(std::iter::empty::<Length>().sum::<Length>(), Length::ZERO);
    let a = Vector3::from_array(values);
    assert_eq!(a.dot_accurate(Vector3::new(1.0, 1.0, 1.0)), 1.0 * meter);
    // Product rounding, not just summation cancellation: (1+2^-27)(1-2^-27)-1.
    let a = Vector2::new(1.0 + 2.0_f64.powi(-27), -1.0);
    let b = Vector2::new(1.0 - 2.0_f64.powi(-27), 1.0);
    assert_eq!(a.dot(b), 0.0);
    assert_eq!(
        a.into_array()
            .into_iter()
            .zip(b.into_array())
            .map(|(a, b)| a * b)
            .sum_with::<WideNeumaier>(),
        0.0
    );
    assert_eq!(a.dot_accurate(b), -2.0_f64.powi(-54));
    let matrix = thaum::Matrix::from_array([values]);
    assert_eq!(
        matrix.mul_vector_accurate(Vector3::new(1.0, 1.0, 1.0))[0],
        1.0 * meter
    );

    {
        #[derive(QuantitySpace)]
        struct Input {
            a: f64,
            b: f64,
            c: f64,
        }

        #[derive(QuantitySpace)]
        struct Output {
            x: Length,
        }

        let map = linear_map!(|s: Input| Output {
            x: (1e16 * meter) * s.a + meter * s.b - (1e16 * meter) * s.c
        });
        assert_eq!(
            map.apply_accurate(Input {
                a: 1.0,
                b: 1.0,
                c: 1.0
            })
            .x,
            1.0 * meter
        );
    }
}

#[cfg(feature = "linear")]
mod single_precision {
    #[test]
    fn single_precision_uses_wider_intermediates() {
        use thaum::accumulation::*;
        use thaum::f32::*;
        let a = Vector3::new(1e8, 1.0, -1e8) * meter;
        assert_eq!(a.dot_accurate(Vector3::new(1.0, 1.0, 1.0)), 1.0 * meter);
        // Individual f32 products overflow, but f64 working products cancel.
        let a = Vector2::new(1e30, 1e30) * meter;
        let b = Vector2::new(1e30, -1e30);
        let rounded_products = a
            .into_array()
            .into_iter()
            .zip(b.into_array())
            .map(|(a, b)| a * b);
        assert!(rounded_products.sum_with::<WideNeumaier>().is_nan());
        assert_eq!(a.dot_accurate(b), Length::ZERO);
        assert!(
            Tolerance::new(0.001 * meter, 0.0)
                .unwrap()
                .is_close(1.0 * meter, 1.0001 * meter)
        );
    }
}

#[test]
fn nonfinite_accumulation_keeps_float_semantics() {
    assert_eq!(
        [f64::INFINITY, 1.0].into_iter().sum_with::<Neumaier>(),
        f64::INFINITY
    );
    assert!(
        [f64::INFINITY, f64::NEG_INFINITY]
            .into_iter()
            .sum_with::<Neumaier>()
            .is_nan()
    );
}

macro_rules! scalar_contract {
    ($float:ident, $large:expr) => {
        let large: i128 = $large;
        // Every input is exactly representable. Sum on the integer grid and
        // round only the exact reference, independently of the float policies.
        let cases = [
            [large, 1, 1, 1, 1, 1],
            [large, 1, -large, 2, -2, 1],
            [large, -large, 2, -4, 1, -1],
            [1, -large, 2, large, -2, -1],
        ];
        for terms in cases {
            for order in 0..terms.len() {
                let mut terms = terms;
                terms.rotate_left(order);
                let expected = (terms.into_iter().sum::<i128>() as $float) * meter;
                let values = terms.map(|n| (n as $float) * meter);
                let standard: Length = values.into_iter().sum();
                let borrowed: Length = values.iter().sum();
                assert_eq!(standard, expected);
                assert_eq!(borrowed, expected);
                assert_eq!(values.iter().sum_with::<Neumaier>(), expected);
                assert_eq!(values.iter().sum_with::<WideNeumaier>(), expected);
                let naive = values.into_iter().fold(Length::ZERO, |a, b| a + b);
                assert_eq!(values.iter().sum_with::<Naive>(), naive);
            }
        }
        let values = [large as $float, 1.0, -(large as $float)].map(Number::from);
        let number: Number = values.iter().sum();
        assert_eq!(number, Number::ONE);
        assert_eq!(values.iter().sum_with::<Naive>(), Number::ZERO);
        assert_eq!(values.iter().sum_with::<Kahan>(), Number::ZERO);
        assert_eq!(
            [$large as $float, 1.0, -($large as $float)]
                .into_iter()
                .sum::<$float>(),
            0.0
        );

        let tiny = <$float>::from_bits(1);
        let max = <$float>::MAX;
        let infinity = <$float>::INFINITY;
        let nan = <$float>::NAN;
        fn sum<A: SumAlgorithm>(values: &[$float]) -> $float {
            values
                .iter()
                .map(|&x| x * meter)
                .sum_with::<A>()
                .in_unit(meter)
        }
        fn check<A: SumAlgorithm>() {
            let infinity = <$float>::INFINITY;
            let tiny = <$float>::from_bits(1);
            assert_eq!(sum::<A>(&[]).to_bits(), 0);
            assert_eq!(sum::<A>(&[-0.0]).to_bits(), 0);
            assert_eq!(sum::<A>(&[2.0]), 2.0);
            assert_eq!(sum::<A>(&[tiny, tiny, -tiny]), tiny);
            assert_eq!(sum::<A>(&[infinity, 1.0]), infinity);
            assert_eq!(sum::<A>(&[1.0, -infinity, 1.0]), -infinity);
            assert!(sum::<A>(&[infinity, -infinity]).is_nan());
            assert!(sum::<A>(&[<$float>::NAN, 1.0]).is_nan());
        }
        check::<Naive>();
        check::<Kahan>();
        check::<Neumaier>();
        check::<WideNeumaier>();
        assert_eq!(sum::<Neumaier>(&[max, max, -max]), infinity);
        assert_eq!(sum::<Kahan>(&[max, max, -max]), infinity);
        let subnormal = [max, tiny, -max]
            .map(|x| x * meter)
            .into_iter()
            .sum::<Length>();
        assert_eq!(subnormal.in_unit(meter), tiny);
        assert!(sum::<Neumaier>(&[max, max, -infinity, nan]).is_nan());
    };
}

#[test]
fn scalar_reduction_contract_f32() {
    use thaum::f32::*;

    scalar_contract!(f32, 1_i128 << 25);
    let max = f32::MAX * meter;
    let values = [max, max, -max];
    assert!(values.iter().sum::<Length>().is_infinite());
    assert_eq!(values.iter().sum_with::<WideNeumaier>(), max);
    let tiny = f32::from_bits(1) * meter;
    let uneven = [max, tiny, -max];
    assert_eq!(uneven.iter().sum_with::<WideNeumaier>(), tiny);
    assert_eq!(
        uneven
            .into_iter()
            .fold(0.0_f64, |sum, x| sum + f64::from(x.in_unit(meter))),
        0.0
    );
    // The working total fits f64, then overflows on the final f32 rounding.
    assert!(
        [max, max]
            .into_iter()
            .sum_with::<WideNeumaier>()
            .is_infinite()
    );
    let mut state = Accumulator::<Length, WideNeumaier>::default();
    for value in values {
        state.add(value);
    }
    assert_eq!(state.total(), max);
}

#[test]
fn scalar_reduction_contract_f64() {
    scalar_contract!(f64, 1_i128 << 54);
}

#[test]
#[cfg(feature = "model")]
fn shape_and_named_space_sums_keep_separate_component_corrections() {
    struct World;
    impl Frame for World {}

    let big = 1e16 * meter;
    let small = 1.0 * meter;
    let complex = [
        Complex::new(big, -big),
        Complex::new(small, -small),
        Complex::new(-big, big),
    ];
    assert_eq!(complex.iter().sum::<Complex<Length>>(), complex[1]);

    let matrices = [
        Matrix::from_array([[big, small], [-big, big]]),
        Matrix::from_array([[small, big], [-small, small]]),
        Matrix::from_array([[-big, -big], [big, -big]]),
    ];
    let mut total = Accumulator::<Matrix<Length, 2, 2>>::new();
    for matrix in &matrices {
        total.add_ref(matrix);
    }
    let expected = Matrix::from_array([[small, small], [-small, small]]);
    assert_eq!(total.total(), expected);
    assert_eq!(matrices.iter().sum::<Matrix<Length, 2, 2>>(), expected);

    {
        #[derive(QuantitySpace)]
        #[quantity_space(rate = Rates)]
        struct Mixed {
            position: Vector3<Length, World>,
            angle: Angle,
        }

        let values = [1e16, 1.0, -1e16].map(|x| Mixed {
            position: World::vector([x, -x, x] * meter),
            angle: x * radian,
        });
        let sum: Mixed = values.iter().sum();
        assert_eq!(sum.position, values[1].position);
        assert_eq!(sum.angle, values[1].angle);
        let rates = values.map(|v| Rates {
            position: v.position / (1.0 * second),
            angle: v.angle / (1.0 * second),
        });
        let rate: Rates = rates.into_iter().sum();
        assert_eq!((rate * (1.0 * second)).position, sum.position);
    }
}

#[test]
#[cfg(feature = "model")]
fn concrete_states_delegate_reductions_to_custom_field_accumulators() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use thaum::{Accumulable, SpaceValue, SumAlgorithm, TimeDerivative};

    // A custom field's accumulation contract must remain in control even when
    // the field also exposes primitive coordinates for maps and solvers.
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    #[derive(Clone, Copy)]
    struct Observed(f64);
    impl SpaceValue for Observed {
        type Scalar = f64;
        const DIMENSION: usize = 1;
        fn write_coordinates(self, target: &mut [f64]) {
            target[0] = self.0;
        }
        fn read_coordinates(source: &[f64]) -> Self {
            Self(source[0])
        }
    }
    impl TimeDerivative for Observed {
        type Rate = thaum::differentiation::PerSecond<Self>;
        type Time = Time;
    }
    impl Accumulable for Observed {
        type Total = Self;
        type State<A: SumAlgorithm> = A::State<f64>;
        fn start<A: SumAlgorithm>() -> Self::State<A> {
            A::start()
        }
        fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>) {
            CALLS.fetch_add(1, Ordering::Relaxed);
            A::add(state, self.0);
        }
        fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
            A::merge(state, other);
        }
        fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self {
            Self(A::total(state))
        }
    }
    macro_rules! arithmetic {
        ($trait:ident, $method:ident, $assign:ident, $assign_method:ident, $op:tt) => {
            impl std::ops::$trait for Observed {
                type Output = Self;
                fn $method(self, rhs: Self) -> Self { Self(self.0 $op rhs.0) }
            }
            impl std::ops::$assign for Observed {
                fn $assign_method(&mut self, rhs: Self) { *self = *self $op rhs; }
            }
        };
    }
    arithmetic!(Add, add, AddAssign, add_assign, +);
    arithmetic!(Sub, sub, SubAssign, sub_assign, -);
    impl std::ops::Neg for Observed {
        type Output = Self;
        fn neg(self) -> Self {
            Self(-self.0)
        }
    }
    #[derive(QuantitySpace)]
    struct Record {
        observed: Observed,
        length: Length,
    }
    let values = [1e16, 1.0, -1e16].map(|value| Record {
        observed: Observed(value),
        length: value * meter,
    });
    let sum: Record = values.iter().sum();
    assert_eq!(sum.observed.0, 1.0);
    assert_eq!(sum.length, 1.0 * meter);
    assert_eq!(CALLS.load(Ordering::Relaxed), values.len());
}
