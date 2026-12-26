//! Integration tests for identities.

use thaum::{Coordinate, One, QuantityFamily, RealScalar, Zero};
use thaum_autodiff::Dual;

fn direction<Q: Coordinate>(x: Q, y: Q) -> [Q::Scalar; 2] {
    let (x, y) = (x.into_si(), y.into_si());
    let magnitude = x.hypot(y);
    [x / magnitude, y / magnitude]
}

fn family_identities<Q: QuantityFamily>() -> (Q::Length, Q::Number) {
    (Q::Length::zero(), Q::Number::one())
}

macro_rules! suite {
    ($precision:ident, $scalar:ty) => {
        mod $precision {
            use super::*;
            use thaum_arrays::$precision::*;

            struct World;

            const ZERO_LENGTH: Length = <Length as Zero>::ZERO;
            const ZERO_VECTOR: thaum::Vector<Length, 3, World> = Zero::ZERO;
            const ZERO_MATRIX: Matrix<Length, 2, 3> = Zero::ZERO;
            const ONE_NUMBER: Number = One::ONE;
            const ONE_DUAL: thaum::Number<Dual<$scalar, $scalar>> = One::ONE;
            const ZERO_COMPLEX: Complex<Length> = Zero::ZERO;
            const ONE_COMPLEX: Complex<Number> = One::ONE;

            #[test]
            fn identities_work_with_quantities_and_shapes() {
                assert_eq!(Length::zero(), ZERO_LENGTH);
                assert_eq!(ZERO_LENGTH + 2.0 * meter, 2.0 * meter);
                assert!((-0.0 * meter).is_zero());
                assert!(!(<$scalar>::NAN * meter).is_zero());
                assert!(!(<$scalar>::INFINITY * meter).is_zero());
                assert!(TemperatureDifference::zero().is_zero());
                assert!(Ratio::one().is_one());
                assert_eq!(Ratio::one() * (2.0 * meter), 2.0 * meter);
                assert!(ZERO_VECTOR.is_zero());
                assert!(ZERO_MATRIX.is_zero());
                assert!(ZERO_COMPLEX.is_zero());
                assert!(ONE_COMPLEX.is_one());
                assert_eq!(ONE_COMPLEX * ONE_COMPLEX, ONE_COMPLEX);
                assert!(!Complex::from_cartesian(Length::zero(), meter * 1.0).is_zero());

                let translated =
                    ZERO_VECTOR + WorldVector::from_unframed(Vector::from_array([1.0 * meter; 3]));
                assert_eq!(translated.into_array(), [1.0 * meter; 3]);
                let matrix = Matrix::from_array([[1.0 * meter; 3]; 2]);
                assert_eq!(ZERO_MATRIX + matrix, matrix);
                assert!(!matrix.is_zero());

                let runtime = DynamicVector::<Complex<Length>>::zeros(3);
                assert!(runtime.view().iter().all(Zero::is_zero));
                let layout = thaum_arrays::MatrixLayout::col_major(2, 3, 4).unwrap();
                let runtime = DynamicMatrix::<Complex<Length>>::zeros_with_layout(layout).unwrap();
                assert_eq!(runtime.strides(), (1, 4));
                assert!(runtime.as_buffer().iter().all(Zero::is_zero));
                let duals = DynamicMatrix::<Dual<Length, Velocity>>::try_zeros(2, 3).unwrap();
                assert!(duals.view().iter().all(Zero::is_zero));

                assert_eq!(direction(3.0 * meter, 4.0 * meter), [0.6, 0.8]);
                let (length, number) = family_identities::<thaum::family::$precision::Values>();
                assert!(length.is_zero());
                assert!(number.is_one());
                assert!(ONE_NUMBER.is_one());
            }

            type WorldVector = thaum::Vector<Length, 3, World>;

            #[test]
            fn dual_identities_include_the_complete_derivative() {
                type D = Dual<$scalar, $scalar>;
                type N = thaum::Number<D>;
                assert!(D::zero().is_zero());
                assert!(D::one().is_one());
                assert!(!Dual::new(0.0 as $scalar, 1.0 as $scalar).is_zero());
                assert!(!Dual::new(1.0 as $scalar, 1.0 as $scalar).is_one());
                assert!(!N::from_inner(Dual::new(0.0, 1.0)).is_zero());
                assert!(!N::from_inner(Dual::new(1.0, 1.0)).is_one());
                assert!(ONE_DUAL.is_one());
                assert_eq!(ONE_DUAL.into_inner().tangent, 0.0);

                let (length, number) =
                    family_identities::<thaum::family::$precision::Perturbations>();
                assert!(length.is_zero());
                assert!(number.is_one());
                let velocity_seed = Dual::new(Length::zero(), 1.0 * meter / second);
                assert!(!velocity_seed.is_zero());
                assert!((velocity_seed + Dual::zero()).tangent == velocity_seed.tangent);

                let values = [
                    N::from_inner(Dual::new(2.0, 3.0)),
                    N::from_inner(Dual::new(5.0, 7.0)),
                ];
                let product: N = values.into_iter().product();
                assert_eq!(product.into_inner().value, 10.0);
                assert_eq!(product.into_inner().tangent, 29.0);
                let by_reference: N = values.iter().product();
                assert_eq!(by_reference.into_inner().tangent, 29.0);
                let empty: N = std::iter::empty::<N>().product();
                assert_eq!(empty.into_inner().value, 1.0);
                assert_eq!(empty.into_inner().tangent, 0.0);
            }
        }
    };
}

suite!(f32, f32);
suite!(f64, f64);

#[test]
fn empty_fixed_shapes_have_additive_identities() {
    assert!(thaum::Vector::<f64, 0>::zero().is_zero());
    assert!(thaum::Matrix::<f64, 0, 3>::zero().is_zero());
    assert!(thaum::Matrix::<f64, 3, 0>::zero().is_zero());
    assert_eq!(
        thaum_arrays::DynamicVector::<i32>::zeros(3).as_slice(),
        &[0; 3]
    );
    assert_eq!(
        thaum_arrays::DynamicMatrix::<i32>::try_zeros(2, 3)
            .unwrap()
            .shape(),
        (2, 3)
    );
}
