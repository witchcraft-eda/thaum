//! Integration tests for enclosure shapes.

use thaum::{Matrix, Vector, Zero};
use thaum_arrays::{VectorView, VectorViewMut};
use thaum_interval::Enclosure;

macro_rules! precision {
    ($module:ident, $f:ident) => {
        mod $module {
            use super::*;
            use thaum_arrays::$f::*;

            type E = Enclosure<$f>;

            fn e(lo: $f, hi: $f) -> E {
                Enclosure::from_bounds(lo, hi).unwrap()
            }

            #[test]
            fn fixed_products_enclose_exact_ranges() {
                let a =
                    Matrix::from_array([[e(-1.0, 2.0), e(3.0, 4.0)], [e(0.0, 0.0), e(-2.0, -1.0)]]);
                let b =
                    Matrix::from_array([[e(2.0, 3.0), e(-4.0, -3.0)], [e(-1.0, 1.0), e(5.0, 6.0)]]);
                assert_eq!(
                    (a * b).into_array(),
                    [
                        [e(-7.0, 10.0), e(7.0, 28.0)],
                        [e(-2.0, 2.0), e(-12.0, -5.0)],
                    ]
                );
                let x = Vector::from_array([e(2.0, 3.0), e(-1.0, 1.0)]);
                assert_eq!((a * x).into_array(), [e(-7.0, 10.0), e(-2.0, 2.0)]);
                let empty = Matrix::<E, 2, 0>::from_array([[], []]);
                assert_eq!(
                    (empty * Matrix::<E, 0, 3>::from_array([])).into_array(),
                    [[E::zero(); 3]; 2]
                );
                assert_eq!(
                    (empty * Vector::<E, 0>::from_array([])).into_array(),
                    [E::zero(); 2]
                );
                let none = Matrix::<E, 0, 2>::from_array([]);
                assert!((none * b).into_array().is_empty());
                let no_columns = Matrix::<E, 2, 0>::from_array([[], []]);
                assert_eq!((a * no_columns).into_array(), [[], []]);
                let zero = Matrix::from_array([[E::zero()]]);
                assert_eq!(
                    (Matrix::from_array([[E::entire()]]) * zero).into_array(),
                    [[E::zero()]]
                );
                assert!((Matrix::from_array([[E::empty()]]) * zero)[(0, 0)].is_empty());
            }

            #[test]
            fn physical_products_keep_their_output_kind() {
                let positive = Enclosure::point(2.0 * newton / meter).unwrap();
                let negative = Enclosure::point(-1.0 * newton / meter).unwrap();
                let stiffness = Matrix::from_array([[positive, negative], [negative, positive]]);
                let two = Enclosure::point(2.0 * meter).unwrap();
                let zero = Enclosure::point(0.0 * meter).unwrap();
                let force: Vector<Enclosure<Force>, 2> =
                    stiffness * Vector::from_array([two, zero]);
                assert_eq!(
                    force.into_array(),
                    [
                        Enclosure::point(4.0 * newton).unwrap(),
                        Enclosure::point(-2.0 * newton).unwrap(),
                    ]
                );
                let columns = Matrix::from_array([[two, zero], [zero, two]]);
                let result: Matrix<Enclosure<Force>, 2, 2> = stiffness * columns;
                assert_eq!(result[(0, 0)], Enclosure::point(4.0 * newton).unwrap());
                assert_eq!(result[(0, 1)], Enclosure::point(-2.0 * newton).unwrap());
            }

            #[test]
            fn registered_dot_products_work_with_frames_and_views() {
                struct World;
                let force = Vector::from_array([
                    Enclosure::point(2.0 * newton).unwrap(),
                    Enclosure::point(3.0 * newton).unwrap(),
                    Enclosure::point(4.0 * newton).unwrap(),
                ])
                .assert_frame::<World>();
                let distance = Vector::from_array([
                    Enclosure::point(5.0 * meter).unwrap(),
                    Enclosure::point(6.0 * meter).unwrap(),
                    Enclosure::point(7.0 * meter).unwrap(),
                ])
                .assert_frame::<World>();
                let energy: Enclosure<Energy> = force.dot(distance);
                assert_eq!(energy, Enclosure::point(56.0 * joule).unwrap());
                let left = VectorView::from_slice(force.as_array());
                let right = VectorView::from_slice(distance.as_array());
                assert_eq!(left.dot(right).unwrap(), energy);
                assert!(left.dot(right.slice(0..2).unwrap()).is_err());
                let interleaved = [force[0], force[0], force[1], force[0], force[2]];
                assert_eq!(
                    VectorView::from_strided(&interleaved, 3, 2)
                        .unwrap()
                        .dot(right)
                        .unwrap(),
                    energy
                );
                let mut copy = force.into_array();
                assert_eq!(
                    VectorViewMut::from_slice(&mut copy).dot(right).unwrap(),
                    energy
                );
                let empty_force =
                    Vector::<Enclosure<Force>, 0>::from_array([]).assert_frame::<World>();
                let empty_distance =
                    Vector::<Enclosure<Length>, 0>::from_array([]).assert_frame::<World>();
                assert_eq!(
                    empty_force.dot(empty_distance),
                    Enclosure::point(0.0 * joule).unwrap()
                );
                let empty = Vector::from_array([E::empty(), e(1.0, 1.0)]);
                assert!(empty.dot(Vector::from_array([E::zero(); 2])).is_empty());
            }

            #[test]
            fn enclosure_factors_and_assignments_preserve_types() {
                let x = Vector::from_array([e(-1.0, 2.0), e(3.0, 4.0)]);
                let factor = e(2.0, 3.0);
                let expected = [e(-3.0, 6.0), e(6.0, 12.0)];
                assert_eq!((x * factor).into_array(), expected);
                assert_eq!((factor * x).into_array(), expected);
                let matrix = Matrix::from_array([x.into_array()]);
                assert_eq!((matrix * factor).into_array(), [expected]);
                assert_eq!((factor * matrix).into_array(), [expected]);
                let mut scalar = e(3.0, 3.0);
                scalar += e(-1.0, 1.0);
                scalar -= e(1.0, 1.0);
                scalar *= e(-2.0, -2.0);
                assert_eq!(scalar, e(-6.0, -2.0));
                let mut vector = x;
                vector += x;
                vector -= Vector::from_array([E::zero(); 2]);
                vector *= e(2.0, 2.0);
                assert_eq!(vector.into_array(), [e(-4.0, 8.0), e(12.0, 16.0)]);
                let mut assigned = matrix;
                assigned += matrix;
                assigned -= Matrix::from_array([[E::zero(); 2]]);
                assigned *= e(2.0, 2.0);
                assert_eq!(assigned.into_array(), [vector.into_array()]);
                let mut temperature =
                    Enclosure::<Temperature>::parse_bounds("20 degC", "20 degC").unwrap();
                let original = temperature;
                let difference = Enclosure::point(5.0 * delta_kelvin).unwrap();
                temperature += difference;
                assert_eq!(temperature, original + difference);
                temperature -= difference;
                assert!(original.is_subset_of(temperature));
            }
        }
    };
}

precision!(single, f32);
precision!(double, f64);
