//! Integration tests for enclosure batches.

use thaum::ShapeError;
use thaum::Zero;
use thaum_arrays::{MatrixView, MatrixViewMut, QuantityMatrixViewExt, VectorView, VectorViewMut};
use thaum_interval::{self as enclosure, BatchError, Enclosure, EnclosureError};

macro_rules! precision {
    ($module:ident,$f:ident,$u:ty) => {
        mod $module {
            use super::*;
            fn p(x: $f) -> Enclosure<$f> {
                Enclosure::point(x).unwrap()
            }
            fn same(a: Enclosure<$f>, b: Enclosure<$f>) {
                assert_eq!(
                    a.bounds().map(|(a, b)| (a.to_bits(), b.to_bits())),
                    b.bounds().map(|(a, b)| (a.to_bits(), b.to_bits()))
                );
            }
            #[test]
            fn all_regimes_match_scalar_semantics() {
                let cases = [
                    Enclosure::empty(),
                    Enclosure::entire(),
                    p(0.),
                    p(-0.),
                    p(1.),
                    p(-1.),
                    Enclosure::from_bounds(1.1, 1.9).unwrap(),
                    Enclosure::from_bounds(-1.9, 1.1).unwrap(),
                    Enclosure::from_bounds(-2.8, -2.2).unwrap(),
                    Enclosure::from_bounds(0., $f::INFINITY).unwrap(),
                    Enclosure::from_bounds($f::NEG_INFINITY, 0.).unwrap(),
                    Enclosure::from_bounds($f::from_bits(1), $f::MIN_POSITIVE).unwrap(),
                    Enclosure::from_bounds(-$f::MIN_POSITIVE, -$f::from_bits(1)).unwrap(),
                    Enclosure::from_bounds($f::MAX / 2., $f::MAX).unwrap(),
                    p(-$f::MAX),
                    Enclosure::from_bounds(1., (1.0 as $f).next_up()).unwrap(),
                ];
                let mut a = Vec::new();
                let mut b = Vec::new();
                for &x in &cases {
                    for &y in &cases {
                        a.push(x);
                        b.push(y);
                    }
                }
                let mut output = vec![Enclosure::empty(); a.len()];
                enclosure::add_into(&a, &b, &mut output).unwrap();
                for ((&a, &b), &r) in a.iter().zip(&b).zip(&output) {
                    same(r, a + b);
                }
                enclosure::sub_into(&a, &b, &mut output).unwrap();
                for ((&a, &b), &r) in a.iter().zip(&b).zip(&output) {
                    same(r, a - b);
                }
                enclosure::mul_into(&a, &b, &mut output).unwrap();
                for ((&a, &b), &r) in a.iter().zip(&b).zip(&output) {
                    same(r, a * b);
                }
                let valid: Vec<_> = a
                    .into_iter()
                    .zip(b)
                    .filter(|(a, b)| a.checked_div(*b).is_ok())
                    .collect();
                let a: Vec<_> = valid.iter().map(|x| x.0).collect();
                let b: Vec<_> = valid.iter().map(|x| x.1).collect();
                enclosure::checked_div_into(&a, &b, &mut output[..a.len()]).unwrap();
                for ((&a, &b), &r) in a.iter().zip(&b).zip(&output) {
                    same(r, a.checked_div(b).unwrap());
                }
            }
            #[test]
            fn errors_are_atomic_and_empty_propagates_first() {
                let a = [Enclosure::empty(), p(1.), p(2.)];
                let b = [p(0.), p(1.), Enclosure::from_bounds(-1., 1.).unwrap()];
                let mut out = [p(99.); 3];
                assert_eq!(
                    enclosure::checked_div_into(&a, &b, &mut out),
                    Err(BatchError::Element {
                        index: 2,
                        source: EnclosureError::DivisionByZero
                    })
                );
                assert!(out.iter().all(|&x| x == p(99.)));
                assert!(matches!(
                    enclosure::add_into(&a, &b[..2], &mut out),
                    Err(ShapeError::LengthMismatch { .. })
                ));
                assert!(matches!(
                    enclosure::checked_div_into(&a, &b, &mut out[..2]),
                    Err(BatchError::Shape(_))
                ));
                assert!(out.iter().all(|&x| x == p(99.)));
                enclosure::checked_div_into(&a[..2], &b[..2], &mut out[..2]).unwrap();
                assert!(out[0].is_empty());
                same(out[1], p(1.));
                let mut none: [Enclosure<$f>; 0] = [];
                enclosure::add_into::<$f, $f>(&[], &[], &mut none).unwrap();
                enclosure::checked_div_into::<$f, $f>(&[], &[], &mut none).unwrap();
            }
            #[test]
            fn fused_reductions_keep_left_to_right_bounds() {
                let data = [p(1.1), p(-2.2), p(3.3), p($f::MAX), p($f::MAX), p(-$f::MAX)];
                let rhs = [p(-3.1); 6];
                let expected = data.iter().fold(Enclosure::zero(), |sum, &x| sum + x);
                same(enclosure::sum(&data), expected);
                let expected = data
                    .iter()
                    .zip(rhs)
                    .fold(Enclosure::zero(), |sum, (&a, b)| sum + a * b);
                same(enclosure::dot(&data, &rhs).unwrap(), expected);
                same(enclosure::sum::<$f>(&[]), p(0.));
                same(enclosure::dot::<$f, $f>(&[], &[]).unwrap(), p(0.));
                assert!(enclosure::dot(&data, &rhs[..2]).is_err());
                assert!(enclosure::sum(&[p(1.), Enclosure::empty()]).is_empty());
                assert!(
                    enclosure::dot(&[Enclosure::<$f>::empty()], &[p(1.)])
                        .unwrap()
                        .is_empty()
                );
                assert!(!Enclosure::<$f>::empty().is_zero());
                assert!(Enclosure::<$f>::zero().is_zero());
                same(Enclosure::<$f>::ZERO, p(0.0));
            }
            #[test]
            fn matrix_views_preserve_gaps_transposes_and_zero_depth() {
                let mut a = vec![p(17.); 100];
                let mut b = vec![p(23.); 100];
                for r in 0..3 {
                    for k in 0..5 {
                        a[2 + r * 17 + k * 2] =
                            Enclosure::from_bounds((r + k) as $f - 3.1, (r + k) as $f + 0.2)
                                .unwrap();
                    }
                }
                for c in 0..4 {
                    for k in 0..5 {
                        b[3 + c * 19 + k * 3] = p((c + k) as $f - 2.3);
                    }
                }
                let av = MatrixView::from_strided(&a[2..], 3, 5, 17, 2).unwrap();
                let bv = MatrixView::from_strided(&b[3..], 4, 5, 19, 3)
                    .unwrap()
                    .transpose();
                let mut out = vec![p(99.); 80];
                let output = MatrixViewMut::from_strided(&mut out[1..], 3, 4, 19, 3).unwrap();
                av.matmul_into(bv, output).unwrap();
                let mut touched = [false; 80];
                for r in 0..3 {
                    for c in 0..4 {
                        let expected =
                            (0..5).fold(Enclosure::zero(), |sum, k| sum + av[(r, k)] * bv[(k, c)]);
                        same(out[1 + r * 19 + c * 3], expected);
                        touched[1 + r * 19 + c * 3] = true;
                    }
                }
                for (i, &x) in out.iter().enumerate() {
                    if !touched[i] {
                        same(x, p(99.));
                    }
                }
                let vector = [p(1.1); 9];
                let rhs = VectorView::from_strided(&vector, 5, 2).unwrap();
                let mut y = [p(99.); 7];
                av.apply_into(rhs, VectorViewMut::from_strided(&mut y, 3, 3).unwrap())
                    .unwrap();
                for r in 0..3 {
                    same(
                        y[r * 3],
                        (0..5).fold(Enclosure::zero(), |sum, k| sum + av[(r, k)] * rhs[k]),
                    );
                }
                for i in [1, 2, 4, 5] {
                    same(y[i], p(99.));
                }
                let none: [Enclosure<$f>; 0] = [];
                let zero = MatrixView::from_row_major(&none, 3, 0)
                    .unwrap()
                    .matmul(MatrixView::from_row_major(&none, 0, 4).unwrap())
                    .unwrap();
                assert!(zero.view().iter().all(Zero::is_zero));
                let mut untouched = [p(99.); 4];
                assert!(
                    av.matmul_into(
                        bv,
                        MatrixViewMut::from_row_major(&mut untouched, 2, 2).unwrap()
                    )
                    .is_err()
                );
                assert!(untouched.into_iter().all(|x| x == p(99.)));
            }
            #[test]
            fn quantities_and_affine_differences_remain_typed() {
                use thaum_arrays::$f::*;
                let force = [Enclosure::point(2.0 * newton).unwrap(); 3];
                let length = [Enclosure::point(3.0 * meter).unwrap(); 3];
                let energy: Enclosure<Energy> = enclosure::dot(&force, &length).unwrap();
                assert!(energy.contains(18.0 * joule));
                let stiffness = thaum_arrays::DynamicMatrix::from_row_major_vec(
                    1,
                    3,
                    vec![Enclosure::point(2.0 * newton / meter).unwrap(); 3],
                )
                .unwrap();
                let result = stiffness
                    .view()
                    .apply(thaum_arrays::VectorView::from_slice(&length))
                    .unwrap();
                assert!(result[0].contains(18.0 * newton));
                let points = [Enclosure::point(celsius.at(20.0)).unwrap(); 2];
                let other = [Enclosure::point(celsius.at(10.0)).unwrap(); 2];
                let mut difference = [Enclosure::<TemperatureDifference>::empty(); 2];
                enclosure::sub_into(&points, &other, &mut difference).unwrap();
                assert!(enclosure::sum(&difference).contains(20.0 * delta_kelvin));
            }
        }
    };
}
precision!(single, f32, u32);
precision!(double, f64, u64);
