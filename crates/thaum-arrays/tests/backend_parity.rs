//! Public behavior must survive Cargo enabling acceleration through another dependency.
use thaum_arrays::{DynamicIter, DynamicIterMut, MatrixView, MatrixViewMut};

#[test]
fn view_iterators_support_debug_without_element_bounds() {
    struct Opaque;
    let mut samples = [Opaque, Opaque];
    let view = MatrixView::from_row_major(&samples, 1, 2).unwrap();
    let mut iter: DynamicIter<'_, Opaque> = view.iter();
    iter.next();
    assert!(format!("{iter:?}").contains("remaining: 1"));
    let mut view = MatrixViewMut::from_row_major(&mut samples, 2, 1).unwrap();
    let iter: DynamicIterMut<'_, Opaque> = view.iter_mut();
    assert!(format!("{iter:?}").contains("remaining: 2"));
}

#[test]
fn complex_views_borrow_the_callers_buffer() {
    use thaum::Complex;
    let mut values = [Complex::new(1.0, 2.0)];
    let mut view = MatrixViewMut::from_row_major(&mut values, 1, 1).unwrap();
    view[(0, 0)] += &Complex::new(1.0, 1.0);
    assert_eq!(values[0], Complex::new(2.0, 3.0));
}

#[test]
fn dense_matvec_dot_and_complex_matmul_match_reference() {
    use thaum::Complex;
    use thaum::f64::{Current, ElectricalConductance, ampere, siemens, volt};
    use thaum_arrays::{
        DynamicMatrix, DynamicVector, QuantityMatrixViewExt, QuantityVectorViewExt,
    };

    // Real typed G * v = i and dot product <v, i> = P
    let (m, n) = (13usize, 17usize);
    let g = DynamicMatrix::try_from_fn(m, n, |r, c| {
        (((r * 5 + c * 11) % 29) as f64 - 14.0) * 0.1 * siemens
    })
    .unwrap();
    let v = DynamicVector::from_fn(n, |c| (((c * 7 + 3) % 19) as f64 - 9.0) * 0.25 * volt);
    let i: DynamicVector<Current> = g.view().apply(v.view()).unwrap();
    assert_eq!(i.len(), m);
    for r in 0..m {
        let mut expected = 0.0_f64;
        for c in 0..n {
            expected += g[(r, c)].in_unit(siemens) * v[c].in_unit(volt);
        }
        assert!(
            (i[r].in_unit(ampere) - expected).abs() < 1e-11,
            "row {r}: got {}, expected {expected}",
            i[r].in_unit(ampere)
        );
    }

    let weights = DynamicVector::from_fn(m, |r| f64::midpoint(r as f64, 1.0));
    let i_dot = i.view().dot(weights.view()).unwrap();
    let expected_i: f64 = (0..m).map(|r| i[r].in_unit(ampere) * weights[r]).sum();
    assert!((i_dot.in_unit(ampere) - expected_i).abs() < 1e-10);
    let expected_norm = (0..m).fold(0.0_f64, |acc, r| acc.hypot(i[r].in_unit(ampere)));
    assert!((i.view().norm().in_unit(ampere) - expected_norm).abs() < 1e-11);

    // Complex typed admittance matrix * voltage matrix = current matrix
    let y = DynamicMatrix::try_from_fn(5, 6, |r, c| {
        Complex::new(
            ((r + c + 1) as f64) * 0.1 * siemens,
            ((r as f64 - c as f64) * 0.05) * siemens,
        )
    })
    .unwrap();
    let rhs = DynamicMatrix::try_from_fn(6, 4, |r, c| {
        Complex::new(
            ((r * 2 + c) as f64) * 0.2 * volt,
            ((c as f64 - r as f64) * 0.1) * volt,
        )
    })
    .unwrap();
    let out: DynamicMatrix<Complex<Current>> = y.view().matmul(rhs.view()).unwrap();
    assert_eq!(out.shape(), (5, 4));
    for r in 0..5 {
        for j in 0..4 {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for k in 0..6 {
                let yr = y[(r, k)].re.in_unit(siemens);
                let yi = y[(r, k)].im.in_unit(siemens);
                let vr = rhs[(k, j)].re.in_unit(volt);
                let vi = rhs[(k, j)].im.in_unit(volt);
                re += yr * vr - yi * vi;
                im += yr * vi + yi * vr;
            }
            assert!((out[(r, j)].re.in_unit(ampere) - re).abs() < 1e-11);
            assert!((out[(r, j)].im.in_unit(ampere) - im).abs() < 1e-11);
        }
    }
    let _type_check: ElectricalConductance = g[(0, 0)];
}
