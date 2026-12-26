//! Integration tests for enclosure krawczyk.

#![cfg(feature = "linalg")]

use thaum_arrays::f64::*;
use thaum_interval::Enclosure;
use thaum_interval::{EnclosureSolveError, krawczyk_solve, krawczyk_solve_fixed};

/// Select one corner of the matrix and right-hand side in row-major order.
fn vertex<const N: usize>(a: &[[(f64, f64); N]; N], b: &[(f64, f64); N], mask: u32) -> Vec<f64> {
    let pick = |i, &(lo, hi): &(f64, f64)| if mask & (1_u32 << i) == 0 { lo } else { hi };
    let matrix = a
        .iter()
        .flatten()
        .enumerate()
        .map(|(i, v)| pick(i, v))
        .collect();
    let rhs = b
        .iter()
        .enumerate()
        .map(|(i, v)| pick(N * N + i, v))
        .collect();
    solve_point_system(N, matrix, rhs)
}

/// Solve a small dense `n x n` point system with Gaussian elimination and partial pivoting
/// in `f64` for exhaustive vertex-sweep verification.
fn solve_point_system(n: usize, mut a: Vec<f64>, mut b: Vec<f64>) -> Vec<f64> {
    for col in 0..n {
        let mut piv = col;
        let mut max_abs = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_abs {
                max_abs = v;
                piv = row;
            }
        }
        assert!(max_abs > 1e-12, "vertex matrix unexpectedly singular");
        if piv != col {
            for k in col..n {
                a.swap(col * n + k, piv * n + k);
            }
            b.swap(col, piv);
        }
        let diag = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / diag;
            for k in (col + 1)..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for k in (row + 1)..n {
            sum -= a[row * n + k] * x[k];
        }
        x[row] = sum / a[row * n + row];
    }
    x
}

fn interval_around_si(mid: f64, rel_tol: f64) -> (f64, f64) {
    let half = mid.abs() * rel_tol;
    (mid - half, mid + half)
}

#[test]
fn krawczyk_typed_2x2_resistive_divider_contains_all_64_vertices_at_1pct_and_5pct() {
    // 2-node resistive ladder nodal conductance matrix G * v = i:
    //   G = [[ 3 mS, -1 mS ],
    //        [-1 mS,  2 mS ]]
    //   i = [ 6 mA, 1 mA ]
    let g_nom = [[3.0e-3_f64, -1.0e-3], [-1.0e-3, 2.0e-3]];
    let i_nom = [6.0e-3_f64, 1.0e-3];

    for rel_tol in [0.01_f64, 0.05_f64] {
        let a_bounds: [[(f64, f64); 2]; 2] =
            g_nom.map(|row| row.map(|v| interval_around_si(v, rel_tol)));
        let b_bounds: [(f64, f64); 2] = i_nom.map(|v| interval_around_si(v, rel_tol));

        let a_mat = Matrix2::from_array(a_bounds.map(|row| {
            row.map(|(lo, hi)| Enclosure::from_bounds(lo * siemens, hi * siemens).unwrap())
        }));
        let b_vec = Vector::from_array(
            b_bounds.map(|(lo, hi)| Enclosure::from_bounds(lo * ampere, hi * ampere).unwrap()),
        );

        let v_enc: Vector<Enclosure<Voltage>, 2> = krawczyk_solve_fixed(&a_mat, &b_vec).unwrap();
        assert!(v_enc[0].is_bounded() && v_enc[1].is_bounded());

        // Exhaustive 2^(2^2 + 2) = 2^6 = 64 vertex sweep:
        let mut hull_min = [f64::INFINITY; 2];
        let mut hull_max = [f64::NEG_INFINITY; 2];
        for mask in 0u32..(1u32 << 6) {
            let v_pt = vertex(&a_bounds, &b_bounds, mask);
            for idx in 0..2 {
                hull_min[idx] = hull_min[idx].min(v_pt[idx]);
                hull_max[idx] = hull_max[idx].max(v_pt[idx]);
                assert!(
                    v_enc[idx].contains(v_pt[idx] * volt),
                    "tol={rel_tol} mask={mask} coord={idx}: {} V not contained in {:?}",
                    v_pt[idx],
                    v_enc[idx]
                );
            }
        }

        // Verify tightness: certified enclosure width stays close to the true vertex hull width.
        for idx in 0..2 {
            let exact_width = hull_max[idx] - hull_min[idx];
            let enc_width = v_enc[idx].width().unwrap().in_unit(volt);
            assert!(
                enc_width >= exact_width && enc_width < exact_width * 2.0,
                "enclosure width {enc_width} excessively wide vs true hull {exact_width}"
            );
        }
    }
}

#[test]
fn krawczyk_3x3_wheatstone_bridge_contains_all_4096_vertices_at_1pct_and_5pct() {
    // 3-node resistive bridge conductance matrix (dimensionless Number and typed Conductance):
    //   A_nom = [[ 4.0, -1.0, -1.0 ],
    //            [-1.0,  4.0, -1.0 ],
    //            [-1.0, -1.0,  5.0 ]]
    //   b_nom = [ 10.0, 2.0, 1.0 ]
    let a_nom = [[4.0_f64, -1.0, -1.0], [-1.0, 4.0, -1.0], [-1.0, -1.0, 5.0]];
    let b_nom = [10.0_f64, 2.0, 1.0];

    for rel_tol in [0.01_f64, 0.05_f64] {
        let a_bounds = a_nom.map(|row| row.map(|v| interval_around_si(v, rel_tol)));
        let b_bounds = b_nom.map(|v| interval_around_si(v, rel_tol));

        // 1. Dimensionless `Enclosure<Number>` solve:
        let a_num = DynamicMatrix::try_from_fn(3, 3, |r, c| {
            let (lo, hi) = a_bounds[r][c];
            Enclosure::from_bounds(Number::from(lo), Number::from(hi)).unwrap()
        })
        .unwrap();
        let b_num = DynamicVector::from_fn(3, |r| {
            let (lo, hi) = b_bounds[r];
            Enclosure::from_bounds(Number::from(lo), Number::from(hi)).unwrap()
        });
        let x_num = krawczyk_solve(a_num.view(), b_num.view()).unwrap();

        // 2. Typed `Enclosure<ElectricalConductance>` * `Voltage` = `Enclosure<Current>` solve:
        let a_cond = DynamicMatrix::try_from_fn(3, 3, |r, c| {
            let (lo, hi) = a_bounds[r][c];
            Enclosure::from_bounds(lo * siemens, hi * siemens).unwrap()
        })
        .unwrap();
        let b_curr = DynamicVector::from_fn(3, |r| {
            let (lo, hi) = b_bounds[r];
            Enclosure::from_bounds(lo * ampere, hi * ampere).unwrap()
        });
        let x_volt: DynamicVector<Enclosure<Voltage>> =
            krawczyk_solve(a_cond.view(), b_curr.view()).unwrap();

        // Exhaustive 2^(3^2 + 3) = 2^12 = 4096 vertex sweep!
        for mask in 0u32..(1u32 << 12) {
            let x_pt = vertex(&a_bounds, &b_bounds, mask);
            for idx in 0..3 {
                assert!(
                    x_num[idx].contains(Number::from(x_pt[idx])),
                    "Number bridge tol={rel_tol} mask={mask} coord={idx}: {} outside {:?}",
                    x_pt[idx],
                    x_num[idx]
                );
                assert!(
                    x_volt[idx].contains(x_pt[idx] * volt),
                    "Typed bridge tol={rel_tol} mask={mask} coord={idx}: {} V outside {:?}",
                    x_pt[idx],
                    x_volt[idx]
                );
            }
        }
    }
}

#[test]
fn krawczyk_reports_contraction_failed_when_interval_matrix_contains_singular_matrix() {
    // Case 1: Midpoint itself is singular ([[1, 1], [1, 1]] with ±5% tolerance).
    let near_one = Enclosure::from_bounds(Number::from(0.95), Number::from(1.05)).unwrap();
    let singular_mid =
        DynamicMatrix::from_row_major_vec(2, 2, vec![near_one, near_one, near_one, near_one])
            .unwrap();
    let rhs = DynamicVector::from(vec![
        Enclosure::point(Number::from(1.0)).unwrap(),
        Enclosure::point(Number::from(2.0)).unwrap(),
    ]);
    assert_eq!(
        krawczyk_solve(singular_mid.view(), rhs.view()).unwrap_err(),
        EnclosureSolveError::ContractionFailed
    );

    // Case 2: Midpoint is NONSINGULAR ([[1.0, 1.0], [1.0, 1.02]], det = 0.02 != 0),
    // but the interval entry [0.97, 1.07] contains 1.0, so [A] contains singular [[1, 1], [1, 1]]!
    let pt_one = Enclosure::point(Number::from(1.0)).unwrap();
    let crosses_singular = Enclosure::from_bounds(Number::from(0.97), Number::from(1.07)).unwrap();
    let contains_singular =
        DynamicMatrix::from_row_major_vec(2, 2, vec![pt_one, pt_one, pt_one, crosses_singular])
            .unwrap();
    assert_eq!(
        krawczyk_solve(contains_singular.view(), rhs.view()).unwrap_err(),
        EnclosureSolveError::ContractionFailed
    );
}

#[test]
fn krawczyk_handles_exact_point_systems_f32_precision_and_input_validation() {
    // Exact point system where [z] == [0, 0] still achieves strict interior inclusion!
    let a_pt = Matrix2::from_array([
        [
            Enclosure::point(2.0 * ohm).unwrap(),
            Enclosure::point(0.0 * ohm).unwrap(),
        ],
        [
            Enclosure::point(0.0 * ohm).unwrap(),
            Enclosure::point(4.0 * ohm).unwrap(),
        ],
    ]);
    let b_pt = Vector::from_array([
        Enclosure::point(6.0 * volt).unwrap(),
        Enclosure::point(12.0 * volt).unwrap(),
    ]);
    let i_sol: Vector<Enclosure<Current>, 2> = krawczyk_solve_fixed(&a_pt, &b_pt).unwrap();
    assert!(i_sol[0].contains(3.0 * ampere));
    assert!(i_sol[1].contains(3.0 * ampere));
    assert!(i_sol[0].width().unwrap().in_unit(ampere) < 1e-14);

    // Single-precision f32 namespace support:
    {
        use thaum::f32 as u32_ns;
        let a32 = u32_ns::Matrix2::from_array([
            [
                Enclosure::from_bounds(3.96 * u32_ns::siemens, 4.04 * u32_ns::siemens).unwrap(),
                Enclosure::from_bounds(-1.01 * u32_ns::siemens, -0.99 * u32_ns::siemens).unwrap(),
            ],
            [
                Enclosure::from_bounds(-1.01 * u32_ns::siemens, -0.99 * u32_ns::siemens).unwrap(),
                Enclosure::from_bounds(3.96 * u32_ns::siemens, 4.04 * u32_ns::siemens).unwrap(),
            ],
        ]);
        let b32 = u32_ns::Vector::from_array([
            Enclosure::point(3.0 * u32_ns::ampere).unwrap(),
            Enclosure::point(3.0 * u32_ns::ampere).unwrap(),
        ]);
        let v32 = krawczyk_solve_fixed(&a32, &b32).unwrap();
        assert!(v32[0].contains(1.0 * u32_ns::volt));
        assert!(v32[1].contains(1.0 * u32_ns::volt));
    }

    // Input error classifications:
    let non_square =
        DynamicMatrix::from_row_major_vec(1, 2, vec![Enclosure::point(1.0_f64).unwrap(); 2])
            .unwrap();
    let b1 = DynamicVector::from(vec![Enclosure::point(1.0_f64).unwrap()]);
    assert_eq!(
        krawczyk_solve(non_square.view(), b1.view()).unwrap_err(),
        EnclosureSolveError::DimensionMismatch {
            matrix: (1, 2),
            rhs: 1,
        }
    );

    let empty_a = DynamicMatrix::from_row_major_vec(1, 1, vec![Enclosure::<f64>::empty()]).unwrap();
    assert_eq!(
        krawczyk_solve(empty_a.view(), b1.view()).unwrap_err(),
        EnclosureSolveError::EmptyInput
    );

    let unbounded_a =
        DynamicMatrix::from_row_major_vec(1, 1, vec![Enclosure::<f64>::entire()]).unwrap();
    assert_eq!(
        krawczyk_solve(unbounded_a.view(), b1.view()).unwrap_err(),
        EnclosureSolveError::UnboundedInput
    );
}
