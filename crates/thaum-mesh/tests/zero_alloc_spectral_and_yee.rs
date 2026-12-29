//! Counting-allocator zero-allocation proofs (`alloc_count == 0`) for TH21 matrix-free
//! spectral-element operators (`SpectralElementOperator2D`, `SpectralElementOperator3D`),
//! `LOR` preconditioners (`LorPreconditioner2D`, `LorPreconditioner3D`), and cache-blocked
//! in-place Yee stencils (`grad_staggered_into`, `curl_staggered_into`, `div_staggered_into`),
//! plus exact bit-for-bit Yee parity checks and release throughput benchmarks.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use thaum::Coordinate;
use thaum::f64::*;
use thaum_geometry::f64::*;
use thaum_mesh::fem::{
    AoSoAWorkspace, ColoringDistance, ElementGeoAoSoA, HexSpectralMesh, LorPreconditioner2D,
    LorPreconditioner3D, QuadSpectralMesh, SpectralElementOperator2D, SpectralElementOperator3D,
    SpectralPreconditioner, SumFactorWorkspace, color_elements_by_shared_dofs_flat,
};
use thaum_mesh::{
    CellScalarField, NodalScalarField, RegionId, StaggeredEdgeField, StaggeredFaceField,
    StructuredGrid2D, StructuredGrid3D,
};

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static TEST_SERIAL: Mutex<()> = Mutex::new(());

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// SAFETY: forwards directly to `std::alloc::System` while counting allocations.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: identical layout forwarded to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: identical pointer and layout forwarded to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: identical arguments forwarded to `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = ALLOC_COUNT.load(Ordering::SeqCst);
    let out = f();
    let after = ALLOC_COUNT.load(Ordering::SeqCst);

    (out, after.saturating_sub(before))
}

struct YeeFrame;
impl Frame for YeeFrame {}

#[inline]
fn idx3(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    (k * ny + j) * nx + i
}

#[test]
fn spectral_element_apply_into_and_lor_apply_perform_zero_warm_allocations() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let grid2 =
        StructuredGrid2D::<YeeFrame>::uniform(Point3::origin(), 0.25 * meter, 0.25 * meter, 4, 4)
            .unwrap();
    let grid3 = StructuredGrid3D::<YeeFrame>::uniform(
        Point3::origin(),
        0.5 * meter,
        0.5 * meter,
        0.5 * meter,
        2,
        2,
        2,
    )
    .unwrap();

    for p in 1..=6 {
        // 2D spectral element + LOR
        let mesh2 = QuadSpectralMesh::from_structured_grid_2d(&grid2, p, RegionId(0)).unwrap();
        let op2 = SpectralElementOperator2D::new(&mesh2, |_| 1.0, |_| 1.0)
            .unwrap()
            .with_homogeneous_dirichlet(mesh2.boundary_dofs())
            .unwrap();
        let lor2 =
            LorPreconditioner2D::new(&mesh2, |_| 1.0, |_| 1.0, mesh2.boundary_dofs()).unwrap();

        let n2 = op2.num_dofs();
        let x2: Vec<f64> = (0..n2).map(|i| (i as f64 * 0.31).sin()).collect();
        let mut y2 = vec![0.0_f64; n2];
        let mut z2 = vec![0.0_f64; n2];
        let mut ws2 = SumFactorWorkspace::for_operator_2d(&op2);
        let mut lor_scratch2 = vec![0.0_f64; lor2.scratch_len()];

        // Warm-up
        op2.apply_into(&x2, &mut y2, &mut ws2).unwrap();
        lor2.apply_into(&y2, &mut z2, &mut lor_scratch2).unwrap();

        let ((), allocs_2d) = measure_allocs(|| {
            for _ in 0..8 {
                op2.apply_into(&x2, &mut y2, &mut ws2).unwrap();
                lor2.apply_into(&y2, &mut z2, &mut lor_scratch2).unwrap();
            }
        });

        assert_eq!(
            allocs_2d, 0,
            "2D p={p} SpectralElementOperator2D / LorPreconditioner2D allocated {allocs_2d} times in warm loop"
        );

        // 3D spectral element + LOR
        let mesh3 = HexSpectralMesh::from_structured_grid_3d(&grid3, p, RegionId(0)).unwrap();
        let op3 = SpectralElementOperator3D::new(&mesh3, |_| 1.0, |_| 1.0)
            .unwrap()
            .with_homogeneous_dirichlet(mesh3.boundary_dofs())
            .unwrap();
        let lor3 =
            LorPreconditioner3D::new(&mesh3, |_| 1.0, |_| 1.0, mesh3.boundary_dofs()).unwrap();

        let n3 = op3.num_dofs();
        let x3: Vec<f64> = (0..n3).map(|i| (i as f64 * 0.17).cos()).collect();
        let mut y3 = vec![0.0_f64; n3];
        let mut z3 = vec![0.0_f64; n3];
        let mut ws3 = SumFactorWorkspace::for_operator_3d(&op3);
        let mut lor_scratch3 = vec![0.0_f64; lor3.scratch_len()];

        op3.apply_into(&x3, &mut y3, &mut ws3).unwrap();
        lor3.apply_into(&y3, &mut z3, &mut lor_scratch3).unwrap();

        let ((), allocs_3d) = measure_allocs(|| {
            for _ in 0..4 {
                op3.apply_into(&x3, &mut y3, &mut ws3).unwrap();
                lor3.apply_into(&y3, &mut z3, &mut lor_scratch3).unwrap();
            }
        });

        assert_eq!(
            allocs_3d, 0,
            "3D p={p} SpectralElementOperator3D / LorPreconditioner3D allocated {allocs_3d} times in warm loop"
        );
    }

    // Also prove zero warm allocations on SIMD-wide ElementGeoAoSoA<4> (2D) & ElementGeoAoSoA<8> (3D).
    let mesh2 = QuadSpectralMesh::from_structured_grid_2d(&grid2, 3, RegionId(0)).unwrap();
    let op2 = SpectralElementOperator2D::new(&mesh2, |_| 1.0, |_| 1.0).unwrap();
    let col2 = color_elements_by_shared_dofs_flat(
        mesh2.num_dofs(),
        mesh2.elem_dofs_flat(),
        mesh2.elem_dof_count(),
        ColoringDistance::Distance1,
    )
    .unwrap();
    let pack2 =
        ElementGeoAoSoA::<4>::from_spectral_2d(&op2, mesh2.elem_dofs_flat(), &col2).unwrap();
    let x2: Vec<f64> = (0..op2.num_dofs())
        .map(|i| (i as f64 * 0.23).sin())
        .collect();
    let mut y2 = vec![0.0_f64; op2.num_dofs()];
    let mut ws_aosoa2 = AoSoAWorkspace::<4>::for_2d(op2.order());

    pack2
        .apply_spectral_2d_into(
            &op2,
            mesh2.rule().diff_matrix(),
            mesh2.rule().diff_transpose(),
            &x2,
            &mut y2,
            &mut ws_aosoa2,
        )
        .unwrap();

    let ((), aosoa2_allocs) = measure_allocs(|| {
        for _ in 0..8 {
            pack2
                .apply_spectral_2d_into(
                    &op2,
                    mesh2.rule().diff_matrix(),
                    mesh2.rule().diff_transpose(),
                    &x2,
                    &mut y2,
                    &mut ws_aosoa2,
                )
                .unwrap();
        }
    });
    assert_eq!(
        aosoa2_allocs, 0,
        "ElementGeoAoSoA<4> 2D allocated {aosoa2_allocs} times"
    );

    let mesh3 = HexSpectralMesh::from_structured_grid_3d(&grid3, 3, RegionId(0)).unwrap();
    let op3 = SpectralElementOperator3D::new(&mesh3, |_| 1.0, |_| 1.0).unwrap();
    let col3 = color_elements_by_shared_dofs_flat(
        mesh3.num_dofs(),
        mesh3.elem_dofs_flat(),
        mesh3.elem_dof_count(),
        ColoringDistance::Distance1,
    )
    .unwrap();
    let pack3 =
        ElementGeoAoSoA::<8>::from_spectral_3d(&op3, mesh3.elem_dofs_flat(), &col3).unwrap();
    let x3: Vec<f64> = (0..op3.num_dofs())
        .map(|i| (i as f64 * 0.19).cos())
        .collect();
    let mut y3 = vec![0.0_f64; op3.num_dofs()];
    let mut ws_aosoa3 = AoSoAWorkspace::<8>::for_3d(op3.order());

    pack3
        .apply_spectral_3d_into(
            &op3,
            mesh3.rule().diff_matrix(),
            mesh3.rule().diff_transpose(),
            &x3,
            &mut y3,
            &mut ws_aosoa3,
        )
        .unwrap();

    let ((), aosoa3_allocs) = measure_allocs(|| {
        for _ in 0..4 {
            pack3
                .apply_spectral_3d_into(
                    &op3,
                    mesh3.rule().diff_matrix(),
                    mesh3.rule().diff_transpose(),
                    &x3,
                    &mut y3,
                    &mut ws_aosoa3,
                )
                .unwrap();
        }
    });
    assert_eq!(
        aosoa3_allocs, 0,
        "ElementGeoAoSoA<8> 3D allocated {aosoa3_allocs} times"
    );
}

#[test]
fn yee_staggered_in_place_matches_scalar_reference_bit_for_bit_with_zero_allocations() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (nx, ny, nz) = (19_usize, 21_usize, 13_usize);
    let dx = 0.037_f64;
    let dy = 0.053_f64;
    let dz = 0.071_f64;

    let grid = StructuredGrid3D::<YeeFrame>::uniform(
        Point3::origin(),
        dx * meter,
        dy * meter,
        dz * meter,
        nx,
        ny,
        nz,
    )
    .unwrap();

    let phi = NodalScalarField::<Current, YeeFrame>::from_grid_fn(&grid, |p| {
        let [x, y, z] = p.coordinates().into_array();
        let xv = x.in_unit(meter);
        let yv = y.in_unit(meter);
        let zv = z.in_unit(meter);
        ((2.3 * xv + 0.4).sin() * (1.7 * yv - 0.2).cos() + 0.5 * zv * zv - 0.3 * xv * yv) * ampere
    });

    let h_edges = StaggeredEdgeField::<MagneticFieldStrength, YeeFrame>::from_grid_fn(&grid, |p| {
        let [x, y, z] = p.coordinates().into_array();
        let xv = x.in_unit(meter);
        let yv = y.in_unit(meter);
        let zv = z.in_unit(meter);
        YeeFrame::vector(
            [
                (1.5 * yv).sin() + 0.7 * zv * xv,
                (2.1 * zv).cos() - 0.4 * xv * yv,
                (1.9 * xv).sin() * (0.8 * yv).cos() + 0.2 * zv,
            ] * ampere_per_meter,
        )
    });

    // 1. Independent scalar reference for grad, curl, div.
    let nx1 = nx + 1;
    let ny1 = ny + 1;
    let nz1 = nz + 1;
    let p_vals = phi.values();

    let mut ref_gx = Vec::with_capacity(nx * ny1 * nz1);
    for k in 0..=nz {
        for j in 0..=ny {
            for i in 0..nx {
                let v = (p_vals[idx3(i + 1, j, k, nx1, ny1)].into_si()
                    - p_vals[idx3(i, j, k, nx1, ny1)].into_si())
                    / dx;
                ref_gx.push(v);
            }
        }
    }

    let mut ref_gy = Vec::with_capacity(nx1 * ny * nz1);
    for k in 0..=nz {
        for j in 0..ny {
            for i in 0..=nx {
                let v = (p_vals[idx3(i, j + 1, k, nx1, ny1)].into_si()
                    - p_vals[idx3(i, j, k, nx1, ny1)].into_si())
                    / dy;
                ref_gy.push(v);
            }
        }
    }

    let mut ref_gz = Vec::with_capacity(nx1 * ny1 * nz);
    for k in 0..nz {
        for j in 0..=ny {
            for i in 0..=nx {
                let v = (p_vals[idx3(i, j, k + 1, nx1, ny1)].into_si()
                    - p_vals[idx3(i, j, k, nx1, ny1)].into_si())
                    / dz;
                ref_gz.push(v);
            }
        }
    }

    let mut ref_cx = Vec::with_capacity(nx1 * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..=nx {
                let dhz_dy = (h_edges.z()[idx3(i, j + 1, k, nx1, ny1)].into_si()
                    - h_edges.z()[idx3(i, j, k, nx1, ny1)].into_si())
                    / dy;
                let dhy_dz = (h_edges.y()[idx3(i, j, k + 1, nx1, ny)].into_si()
                    - h_edges.y()[idx3(i, j, k, nx1, ny)].into_si())
                    / dz;
                ref_cx.push(dhz_dy - dhy_dz);
            }
        }
    }

    let mut ref_cy = Vec::with_capacity(nx * ny1 * nz);
    for k in 0..nz {
        for j in 0..=ny {
            for i in 0..nx {
                let dhx_dz = (h_edges.x()[idx3(i, j, k + 1, nx, ny1)].into_si()
                    - h_edges.x()[idx3(i, j, k, nx, ny1)].into_si())
                    / dz;
                let dhz_dx = (h_edges.z()[idx3(i + 1, j, k, nx1, ny1)].into_si()
                    - h_edges.z()[idx3(i, j, k, nx1, ny1)].into_si())
                    / dx;
                ref_cy.push(dhx_dz - dhz_dx);
            }
        }
    }

    let mut ref_cz = Vec::with_capacity(nx * ny * nz1);
    for k in 0..=nz {
        for j in 0..ny {
            for i in 0..nx {
                let dhy_dx = (h_edges.y()[idx3(i + 1, j, k, nx1, ny)].into_si()
                    - h_edges.y()[idx3(i, j, k, nx1, ny)].into_si())
                    / dx;
                let dhx_dy = (h_edges.x()[idx3(i, j + 1, k, nx, ny1)].into_si()
                    - h_edges.x()[idx3(i, j, k, nx, ny1)].into_si())
                    / dy;
                ref_cz.push(dhy_dx - dhx_dy);
            }
        }
    }

    // 2. Compare allocating API, in-place API, and scalar reference bit-for-bit.
    let grad_alloc = grid.grad_staggered(&phi).unwrap();
    let curl_alloc = grid.curl_staggered(&h_edges).unwrap();
    let div_alloc = grid.div_staggered(&curl_alloc).unwrap();

    let mut grad_buf = StaggeredEdgeField::<MagneticFieldStrength, YeeFrame>::zeros_for_grid(&grid);
    let mut curl_buf = StaggeredFaceField::<CurrentDensity, YeeFrame>::zeros_for_grid(&grid);
    let mut div_buf = CellScalarField::<ChargeDensityRate, YeeFrame>::zeros_for_grid(&grid);

    // Warm-up
    grid.grad_staggered_into(&phi, &mut grad_buf).unwrap();
    grid.curl_staggered_into(&h_edges, &mut curl_buf).unwrap();
    grid.div_staggered_into(&curl_buf, &mut div_buf).unwrap();

    // Exact bit-for-bit equality against scalar reference and legacy API.
    for (a, &b) in grad_buf.x().iter().zip(ref_gx.iter()) {
        assert_eq!(a.into_si().to_bits(), b.to_bits());
    }
    for (a, &b) in grad_buf.y().iter().zip(ref_gy.iter()) {
        assert_eq!(a.into_si().to_bits(), b.to_bits());
    }
    for (a, &b) in grad_buf.z().iter().zip(ref_gz.iter()) {
        assert_eq!(a.into_si().to_bits(), b.to_bits());
    }
    assert_eq!(grad_buf, grad_alloc);

    for (a, &b) in curl_buf.x().iter().zip(ref_cx.iter()) {
        assert_eq!(a.into_si().to_bits(), b.to_bits());
    }
    for (a, &b) in curl_buf.y().iter().zip(ref_cy.iter()) {
        assert_eq!(a.into_si().to_bits(), b.to_bits());
    }
    for (a, &b) in curl_buf.z().iter().zip(ref_cz.iter()) {
        assert_eq!(a.into_si().to_bits(), b.to_bits());
    }
    assert_eq!(curl_buf, curl_alloc);
    assert_eq!(div_buf, div_alloc);

    // Exact de Rham identities: div(curl(H)) == 0 and curl(grad(phi)) == 0.
    assert!(
        div_buf
            .values()
            .iter()
            .all(|v| v.abs() < 1e-10 * ampere_per_cubic_meter)
    );
    grid.curl_staggered_into(&grad_buf, &mut curl_buf).unwrap();
    assert!(
        curl_buf
            .x()
            .iter()
            .chain(curl_buf.y().iter())
            .chain(curl_buf.z().iter())
            .all(|v| v.abs() < 1e-10 * ampere_per_square_meter)
    );

    // 3. Hot loop MUST perform strictly zero heap allocations!
    let ((), warm_allocs) = measure_allocs(|| {
        for _ in 0..16 {
            grid.grad_staggered_into(&phi, &mut grad_buf).unwrap();
            grid.curl_staggered_into(&h_edges, &mut curl_buf).unwrap();
            grid.div_staggered_into(&curl_buf, &mut div_buf).unwrap();
        }
    });

    assert_eq!(
        warm_allocs, 0,
        "Yee in-place stencils performed {warm_allocs} heap allocations in warm loop"
    );
}

#[test]
#[ignore = "manual release benchmark for TH21 sum-factorization vs CSR, LOR p-independence, and Yee stencils"]
fn bench_th21_spectral_and_yee() {
    use core::f64::consts::PI;
    use std::time::Instant;
    use thaum_mesh::fem::{
        JacobiSpectralPreconditioner, LorBackend, assemble_spectral_load_3d, solve_spectral_pcg,
    };

    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());

    // 1. 3D Sum-Factorization vs Assembled CSR Matvec Throughput & LOR p-independence.
    println!("=== TH21 3D Spectral-Element Sum-Factorization vs Assembled CSR (3x3x3 hexes) ===");
    let grid3 = StructuredGrid3D::<YeeFrame>::uniform(
        Point3::origin(),
        (1.0 / 3.0) * meter,
        (1.0 / 3.0) * meter,
        (1.0 / 3.0) * meter,
        3,
        3,
        3,
    )
    .unwrap();

    for p in 2..=6 {
        let mesh = HexSpectralMesh::from_structured_grid_3d(&grid3, p, RegionId(0)).unwrap();
        let op = SpectralElementOperator3D::new(&mesh, |_| 1.0, |_| 1.0)
            .unwrap()
            .with_homogeneous_dirichlet(mesh.boundary_dofs())
            .unwrap();
        let csr = op.assemble_csr().unwrap();
        let n = op.num_dofs();
        let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.21).sin()).collect();
        let mut y_mf = vec![0.0_f64; n];
        let mut ws = SumFactorWorkspace::for_operator_3d(&op);

        // Warm-up
        op.apply_into(&x, &mut y_mf, &mut ws).unwrap();
        let _ = csr.matvec(&x).unwrap();

        let reps = 200_usize;

        let t0 = Instant::now();
        let ((), mf_allocs) = measure_allocs(|| {
            for _ in 0..reps {
                op.apply_into(&x, &mut y_mf, &mut ws).unwrap();
            }
        });
        let mf_us = t0.elapsed().as_secs_f64() * 1e6 / (reps as f64);

        let t1 = Instant::now();
        let mut csr_acc = 0.0_f64;
        for _ in 0..reps {
            let y_c = csr.matvec(&x).unwrap();
            csr_acc += y_c[0];
        }
        let csr_us = t1.elapsed().as_secs_f64() * 1e6 / (reps as f64);

        // LOR vs Jacobi PCG iteration counts
        let rhs = assemble_spectral_load_3d(&mesh, &op, |[x, y, z], _| {
            (3.0 * PI * PI + 1.0) * (PI * x).sin() * (PI * y).sin() * (PI * z).sin()
        })
        .unwrap();
        let lor_amg =
            LorPreconditioner3D::new(&mesh, |_| 1.0, |_| 1.0, mesh.boundary_dofs()).unwrap();
        let lor_exact = LorPreconditioner3D::with_backend(
            &mesh,
            |_| 1.0,
            |_| 1.0,
            mesh.boundary_dofs(),
            LorBackend::ExactInner {
                tol: 1e-10,
                max_iters: 64,
            },
        )
        .unwrap();
        let jac = JacobiSpectralPreconditioner::from_diagonal(&op.diagonal()).unwrap();

        let (_, rep_amg) = solve_spectral_pcg(&op, &lor_amg, &rhs, 1e-10, 200).unwrap();
        let (_, rep_exact) = solve_spectral_pcg(&op, &lor_exact, &rhs, 1e-10, 200).unwrap();
        let (_, rep_jac) = solve_spectral_pcg(&op, &jac, &rhs, 1e-10, 2000).unwrap();

        assert_eq!(mf_allocs, 0);
        let _ = csr_acc;

        println!(
            "p={p} | dofs={n:5} | csr_nnz={:8} | lor_nnz={:6} | mf={mf_us:7.1} us (allocs={mf_allocs}) | csr={csr_us:8.1} us | speedup={:5.2}x | iters: LOR-Exact={:2}, LOR-AMG={:2}, Jacobi={:3}",
            csr.nnz(),
            lor_amg.lor_matrix().nnz(),
            csr_us / mf_us,
            rep_exact.iterations,
            rep_amg.iterations,
            rep_jac.iterations,
        );
    }

    // 2. Yee Staggered Stencil Throughput on 48x48x48 grid.
    println!("=== TH21 Yee Staggered 48^3 Zero-Alloc In-Place vs Allocating ===");
    let n_yee = 48_usize;
    let yee_grid = StructuredGrid3D::<YeeFrame>::uniform(
        Point3::origin(),
        0.01 * meter,
        0.01 * meter,
        0.01 * meter,
        n_yee,
        n_yee,
        n_yee,
    )
    .unwrap();
    let phi = NodalScalarField::<Current, YeeFrame>::from_grid_fn(&yee_grid, |p| {
        let [x, y, z] = p.coordinates().into_array();
        (x.in_unit(meter) + 2.0 * y.in_unit(meter) - 3.0 * z.in_unit(meter)) * ampere
    });
    let mut grad_out =
        StaggeredEdgeField::<MagneticFieldStrength, YeeFrame>::zeros_for_grid(&yee_grid);
    let mut curl_out = StaggeredFaceField::<CurrentDensity, YeeFrame>::zeros_for_grid(&yee_grid);

    yee_grid.grad_staggered_into(&phi, &mut grad_out).unwrap();
    yee_grid
        .curl_staggered_into(&grad_out, &mut curl_out)
        .unwrap();

    let iters = 40_usize;
    let t_alloc = Instant::now();
    for _ in 0..iters {
        let g = yee_grid.grad_staggered(&phi).unwrap();
        let c = yee_grid.curl_staggered(&g).unwrap();
        assert!(!c.x().is_empty());
    }
    let alloc_ms = t_alloc.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    let t_inplace = Instant::now();
    let ((), yee_allocs) = measure_allocs(|| {
        for _ in 0..iters {
            yee_grid.grad_staggered_into(&phi, &mut grad_out).unwrap();
            yee_grid
                .curl_staggered_into(&grad_out, &mut curl_out)
                .unwrap();
        }
    });
    let inplace_ms = t_inplace.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    assert_eq!(yee_allocs, 0);
    println!(
        "Yee 48^3 grad+curl | alloc={alloc_ms:.3} ms/step | in_place_zero_alloc={inplace_ms:.3} ms/step (allocs={yee_allocs}) | speedup={:.2}x",
        alloc_ms / inplace_ms
    );
}
