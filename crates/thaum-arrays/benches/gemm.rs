//! RUSTFLAGS='-C target-cpu=native' cargo bench -p thaum-arrays --bench gemm > gemm.csv
//! GEMM_QUICK=1 selects a smaller smoke run. GEMM_TUNE=1 compares register tiles.
//! Accelerate is optional and linked only by this macOS benchmark.
use std::hint::black_box;
use std::time::{Duration, Instant};
use thaum_arrays::{DynamicMatrix, MatrixLayout, MatrixView, MatrixViewMut, QuantityMatrixViewExt};

// Compile the actual internal kernels for independent timing without adding
// benchmark controls to the public API. The library measurement uses matmul_into.
#[allow(dead_code, unused_macros)]
#[path = "../src/gemm/fallback.rs"]
mod gemm;

#[derive(Clone, Copy, Debug)]
enum Layout {
    Row,
    Column,
    Padded,
    Both,
}

impl Layout {
    fn matrix(self, rows: usize, cols: usize) -> MatrixLayout {
        match self {
            Self::Row => MatrixLayout::row_major(rows, cols, cols.max(1)),
            Self::Column => MatrixLayout::col_major(rows, cols, (rows + 11).max(1)),
            Self::Padded => MatrixLayout::row_major(rows, cols, cols + 17),
            Self::Both => MatrixLayout::strided(rows, cols, 2 * (3 * cols + 7), 3),
        }
        .unwrap()
    }
}

fn measure(quick: bool, mut run: impl FnMut()) -> (f64, f64, f64) {
    let target = Duration::from_millis(if quick { 1 } else { 5 });
    let count = if quick { 5 } else { 11 };
    let mut repeats = 1;
    loop {
        let start = Instant::now();
        for _ in 0..repeats {
            run();
        }
        if start.elapsed() >= target || repeats >= 1 << 20 {
            break;
        }
        repeats *= 2;
    }
    let mut samples = Vec::with_capacity(count);
    for _ in 0..count {
        let start = Instant::now();
        for _ in 0..repeats {
            run();
        }
        samples.push(start.elapsed().as_secs_f64() * 1e9 / repeats as f64);
    }
    samples.sort_by(f64::total_cmp);
    (samples[count / 2], samples[0], samples[count - 1])
}

// A direct gather/scatter adapter gives BLAS a reasonable end-to-end baseline
// for layouts it cannot represent. Setup allocates scratch once, outside timing.
#[cfg(target_os = "macos")]
fn copy<Q: Copy>(source: MatrixView<'_, Q>, mut destination: MatrixViewMut<'_, Q>) {
    assert_eq!(source.shape(), destination.shape());
    for r in 0..source.nrows() {
        for c in 0..source.ncols() {
            destination[(r, c)] = source[(r, c)];
        }
    }
}

#[cfg(target_os = "macos")]
mod accelerate {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        pub fn pthread_set_qos_class_self_np(class: u32, priority: i32) -> i32;
        pub fn BLASSetThreading(mode: u32) -> i32;
        pub fn cblas_sgemm(
            order: i32,
            ta: i32,
            tb: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
        pub fn cblas_dgemm(
            order: i32,
            ta: i32,
            tb: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f64,
            a: *const f64,
            lda: i32,
            b: *const f64,
            ldb: i32,
            beta: f64,
            c: *mut f64,
            ldc: i32,
        );
    }

    pub fn threads(single: bool) {
        // SDK thread_api.h: 1 is single-threaded, 0 is library-selected threading.
        assert_eq!(unsafe { BLASSetThreading(u32::from(single)) }, 0);
    }
}

macro_rules! precision {
    ($ty:ident, $blas:ident) => {
        mod $ty {
            use super::*;

            fn matrix(rows: usize, cols: usize, layout: Layout, seed: u64) -> DynamicMatrix<$ty> {
                // Deterministic finite, nonconstant values; padding is poisoned.
                DynamicMatrix::from_fn_with_layout(layout.matrix(rows, cols), <$ty>::NAN, |r, c| {
                    let mut v =
                        (r as u64 * 10007 + c as u64 * 7919 + seed).wrapping_mul(0x9e3779b97f4a7c15);
                    v = (v ^ (v >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    ((v >> 40) as $ty / (1u64 << 24) as $ty - 0.5) * 2.0
                })
                .unwrap()
            }

            fn verify(
                a: MatrixView<'_, $ty>,
                b: MatrixView<'_, $ty>,
                c: &DynamicMatrix<$ty>,
            ) {
                for r in 0..a.nrows() {
                    for j in 0..b.ncols() {
                        let mut reference = 0.0f64;
                        let mut magnitude = 0.0f64;
                        for k in 0..a.ncols() {
                            let term = a[(r, k)] as f64 * b[(k, j)] as f64;
                            reference += term;
                            magnitude += term.abs();
                        }
                        let error = (c[(r, j)] as f64 - reference).abs();
                        let bound =
                            8.0 * <$ty>::EPSILON as f64 * a.ncols().max(1) as f64 * magnitude + 1e-28;
                        assert!(
                            error <= bound,
                            "{} ({r},{j}): {} vs {reference}, error {error} > {bound}",
                            stringify!($ty),
                            c[(r, j)]
                        );
                    }
                }
                let (rs, cs) = c.strides();
                let mut logical = vec![false; c.as_buffer().len()];
                for r in 0..c.nrows() {
                    for j in 0..c.ncols() {
                        logical[r * rs + j * cs] = true;
                    }
                }
                for (i, &v) in c.as_buffer().iter().enumerate() {
                    assert!(logical[i] || v.is_nan(), "padding overwritten at {i}");
                }
            }

            fn report(
                quick: bool,
                label: &str,
                layout: Layout,
                a: &DynamicMatrix<$ty>,
                b: &DynamicMatrix<$ty>,
                c: &mut DynamicMatrix<$ty>,
                mut run: impl FnMut(
                    MatrixView<'_, $ty>,
                    MatrixView<'_, $ty>,
                    MatrixViewMut<'_, $ty>,
                ),
            ) {
                if let Ok(filter) = std::env::var("GEMM_KERNELS")
                    && !filter.split(',').any(|name| name == label)
                {
                    return;
                }
                // Every implementation must overwrite its own poisoned output;
                // a previous implementation's answer must not mask missed stores.
                c.as_buffer_mut().fill(<$ty>::NAN);
                run(a.view(), b.view(), c.view_mut());
                verify(a.view(), b.view(), c);
                let (median, min, max) = measure(quick, || {
                    run(
                        black_box(a.view()),
                        black_box(b.view()),
                        black_box(c.view_mut()),
                    );
                    black_box(c.as_buffer());
                });
                println!(
                    "{},{:?},{},{},{},{},{:.3},{:.3},{:.3},{:.3}",
                    stringify!($ty),
                    layout,
                    a.nrows(),
                    b.ncols(),
                    a.ncols(),
                    label,
                    median,
                    min,
                    max,
                    2.0 * a.nrows() as f64 * a.ncols() as f64 * b.ncols() as f64 / median
                );
            }

            #[cfg(target_os = "macos")]
            fn blas(
                a: MatrixView<'_, $ty>,
                b: MatrixView<'_, $ty>,
                mut c: MatrixViewMut<'_, $ty>,
            ) {
                let column = c.col_major_leading_dimension().is_some()
                    && c.row_major_leading_dimension().is_none();
                let (order, lda, ldb, ldc) = if column {
                    (
                        102,
                        a.col_major_leading_dimension().unwrap(),
                        b.col_major_leading_dimension().unwrap(),
                        c.col_major_leading_dimension().unwrap(),
                    )
                } else {
                    (
                        101,
                        a.row_major_leading_dimension().unwrap(),
                        b.row_major_leading_dimension().unwrap(),
                        c.row_major_leading_dimension().unwrap(),
                    )
                };
                // Views validate backing spans and injectivity; dimensions fit
                // i32 for all benchmark sizes. C is disjoint from both inputs.
                unsafe {
                    accelerate::$blas(
                        order,
                        111,
                        111,
                        a.nrows().try_into().unwrap(),
                        b.ncols().try_into().unwrap(),
                        a.ncols().try_into().unwrap(),
                        1.0,
                        a.as_ptr(),
                        lda.try_into().unwrap(),
                        b.as_ptr(),
                        ldb.try_into().unwrap(),
                        0.0,
                        c.as_mut_ptr(),
                        ldc.try_into().unwrap(),
                    );
                }
            }

            pub fn run(quick: bool, tune: bool) {
                let shapes: &[(usize, usize, usize)] = if quick {
                    &[(3, 3, 3), (32, 32, 32), (128, 128, 128), (31, 129, 67)]
                } else {
                    &[
                        (3, 3, 3),
                        (16, 16, 16),
                        (32, 32, 32),
                        (64, 64, 64),
                        (128, 128, 128),
                        (256, 256, 256),
                        (512, 512, 512),
                        (1024, 1024, 1024),
                        (31, 129, 67),
                        (192, 256, 128),
                        (1024, 32, 256),
                    ]
                };
                let selected: Vec<_> = std::env::var("GEMM_SIZES")
                    .ok()
                    .map(|s| {
                        s.split(',')
                            .map(|s| {
                                let dims: Vec<usize> = s
                                    .split('x')
                                    .map(|s| s.parse().expect("GEMM_SIZES contains integers"))
                                    .collect();
                                match dims.as_slice() {
                                    [n] => (*n, *n, *n),
                                    [m, k, n] => (*m, *k, *n),
                                    _ => panic!("use GEMM_SIZES=128,31x129x67"),
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_else(|| shapes.to_vec());
                for &(m, k, n) in &selected {
                    for layout in [Layout::Row, Layout::Column, Layout::Padded, Layout::Both] {
                        if let Ok(filter) = std::env::var("GEMM_LAYOUTS") {
                            if !filter
                                .split(',')
                                .any(|s| s.eq_ignore_ascii_case(&format!("{layout:?}")))
                            {
                                continue;
                            }
                        }
                        let a = matrix(m, k, layout, 17);
                        let b = matrix(k, n, layout, 941);
                        let mut c = DynamicMatrix::from_fn_with_layout(
                            layout.matrix(m, n),
                            <$ty>::NAN,
                            |_, _| <$ty>::NAN,
                        )
                        .unwrap();
                        report(quick, "basic", layout, &a, &b, &mut c, gemm::basic);
                        report(quick, "blocked", layout, &a, &b, &mut c, gemm::blocked);
                        report(quick, "library", layout, &a, &b, &mut c, |a, b, c| {
                            a.matmul_into(b, c).unwrap()
                        });
                        let _ = tune;
                        #[cfg(target_os = "macos")]
                        {
                            let mut pa = matrix(m, k, Layout::Row, 17);
                            let mut pb = matrix(k, n, Layout::Row, 941);
                            let mut pc = DynamicMatrix::<$ty>::try_zeros(m, n).unwrap();
                            for (single, label) in
                                [(true, "accelerate_single"), (false, "accelerate_default")]
                            {
                                accelerate::threads(single);
                                report(quick, label, layout, &a, &b, &mut c, |a, b, c| {
                                    if matches!(layout, Layout::Both) {
                                        copy(a, pa.view_mut());
                                        copy(b, pb.view_mut());
                                        blas(pa.view(), pb.view(), pc.view_mut());
                                        copy(pc.view(), c);
                                    } else {
                                        blas(a, b, c);
                                    }
                                });
                                // Compute-only lower bound for layouts CBLAS
                                // cannot represent; never call this end-to-end.
                                if matches!(layout, Layout::Both) {
                                    report(
                                        quick,
                                        &format!("{label}_prepacked"),
                                        layout,
                                        &pa,
                                        &pb,
                                        &mut pc,
                                        blas,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    };
}
precision!(f32, cblas_sgemm);
precision!(f64, cblas_dgemm);

fn main() {
    // Keep the calling thread in a performance-oriented scheduling class for
    // both Rust and BLAS. This setting ends with the benchmark process.
    #[cfg(target_os = "macos")]
    assert_eq!(
        unsafe { accelerate::pthread_set_qos_class_self_np(0x21, 0) },
        0
    );
    let quick = std::env::var_os("GEMM_QUICK").is_some();
    let tune = std::env::var_os("GEMM_TUNE").is_some();
    println!("precision,layout,m,n,k,kernel,median_ns,min_ns,max_ns,gflops");
    f32::run(quick, tune);
    f64::run(quick, tune);
}
