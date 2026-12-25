//! Compare fixed-shape operators with their previous coordinate folds.
use std::{hint::black_box, time::Instant};

fn timed<T>(count: usize, f: &mut impl FnMut() -> T) -> f64 {
    // Keep a distinct output slot alive across iterations. Reusing an input's
    // temporary slot for a narrower result can measure store-forwarding stalls
    // from the benchmark itself, especially for two-component f32 vectors.
    let mut output = black_box(f());
    black_box(&mut output);
    let start = Instant::now();
    for _ in 0..count {
        output = f();
        black_box(&mut output);
    }
    start.elapsed().as_secs_f64()
}

fn calibrate<T>(f: &mut impl FnMut() -> T) -> usize {
    let mut count = 1;
    while timed(count, f) < 0.003 && count < 1 << 20 {
        count *= 2;
    }
    count
}

fn report<T>(label: &str, mut previous: impl FnMut() -> T, mut current: impl FnMut() -> T) {
    let pn = calibrate(&mut previous);
    let cn = calibrate(&mut current);
    let mut pt = [0.0; 11];
    let mut ct = [0.0; 11];
    for i in 0..11 {
        if i % 2 == 0 {
            pt[i] = timed(pn, &mut previous) * 1e9 / pn as f64;
            ct[i] = timed(cn, &mut current) * 1e9 / cn as f64;
        } else {
            ct[i] = timed(cn, &mut current) * 1e9 / cn as f64;
            pt[i] = timed(pn, &mut previous) * 1e9 / pn as f64;
        }
    }
    pt.sort_by(f64::total_cmp);
    ct.sort_by(f64::total_cmp);
    println!("{label},{:.3},{:.3}", pt[5], ct[5]);
}

macro_rules! precision {
    ($module:ident, $f:ident) => {
        mod $module {
            use super::*;
            use thaum::{Coordinate, DotProduct, Matrix, Vector};

            fn previous_matrix<const N: usize>(
                a: Matrix<$f, N, N>,
                b: Matrix<$f, N, N>,
            ) -> Matrix<$f, N, N> {
                Matrix::from_array(std::array::from_fn(|r| {
                    std::array::from_fn(|c| {
                        Coordinate::from_si(
                            (0..N).fold(0.0, |sum, k| sum + (a[(r, k)] * b[(k, c)]).into_si()),
                        )
                    })
                }))
            }

            fn previous_apply<const N: usize>(
                a: Matrix<$f, N, N>,
                b: Vector<$f, N>,
            ) -> Vector<$f, N> {
                Vector::from_array(a.into_array().map(|row| {
                    Coordinate::from_si(
                        row.into_iter()
                            .zip(b.into_array())
                            .fold(0.0, |sum, (a, b)| sum + (a * b).into_si()),
                    )
                }))
            }

            fn previous_dot<const N: usize>(a: Vector<$f, N>, b: Vector<$f, N>) -> $f {
                Coordinate::from_si(
                    a.into_array()
                        .into_iter()
                        .zip(b.into_array())
                        .fold(0.0, |sum, (a, b)| sum + a.dot_component(b).into_si()),
                )
            }

            fn close(a: $f, b: $f) {
                let (a, b) = (a as f64, b as f64);
                assert!((a - b).abs() <= 64.0 * $f::EPSILON as f64 * a.abs().max(1.0));
            }

            fn size<const N: usize>() {
                let a: Matrix<$f, N, N> = Matrix::from_array(std::array::from_fn(|r| {
                    std::array::from_fn(|c| (r + c + 1) as $f / 3.1)
                }));
                let b: Matrix<$f, N, N> = Matrix::from_array(std::array::from_fn(|r| {
                    std::array::from_fn(|c| (r + c + 2) as $f / 2.3)
                }));
                let x: Vector<$f, N> =
                    Vector::from_array(std::array::from_fn(|i| (i + 1) as $f / 1.7));
                let expected = previous_matrix(a, b);
                let actual = a * b;
                for r in 0..N {
                    for c in 0..N {
                        close(expected[(r, c)], actual[(r, c)]);
                    }
                }
                for (a, b) in previous_apply(a, x)
                    .into_array()
                    .into_iter()
                    .zip((a * x).into_array())
                {
                    close(a, b);
                }
                close(previous_dot(x, x), x.dot(x));
                report(
                    &format!("{},{N},matmul", stringify!($f)),
                    || previous_matrix(black_box(a), black_box(b)),
                    || black_box(a) * black_box(b),
                );
                report(
                    &format!("{},{N},matvec", stringify!($f)),
                    || previous_apply(black_box(a), black_box(x)),
                    || black_box(a) * black_box(x),
                );
                report(
                    &format!("{},{N},dot", stringify!($f)),
                    || previous_dot(black_box(x), black_box(x)),
                    || black_box(x).dot(black_box(x)),
                );
            }

            pub(super) fn run() {
                size::<2>();
                size::<3>();
                size::<8>();
            }
        }
    };
}

precision!(single, f32);
precision!(double, f64);

pub(super) fn run() {
    println!("precision,size,operation,previous_ns,current_ns");
    single::run();
    double::run();
}
