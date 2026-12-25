//! End-to-end bulk API comparison using the actual public Enclosure storage.
use super::basic::measure_independent;
use std::hint::black_box;
use thaum::Zero;
use thaum_arrays::{MatrixView, MatrixViewMut, QuantityMatrixViewExt};
use thaum_interval::{self as enclosure, Enclosure};
fn report<A, B>(
    precision: &str,
    case: &str,
    op: &str,
    items: usize,
    mut scalar: impl FnMut() -> A,
    mut bulk: impl FnMut() -> B,
) {
    let (a, b, an, bn) = measure_independent(&mut scalar, &mut bulk);
    assert_eq!((a.allocations, b.allocations), (0., 0.));
    println!(
        "{precision},{case},{op},{items},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{an},{bn}",
        a.median / items as f64,
        a.min / items as f64,
        a.max / items as f64,
        b.median / items as f64,
        b.min / items as f64,
        b.max / items as f64,
        a.median / b.median
    );
}
macro_rules! elementwise {
    ($f:ident,$case:ident,$n:ident,$a:ident,$b:ident,$out:ident,$reference:ident,$name:ident,$a0:ident,$b0:ident,$expression:expr) => {{
        report(
            stringify!($f),
            $case,
            stringify!($name),
            $n,
            || {
                for ((&$a0, &$b0), out) in black_box($a.as_slice())
                    .iter()
                    .zip(black_box($b.as_slice()))
                    .zip(&mut $reference)
                {
                    *out = $expression;
                }
                black_box($reference.as_slice());
            },
            || {
                enclosure::$name(black_box(&$a), black_box(&$b), black_box(&mut $out)).unwrap();
                black_box($out.as_slice());
            },
        );
        assert_eq!($out, $reference);
    }};
}
macro_rules! suite {
    ($run:ident,$f:ident,$u:ty,$base:expr,$fraction:expr) => {
        fn $run() {
            for case in ["positive", "mixed_sign"] {
                for n in [256, 4096] {
                    let mut a = Vec::with_capacity(n);
                    let mut b = Vec::with_capacity(n);
                    let mut seed = 0x1305_9876_1234_abcd_u64;
                    for i in 0..n {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        let lo = $f::from_bits($base | ((seed as $u) & $fraction));
                        let hi = lo + 0.125;
                        let (lo, hi) = if case == "mixed_sign" {
                            match i % 3 {
                                0 => (-hi, lo),
                                1 => (-hi, -lo),
                                _ => (lo, hi),
                            }
                        } else {
                            (lo, hi)
                        };
                        a.push(Enclosure::from_bounds(lo, hi).unwrap());
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        let lo = 2. * $f::from_bits($base | ((seed as $u) & $fraction));
                        b.push(Enclosure::from_bounds(lo, lo + 0.25).unwrap());
                    }
                    let mut out = vec![Enclosure::empty(); n];
                    let mut reference = out.clone();
                    elementwise!($f, case, n, a, b, out, reference, add_into, x, y, x + y);
                    elementwise!($f, case, n, a, b, out, reference, sub_into, x, y, x - y);
                    elementwise!($f, case, n, a, b, out, reference, mul_into, x, y, x * y);
                    elementwise!(
                        $f,
                        case,
                        n,
                        a,
                        b,
                        out,
                        reference,
                        checked_div_into,
                        x,
                        y,
                        x.checked_div(y).unwrap()
                    );
                    let scalar_sum = || {
                        black_box(a.as_slice())
                            .iter()
                            .fold(Enclosure::zero(), |sum, &x| sum + x)
                    };
                    let bulk_sum = || enclosure::sum(black_box(&a));
                    assert_eq!(scalar_sum(), bulk_sum());
                    report(stringify!($f), case, "sum", n, scalar_sum, bulk_sum);
                    let scalar_dot = || {
                        black_box(a.as_slice())
                            .iter()
                            .zip(black_box(b.as_slice()))
                            .fold(Enclosure::zero(), |sum, (&x, &y)| sum + x * y)
                    };
                    let bulk_dot = || enclosure::dot(black_box(&a), black_box(&b)).unwrap();
                    assert_eq!(scalar_dot(), bulk_dot());
                    report(stringify!($f), case, "dot", n, scalar_dot, bulk_dot);
                }
            }
            for n in [16, 32] {
                let a: Vec<_> = (0..n * n)
                    .map(|i| {
                        Enclosure::from_bounds((i % 7) as $f - 3.1, (i % 7) as $f - 2.9).unwrap()
                    })
                    .collect();
                let b: Vec<_> = (0..n * n)
                    .map(|i| {
                        Enclosure::from_bounds((i % 5) as $f - 2.1, (i % 5) as $f - 1.9).unwrap()
                    })
                    .collect();
                let mut out = vec![Enclosure::empty(); n * n];
                let mut reference = out.clone();
                report(
                    stringify!($f),
                    "matrix",
                    "matmul_into",
                    n * n * n,
                    || {
                        let a = black_box(a.as_slice());
                        let b = black_box(b.as_slice());
                        for r in 0..n {
                            for c in 0..n {
                                reference[r * n + c] = (0..n).fold(Enclosure::zero(), |sum, k| {
                                    sum + a[r * n + k] * b[k * n + c]
                                });
                            }
                        }
                        black_box(reference.as_slice());
                    },
                    || {
                        MatrixView::from_row_major(black_box(&a), n, n)
                            .unwrap()
                            .matmul_into(
                                MatrixView::from_row_major(black_box(&b), n, n).unwrap(),
                                MatrixViewMut::from_row_major(black_box(&mut out), n, n).unwrap(),
                            )
                            .unwrap();
                        black_box(out.as_slice());
                    },
                );
                assert_eq!(out, reference);
            }
        }
    };
}
suite!(
    double,
    f64,
    u64,
    0x3ff0_0000_0000_0000,
    0x000f_ffff_ffff_ffff
);
suite!(single, f32, u32, 0x3f80_0000, 0x007f_ffff);
pub(super) fn run() {
    let a = [Enclosure::point(1.1f64).unwrap(); 256];
    let mut out = [Enclosure::empty(); 256];
    let start = std::time::Instant::now();
    while start.elapsed() < std::time::Duration::from_millis(250) {
        for (&x, dst) in black_box(a.as_slice()).iter().zip(&mut out) {
            *dst = x + x;
        }
        black_box(&out);
        enclosure::add_into(black_box(&a), black_box(&a), black_box(&mut out)).unwrap();
    }
    println!(
        "precision,case,operation,items,scalar_ns_per_item,scalar_min,scalar_max,bulk_ns_per_item,bulk_min,bulk_max,ratio,scalar_iterations,bulk_iterations"
    );
    double();
    single();
}
