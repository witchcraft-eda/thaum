//! Benchmarks for reductions.

use std::hint::black_box;
use std::mem::size_of;
use std::time::Instant;
use thaum::accumulation::{Accumulator, Kahan, Naive, SumExt, WideNeumaier};
use thaum::{RealScalar, SumAlgorithm};
use thaum_autodiff::Dual;

// Benchmark an alternative residual calculation behind the same policy API.
struct TwoSum;
impl SumAlgorithm for TwoSum {
    type State<S: RealScalar> = (S, S);

    fn start<S: RealScalar>() -> (S, S) {
        (S::zero(), S::zero())
    }

    fn add<S: RealScalar>((sum, correction): &mut (S, S), value: S) {
        let next = *sum + value;
        if next.is_finite() {
            let rounded_value = next - *sum;
            let residual = (*sum - (next - rounded_value)) + (value - rounded_value);
            *correction += residual;
        } else {
            *correction = S::zero();
        }
        *sum = next;
    }

    fn merge<S: RealScalar>(state: &mut (S, S), (other_sum, other_corr): (S, S)) {
        if !state.0.is_finite() || !other_sum.is_finite() {
            state.0 += other_sum;
            state.1 = S::zero();
            return;
        }
        Self::add(state, other_sum);
        if other_corr != S::zero() {
            Self::add(state, other_corr);
        }
    }

    fn total<S: RealScalar>((sum, correction): (S, S)) -> S {
        sum + correction
    }
}

fn measure<T>(
    label: &str,
    repeats: u32,
    discrepancy: impl Fn(T) -> f64,
    mut run: impl FnMut() -> T,
) {
    let error = discrepancy(run());
    let start = Instant::now();
    for _ in 0..repeats {
        black_box(run());
    }
    let ns = start.elapsed().as_secs_f64() * 1e9 / f64::from(repeats);
    println!("{label:<35} {ns:>10.1} ns/op   absolute error {error:e}");
}

macro_rules! benchmark_precision {
    ($scalar:ident, $large:expr) => {{
        use thaum::$scalar::*;

        println!("\n{}", stringify!($scalar));
        let pattern = [$large * meter, 1.0 * meter, -$large * meter];
        for (blocks, repeats) in [(1, 300_000), (1024, 5_000)] {
            // All policies stream the same preallocated input without buffering.
            let input = pattern.repeat(blocks);
            let error = |value: Length| (value.in_unit(meter) as f64 - blocks as f64).abs();
            println!("Sum of {} values", input.len());
            measure("Naive", repeats, error, || {
                black_box(&input).iter().sum_with::<Naive>()
            });
            measure("Kahan", repeats, error, || {
                black_box(&input).iter().sum_with::<Kahan>()
            });
            measure("Neumaier (.sum)", repeats, error, || {
                black_box(&input).iter().sum()
            });
            measure("TwoSum residual", repeats, error, || {
                black_box(&input).iter().sum_with::<TwoSum>()
            });
            measure("WideNeumaier", repeats, error, || {
                black_box(&input).iter().sum_with::<WideNeumaier>()
            });
            measure("Widen then add", repeats, error, || {
                let total = black_box(&input)
                    .iter()
                    .fold(0.0_f64, |sum, x| sum + f64::from(x.in_unit(meter)));
                (total as $scalar) * meter
            });
        }

        let matrix = Matrix3::from_array([pattern; 3]);
        let vector = Vector3::new(1.0, 1.0, 1.0);
        let error = |value: Vector3<Length>| {
            value
                .into_array()
                .map(|x| (x.in_unit(meter) as f64 - 1.0).abs())
                .into_iter()
                .fold(0.0, f64::max)
        };
        measure("3x3 * vector (ordinary)", 300_000, error, || {
            black_box(matrix) * black_box(vector)
        });
        measure("3x3 * vector (rounded, Neumaier)", 300_000, error, || {
            Vector3::from_array(black_box(matrix).into_array().map(|row| {
                row.into_iter()
                    .zip(black_box(vector).into_array())
                    .map(|(a, b)| a * b)
                    .sum()
            }))
        });
        measure("3x3 * vector (wide, FMA residual)", 300_000, error, || {
            black_box(matrix).mul_vector_accurate(black_box(vector))
        });

        let matrices = pattern.map(|value| Matrix3::from_array([[value; 3]; 3]));
        let error = |value: Matrix3<Length>| {
            value
                .into_array()
                .into_iter()
                .flatten()
                .map(|x| (x.in_unit(meter) as f64 - 1.0).abs())
                .fold(0.0, f64::max)
        };
        measure("sum 3 matrices (Naive)", 300_000, error, || {
            black_box(matrices).into_iter().sum_with::<Naive>()
        });
        measure("sum 3 matrices (Neumaier)", 300_000, error, || {
            black_box(matrices).into_iter().sum()
        });

        let one_seed = pattern.map(|x| Dual::new(x, x));
        let four_seeds = pattern.map(|x| Dual::new(x, [x; 4]));
        let error = |v: Length| (v.in_unit(meter) as f64 - 1.0).abs();
        measure(
            "Neumaier (one seed)",
            300_000,
            |x: Dual<Length, Length>| error(x.value).max(error(x.tangent)),
            || black_box(one_seed).into_iter().sum(),
        );
        measure(
            "Neumaier (four seeds)",
            300_000,
            |x: Dual<Length, [Length; 4]>| {
                x.tangent
                    .into_iter()
                    .map(error)
                    .fold(error(x.value), f64::max)
            },
            || black_box(four_seeds).into_iter().sum(),
        );
        println!(
            "State bytes (scalar / one seed / four seeds): {} / {} / {}",
            size_of::<Accumulator<Length>>(),
            size_of::<Accumulator<Dual<Length, Length>>>(),
            size_of::<Accumulator<Dual<Length, [Length; 4]>>>(),
        );
    }};
}

fn main() {
    benchmark_precision!(f32, 1e8);
    benchmark_precision!(f64, 1e16);
}
