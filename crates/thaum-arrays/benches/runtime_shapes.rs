//! Run with `cargo bench -p thaum-arrays --bench runtime_shapes`.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;
use thaum::Zero;

struct Counter;
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: Counter = Counter;

// Forward System's allocation contract unchanged; only count requests.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

const SAMPLES: usize = 15;
const SAMPLE_TIME: std::time::Duration = std::time::Duration::from_millis(2);

struct Stats {
    median: f64,
}

// Calibrate each sample's work, then report the median and observed min/max.
// Timing and allocation accounting exclude setup, validation, and sample storage.
fn measure(label: &str, mut run: impl FnMut()) -> Stats {
    let mut repeats = 1usize;
    loop {
        let start = Instant::now();
        for _ in 0..repeats {
            run();
        }
        if start.elapsed() >= SAMPLE_TIME || repeats >= 4_000_000 {
            break;
        }
        repeats *= 2;
    }

    let mut samples = Vec::with_capacity(SAMPLES);
    let before = ALLOCATIONS.load(Relaxed);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        for _ in 0..repeats {
            run();
        }
        samples.push(start.elapsed().as_secs_f64() * 1e9 / repeats as f64);
    }

    let allocations = ALLOCATIONS.load(Relaxed) - before;
    samples.sort_by(f64::total_cmp);
    let median = samples[SAMPLES / 2];
    println!(
        "{label:<30} {median:>11.1} ns median [{:>10.1}, {:>10.1}] {:>4.1} alloc/op",
        samples[0],
        samples[SAMPLES - 1],
        allocations as f64 / (SAMPLES * repeats) as f64
    );
    Stats { median }
}

// Local row-oriented references use the same typed view descriptors, shape
// checks, scalar arithmetic, output buffers, and optimization barriers as the
// library. Instantiating them with bare floats separately measures quantity cost.
fn row_apply<Q: Copy + std::ops::Mul<T>, T: Copy>(
    a: thaum_arrays::MatrixView<'_, Q>,
    x: thaum_arrays::VectorView<'_, T>,
    mut y: thaum_arrays::VectorViewMut<'_, Q::Output>,
) where
    Q::Output: thaum::Coordinate,
{
    use thaum::Coordinate;
    assert_eq!(a.ncols(), x.len());
    assert_eq!(a.nrows(), y.len());
    let cols = a.ncols();
    for (row, output) in a
        .as_row_major_slice()
        .unwrap()
        .chunks_exact(cols)
        .zip(y.as_mut_slice().unwrap())
    {
        let mut sum = <Q::Output as Coordinate>::Scalar::zero();
        for (&coefficient, &value) in row.iter().zip(x.as_slice().unwrap()) {
            sum += (coefficient * value).into_si();
        }
        *output = Coordinate::from_si(sum);
    }
}

fn row_product<Q: Copy + std::ops::Mul<T>, T: Copy>(
    a: thaum_arrays::MatrixView<'_, Q>,
    b: thaum_arrays::MatrixView<'_, T>,
    mut c: thaum_arrays::MatrixViewMut<'_, Q::Output>,
) where
    Q::Output: thaum::Coordinate,
{
    use thaum::Coordinate;
    assert_eq!(a.ncols(), b.nrows());
    assert_eq!((a.nrows(), b.ncols()), c.shape());
    let inner = a.ncols();
    let cols = b.ncols();
    for (a_row, c_row) in a
        .as_row_major_slice()
        .unwrap()
        .chunks_exact(inner)
        .zip(c.as_row_major_slice_mut().unwrap().chunks_exact_mut(cols))
    {
        c_row.fill(Coordinate::from_si(
            <Q::Output as Coordinate>::Scalar::zero(),
        ));
        for (&coefficient, b_row) in a_row
            .iter()
            .zip(b.as_row_major_slice().unwrap().chunks_exact(cols))
        {
            for (sum, &value) in c_row.iter_mut().zip(b_row) {
                *sum = Coordinate::from_si(sum.into_si() + (coefficient * value).into_si());
            }
        }
    }
}

macro_rules! precision {
    ($precision:ident) => {
        mod $precision {
            use super::*;
            use thaum_arrays::$precision::*;
            pub fn run() {
                println!(
                    "\n{}: {SAMPLES} samples, >=2 ms per sample; range is observed min/max",
                    stringify!($precision)
                );
                let fixed = Matrix3::from_array([[2.0 * newton / meter; 3]; 3]);
                let fixed_x = [1.0; 3] * meter;
                measure("fixed 3x3 apply", || {
                    black_box(black_box(fixed) * black_box(fixed_x));
                });
                for (rows, inner) in [(3, 3), (16, 24), (64, 96), (192, 256)] {
                    println!("apply {rows}x{inner}");
                    let raw_a = DynamicMatrix::from_row_major_vec(
                        rows,
                        inner,
                        (0..rows * inner)
                            .map(|i| ((i % 13) as $precision - 6.0) / 4.0)
                            .collect(),
                    )
                    .unwrap();
                    let raw_x: DynamicVector<$precision> = (0..inner)
                        .map(|i| ((i % 11) as $precision - 5.0) / 8.0)
                        .collect::<Vec<_>>()
                        .into();
                    let mut raw_y = DynamicVector::<$precision>::zeros(rows);
                    let a = raw_a.clone().map(|v| v * newton / meter);
                    let x = raw_x.clone().map(|v| v * meter);
                    let mut y = DynamicVector::<Force>::zeros(rows);
                    let raw = measure("raw row apply", || {
                        row_apply(
                            black_box(raw_a.view()),
                            black_box(raw_x.view()),
                            black_box(raw_y.view_mut()),
                        )
                    });
                    let reference = measure("typed row apply", || {
                        row_apply(
                            black_box(a.view()),
                            black_box(x.view()),
                            black_box(y.view_mut()),
                        )
                    });
                    assert_eq!(y.view().in_unit(newton), raw_y);
                    let library = measure("library apply_into", || {
                        black_box(a.view())
                            .apply_into(black_box(x.view()), black_box(y.view_mut()))
                            .unwrap();
                    });
                    assert_eq!(y.view().in_unit(newton), raw_y);
                    println!(
                        "library / typed row median: {:.3}x; library / raw row median: {:.3}x",
                        library.median / reference.median,
                        library.median / raw.median
                    );
                    measure("borrow transpose slice", || {
                        let _ = black_box(
                            black_box(a.view())
                                .transpose()
                                .slice(0..inner, 0..rows)
                                .unwrap(),
                        );
                    });
                    measure("row-major copy", || {
                        black_box(black_box(a.view()).to_owned());
                    });
                    measure("transpose packing", || {
                        black_box(black_box(a.view()).transpose().to_owned());
                    });
                    measure("numeric unit extraction", || {
                        black_box(black_box(&a).view().in_unit(newton / meter));
                    });
                }
                for (rows, inner, cols) in [
                    (3, 3, 3),
                    (16, 24, 8),
                    (16, 24, 65),
                    (64, 96, 64),
                    (192, 256, 128),
                ] {
                    println!("product {rows}x{inner} by {inner}x{cols}");
                    let raw_a = DynamicMatrix::from_row_major_vec(
                        rows,
                        inner,
                        (0..rows * inner)
                            .map(|i| ((i % 13) as $precision - 6.0) / 4.0)
                            .collect(),
                    )
                    .unwrap();
                    let raw_b = DynamicMatrix::from_row_major_vec(
                        inner,
                        cols,
                        (0..inner * cols)
                            .map(|i| ((i % 11) as $precision - 5.0) / 8.0)
                            .collect(),
                    )
                    .unwrap();
                    let mut raw_c = DynamicMatrix::<$precision>::try_zeros(rows, cols).unwrap();
                    let a = raw_a.clone().map(|v| v * newton / meter);
                    let b = raw_b.clone().map(|v| v * meter);
                    let mut c = DynamicMatrix::<Force>::try_zeros(rows, cols).unwrap();
                    let raw = measure("raw row product", || {
                        row_product(
                            black_box(raw_a.view()),
                            black_box(raw_b.view()),
                            black_box(raw_c.view_mut()),
                        )
                    });
                    let reference = measure("typed row product", || {
                        row_product(
                            black_box(a.view()),
                            black_box(b.view()),
                            black_box(c.view_mut()),
                        )
                    });
                    assert_eq!(c.view().in_unit(newton), raw_c);
                    let library = measure("library matmul_into", || {
                        black_box(a.view())
                            .matmul_into(black_box(b.view()), black_box(c.view_mut()))
                            .unwrap();
                    });
                    assert_eq!(c.view().in_unit(newton), raw_c);
                    println!(
                        "library / typed row median: {:.3}x; library / raw row median: {:.3}x",
                        library.median / reference.median,
                        library.median / raw.median
                    );
                }
            }
        }
    };
}
precision!(f32);
precision!(f64);

fn main() {
    f32::run();
    f64::run();
}
