//! Prepared public-operation comparison. f64 uses inari directly. The f32
//! reference uses f64 inari arithmetic and includes outward f32 output narrowing.
use super::ALLOCATIONS;
use inari::Interval;
use std::{
    hint::black_box,
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};
use thaum::RealScalar;
use thaum_interval::{Enclosure, EnclosureError, EnclosureScalar, EnclosureValue};

const SAMPLES: usize = 11;
const MIN_SAMPLE: Duration = Duration::from_millis(3);
const MAX_ITERATIONS: usize = 1 << 20;

#[derive(Clone, Copy)]
struct Case<F> {
    name: &'static str,
    left: Option<(F, F)>,
    right: Option<(F, F)>,
}

pub(super) struct Stats {
    pub(super) median: f64,
    pub(super) min: f64,
    pub(super) max: f64,
    pub(super) allocations: f64,
}
fn elapsed<T>(iterations: usize, f: &mut impl FnMut() -> T) -> Duration {
    let start = Instant::now();
    for _ in 0..iterations {
        black_box(f());
    }
    start.elapsed()
}
fn iterations<T>(f: &mut impl FnMut() -> T) -> usize {
    iterations_from(f, 256)
}
fn iterations_from<T>(f: &mut impl FnMut() -> T, mut count: usize) -> usize {
    while elapsed(count, f) < MIN_SAMPLE && count < MAX_ITERATIONS {
        count *= 2;
    }
    count
}
fn stats<T>(times: &mut [f64], f: &mut impl FnMut() -> T) -> Stats {
    times.sort_by(f64::total_cmp);
    let count = 1024;
    let before = ALLOCATIONS.load(Relaxed);
    for _ in 0..count {
        black_box(f());
    }
    let allocations = (ALLOCATIONS.load(Relaxed) - before) as f64 / count as f64;
    Stats {
        median: times[times.len() / 2],
        min: times[0],
        max: times[times.len() - 1],
        allocations,
    }
}
pub(super) fn measure<A, B>(
    a: &mut impl FnMut() -> A,
    b: &mut impl FnMut() -> B,
) -> (Stats, Stats, usize) {
    black_box(a());
    black_box(b());
    let count = iterations(a).max(iterations(b));
    let mut at = [0.; SAMPLES];
    let mut bt = [0.; SAMPLES];
    for i in 0..SAMPLES {
        // Alternate ordering to reduce bias from clock/thermal drift.
        let (x, y) = if i % 2 == 0 {
            (elapsed(count, a), elapsed(count, b))
        } else {
            let y = elapsed(count, b);
            (elapsed(count, a), y)
        };
        at[i] = x.as_secs_f64() * 1e9 / count as f64;
        bt[i] = y.as_secs_f64() * 1e9 / count as f64;
    }
    (stats(&mut at, a), stats(&mut bt, b), count)
}

// Large batched speed differences would otherwise make one side run hundreds
// of times longer per sample. Keep sample duration comparable on each side.
pub(super) fn measure_independent<A, B>(
    a: &mut impl FnMut() -> A,
    b: &mut impl FnMut() -> B,
) -> (Stats, Stats, usize, usize) {
    black_box(a());
    black_box(b());
    let an = iterations_from(a, 1);
    let bn = iterations_from(b, 1);
    let mut at = [0.; SAMPLES];
    let mut bt = [0.; SAMPLES];
    for i in 0..SAMPLES {
        let (x, y) = if i % 2 == 0 {
            (elapsed(an, a), elapsed(bn, b))
        } else {
            let y = elapsed(bn, b);
            (elapsed(an, a), y)
        };
        at[i] = x.as_secs_f64() * 1e9 / an as f64;
        bt[i] = y.as_secs_f64() * 1e9 / bn as f64;
    }
    (stats(&mut at, a), stats(&mut bt, b), an, bn)
}

fn external<F: RealScalar>(bounds: Option<(F, F)>) -> Interval {
    bounds.map_or(Interval::EMPTY, |(a, b)| {
        inari::interval!(a.to_f64(), b.to_f64()).unwrap()
    })
}
fn owned<F: EnclosureValue<Scalar = F> + EnclosureScalar>(bounds: Option<(F, F)>) -> Enclosure<F> {
    bounds.map_or_else(Enclosure::empty, |(a, b)| {
        Enclosure::from_bounds(a, b).unwrap()
    })
}
fn divide(a: Interval, b: Interval) -> Result<Interval, EnclosureError> {
    if a.is_empty() || b.is_empty() {
        return Ok(Interval::EMPTY);
    }
    if b.contains(0.) {
        return Err(EnclosureError::DivisionByZero);
    }
    Ok(a / b)
}
fn bounds64(x: Interval) -> Option<(f64, f64)> {
    (!x.is_empty()).then(|| (x.inf(), x.sup()))
}
fn narrow32(x: Interval) -> Option<(f32, f32)> {
    if x.is_empty() {
        return None;
    }
    let (lo, hi) = (x.inf(), x.sup());
    let (mut a, mut b) = (lo as f32, hi as f32);
    if f64::from(a) > lo {
        a = a.next_down();
    }
    if f64::from(b) < hi {
        b = b.next_up();
    }
    Some((a, b))
}
fn direct64(x: Interval) -> Interval {
    x
}
fn identity32(x: Option<(f32, f32)>) -> Option<(f32, f32)> {
    x
}

fn encoded<F: EnclosureScalar>(bounds: Option<(F, F)>) -> Option<(u64, u64)> {
    let bits = |v: F, upper: bool| {
        let bits = v.bits();
        if bits & !F::SIGN_BITS == 0 {
            if upper { 0 } else { F::SIGN_BITS }
        } else {
            bits
        }
    };
    bounds.map(|(a, b)| (bits(a, false), bits(b, true)))
}
fn width<F: RealScalar>(bounds: Option<(F, F)>) -> String {
    bounds.map_or_else(String::new, |(a, b)| {
        format!("{:.17e}", b.to_f64() - a.to_f64())
    })
}

fn verify<F>(
    a: Result<Enclosure<F>, EnclosureError>,
    b: Result<Option<(F, F)>, EnclosureError>,
    context: (&str, &str, &str),
) -> (&'static str, String, String)
where
    F: EnclosureValue<Scalar = F> + RealScalar + EnclosureScalar,
{
    let (precision, case, op) = context;
    match (a, b) {
        (Ok(a), Ok(b)) => {
            assert_eq!(encoded(a.bounds()), encoded(b), "{precision}/{case}/{op}");
            (
                if a.is_empty() { "empty" } else { "ok" },
                width(a.bounds()),
                width(b),
            )
        }
        (Err(EnclosureError::DivisionByZero), Err(EnclosureError::DivisionByZero)) => {
            ("zero-divisor", String::new(), String::new())
        }
        _ => panic!("domain mismatch for {precision}/{case}/{op}"),
    }
}

fn row<A, B>(
    precision: &str,
    case: &str,
    op: &str,
    mut a: impl FnMut() -> A,
    mut b: impl FnMut() -> B,
    verify: impl Fn(A, B) -> (&'static str, String, String),
) {
    // Verify before timing. Non-fallible operations return their actual public
    // interval types, without a synthetic Result wrapper affecting codegen.
    let (status, aw, bw) = verify(a(), b());
    let (a, b, iterations) = measure(&mut a, &mut b);
    assert_eq!(
        (a.allocations, b.allocations),
        (0., 0.),
        "allocation regression: {precision}/{case}/{op}"
    );
    println!(
        "{precision},{case},{op},{status},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.0},{:.0},{iterations},{aw},{bw}",
        a.median,
        a.min,
        a.max,
        b.median,
        b.min,
        b.max,
        a.median / b.median,
        a.allocations,
        b.allocations
    );
}

macro_rules! suite {
    ($function:ident,$f:ident,$large:expr,$small:expr,$finish:ident,$normalize:ident) => {
        fn $function() {
            let one: $f = 1.0;
            let cases = [
                Case {
                    name: "positive",
                    left: Some((1.25, 1.75)),
                    right: Some((2.25, 2.75)),
                },
                Case {
                    name: "rounded",
                    left: Some((1.1, 1.9)),
                    right: Some((2.2, 2.8)),
                },
                Case {
                    name: "negative",
                    left: Some((-1.75, -1.25)),
                    right: Some((-2.75, -2.25)),
                },
                Case {
                    name: "mixed",
                    left: Some((-1.75, 1.25)),
                    right: Some((0.75, 2.25)),
                },
                Case {
                    name: "nearby",
                    left: Some((one, one.next_up())),
                    right: Some((one.next_down(), one)),
                },
                Case {
                    name: "large-gap",
                    left: Some(($large, 2.0 * $large)),
                    right: Some(($small, 2.0 * $small)),
                },
                Case {
                    name: "subnormal",
                    left: Some(($f::from_bits(1), $f::from_bits(2))),
                    right: Some(($f::from_bits(1), $f::from_bits(3))),
                },
                Case {
                    name: "overflow",
                    left: Some(($f::MAX / 2.0, $f::MAX)),
                    right: Some((0.5, 2.0)),
                },
                Case {
                    name: "zero",
                    left: Some((0.0, 0.0)),
                    right: Some((1.0, 2.0)),
                },
                Case {
                    name: "rays",
                    left: Some((1.0, $f::INFINITY)),
                    right: Some((2.0, $f::INFINITY)),
                },
                Case {
                    name: "empty",
                    left: None,
                    right: Some((1.0, 2.0)),
                },
                Case {
                    name: "zero-divisor",
                    left: Some((-1.75, 1.25)),
                    right: Some((-2.25, 2.75)),
                },
            ];
            for case in cases {
                let (a, b) = (owned::<$f>(case.left), owned::<$f>(case.right));
                let (x, y) = (external(case.left), external(case.right));
                // Distinct monomorphized closures keep operation selection out
                // of timed loops. Both operands are opaque on every iteration.
                row(
                    stringify!($f),
                    case.name,
                    "add",
                    || black_box(a) + black_box(b),
                    || $finish(black_box(x) + black_box(y)),
                    |a, b| verify(Ok(a), Ok($normalize(b)), (stringify!($f), case.name, "add")),
                );
                row(
                    stringify!($f),
                    case.name,
                    "sub",
                    || black_box(a) - black_box(b),
                    || $finish(black_box(x) - black_box(y)),
                    |a, b| verify(Ok(a), Ok($normalize(b)), (stringify!($f), case.name, "sub")),
                );
                row(
                    stringify!($f),
                    case.name,
                    "mul",
                    || black_box(a) * black_box(b),
                    || $finish(black_box(x) * black_box(y)),
                    |a, b| verify(Ok(a), Ok($normalize(b)), (stringify!($f), case.name, "mul")),
                );
                row(
                    stringify!($f),
                    case.name,
                    "div",
                    || black_box(a).checked_div(black_box(b)),
                    || divide(black_box(x), black_box(y)).map($finish),
                    |a, b| verify(a, b.map($normalize), (stringify!($f), case.name, "div")),
                );
            }
        }
    };
}
suite!(double, f64, 1e300, 1e-300, direct64, bounds64);
suite!(single, f32, 1e30f32, 1e-30f32, narrow32, identity32);

pub(super) fn run() {
    println!(
        "precision,case,operation,result,owned_ns,owned_min_ns,owned_max_ns,reference_ns,reference_min_ns,reference_max_ns,ratio,owned_allocations,reference_allocations,iterations,owned_width,reference_width"
    );
    double();
    single();
}
