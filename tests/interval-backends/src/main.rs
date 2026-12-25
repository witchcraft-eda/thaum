//! Reproducible backend comparison; neither implementation is selected at runtime.
use num_bigint::BigInt;
use num_rational::BigRational;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};
use thaum::f64::*;
use thaum_interval::{Enclosure, EnclosureError};

mod basic;
mod bulk;
mod fixed;
#[cfg(target_arch = "aarch64")]
mod rounding;

struct Counter;
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOCATOR: Counter = Counter;
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}
fn measure<T>(name: &str, mut f: impl FnMut() -> T) {
    black_box(f());
    let timed = |count: usize, f: &mut dyn FnMut()| {
        let start = Instant::now();
        for _ in 0..count {
            f();
        }
        start.elapsed()
    };
    let mut call = || {
        black_box(f());
    };
    let mut count = 1;
    while timed(count, &mut call).as_millis() < 3 && count < 1 << 20 {
        count *= 2;
    }
    let mut times = [0.; 11];
    for value in &mut times {
        *value = timed(count, &mut call).as_secs_f64() * 1e9 / count as f64;
    }
    times.sort_by(f64::total_cmp);
    let before = ALLOCATIONS.load(Relaxed);
    for _ in 0..1024 {
        call();
    }
    let allocations = ALLOCATIONS.load(Relaxed) - before;
    println!(
        "{name}: {:.1} ns/op; {:.1} allocations/op",
        times[5],
        allocations as f64 / 1024.0
    );
}
// Minimal quantity adapter using inari for interval arithmetic and independent
// exact Fraction fixtures for certified decimal endpoints. The dimension-changing
// method retains the same registered physical relation as the owned implementation.
struct External<Q> {
    raw: inari::Interval,
    marker: std::marker::PhantomData<Q>,
}
impl<Q> Copy for External<Q> {}
impl<Q> Clone for External<Q> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<Q> External<Q> {
    fn new(raw: inari::Interval) -> Self {
        Self {
            raw,
            marker: std::marker::PhantomData,
        }
    }
}
impl External<Length> {
    fn speed(self, rhs: External<Time>) -> Result<External<Velocity>, EnclosureError> {
        if self.raw.is_empty() || rhs.raw.is_empty() {
            return Ok(External::new(inari::Interval::EMPTY));
        }
        if rhs.raw.contains(0.0) {
            return Err(EnclosureError::DivisionByZero);
        }
        Ok(External::new(self.raw / rhs.raw))
    }
}
fn exact_interval(numerator: i64, denominator: i64) -> inari::Interval {
    let value = BigRational::new(BigInt::from(numerator), BigInt::from(denominator));
    // Deliberately independent: binary search all positive binary64 encodings,
    // comparing exact dyadic values to the requested exact rational.
    let (mut lo, mut hi) = (0u64, f64::INFINITY.to_bits());
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if BigRational::from_float(f64::from_bits(mid)).unwrap() <= value {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if BigRational::from_float(f64::from_bits(lo)).unwrap() == value {
        hi = lo;
    }
    inari::interval!(f64::from_bits(lo), f64::from_bits(hi)).unwrap()
}
fn main() {
    if std::env::args().nth(1).as_deref() == Some("--bulk") {
        bulk::run();
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("--rounding") {
        #[cfg(target_arch = "aarch64")]
        rounding::run();
        #[cfg(not(target_arch = "aarch64"))]
        panic!("the direct FPCR comparison requires aarch64");
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("--basic") {
        basic::run();
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("--fixed") {
        fixed::run();
        return;
    }
    let distance = Enclosure::<Length>::parse_bounds("1.99 cm", "2.01 cm").unwrap();
    let time = Enclosure::<Time>::parse_bounds("0.9 s", "1.1 s").unwrap();
    let external_distance = External::<Length>::new(
        inari::interval!(
            exact_interval(199, 10000).inf(),
            exact_interval(201, 10000).sup()
        )
        .unwrap(),
    );
    let external_time = External::<Time>::new(
        inari::interval!(exact_interval(9, 10).inf(), exact_interval(11, 10).sup()).unwrap(),
    );
    let speed = distance
        .checked_div(time)
        .unwrap()
        .in_unit(meter / second)
        .unwrap();
    let external_speed = external_distance.speed(external_time).unwrap().raw;
    let (lo, hi) = speed.bounds().unwrap();
    assert!(lo <= external_speed.inf() && hi >= external_speed.sup());
    assert!(
        external_distance
            .speed(External::new(inari::interval!(-1.0, 1.0).unwrap()))
            .is_err()
    );
    println!(
        "f64 width: owned {:.17e}, inari {:.17e}",
        hi - lo,
        external_speed.wid()
    );
    measure("owned f64 prepared typed division", || {
        distance.checked_div(black_box(time)).unwrap()
    });
    measure("inari f64 prepared typed division", || {
        external_distance.speed(black_box(external_time)).unwrap()
    });
    measure("owned f64 exact decimal/unit input", || {
        Enclosure::<Length>::parse_bounds(black_box("1.99 cm"), "2.01 cm").unwrap()
    });
    measure("inari f64 exact rational input adapter", || {
        black_box(exact_interval(199, 10000));
        exact_interval(201, 10000)
    });
    measure("owned f64 output conversion", || {
        distance.in_unit(black_box(centimeter)).unwrap()
    });
    let external_centimeter = exact_interval(1, 100);
    let external_readings = external_distance.raw / external_centimeter;
    let (lo, hi) = distance.in_unit(centimeter).unwrap().bounds().unwrap();
    println!(
        "cm output width: owned {:.17e}, inari {:.17e}",
        hi - lo,
        external_readings.wid()
    );
    measure("inari f64 prepared output conversion", || {
        external_distance.raw / black_box(external_centimeter)
    });
    {
        use thaum::f32::*;
        let x = Enclosure::<Length>::parse_bounds("1.99 cm", "2.01 cm").unwrap();
        let t = Enclosure::<Time>::parse_bounds("0.9 s", "1.1 s").unwrap();
        let (lo, hi) = x
            .checked_div(t)
            .unwrap()
            .in_unit(meter / second)
            .unwrap()
            .bounds()
            .unwrap();
        println!("f32 width: {:.9e}", hi - lo);
        measure("owned f32 prepared typed division", || {
            x.checked_div(black_box(t)).unwrap()
        });
        measure("owned f32 output conversion", || {
            x.in_unit(black_box(centimeter)).unwrap()
        });
        measure("owned f32 exact decimal/unit input", || {
            Enclosure::<Length>::parse_bounds(black_box("1.99 cm"), "2.01 cm").unwrap()
        });
    }
}
