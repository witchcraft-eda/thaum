//! Isolate the allocation counter in a single-test binary.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    fmt::Write,
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};
use thaum::f64::*;

struct Counter;

#[global_allocator]
static ALLOCATOR: Counter = Counter;
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: All requests are forwarded to System with the original layout.
// The default implementations of realloc and alloc_zeroed also call alloc.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn conversions_and_readings_do_not_allocate() {
    let pitch = UnitDefinition::exact_ratio(
        "long_fixture_pitch_instrument",
        "fixture pitch",
        1,
        50,
        meter,
    )
    .unwrap();
    let mut output = String::with_capacity(128);
    let speed = black_box(3.0) * meter / second;

    let start = ALLOCATIONS.load(Relaxed);
    let metric = millimeter / second;
    let custom = pitch.unit() / second;
    let value = speed.in_unit(metric);
    write!(
        output,
        "{} = {}",
        speed.display_in(metric),
        speed.display_in(custom)
    )
    .unwrap();
    let count = ALLOCATIONS.load(Relaxed) - start;

    assert_eq!(count, 0);
    assert_eq!(value, 3000.0);
    assert_eq!(output, "3000 mm/s = 150 long_fixture_pitch_instrument/s");

    #[cfg(feature = "series")]
    check_series_allocations();
}

#[cfg(feature = "series")]
fn check_series_allocations() {
    let readings =
        thaum::series::PrefixedSeries::<Voltage>::from_parts("m", "V", vec![125.; 8192]).unwrap();
    let mut converted = vec![0.; readings.len()];
    let times: Vec<_> = (0..readings.len()).map(|i| i as f64).collect();

    let start = ALLOCATIONS.load(Relaxed);
    assert_eq!(
        (0..readings.len())
            .map(|i| readings.get_si(i).unwrap())
            .sum::<f64>(),
        1024.
    );
    assert_eq!(readings.iter_si().sum::<f64>(), 1024.);
    readings.copy_si_into(&mut converted).unwrap();
    assert_eq!(readings.iter_quantities().next_back(), Some(0.125 * volt));
    assert_eq!(readings.mean_si(), Some(0.125));
    assert_eq!(readings.rms_si(), Some(0.125));
    assert_eq!(
        readings.trapezoidal_integral_si(&times).unwrap(),
        8191. * 0.125
    );
    assert_eq!(ALLOCATIONS.load(Relaxed) - start, 0);
    assert!(converted.iter().all(|&value| value == 0.125));
}
