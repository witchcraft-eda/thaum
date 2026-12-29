//! Counting-allocator zero-allocation proof and release benchmark for TH19
//! `AlignedQuantityBuffer`, `Field3SoA`, and `Field3AoSoA` hot-loop operations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use thaum_arrays::f64::*;
use thaum_arrays::{AlignedQuantityBuffer, Field3AoSoA, Field3SoA};

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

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

#[test]
fn aligned_and_field3_warm_loops_perform_zero_heap_allocations() {
    let n = 1024usize;
    let mut a64: AlignedQuantityBuffer<Length, 64> =
        AlignedQuantityBuffer::try_from_fn(n, |i| (i as f64 * 0.01) * meter).unwrap();
    let b64: AlignedQuantityBuffer<Length, 64> =
        AlignedQuantityBuffer::try_from_fn(n, |i| ((i % 13) as f64 * 0.02) * meter).unwrap();
    let f128: AlignedQuantityBuffer<Force, 128> =
        AlignedQuantityBuffer::try_from_fn(n, |i| ((i % 7) as f64 + 1.0) * newton).unwrap();

    let mut r_soa: Field3SoA<Length, 64> = Field3SoA::try_zeros(n).unwrap();
    let f_soa: Field3SoA<Force, 64> = Field3SoA::try_zeros(n).unwrap();
    let mut r_aosoa: Field3AoSoA<Length, 8> = Field3AoSoA::try_zeros(n).unwrap();
    let f_aosoa: Field3AoSoA<Force, 8> = Field3AoSoA::try_zeros(n).unwrap();
    let mut work = vec![Energy::ZERO; n];
    let mut mags = vec![Length::ZERO; n];
    let mut torque_soa: Field3SoA<Torque, 64> = Field3SoA::try_zeros(n).unwrap();
    let mut torque_aosoa: Field3AoSoA<Torque, 8> = Field3AoSoA::try_zeros(n).unwrap();

    let ((), warm_allocs) = measure_allocs(|| {
        for _ in 0..8 {
            a64.try_add_assign(&b64).unwrap();
            a64.try_sub_assign(&b64).unwrap();
            a64.axpy(0.5, &b64).unwrap();
            a64.scale(0.5);
            let _w: Energy = a64.dot(&f128).unwrap();
            let _nrm = a64.norm_l2();
            let _fin = a64.is_finite();

            r_soa.scale(1.0);
            r_soa.magnitudes_into(&mut mags).unwrap();
            r_soa.dot_field_into(&f_soa, &mut work).unwrap();
            r_soa.cross_into(&f_soa, &mut torque_soa).unwrap();
            let _ = r_soa.frobenius_norm();

            r_aosoa.scale(1.0);
            r_aosoa.magnitudes_into(&mut mags).unwrap();
            r_aosoa.dot_field_into(&f_aosoa, &mut work).unwrap();
            r_aosoa.cross_into(&f_aosoa, &mut torque_aosoa).unwrap();
            let _ = r_aosoa.frobenius_norm();
        }
    });

    assert_eq!(
        warm_allocs, 0,
        "AlignedQuantityBuffer/Field3 hot loop performed {warm_allocs} allocations"
    );
}
