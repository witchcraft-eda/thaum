//! Exact parity and counting-allocator zero-allocation proofs for TH19
//! `BatchedTraceSpectralPlan` (zero-copy RFFT and Welch PSD / ASD over
//! multi-trace and `CornerSeries` waveforms).

#![cfg(feature = "spectral")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use thaum::Complex;
use thaum::f64::*;
use thaum_series::spectral::{
    BatchedTraceSpectralPlan, Detrend, WelchOptions, Window, rfft, welch_asd, welch_psd,
};
use thaum_series::{CornerSeries, CornerTag, Trace};
use thaum_signals::{CurrentNoiseDensity, CurrentPsd, VoltageNoiseDensity, VoltagePsd};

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

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    let err = (actual - expected).abs();

    assert!(
        err <= tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}"
    );
}

#[test]
fn batched_trace_spectral_plan_matches_legacy_and_performs_zero_warm_allocations() {
    let n = 512usize;
    let fs_hz = 1_000_000.0_f64;
    let dt = 1.0 / fs_hz;
    let times: Vec<Time> = (0..n).map(|i| (i as f64 * dt) * second).collect();

    let mut v_corners = CornerSeries::<Time, Voltage>::new(times.clone()).unwrap();
    let mut i_corners = CornerSeries::<Time, Current>::new(times.clone()).unwrap();

    for c in 0..6usize {
        let f_tone = 12_500.0 * (c as f64 + 1.0);
        let amp = 0.5 + 0.1 * (c as f64);

        let v_samples: Vec<Voltage> = (0..n)
            .map(|k| {
                let t = k as f64 * dt;
                (amp * (2.0 * core::f64::consts::PI * f_tone * t).sin() + 0.05 * ((k % 7) as f64))
                    * volt
            })
            .collect();
        let i_samples: Vec<Current> = (0..n)
            .map(|k| {
                let t = k as f64 * dt;
                (0.01 * amp * (2.0 * core::f64::consts::PI * f_tone * t).cos() + 0.002) * ampere
            })
            .collect();

        v_corners
            .push_corner(CornerTag::monte_carlo(c as u64), v_samples)
            .unwrap();
        i_corners
            .push_corner(CornerTag::monte_carlo(c as u64), i_samples)
            .unwrap();
    }

    let welch_opts = WelchOptions::new(128)
        .with_overlap(64)
        .with_window(Window::Hann)
        .with_detrend(Detrend::Constant);

    let mut plan = BatchedTraceSpectralPlan::new(n, welch_opts).unwrap();
    let rfft_bins = plan.rfft_bins().unwrap();
    let welch_bins = plan.welch_bins().unwrap();

    let mut rfft_freqs = vec![Frequency::ZERO; rfft_bins];
    let mut welch_freqs = vec![Frequency::ZERO; welch_bins];
    let mut v_rfft_all = vec![Complex::new(Voltage::ZERO, Voltage::ZERO); 6 * rfft_bins];
    let mut v_psd_all = vec![VoltagePsd::try_from_v2_per_hz(0.0).unwrap(); 6 * welch_bins];
    let mut v_asd_all =
        vec![VoltageNoiseDensity::try_from_psd_v2_per_hz(0.0).unwrap(); 6 * welch_bins];
    let mut i_psd_all = vec![CurrentPsd::try_from_a2_per_hz(0.0).unwrap(); 6 * welch_bins];
    let mut i_asd_all =
        vec![CurrentNoiseDensity::try_from_psd_a2_per_hz(0.0).unwrap(); 6 * welch_bins];

    // 1. Exact parity vs allocating `rfft`, `welch_psd`, and `welch_asd` across every corner.
    let fs_rfft = plan.rfft_corners_into(&v_corners, &mut v_rfft_all).unwrap();
    let fs_psd = plan
        .welch_psd_corners_into(&v_corners, &mut v_psd_all)
        .unwrap();
    let fs_asd = plan
        .welch_asd_corners_into(&v_corners, &mut v_asd_all)
        .unwrap();
    let _ = plan
        .welch_psd_corners_into(&i_corners, &mut i_psd_all)
        .unwrap();
    let _ = plan
        .welch_asd_corners_into(&i_corners, &mut i_asd_all)
        .unwrap();

    plan.rfft_frequencies_into(fs_rfft, &mut rfft_freqs)
        .unwrap();
    plan.welch_frequencies_into(fs_psd, &mut welch_freqs)
        .unwrap();
    assert_close(fs_rfft.in_unit(hertz), fs_hz, 1e-12, "fs_rfft");
    assert_close(fs_psd.in_unit(hertz), fs_hz, 1e-12, "fs_psd");
    assert_close(fs_asd.in_unit(hertz), fs_hz, 1e-12, "fs_asd");

    for c in 0..6 {
        let (_, v_trace) = v_corners.corner(c).unwrap();
        let (_, i_trace) = i_corners.corner(c).unwrap();

        let ref_spec = rfft(&v_trace).unwrap();
        let ref_v_psd = welch_psd(&v_trace, welch_opts).unwrap();
        let ref_v_asd = welch_asd(&v_trace, welch_opts).unwrap();
        let ref_i_psd = welch_psd(&i_trace, welch_opts).unwrap();
        let ref_i_asd = welch_asd(&i_trace, welch_opts).unwrap();

        for k in 0..rfft_bins {
            assert_close(
                rfft_freqs[k].in_unit(hertz),
                ref_spec.frequencies()[k].in_unit(hertz),
                1e-14,
                "rfft freq",
            );
            let actual = v_rfft_all[c * rfft_bins + k];
            let expected = ref_spec.bins()[k];
            assert_close(
                actual.re.in_unit(volt),
                expected.re.in_unit(volt),
                1e-14,
                "rfft re",
            );
            assert_close(
                actual.im.in_unit(volt),
                expected.im.in_unit(volt),
                1e-14,
                "rfft im",
            );
        }

        for k in 0..welch_bins {
            assert_close(
                welch_freqs[k].in_unit(hertz),
                ref_v_psd.axis()[k].in_unit(hertz),
                1e-14,
                "welch freq",
            );
            assert_close(
                v_psd_all[c * welch_bins + k].v2_per_hz(),
                ref_v_psd.values()[k].v2_per_hz(),
                1e-14,
                "welch v_psd",
            );
            assert_close(
                v_asd_all[c * welch_bins + k].nv_per_rthz(),
                ref_v_asd.values()[k].nv_per_rthz(),
                1e-14,
                "welch v_asd",
            );
            assert_close(
                i_psd_all[c * welch_bins + k].a2_per_hz(),
                ref_i_psd.values()[k].a2_per_hz(),
                1e-14,
                "welch i_psd",
            );
            assert_close(
                i_asd_all[c * welch_bins + k].na_per_rthz(),
                ref_i_asd.values()[k].na_per_rthz(),
                1e-14,
                "welch i_asd",
            );
        }
    }

    // Also test single-trace zero-alloc methods.
    let single_trace = Trace::new(times, v_corners.corner_values(0).unwrap().to_vec()).unwrap();
    let mut single_rfft = vec![Complex::new(Voltage::ZERO, Voltage::ZERO); rfft_bins];
    let mut single_psd = vec![VoltagePsd::try_from_v2_per_hz(0.0).unwrap(); welch_bins];
    let mut single_asd =
        vec![VoltageNoiseDensity::try_from_psd_v2_per_hz(0.0).unwrap(); welch_bins];

    // Warm-up single-trace paths
    let _ = plan
        .rfft_trace_into(&single_trace, &mut single_rfft)
        .unwrap();
    let _ = plan
        .welch_psd_trace_into(&single_trace, &mut single_psd)
        .unwrap();
    let _ = plan
        .welch_asd_trace_into(&single_trace, &mut single_asd)
        .unwrap();

    // 2. Hot multi-corner & single-trace loop MUST perform strictly zero heap allocations!
    let ((), warm_allocs) = measure_allocs(|| {
        for _ in 0..4 {
            plan.rfft_frequencies_into(fs_rfft, &mut rfft_freqs)
                .unwrap();
            plan.welch_frequencies_into(fs_psd, &mut welch_freqs)
                .unwrap();
            let _ = plan.rfft_corners_into(&v_corners, &mut v_rfft_all).unwrap();
            let _ = plan
                .welch_psd_corners_into(&v_corners, &mut v_psd_all)
                .unwrap();
            let _ = plan
                .welch_asd_corners_into(&v_corners, &mut v_asd_all)
                .unwrap();
            let _ = plan
                .welch_psd_corners_into(&i_corners, &mut i_psd_all)
                .unwrap();
            let _ = plan
                .rfft_trace_into(&single_trace, &mut single_rfft)
                .unwrap();
            let _ = plan
                .welch_psd_trace_into(&single_trace, &mut single_psd)
                .unwrap();
            let _ = plan
                .welch_asd_trace_into(&single_trace, &mut single_asd)
                .unwrap();
        }
    });

    assert_eq!(
        warm_allocs, 0,
        "BatchedTraceSpectralPlan performed {warm_allocs} heap allocations in warm loop"
    );
}

#[test]
#[ignore = "manual release benchmark for TH19 batched spectral speedup"]
fn bench_th19_batched_spectral_speedup() {
    use std::time::Instant;

    let n = 4096usize;
    let corners_count = 64usize;
    let fs_hz = 1_000_000.0_f64;
    let dt = 1.0 / fs_hz;
    let times: Vec<Time> = (0..n).map(|i| (i as f64 * dt) * second).collect();

    let mut v_corners = CornerSeries::<Time, Voltage>::new(times).unwrap();

    for c in 0..corners_count {
        let f_tone = 10_000.0 * ((c % 16) as f64 + 1.0);
        let amp = 0.5 + 0.01 * (c as f64);
        let samples: Vec<Voltage> = (0..n)
            .map(|k| {
                let t = k as f64 * dt;
                (amp * (2.0 * core::f64::consts::PI * f_tone * t).sin() + 0.02 * ((k % 5) as f64))
                    * volt
            })
            .collect();
        v_corners
            .push_corner(CornerTag::monte_carlo(c as u64), samples)
            .unwrap();
    }

    let welch_opts = WelchOptions::new(512)
        .with_overlap(256)
        .with_window(Window::Hann)
        .with_detrend(Detrend::Constant);

    let mut plan = BatchedTraceSpectralPlan::new(n, welch_opts).unwrap();
    let rfft_bins = plan.rfft_bins().unwrap();
    let welch_bins = plan.welch_bins().unwrap();
    let mut rfft_out = vec![Complex::new(Voltage::ZERO, Voltage::ZERO); corners_count * rfft_bins];
    let mut psd_out =
        vec![VoltagePsd::try_from_v2_per_hz(0.0).unwrap(); corners_count * welch_bins];

    // Warm up batched plan
    let _ = plan.rfft_corners_into(&v_corners, &mut rfft_out).unwrap();
    let _ = plan
        .welch_psd_corners_into(&v_corners, &mut psd_out)
        .unwrap();

    let t0 = Instant::now();
    let mut legacy_rfft_acc = 0.0_f64;
    for c in 0..corners_count {
        let (_, trace) = v_corners.corner(c).unwrap();
        let spec = rfft(&trace).unwrap();
        legacy_rfft_acc += spec.bins()[1].re.in_unit(volt);
    }
    let legacy_rfft_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    let ((), batched_rfft_allocs) = measure_allocs(|| {
        let _ = plan.rfft_corners_into(&v_corners, &mut rfft_out).unwrap();
    });
    let batched_rfft_ms = t1.elapsed().as_secs_f64() * 1e3;
    let batched_rfft_acc: f64 = (0..corners_count)
        .map(|c| rfft_out[c * rfft_bins + 1].re.in_unit(volt))
        .sum();

    let t2 = Instant::now();
    let mut legacy_welch_acc = 0.0_f64;
    for c in 0..corners_count {
        let (_, trace) = v_corners.corner(c).unwrap();
        let psd = welch_psd(&trace, welch_opts).unwrap();
        legacy_welch_acc += psd.values()[1].v2_per_hz();
    }
    let legacy_welch_ms = t2.elapsed().as_secs_f64() * 1e3;

    let t3 = Instant::now();
    let ((), batched_welch_allocs) = measure_allocs(|| {
        let _ = plan
            .welch_psd_corners_into(&v_corners, &mut psd_out)
            .unwrap();
    });
    let batched_welch_ms = t3.elapsed().as_secs_f64() * 1e3;
    let batched_welch_acc: f64 = (0..corners_count)
        .map(|c| psd_out[c * welch_bins + 1].v2_per_hz())
        .sum();

    assert_eq!(batched_rfft_allocs, 0);
    assert_eq!(batched_welch_allocs, 0);
    assert_close(batched_rfft_acc, legacy_rfft_acc, 1e-12, "bench rfft acc");
    assert_close(
        batched_welch_acc,
        legacy_welch_acc,
        1e-12,
        "bench welch acc",
    );

    println!(
        "[TH19 RFFT 64x4096] legacy_alloc={legacy_rfft_ms:.3} ms | batched_zero_copy={batched_rfft_ms:.3} ms (allocs={batched_rfft_allocs}) | speedup={:.2}x",
        legacy_rfft_ms / batched_rfft_ms
    );
    println!(
        "[TH19 Welch 64x4096] legacy_alloc={legacy_welch_ms:.3} ms | batched_zero_copy={batched_welch_ms:.3} ms (allocs={batched_welch_allocs}) | speedup={:.2}x",
        legacy_welch_ms / batched_welch_ms
    );
}
