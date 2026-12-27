//! Isolate the allocation counter in a single-test binary covering zero-allocation
//! hot paths across `thaum-core` and every enabled workspace crate.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    fmt::Write,
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};
use thaum::f64::*;

struct Counter;

#[global_allocator]
static ALLOCATOR: Counter = Counter;
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static THREAD_ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: All requests are forwarded to System with the original layout.
// The default implementations of realloc and alloc_zeroed also call alloc.
// `THREAD_ALLOCATIONS` is `const`-initialized static TLS and never allocates.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        let _ = THREAD_ALLOCATIONS.try_with(|c| c.set(c.get().wrapping_add(1)));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[inline]
fn snapshot_allocs() -> (usize, usize) {
    let global = ALLOCATIONS.load(Relaxed);
    let thread = THREAD_ALLOCATIONS.with(Cell::get);
    (global, thread)
}

#[inline]
fn assert_zero_allocs(before: (usize, usize), label: &str) {
    let after = snapshot_allocs();
    assert_eq!(after.1 - before.1, 0, "{label} allocated on current thread");
    assert_eq!(after.0 - before.0, 0, "{label} allocated globally");
}

#[test]
fn hot_paths_do_not_allocate() {
    check_core_allocations();

    #[cfg(feature = "series")]
    check_series_allocations();

    #[cfg(feature = "arrays")]
    check_arrays_allocations();

    #[cfg(feature = "simd")]
    check_simd_allocations();

    #[cfg(feature = "tables")]
    check_tables_allocations();

    #[cfg(feature = "autodiff")]
    autodiff_hot_path::check();

    #[cfg(feature = "geometry")]
    geometry_hot_path::check();

    #[cfg(feature = "linalg-dense")]
    check_linalg_allocations();

    #[cfg(feature = "materials")]
    check_materials_allocations();

    #[cfg(feature = "mesh")]
    check_mesh_predicate_allocations();

    check_dbu_allocations();
}

fn check_core_allocations() {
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

    let before = snapshot_allocs();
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
    assert_zero_allocs(before, "thaum-core conversion/display hot path");
    assert_eq!(value, 3000.0);
    assert_eq!(output, "3000 mm/s = 150 long_fixture_pitch_instrument/s");

    // Warm typed Quantity<T>, Temperature, and Reading arithmetic/conversion loops.
    let voltages: Vec<Voltage> = (1..=256).map(|i| (i as f64 * 0.01) * volt).collect();
    let currents: Vec<Current> = (1..=256).map(|i| (i as f64 * 0.002) * ampere).collect();
    let readings: Vec<_> = (0..256)
        .map(|i| celsius.reading(-40.0 + i as f64 * 0.5))
        .collect();
    let mut power_acc = Power::ZERO;
    let mut energy_acc = Energy::ZERO;
    let mut temp_f_sum = 0.0_f64;
    let dt = black_box(1.0) * millisecond;

    let before = snapshot_allocs();
    for ((&v, &i), &r) in voltages.iter().zip(&currents).zip(&readings) {
        let p: Power = v * i;
        let r_ohm: Resistance = v / i;
        let check_v: Voltage = r_ohm * i;
        power_acc += p;
        energy_acc += (check_v * i) * dt;
        temp_f_sum += r.in_unit(imperial::fahrenheit);
        temp_f_sum += r.into_quantity().in_unit(kelvin);
    }
    assert_zero_allocs(before, "thaum-core typed Quantity/Reading warm loop");
    assert!(black_box(power_acc).in_unit(watt) > 0.0);
    assert!(black_box(energy_acc).in_unit(millijoule) > 0.0);
    assert!(black_box(temp_f_sum).is_finite());

    // Zero-allocation SPICE & UCUM parsing hot paths (including Unicode SPICE glyphs).
    let hybrid = thaum::SpiceDialect::hybrid();
    let strict = thaum::SpiceDialect::strict();
    let spice_samples = [
        "10k",
        "4.7pF",
        "100µH",
        "15.50 MHz",
        "24 MΩ",
        "−1.25e-9s",
        "25°C",
    ];
    let spice_leading_samples = ["dc 3.3V ac 1", "dc 10 mV ac 1", "ac 100µV phase 45"];

    let before = snapshot_allocs();
    let mut spice_sum = 0.0_f64;
    for &s in black_box(&spice_samples) {
        if let Some((v, _)) = hybrid.parse_scalar_with_tail(s) {
            spice_sum += v;
        }
        if let Some((v, _)) = strict.parse_scalar_with_tail(s) {
            spice_sum += v;
        }
    }
    for &s in black_box(&spice_leading_samples) {
        if let Some((v, _)) = hybrid.parse_leading_with_tail(s) {
            spice_sum += v;
        }
    }
    let r_spice: Resistance = hybrid.parse_quantity(black_box("4.7 kΩ")).unwrap();
    let r_ucum: Resistance = thaum::ucum::parse_ucum_quantity(black_box("2.2 kOhm")).unwrap();
    let t_ucum: Temperature = thaum::ucum::parse_ucum_temperature(black_box("25 Cel")).unwrap();
    let d_ucum = thaum::ucum::parse_ucum_dyn(black_box("4184 J/(kg.K)")).unwrap();
    assert_zero_allocs(before, "thaum-core SPICE & UCUM zero-alloc parse hot paths");
    assert!(black_box(spice_sum).is_finite());
    assert_eq!(r_spice, 4700.0 * ohm);
    assert_eq!(r_ucum, 2200.0 * ohm);
    assert_eq!(t_ucum.as_kelvin(), 298.15);
    assert_eq!(d_ucum.si(), 4184.0);
}

#[cfg(feature = "series")]
fn check_series_allocations() {
    use thaum::series::{
        DigitalTrack, DigitalTransition, EnvelopeColumn, LogicBit, LogicValue, PrefixedSeries,
        Trace, WaveformPyramid,
    };

    let readings = PrefixedSeries::<Voltage>::from_parts("m", "V", vec![125.; 8192]).unwrap();
    let mut converted = vec![0.; readings.len()];
    let times: Vec<_> = (0..readings.len()).map(|i| i as f64).collect();

    let before = snapshot_allocs();
    let indexed_sum: f64 = (0..readings.len())
        .map(|i| readings.get_si(i).unwrap())
        .sum();
    let iter_sum: f64 = readings.iter_si().sum();
    readings.copy_si_into(&mut converted).unwrap();
    let last = readings.iter_quantities().next_back();
    let mean = readings.mean_si();
    let rms = readings.rms_si();
    let integral = readings.trapezoidal_integral_si(&times).unwrap();
    assert_zero_allocs(before, "PrefixedSeries hot paths");
    assert_eq!(indexed_sum, 1024.);
    assert_eq!(iter_sum, 1024.);
    assert_eq!(last, Some(0.125 * volt));
    assert_eq!(mean, Some(0.125));
    assert_eq!(rms, Some(0.125));
    assert_eq!(integral, 8191. * 0.125);
    assert!(converted.iter().all(|&value| value == 0.125));

    // Large f64 trace & pyramid exercising AVX-512F / AVX2 batched decimation and zoom queries.
    let sample_count = 8192;
    let buckets = 128;
    let trace_times: Vec<Time> = (0..sample_count).map(|i| i as f64 * microsecond).collect();
    let trace_volts: Vec<Voltage> = (0..sample_count)
        .map(|i| (i as f64 * 0.05).sin() * volt)
        .collect();
    let trace = Trace::new(trace_times, trace_volts).unwrap();
    let pyramid = WaveformPyramid::from_trace(&trace, 8).unwrap();
    let mut out_x = vec![Time::ZERO; sample_count];
    let mut out_y = vec![Voltage::ZERO; sample_count];

    let before = snapshot_allocs();
    let written_lod = trace
        .decimate_minmax_lod_into(
            black_box(buckets),
            &mut out_x[..2 * buckets],
            &mut out_y[..2 * buckets],
        )
        .unwrap();
    // Zoomed-out tree query (uses coarse pyramid levels).
    let written_wide = pyramid
        .query_viewport_into(
            black_box(0.0 * microsecond),
            black_box(8191.0 * microsecond),
            black_box(buckets),
            &mut out_x[..2 * buckets],
            &mut out_y[..2 * buckets],
        )
        .unwrap();
    // Zoomed-in query (uses level-0 slice decimation directly).
    let written_zoom = pyramid
        .query_viewport_into(
            black_box(1000.0 * microsecond),
            black_box(1800.0 * microsecond),
            black_box(buckets),
            &mut out_x[..2 * buckets],
            &mut out_y[..2 * buckets],
        )
        .unwrap();
    // Tight passthrough viewport (<= 2 * buckets raw samples).
    let written_pass = pyramid
        .query_viewport_into(
            black_box(1000.0 * microsecond),
            black_box(1100.0 * microsecond),
            black_box(buckets),
            &mut out_x[..2 * buckets],
            &mut out_y[..2 * buckets],
        )
        .unwrap();
    let written_lvl1 = pyramid
        .decimate_level_into(1, &mut out_x, &mut out_y)
        .unwrap();
    let written_lvl0 = pyramid
        .decimate_level_into(0, &mut out_x, &mut out_y)
        .unwrap();
    assert_zero_allocs(
        before,
        "Trace::decimate_minmax_lod_into & WaveformPyramid f64 warm paths",
    );
    assert!(written_lod > 0 && written_lod <= 2 * buckets);
    assert!(written_wide > 0 && written_wide <= 2 * buckets);
    assert!(written_zoom > 0 && written_zoom <= 2 * buckets);
    assert_eq!(written_pass, 101);
    assert!(written_lvl1 > 0);
    assert_eq!(written_lvl0, sample_count);

    // 4-tuple WaveformPyramid & DigitalTrack zero-allocation hot queries.
    let pyramid_4t = WaveformPyramid::from_trace(&trace, 16).unwrap();
    let mut cols = vec![EnvelopeColumn::single(Time::ZERO, Voltage::ZERO); 32];
    let mut poly_x = vec![Time::ZERO; 128];
    let mut poly_y = vec![Voltage::ZERO; 128];

    let before = snapshot_allocs();
    let col_count = pyramid_4t
        .query_columns_into(
            black_box(100.0 * microsecond),
            black_box(7000.0 * microsecond),
            32,
            &mut cols,
        )
        .unwrap();
    let poly_count = pyramid_4t
        .query_polyline_4tuple_into(
            black_box(100.0 * microsecond),
            black_box(7000.0 * microsecond),
            32,
            &mut poly_x,
            &mut poly_y,
        )
        .unwrap();
    let vp_count = pyramid_4t
        .query_viewport_into(
            black_box(100.0 * microsecond),
            black_box(7000.0 * microsecond),
            32,
            &mut poly_x,
            &mut poly_y,
        )
        .unwrap();
    assert_zero_allocs(before, "WaveformPyramid 4-tuple hot queries");
    assert!(col_count > 0 && col_count <= 32);
    assert!(poly_count > 0 && poly_count <= 128);
    assert!(vp_count > 0 && vp_count <= 128);

    let transitions = vec![
        DigitalTransition::new(
            0.0 * nanosecond,
            LogicValue::from_bits(vec![LogicBit::Zero; 4]).unwrap(),
        ),
        DigitalTransition::new(
            5.0 * nanosecond,
            LogicValue::from_bits(vec![
                LogicBit::One,
                LogicBit::Zero,
                LogicBit::One,
                LogicBit::Zero,
            ])
            .unwrap(),
        ),
        DigitalTransition::new(
            12.0 * nanosecond,
            LogicValue::from_bits(vec![LogicBit::One; 4]).unwrap(),
        ),
        DigitalTransition::new(
            20.0 * nanosecond,
            LogicValue::from_bits(vec![LogicBit::Zero; 4]).unwrap(),
        ),
    ];
    let track = DigitalTrack::new("bus", 4, transitions, 30.0 * nanosecond).unwrap();
    let placeholder = &track.transitions()[0].value;
    let mut segs = [(Time::ZERO, Time::ZERO, placeholder); 8];

    let before = snapshot_allocs();
    let val = track.value_at(black_box(7.5 * nanosecond));
    let n_segs = track
        .query_segments_into(
            black_box(2.0 * nanosecond),
            black_box(25.0 * nanosecond),
            &mut segs,
        )
        .unwrap();
    assert_zero_allocs(before, "DigitalTrack hot queries");
    assert!(val.is_some());
    assert_eq!(n_segs, 4);

    // f32 trace & pyramid zero-alloc verification.
    {
        use thaum::f32 as t32;

        let t32_x: Vec<t32::Time> = (0..sample_count)
            .map(|i| i as f32 * t32::microsecond)
            .collect();
        let t32_y: Vec<t32::Voltage> = (0..sample_count)
            .map(|i| (i as f32 * 0.05).sin() * t32::volt)
            .collect();
        let trace32 = Trace::new(t32_x, t32_y).unwrap();
        let pyramid32 = WaveformPyramid::from_trace(&trace32, 8).unwrap();
        let mut out32_x = vec![t32::Time::ZERO; 2 * buckets];
        let mut out32_y = vec![t32::Voltage::ZERO; 2 * buckets];

        let before = snapshot_allocs();
        let w_lod32 = trace32
            .decimate_minmax_lod_into(black_box(buckets), &mut out32_x, &mut out32_y)
            .unwrap();
        let w_wide32 = pyramid32
            .query_viewport_into(
                black_box(0.0 * t32::microsecond),
                black_box(8191.0 * t32::microsecond),
                black_box(buckets),
                &mut out32_x,
                &mut out32_y,
            )
            .unwrap();
        let w_zoom32 = pyramid32
            .query_viewport_into(
                black_box(1000.0 * t32::microsecond),
                black_box(1800.0 * t32::microsecond),
                black_box(buckets),
                &mut out32_x,
                &mut out32_y,
            )
            .unwrap();
        assert_zero_allocs(
            before,
            "Trace::decimate_minmax_lod_into & WaveformPyramid f32 warm paths",
        );
        assert!(w_lod32 > 0 && w_lod32 <= 2 * buckets);
        assert!(w_wide32 > 0 && w_wide32 <= 2 * buckets);
        assert!(w_zoom32 > 0 && w_zoom32 <= 2 * buckets);
    }
}

#[cfg(feature = "arrays")]
fn check_arrays_allocations() {
    use thaum::arrays::{DynamicMatrix, DynamicVector, QuantityMatrixViewExt};

    let n = 12;
    let mut acc = DynamicVector::from_fn(n, |i| (i as f64) * meter);
    let step = DynamicVector::from_fn(n, |_| 0.5 * meter);
    let stiffness = DynamicMatrix::try_from_fn(n, n, |r, c| {
        if r == c {
            4.0 * newton / meter
        } else if r.abs_diff(c) == 1 {
            -1.0 * newton / meter
        } else {
            Stiffness::ZERO
        }
    })
    .unwrap();
    let displacement = DynamicVector::from_fn(n, |i| (i + 1) as f64 * millimeter);
    let mut force = DynamicVector::<Force>::zeros(n);
    let displacements =
        DynamicMatrix::try_from_fn(n, n, |r, c| (r + c + 1) as f64 * millimeter).unwrap();
    let mut forces = DynamicMatrix::<Force>::try_zeros(n, n).unwrap();

    let start = ALLOCATIONS.load(Relaxed);
    acc.try_add_assign(&step).unwrap();
    acc.axpy(black_box(2.0_f64), &step).unwrap();
    stiffness
        .view()
        .apply_into(displacement.view(), force.view_mut())
        .unwrap();
    stiffness
        .view()
        .matmul_into(displacements.view(), forces.view_mut())
        .unwrap();
    let count = ALLOCATIONS.load(Relaxed) - start;

    assert_eq!(count, 0, "thaum-arrays hot paths allocated");
    assert_eq!(acc[0], 1.5 * meter);
    assert!((force[0] - 0.002 * newton).abs() < 1e-12 * newton);
    assert!((forces[(0, 0)] - 0.002 * newton).abs() < 1e-12 * newton);
}

#[cfg(feature = "simd")]
fn check_simd_allocations() {
    use thaum::simd::{
        abs_slice, add_slice, all_finite, axpy_into, axpy_slice, clamp_into, dot_blocked_neumaier,
        from_unit_slice, max_abs, min_max, norm_l2, norm2, prefix_sum_into, rms, scale_slice,
        sub_slice, sum_abs, sum_blocked_neumaier, temperatures_from_celsius_slice,
        temperatures_to_celsius_slice, temperatures_to_kelvin_slice, to_unit_slice,
    };

    // Odd length > 256 exercises AVX-512F 4x-unrolled loops + single-vector + scalar tails.
    let n: usize = 257;
    let lengths: Vec<Length> = (1..=n).map(|i| i as f64 * millimeter).collect();
    let signed_lengths: Vec<Length> = (0..n)
        .map(|i| {
            let sign = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
            sign * (i + 1) as f64 * meter
        })
        .collect();
    let forces: Vec<Force> = vec![2.0 * newton; n];
    let voltages: Vec<Voltage> = vec![4.0 * volt; n];
    let currents: Vec<Current> = vec![0.5 * ampere; n];
    let temps: Vec<Temperature> = (0..n).map(|i| celsius.at(-20.0 + i as f64 * 0.5)).collect();

    let mut raw_mm = vec![0.0_f64; n];
    let mut lengths_roundtrip = vec![Length::ZERO; n];
    let mut lengths_buf = vec![Length::ZERO; n];
    let mut lengths_axpy = signed_lengths.clone();
    let mut kelvin_out = vec![0.0_f64; n];
    let mut celsius_out = vec![0.0_f64; n];
    let mut temps_roundtrip = vec![celsius.at(0.0); n];
    let mut currents_out = vec![Current::ZERO; n];
    let mut prefix_out = vec![Length::ZERO; n];
    let mut clamped_temps = vec![celsius.at(0.0); n];

    let before = snapshot_allocs();
    to_unit_slice(&lengths, millimeter, &mut raw_mm).unwrap();
    from_unit_slice(&raw_mm, millimeter, &mut lengths_roundtrip).unwrap();
    temperatures_to_kelvin_slice(&temps, &mut kelvin_out).unwrap();
    temperatures_to_celsius_slice(&temps, &mut celsius_out).unwrap();
    temperatures_from_celsius_slice(&celsius_out, &mut temps_roundtrip).unwrap();
    add_slice(&lengths, &signed_lengths, &mut lengths_buf).unwrap();
    sub_slice(&lengths, &signed_lengths, &mut lengths_buf).unwrap();
    scale_slice(&lengths, 2.5, &mut lengths_buf).unwrap();
    axpy_slice(0.5, &lengths, &mut lengths_axpy).unwrap();
    abs_slice(&signed_lengths, &mut lengths_buf).unwrap();
    let finite = all_finite(&lengths);
    let extrema = min_max(&lengths);
    let total = sum_blocked_neumaier(&lengths);
    let work: Energy = dot_blocked_neumaier(&forces, &lengths).unwrap();
    axpy_into(0.5 * siemens, &voltages, &currents, &mut currents_out).unwrap();
    prefix_sum_into(&lengths, &mut prefix_out).unwrap();
    let l1 = sum_abs(&signed_lengths);
    let linf = max_abs(&signed_lengths);
    let l2 = norm_l2(&signed_lengths);
    let l2_alias = norm2(&signed_lengths);
    let rms_val = rms(&signed_lengths);
    clamp_into(
        &temps,
        celsius.at(0.0),
        celsius.at(100.0),
        &mut clamped_temps,
    )
    .unwrap();
    assert_zero_allocs(before, "thaum-simd f64 hot paths");

    assert_eq!(raw_mm[0], 1.0);
    assert_eq!(lengths_roundtrip[0], 1.0 * millimeter);
    assert!((kelvin_out[0] - 253.15).abs() < 1e-12);
    assert!((celsius_out[0] - (-20.0)).abs() < 1e-12);
    assert!((temps_roundtrip[0] - temps[0]).abs() < 1e-12 * delta_kelvin);
    assert!(finite);
    assert_eq!(extrema, Some((1.0 * millimeter, n as f64 * millimeter)));
    assert!((total - 33.153 * meter).abs() < 1e-10 * meter);
    assert!((work - 66.306 * joule).abs() < 1e-10 * joule);
    assert_eq!(currents_out[0], 2.5 * ampere);
    assert!((prefix_out[n - 1] - total).abs() < 1e-10 * meter);
    assert_eq!(l1, 33153.0 * meter);
    assert_eq!(linf, Some(257.0 * meter));
    assert_eq!(l2, l2_alias);
    assert!(l2 > 257.0 * meter && l2.is_finite());
    assert!(rms_val.is_some());
    assert_eq!(clamped_temps[0], celsius.at(0.0));
    assert_eq!(clamped_temps[n - 1], celsius.at(100.0));

    // Also verify all f32 SIMD kernels allocate 0 times.
    {
        use thaum::f32 as t32;

        let len32: Vec<t32::Length> = (1..=n).map(|i| i as f32 * t32::meter).collect();
        let signed32: Vec<t32::Length> = (0..n)
            .map(|i| {
                let sign = if i.is_multiple_of(2) {
                    1.0_f32
                } else {
                    -1.0_f32
                };
                sign * (i + 1) as f32 * t32::meter
            })
            .collect();
        let v32 = vec![4.0_f32 * t32::volt; n];
        let i32_in = vec![0.5_f32 * t32::ampere; n];
        let mut buf32 = vec![t32::Length::ZERO; n];
        let mut axpy32 = signed32.clone();
        let mut i32_out = vec![t32::Current::ZERO; n];

        let before = snapshot_allocs();
        add_slice(&len32, &signed32, &mut buf32).unwrap();
        sub_slice(&len32, &signed32, &mut buf32).unwrap();
        scale_slice(&len32, 2.5, &mut buf32).unwrap();
        axpy_slice(0.5, &len32, &mut axpy32).unwrap();
        axpy_into(0.5_f32 * t32::siemens, &v32, &i32_in, &mut i32_out).unwrap();
        abs_slice(&signed32, &mut buf32).unwrap();
        clamp_into(
            &signed32,
            -50.0_f32 * t32::meter,
            50.0_f32 * t32::meter,
            &mut buf32,
        )
        .unwrap();
        let mm32 = min_max(&signed32);
        let ma32 = max_abs(&signed32);
        let sa32 = sum_abs(&signed32);
        let nl32 = norm_l2(&signed32);
        assert_zero_allocs(before, "thaum-simd f32 hot paths");

        assert!(mm32.is_some());
        assert_eq!(ma32, Some(257.0_f32 * t32::meter));
        assert!(sa32 > 0.0_f32 * t32::meter);
        assert!(nl32.is_finite());
        assert_eq!(i32_out[0], 2.5_f32 * t32::ampere);
    }

    // Verify AVX-512BW / AVX2 64-byte/cycle lexer scanners perform zero heap allocations.
    {
        use thaum::simd::lex;

        let buf = b"   R1 vdd gnd 10.5kOhm  C2 net1 net2 4.7pF  <si:value>1234567890</si:value>  ";
        let mut ranges = [(0usize, 0usize); 32];

        let before = snapshot_allocs();
        let ascii = lex::is_ascii(black_box(buf));
        let ws = lex::skip_ascii_whitespace(black_box(buf));
        let lt = lex::find_byte(black_box(buf), b'<');
        let delim = lex::find_any_byte4(black_box(buf), *b"<>&\\");
        let digits = lex::scan_ascii_digits(black_box(&buf[54..]));
        let n_toks = lex::split_whitespace_ranges(black_box(buf), &mut ranges);
        assert_zero_allocs(before, "thaum-simd::lex 64-byte/cycle scanner hot paths");

        assert!(ascii);
        assert_eq!(ws, 3);
        assert!(lt.is_some());
        assert_eq!(delim, lt);
        assert_eq!(digits, 10);
        assert!(n_toks >= 9);
    }
}

#[cfg(feature = "tables")]
fn check_tables_allocations() {
    use thaum::tables::{Axis, Boundary, ChebyshevCurve, Cursor, Curve, Interpolation};

    let knots: Vec<Time> = (0..=32).map(|i| (i as f64 / 32.0) * second).collect();
    let values: Vec<Voltage> = (0..=32)
        .map(|i| {
            let t = i as f64 / 32.0;
            5.0 * t * t * volt
        })
        .collect();
    let curve = Curve::new(
        Axis::new(knots, Boundary::Clamp),
        values,
        Interpolation::MonotoneCubic,
    )
    .unwrap();
    let cheb = ChebyshevCurve::from_function(0.0 * second, 1.0 * second, 12, |t| {
        let x = t.in_unit(second);
        5.0 * x * x * volt
    })
    .unwrap();

    let queries: Vec<Time> = (0..64).map(|i| (i as f64 / 63.0) * second).collect();
    let mut curve_out = vec![Voltage::ZERO; queries.len()];
    let mut cheb_out = vec![Voltage::ZERO; queries.len()];
    let mut cursor = Cursor::default();

    let start = ALLOCATIONS.load(Relaxed);
    let v_curve = curve
        .sample_with_cursor(black_box(0.5 * second), &mut cursor)
        .unwrap();
    curve.sample_many_into(&queries, &mut curve_out).unwrap();
    let v_cheb = cheb.sample(black_box(0.5 * second)).unwrap();
    cheb.sample_many_into(&queries, &mut cheb_out).unwrap();
    let count = ALLOCATIONS.load(Relaxed) - start;

    assert_eq!(count, 0, "thaum-tables hot paths allocated");
    assert!((v_curve - 1.25 * volt).abs() < 1e-2 * volt);
    assert!((v_cheb - 1.25 * volt).abs() < 1e-12 * volt);
    assert!((curve_out[queries.len() - 1] - 5.0 * volt).abs() < 1e-12 * volt);
    assert!((cheb_out[queries.len() - 1] - 5.0 * volt).abs() < 1e-12 * volt);
}

#[cfg(feature = "autodiff")]
mod autodiff_hot_path {
    use super::*;
    use thaum::autodiff::{
        HyperDual, QuantityFamily, Trig, directional_derivative, hessian, linearize,
        quantity_space, second_derivative,
    };

    quantity_space! {
        struct Joint {
            radius: Length,
            angle: Angle,
        }
    }

    quantity_space! {
        struct Tip {
            x: Length,
            y: Length,
        }
    }

    fn robot<Q: QuantityFamily>(s: Joint<Q>) -> Tip<Q> {
        let (sin, cos) = s.angle.sin_cos();

        Tip {
            x: s.radius * cos,
            y: s.radius * sin,
        }
    }

    pub(super) fn check() {
        let state: Joint = Joint {
            radius: black_box(2.0) * meter,
            angle: black_box(30.0) * degree,
        };
        let delta: Joint = Joint {
            radius: 0.1 * meter,
            angle: 0.2 * radian,
        };

        let start = ALLOCATIONS.load(Relaxed);
        let lin = linearize(robot, state).unwrap();
        let dtip = directional_derivative(robot, state, delta).unwrap();
        let d2 = second_derivative::<Length, Energy>(
            |x: HyperDual<f64>| HyperDual::constant(2.0) * x.square(),
            black_box(3.0) * meter,
        )
        .unwrap();
        let h = hessian::<Joint, Energy>(
            |[r, theta]: [HyperDual<f64>; 2]| {
                r.square() + HyperDual::constant(0.5) * theta.cos() * r
            },
            state,
        )
        .unwrap();
        let count = ALLOCATIONS.load(Relaxed) - start;

        assert_eq!(count, 0, "thaum-autodiff hot paths allocated");
        assert_eq!(lin.evaluations, 2);
        assert!(dtip.x.is_finite() && dtip.y.is_finite());
        assert_eq!(d2.value, 18.0 * joule);
        assert_eq!(d2.first_si, 12.0);
        assert_eq!(d2.second_si, 4.0);
        assert_eq!(h.evaluations, 3);
        assert!(h.value.is_finite());

        // Warm ReverseWorkspace::gradient_dynamic_into must perform zero heap allocations.
        let mut ws = thaum::autodiff::ReverseWorkspace::with_capacity(2048);
        let inputs: Vec<Voltage> = (0..64).map(|i| (1.0 + 0.01 * (i as f64)) * volt).collect();
        let mut grad = vec![0.0; inputs.len()];

        // Warm up tape and adjoint buffers once.
        let _ = ws
            .gradient_dynamic_into::<Voltage, Power>(
                &inputs,
                |tape, vs| {
                    let g = tape.constant(0.5 * siemens);
                    let mut sum = tape.constant(0.0 * watt);

                    for v in &vs {
                        sum += (v * v) * g;
                    }

                    sum
                },
                &mut grad,
            )
            .unwrap();

        let start = ALLOCATIONS.load(Relaxed);
        let power = ws
            .gradient_dynamic_into::<Voltage, Power>(
                black_box(&inputs),
                |tape, vs| {
                    let g = tape.constant(0.5 * siemens);
                    let mut sum = tape.constant(0.0 * watt);

                    for v in &vs {
                        sum += (v * v) * g;
                    }

                    sum
                },
                &mut grad,
            )
            .unwrap();
        let rev_count = ALLOCATIONS.load(Relaxed) - start;

        assert_eq!(
            rev_count, 0,
            "warm ReverseWorkspace::gradient_dynamic_into allocated"
        );
        assert!(power.is_finite());
        assert!((grad[0] - 1.0).abs() < 1e-12);
    }
}

#[cfg(feature = "geometry")]
mod geometry_hot_path {
    use super::*;
    use thaum::geometry::f64::{FramePoints, FrameRotation, PoseIncrement, RigidTransform3};

    struct Body;
    impl Frame for Body {}

    struct World;
    impl Frame for World {}

    pub(super) fn check() {
        let rot = FrameRotation::<Body, World>::from_rotation_z(black_box(30.0) * degree).unwrap();
        let body_vec = Body::vector([1.0, 2.0, -0.5] * meter);
        let pose = RigidTransform3::<Body, World>::from_parts(
            rot,
            World::vector([2.0, -1.0, 0.5] * meter),
        );
        let body_pt = Body::point([1.0, 2.0, 3.0] * meter);
        let rot_step = Body::vector([0.01, -0.02, 0.03] * radian);
        let pose_step = PoseIncrement {
            translation: Body::vector([0.1, 0.2, -0.1] * meter),
            rotation: rot_step,
        };

        let start = ALLOCATIONS.load(Relaxed);
        let world_vec = rot.try_transform_vector(body_vec).unwrap();
        let world_pt = pose.try_transform_point(body_pt).unwrap();
        let rot_next = rot.retract_body(rot_step).unwrap();
        let pose_next = pose.retract_body(pose_step).unwrap();
        let count = ALLOCATIONS.load(Relaxed) - start;

        assert_eq!(count, 0, "thaum-geometry hot paths allocated");
        assert!(world_vec.is_finite());
        assert!(world_pt.coordinates().is_finite());
        assert!(
            rot_next
                .quaternion()
                .iter()
                .all(|c| c.into_inner().is_finite())
        );
        assert!(pose_next.translation().is_finite());

        #[cfg(feature = "autodiff")]
        check_lie_autodiff(rot, pose, body_pt);
    }

    #[cfg(feature = "autodiff")]
    fn check_lie_autodiff(
        rot: FrameRotation<Body, World>,
        pose: RigidTransform3<Body, World>,
        body_pt: thaum::geometry::f64::Point3<Body>,
    ) {
        use thaum::autodiff::linearize_state;
        use thaum::family;
        use thaum::state::{BodyUpdate, Linear};

        let offset_rot = FrameRotation::<Body, Body>::from_rotation_x(0.25 * radian).unwrap();

        let start = ALLOCATIONS.load(Relaxed);
        let rot_lin = linearize_state::<_, _, BodyUpdate, BodyUpdate>(
            |r: FrameRotation<Body, World, family::f64::Perturbations>| {
                r.try_compose(offset_rot).unwrap()
            },
            rot,
        )
        .unwrap();
        let pose_lin = linearize_state::<_, _, BodyUpdate, Linear>(
            |p: RigidTransform3<Body, World, family::f64::Perturbations>| {
                p.try_transform_point(body_pt).unwrap()
            },
            pose,
        )
        .unwrap();
        let count = ALLOCATIONS.load(Relaxed) - start;

        assert_eq!(
            count, 0,
            "thaum-geometry + autodiff linearize_state allocated"
        );
        assert_eq!(rot_lin.evaluations, 3);
        assert_eq!(pose_lin.evaluations, 6);
        assert!(
            rot_lin
                .value
                .quaternion()
                .iter()
                .all(|c| c.into_inner().is_finite())
        );
        assert!(pose_lin.value.coordinates().is_finite());
    }
}

#[cfg(feature = "linalg-dense")]
fn check_linalg_allocations() {
    use thaum::arrays::{DynamicMatrix, DynamicVector};
    use thaum::linalg::{DynamicSolve, Executor, MemBuffer, MemStack};

    let n = 16;
    let stiffness = DynamicMatrix::try_from_fn(n, n, |r, c| {
        if r == c {
            4.0 * newton / meter
        } else if r.abs_diff(c) == 1 {
            -1.0 * newton / meter
        } else {
            Stiffness::ZERO
        }
    })
    .unwrap();
    let lu = stiffness.factor().unwrap();
    let rhs = DynamicVector::from_fn(n, |i| (i + 1) as f64 * newton);
    let mut sol_stack = DynamicVector::<Length>::zeros(n);
    let mut sol_scratch = DynamicVector::<Length>::zeros(n);
    let mut scratch = MemBuffer::new(lu.solve_scratch_req(Executor::Seq));

    let start = ALLOCATIONS.load(Relaxed);
    lu.solve_into(&rhs, &mut sol_stack).unwrap();
    lu.solve_into_with_scratch(
        &rhs,
        &mut sol_scratch,
        Executor::Seq,
        MemStack::new(&mut scratch),
    )
    .unwrap();
    let count = ALLOCATIONS.load(Relaxed) - start;

    assert_eq!(count, 0, "thaum-linalg DynamicLu solve hot paths allocated");
    assert_eq!(sol_stack, sol_scratch);
    assert!(sol_stack.as_slice().iter().all(|q| q.is_finite()));

    let residual = (4.0 * newton / meter) * sol_stack[0]
        - (1.0 * newton / meter) * sol_stack[1]
        - 1.0 * newton;

    assert!(residual.abs() < 1e-12 * newton);
}

#[cfg(feature = "materials")]
fn check_materials_allocations() {
    use thaum::Coordinate;
    use thaum::materials::{
        ConductorModel, DjordjevicSarkarDielectric, SemiconductorMaterial, SurfaceRoughnessModel,
    };

    let cu = ConductorModel::copper();
    let huray = SurfaceRoughnessModel::huray_snowball(0.25 * micrometer, 1.8).unwrap();
    let fr4 = DjordjevicSarkarDielectric::fr4();
    let si = SemiconductorMaterial::silicon();

    let start = ALLOCATIONS.load(Relaxed);
    let delta = cu
        .skin_depth(black_box(10.0 * gigahertz), black_box(kelvin.at(300.0)))
        .unwrap();
    let zs = huray
        .surface_impedance(
            &cu,
            black_box(10.0 * gigahertz),
            black_box(kelvin.at(300.0)),
        )
        .unwrap();
    let eps = fr4
        .relative_permittivity(black_box(10.0 * gigahertz))
        .unwrap();
    let kappa = si
        .thermal_conductivity(black_box(kelvin.at(350.0)))
        .unwrap();
    let eg = si.bandgap(black_box(kelvin.at(350.0))).unwrap();
    let count = ALLOCATIONS.load(Relaxed) - start;

    assert_eq!(count, 0, "thaum-materials hot laws allocated");
    assert!(delta.into_si() > 0.0);
    assert!(zs.resistance.into_si() > 0.0);
    assert!(eps.real > 1.0 && eps.imag >= 0.0);
    assert!(kappa.into_si() > 0.0);
    assert!(eg.into_si() > 0.0);
}

#[cfg(feature = "mesh")]
fn check_mesh_predicate_allocations() {
    use thaum::mesh::{incircle2d_exact, insphere3d_exact, orient2d_exact, orient3d_exact};

    let p0 = [0.0, 0.0];
    let p1 = [1.0, 0.0];
    let p2 = [0.0, 1.0];
    let p3_cocirc = [1.0, 1.0];
    let p2_collin = [2.0, 0.0];

    let a = [0.0, 0.0, 0.0];
    let b = [1.0, 0.0, 0.0];
    let c = [0.0, 1.0, 0.0];
    let d_reg = [0.0, 0.0, 1.0];
    let d_coplanar = [1.0, 1.0, 0.0];
    let e_cospherical = [1.0, 1.0, 1.0];
    let e_inside = [0.25, 0.25, 0.25];

    let start = ALLOCATIONS.load(Relaxed);
    let o2_reg = orient2d_exact(black_box(p0), black_box(p1), black_box(p2));
    let o2_deg = orient2d_exact(black_box(p0), black_box(p1), black_box(p2_collin));
    let ic_deg = incircle2d_exact(
        black_box(p0),
        black_box(p1),
        black_box(p2),
        black_box(p3_cocirc),
    );
    let o3_reg = orient3d_exact(black_box(a), black_box(b), black_box(c), black_box(d_reg));
    let o3_deg = orient3d_exact(
        black_box(a),
        black_box(b),
        black_box(c),
        black_box(d_coplanar),
    );
    let is_reg = insphere3d_exact(
        black_box(a),
        black_box(b),
        black_box(c),
        black_box(d_reg),
        black_box(e_inside),
    );
    let is_deg = insphere3d_exact(
        black_box(a),
        black_box(b),
        black_box(c),
        black_box(d_reg),
        black_box(e_cospherical),
    );
    let count = ALLOCATIONS.load(Relaxed) - start;

    assert_eq!(
        count, 0,
        "thaum-mesh exact Shewchuk predicates allocated on regular/degenerate Stage-D inputs"
    );
    assert!(o2_reg > 0.0);
    assert_eq!(o2_deg, 0.0);
    assert_eq!(ic_deg, 0.0);
    assert!(o3_reg > 0.0);
    assert_eq!(o3_deg, 0.0);
    assert!(is_reg > 0.0);
    assert_eq!(is_deg, 0.0);
}

fn check_dbu_allocations() {
    use thaum::Rounding;
    use thaum::dbu::{DbuCoord, DbuLength, DbuScale};

    let scale = DbuScale::PICOMETER;
    let a = DbuCoord::new(0, 0, scale);
    let b = DbuCoord::new(1_000_000_000_000_000, 1_000_000_000_000_001, scale);
    let c = DbuCoord::new(1_000_000_000_000_001, 1_000_000_000_000_002, scale);

    let start = ALLOCATIONS.load(Relaxed);
    let len = DbuLength::new(black_box(42_500_000), scale);
    let phys = len.to_length();
    let rt = DbuLength::from_length_rounded(phys, scale, Rounding::Nearest).unwrap();
    let ori = DbuCoord::orient2d_exact(a, b, c).unwrap();
    let count = ALLOCATIONS.load(Relaxed) - start;

    assert_eq!(count, 0, "thaum-core::dbu hot operations allocated");
    assert_eq!(rt, len);
    assert_eq!(ori, -1);
}
