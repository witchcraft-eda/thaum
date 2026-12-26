//! Integration tests for axis formatting.

#![cfg(feature = "alloc")]

use core::f64::consts::PI;

use thaum_core::SiPrefix;
use thaum_core::axis::{
    AxisFormatError, AxisFormatterOptions, AxisScaleFormatter, AxisScaleKind, AxisUnitStyle,
    DbScaleKind, DimensionGroupKey, PhaseAxisMode, PhaseUnit, TickPlacementMode,
    aligned_spine_chars, group_into_strips, split_wrapped_phase_segments, unwrap_phase_deg,
    unwrap_phase_rad,
};
use thaum_core::f64::*;

fn major_labels(axis: &thaum_core::axis::FormattedAxis) -> Vec<&str> {
    axis.major_ticks().map(|t| t.label.as_str()).collect()
}

#[test]
fn linear_si_time_shared_header_and_inline_unit() {
    let shared_fmt =
        AxisScaleFormatter::new(AxisFormatterOptions::new().with_target_major_ticks(4));
    let inline_fmt = AxisScaleFormatter::new(
        AxisFormatterOptions::new()
            .with_target_major_ticks(4)
            .with_placement(TickPlacementMode::InlineUnit),
    );
    let default_fmt = AxisScaleFormatter::default();

    let shared = shared_fmt
        .format_quantity("Time", 0.0 * nanosecond, 300.0 * nanosecond)
        .expect("valid time domain");
    let inline = inline_fmt
        .format_quantity("Time", 0.0 * nanosecond, 300.0 * nanosecond)
        .expect("valid inline time domain");
    let dense = default_fmt
        .format_quantity("Time", 0.0 * nanosecond, 300.0 * nanosecond)
        .expect("valid default time domain");

    assert_eq!(shared.axis_title, "Time (ns)");
    assert_eq!(shared.unit_label, "ns");
    assert_eq!(shared.prefix, Some(SiPrefix::Nano));
    assert_eq!(shared.scale_kind, AxisScaleKind::Linear);
    assert_eq!(major_labels(&shared), vec!["0", "100", "200", "300"]);
    assert_eq!(shared.max_label_chars, 3);
    assert!(shared.major_ticks().all(|t| !t.label.contains('e')));

    // Step 100 ns (mantissa 1) produces 4 minor ticks per major interval across 3 intervals = 12.
    assert_eq!(shared.minor_ticks().count(), 12);
    assert!(shared.minor_ticks().all(|t| t.label.is_empty()));
    assert!(
        shared
            .minor_ticks()
            .all(|t| t.display_value > 0.0 && t.display_value < 300.0)
    );

    assert_eq!(inline.axis_title, "Time");
    assert_eq!(inline.unit_label, "ns");
    assert_eq!(
        major_labels(&inline),
        vec!["0 s", "100 ns", "200 ns", "300 ns"]
    );
    assert_eq!(inline.max_label_chars, 6);

    assert_eq!(
        major_labels(&dense),
        vec!["0", "50", "100", "150", "200", "250", "300"]
    );

    // Live cursor formatting uses the axis's exact prefix & tabular precision.
    assert_eq!(shared.format_cursor_value(123.45e-9), "123.45 ns");
    assert_eq!(shared.format_cursor_value(-0.0), "0.00 ns");
    assert_eq!(shared.format_cursor_value(f64::NAN), "—");
}

#[test]
fn linear_si_bipolar_voltage_eliminates_negative_zero_and_aligns_decimals() {
    let tabular = AxisScaleFormatter::default();
    let compact = AxisScaleFormatter::new(AxisFormatterOptions::new().with_tabular_align(false));

    let axis = tabular
        .format_quantity("Voltage", -1.5 * volt, 1.5 * volt)
        .expect("valid bipolar voltage");
    let untab = compact
        .format_quantity("Voltage", -1.5 * volt, 1.5 * volt)
        .expect("valid untabulated voltage");

    assert_eq!(axis.axis_title, "Voltage (V)");
    assert_eq!(axis.prefix, None);
    assert_eq!(
        major_labels(&axis),
        vec!["-1.5", "-1.0", "-0.5", "0.0", "0.5", "1.0", "1.5"]
    );
    assert!(
        axis.major_ticks()
            .all(|t| t.label != "-0" && t.label != "-0.0")
    );
    assert_eq!(axis.max_label_chars, 4);

    assert_eq!(
        major_labels(&untab),
        vec!["-1.5", "-1", "-0.5", "0", "0.5", "1", "1.5"]
    );
    assert_eq!(axis.format_cursor_value(-0.125), "-0.125 V");
    assert_eq!(axis.format_cursor_value(-1e-12), "0.000 V");
}

#[test]
fn linear_si_current_and_resistance_unicode_vs_ascii() {
    let unicode_fmt = AxisScaleFormatter::new(
        AxisFormatterOptions::new().with_unit_style(AxisUnitStyle::Unicode),
    );
    let ascii_fmt =
        AxisScaleFormatter::new(AxisFormatterOptions::new().with_unit_style(AxisUnitStyle::Ascii));

    let i_uni = unicode_fmt
        .format_quantity("Current", 0.0 * microampere, 500.0 * microampere)
        .expect("unicode current");
    let i_asc = ascii_fmt
        .format_quantity("Current", 0.0 * microampere, 500.0 * microampere)
        .expect("ascii current");
    let r_uni = unicode_fmt
        .format_quantity("Resistance", 0.0 * kiloohm, 10.0 * kiloohm)
        .expect("unicode resistance");
    let r_asc = ascii_fmt
        .format_quantity("Resistance", 0.0 * kiloohm, 10.0 * kiloohm)
        .expect("ascii resistance");

    assert_eq!(i_uni.axis_title, "Current (µA)");
    assert_eq!(i_uni.unit_label, "µA");
    assert_eq!(i_uni.prefix, Some(SiPrefix::Micro));
    assert_eq!(
        major_labels(&i_uni),
        vec!["0", "100", "200", "300", "400", "500"]
    );
    assert_eq!(i_uni.format_cursor_value(250.5e-6), "250.50 µA");

    assert_eq!(i_asc.axis_title, "Current (uA)");
    assert_eq!(i_asc.unit_label, "uA");
    assert_eq!(i_asc.prefix, Some(SiPrefix::Micro));
    assert_eq!(i_asc.format_cursor_value(250.5e-6), "250.50 uA");

    // Step 2 kΩ (mantissa 2) yields 1 midpoint minor tick per major interval across 5 intervals = 5.
    assert_eq!(r_uni.axis_title, "Resistance (kΩ)");
    assert_eq!(r_asc.axis_title, "Resistance (kohm)");
    assert_eq!(major_labels(&r_uni), vec!["0", "2", "4", "6", "8", "10"]);
    assert_eq!(r_uni.minor_ticks().count(), 5);
}

#[test]
fn log10_frequency_sweep_decades_minors_and_thinning() {
    let fmt = AxisScaleFormatter::default();

    let sweep = fmt
        .format_log10("Frequency", "Hz", true, 10.0, 10e9)
        .expect("10 Hz..10 GHz sweep");

    assert_eq!(sweep.axis_title, "Frequency (Hz)");
    assert_eq!(sweep.unit_label, "Hz");
    assert_eq!(sweep.prefix, None);
    assert_eq!(sweep.scale_kind, AxisScaleKind::Log10);
    assert_eq!(
        major_labels(&sweep),
        vec![
            "10 Hz", "100 Hz", "1 kHz", "10 kHz", "100 kHz", "1 MHz", "10 MHz", "100 MHz", "1 GHz",
            "10 GHz",
        ]
    );

    // 9 full decades between 10^1 and 10^10, each contributing 2, 3, 5 minor ticks = 27.
    let minors: Vec<f64> = sweep.minor_ticks().map(|t| t.value_si).collect();
    assert_eq!(minors.len(), 27);
    assert_eq!(minors[0], 20.0);
    assert_eq!(minors[1], 30.0);
    assert_eq!(minors[2], 50.0);
    assert_eq!(*minors.last().unwrap(), 5e9);
    assert_eq!(sweep.format_cursor_value(2.45e9), "2.45 GHz");
    assert_eq!(sweep.format_cursor_value(1.5e3), "1.50 kHz");

    // Wide 25-decade sweep thins major ticks to multiples of 3 decades.
    let wide = fmt
        .format_log10("Frequency", "Hz", true, 1e-12, 1e12)
        .expect("25-decade sweep");
    assert_eq!(
        major_labels(&wide),
        vec![
            "1 pHz", "1 nHz", "1 µHz", "1 mHz", "1 Hz", "1 kHz", "1 MHz", "1 GHz", "1 THz",
        ]
    );

    // Sub-decade zoom promotes 2, 3, 5 multiples cleanly.
    let zoom = fmt
        .format_log10("Frequency", "Hz", true, 20.0, 80.0)
        .expect("sub-decade zoom");
    assert_eq!(major_labels(&zoom), vec!["20 Hz", "30 Hz", "50 Hz"]);
}

#[test]
fn decibel_scales_bode_gain_phase_noise_and_voltage_levels() {
    let default_fmt = AxisScaleFormatter::default();
    let compact_fmt =
        AxisScaleFormatter::new(AxisFormatterOptions::new().with_target_major_ticks(4));
    let inline_fmt = AxisScaleFormatter::new(
        AxisFormatterOptions::new().with_placement(TickPlacementMode::InlineUnit),
    );
    let ascii_fmt =
        AxisScaleFormatter::new(AxisFormatterOptions::new().with_unit_style(AxisUnitStyle::Ascii));

    let bode_gain = default_fmt
        .format_decibel("Gain", DbScaleKind::Db20, -60.0, 20.0)
        .expect("bode gain");
    let phase_noise_20 = compact_fmt
        .format_decibel("Phase Noise", DbScaleKind::DbcPerHz, -160.0, -100.0)
        .expect("phase noise 20 dB");
    let phase_noise_10 = default_fmt
        .format_decibel("Phase Noise", DbScaleKind::DbcPerHz, -160.0, -100.0)
        .expect("phase noise 10 dB");
    let power_dbm = inline_fmt
        .format_decibel("Power", DbScaleKind::Dbm, -40.0, 20.0)
        .expect("dBm power");
    let dbv = default_fmt
        .format_decibel("Level", DbScaleKind::Dbv, -40.0, 0.0)
        .expect("dBV level");
    let dbuv_uni = default_fmt
        .format_decibel("EMI", DbScaleKind::Dbuv, 0.0, 120.0)
        .expect("dBuV unicode");
    let dbuv_asc = ascii_fmt
        .format_decibel("EMI", DbScaleKind::Dbuv, 0.0, 120.0)
        .expect("dBuV ascii");

    assert_eq!(bode_gain.axis_title, "Gain (dB)");
    assert_eq!(
        bode_gain.scale_kind,
        AxisScaleKind::Decibel(DbScaleKind::Db20)
    );
    assert_eq!(
        major_labels(&bode_gain),
        vec!["-60", "-40", "-20", "0", "20"]
    );
    assert_eq!(bode_gain.format_cursor_value(-3.01), "-3.01 dB");

    assert_eq!(phase_noise_20.axis_title, "Phase Noise (dBc/Hz)");
    assert_eq!(
        major_labels(&phase_noise_20),
        vec!["-160", "-140", "-120", "-100"]
    );
    assert_eq!(
        major_labels(&phase_noise_10),
        vec!["-160", "-150", "-140", "-130", "-120", "-110", "-100"]
    );
    assert_eq!(phase_noise_20.format_cursor_value(-142.5), "-142.50 dBc/Hz");

    assert_eq!(power_dbm.axis_title, "Power");
    assert_eq!(
        major_labels(&power_dbm),
        vec![
            "-40 dBm", "-30 dBm", "-20 dBm", "-10 dBm", "0 dBm", "10 dBm", "20 dBm"
        ]
    );

    assert_eq!(dbv.axis_title, "Level (dBV)");
    assert_eq!(major_labels(&dbv), vec!["-40", "-30", "-20", "-10", "0"]);

    assert_eq!(dbuv_uni.axis_title, "EMI (dBµV)");
    assert_eq!(dbuv_asc.axis_title, "EMI (dBuV)");
    assert_eq!(DbScaleKind::Db10.unit_label(AxisUnitStyle::Unicode), "dB");
    assert_eq!(DbScaleKind::Dbuv.unit_label(AxisUnitStyle::Unicode), "dBµV");
    assert_eq!(DbScaleKind::Dbuv.unit_label(AxisUnitStyle::Ascii), "dBuV");
}

#[test]
fn phase_scales_degrees_radians_unwrapping_and_branch_cut_splitting() {
    let default_fmt = AxisScaleFormatter::default();
    let inline_uni = AxisScaleFormatter::new(
        AxisFormatterOptions::new().with_placement(TickPlacementMode::InlineUnit),
    );
    let inline_asc = AxisScaleFormatter::new(
        AxisFormatterOptions::new()
            .with_placement(TickPlacementMode::InlineUnit)
            .with_unit_style(AxisUnitStyle::Ascii),
    );
    let ascii_fmt =
        AxisScaleFormatter::new(AxisFormatterOptions::new().with_unit_style(AxisUnitStyle::Ascii));

    let deg_wrapped = default_fmt
        .format_phase(
            "Phase",
            PhaseUnit::Degrees,
            PhaseAxisMode::Wrapped180,
            -270.0,
            270.0,
        )
        .expect("wrapped deg");
    let deg_inline_uni = inline_uni
        .format_phase(
            "Phase",
            PhaseUnit::Degrees,
            PhaseAxisMode::Wrapped180,
            -180.0,
            180.0,
        )
        .expect("inline unicode deg");
    let deg_inline_asc = inline_asc
        .format_phase(
            "Phase",
            PhaseUnit::Degrees,
            PhaseAxisMode::Wrapped180,
            -180.0,
            180.0,
        )
        .expect("inline ascii deg");
    let deg_unwrapped = default_fmt
        .format_phase(
            "Phase",
            PhaseUnit::Degrees,
            PhaseAxisMode::Unwrapped,
            -270.0,
            0.0,
        )
        .expect("unwrapped deg");
    let deg_tiny = default_fmt
        .format_phase(
            "Phase",
            PhaseUnit::Degrees,
            PhaseAxisMode::Unwrapped,
            0.0,
            10.0,
        )
        .expect("tiny deg");

    let rad_uni = default_fmt
        .format_phase(
            "Phase",
            PhaseUnit::Radians,
            PhaseAxisMode::Wrapped180,
            -PI,
            PI,
        )
        .expect("rad unicode");
    let rad_asc = ascii_fmt
        .format_phase(
            "Phase",
            PhaseUnit::Radians,
            PhaseAxisMode::Wrapped180,
            -PI,
            PI,
        )
        .expect("rad ascii");

    assert_eq!(deg_wrapped.axis_title, "Phase (°)");
    assert_eq!(
        major_labels(&deg_wrapped),
        vec!["-180", "-90", "0", "90", "180"]
    );
    assert_eq!(deg_wrapped.format_cursor_value(-45.25), "-45.25°");

    assert_eq!(
        major_labels(&deg_inline_uni),
        vec!["-180°", "-90°", "0°", "90°", "180°"]
    );
    assert_eq!(
        major_labels(&deg_inline_asc),
        vec!["-180 deg", "-90 deg", "0 deg", "90 deg", "180 deg"]
    );
    assert_eq!(
        major_labels(&deg_unwrapped),
        vec!["-270", "-225", "-180", "-135", "-90", "-45", "0"]
    );
    assert_eq!(major_labels(&deg_tiny), vec!["0", "2", "4", "6", "8", "10"]);

    assert_eq!(rad_uni.axis_title, "Phase (rad)");
    assert_eq!(major_labels(&rad_uni), vec!["-π", "-π/2", "0", "π/2", "π"]);
    assert_eq!(
        major_labels(&rad_asc),
        vec!["-pi", "-pi/2", "0", "pi/2", "pi"]
    );

    // Phase unwrapping across ±180° and ±π branch cuts.
    let wrapped_deg = [-150.0, -170.0, 170.0, 150.0];
    let unwrapped_deg = unwrap_phase_deg(&wrapped_deg);
    assert_eq!(unwrapped_deg, vec![-150.0, -170.0, -190.0, -210.0]);

    let wrapped_rad = [-2.8, -3.1, 3.0, 2.7];
    let unwrapped_rad = unwrap_phase_rad(&wrapped_rad);
    assert!((unwrapped_rad[2] - (3.0 - 2.0 * PI)).abs() < 1e-12);
    assert!((unwrapped_rad[3] - (2.7 - 2.0 * PI)).abs() < 1e-12);

    // Branch-cut polyline splitting omits flyback lines at ±180° and across NaN gaps.
    let segs_deg =
        split_wrapped_phase_segments(&[-150.0, -170.0, 170.0, 150.0, -175.0, -160.0], 360.0);
    assert_eq!(segs_deg, vec![0..2, 2..4, 4..6]);

    let segs_nan = split_wrapped_phase_segments(&[10.0, 20.0, f64::NAN, 30.0, 40.0], 360.0);
    assert_eq!(segs_nan, vec![0..2, 3..5]);
}

#[test]
fn dimension_group_key_strip_grouping_and_spine_alignment() {
    let v_out = DimensionGroupKey::from_unit_label("V").expect("V");
    let v_in = DimensionGroupKey::from_unit_label("mV").expect("mV");
    let i_m1 = DimensionGroupKey::from_unit_label("µA").expect("µA");
    let i_m2 = DimensionGroupKey::from_unit_label("uA").expect("uA");
    let phase_loop = DimensionGroupKey::from_unit_label("°").expect("°");
    let gain_db = DimensionGroupKey::from_unit_label("dB").expect("dB");
    let noise_vn = DimensionGroupKey::from_unit_label("nV/√Hz").expect("nV/√Hz");
    let noise_vu = DimensionGroupKey::from_unit_label("uV/rtHz").expect("uV/rtHz");
    let noise_ia = DimensionGroupKey::from_unit_label("pA/rtHz").expect("pA/rtHz");
    let noise_v2 = DimensionGroupKey::from_unit_label("V^2/Hz").expect("V^2/Hz");
    let energy_j = DimensionGroupKey::from_unit_label("J").expect("J");
    let torque_nm = DimensionGroupKey::from_unit_label("N·m").expect("N·m");
    let bus = DimensionGroupKey::digital_bus();

    assert_eq!(v_out, v_in);
    assert_eq!(v_out, DimensionGroupKey::of_quantity::<Voltage>());
    assert_eq!(i_m1, i_m2);
    assert_eq!(i_m1, DimensionGroupKey::of_quantity::<Current>());
    assert_eq!(phase_loop, DimensionGroupKey::phase(PhaseUnit::Degrees));
    assert_eq!(gain_db, DimensionGroupKey::logarithmic(DbScaleKind::Db20));
    assert_eq!(noise_vn, noise_vu);
    assert_ne!(noise_vn, noise_ia);
    assert_ne!(noise_vn, noise_v2);

    // Energy (J) and Torque (N·m) share identical base dimensions but stay in separate strips.
    assert_ne!(energy_j, torque_nm);
    assert_eq!(energy_j, DimensionGroupKey::of_quantity::<Energy>());
    assert_eq!(torque_nm, DimensionGroupKey::of_quantity::<Torque>());

    // UCUM expressions resolve cleanly as well.
    let temp_ucum = DimensionGroupKey::from_unit_label("Cel").expect("UCUM Cel");
    let temp_si = DimensionGroupKey::from_unit_label("°C").expect("°C");
    assert_eq!(temp_ucum, temp_si);

    let strips = group_into_strips([
        (v_out.clone(), "V(out)"),
        (i_m1.clone(), "I(M1)"),
        (v_in, "V(in)"),
        (phase_loop.clone(), "phase(loop)"),
        (gain_db.clone(), "gain"),
        (noise_vn.clone(), "vn_in"),
        (noise_vu, "vn_out"),
        (energy_j.clone(), "E_cap"),
        (torque_nm.clone(), "T_motor"),
        (bus.clone(), "CLK[3:0]"),
    ]);

    assert_eq!(strips.len(), 8);
    assert_eq!(strips[0].key, v_out);
    assert_eq!(strips[0].items, vec!["V(out)", "V(in)"]);
    assert_eq!(strips[1].key, i_m1);
    assert_eq!(strips[1].items, vec!["I(M1)"]);
    assert_eq!(strips[2].key, phase_loop);
    assert_eq!(strips[2].items, vec!["phase(loop)"]);
    assert_eq!(strips[3].key, gain_db);
    assert_eq!(strips[3].items, vec!["gain"]);
    assert_eq!(strips[4].key, noise_vn);
    assert_eq!(strips[4].items, vec!["vn_in", "vn_out"]);
    assert_eq!(strips[5].key, energy_j);
    assert_eq!(strips[5].items, vec!["E_cap"]);
    assert_eq!(strips[6].key, torque_nm);
    assert_eq!(strips[6].items, vec!["T_motor"]);
    assert_eq!(strips[7].key, bus);
    assert_eq!(strips[7].items, vec!["CLK[3:0]"]);

    // Stacked left-spine alignment reports the widest major tick across all strips.
    let fmt = AxisScaleFormatter::default();
    let inline_fmt = AxisScaleFormatter::new(
        AxisFormatterOptions::new().with_placement(TickPlacementMode::InlineUnit),
    );
    let ax_i = fmt
        .format_quantity("Current", 0.0 * microampere, 500.0 * microampere)
        .expect("i axis");
    let ax_v = fmt
        .format_quantity("Voltage", -1.5 * volt, 1.5 * volt)
        .expect("v axis");
    let ax_deg_inline = inline_fmt
        .format_phase(
            "Phase",
            PhaseUnit::Degrees,
            PhaseAxisMode::Wrapped180,
            -180.0,
            180.0,
        )
        .expect("deg axis");

    assert_eq!(ax_i.max_label_chars, 3);
    assert_eq!(ax_v.max_label_chars, 4);
    assert_eq!(ax_deg_inline.max_label_chars, 5);
    assert_eq!(aligned_spine_chars(&[]), 0);
    assert_eq!(aligned_spine_chars(&[ax_i, ax_v, ax_deg_inline]), 5);
}

#[test]
fn validation_error_paths() {
    let fmt = AxisScaleFormatter::default();
    let bad_ticks = AxisScaleFormatter::new(AxisFormatterOptions::new().with_target_major_ticks(1));

    assert_eq!(
        fmt.format_linear_si("V", "V", true, f64::NAN, 1.0),
        Err(AxisFormatError::NonFiniteBounds)
    );
    assert_eq!(
        fmt.format_linear_si("V", "V", true, 0.0, f64::INFINITY),
        Err(AxisFormatError::NonFiniteBounds)
    );
    assert_eq!(
        fmt.format_linear_si("V", "V", true, 5.0, 5.0),
        Err(AxisFormatError::InvalidDomain)
    );
    assert_eq!(
        fmt.format_linear_si("V", "V", true, 5.0, 1.0),
        Err(AxisFormatError::InvalidDomain)
    );
    assert_eq!(
        fmt.format_log10("Freq", "Hz", true, 0.0, 1e6),
        Err(AxisFormatError::InvalidDomain)
    );
    assert_eq!(
        fmt.format_log10("Freq", "Hz", true, -10.0, 1e6),
        Err(AxisFormatError::InvalidDomain)
    );
    assert_eq!(
        bad_ticks.format_linear_si("V", "V", true, 0.0, 10.0),
        Err(AxisFormatError::InvalidTargetTicks)
    );
    assert_eq!(
        bad_ticks.format_decibel("Gain", DbScaleKind::Db20, -20.0, 20.0),
        Err(AxisFormatError::InvalidTargetTicks)
    );
    assert_eq!(
        bad_ticks.format_phase(
            "Phase",
            PhaseUnit::Degrees,
            PhaseAxisMode::Unwrapped,
            0.0,
            90.0
        ),
        Err(AxisFormatError::InvalidTargetTicks)
    );

    let parse_err = DimensionGroupKey::from_unit_label("not_a_real_unit_xyz").unwrap_err();
    assert!(matches!(
        AxisFormatError::from(parse_err),
        AxisFormatError::Parse(_)
    ));
    assert!(DimensionGroupKey::from_unit_label("   ").is_err());
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_for_axis_and_group_key() {
    let key = DimensionGroupKey::of_quantity::<Voltage>();
    let json_key = serde_json::to_string(&key).expect("serialize key");
    let back_key: DimensionGroupKey = serde_json::from_str(&json_key).expect("deserialize key");
    assert_eq!(back_key, key);

    let axis = AxisScaleFormatter::default()
        .format_quantity("Time", 0.0 * nanosecond, 300.0 * nanosecond)
        .expect("time axis");
    let json_axis = serde_json::to_string(&axis).expect("serialize axis");
    let back_axis: thaum_core::axis::FormattedAxis =
        serde_json::from_str(&json_axis).expect("deserialize axis");
    assert_eq!(back_axis, axis);
}
