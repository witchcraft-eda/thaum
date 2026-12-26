//! Integration tests for rf semiconductor.

use core::f64::consts::{SQRT_2, TAU};
use thaum::f64::{
    Power, Voltage, ampere, farad, farad_per_width, femtofarad, femtofarad_per_micrometer,
    femtosecond, gigahertz, hertz, kiloohm, megahertz, meter, microampere, micrometer, microvolt,
    millisiemens, millivolt, milliwatt, nanometer, ohm, ohm_meter, radian, reciprocal_volt, second,
    siemens, volt, watt,
};
use thaum::{Coordinate, FloatClassification, Zero};
use thaum_signals::{
    DbcPerHz, Dbm, Dbuv, Dbv, Dbw, GainBandwidth, GateCapPerWidth, GmPerWidth, LogError,
    RfPowerExt, RfVoltageExt, SemiconductorError, SheetResistance, TransconductanceEfficiency,
    Z0_50_OHM,
};

fn assert_near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected} ± {tol}, got {actual} (diff = {})",
        (actual - expected).abs()
    );
}

fn assert_thaum_coord<T: Coordinate<Scalar = f64>>() {}

#[test]
fn z0_50_ohm_constant_and_50ohm_dbm_helpers() {
    assert_eq!(Z0_50_OHM, 50.0 * ohm);
    assert_eq!(Z0_50_OHM.in_unit(ohm), 50.0);

    let v_0dbm = (0.05_f64).sqrt() * volt;
    let level = Dbm::from_rms_voltage_50ohm(v_0dbm);
    let checked = Dbm::try_from_rms_voltage_50ohm(v_0dbm).unwrap();

    assert_near(level.value(), 0.0, 1e-12);
    assert_near(checked.value(), 0.0, 1e-12);

    let v_back = Dbm::ZERO.to_rms_voltage_50ohm();
    let v_back_checked = Dbm::ZERO.try_to_rms_voltage_50ohm().unwrap();

    assert_near(v_back.in_unit(volt), (0.05_f64).sqrt(), 1e-15);
    assert_near(v_back_checked.in_unit(volt), (0.05_f64).sqrt(), 1e-15);

    assert_eq!(
        Dbm::try_from_rms_voltage_50ohm(0.0 * volt),
        Err(LogError::NonPositiveInput)
    );
    assert_eq!(
        Dbm::new(f64::NAN).try_to_rms_voltage_50ohm(),
        Err(LogError::NonFinite)
    );
}

#[test]
fn arbitrary_z0_voltage_and_power_ext_conversions() {
    let v_1v = 1.0 * volt;

    let dbm_50 = v_1v.to_dbm(50.0 * ohm).unwrap();
    let dbm_50_shorthand = v_1v.to_dbm_50ohm().unwrap();
    let dbm_75 = v_1v.to_dbm(75.0 * ohm).unwrap();
    let dbm_600 = v_1v.to_dbm(600.0 * ohm).unwrap();

    assert_near(dbm_50.value(), 30.0 - 10.0 * 50.0_f64.log10(), 1e-12);
    assert_eq!(dbm_50, dbm_50_shorthand);
    assert_near(dbm_75.value(), 30.0 - 10.0 * 75.0_f64.log10(), 1e-12);
    assert_near(dbm_600.value(), 30.0 - 10.0 * 600.0_f64.log10(), 1e-12);

    assert_eq!(Dbm::from_voltage(v_1v, 75.0 * ohm).unwrap(), dbm_75);
    assert_near(
        dbm_75.to_voltage(75.0 * ohm).unwrap().in_unit(volt),
        1.0,
        1e-14,
    );

    let v_from_50 = Voltage::from_dbm(Dbm::ZERO, 50.0 * ohm).unwrap();
    let v_from_50_shorthand = Voltage::from_dbm_50ohm(Dbm::ZERO).unwrap();
    let v_from_75 = Voltage::from_dbm(Dbm::ZERO, 75.0 * ohm).unwrap();
    let v_from_600 = Voltage::from_dbm(Dbm::ZERO, 600.0 * ohm).unwrap();

    assert_near(v_from_50.in_unit(volt), (0.05_f64).sqrt(), 1e-15);
    assert_eq!(v_from_50, v_from_50_shorthand);
    assert_near(v_from_75.in_unit(volt), (0.075_f64).sqrt(), 1e-15);
    assert_near(v_from_600.in_unit(volt), (0.6_f64).sqrt(), 1e-15);

    assert_near(v_1v.to_dbv().unwrap().value(), 0.0, 1e-15);
    assert_near((1.0 * microvolt).to_dbuv().unwrap().value(), 0.0, 1e-12);
    assert_near(v_1v.to_dbuv().unwrap().value(), 120.0, 1e-12);

    let p = 100.0 * milliwatt;
    let p_dbm = p.to_dbm().unwrap();
    let p_dbw = p.to_dbw().unwrap();

    assert_near(p_dbm.value(), 20.0, 1e-12);
    assert_near(p_dbw.value(), -10.0, 1e-12);
    assert_near(Power::from_dbm(p_dbm).unwrap().in_unit(watt), 0.1, 1e-15);
    assert_near(Power::from_dbw(p_dbw).unwrap().in_unit(watt), 0.1, 1e-15);
    assert_near(
        Power::from_dbw(Dbw::ZERO).unwrap().in_unit(watt),
        1.0,
        1e-15,
    );

    assert_eq!(v_1v.to_dbm(0.0 * ohm), Err(LogError::InvalidImpedance));
    assert_eq!(v_1v.to_dbm(-50.0 * ohm), Err(LogError::InvalidImpedance));
    assert_eq!(
        Voltage::from_dbm(Dbm::ZERO, f64::NAN * ohm),
        Err(LogError::InvalidImpedance)
    );
    assert_eq!((0.0 * watt).to_dbm(), Err(LogError::NonPositiveInput));
    assert_eq!((-1.0 * milliwatt).to_dbw(), Err(LogError::NonPositiveInput));
}

#[test]
fn dbm_dbv_dbuv_round_trips_across_impedances() {
    let impedances = [50.0 * ohm, 75.0 * ohm, 600.0 * ohm, 1.0 * kiloohm];
    let levels = [-80.0, -30.0, 0.0, 13.5, 43.0];

    for z0 in impedances {
        for raw in levels {
            let dbm = Dbm::new(raw);
            let dbv = dbm.to_dbv(z0).unwrap();
            let dbuv = dbm.to_dbuv(z0).unwrap();

            assert_near(dbuv.value() - dbv.value(), 120.0, 1e-11);
            assert_near(Dbm::from_dbv(dbv, z0).unwrap().value(), raw, 1e-11);
            assert_near(Dbm::from_dbuv(dbuv, z0).unwrap().value(), raw, 1e-11);
            assert_near(
                Dbm::from_dbuv(dbv.to_dbuv(), z0).unwrap().value(),
                raw,
                1e-11,
            );
            assert_near(
                Dbm::from_dbv(dbuv.to_dbv(), z0).unwrap().value(),
                raw,
                1e-11,
            );
        }
    }

    assert_near(Dbm::ZERO.to_dbv(1.0 * kiloohm).unwrap().value(), 0.0, 1e-12);
    assert_near(
        Dbm::ZERO.to_dbuv(50.0 * ohm).unwrap().value(),
        106.989_700_043_360_19,
        1e-11,
    );
    assert_near(
        Dbm::ZERO.to_dbuv(75.0 * ohm).unwrap().value(),
        108.750_612_633_917,
        1e-11,
    );

    assert_eq!(Dbm::ZERO.to_dbv(0.0 * ohm), Err(LogError::InvalidImpedance));
    assert_eq!(
        Dbm::from_dbv(Dbv::ZERO, -75.0 * ohm),
        Err(LogError::InvalidImpedance)
    );
    assert_eq!(
        Dbm::new(f64::INFINITY).to_dbv(50.0 * ohm),
        Err(LogError::NonFinite)
    );
    assert_eq!(
        Dbm::from_dbv(Dbv::new(f64::NAN), 50.0 * ohm),
        Err(LogError::NonFinite)
    );
    assert_eq!(
        Dbm::ZERO.to_dbuv(f64::INFINITY * ohm),
        Err(LogError::InvalidImpedance)
    );
    assert_eq!(
        Dbm::from_dbuv(Dbuv::new(f64::NEG_INFINITY), 50.0 * ohm),
        Err(LogError::NonFinite)
    );
}

#[test]
fn dbc_per_hz_phase_and_time_jitter_integration() {
    let phase_noise = DbcPerHz::new(-140.0);
    let bw = 1.0 * megahertz;
    let carrier = 1.0 * gigahertz;

    let sigma_phi = phase_noise.integrated_rms_jitter_phase(bw).unwrap();
    let sigma_t = phase_noise.integrated_rms_time_jitter(bw, carrier).unwrap();

    let expected_phi = SQRT_2 * 1e-4;
    let expected_t = expected_phi / (TAU * 1e9);

    assert_near(sigma_phi.in_unit(radian), expected_phi, 1e-18);
    assert_near(sigma_t.in_unit(second), expected_t, 1e-28);
    assert_near(sigma_t.in_unit(femtosecond), 22.507_907_903_927_652, 1e-12);

    assert_eq!(
        DbcPerHz::new(f64::NAN).integrated_rms_jitter_phase(bw),
        Err(LogError::NonFinite)
    );
    assert_eq!(
        phase_noise.integrated_rms_jitter_phase(0.0 * hertz),
        Err(LogError::NonPositiveInput)
    );
    assert_eq!(
        phase_noise.integrated_rms_jitter_phase(-1.0 * megahertz),
        Err(LogError::NonPositiveInput)
    );
    assert_eq!(
        phase_noise.integrated_rms_time_jitter(bw, 0.0 * gigahertz),
        Err(LogError::NonPositiveInput)
    );
    assert_eq!(
        phase_noise.integrated_rms_time_jitter(bw, -1.0 * gigahertz),
        Err(LogError::NonPositiveInput)
    );
    assert_eq!(
        DbcPerHz::new(-10_000.0).integrated_rms_jitter_phase(bw),
        Err(LogError::Overflow)
    );
}

#[test]
fn sheet_resistance_physics_and_errors() {
    let r_sq = SheetResistance::try_from_ohms_per_square(250.0).unwrap();
    let r = r_sq
        .resistance(10.0 * micrometer, 2.0 * micrometer)
        .unwrap();

    assert_near(r.in_unit(kiloohm), 1.25, 1e-14);
    assert_near(r.in_unit(ohm), 1250.0, 1e-12);

    let metal =
        SheetResistance::from_resistivity_and_thickness(2.5e-8 * ohm_meter, 500.0 * nanometer)
            .unwrap();

    assert_near(metal.ohms_per_square(), 0.05, 1e-15);

    assert_eq!(
        SheetResistance::try_from_ohms_per_square(-1.0),
        Err(SemiconductorError::Negative("sheet resistance"))
    );
    assert_eq!(
        SheetResistance::try_from_ohms_per_square(f64::NAN),
        Err(SemiconductorError::NonFinite)
    );
    assert_eq!(
        SheetResistance::from_resistivity_and_thickness(-1e-8 * ohm_meter, 500.0 * nanometer),
        Err(SemiconductorError::Negative("resistivity"))
    );
    assert_eq!(
        SheetResistance::from_resistivity_and_thickness(2.5e-8 * ohm_meter, 0.0 * nanometer),
        Err(SemiconductorError::NonPositive("thickness"))
    );
    assert_eq!(
        r_sq.resistance(-1.0 * micrometer, 2.0 * micrometer),
        Err(SemiconductorError::Negative("length"))
    );
    assert_eq!(
        r_sq.resistance(10.0 * micrometer, 0.0 * micrometer),
        Err(SemiconductorError::NonPositive("width"))
    );
    assert_eq!(
        SheetResistance::from_ohms_per_square(1e308).resistance(10.0 * meter, 1.0 * meter),
        Err(SemiconductorError::Overflow)
    );
}

#[test]
fn transconductance_efficiency_cmos_sizing_and_errors() {
    let gm_id = TransconductanceEfficiency::try_from_per_volt(15.0).unwrap();
    let id = 100.0 * microampere;

    let gm = gm_id.transconductance(id);
    let id_back = gm_id.drain_current(gm).unwrap();
    let gm_id_back = TransconductanceEfficiency::from_gm_and_id(gm, id).unwrap();
    let v_star = gm_id.overdrive_voltage_approx().unwrap();

    assert_near(gm.in_unit(millisiemens), 1.5, 1e-15);
    assert_near(id_back.in_unit(microampere), 100.0, 1e-13);
    assert_near(gm_id_back.per_volt(), 15.0, 1e-14);
    assert_near(v_star.in_unit(millivolt), 2000.0 / 15.0, 1e-12);

    let inv_v = gm_id.to_inverse_voltage();
    assert_near(inv_v.in_unit(reciprocal_volt), 15.0, 1e-15);
    assert_eq!(
        TransconductanceEfficiency::from_inverse_voltage(inv_v),
        gm_id
    );

    assert_eq!(
        TransconductanceEfficiency::try_from_per_volt(-5.0),
        Err(SemiconductorError::Negative("transconductance efficiency"))
    );
    assert_eq!(
        TransconductanceEfficiency::from_gm_and_id(1.5 * millisiemens, 0.0 * ampere),
        Err(SemiconductorError::NonPositive("drain current"))
    );
    assert_eq!(
        TransconductanceEfficiency::ZERO.drain_current(1.5 * millisiemens),
        Err(SemiconductorError::NonPositive(
            "transconductance efficiency"
        ))
    );
    assert_eq!(
        TransconductanceEfficiency::ZERO.overdrive_voltage_approx(),
        Err(SemiconductorError::NonPositive(
            "transconductance efficiency"
        ))
    );
}

#[test]
fn gate_cap_and_gm_per_width_transit_frequency() {
    let gm_w = GmPerWidth::try_from_ms_per_mm(600.0).unwrap();
    let cgg_w = GateCapPerWidth::try_from_ff_per_um(1.2).unwrap();

    assert_near(gm_w.s_per_m(), 600.0, 1e-15);
    assert_near(gm_w.us_per_um(), 600.0, 1e-15);
    assert_eq!(GmPerWidth::from_us_per_um(600.0), gm_w);

    assert_near(cgg_w.f_per_m(), 1.2e-9, 1e-24);
    assert_near(cgg_w.ff_per_um(), 1.2, 1e-15);

    let width = 10.0 * micrometer;
    let total_gm = gm_w.transconductance(width);
    let total_cgg = cgg_w.capacitance(width);

    assert_near(total_gm.in_unit(millisiemens), 6.0, 1e-14);
    assert_near(total_cgg.in_unit(femtofarad), 12.0, 1e-14);

    assert_near(
        GmPerWidth::from_gm_and_width(total_gm, width)
            .unwrap()
            .ms_per_mm(),
        600.0,
        1e-12,
    );
    assert_near(
        GateCapPerWidth::from_capacitance_and_width(total_cgg, width)
            .unwrap()
            .ff_per_um(),
        1.2,
        1e-14,
    );

    let c_per_len = cgg_w.to_capacitance_per_length();
    assert_near(c_per_len.in_unit(femtofarad_per_micrometer), 1.2, 1e-15);
    assert_near(c_per_len.in_unit(farad_per_width), 1.2e-9, 1e-24);
    assert_eq!(
        GateCapPerWidth::from_capacitance_per_length(c_per_len),
        cgg_w
    );

    let ft = gm_w.transit_frequency(cgg_w).unwrap();
    let expected_ft_ghz = 600.0 / (TAU * 1.2e-9) / 1e9;

    assert_near(ft.in_unit(gigahertz), expected_ft_ghz, 1e-12);
    assert_near(ft.in_unit(gigahertz), 79.577_471_545_947_68, 1e-11);

    assert_eq!(
        gm_w.transit_frequency(GateCapPerWidth::ZERO),
        Err(SemiconductorError::NonPositive(
            "gate capacitance per width"
        ))
    );
    assert_eq!(
        GateCapPerWidth::try_from_ff_per_um(-0.1),
        Err(SemiconductorError::Negative("gate capacitance per width"))
    );
    assert_eq!(
        GateCapPerWidth::from_capacitance_and_width(12.0 * farad, 0.0 * meter),
        Err(SemiconductorError::NonPositive("width"))
    );
    assert_eq!(
        GmPerWidth::from_gm_and_width(-1.0 * siemens, 1.0 * micrometer),
        Err(SemiconductorError::Negative("transconductance"))
    );
}

#[test]
fn gain_bandwidth_figure_of_merit_and_errors() {
    let fom = GainBandwidth::try_from_ghz_um(12.0).unwrap();

    assert_near(fom.hz_m(), 12_000.0, 1e-12);
    assert_near(fom.ghz_um(), 12.0, 1e-15);

    let freq_65nm = fom.frequency_at_length(65.0 * nanometer).unwrap();
    let expected_ghz = 12_000.0 / 65e-9 / 1e9;

    assert_near(freq_65nm.in_unit(gigahertz), expected_ghz, 1e-11);
    assert_near(freq_65nm.in_unit(gigahertz), 184.615_384_615_384_6, 1e-10);

    let fom_roundtrip =
        GainBandwidth::from_frequency_and_length(freq_65nm, 65.0 * nanometer).unwrap();

    assert_near(fom_roundtrip.ghz_um(), 12.0, 1e-12);

    assert_eq!(
        GainBandwidth::try_from_ghz_um(-1.0),
        Err(SemiconductorError::Negative("gain-bandwidth product"))
    );
    assert_eq!(
        GainBandwidth::try_from_ghz_um(f64::MAX),
        Err(SemiconductorError::Overflow)
    );
    assert_eq!(
        fom.frequency_at_length(0.0 * nanometer),
        Err(SemiconductorError::NonPositive("length"))
    );
    assert_eq!(
        GainBandwidth::from_frequency_and_length(-1.0 * gigahertz, 65.0 * nanometer),
        Err(SemiconductorError::Negative("frequency"))
    );
}

#[test]
fn semiconductor_linear_arithmetic_and_trait_parity() {
    let a = SheetResistance::from_ohms_per_square(100.0);
    let b = SheetResistance::from_ohms_per_square(250.0);

    assert!(SheetResistance::ZERO.is_zero());
    assert!(a.is_finite());
    assert!(!a.is_nan());
    assert!(!a.is_infinite());
    assert!(FloatClassification::is_finite(&a));

    let mut acc = a + b;
    assert_near(acc.ohms_per_square(), 350.0, 1e-15);

    acc -= a;
    assert_near(acc.ohms_per_square(), 250.0, 1e-15);

    acc += a;
    acc *= 2.0;
    acc /= 7.0;
    assert_near(acc.ohms_per_square(), 100.0, 1e-14);

    assert_near(b / a, 2.5, 1e-15);
    assert_near((2.0 * a).ohms_per_square(), 200.0, 1e-15);
    assert_near((-a).abs().ohms_per_square(), 100.0, 1e-15);
    assert_eq!(a.min(b), a);
    assert_eq!(a.max(b), b);
    assert_eq!(b.clamp(SheetResistance::ZERO, a), a);

    let coord_roundtrip = <GateCapPerWidth as broomstick_core::Coordinate>::from_scalar(
        broomstick_core::Coordinate::into_scalar(GateCapPerWidth::from_ff_per_um(1.5)),
    );
    assert_eq!(coord_roundtrip, GateCapPerWidth::from_ff_per_um(1.5));

    assert_thaum_coord::<SheetResistance>();
    assert_thaum_coord::<TransconductanceEfficiency>();
    assert_thaum_coord::<GateCapPerWidth>();
    assert_thaum_coord::<GmPerWidth>();
    assert_thaum_coord::<GainBandwidth>();
}

#[cfg(feature = "alloc")]
#[test]
fn semiconductor_display_and_from_str_round_trips() {
    let r_sq = SheetResistance::from_ohms_per_square(250.0);
    assert_eq!(format!("{r_sq}"), "250 ohm/sq");
    assert_eq!(
        format!("{}", SheetResistance::from_ohms_per_square(-0.0)),
        "0 ohm/sq"
    );

    for text in [
        "250 ohm/sq",
        "250 Ω/sq",
        "250 Ω/□",
        "250 ohm/□",
        "0.25 kohm/sq",
        "0.25 kΩ/□",
    ] {
        let parsed: SheetResistance = text.parse().unwrap();
        assert_near(parsed.ohms_per_square(), 250.0, 1e-12);
    }
    assert_near(
        "50 mohm/sq"
            .parse::<SheetResistance>()
            .unwrap()
            .ohms_per_square(),
        0.05,
        1e-15,
    );
    assert_near(
        "1.5 Mohm/sq"
            .parse::<SheetResistance>()
            .unwrap()
            .ohms_per_square(),
        1.5e6,
        1e-9,
    );
    assert!("250 ohm".parse::<SheetResistance>().is_err());
    assert!("-10 ohm/sq".parse::<SheetResistance>().is_err());

    let gm_id = TransconductanceEfficiency::from_per_volt(15.0);
    assert_eq!(format!("{gm_id}"), "15 V^-1");
    for text in [
        "15 V^-1",
        "15 V⁻¹",
        "15 1/V",
        "15 S/A",
        "15 mS/mA",
        "15 uS/uA",
        "15 µS/µA",
    ] {
        let parsed: TransconductanceEfficiency = text.parse().unwrap();
        assert_near(parsed.per_volt(), 15.0, 1e-14);
    }
    assert!("15 V".parse::<TransconductanceEfficiency>().is_err());
    assert!("-15 V^-1".parse::<TransconductanceEfficiency>().is_err());

    let cgg_w = GateCapPerWidth::from_ff_per_um(1.2);
    assert_eq!(format!("{cgg_w}"), "1.2 fF/um");
    for text in ["1.2 fF/um", "1.2 fF/µm", "1.2 pF/mm", "1.2e-9 F/m"] {
        let parsed: GateCapPerWidth = text.parse().unwrap();
        assert_near(parsed.ff_per_um(), 1.2, 1e-14);
    }
    assert!("1.2 fF".parse::<GateCapPerWidth>().is_err());
    assert!("-1.2 fF/um".parse::<GateCapPerWidth>().is_err());

    let gm_w = GmPerWidth::from_ms_per_mm(600.0);
    assert_eq!(format!("{gm_w}"), "600 mS/mm");
    for text in [
        "600 mS/mm",
        "600 uS/um",
        "600 µS/µm",
        "0.6 mS/um",
        "0.6 mS/µm",
        "600 S/m",
    ] {
        let parsed: GmPerWidth = text.parse().unwrap();
        assert_near(parsed.ms_per_mm(), 600.0, 1e-12);
    }
    assert!("600 mS".parse::<GmPerWidth>().is_err());
    assert!("-600 mS/mm".parse::<GmPerWidth>().is_err());

    let fom = GainBandwidth::from_ghz_um(12.0);
    assert_eq!(format!("{fom}"), "12 GHz*um");
    for text in [
        "12 GHz*um",
        "12 GHz*µm",
        "12 GHz·µm",
        "12 MHz*mm",
        "12000 Hz*m",
    ] {
        let parsed: GainBandwidth = text.parse().unwrap();
        assert_near(parsed.ghz_um(), 12.0, 1e-13);
    }
    assert!("12 GHz/um".parse::<GainBandwidth>().is_err());
    assert!("-12 GHz*um".parse::<GainBandwidth>().is_err());
}

#[cfg(feature = "serde")]
#[test]
fn semiconductor_serde_round_trips_and_validation() {
    let r_sq = SheetResistance::from_ohms_per_square(250.0);
    let r_sq_json = serde_json::to_string(&r_sq).unwrap();
    assert_eq!(r_sq_json, r#""250 ohm/sq""#);
    assert_eq!(
        serde_json::from_str::<SheetResistance>(&r_sq_json).unwrap(),
        r_sq
    );

    let gm_id = TransconductanceEfficiency::from_per_volt(15.0);
    let gm_id_json = serde_json::to_string(&gm_id).unwrap();
    assert_eq!(gm_id_json, r#""15 V^-1""#);
    assert_eq!(
        serde_json::from_str::<TransconductanceEfficiency>(&gm_id_json).unwrap(),
        gm_id
    );

    let cgg_w = GateCapPerWidth::from_ff_per_um(1.2);
    let cgg_w_json = serde_json::to_string(&cgg_w).unwrap();
    assert_eq!(cgg_w_json, r#""1.2 fF/um""#);
    assert_eq!(
        serde_json::from_str::<GateCapPerWidth>(&cgg_w_json).unwrap(),
        cgg_w
    );

    let gm_w = GmPerWidth::from_ms_per_mm(600.0);
    let gm_w_json = serde_json::to_string(&gm_w).unwrap();
    assert_eq!(gm_w_json, r#""600 mS/mm""#);
    assert_eq!(
        serde_json::from_str::<GmPerWidth>(&gm_w_json).unwrap(),
        gm_w
    );

    let fom = GainBandwidth::from_ghz_um(12.0);
    let fom_json = serde_json::to_string(&fom).unwrap();
    assert_eq!(fom_json, r#""12 GHz*um""#);
    assert_eq!(
        serde_json::from_str::<GainBandwidth>(&fom_json).unwrap(),
        fom
    );

    // Extreme SI values outside scaled display range fall back cleanly to SI wire strings.
    let extreme_cap = GateCapPerWidth::from_f_per_m(1e305);
    let extreme_cap_json = serde_json::to_string(&extreme_cap).unwrap();
    assert_eq!(
        serde_json::from_str::<GateCapPerWidth>(&extreme_cap_json).unwrap(),
        extreme_cap
    );

    // Reject non-finite values, bare numbers, and mismatched units.
    assert!(serde_json::to_string(&SheetResistance::from_ohms_per_square(f64::NAN)).is_err());
    assert!(serde_json::to_string(&GateCapPerWidth::from_f_per_m(f64::INFINITY)).is_err());
    assert!(serde_json::to_string(&GainBandwidth::from_hz_m(f64::NEG_INFINITY)).is_err());
    assert!(serde_json::from_str::<SheetResistance>("250").is_err());
    assert!(serde_json::from_str::<GateCapPerWidth>(r#""600 mS/mm""#).is_err());
    assert!(serde_json::from_str::<GmPerWidth>(r#""1.2 fF/um""#).is_err());
    assert!(serde_json::from_str::<GainBandwidth>(r#""15 V^-1""#).is_err());
}
