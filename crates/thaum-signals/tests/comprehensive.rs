//! Integration tests for comprehensive.

use std::str::FromStr;

use thaum::f64::{
    celsius, constants::si2019, delta_kelvin, hertz, megahertz, milliampere, milliwatt, ohm,
    reciprocal_kelvin, siemens, volt, watt,
};
use thaum_signals::{
    CurrentNoiseDensity, CurrentPsd, DbOhm, DbPerDecade, Dbc, DbcPerHz, Dbfs, Dbm, DbmPerHz, Dbu,
    Dbuv, Dbv, Dbw, Decade, Decibel, LogError, Neper, NoiseError, NoiseFigure, Octave, TempCoPpm,
    VoltageNoiseDensity, VoltagePsd,
};

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected}, got {actual} (diff = {})",
        (actual - expected).abs()
    );
}

#[test]
fn all_log_types_round_trip_display_and_parse_aliases() {
    let db: Decibel = "6.0 dB".parse().unwrap();
    assert_eq!(db.to_string().parse::<Decibel>().unwrap(), db);
    assert!("6.0 dBm".parse::<Decibel>().is_err());

    let dbm: Dbm = "0 dBW".parse().unwrap();
    assert_close(dbm.value(), 30.0, 1e-12);
    assert_eq!(dbm.to_string().parse::<Dbm>().unwrap(), dbm);

    let dbw: Dbw = "30 dBm".parse().unwrap();
    assert_close(dbw.value(), 0.0, 1e-12);
    assert_eq!(dbw.to_string().parse::<Dbw>().unwrap(), dbw);
    assert!("10 dBV".parse::<Dbm>().is_err());
    assert!("inf dBW".parse::<Dbm>().is_err());

    let dbv: Dbv = "120 dBµV".parse().unwrap();
    assert_close(dbv.value(), 0.0, 1e-12);
    assert_eq!(dbv.to_string().parse::<Dbv>().unwrap(), dbv);

    let dbuv: Dbuv = "0 dBV".parse().unwrap();
    assert_close(dbuv.value(), 120.0, 1e-12);
    assert_eq!("10 dBμV".parse::<Dbuv>().unwrap().value(), 10.0);

    let dbu: Dbu = "4.0 dBu".parse().unwrap();
    assert_eq!(dbu.to_string().parse::<Dbu>().unwrap(), dbu);
    assert_close(
        Dbu::new(0.0).to_voltage().in_unit(volt),
        0.6_f64.sqrt(),
        1e-12,
    );

    let dbfs: Dbfs = "-3.0 dBFS".parse().unwrap();
    assert_eq!(dbfs.to_string().parse::<Dbfs>().unwrap(), dbfs);
    assert_close(dbfs.to_power_ratio(), 10.0_f64.powf(-0.3), 1e-12);

    let dbohm: DbOhm = "34 dBΩ".parse().unwrap();
    assert_eq!(dbohm, "34 dBΩ".parse::<DbOhm>().unwrap());
    assert_eq!(dbohm.to_string().parse::<DbOhm>().unwrap(), dbohm);

    let dbc: Dbc = "-60 dBc".parse().unwrap();
    assert_eq!(dbc.to_string().parse::<Dbc>().unwrap(), dbc);

    let dbc_hz: DbcPerHz = "-120 dBc / Hz".parse().unwrap();
    assert_eq!(dbc_hz.to_string().parse::<DbcPerHz>().unwrap(), dbc_hz);

    let dbm_hz: DbmPerHz = "-174 dBm / Hz".parse().unwrap();
    assert_eq!(dbm_hz.to_string().parse::<DbmPerHz>().unwrap(), dbm_hz);

    let slope: DbPerDecade = "-6 dB/oct".parse().unwrap();
    assert_close(slope.value(), -6.0 * std::f64::consts::LOG2_10, 1e-12);
    assert_eq!(
        "-20 dB/decade".parse::<DbPerDecade>().unwrap().value(),
        -20.0
    );
    assert!("1e308 dB/oct".parse::<DbPerDecade>().is_err());

    let nf: NoiseFigure = "3.0 dB".parse().unwrap();
    assert_eq!(nf.to_string().parse::<NoiseFigure>().unwrap(), nf);

    let np: Neper = "1.0 neper".parse().unwrap();
    assert_eq!(np.to_string().parse::<Neper>().unwrap(), np);
    assert_close(Decibel::from_neper(np).to_neper().value(), 1.0, 1e-12);

    let oct: Octave = "2.0 octaves".parse().unwrap();
    assert_eq!(oct.to_string().parse::<Octave>().unwrap(), oct);

    let dec: Decade = "1.0 decades".parse().unwrap();
    assert_eq!(dec.to_string().parse::<Decade>().unwrap(), dec);
    assert_close(Decade::from(Octave::from(dec)).value(), 1.0, 1e-12);
}

#[test]
fn log_errors_and_power_sum_edge_cases() {
    assert_eq!(
        Decibel::try_from_amplitude_ratio(0.0),
        Err(LogError::NonPositiveInput)
    );
    assert_eq!(
        Decibel::try_from_power_ratio(-1.0),
        Err(LogError::NonPositiveInput)
    );
    assert_eq!(
        Decibel::new(f64::NAN).try_to_power_ratio(),
        Err(LogError::NonFinite)
    );
    assert_eq!(
        Decibel::new(1e4).try_to_power_ratio(),
        Err(LogError::Overflow)
    );
    assert_eq!(
        Dbm::try_from_rms_voltage(1.0 * volt, 0.0 * ohm),
        Err(LogError::InvalidImpedance)
    );
    assert_eq!(
        Dbm::new(0.0).try_to_rms_voltage(-50.0 * ohm),
        Err(LogError::InvalidImpedance)
    );
    assert_eq!(
        NoiseFigure::try_from_noise_factor(0.5),
        Err(LogError::InvalidNoiseFactor)
    );
    assert_eq!(
        NoiseFigure::try_from_noise_factor(f64::NAN),
        Err(LogError::InvalidNoiseFactor)
    );

    let equal = Dbm::new(10.0).power_sum(Dbm::new(10.0));
    assert_close(equal.value(), 10.0 + 10.0 * 2.0_f64.log10(), 1e-12);

    let dominated = Dbm::new(100.0).power_sum(Dbm::new(-200.0));
    assert_close(dominated.value(), 100.0, 1e-12);

    assert_eq!(
        Dbm::new(10.0).power_sum(Dbm::new(f64::NEG_INFINITY)),
        Dbm::new(10.0)
    );
    assert!(Dbm::new(10.0).power_sum(Dbm::new(f64::NAN)).is_nan());
    assert_eq!(Dbm::power_sum_slice(&[]), Dbm::new(f64::NEG_INFINITY));
    assert_close(
        Dbm::power_sum_slice(&[Dbm::new(0.0), Dbm::new(0.0), Dbm::new(0.0), Dbm::new(0.0)]).value(),
        10.0 * 4.0_f64.log10(),
        1e-12,
    );
    assert!(Dbm::power_sum_slice(&[Dbm::new(0.0), Dbm::new(f64::NAN)]).is_nan());

    let p = Dbm::from_power(1.0 * milliwatt);
    assert_close(p.value(), 0.0, 1e-12);
    assert_close(p.to_power().in_unit(watt), 1e-3, 1e-15);
}

#[test]
fn noise_density_physics_ohms_law_parsing_and_errors() {
    let r = 1_000.0 * ohm;
    let t = celsius.at(25.0);

    let vn = VoltageNoiseDensity::try_thermal_johnson(r, t).unwrap();
    let in_ = CurrentNoiseDensity::try_thermal_johnson(r, t).unwrap();

    let expected_v =
        (4.0 * (si2019::boltzmann_constant * t).in_unit(thaum::f64::joule) * 1_000.0).sqrt();
    assert_close(vn.v_per_rthz(), expected_v, 1e-15);
    assert_close((vn / r).a_per_rthz(), in_.a_per_rthz(), 1e-18);
    assert_close((in_ * r).v_per_rthz(), vn.v_per_rthz(), 1e-15);
    assert_close((vn / in_).in_unit(ohm), 1_000.0, 1e-10);
    assert_close(
        (vn * (1e-3 * siemens)).a_per_rthz(),
        in_.a_per_rthz(),
        1e-18,
    );

    let shot = CurrentNoiseDensity::try_shot_noise(1.0 * milliampere).unwrap();
    let expected_shot =
        (2.0 * si2019::elementary_charge.in_unit(thaum::f64::coulomb) * 1e-3).sqrt();
    assert_close(shot.a_per_rthz(), expected_shot, 1e-18);

    let rms = vn.try_integrated_rms(1.0 * megahertz).unwrap();
    assert_close(rms.in_unit(volt), vn.v_per_rthz() * 1e3, 1e-12);

    let v_psd = vn.psd();
    assert_close(
        v_psd.try_sqrt().unwrap().v_per_rthz(),
        vn.v_per_rthz(),
        1e-15,
    );
    assert_close(
        v_psd
            .try_integrated_rms(1.0 * megahertz)
            .unwrap()
            .in_unit(volt),
        rms.in_unit(volt),
        1e-12,
    );

    let rss =
        VoltageNoiseDensity::from_nv_per_rthz(3.0).rss(VoltageNoiseDensity::from_nv_per_rthz(4.0));
    assert_close(rss.nv_per_rthz(), 5.0, 1e-12);

    let parsed_v = VoltageNoiseDensity::from_str("4.0 nV/√Hz").unwrap();
    assert_close(parsed_v.nv_per_rthz(), 4.0, 1e-12);
    assert_close(
        VoltagePsd::from_str("9 nV^2/Hz")
            .unwrap()
            .sqrt()
            .nv_per_rthz(),
        3.0,
        1e-12,
    );
    assert_close(
        CurrentPsd::from_str("16 pA²/Hz")
            .unwrap()
            .sqrt()
            .pa_per_rthz(),
        4.0,
        1e-12,
    );

    assert!(VoltageNoiseDensity::from_str("-1 nV/rtHz").is_err());
    assert!(VoltagePsd::from_str("-1 nV^2/Hz").is_err());
    assert_eq!(
        VoltageNoiseDensity::try_thermal_johnson(-1.0 * ohm, t),
        Err(NoiseError::InvalidResistance)
    );
    assert_eq!(
        CurrentNoiseDensity::try_shot_noise(-1.0 * milliampere),
        Ok(shot)
    );
    assert_eq!(
        CurrentNoiseDensity::try_shot_noise(f64::NAN * milliampere),
        Err(NoiseError::Invalid("DC current"))
    );
    assert!(vn.try_integrated_rms(-1.0 * hertz).is_err());
    assert!(VoltagePsd::try_from_v2_per_hz(-1.0).is_err());
    assert!(CurrentPsd::try_from_a2_per_hz(f64::NAN).is_err());
}

#[test]
fn tempco_ppm_parsing_arithmetic_and_roundtrips() {
    let tc = TempCoPpm::from_str("25 ppm/ΔK").unwrap();
    let tc_pct = TempCoPpm::from_str("0.01 %/°C").unwrap();

    assert_close(tc.value(), 25.0, 1e-12);
    assert_close(tc_pct.value(), 100.0, 1e-12);
    assert_eq!(tc.to_string().parse::<TempCoPpm>().unwrap(), tc);
    assert_eq!("25 ppm/℃".parse::<TempCoPpm>().unwrap(), tc);
    assert!("1e308 %/degC".parse::<TempCoPpm>().is_err());
    assert!("25 ohm".parse::<TempCoPpm>().is_err());

    let shift = tc * (40.0 * delta_kelvin);
    assert_close(shift.value(), 1_000.0, 1e-12);
    assert_eq!((40.0 * delta_kelvin) * tc, shift);

    let inv_t = tc.to_inverse_temperature();
    assert_close(inv_t.in_unit(reciprocal_kelvin), 25e-6, 1e-18);
    assert_close(
        TempCoPpm::from_inverse_temperature(inv_t).value(),
        25.0,
        1e-12,
    );
}
