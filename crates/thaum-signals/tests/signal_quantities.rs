//! Integration tests for signal quantities.

use thaum::SiPrefix;
use thaum::f64::*;
use thaum_signals::{
    CurrentNoiseDensity, Dbc, DbcPerHz, Dbm, Decibel, TempCoPpm, VoltageNoiseDensity,
};

#[test]
fn decibel_and_dbm_arithmetic_and_conversions() {
    let gain = Decibel::from_amplitude_ratio(100.0);
    assert!((gain.value() - 40.0).abs() < 1e-12);
    assert!((gain.to_amplitude_ratio() - 100.0).abs() < 1e-10);

    let p_in = Dbm::from_power(1.0 * milliwatt);
    assert!(p_in.value().abs() < 1e-12);
    let p_out = p_in + Decibel::new(13.0);
    assert!((p_out.value() - 13.0).abs() < 1e-12);
    assert!(((p_out - p_in).value() - 13.0).abs() < 1e-12);
    assert!((Dbm::new(0.0).to_power().in_unit(milliwatt) - 1.0).abs() < 1e-12);
    assert_eq!("60.5 dB".parse::<Decibel>().unwrap(), Decibel::new(60.5));
    assert_eq!("-10 dBm".parse::<Dbm>().unwrap(), Dbm::new(-10.0));
}

#[test]
fn dbc_dbc_per_hz_and_noise_spectral_densities() {
    let hd2 = Dbc::from_amplitude_ratio(1e-3);
    assert!((hd2.value() - (-60.0)).abs() < 1e-12);
    assert!((hd2.to_amplitude_ratio() - 1e-3).abs() < 1e-15);
    assert!((hd2 + Decibel::new(6.0) - hd2).value().abs() - 6.0 < 1e-12);
    assert_eq!("-65.5 dBc".parse::<Dbc>().unwrap(), Dbc::new(-65.5));
    assert_eq!(format!("{}", Dbc::new(-60.0)), "-60 dBc");

    let pn = DbcPerHz::new(-122.0);
    let improved = pn - Decibel::new(3.0);
    assert!((improved.value() - (-125.0)).abs() < 1e-12);
    assert!(((pn - improved).value() - 3.0).abs() < 1e-12);
    assert!(
        (DbcPerHz::from_power_ratio_per_hz(pn.to_power_ratio_per_hz()).value() - (-122.0)).abs()
            < 1e-12
    );
    assert_eq!(
        "-118.5 dBc/Hz".parse::<DbcPerHz>().unwrap(),
        DbcPerHz::new(-118.5)
    );
    assert_eq!(format!("{}", DbcPerHz::new(-120.0)), "-120 dBc/Hz");

    // 1 kOhm resistor at 300 K -> sqrt(4 k_B T R) ≈ 4.0704 nV/√Hz
    let vn = VoltageNoiseDensity::thermal_johnson(1.0 * kiloohm, kelvin.at(300.0));
    assert!((vn.nv_per_rthz() - 4.0704).abs() < 0.01);
    let in_th = CurrentNoiseDensity::thermal_johnson(1.0 * kiloohm, kelvin.at(300.0));
    let vn_via_ohm = in_th * (1.0 * kiloohm);
    assert!((vn_via_ohm.v_per_rthz() - vn.v_per_rthz()).abs() < 1e-18);
    let in_via_div = vn / (1.0 * kiloohm);
    assert!((in_via_div.a_per_rthz() - in_th.a_per_rthz()).abs() < 1e-21);

    // Uncorrelated RSS and bandwidth integration over 1 MHz -> 4.0704 uVrms
    let v_rms = vn.integrated_rms(1.0 * megahertz);
    assert!((v_rms.in_unit(microvolt) - 4.0704).abs() < 0.01);
    let vn2 = vn.rss(vn);
    assert!((vn2.v_per_rthz() - vn.v_per_rthz() * std::f64::consts::SQRT_2).abs() < 1e-18);

    // Shot noise at 1 mA -> sqrt(2 q I) ≈ 17.901 pA/√Hz
    let i_shot = CurrentNoiseDensity::shot_noise(1.0 * milliampere);
    assert!((i_shot.pa_per_rthz() - 17.901).abs() < 0.01);
    assert!((i_shot.integrated_rms(1.0 * megahertz).in_unit(nanoampere) - 17.901).abs() < 0.01);

    // Parsing voltage & current noise density strings
    let parsed_v: VoltageNoiseDensity = "4.5 nV/√Hz".parse().unwrap();
    assert!((parsed_v.nv_per_rthz() - 4.5).abs() < 1e-12);
    let parsed_v2: VoltageNoiseDensity = "12 uV/rtHz".parse().unwrap();
    assert!((parsed_v2.uv_per_rthz() - 12.0).abs() < 1e-12);
    let parsed_i: CurrentNoiseDensity = "18 pA/sqrt(Hz)".parse().unwrap();
    assert!((parsed_i.pa_per_rthz() - 18.0).abs() < 1e-12);
    assert!("10 nV/Hz".parse::<VoltageNoiseDensity>().is_err());
    assert!("10 nA/√Hz".parse::<VoltageNoiseDensity>().is_err());
}

#[test]
fn underflow_is_not_a_zero_reading() {
    assert!("1e-999 dBm".parse::<Dbm>().is_err());
    assert!("1e-999 %".parse::<Percent>().is_err());
    assert!("1e-999 V/rtHz".parse::<VoltageNoiseDensity>().is_err());
    assert!("5e-324 ppb".parse::<Ppm>().is_err());
    assert_eq!("0e-999 dB".parse::<Decibel>().unwrap().value(), 0.0);
}

#[test]
fn spectral_density_shares_si_prefixes_and_normalizes_signed_zero() {
    for prefix in SiPrefix::ALL {
        let v = format!("1 {}V/√Hz", prefix.symbol())
            .parse::<VoltageNoiseDensity>()
            .unwrap();
        let i = format!("1 {}A/rtHz", prefix.ascii_symbol())
            .parse::<CurrentNoiseDensity>()
            .unwrap();
        assert!((v.v_per_rthz() / prefix.factor() - 1.0).abs() < 1e-14);
        assert_eq!(v.v_per_rthz(), i.a_per_rthz());
    }
    for prefix in ["u", "µ", "μ"] {
        let v = format!("1 {prefix}V/sqrt(Hz)")
            .parse::<VoltageNoiseDensity>()
            .unwrap();
        assert_eq!(v.uv_per_rthz(), 1.0);
    }
    assert_eq!(
        VoltageNoiseDensity::from_v_per_rthz(-0.0).to_string(),
        "0 V/√Hz"
    );
    assert_eq!(
        CurrentNoiseDensity::from_a_per_rthz(-0.0).to_string(),
        "0 A/√Hz"
    );
}

#[test]
fn psd_nan_does_not_turn_into_silence() {
    let v = VoltageNoiseDensity::from_psd_v2_per_hz(f64::NAN);
    assert!(!v.is_finite());
    assert!(!CurrentNoiseDensity::from_psd_a2_per_hz(f64::NAN).is_finite());
    assert!(
        !VoltageNoiseDensity::from_v_per_rthz(1.)
            .integrated_rms(f64::NAN * hertz)
            .in_unit(volt)
            .is_finite()
    );
    assert_eq!(
        VoltageNoiseDensity::from_psd_v2_per_hz(-1.),
        VoltageNoiseDensity::ZERO
    );
}

#[test]
fn dbm_to_power_finite() {
    let p = Dbm::new(3100.).to_power().in_unit(watt);
    assert!((p / 1e307 - 1.).abs() < 1e-12, "observed {p:e} W");
}

#[test]
fn dbm_from_finite_power() {
    let dbm = Dbm::from_power(1e307 * watt).value();
    assert!((dbm - 3100.).abs() < 1e-10, "observed {dbm} dBm");
}

#[test]
fn temperature_coefficients_use_temperature_differences() {
    let coefficient = "25 ppm/K".parse::<TempCoPpm>().unwrap();
    assert_eq!(coefficient, TempCoPpm::new(25.0));
    let per_kelvin = coefficient.to_inverse_temperature();
    assert_eq!(per_kelvin.in_unit(reciprocal_kelvin), 25e-6);
    assert_eq!(TempCoPpm::from_inverse_temperature(per_kelvin), coefficient);
}

#[cfg(feature = "serde")]
#[test]
fn temperature_coefficients_require_explicit_units_on_the_wire() {
    let coefficient = TempCoPpm::new(25.0);
    let json = serde_json::to_string(&coefficient).unwrap();
    assert_eq!(json, r#""25 ppm/degC""#);
    assert_eq!(
        serde_json::from_str::<TempCoPpm>(&json).unwrap(),
        coefficient
    );
    assert!(serde_json::from_str::<TempCoPpm>("25").is_err());
}
