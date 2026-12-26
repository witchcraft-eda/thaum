//! Integration tests for decibels and noise.

use thaum::f64::*;
use thaum::{Ppm, assert_close};
use thaum_signals::*;

#[test]
fn new_log_types_conversions_and_power_sums() {
    // Dbm <-> Dbw <-> Power <-> RMS Voltage
    let p_dbm = Dbm::new(10.0); // 10 mW
    assert_eq!(p_dbm.to_dbw(), Dbw::new(-20.0));
    assert_eq!(Dbm::from_dbw(Dbw::new(-20.0)), p_dbm);

    // 0 dBm into 50 ohm = 1 mW -> V_rms = sqrt(0.05) V ≈ 0.22360679775 V
    let v_50 = Dbm::new(0.0).to_rms_voltage(50.0 * ohm);
    assert!((v_50.in_unit(volt) - 0.05_f64.sqrt()).abs() < 1e-14);
    let back = Dbm::try_from_rms_voltage(v_50, 50.0 * ohm).unwrap();
    assert!((back.value() - 0.0).abs() < 1e-12);
    assert_eq!(
        Dbm::try_from_rms_voltage(1.0 * volt, 0.0 * ohm),
        Err(LogError::InvalidImpedance)
    );

    // Power sum without overflow at extreme dBm values
    let sum_equal = Dbm::new(10.0).power_sum(Dbm::new(10.0));
    assert!((sum_equal.value() - (10.0 + 10.0 * 2.0_f64.log10())).abs() < 1e-12);
    let sum_extreme = Dbm::new(5000.0).power_sum(Dbm::new(5000.0));
    assert!((sum_extreme.value() - (5000.0 + 10.0 * 2.0_f64.log10())).abs() < 1e-11);
    let sum_slice =
        Dbm::power_sum_slice(&[Dbm::new(0.0), Dbm::new(0.0), Dbm::new(0.0), Dbm::new(0.0)]);
    assert!((sum_slice.value() - 10.0 * 4.0_f64.log10()).abs() < 1e-12);

    // Dbv, Dbuv, Dbu, Dbfs, DbOhm
    let dbv = Dbv::from_voltage(1.0 * volt);
    assert_eq!(dbv.value(), 0.0);
    assert_eq!(dbv.to_dbuv(), Dbuv::new(120.0));
    assert!((Dbu::from_voltage(0.6_f64.sqrt() * volt).value()).abs() < 1e-12);
    assert!(
        (Dbv::from_dbm(Dbm::new(0.0), 50.0 * ohm)
            .to_dbm(50.0 * ohm)
            .value())
        .abs()
            < 1e-12
    );

    let dbfs = Dbfs::try_from_amplitude_ratio(0.5).unwrap();
    assert!((dbfs.value() - (-6.020_599_913_279_624)).abs() < 1e-12);
    assert_eq!(
        Dbfs::try_from_amplitude_ratio(0.0),
        Err(LogError::NonPositiveInput)
    );

    let z_db = DbOhm::from_resistance(1000.0 * ohm);
    assert!((z_db.value() - 60.0).abs() < 1e-12);
    assert!((z_db.to_resistance().in_unit(ohm) - 1000.0).abs() < 1e-10);

    // DbPerDecade, Octave, Decade, Neper
    let slope = DbPerDecade::new(-20.0);
    assert!((slope.to_db_per_octave() - (-20.0 / std::f64::consts::LOG2_10)).abs() < 1e-12);
    assert_eq!(slope * Decade::new(2.0), Decibel::new(-40.0));
    let oct = Octave::from_frequencies(1.0 * kilohertz, 8.0 * kilohertz);
    assert!((oct.value() - 3.0).abs() < 1e-12);
    assert!((oct.to_decades().to_octaves().value() - 3.0).abs() < 1e-12);

    let np = Neper::from_amplitude_ratio(std::f64::consts::E);
    assert!((np.value() - 1.0).abs() < 1e-14);
    assert!((np.to_decibel().to_amplitude_ratio() - std::f64::consts::E).abs() < 1e-13);

    // DbmPerHz integrated over 1 MHz -> +60 dB
    let floor = DbmPerHz::new(-174.0);
    let integrated = floor.try_integrated_power(1.0 * megahertz).unwrap();
    assert!((integrated.value() - (-114.0)).abs() < 1e-12);

    // NoiseFigure + Friis cascade
    let lna = (NoiseFigure::new(2.0), Decibel::new(20.0));
    let mixer = (NoiseFigure::new(10.0), Decibel::new(0.0));
    let total_nf = NoiseFigure::friis_cascade(&[lna, mixer]).unwrap();
    let expected_f = 10.0_f64.powf(0.2) + (10.0 - 1.0) / 100.0;
    assert!((total_nf.to_noise_factor() - expected_f).abs() < 1e-12);
    assert_eq!(
        NoiseFigure::try_from_noise_factor(0.5),
        Err(LogError::InvalidNoiseFactor)
    );

    // ToleranceValue & assert_close! on Decibel and referenced dB types
    let tol = Tolerance::from_absolute(Decibel::new(0.05)).unwrap();
    assert_close!(Dbm::new(10.02), Dbm::new(10.0), tol);
    assert_close!(Decibel::new(40.01), Decibel::new(40.0), tol);
}

#[test]
fn noise_densities_psd_transconductance_and_negative_rejection() {
    let vn = VoltageNoiseDensity::from_nv_per_rthz(5.0);
    assert!((vn.mv_per_rthz() - 5e-6).abs() < 1e-20);
    assert!((vn.pv_per_rthz() - 5000.0).abs() < 1e-12);

    // Div<f64> and transconductance Ohm's law: in = gm * vn, vn = in / gm, R_opt = vn / in
    let vn_in = vn / 10.0;
    assert!((vn_in.nv_per_rthz() - 0.5).abs() < 1e-12);
    let gm = 2.0 * millisiemens;
    let in_ = vn * gm;
    assert!((in_.pa_per_rthz() - 10.0).abs() < 1e-12);
    assert!((in_.na_per_rthz() - 0.01).abs() < 1e-15);
    assert!((in_.ua_per_rthz() - 1e-5).abs() < 1e-18);
    assert!((in_.ma_per_rthz() - 1e-8).abs() < 1e-21);
    assert!(((in_ / gm).nv_per_rthz() - 5.0).abs() < 1e-12);
    let r_opt = vn / in_;
    assert!((r_opt.in_unit(ohm) - 500.0).abs() < 1e-10);

    // VoltagePsd & CurrentPsd
    let psd = vn.psd();
    assert!((psd.v2_per_hz() - 25e-18).abs() < 1e-30);
    assert!((psd.sqrt().nv_per_rthz() - 5.0).abs() < 1e-12);
    let parsed_psd: VoltagePsd = "25 nV^2/Hz".parse().unwrap();
    assert!((parsed_psd.v2_per_hz() - 25e-18).abs() < 1e-30);
    assert!("-1 nV^2/Hz".parse::<VoltagePsd>().is_err());

    // Negative noise density rejected consistently on FromStr and try_*
    assert!("-5 nV/rtHz".parse::<VoltageNoiseDensity>().is_err());
    assert!("-1 pA/rtHz".parse::<CurrentNoiseDensity>().is_err());
    assert!(VoltageNoiseDensity::try_from_v_per_rthz(-1e-9).is_err());
    assert!(CurrentNoiseDensity::try_shot_noise(f64::NAN * ampere).is_err());
    assert!(CurrentNoiseDensity::try_shot_noise(1.0 * milliampere).is_ok());

    // TempCoPpm * TemperatureDifference -> Ppm
    let tc = TempCoPpm::new(25.0);
    let drift: Ppm = tc * (40.0 * delta_kelvin);
    assert_eq!(drift, Ppm::new(1000.0));
}

#[cfg(feature = "linear")]
#[test]
fn complex_db_helpers() {
    let z = thaum::Complex::new(3.0_f64, 4.0_f64);
    let db = Decibel::try_from_complex_amplitude(z).unwrap();
    assert!((db.value() - 20.0 * 5.0_f64.log10()).abs() < 1e-12);

    let v = thaum::Complex::new(0.0 * volt, 10.0 * volt);
    assert!((Dbv::from_complex_voltage(v).value() - 20.0).abs() < 1e-12);

    let imp = thaum::Complex::new(30.0 * ohm, 40.0 * ohm);
    assert!((DbOhm::from_complex_impedance(imp).value() - 20.0 * 50.0_f64.log10()).abs() < 1e-12);
}

#[cfg(feature = "serde")]
#[test]
fn serde_underflow_fix_and_new_types_roundtrip() {
    use serde::{Deserialize, Serialize};
    use thaum_signals::serde_prefixed::scalar_f64::{bits, dbfs, dbm, dbv};

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Wire {
        #[serde(with = "dbfs")]
        level: f64,
        #[serde(with = "bits")]
        enob: f64,
        #[serde(with = "dbm")]
        power: f64,
        #[serde(with = "dbv")]
        v_level: f64,
        nf: NoiseFigure,
        slope: DbPerDecade,
        psd: VoltagePsd,
    }

    #[derive(Deserialize)]
    struct OnlyDbfs {
        #[serde(with = "dbfs")]
        _v: f64,
    }

    #[derive(Deserialize)]
    struct OnlyBits {
        #[serde(with = "bits")]
        _v: f64,
    }

    let orig = Wire {
        level: -3.5,
        enob: 11.2,
        power: 5.0,
        v_level: -20.0,
        nf: NoiseFigure::new(1.8),
        slope: DbPerDecade::new(-40.0),
        psd: VoltagePsd::from_v2_per_hz(1e-16),
    };
    let json = serde_json::to_string(&orig).unwrap();
    let back: Wire = serde_json::from_str(&json).unwrap();
    assert_eq!(back, orig);

    // Underflowing decimal literals must NOT silently become 0.0!
    assert!(serde_json::from_str::<Dbfs>(r#""1e-999 dBFS""#).is_err());
    assert!(serde_json::from_str::<OnlyDbfs>(r#"{"_v":"1e-999 dBFS"}"#).is_err());
    assert!(serde_json::from_str::<OnlyBits>(r#"{"_v":"1e-999 bits"}"#).is_err());
    assert!(serde_json::from_str::<OnlyBits>(r#"{"_v":"0e-999 bits"}"#).is_ok());
}
