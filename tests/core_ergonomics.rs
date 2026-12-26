//! Integration tests for core ergonomics.

#![cfg(all(feature = "model", feature = "autodiff", feature = "serde"))]

use thaum::differentiation::{AbsoluteTemperature, Dual, RealFunctions};
use thaum::f64::*;
use thaum::format::{display_si, display_with};
use thaum::parsing::spice::{
    parse_spice, parse_spice_leading, parse_spice_leading_quantity, parse_spice_scalar,
};
use thaum::{
    Coordinate, DbuScale, DisplayStyle, DynQuantity, FloatClassification, Grid, IntegerGrid,
    Number, Percent, Ppb, Ppm, PrefixedUnit, Quantity, QuantityKind, Rounding, StateError,
    StateSpace, Tolerance, UnitNotation, Zero, assert_close, linear_map, quantity_space,
    state_space,
};

#[test]
fn linear_map_supports_direct_division_and_matrix_blocks() {
    #[derive(Clone, Copy, Debug, PartialEq, thaum::QuantitySpace)]
    struct Inputs {
        force: Force,
        voltage: Voltage,
        disp: Vector2<Length>,
    }
    #[derive(Clone, Copy, Debug, PartialEq, thaum::QuantitySpace)]
    struct Outputs {
        accel: Acceleration,
        di_dt: CurrentRate,
        spring_force: Vector2<Force>,
    }

    let mass = 2.0 * kilogram;
    let inductance = 0.5 * henry;
    let stiffness = Matrix2::from_array([
        [10.0 * newton / meter, -2.0 * newton / meter],
        [-2.0 * newton / meter, 10.0 * newton / meter],
    ]);

    let map = linear_map!(|s: Inputs| Outputs {
        accel: -s.force / mass,
        di_dt: s.voltage / inductance,
        spring_force: -stiffness * s.disp,
    });

    let out = map
        * Inputs {
            force: 6.0 * newton,
            voltage: 3.0 * volt,
            disp: [0.5, 1.0] * meter,
        };
    assert_eq!(out.accel, -3.0 * meter / second / second);
    assert_eq!(out.di_dt, 6.0 * ampere / second);
    assert_eq!(out.spring_force, [-3.0, -9.0] * newton);
}

#[test]
fn quantity_space_derives_left_scalar_and_assign_ops() {
    quantity_space! {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct RlcState => RlcRate {
            v: Voltage,
            i: Current,
        }
    }

    let mut s = RlcState {
        v: 2.0 * volt,
        i: 0.5 * ampere,
    };
    let r = RlcRate {
        v: 4.0 * volt / second,
        i: 1.0 * ampere / second,
    };
    assert_eq!(2.0 * s, s * 2.0);
    assert_eq!(2.0 * r, r * 2.0);
    assert_eq!((0.5 * second) * r, r * (0.5 * second));
    s *= 3.0;
    assert_eq!(s.v, 6.0 * volt);
    s /= 2.0;
    assert_eq!(s.v, 3.0 * volt);
    let zero_state: RlcState = RlcState::ZERO;
    assert_eq!(
        zero_state,
        RlcState {
            v: Voltage::ZERO,
            i: Current::ZERO
        }
    );
    assert!(!format!("{r:?}").is_empty());
}

#[test]
fn state_space_macro_supports_temperature_and_autodiff() {
    state_space! {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct ThermalCircuit => (ThermalDelta, ThermalRate) {
            temp: Temperature,
            v: Voltage,
        }
    }

    let s: ThermalCircuit = ThermalCircuit {
        temp: celsius.at(25.0),
        v: 3.3 * volt,
    };
    let delta: ThermalDelta = ThermalDelta {
        temp: 10.0 * delta_kelvin,
        v: 0.2 * volt,
    };
    let next = s.retract(delta).unwrap();
    assert_close!(
        next.temp,
        celsius.at(35.0),
        Tolerance::from_absolute(1e-12 * delta_kelvin).unwrap()
    );
    assert_close!(
        next.v,
        3.5 * volt,
        Tolerance::from_absolute(1e-12 * volt).unwrap()
    );
    let recovered: ThermalDelta = next.difference(s).unwrap();
    assert_close!(
        recovered.temp,
        delta.temp,
        Tolerance::from_absolute(1e-12 * delta_kelvin).unwrap()
    );

    // Family-generic physics model over state_space! + autodiff::linearize_state
    {
        fn thermal_model<Q: thaum::QuantityFamily>(s: ThermalCircuit<Q>) -> ThermalCircuit<Q> {
            let gain = Q::constant(2.0 * volt / delta_kelvin);
            let dt = s.temp - Q::constant(celsius.at(25.0));
            ThermalCircuit {
                temp: s.temp + dt,
                v: s.v + gain * dt,
            }
        }

        let lin = thaum_autodiff::linearize_state(thermal_model, s).unwrap();
        let d_out: ThermalDelta = lin.jacobian
            * ThermalDelta {
                temp: 1.0 * delta_kelvin,
                v: 0.5 * volt,
            };
        assert_close!(
            d_out.temp,
            2.0 * delta_kelvin,
            Tolerance::from_absolute(1e-12 * delta_kelvin).unwrap()
        );
        assert_close!(
            d_out.v,
            2.5 * volt,
            Tolerance::from_absolute(1e-12 * volt).unwrap()
        );
    }
}

#[test]
fn parser_rejects_malformed_bare_digit_exponents() {
    for bad in ["5 12", "5 m 2", "5 m2²", "5 m2^2", "5 (m)2", "5 (m) 3"] {
        assert!(
            bad.parse::<Area>().is_err() && bad.parse::<Length>().is_err(),
            "expected rejection for {bad:?}"
        );
    }
    assert_eq!("5 m2".parse::<Area>().unwrap(), 5.0 * square_meter);
    assert_eq!("5 m²".parse::<Area>().unwrap(), 5.0 * square_meter);
    assert_eq!(
        "4 (m/s)²".parse::<VelocitySquared>().unwrap(),
        (2.0 * meter / second).sq()
    );
    assert_eq!("2 1/s".parse::<Frequency>().unwrap(), 2.0 * hertz);
}

#[test]
fn f32_format_wire_avoids_f64_widening_noise_and_roundtrips_bit_exact() {
    use thaum::f32 as u32f;
    assert_eq!((0.1_f32 * u32f::volt).format_wire().unwrap(), "100 mV");
    assert_eq!((1.5_f32 * u32f::volt).format_wire().unwrap(), "1.5 V");
    assert_eq!(
        (0.1_f32 * u32f::square_meter).format_wire().unwrap(),
        "0.1 m^2"
    );

    for v in [
        0.0_f32,
        -0.0,
        0.1,
        0.3,
        1.5,
        12.345,
        1e-15,
        999.999e-6,
        1.234567e12,
        f32::MIN_POSITIVE,
    ] {
        for cand in [v.next_down(), v, v.next_up()] {
            if !cand.is_finite() {
                continue;
            }
            let q = cand * u32f::volt;
            let wire = q.format_wire().unwrap();
            let parsed: u32f::Voltage = wire.parse().unwrap();
            assert_eq!(
                parsed.to_bits(),
                (if cand == 0.0 { 0.0_f32 } else { cand }).to_bits(),
                "wire={wire} for {cand}"
            );
        }
    }
}

#[test]
fn scalar_point_state_space_distinguishes_non_finite_from_outside_domain() {
    let p = (100.0 * pascal).absolute().unwrap();
    assert_eq!(
        p.retract(-200.0 * pascal.difference()),
        Err(StateError::OutsideDomain)
    );
    assert_eq!(
        p.retract(f64::NAN * pascal.difference()),
        Err(StateError::NonFinite)
    );
    assert_eq!(
        p.retract(f64::INFINITY * pascal.difference()),
        Err(StateError::NonFinite)
    );
    assert_eq!(
        <AbsolutePressure as thaum::AffineState>::try_from_origin(f64::NAN * pascal.difference()),
        Err(StateError::NonFinite)
    );
    assert_eq!(
        <Temperature as thaum::AffineState>::try_from_origin(f64::INFINITY * delta_kelvin),
        Err(StateError::NonFinite)
    );
}

#[test]
fn display_si_fixes_and_display_style_notations() {
    // Upper bound & extreme scientific fallback
    assert_eq!(thaum::select_si_prefix(1e15), None);
    assert_eq!(thaum::select_si_prefix(1e300), None);
    assert_eq!(display_si(1e300, "V").to_string(), "1.00e300 V");

    // Rounding across decade promotes cleanly
    assert_eq!(format!("{:.2}", display_si(0.999999, "V")), "1.00 V");
    assert_eq!(format!("{:.1}", display_si(999.99e-3, "V")), "1.0 V");
    assert_eq!(format!("{:.2}", display_si(-0.999999, "V")), "-1.00 V");
    assert_eq!(format!("{:.2}", display_si(999.999e12, "V")), "1.00e15 V");

    // +0 sign preservation
    assert_eq!(format!("{:+}", display_si(0.0, "V")), "+0 V");

    // DisplayStyle presets
    let r = 2.2e6 * ohm;
    assert_eq!(
        r.display_with(DisplayStyle::ENGINEERING).to_string(),
        "2.20 MΩ"
    );
    assert_eq!(r.display_with(DisplayStyle::ASCII).to_string(), "2.20 Mohm");
    assert_eq!(r.display_with(DisplayStyle::SPICE).to_string(), "2.2meg");
    assert_eq!(
        r.display_with(DisplayStyle::SPICE_WITH_UNIT).to_string(),
        "2.2megohm"
    );
    assert_eq!(
        r.display_with(DisplayStyle::LATEX).to_string(),
        r"2.20\,\mathrm{M}\Omega"
    );

    let c = 1.5e-18 * farad;
    // SPICE caps at femto so bare `a` (Amperes) is never emitted
    assert_eq!(c.display_with(DisplayStyle::SPICE).to_string(), "1.5e-18");
    assert_eq!(
        display_with(f64::NAN, "V", DisplayStyle::LATEX).to_string(),
        r"\text{—}"
    );
    assert_eq!(DisplayStyle::ASCII.notation, UnitNotation::Ascii);
}

#[test]
fn grid_wide_opposite_sign_and_dbu_scale() {
    use thaum::QuantityRangeExt;
    let intervals: Vec<_> = (-1e308 * meter..=1e308 * meter)
        .intervals(1e308 * meter)
        .collect();
    assert_eq!(intervals.len(), 2);
    assert_eq!(intervals[0].start, -1e308 * meter);
    assert_eq!(intervals[1].end, 1e308 * meter);

    let scale = DbuScale::new(1.0 * nanometer).unwrap();
    let dbu: Quantity<thaum::kinds::Length, i64> = scale.from_quantity(180.4 * nanometer).unwrap();
    assert_eq!(dbu.raw(), 180);
    assert_close!(
        scale.to_quantity(dbu),
        180.0 * nanometer,
        Tolerance::from_absolute(1e-18 * meter).unwrap()
    );
    let mfg_grid = IntegerGrid::new(5).unwrap();
    let snapped = scale
        .snap(183.0 * nanometer, mfg_grid, Rounding::Nearest)
        .unwrap();
    assert_eq!(snapped.raw(), 185);
    let _ = Grid::new(1.0 * nanometer).unwrap();
}

#[test]
fn number_ratio_tolerance_and_reading_ergonomics() {
    let n = Number::from(2.0_f64);
    assert_eq!(n.exp2(), 4.0);
    assert_eq!(n.log2(), 1.0);
    assert_eq!(Number::from(100.0_f64).log10(), 2.0);
    assert_eq!(Number::from(27.0_f64).cbrt(), 3.0);
    assert_eq!(Number::from(3.0_f64).hypot(Number::from(4.0)), 5.0);
    assert_eq!(
        Number::from(5.0_f64).try_clamp(Number::from(1.0), Number::from(3.0)),
        Some(Number::from(3.0))
    );
    assert_eq!(
        Number::from(5.0_f64).try_clamp(Number::from(3.0), Number::from(1.0)),
        None
    );

    // Ratio: Percent, Ppm, Ppb
    let p = Percent::new(5.0);
    assert_eq!(Ppm::from(p), Ppm::new(50_000.0));
    assert_eq!(Ppb::from(Ppm::new(2.5)), Ppb::new(2500.0));
    assert_eq!("250 ppb".parse::<Ppb>().unwrap(), Ppb::new(250.0));
    assert_eq!(p * (10.0 * volt), 0.5 * volt);
    assert_eq!((10.0 * volt) * Ppm::new(100.0), 1.0 * millivolt);
    assert!(Ppb::ZERO.is_zero());
    assert!(p.is_finite());
    assert_close!(
        Percent::new(5.0),
        Percent::new(5.05),
        Tolerance::<Ratio>::from_absolute(0.001 * one).unwrap()
    );

    // Tolerance PartialEq + Complex/Matrix assert_close!
    let t1 = Tolerance::new(1.0 * millivolt, 1e-6).unwrap();
    let t2 = Tolerance::new(1.0 * millivolt, 1e-6).unwrap();
    assert_eq!(t1, t2);
    assert_close!(
        Complex::new(3.0 * ohm, 4.0 * ohm),
        Complex::new(3.0001 * ohm, 4.0 * ohm),
        Tolerance::from_absolute(1.0 * milliohm).unwrap()
    );
    assert_close!(
        Matrix2::from_array([[1.0 * volt, 0.0 * volt], [0.0 * volt, 1.0 * volt]]),
        Matrix2::from_array([[1.0001 * volt, 0.0 * volt], [0.0 * volt, 1.0 * volt]]),
        Tolerance::from_absolute(1.0 * millivolt).unwrap()
    );

    // Reading * Reading cancellation + assign ops
    let cycles: Number<f64> = megahertz.reading(2.0) * microsecond.reading(3.0);
    assert_eq!(cycles, 6.0);
    let mut r = millivolt.reading(10.0);
    r *= 2.5;
    r /= 5.0;
    assert_eq!(r.raw(), 5.0);
    assert!(FloatClassification::is_finite(&r));
    assert!(
        r.ensure_within(millivolt.reading(0.0)..=millivolt.reading(10.0))
            .is_ok()
    );
}

#[test]
fn real_functions_elementary_derivatives_and_temperature_fourth_power_recovery() {
    let x = Dual::new(0.5_f64, 1.0);
    assert!(
        (x.try_exp2().unwrap().tangent - (2.0_f64.powf(0.5) * core::f64::consts::LN_2)).abs()
            < 1e-13
    );
    assert!((x.try_exp_m1().unwrap().tangent - 0.5_f64.exp()).abs() < 1e-13);
    assert!((x.try_ln_1p().unwrap().tangent - (1.0 / 1.5)).abs() < 1e-13);
    assert!(
        (x.try_log10().unwrap().tangent - (1.0 / (0.5 * core::f64::consts::LN_10))).abs() < 1e-13
    );
    assert!((x.try_cbrt().unwrap().tangent - (1.0 / (3.0 * 0.5_f64.cbrt().powi(2)))).abs() < 1e-13);
    assert!((x.try_powi(3).unwrap().tangent - 0.75).abs() < 1e-13);
    assert!((x.try_powf(Dual::new(2.0, 0.0)).unwrap().tangent - 1.0).abs() < 1e-13);
    assert!((x.try_sin().unwrap().tangent - 0.5_f64.cos()).abs() < 1e-13);
    assert!((x.try_cos().unwrap().tangent + 0.5_f64.sin()).abs() < 1e-13);
    assert!((x.try_tan().unwrap().tangent - 1.0 / 0.5_f64.cos().powi(2)).abs() < 1e-13);
    assert!((x.try_asin().unwrap().tangent - 1.0 / (1.0 - 0.25_f64).sqrt()).abs() < 1e-13);
    assert!((x.try_acos().unwrap().tangent + 1.0 / (1.0 - 0.25_f64).sqrt()).abs() < 1e-13);
    assert!((x.try_atan().unwrap().tangent - 1.0 / 1.25).abs() < 1e-13);
    assert!((x.try_sinh().unwrap().tangent - 0.5_f64.cosh()).abs() < 1e-13);
    assert!((x.try_cosh().unwrap().tangent - 0.5_f64.sinh()).abs() < 1e-13);
    assert!((x.try_tanh().unwrap().tangent - 1.0 / 0.5_f64.cosh().powi(2)).abs() < 1e-13);
    assert!((x.try_asinh().unwrap().tangent - 1.0 / 0.5_f64.hypot(1.0)).abs() < 1e-13);
    assert!(
        (Dual::new(2.0_f64, 1.0).try_acosh().unwrap().tangent - 1.0 / 3.0_f64.sqrt()).abs() < 1e-13
    );
    assert!((x.try_atanh().unwrap().tangent - 1.0 / 0.75).abs() < 1e-13);

    // Nondifferentiable boundaries
    assert_eq!(
        Dual::new(0.0_f64, 1.0).try_cbrt().unwrap_err(),
        thaum::DifferentiationError::Nondifferentiable
    );
    assert_eq!(
        Dual::new(1.0_f64, 1.0).try_asin().unwrap_err(),
        thaum::DifferentiationError::Nondifferentiable
    );
    assert_eq!(
        Dual::new(1.0_f64, 1.0).try_acosh().unwrap_err(),
        thaum::DifferentiationError::Nondifferentiable
    );

    // Overflow recovery on Temperature::fourth_power tangent:
    // T = 1e110 K -> T^3 = 1e330 overflows f64, but 4 * T^3 * (1e-300 K) = 4e30 is finite!
    let huge_t = Dual::new(kelvin.at(1e110), 1e-300 * delta_kelvin);
    let t4 = huge_t.fourth_power();
    assert!((t4.tangent.into_si() - 4e30).abs() / 4e30 < 1e-12);

    // exact_eq and broomstick Dual interop
    let a = Dual::new(1.0_f64, 2.0);
    let b = Dual::new(1.0_f64, 3.0);
    assert_eq!(a, b);
    assert!(!a.exact_eq(&b));
    let bd: thaum::differentiation::ScalarDual<f64> = a.into();
    assert!(Dual::from(bd).exact_eq(&a));
}

#[test]
fn spice_dialect_and_dyn_quantity() {
    assert!((parse_spice_scalar("2.5meg").unwrap() - 2.5e6).abs() < 1e-6);
    assert!((parse_spice_scalar("15.50 MHz").unwrap() - 15.5e6).abs() < 1e-6);
    assert!((parse_spice_scalar("24.00 MΩ").unwrap() - 24e6).abs() < 1e-6);
    assert!((parse_spice_scalar("10mil").unwrap() - 254e-6).abs() < 1e-12);
    assert!((parse_spice_leading("dc 3300mV ac 1").unwrap() - 3.3).abs() < 1e-12);

    assert_eq!(parse_spice::<Resistance>("10k").unwrap(), 10.0 * kiloohm);
    assert_eq!(parse_spice::<Resistance>("10kΩ").unwrap(), 10.0 * kiloohm);
    assert!(parse_spice::<Resistance>("10pF").is_err());
    assert_eq!(
        parse_spice_leading_quantity::<Voltage>("dc 3.3V ac 1").unwrap(),
        3.3 * volt
    );

    // DynQuantity
    let dv = DynQuantity::parse("3300 mV").unwrap();
    assert_eq!(dv, DynQuantity::from_quantity(3.3 * volt));
    assert_eq!(dv.try_as::<Voltage>().unwrap(), 3.3 * volt);
    assert!(dv.try_as::<Current>().is_err());
    assert_eq!(dv.kind(), Some(QuantityKind::Voltage));
    assert_eq!(dv.in_unit(millivolt).unwrap(), 3300.0);

    let dr = DynQuantity::parse_spice("10kΩ").unwrap();
    let di = dv.try_div(&dr).unwrap();
    assert_close!(
        di.try_as::<Current>().unwrap(),
        0.33 * milliampere,
        Tolerance::from_absolute(1e-15 * ampere).unwrap()
    );

    let dt = DynQuantity::parse("25 degC").unwrap();
    assert_eq!(dt.try_as_temperature::<f64>().unwrap(), celsius.at(25.0));
    assert!(dt.try_as::<TemperatureDifference>().is_err());

    let wire = serde_json::to_string(&dv).unwrap();
    assert_eq!(wire, "\"3.3 V\"");
    let roundtrip: DynQuantity = serde_json::from_str(&wire).unwrap();
    assert_eq!(roundtrip, dv);
}
