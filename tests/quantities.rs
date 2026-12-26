//! Integration tests for quantities.

use thaum::f64::*;

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

#[test]
fn parses_and_converts_compound_units() {
    for text in [
        "0.1mol/L",
        "100 mol/m^3",
        "100 mol m^-3",
        "100mol/m³",
        "1e-1 mol / (L)",
    ] {
        let concentration: MolarConcentration = text.parse().unwrap();
        close(concentration.in_unit(mole / liter), 0.1);
    }

    for text in ["0.1L/(mol*s)", "0.1 L mol^-1 s^-1", "0.0001 m^3/(mol·s)"] {
        let rate: SecondOrderRateConstant = text.parse().unwrap();
        close(rate.in_unit(liter / mole / second), 0.1);
    }

    let volume: Volume = "1cm³".parse().unwrap();
    close(volume.in_unit(milliliter), 1.0);

    for text in ["1us", "1µs", "1μs"] {
        close(text.parse::<Time>().unwrap().in_unit(microsecond), 1.0);
    }
    close(" +.5 min ".parse::<Time>().unwrap().in_unit(second), 30.0);
    close(
        "-2e-3mol/L"
            .parse::<MolarConcentration>()
            .unwrap()
            .in_unit(mole / liter),
        -0.002,
    );
}

#[test]
fn rejects_missing_malformed_or_incompatible_units() {
    for text in [
        "",
        "1",
        "mol/L",
        "NaN mol/L",
        "inf mol/L",
        "1e mol/L",
        "1mol/",
        "1(mol/L",
        "1mol/L)",
        "1mol//L",
        "1mol^/L",
        "1mol^999999/L",
        "1banana",
        "1s",
        "1mol*L",
        "1e999mol/L",
        "1e-999mol/L",
    ] {
        assert!(
            text.parse::<MolarConcentration>().is_err(),
            "accepted {text:?}"
        );
    }

    let error = "1s".parse::<MolarConcentration>().unwrap_err().to_string();
    assert!(error.contains("molar concentration"));
    let nested = format!("1{}mol/L{}", "(".repeat(100), ")".repeat(100));
    assert!(nested.parse::<MolarConcentration>().is_err());
}

#[test]
fn arithmetic_preserves_physics_and_infers_types() {
    let a = 0.1 * mole / liter;
    let b = 0.2 * mole / liter;
    let k: SecondOrderRateConstant = "0.1L/(mol*s)".parse().unwrap();
    let consumed = k * a * b * (0.1 * second);
    close(consumed.in_unit(mole / liter), 0.0002);
    close((a * (2.0 * liter)).in_unit(mole), 0.2);
    close(((a * liter) / a).in_unit(liter), 1.0);
    close((a / b).into_inner(), 0.5);
    close((2.0 * minute).in_unit(second), 120.0);
    // Unit expressions can be composed first or interleaved with values.
    close(
        (0.1 * (mole / liter)).in_unit(mole / liter),
        a.in_unit(mole / liter),
    );
}

#[test]
fn f32_uses_the_same_api_with_its_own_storage() {
    use thaum::f32::*;
    assert_eq!(
        std::mem::size_of::<MolarConcentration>(),
        std::mem::size_of::<f32>()
    );
    let a: MolarConcentration = "0.1mol/L".parse().unwrap();
    let k: SecondOrderRateConstant = "0.1L/(mol*s)".parse().unwrap();
    let consumed = k * a * a * (0.1 * second);
    assert!((consumed.in_unit(mole / liter) - 0.0001).abs() < 1e-10);
    assert!("1e40s".parse::<Time>().is_err());
    assert!("1e-50s".parse::<Time>().is_err());
}

#[test]
fn validation_respects_bounds_and_compatible_units() {
    let value = 100.0 * millisecond;
    value.ensure_within(0.1 * second..=1.0 * second).unwrap();
    value.ensure_within(..=0.1 * second).unwrap();
    value.ensure_within(0.1 * second..).unwrap();
    value.ensure_within(..).unwrap();
    assert!(value.ensure_within(..0.1 * second).is_err());
    assert!(
        value
            .ensure_within((std::ops::Bound::Excluded(value), std::ops::Bound::Unbounded))
            .is_err()
    );
    let error = value.ensure_between_zero_and(0.05 * second).unwrap_err();
    assert_eq!(error.value, value);
    assert_eq!(error.upper, std::ops::Bound::Included(0.05 * second));
    assert!(error.to_string().contains("outside"));
    Time::ZERO.ensure_between_zero_and(Time::ZERO).unwrap();
    value.ensure_between_zero_and(value).unwrap();
    assert!((-value).ensure_between_zero_and(value).is_err());
    assert!(Time::ZERO.ensure_between_zero_and(-value).is_err());
    assert!((f64::NAN * second).ensure_within(..).is_err());
    assert!(value.ensure_between_zero_and(f64::NAN * second).is_err());
}

fn simulate(dt: Time) -> (MolarConcentration, MolarConcentration, MolarConcentration) {
    let k: SecondOrderRateConstant = "0.1L/(mol*s)".parse().unwrap();
    let mut a = 0.1 * mole / liter;
    let mut b = 0.2 * mole / liter;
    let mut product = MolarConcentration::ZERO;

    for dt in (Time::ZERO..=100.0 * second).steps(dt) {
        let consumed = k * a * b * dt;
        consumed.ensure_between_zero_and(a).unwrap();
        consumed.ensure_between_zero_and(b).unwrap();
        a -= consumed;
        b -= consumed;
        product += consumed;
    }
    (a, b, product)
}

#[test]
fn reaction_conserves_reactants_and_converges_to_analytic_solution() {
    let (a, b, product) = simulate(0.1 * second);
    close((a + product).in_unit(mole / liter), 0.1);
    close((b + product).in_unit(mole / liter), 0.2);
    let ratio = 0.5 * (-0.1_f64 * 0.1 * 100.0).exp();
    let exact_a = 0.1 * ratio / (1.0 - ratio);
    let coarse_error = (a.in_unit(mole / liter) - exact_a).abs();
    assert!(coarse_error < 0.0001);
    let (fine_a, _, _) = simulate(0.01 * second);
    let fine_error = (fine_a.in_unit(mole / liter) - exact_a).abs();
    assert!(fine_error < coarse_error / 5.0);
}
