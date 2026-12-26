//! Example demonstrating `chemical_reaction`.

use std::error::Error;
use thaum::accumulation::Accumulator;
use thaum::f64::*;
use thaum::family::f64::Perturbations;
use thaum::{QuantityFamily, assert_close, quantity_space};
use thaum_autodiff::linearize;

quantity_space! {
    struct Reactants {
        a: MolarConcentration,
        b: MolarConcentration,
    }
}

quantity_space! {
    struct Reaction {
        rate_constant: SecondOrderRateConstant,
    }
}

impl<Q: QuantityFamily> Reaction<Q> {
    fn evaluate(&self, state: Reactants<Q>) -> Q::MolarConcentrationRate {
        self.rate_constant * state.a * state.b
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let reaction = Reaction {
        rate_constant: "0.1L/(mol*s)".parse()?,
    };

    let initial_a: MolarConcentration = "0.1mol/L".parse()?;
    let initial_b: MolarConcentration = "0.2mol/L".parse()?;

    let mut state: Reactants = Reactants {
        a: initial_a,
        b: initial_b,
    };
    let mut product = Accumulator::<MolarConcentration>::new();

    for dt in (0.0 * second..=100.0 * second).steps(0.1 * second) {
        let consumed = reaction.evaluate(state) * dt;

        consumed.ensure_between_zero_and(state.a)?;
        consumed.ensure_between_zero_and(state.b)?;

        state.a -= consumed;
        state.b -= consumed;
        product.add(consumed);
    }

    let product = product.total();

    let tolerance = Tolerance::from_absolute(1e-12 * mole / liter)?;

    assert_close!(state.a + product, initial_a, tolerance);
    assert_close!(state.b + product, initial_b, tolerance);

    let model = Perturbations::constant(reaction);
    let local = linearize(|s| model.evaluate(s), state)?;

    let rate_change = local.jacobian
        * Reactants {
            a: 1.0 * millimole / liter,
            b: MolarConcentration::ZERO,
        };

    println!(
        "Final concentrations: A = {:.5}, B = {:.5}, C = {:.5} mol/L; rate change for +1 mmol/L A = {:.6} mol/(L*s)",
        state.a.in_unit(mole / liter),
        state.b.in_unit(mole / liter),
        product.in_unit(mole / liter),
        rate_change.in_unit(mole / liter / second),
    );

    Ok(())
}
