//! Example demonstrating `wind_tunnel`.

use std::error::Error;
use thaum::f64::*;
use thaum::{QuantitySpace, assert_close};
use thaum_autodiff::finite_difference;

#[derive(Clone, Copy, QuantitySpace)]
struct Airflow {
    speed: Velocity,
    incidence: Angle,
}

#[derive(Clone, Copy, Debug, QuantitySpace)]
struct Loads {
    lift: Force,
    drag: Force,
}

fn wing_loads(flow: Airflow) -> Loads {
    let density = 1.225 * kilogram / (meter * meter * meter);
    let area = 0.8 * meter * meter;
    let force_scale = 0.5 * (density * area) * (flow.speed * flow.speed);
    let sin = flow.incidence.sin();

    Loads {
        lift: force_scale * (2.0 * flow.incidence).sin(),
        drag: force_scale * (0.02 + sin * sin),
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let flow = Airflow {
        speed: 30.0 * meter / second,
        incidence: 5.0 * degree,
    };

    let local = finite_difference(
        wing_loads,
        flow,
        Airflow {
            speed: 0.01 * meter / second,
            incidence: 0.01 * degree,
        },
    )?;

    let gust = Airflow {
        speed: 0.1 * meter / second,
        incidence: 0.05 * degree,
    };

    let predicted = local.jacobian * gust;
    let actual = wing_loads(flow + gust) - local.value;
    let tolerance = SpaceTolerance::new(
        Loads {
            lift: 0.01 * newton,
            drag: 0.01 * newton,
        },
        0.01,
    )?;

    assert_close!(predicted, actual, tolerance);

    println!(
        "Lift = {:.3} N, drag = {:.3} N; predicted gust changes = [{:.3}, {:.3}] N",
        local.value.lift.in_unit(newton),
        local.value.drag.in_unit(newton),
        predicted.lift.in_unit(newton),
        predicted.drag.in_unit(newton),
    );

    Ok(())
}
