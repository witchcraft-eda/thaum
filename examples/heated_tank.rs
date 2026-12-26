//! Example demonstrating `heated_tank`.

use std::error::Error;
use thaum::f64::*;

fn main() -> Result<(), Box<dyn Error>> {
    let ambient: Temperature = "20degC".parse()?;
    let capacity: HeatCapacity = "4200J/K".parse()?;
    let conductance: ThermalConductance = "5W/K".parse()?;
    let heater_power = 100.0 * watt;

    let mut temperature: Temperature = "80degC".parse()?;

    for dt in (0.0 * second..=1.0 * hour).steps(1.0 * second) {
        let heat_loss = conductance * (temperature - ambient);

        temperature += (heater_power - heat_loss) * dt / capacity;
    }

    println!(
        "Final temperature = {:.2} degC",
        temperature.in_unit(celsius),
    );

    Ok(())
}
