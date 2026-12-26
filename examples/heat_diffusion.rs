//! Example demonstrating `heat_diffusion`.

use std::error::Error;
use thaum::assert_contains;
use thaum::f64::*;

fn main() -> Result<(), Box<dyn Error>> {
    let diffusivity: ThermalDiffusivity = "1e-5m^2/s".parse()?;
    let spacing = 1.0 * centimeter;

    let ambient: Temperature = "20degC".parse()?;
    let mut temperatures = vec![ambient; 101];

    temperatures[50] = "80degC".parse()?;

    for dt in (0.0 * second..=1000.0 * second).steps(1.0 * second) {
        let diffusion_number = diffusivity * dt / (spacing * spacing);

        assert_contains!(0.0..=0.5, diffusion_number);

        let p = temperatures.clone();

        for i in 1..temperatures.len() - 1 {
            let neighbor_difference = (p[i - 1] - p[i]) + (p[i + 1] - p[i]);

            temperatures[i] = p[i] + neighbor_difference * diffusion_number;
        }
    }

    let excess: TemperatureDifference = temperatures.iter().map(|&t| t - ambient).sum();
    let mean = ambient + excess / temperatures.len() as f64;

    println!(
        "Final midpoint temperature = {:.3} degC, mean = {:.3} degC",
        temperatures[50].in_unit(celsius),
        mean.in_unit(celsius),
    );

    Ok(())
}
