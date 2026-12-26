//! Integration tests for thermal.

use thaum::f64::*;

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
}

#[test]
fn temperature_points_and_differences_use_separate_arithmetic() {
    let hot: Temperature = "80degC".parse().unwrap();
    let ambient: Temperature = "293.15K".parse().unwrap();
    assert_eq!(ambient, celsius.at(20.0));
    assert_eq!(ambient, kelvin.at(293.15));
    close(hot.in_unit(kelvin), 353.15);
    close(ambient.in_unit(celsius), 20.0);
    close(Temperature::ABSOLUTE_ZERO.in_unit(celsius), -273.15);
    let difference = hot - ambient;
    close(difference.in_unit(delta_kelvin), 60.0);
    close(difference.in_unit(delta_celsius), 60.0);
    assert_eq!(ambient + difference, hot);
    assert_eq!(difference + ambient, hot);
    assert_eq!(hot - difference, ambient);
    let mut point = ambient;
    point += difference;
    point -= 10.0 * delta_kelvin;
    close(point.in_unit(celsius), 70.0);
    point.ensure_within(ambient..=hot).unwrap();
    assert!(hot.ensure_within(..point).is_err());
}

#[test]
fn thermal_parsing_preserves_point_and_difference_meanings() {
    for unit in ["degC", "°C", "celsius"] {
        close(
            format!("-40{unit}")
                .parse::<Temperature>()
                .unwrap()
                .in_unit(celsius),
            -40.0,
        );
    }

    for unit in ["K", "delta_K", "delta_degC", "ΔK", "ΔdegC"] {
        close(
            format!("-5{unit}")
                .parse::<TemperatureDifference>()
                .unwrap()
                .in_unit(delta_kelvin),
            -5.0,
        );
    }

    for text in [
        "20",
        "20delta_K",
        "20degC/s",
        "20K*s/s",
        "NaN degC",
        "1e999K",
    ] {
        assert!(text.parse::<Temperature>().is_err(), "accepted {text}");
    }
    assert!("5degC".parse::<TemperatureDifference>().is_err());
    assert!("5J/degC".parse::<HeatCapacity>().is_err());
    close(
        "1kJ/K"
            .parse::<HeatCapacity>()
            .unwrap()
            .in_unit(joule / delta_kelvin),
        1000.0,
    );
    close(
        "5W/delta_degC"
            .parse::<ThermalConductance>()
            .unwrap()
            .in_unit(watt / delta_kelvin),
        5.0,
    );
    close(
        "1kg*m^2/(s^2*K)"
            .parse::<HeatCapacity>()
            .unwrap()
            .in_unit(joule / delta_kelvin),
        1.0,
    );
    close(
        "0.1cm^2/s"
            .parse::<ThermalDiffusivity>()
            .unwrap()
            .in_unit(meter * meter / second),
        1e-5,
    );
    let temperature = celsius.at(37.25);
    assert_eq!(
        temperature.to_string().parse::<Temperature>().unwrap(),
        temperature
    );
    let difference = -5.0 * delta_celsius;
    assert_eq!(
        difference
            .to_string()
            .parse::<TemperatureDifference>()
            .unwrap(),
        difference
    );
}

fn tank(power: Power, width: Time) -> Temperature {
    let ambient = celsius.at(20.0);
    let capacity = 4200.0 * joule / delta_kelvin;
    let conductance = 5.0 * watt / delta_kelvin;
    let mut temperature = celsius.at(80.0);

    for dt in (Time::ZERO..=3600.0 * second).steps(width) {
        let heat_loss = conductance * (temperature - ambient);
        temperature += (power - heat_loss) * dt / capacity;
    }
    temperature
}

#[test]
fn tank_cools_toward_ambient_with_heater_disabled() {
    let cooled = tank(Power::ZERO, second * 1.0);
    cooled
        .ensure_within(celsius.at(20.0)..celsius.at(80.0))
        .unwrap();
    let exact = 20.0 + 60.0 * (-3600.0_f64 * 5.0 / 4200.0).exp();
    assert!((cooled.in_unit(celsius) - exact).abs() < 0.003);
}

#[test]
fn heated_tank_converges_to_the_exponential_solution() {
    let power = 100.0 * watt;
    let equilibrium = celsius.at(20.0) + power / (5.0 * watt / delta_kelvin);
    close(equilibrium.in_unit(celsius), 40.0);
    let exact = 40.0 + 40.0 * (-3600.0_f64 * 5.0 / 4200.0).exp();
    let coarse = tank(power, second * 1.0);
    let fine = tank(power, second * 0.1);
    let coarse_error = (coarse.in_unit(celsius) - exact).abs();
    let fine_error = (fine.in_unit(celsius) - exact).abs();
    assert!(coarse_error < 0.002);
    assert!(fine_error < coarse_error / 5.0);
}

fn diffuse(mut temperatures: Vec<Temperature>, duration: Time) -> Vec<Temperature> {
    let diffusivity: ThermalDiffusivity = "1e-5m^2/s".parse().unwrap();
    let spacing = 1.0 * centimeter;

    for dt in (Time::ZERO..=duration).steps(1.0 * second) {
        let diffusion_number = diffusivity * dt / (spacing * spacing);
        assert!((0.0..=0.5).contains(&diffusion_number));
        let previous = temperatures.clone();

        for i in 1..temperatures.len() - 1 {
            let neighbor_difference =
                (previous[i - 1] - previous[i]) + (previous[i + 1] - previous[i]);
            temperatures[i] = previous[i] + neighbor_difference * diffusion_number;
        }
    }
    temperatures
}

#[test]
fn uniform_temperature_field_stays_uniform() {
    let initial = vec![celsius.at(20.0); 101];
    assert_eq!(diffuse(initial.clone(), 1000.0 * second), initial);
}

#[test]
fn diffusion_spreads_heat_symmetrically_with_fixed_boundaries() {
    let ambient = celsius.at(20.0);
    let hot = celsius.at(80.0);
    let mut initial = vec![ambient; 101];
    initial[50] = hot;
    let first_step = diffuse(initial.clone(), 1.0 * second);
    close(first_step[50].in_unit(celsius), 68.0);
    close(first_step[49].in_unit(celsius), 26.0);
    // Before heat reaches the boundaries, the discrete update conserves heat.
    let excess: f64 = first_step
        .iter()
        .map(|&t| (t - ambient).in_unit(delta_kelvin))
        .sum();
    close(excess, 60.0);
    let final_field = diffuse(initial, 1000.0 * second);
    assert_eq!(final_field[0], ambient);
    assert_eq!(final_field[100], ambient);

    for (left, right) in final_field.iter().zip(final_field.iter().rev()) {
        left.ensure_within(ambient..=hot).unwrap();
        close((*left - *right).in_unit(delta_kelvin), 0.0);
    }
    assert!(final_field[50] < hot);
    assert!(final_field[49] > ambient);
}

#[test]
fn f32_supports_both_thermal_update_forms() {
    use thaum::f32::*;
    let ambient: Temperature = "20degC".parse().unwrap();
    let mut hot: Temperature = "80degC".parse().unwrap();
    let conductance: ThermalConductance = "5W/K".parse().unwrap();
    let capacity: HeatCapacity = "4200J/K".parse().unwrap();
    hot += (100.0 * watt - conductance * (hot - ambient)) * (1.0 * second) / capacity;
    assert!((hot.in_unit(celsius) - (80.0 - 200.0 / 4200.0)).abs() < 3e-5);
    let diffusivity: ThermalDiffusivity = "1e-5m^2/s".parse().unwrap();
    let spacing = 1.0 * centimeter;
    let diffusion_number = diffusivity * (1.0 * second) / (spacing * spacing);
    let next = ambient + (hot - ambient) * diffusion_number;
    assert!((diffusion_number - 0.1).abs() < 1e-7);
    assert!(next > ambient && next < hot);
}

#[test]
fn temperature_points_reject_scaled_underflow_but_allow_actual_zero() {
    for text in ["1e-300 qK", "-1e-300 qK", "1e-300 qdegC"] {
        assert!(text.parse::<Temperature>().is_err(), "accepted {text}");
        assert!(
            text.parse::<thaum::f32::Temperature>().is_err(),
            "accepted {text}"
        );
    }

    for text in ["0qK", "-273.15degC"] {
        assert_eq!(
            text.parse::<Temperature>().unwrap(),
            Temperature::ABSOLUTE_ZERO
        );
    }
    assert_eq!(
        "1e-300 K".parse::<Temperature>().unwrap(),
        kelvin.at(1e-300)
    );
    assert!("1e-30 qK".parse::<thaum::f32::Temperature>().is_err());
}
