//! Integration tests for arithmetic.

macro_rules! arithmetic_suite {
    ($module:ident, $precision:ident, $scalar:ty) => {
        mod $module {
            use thaum::Coordinate;
            use thaum::$precision::*;
            #[cfg(feature = "model")]
            use thaum::{QuantitySpace, linear_map};

            fn close<Q: Coordinate<Scalar = $scalar>>(actual: Q, expected: Q) {
                let actual = actual.into_si();
                let expected = expected.into_si();
                assert!(
                    (actual - expected).abs()
                        <= 32.0 * <$scalar>::EPSILON * expected.abs().max(1.0),
                    "{actual} != {expected}"
                );
            }

            #[test]
            fn mechanics_supports_momentum_work_power_and_alternate_unit_forms() {
                let mass = 2.0 * kilogram;
                let velocity = 3.0 * meter / second;
                let momentum: Momentum = mass * velocity;
                close(momentum, "6kg*m/s".parse().unwrap());
                close(momentum / mass, velocity);
                close(momentum / velocity, mass);
                let kinetic: Energy = 0.5 * mass * velocity * velocity;
                close(kinetic, 9.0 * joule);
                close(kinetic / velocity, 0.5 * momentum);
                let force = 12.0 * newton;
                let power: Power = force * velocity;
                close(power, 36.0 * watt);
                close(power / force, velocity);
                close(power / velocity, force);
                close(1.0 * kilogram * meter / second / second, 1.0 * newton);
                close(momentum * (2.0 * second), 12.0 * kilogram * meter);
                close(kinetic / (3.0 * meter), 3.0 * newton);
                close(kinetic / (3.0 * newton), 3.0 * meter);
                close(mass * (2.0 * meter * meter), 4.0 * kilogram * meter * meter);
                let stiffness = 20.0 * newton / meter;
                let displacement = 0.1 * meter;
                close(0.5 * stiffness * (displacement * displacement), 0.1 * joule);
                close(stiffness * (2.0 * second), 40.0 * newton * second / meter);
                close(
                    (0.4 * newton * second / meter) * (2.0 * second),
                    0.8 * kilogram,
                );
                close(stiffness * (2.0 * second * second), 40.0 * kilogram);
                close((0.2 / second) * mass, 0.4 * kilogram / second);
                close((0.4 * newton * second / meter) / mass, 0.2 / second);
                close((10.0 / (second * second)) * mass, stiffness);
                let density = 2.0 * kilogram / cubic_meter;
                let surface: SurfaceMassDensity = density * (3.0 * meter);
                close(surface, 6.0 * kilogram_per_square_meter);
                close(surface * (4.0 * meter), 24.0 * kilogram / meter);
                let pressure = 2.0 * kilopascal;
                let volume = 3.0 * liter;
                let work: Energy = pressure * volume;
                close(work, 6.0 * joule);
                close(work / pressure, volume);
                let energy_density: EnergyDensity = work / volume;
                close(energy_density, 2000.0 * joule_per_cubic_meter);
            }

            #[test]
            fn rate_coefficients_roots_and_wavelengths_keep_types() {
                let rate = 0.5 / second;
                close(rate * (6.0 * meter), 3.0 * meter / second);
                close(rate * (3.0 * meter / second), 1.5 * meter / second / second);
                let rate_squared = rate * rate;
                close(rate_squared * (4.0 * second), 1.0 / second);
                close(rate_squared.sqrt(), rate);
                close((4.0 * second * second) * rate, 2.0 * second);
                close(
                    (0.25 * radian / second / second) * (4.0 * second * second),
                    1.0 * radian,
                );
                close(
                    (2.0 * meter / second / second) * (4.0 * meter),
                    8.0 * (meter / second) * (meter / second),
                );
                close((9.0 * square_meter).sqrt(), 3.0 * meter);
                close((9.0 * second * second).sqrt(), 3.0 * second);
                close((4.0 * steradian).sqrt(), 2.0 * radian);
                close(
                    (9.0 * (meter / second) * (meter / second)).sqrt(),
                    3.0 * meter / second,
                );
                assert!((-1.0 * square_meter).sqrt().is_nan());
                let wave_number = 2.0 / meter;
                close(wave_number * (3.0 * cubic_meter), 6.0 * square_meter);
                close(wave_number * (4.0 * square_meter), 8.0 * meter);
                close(wave_number * (6.0 * meter / second), 12.0 * hertz);
                #[cfg(feature = "model")]
                {
                    #[derive(QuantitySpace)]
                    #[quantity_space(rate = Rate)]
                    struct Position {
                        x: Length,
                    }

                    let dynamics = linear_map!(|s: Position| Rate { x: rate * s.x });
                    close(
                        (dynamics * Position { x: 6.0 * meter }).x,
                        3.0 * meter / second,
                    );
                }
            }

            #[test]
            fn circuits_keep_energy_power_and_time_constants_typed() {
                let voltage = 12.0 * volt;
                let current = 2.0 * ampere;
                let capacitance = 2.0 * millifarad;
                let inductance = 10.0 * millihenry;
                let resistance = 6.0 * ohm;
                let capacitor_energy: Energy = 0.5 * capacitance * voltage * voltage;
                let inductor_energy: Energy = 0.5 * inductance * current * current;
                close(capacitor_energy, 0.144 * joule);
                close(inductor_energy, 0.02 * joule);
                close(voltage * current, 24.0 * watt);
                close((24.0 * watt) / voltage, current);
                close((24.0 * watt) / current, voltage);
                close(capacitor_energy / voltage, 0.012 * coulomb);
                close(inductor_energy / current, 0.01 * weber);
                let rc: Time = resistance * capacitance;
                close(rc, 12.0 * millisecond);
                let conductance = 1.0 / resistance;
                close(conductance * inductance, inductance / resistance);
                close(resistance * rc, 0.072 * henry);
                close(conductance * rc, capacitance);
                close((1.0 / capacitance) * rc, resistance);
                let rate = 100.0 / second;
                close(rate * (0.02 * coulomb), current);
                close(rate * (0.12 * weber), voltage);
                close(rate * capacitance, 0.2 * siemens);
                close(rate * resistance, 600.0 / farad);
            }

            #[test]
            #[cfg(feature = "linear")]
            fn electromagnetic_fields_support_energy_flux_and_lorentz_force() {
                let electric = 3.0 * volt_per_meter;
                close(electric * (2.0 * coulomb), 6.0 * newton);
                let displacement = (2.0 * farad_per_meter) * electric;
                close(displacement, 6.0 * coulomb_per_square_meter);
                let field = 5.0 * ampere_per_meter;
                let induction = (4.0 * henry_per_meter) * field;
                close(induction, 20.0 * tesla);
                close(0.5 * electric * displacement, 9.0 * joule_per_cubic_meter);
                close(0.5 * field * induction, 50.0 * joule_per_cubic_meter);
                close(induction * (2.0 * meter / second), 40.0 * volt_per_meter);
                let e = [1.0, 0.0, 0.0] * electric;
                let d = [1.0, 0.0, 0.0] * displacement;
                close(0.5 * e.dot(d), 9.0 * joule_per_cubic_meter);
                let b = [0.0, 0.0, 1.0] * induction;
                let h = [0.0, 0.0, 1.0] * field;
                close(0.5 * h.dot(b), 50.0 * joule_per_cubic_meter);
                close(b.dot([0.0, 0.0, 2.0] * square_meter), 40.0 * weber);
                close(e.dot([2.0, 0.0, 0.0] * meter), 6.0 * volt);
                let velocity = [2.0, 0.0, 0.0] * meter / second;
                let motional = velocity.cross(b);
                close(motional[1], -40.0 * volt_per_meter);
                assert_eq!(b.cross(velocity), -motional);
                let force = (2.0 * coulomb) * motional;
                close(force[1], -80.0 * newton);
            }

            #[test]
            #[cfg(feature = "linear")]
            fn rotational_and_vector_products_preserve_geometric_meaning() {
                let torque: Torque = ((2.0 * newton) * (3.0 * meter)).into();
                close(torque / (3.0 * meter), 2.0 * newton);
                close(torque / (2.0 * newton), 3.0 * meter);
                let angle = 2.0 * radian;
                let energy: Energy = torque * angle;
                close(energy, 12.0 * joule);
                close(energy / torque, angle);
                close(energy / angle, torque);
                let omega = 2.0 * radian / second;
                close(torque * omega, 12.0 * watt);
                close((12.0 * watt) / torque, omega);
                let angular_momentum: AngularMomentum = torque * (3.0 * second);
                close(angular_momentum, "18kg*m^2/s".parse().unwrap());
                close(angular_momentum / (3.0 * second), torque);
                let lever = [2.0, 0.0, 0.0] * meter;
                let momentum = (3.0 * kilogram) * ([0.0, 4.0, 0.0] * meter / second);
                close(lever.cross(momentum)[2], "24kg*m^2/s".parse().unwrap());
                assert_eq!(momentum.cross(lever), -lever.cross(momentum));
                let velocity = [0.0, 4.0, 0.0] * meter / second;
                close(0.5 * velocity.dot(momentum), 24.0 * joule);
                let force = [0.0, 2.0, 0.0] * newton;
                close(force.dot(velocity), 8.0 * watt);
                assert_eq!(velocity.dot(force), force.dot(velocity));
                let torques = [0.0, 0.0, 1.0] * torque;
                close(torques.dot([0.0, 0.0, 1.0] * omega), 12.0 * watt);
            }

            #[test]
            fn thermal_chemical_and_light_formulas_keep_named_results() {
                let conductance = 5.0 * watt / delta_kelvin;
                let capacity = 100.0 * joule / delta_kelvin;
                let duration: Time = capacity / conductance;
                close(duration, 20.0 * second);
                close(conductance * duration, capacity);
                close((1.0 / duration) * capacity, conductance);
                close((0.5 / second) * (10.0 * joule), 5.0 * watt);
                let amount_rate: CatalyticActivity = (0.5 / second) * (2.0 * mole);
                close(amount_rate, 1.0 * katal);
                let concentration_rate: MolarConcentrationRate = "0.2mol/(L*s)".parse().unwrap();
                let activity = concentration_rate * (3.0 * liter);
                close(activity, 0.6 * katal);
                close(activity / concentration_rate, 3.0 * liter);
                let activity_density: CatalyticActivityConcentration = activity / (3.0 * liter);
                close(activity_density, 200.0 * katal_per_cubic_meter);
                let energy_density = (2.0 * kilojoule / mole) * (3.0 * mole / liter);
                close(energy_density, 6e6 * joule_per_cubic_meter);
                close((0.5 / second) * (2.0 * gray), 1.0 * gray_per_second);
                let solid_angle = 2.0 * steradian;
                let area = 3.0 * square_meter;
                let luminance = 10.0 * candela_per_square_meter;
                close(luminance * solid_angle, 20.0 * lux);
                close(luminance * solid_angle * area, 60.0 * lumen);
                close(luminance * area * solid_angle, 60.0 * lumen);
                let radiance = 4.0 * watt_per_square_meter_steradian;
                close(radiance * solid_angle, 8.0 * watt_per_square_meter);
                close(radiance * solid_angle * area, 24.0 * watt);
                close(radiance * area * solid_angle, 24.0 * watt);
            }

            #[test]
            fn reciprocals_and_unit_cancellation_work_in_both_orders() {
                let conductance = 1.0 / (2.0 * ohm);
                close(conductance, 0.5 * siemens);
                close(1.0 / conductance, 2.0 * ohm);
                assert_eq!(conductance * (2.0 * ohm), 1.0);
                assert_eq!((2.0 * ohm) * conductance, 1.0);
                assert_eq!(ohm * siemens, 1.0);
                assert_eq!(siemens * ohm, 1.0);
                assert_eq!((2.0 * ohm) * siemens, 2.0);
                assert_eq!(ohm * (0.5 * siemens), 0.5);
                assert_eq!(hertz * second, 1.0);
                assert_eq!(second * hertz, 1.0);
                close(1.0 / (0.25 * hertz), 4.0 * second);
                let inverse_capacity = 1.0 / (2.0 * farad);
                close(1.0 / inverse_capacity, 2.0 * farad);
                assert_eq!(inverse_capacity * (2.0 * farad), 1.0);
                let inverse_time_squared = 1.0 / (4.0 * second * second);
                close(1.0 / inverse_time_squared, 4.0 * second * second);
                assert_eq!(inverse_time_squared * (4.0 * second * second), 1.0);
                let concentration = 2.0 * mole / liter;
                let inverse = 1.0 / concentration;
                close(inverse, 0.5 * liter / mole);
                close(1.0 / inverse, concentration);
                assert_eq!(inverse * concentration, 1.0);
                let density = 2.0 * kilogram / cubic_meter;
                let specific_volume = 1.0 / density;
                close(specific_volume, 0.5 * cubic_meter_per_kilogram);
                close(1.0 / specific_volume, density);
                assert_eq!(density * specific_volume, 1.0);
                close(1.0 / (2.0 / meter), 0.5 * meter);
                assert_eq!((2.0 / meter) * (0.5 * meter), 1.0);
                assert_eq!(meter / centimeter, 100.0);
                assert_eq!(meter / (2.0 * centimeter), 50.0);
                assert_eq!(meter / meter, 1.0);
                assert_eq!((3.0 * becquerel) * (2.0 * second), 6.0);
                close(1.0 / (2.0 * becquerel), 0.5 * second);
            }

            #[test]
            fn parsed_ratios_scale_quantities_shapes_and_kelvin_points() {
                let fraction: Ratio = "0.5 1".parse().unwrap();
                close(fraction * (4.0 * meter), 2.0 * meter);
                close((4.0 * meter) * fraction, 2.0 * meter);
                close((4.0 * meter) / fraction, 8.0 * meter);
                close(4.0 * (one * meter), 4.0 * meter);
                close(4.0 * (meter / one), 4.0 * meter);
                close(fraction * meter, 0.5 * meter);
                close(meter / fraction, 2.0 * meter);
                close(fraction * fraction, 0.25 * one);
                close(1.0 / fraction, 2.0 * one);
                assert_eq!(fraction / fraction, 1.0);
                let mut length = 4.0 * meter;
                length *= fraction;
                length /= fraction;
                close(length, 4.0 * meter);
                #[cfg(feature = "linear")]
                {
                    let mut vector = [2.0, 4.0] * meter;
                    assert_eq!(fraction * vector, vector * fraction);
                    vector *= fraction;
                    vector /= fraction;
                    assert_eq!(vector, [2.0, 4.0] * meter);
                    let mut matrix = [[2.0, 4.0]] * meter;
                    assert_eq!(fraction * matrix, matrix * fraction);
                    matrix *= fraction;
                    matrix /= fraction;
                    assert_eq!(matrix, [[2.0, 4.0]] * meter);
                }
                let point = celsius.at(20.0);
                assert_eq!(point * fraction, point * 0.5);
                assert_eq!(fraction * point, point * 0.5);
                assert_eq!(point / fraction, point * 2.0);
                let mut scaled = point;
                scaled *= fraction;
                scaled /= fraction;
                assert_eq!(scaled, point);
                let dose: EquivalentDose = (4.0 * sievert) * fraction;
                close(dose, 2.0 * sievert);
            }

            #[test]
            fn new_products_work_with_prefixed_units_and_typed_matrix_solves() {
                let energy: Energy = 2.0 * (millivolt * millicoulomb);
                close(energy, 2.0 * microjoule);
                close((2.0 * millivolt) * millicoulomb, energy);
                close(millivolt * (2.0 * millicoulomb), energy);
                close(energy / millivolt, 2.0 * millicoulomb);
                close(microjoule / (2.0 * millivolt), 0.5 * millicoulomb);
                close(1.0 * (microwatt / milliampere), 1.0 * millivolt);
                assert_eq!(quectometer / quectometer, 1.0);
                #[cfg(feature = "linear")]
                {
                    let masses = Matrix2::diagonal([2.0, 4.0]) * kilogram;
                    let velocities = [3.0, 2.0] * meter / second;
                    let momenta: Vector2<Momentum> = masses * velocities;
                    close(momenta[0], "6kg*m/s".parse().unwrap());
                    close(momenta[1], "8kg*m/s".parse().unwrap());
                    let restored: Vector2<Velocity> = masses.solve(momenta).unwrap();
                    close(restored[0], velocities[0]);
                    close(restored[1], velocities[1]);
                }
            }

            #[test]
            #[cfg(feature = "model")]
            fn additional_time_derivatives_integrate_to_their_state_kinds() {
                #[derive(Clone, Copy, QuantitySpace)]
                #[quantity_space(rate = Rates)]
                struct State {
                    momentum: Momentum,
                    angular_momentum: AngularMomentum,
                    flux: MagneticFlux,
                    dose: AbsorbedDose,
                }

                let delta = Rates {
                    momentum: 2.0 * newton,
                    angular_momentum: 3.0 * newton_meter,
                    flux: 4.0 * volt,
                    dose: 5.0 * gray_per_second,
                } * (2.0 * second);
                close(delta.momentum, "4kg*m/s".parse().unwrap());
                close(delta.angular_momentum, "6kg*m^2/s".parse().unwrap());
                close(delta.flux, 8.0 * weber);
                close(delta.dose, 10.0 * gray);
            }
        }
    };
}

arithmetic_suite!(double, f64, f64);
arithmetic_suite!(single, f32, f32);
