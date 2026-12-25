//! Downstream compilation coverage with a renamed dependency.
#[cfg(test)]
mod tests {
    use measure::f32::*;
    use measure::{QuantitySpace, linear_map};

    #[derive(Clone, Copy, QuantitySpace)]
    #[quantity_space(crate = measure, rate = Rate)]
    struct State {
        phase: Angle,
    }

    #[test]
    fn renamed_dependency_supports_derive_rates_and_both_map_forms() {
        let state = State {
            phase: 2.0 * radian,
        };

        let equations = linear_map!(|s: State| Rate {
            phase: s.phase / (2.0 * second)
        });
        let named = linear_map! { State => Rate { phase: { phase: 0.5 / second } } };
        assert_eq!((equations * state).phase, (named * state).phase);
        assert_eq!(
            (state + (equations * state) * (2.0 * second)).phase,
            4.0 * radian
        );
    }

    #[test]
    fn renamed_dependency_supports_affine_records_and_rate_names() {
        use measure::{Coordinate, StateSpace};

        #[derive(Clone, Copy, StateSpace)]
        #[state_space(crate = measure, increment = Change, rate = Heating)]
        struct Sensor {
            temperature: Temperature,
            offset: Length,
        }

        let start = Sensor {
            temperature: Temperature::from_kelvin(280.),
            offset: 1. * meter,
        };
        let rates = Heating {
            temperature: TemperatureRate::from_si(2.),
            offset: 0.5 * meter / second,
        };
        let by: Change = rates * (2. * second);
        let end = start.retract(by).unwrap();

        assert_eq!(end.temperature.as_kelvin(), 284.);
        assert_eq!(end.offset, 2. * meter);
    }

    #[test]
    fn renamed_dependency_supports_custom_catalog_units() {
        let definition =
            UnitDefinition::exact_ratio("fpitch", "fixture pitch", 1, 50, meter).unwrap();
        let fixture_pitch = definition.unit().erase();
        let catalog = Catalog::si().with(definition).unwrap();
        let distance: Length = catalog.parse("3fpitch").unwrap();
        assert_eq!(distance, 3.0 * fixture_pitch);
        measure::assert_contains!((2.0..=4.0) * fixture_pitch, distance);
        assert_eq!(([1.0, 2.0, 3.0] * fixture_pitch)[2], distance);
    }

    #[test]
    fn renamed_dependency_supports_close_assertions() {
        let tolerance = Tolerance::new(1.0 * millimeter, 0.0).unwrap();
        measure::assert_close!(1.0 * meter, 100.05 * centimeter, tolerance);
    }

    #[test]
    fn runtime_numerics_and_borrowed_assertions_support_a_renamed_dependency() {
        use arrays::f32::{DynamicVector, DynamicVectorConstructor, QuantityVectorViewExt};

        let lengths = DynamicVector::from_vec(vec![3.0 * meter, 4.0 * meter]);
        let factors = DynamicVector::from_vec(vec![1.0, 2.0]);
        assert_eq!(
            lengths.view().dot_accurate(factors.view()).unwrap(),
            11.0 * meter
        );
        assert_eq!(
            lengths
                .view()
                .dot_with::<measure::accumulation::Neumaier, _>(factors.view())
                .unwrap(),
            11.0 * meter
        );
        let lifted = lengths.view().lift::<measure::family::f32::Values>();
        let tolerance = Tolerance::from_absolute(1.0 * millimeter).unwrap();
        measure::assert_close!(&lengths, &lifted, tolerance);
    }
}

#[cfg(test)]
mod differentiation {
    use autodiff::linearize;
    use measure::f32::*;
    use measure::family::f32::Values;
    use measure::{QuantityFamily, linear_map, quantity_space};

    quantity_space! {
        pub struct State => Rates { pub x: Length }
    }

    quantity_space! {
        struct Dimensionless => DimensionlessRate { x: Number }
    }

    fn correction<Q: QuantityFamily>(state: Dimensionless<Q>) -> Dimensionless<Q> {
        Dimensionless {
            x: 1.0 + state.x * state.x,
        }
    }

    #[test]
    fn renamed_dependency_supports_number_fields_and_coefficients() {
        let state: Dimensionless<Values> = Dimensionless { x: 1.5.into() };
        let local = linearize(correction, state).unwrap();
        assert_eq!(local.value.x.into_inner(), 3.25_f32);
        assert_eq!((local.jacobian * Dimensionless { x: 1.0.into() }).x, 3.0);
    }

    fn doubled<Q: QuantityFamily>(state: State<Q>) -> State<Q> {
        State {
            x: state.x * Q::constant(2.0_f32),
        }
    }

    #[test]
    fn map_selectors_resolve_default_and_explicit_quantity_families() {
        let default_named = linear_map! {
            State => Rates { x: { x: 2.0 / measure::f32::second } }
        };
        let default_equations = linear_map!(|s: State| Rates {
            x: s.x / (0.5 * measure::f32::second)
        });
        let state: State = State {
            x: 3.0 * measure::f32::meter,
        };

        assert_eq!(
            (default_named * state).x,
            6.0 * measure::f32::meter / measure::f32::second,
        );
        assert_eq!((default_named * state).x, (default_equations * state).x);

        let single_named = linear_map! {
            State<Values> => Rates<Values> { x: { x: 2.0 / second } }
        };
        let single_equations = linear_map!(|s: State<Values>| Rates::<Values> {
            x: s.x / (0.5 * second)
        });
        let state: State<Values> = State { x: 3.0 * meter };

        assert_eq!((single_named * state).x, 6.0 * meter / second);
        assert_eq!((single_named * state).x, (single_equations * state).x);
    }

    #[test]
    fn renamed_dependency_supports_differentiation_and_map_selectors() {
        type Position = State<Values>;

        let state: State<Values> = State { x: 3.0 * meter };
        let local = linearize(doubled, state).unwrap();
        let velocity = local.jacobian.apply_rate(Rates {
            x: 1.0 * meter / second,
        });
        assert_eq!(velocity.x, 2.0 * meter / second);
        let manual = linear_map! { Position => Position { x: {x:2.0} } };
        assert_eq!((local.jacobian * state).x, (manual * state).x);
        assert_eq!((state + velocity * (0.5 * second)).x, 4.0 * meter);
    }
}
