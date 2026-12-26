//! Integration tests for jacobian and checks.

use core::cell::Cell;

use thaum::f64::*;
use thaum::{StateError, StateSpace, assert_close, state::Linear};
use thaum_autodiff::{
    DifferentiationError, Jet, LinearizationError, directional_derivative_dynamic,
    finite_difference, finite_difference_state, forward_difference, linearize_dynamic,
    linearize_jet, linearize_quantities_jet, linearize_state, optimal_step_central,
    optimal_step_forward, optimal_steps_central, quantity_space, state_space,
    try_linearize_dynamic,
};

#[test]
fn jet_single_pass_jacobian_for_quantities_and_spaces() {
    let state = [2.0 * volt, 3.0 * volt, 4.0 * volt];
    let r = 2.0 * ohm;
    let lin = linearize_quantities_jet(
        |v: [thaum::Quantity<thaum::kinds::Voltage, Jet<f64, 3>>; 3]| {
            let r_jet = thaum::Quantity::constant_jet(r);
            let i0 = (v[0] - v[1]) / r_jet;
            let i1 = (v[1] - v[2]) / r_jet;
            [i0, i1]
        },
        state,
    )
    .unwrap();

    assert_eq!(lin.evaluations, 1);
    assert_eq!(lin.value[0], -0.5 * ampere);
    assert_eq!(lin.value[1], -0.5 * ampere);
    let dv = thaum::Vector::from_array([4.0 * volt, 2.0 * volt, -2.0 * volt]);
    let di = lin.jacobian * dv;
    assert_close!(
        di[0],
        1.0 * ampere,
        Tolerance::from_absolute(1e-14 * ampere).unwrap()
    );
    assert_close!(
        di[1],
        2.0 * ampere,
        Tolerance::from_absolute(1e-14 * ampere).unwrap()
    );

    quantity_space! {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Input { x: Length, y: Length }
    }
    quantity_space! {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Output { area: Area, sum: Length }
    }
    let s: Input = Input {
        x: 3.0 * meter,
        y: 5.0 * meter,
    };
    let lin_space = linearize_jet::<Input, Output, 2>(|[x, y]| [x * y, x + y], s).unwrap();
    assert_eq!(lin_space.evaluations, 1);
    assert_eq!(lin_space.value.area, 15.0 * square_meter);
    assert_eq!(lin_space.value.sum, 8.0 * meter);
    let out_d = lin_space.jacobian
        * Input {
            x: 0.1 * meter,
            y: 0.2 * meter,
        };
    assert_close!(
        out_d.area,
        (5.0 * 0.1 + 3.0 * 0.2) * square_meter,
        Tolerance::from_absolute(1e-14 * square_meter).unwrap()
    );
    assert_close!(
        out_d.sum,
        0.3 * meter,
        Tolerance::from_absolute(1e-14 * meter).unwrap()
    );
}

#[test]
fn dynamic_slice_linearization_and_directional_derivative() {
    let voltages = vec![1.0 * volt, 2.0 * volt, 4.0 * volt];
    let g = thaum_autodiff::Dual::new(0.5 * siemens, ElectricalConductance::ZERO);
    let lin = linearize_dynamic(
        |vs| {
            let mut out = Vec::with_capacity(vs.len());
            for i in 0..vs.len() {
                let next = vs[(i + 1) % vs.len()];
                out.push((vs[i] - next) * g);
            }
            out
        },
        &voltages,
    )
    .unwrap();
    assert_eq!(lin.evaluations, 3);
    assert_eq!(lin.nrows(), 3);
    assert_eq!(lin.ncols(), 3);
    assert_eq!(lin.value[0], -0.5 * ampere);
    assert_eq!(lin.value[1], -1.0 * ampere);
    assert_eq!(lin.value[2], 1.5 * ampere);
    assert_eq!(lin.entry_si(0, 0), 0.5);
    assert_eq!(lin.entry_si(0, 1), -0.5);
    assert_eq!(lin.entry_si(0, 2), 0.0);

    let dv = vec![2.0 * volt, 0.0 * volt, -2.0 * volt];
    let applied = lin.apply(&dv).unwrap();
    let dir = directional_derivative_dynamic(
        |vs| {
            (0..vs.len())
                .map(|i| (vs[i] - vs[(i + 1) % vs.len()]) * g)
                .collect()
        },
        &voltages,
        &dv,
    )
    .unwrap();
    for (a, b) in applied.iter().zip(&dir) {
        assert_close!(*a, *b, Tolerance::from_absolute(1e-14 * ampere).unwrap());
    }
}

#[test]
fn finite_difference_state_forward_difference_and_optimal_steps() {
    state_space! {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct ThermalNode => (ThermalStep, ThermalRate) {
            temp: Temperature,
            v: Voltage,
        }
    }
    let s: ThermalNode = ThermalNode {
        temp: celsius.at(25.0),
        v: 3.3 * volt,
    };
    let steps: ThermalStep = ThermalStep {
        temp: optimal_step_central(25.0 * delta_kelvin, 1.0 * delta_kelvin),
        v: optimal_step_central(s.v, 1.0 * volt),
    };
    let lin = finite_difference_state::<ThermalNode, ThermalNode, Linear, Linear>(
        |st| {
            let dt = st.temp - celsius.at(25.0);
            ThermalNode {
                temp: st.temp + 2.0 * dt,
                v: st.v + (0.5 * volt / delta_kelvin) * dt,
            }
        },
        s,
        steps,
    )
    .unwrap();
    assert_eq!(lin.evaluations, 5);
    let d_out = lin.jacobian
        * ThermalStep {
            temp: 2.0 * delta_kelvin,
            v: 1.0 * volt,
        };
    assert_close!(
        d_out.temp,
        6.0 * delta_kelvin,
        Tolerance::from_absolute(1e-6 * delta_kelvin).unwrap()
    );
    assert_close!(
        d_out.v,
        2.0 * volt,
        Tolerance::from_absolute(1e-6 * volt).unwrap()
    );

    // One-sided forward difference uses dim + 1 evaluations
    quantity_space! {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Pair { x: Length, y: Length }
    }
    let p: Pair = Pair {
        x: 2.0 * meter,
        y: 3.0 * meter,
    };
    let fwd_steps: Pair = Pair {
        x: optimal_step_forward(p.x, 1.0 * meter),
        y: optimal_step_forward(p.y, 1.0 * meter),
    };
    let fwd = forward_difference(
        |q: Pair| Pair {
            x: 3.0 * q.x + 2.0 * q.y,
            y: q.x - 4.0 * q.y,
        },
        p,
        fwd_steps,
    )
    .unwrap();
    assert_eq!(fwd.evaluations, 3);
    let prod: Pair = fwd.jacobian
        * Pair {
            x: 1.0 * meter,
            y: 1.0 * meter,
        };
    assert_close!(
        prod.x,
        5.0 * meter,
        Tolerance::from_absolute(1e-6 * meter).unwrap()
    );
    assert_close!(
        prod.y,
        -3.0 * meter,
        Tolerance::from_absolute(1e-6 * meter).unwrap()
    );

    let central_steps = optimal_steps_central(
        p,
        Pair {
            x: 1.0 * meter,
            y: 1.0 * meter,
        },
    );
    assert!(central_steps.x > Length::ZERO && central_steps.y > Length::ZERO);

    // Underflow-to-zero (true slope 1e-400 != 0 rounds to 0.0 in f64) is rejected as NonFinite
    let underflow = finite_difference(
        |x: f64| {
            if x > 0.0 {
                1e-300
            } else if x < 0.0 {
                -1e-300
            } else {
                0.0
            }
        },
        0.0_f64,
        1e100_f64,
    );
    assert_eq!(underflow.unwrap_err(), DifferentiationError::NonFinite);
}

#[test]
fn linearize_state_maps_non_nonfinite_difference_error_to_inconsistent_model() {
    #[derive(Clone, Copy, Debug)]
    struct ChartSwitchState {
        branch: u8,
        x: f64,
    }

    impl StateSpace<Linear> for ChartSwitchState {
        type Increment = f64;

        fn is_finite(self) -> bool {
            self.x.is_finite()
        }

        fn retract(self, delta: f64) -> Result<Self, StateError> {
            if !self.x.is_finite() || !delta.is_finite() {
                return Err(StateError::NonFinite);
            }
            Ok(Self {
                branch: self.branch,
                x: self.x + delta,
            })
        }

        fn difference(self, other: Self) -> Result<f64, StateError> {
            if self.branch != other.branch {
                return Err(StateError::OutsideDomain);
            }
            Ok(self.x - other.x)
        }
    }

    #[derive(Clone, Copy)]
    struct SeededSwitch {
        state: ChartSwitchState,
        tangent: f64,
    }

    impl thaum_autodiff::SeededState<Linear> for SeededSwitch {
        type Values = ChartSwitchState;

        fn split_state(self) -> (ChartSwitchState, f64) {
            (self.state, self.tangent)
        }
    }

    quantity_space! {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Two { a: f64, b: f64 }
    }

    let s: Two = Two {
        a: 1.0.into(),
        b: 2.0.into(),
    };
    let err = linearize_state::<Two, SeededSwitch, Linear, Linear>(
        |seeded: Two<thaum::family::f64::Perturbations>| {
            let a = seeded.a.into_inner();
            let b = seeded.b.into_inner();
            // Illegally depend on which seed lane is active to trigger domain/chart mismatch
            let branch = if a.tangent != 0.0 { 1 } else { 2 };
            SeededSwitch {
                state: ChartSwitchState {
                    branch,
                    x: a.value + b.value,
                },
                tangent: a.tangent + b.tangent,
            }
        },
        s,
    )
    .unwrap_err();
    assert_eq!(err, DifferentiationError::InconsistentModel);
}

#[test]
fn try_linearize_dynamic_multi_column_scratch_and_error_paths() {
    // 16 x 32 rectangular linear map verifying single-scratch reuse across columns.
    let nrows = 16_usize;
    let ncols = 32_usize;
    let state: Vec<Voltage> = (0..ncols)
        .map(|j| (1.0 + 0.1 * (j as f64)) * volt)
        .collect();
    let g_base = 0.25 * siemens;

    let lin = linearize_dynamic(
        |vs| {
            let mut out = Vec::with_capacity(nrows);

            for r in 0..nrows {
                let mut acc = thaum_autodiff::Dual::new(0.0 * ampere, 0.0 * ampere);

                for (c, &vc) in vs.iter().enumerate() {
                    let weight = ((r + 1) as f64) / ((c + 2) as f64);
                    let g = thaum_autodiff::Dual::new(weight * g_base, ElectricalConductance::ZERO);
                    acc = acc + vc * g;
                }

                out.push(acc);
            }

            out
        },
        &state,
    )
    .unwrap();

    assert_eq!(lin.nrows(), nrows);
    assert_eq!(lin.ncols(), ncols);
    assert_eq!(lin.evaluations, ncols);

    for r in 0..nrows {
        for c in 0..ncols {
            let expected = (((r + 1) as f64) / ((c + 2) as f64)) * g_base.in_unit(siemens);
            assert!(
                (lin.entry_si(r, c) - expected).abs() < 1e-13,
                "entry({r}, {c}): got {}, expected {expected}",
                lin.entry_si(r, c)
            );
        }
    }

    // Inconsistent output length on column 1.
    let pass = Cell::new(0usize);
    let len_err = linearize_dynamic(
        |vs| {
            let n = pass.get();
            pass.set(n + 1);

            if n == 1 {
                vec![vs[0]]
            } else {
                vec![vs[0], vs[1]]
            }
        },
        &[1.0 * volt, 2.0 * volt],
    )
    .unwrap_err();
    assert_eq!(len_err, DifferentiationError::InconsistentModel);

    // Inconsistent primal value on column 1.
    let pass_val = Cell::new(0usize);
    let val_err = linearize_dynamic(
        |vs| {
            let n = pass_val.get();
            pass_val.set(n + 1);
            let shift = thaum_autodiff::Dual::new((n as f64) * volt, Voltage::ZERO);
            vec![vs[0] + shift]
        },
        &[1.0 * volt, 2.0 * volt],
    )
    .unwrap_err();
    assert_eq!(val_err, DifferentiationError::InconsistentModel);

    // Fallible callback error preservation.
    let model_err = try_linearize_dynamic::<Voltage, thaum_autodiff::Dual<Voltage, Voltage>, &str>(
        |_| Err("dynamic_model_fail"),
        &[1.0 * volt, 2.0 * volt],
    )
    .unwrap_err();
    assert_eq!(model_err, LinearizationError::Model("dynamic_model_fail"));
}
