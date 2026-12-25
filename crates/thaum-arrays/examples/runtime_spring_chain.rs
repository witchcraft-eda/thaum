//! A configurable, damped spring chain with fixed walls at both ends.
//! cargo run -p thaum-arrays --example runtime_spring_chain -- 32 4000 0.5ms
use std::{error::Error, io, ops::Bound};
use thaum_arrays::f64::*;

struct Config {
    nodes: usize,
    steps: usize,
    dt: Time,
}

impl Config {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, Box<dyn Error>> {
        let nodes = args.next().unwrap_or_else(|| "32".into()).parse()?;
        let steps = args.next().unwrap_or_else(|| "4000".into()).parse()?;
        let dt: Time = args.next().unwrap_or_else(|| "0.5ms".into()).parse()?;
        if nodes == 0 || args.next().is_some() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "usage: runtime_spring_chain [positive node count] [step count] [time step, e.g. 0.5ms]").into());
        }

        // A conservative step bound for the fixed mass/stiffness below.
        dt.ensure_within((
            Bound::Excluded(0.0 * second),
            Bound::Included(10.0 * millisecond),
        ))?;
        Ok(Self { nodes, steps, dt })
    }
}

struct Chain {
    mass: Mass,
    stiffness: DynamicMatrix<Stiffness>,
    displacement: DynamicVector<Length>,
    velocity: DynamicVector<Velocity>,
    elastic_force: DynamicVector<Force>,
}

impl Chain {
    fn new(nodes: usize) -> Result<Self, ShapeError> {
        let k = 20.0 * newton / meter;
        let stiffness = DynamicMatrix::try_from_fn(nodes, nodes, |i, j| {
            if i == j {
                2.0 * k
            } else if i.abs_diff(j) == 1 {
                -k
            } else {
                0.0 * k
            }
        })?;
        let displacement = DynamicVector::from_fn(nodes, |i| {
            if i == nodes / 2 {
                2.0 * centimeter
            } else {
                0.0 * meter
            }
        });
        Ok(Self {
            mass: 0.5 * kilogram,
            stiffness,
            displacement,
            velocity: DynamicVector::zeros(nodes),
            elastic_force: DynamicVector::zeros(nodes),
        })
    }

    fn step(&mut self, dt: Time) -> Result<(), ShapeError> {
        self.stiffness
            .view()
            .apply_into(self.displacement.view(), self.elastic_force.view_mut())?;
        let middle = self.displacement.len() / 2;

        // Disjoint halves demonstrate block updates with no copies or allocation.
        let (left_x, right_x) = self.displacement.view_mut().split_at(middle)?;
        let (left_v, right_v) = self.velocity.view_mut().split_at(middle)?;
        let (left_f, right_f) = self.elastic_force.view().split_at(middle)?;
        advance(left_x, left_v, left_f, self.mass, dt);
        advance(right_x, right_v, right_f, self.mass, dt);
        Ok(())
    }

    fn energy(&mut self) -> Result<Energy, ShapeError> {
        self.stiffness
            .view()
            .apply_into(self.displacement.view(), self.elastic_force.view_mut())?;
        Ok(self
            .displacement
            .view()
            .iter()
            .zip(&self.elastic_force)
            .zip(&self.velocity)
            .map(|((&x, &force), &velocity)| {
                let potential: Energy = (0.5 * x * force).into();
                let kinetic: Energy = 0.5 * self.mass * velocity * velocity;
                potential + kinetic
            })
            .sum())
    }
}

fn advance(
    mut x: VectorViewMut<'_, Length>,
    mut v: VectorViewMut<'_, Velocity>,
    f: VectorView<'_, Force>,
    mass: Mass,
    dt: Time,
) {
    let damping = 0.2 * newton * second / meter;
    assert_eq!(x.len(), v.len());
    assert_eq!(x.len(), f.len());
    for ((position, velocity), &force) in x.iter_mut().zip(v.iter_mut()).zip(f) {
        let old_velocity = *velocity;
        *velocity -= (force + damping * old_velocity) / mass * dt;
        *position += *velocity * dt;
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let config = Config::parse(std::env::args().skip(1))?;
    let mut chain = Chain::new(config.nodes)?;
    let initial = chain.energy()?;
    for _ in 0..config.steps {
        chain.step(config.dt)?;
    }

    let final_energy = chain.energy()?;
    println!(
        "{} masses after {:.3} s: center displacement {:.5} cm, energy {:.6} -> {:.6} J",
        config.nodes,
        (config.steps as f64 * config.dt).in_unit(second),
        chain.displacement[config.nodes / 2].in_unit(centimeter),
        initial.in_unit(joule),
        final_energy.in_unit(joule)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn configured_sizes_follow_the_same_damped_dynamics() {
        for nodes in [1, 2, 13, 32] {
            let mut chain = Chain::new(nodes).unwrap();
            let initial = chain.energy().unwrap();
            for _ in 0..4000 {
                chain.step(0.5 * millisecond).unwrap();
            }

            let final_energy = chain.energy().unwrap();
            assert!(final_energy.in_unit(joule) > 0.0);
            assert!(final_energy < 0.6 * initial);
            assert!(chain.displacement.view().iter().all(|q| q.is_finite()));
            assert!(chain.velocity.view().iter().all(|q| q.is_finite()));
        }
    }

    #[test]
    fn rejects_invalid_configuration_before_allocating_storage() {
        for args in [
            vec!["0"],
            vec!["-2"],
            vec!["2", "100", "0ms"],
            vec!["2", "100", "1m"],
            vec!["2", "100", "1s"],
            vec!["2", "1", "1ms", "extra"],
        ] {
            assert!(Config::parse(args.into_iter().map(str::to_owned)).is_err());
        }

        assert_eq!(
            Config::parse(["7", "10", "1ms"].into_iter().map(str::to_owned))
                .unwrap()
                .nodes,
            7
        );
    }
}
