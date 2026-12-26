//! Integration tests for accuracy.

use thaum::f64::*;

#[test]
fn differentiated_sums_preserve_families_and_seeds() {
    use thaum::{QuantityFamily, quantity_space};
    use thaum_autodiff::{Dual, linearize};

    quantity_space! { struct Loads => LoadRates { force: Force, displacement: Length } }

    fn combined<Q: QuantityFamily>(load: Loads<Q>) -> Loads<Q> {
        let fixed = Q::constant::<Loads>(Loads {
            force: 1e16 * newton,
            displacement: -1e16 * meter,
        });
        let negative = Q::constant::<Loads>(Loads {
            force: -1e16 * newton,
            displacement: 1e16 * meter,
        });
        let terms = [fixed, load, negative];
        let total: Loads<Q> = terms.iter().sum();
        total
    }
    let load: Loads = Loads {
        force: 1.0 * newton,
        displacement: 2.0 * meter,
    };
    let local = linearize(combined, load).unwrap();
    assert_eq!(local.value.force, load.force);
    assert_eq!(local.value.displacement, load.displacement);
    let delta = local.jacobian * load;
    assert_eq!(delta.force, load.force);
    assert_eq!(delta.displacement, load.displacement);

    // Distinct physical tangent kind, two simultaneous directions, and
    // cancellation in a different order in each lane.
    let terms = [
        Dual::new(1e16 * meter, [1.0 * newton, -1e16 * newton]),
        Dual::new(1.0 * meter, [1e16 * newton, 2.0 * newton]),
        Dual::new(-1e16 * meter, [-1e16 * newton, 1e16 * newton]),
    ];
    let result: Dual<Length, [Force; 2]> = terms.iter().sum();
    assert_eq!(result.value, 1.0 * meter);
    assert_eq!(result.tangent, [1.0 * newton, 2.0 * newton]);

    let a = [1e16, 1.0, -1e16].map(|x| Dual::new(x * meter, x * meter));
    let b = [Dual::new(1.0 * meter, 2.0 * meter); 3];
    let dot: Dual<Area, Area> = a.into_iter().zip(b).map(|(a, b)| a * b).sum();
    assert_eq!(dot.value, 1.0 * square_meter);
    assert_eq!(dot.tangent, 3.0 * square_meter);
}
