//! Certified voltage bounds for a three-node resistive ladder using Krawczyk contraction.
//!
//! The system `[G] v = [i]` allows ±1% variation in each conductance and
//! ±0.5% in the source current. Each `Enclosure<Voltage>` contains the node
//! voltage for every allowed combination of component values. The example
//! also checks all 64 corners of the tolerance ranges.
//!
//! Run the example with the `linalg` feature enabled.
//! ```sh
//! cargo run -p thaum-interval --features linalg --example krawczyk_circuit_bounds
//! ```

use thaum_arrays::f64::*;
use thaum_arrays::{DynamicMatrix, DynamicVector};
use thaum_interval::Enclosure;
use thaum_interval::krawczyk_solve;

/// Assemble and solve the ladder with these input ranges and nominal resistances.
///
/// - Node 0 shunt `G_s ∈ [19.8, 20.2] mS` (50 Ω) and drive current `I_0 ∈ [9.95, 10.05] mA`
/// - Coupling `G_01 ∈ [9.9, 10.1] mS` (100 Ω) between nodes 0 and 1
/// - Node 1 shunt `G_1 ∈ [1.98, 2.02] mS` (500 Ω)
/// - Coupling `G_12 ∈ [4.95, 5.05] mS` (200 Ω) between nodes 1 and 2
/// - Node 2 load `G_2 ∈ [0.99, 1.01] mS` (1 kΩ)
fn certify_ladder_voltage_bounds()
-> Result<DynamicVector<Enclosure<Voltage>>, Box<dyn std::error::Error>> {
    let g_s = Enclosure::<ElectricalConductance>::parse_bounds("19.8 mS", "20.2 mS")?;
    let g_01 = Enclosure::<ElectricalConductance>::parse_bounds("9.9 mS", "10.1 mS")?;
    let g_1 = Enclosure::<ElectricalConductance>::parse_bounds("1.98 mS", "2.02 mS")?;
    let g_12 = Enclosure::<ElectricalConductance>::parse_bounds("4.95 mS", "5.05 mS")?;
    let g_2 = Enclosure::<ElectricalConductance>::parse_bounds("0.99 mS", "1.01 mS")?;
    let zero_g = Enclosure::point(0.0 * siemens)?;

    let g_mat = DynamicMatrix::from_row_major_vec(
        3,
        3,
        vec![
            g_s + g_01,
            -g_01,
            zero_g,
            -g_01,
            g_01 + g_1 + g_12,
            -g_12,
            zero_g,
            -g_12,
            g_12 + g_2,
        ],
    )?;

    let rhs = DynamicVector::from(vec![
        Enclosure::<Current>::parse_bounds("9.95 mA", "10.05 mA")?,
        Enclosure::point(0.0 * ampere)?,
        Enclosure::point(0.0 * ampere)?,
    ]);

    let v_bounds = krawczyk_solve(g_mat.view(), rhs.view())?;
    Ok(v_bounds)
}

/// Solve the `3 × 3` system at one corner `(gs, g01, g1, g12, g2, i0)` by
/// Gaussian elimination in double precision. The caller checks all `2⁶ = 64` corners.
fn solve_exact_corner(gs: f64, g01: f64, g1: f64, g12: f64, g2: f64, i0: f64) -> [Voltage; 3] {
    // Eliminate node 2 into node 1: i_12 = (g12 * g2 / (g12 + g2)) * v1
    let g_eq2 = (g12 * g2) / (g12 + g2);
    // Eliminate node 1 into node 0: g_node1_shunt = g1 + g_eq2
    let g_shunt1 = g1 + g_eq2;
    let g_eq1 = (g01 * g_shunt1) / (g01 + g_shunt1);
    let v0 = i0 / (gs + g_eq1);
    let v1 = v0 * (g01 / (g01 + g_shunt1));
    let v2 = v1 * (g12 / (g12 + g2));
    [v0 * volt, v1 * volt, v2 * volt]
}

fn verify_all_64_corners(bounds: &DynamicVector<Enclosure<Voltage>>) {
    let gs_c = [19.8e-3, 20.2e-3];
    let g01_c = [9.9e-3, 10.1e-3];
    let g1_c = [1.98e-3, 2.02e-3];
    let g12_c = [4.95e-3, 5.05e-3];
    let g2_c = [0.99e-3, 1.01e-3];
    let i0_c = [9.95e-3, 10.05e-3];

    for mask in 0..64usize {
        let corner_v = solve_exact_corner(
            gs_c[mask & 1],
            g01_c[(mask >> 1) & 1],
            g1_c[(mask >> 2) & 1],
            g12_c[(mask >> 3) & 1],
            g2_c[(mask >> 4) & 1],
            i0_c[(mask >> 5) & 1],
        );
        for node in 0..3 {
            assert!(
                bounds[node].contains(corner_v[node]),
                "corner mask={mask} node={node} v={:?} outside {:?}",
                corner_v[node],
                bounds[node]
            );
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bounds = certify_ladder_voltage_bounds()?;
    verify_all_64_corners(&bounds);
    for idx in 0..3 {
        let (lo, hi) = bounds[idx]
            .in_unit(millivolt)?
            .decimal_bounds(4)
            .expect("bounded enclosure");
        println!("Certified node v[{idx}] enclosure: [{lo}, {hi}] mV (all 64 corners verified)");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn krawczyk_enclosure_strictly_contains_all_64_parameter_corners() {
        let bounds = certify_ladder_voltage_bounds().unwrap();
        verify_all_64_corners(&bounds);
    }
}
