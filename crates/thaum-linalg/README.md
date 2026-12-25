# thaum-linalg

Solve physical systems with one dependency. Import `f32` or `f64` for unit
constants and constructors, and `prelude` for the solver traits.

```rust
use thaum_linalg::{f64::*, prelude::*};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let k = DynamicMatrix::from_rows(vec![vec![2.0 * newton_per_meter]])?;
    let forces = DynamicVector::from_vec(vec![6.0 * newton]);
    let displacement = k.solve(&forces)?;
    assert_eq!(displacement[0], 3.0 * meter);
    Ok(())
}
```

Reuse `k.factor()?` for repeated loads. `into_si_matrix()` and
`into_quantity_matrix()` transfer dense storage with its strides and padding.
For fixed-size `LinearMap` values, pass typed reference scales.

```rust
use thaum_linalg::{f64::*, prelude::*};

fn main() -> Result<(), thaum_linalg::SolveError> {
    let map = LinearMap::<Voltage, Current>::from_si_rows([[2.0]]);
    let scales = MapScales::new(1.0 * volt, 1.0 * ampere)?;
    let voltage = map.factor(scales)?.solve(6.0 * ampere)?;
    assert_eq!(voltage, 3.0 * volt);
    Ok(())
}
```

## Sparse systems

A voltage-to-current matrix accepts conductance coefficients. `push_block`
checks this relationship at compile time. Stamps let you update entries
without looking up their positions again.

```rust
use thaum_linalg::{f64::*, prelude::*};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut inputs = PartitionedSpace::<f64>::builder();
    let v = inputs.try_push_block::<Voltage>("voltage", 1)?;
    let mut outputs = PartitionedSpace::<f64>::builder();
    let i = outputs.try_push_block::<Current>("current", 1)?;

    let mut coo = TypedCoo::<f64, u32>::new(inputs.build(), outputs.build());
    let entry = coo.push_block(&i, 0, &v, 0, 1.0 * siemens)?;
    let (mut matrix, slots) = coo.compile_csc()?;
    let scales = ScaleDescriptor::builder(matrix.domain(), matrix.codomain())
        .domain_scale(&v, 1.0 * volt)?
        .codomain_scale(&i, 1.0 * ampere)?
        .build()?;
    let mut workspace = TypedSparseLuWorkspace::analyze(&matrix, scales)?;

    let mut rhs = matrix.codomain().try_zeros()?;
    rhs.try_block_mut(&i)?[0] = 4.0 * ampere;
    matrix.try_set(slots.try_slot(entry)?, 2.0 * siemens)?;
    let solution = workspace.factor(&matrix)?.solve(&rhs)?;
    assert_eq!(solution.try_block(&v)?[0], 2.0 * volt);
    Ok(())
}
```

Call `factor(&matrix)?` after each update. `solve_into(&rhs, &mut solution)`
reuses storage. `solve_with_report(&rhs)` adds physical residuals and backward
error. A failed factorization leaves the workspace available for a retry.
See `cargo run -p thaum-linalg --example mna_circuit` for DC and AC solves.

Use `TypedSparseLu` for owned factors and adjoints, and `IterativeSolvePlan`
for Krylov methods. `Executor::Seq` works by default. Enable `scheduler` for
`WorkScheduler`. The explicit scratch APIs accept fixed buffers for bounded
workloads.
