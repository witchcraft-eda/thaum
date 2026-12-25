# thaum-arrays

Runtime vectors and matrices with typed physical quantities. A matrix of
spring stiffnesses applied to a vector of displacements produces a vector
of forces. Rust checks the units and `apply` checks the dimensions.

```rust
use thaum_arrays::f64::*;

fn main() -> Result<(), ShapeError> {
    let stiffness = DynamicMatrix::from_rows(vec![
        vec![2.0 * newton / meter, -1.0 * newton / meter],
        vec![-1.0 * newton / meter, 2.0 * newton / meter],
    ])?;
    let displacement = [3.0, 1.0] * meter;
    let force = stiffness.view().apply(displacement.view())?;

    assert_eq!(force[0], 5.0 * newton);
    assert_eq!(force[1], -1.0 * newton);
    Ok(())
}
```

The `f32` and `f64` modules include the corresponding `thaum` quantities,
unit constants and constructors. For generic code, import the containers
from `thaum_arrays` and the view operations from `thaum_arrays::prelude::*`.

`try_from_fn`, `try_zeros` and `from_rows` store columns contiguously.
Choose `from_row_major_vec` or `from_col_major_vec` for flat input. Iteration
and serialization always follow logical row order. `into_parts` and
`from_parts` preserve physical storage, including offsets and padding.

Borrow an owner with `view()` or `view_mut()` to slice, transpose or share
storage with fixed-size shapes. Use `apply_into` or `matmul_into` to reuse
an output buffer. Cloning a `SharedVector` or `SharedMatrix` shares its data.

Use `MatrixView::from_row_major` for a contiguous buffer or
`MatrixView::from_strided` for padded storage. The mutable constructors take
a mutable slice and check that distinct elements do not overlap.
For example, `MatrixView::from_strided(&data, 2, 2, 3, 1)` reads offsets
0, 1, 3 and 4. Operations on the view skip padding at offset 2. Iterating
over the original slice includes that padding.

Enable `model` for family lifting and rate products.
Enable `serde` for serialization and `linalg` for accelerated products of
supported quantities. Use
`left.view().matmul(right.view())` to access these kernels even for
fixed-size matrices. Kernels may fuse operations and round differently
from fixed-size `left * right`, which sums products in index order.
