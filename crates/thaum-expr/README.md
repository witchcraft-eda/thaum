# thaum-expr

Pure-Rust `#![no_std]` + `alloc` dimensional expression compiler, symbolic
differentiator, Signal Temporal Logic (`STL`) quantitative robustness evaluator,
and exact rational Buckingham $\Pi$ theorem solver for `thaum`.

## Quick start

```rust
use std::collections::BTreeMap;

use thaum::DynQuantity;
use thaum::f64::{ohm, volt};
use thaum::parsing::Dimension;
use thaum_expr::{DimEnv, TypedExpr};

fn main() -> Result<(), thaum_expr::ExprError> {
    let env = DimEnv::new()
        .bind("V", Dimension::VOLTAGE)
        .bind("R", Dimension::RESISTANCE);

    let power = TypedExpr::compile("V^2 / R", &env)?;
    assert_eq!(power.dimension(), Dimension::POWER);

    let dp_dv = power.differentiate("V")?;
    assert_eq!(dp_dv.dimension(), Dimension::CURRENT);

    let mut values = BTreeMap::new();
    values.insert("V".to_owned(), DynQuantity::from(12.0 * volt));
    values.insert("R".to_owned(), DynQuantity::from(4.0 * ohm));

    let p = power.evaluate(&values)?;
    let slope = dp_dv.evaluate(&values)?;
    assert!((p.si() - 36.0).abs() < 1e-12);
    assert!((slope.si() - 6.0).abs() < 1e-12);

    Ok(())
}
```

## Capabilities

- **Compiled dimensional expressions (`ast`, `parser`)**: parses arithmetic,
  powers, elementary/decibel functions, and SI/SPICE physical quantity literals
  (`3.3 V`, `10 kOhm`, `4.7pF`, `100 MHz`) with parse-time dimensional type
  checking, algebraic simplification, and exact symbolic differentiation.
- **Signal Temporal Logic (`stl`)**: dimension-checked inequality predicates
  composed with `Not`, `And`, `Or`, `Implies`, `Always`, `Eventually`, and
  `Until` over discrete-time physical waveform traces with quantitative SI
  robustness margins.
- **Buckingham $\Pi$ analysis (`buckingham`)**: exact `i128` rational RREF
  nullspace solver over the 8-row SI dimension matrix with optional canonical
  repeating-variable selection and readable scaling formulas.
