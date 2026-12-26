# thaum-materials

Typed temperature- and frequency-dependent foundry conductor, causal dielectric, and
semiconductor material laws built on `thaum-core`.

## Features

- **Conductors (`conductors`)**: Matthiessen + residual resistivity ratio (RRR) temperature laws
  for copper, aluminum, tungsten, gold, and silver; skin depth; smooth surface impedance; and
  Hammerstad–Jensen, single-tier Huray snowball, and stack-allocated multi-tier Huray surface
  roughness models with causal inductive excess reactance.
- **Causal dielectrics (`dielectrics`)**: Wideband Djordjevic–Sarkar complex relative
  permittivity with closed-form reference fitting, strict causality validation, presets for
  SiO₂, low-k ILD, Si₃N₄, FR-4, Rogers RO4350B, and Megtron 6, plus numerical Kramers–Kronig
  Hilbert-transform verification.
- **Semiconductors (`semiconductors`)**: Power-law thermal conductivity (including SiGe alloy
  bowing) and Varshni temperature-dependent bandgap models with analytical temperature
  derivatives for Si, Ge, SiGe, GaN, 4H-SiC, and GaAs.
- **`#![no_std]`**, `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, optional `serde`.

## Example

```rust
use thaum::f64::*;
use thaum_materials::{
    ConductorModel, DjordjevicSarkarDielectric, SemiconductorMaterial, SurfaceRoughnessModel,
};

fn main() -> Result<(), thaum_materials::MaterialError> {
    let copper = ConductorModel::copper();
    let delta_1ghz = copper.skin_depth(1.0 * gigahertz, celsius.at(20.0))?;
    assert!((delta_1ghz.in_unit(micrometer) - 2.062).abs() < 0.01);

    let rough = SurfaceRoughnessModel::huray_snowball(0.5 * micrometer, 2.0)?;
    let zs = rough.surface_impedance(&copper, 10.0 * gigahertz, kelvin.at(300.0))?;
    assert!(zs.reactance > zs.resistance);

    let fr4 = DjordjevicSarkarDielectric::fr4();
    let eps = fr4.relative_permittivity(1.0 * gigahertz)?;
    assert!((eps.real - 4.3).abs() < 1e-12);
    assert!((eps.loss_tangent() - 0.02).abs() < 1e-12);

    let si = SemiconductorMaterial::silicon();
    let eg_300k = si.bandgap_ev(kelvin.at(300.0))?;
    assert!((eg_300k - 1.12).abs() < 0.01);
    Ok(())
}
```
