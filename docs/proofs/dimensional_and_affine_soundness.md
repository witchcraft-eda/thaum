# Dimensional Group Structure, Nominal Kind Refinement, Affine Torsors, and Representation Soundness

This note documents the mathematical invariants and Rust type-system proofs underlying `thaum-core`, `thaum-geometry`, and `thaum-simd`:

1. How the runtime SI dimension lattice $\mathbb{Z}^8$ is refined at compile time into nominal physical kinds via `Quantity<K, R>` and kind-algebra traits so dimensionally identical but physically distinct quantities cannot be conflated.
2. How affine physical spaces (`Temperature`, `Point3`/`Point2`, and referenced pressures `AbsolutePressure`/`GaugePressure`) enforce torsor laws and domain invariants statically and at runtime.
3. How exact base-10 prefix scaling, lossless `Reading<Q, S>` storage, and `#[repr(transparent)]` layout witnesses (`PhysicalQuantity`, `ScalarStorage`) guarantee numerical and memory soundness.

All symbol names, formulas, and file paths match the workspace implementation verbatim.

---

## 1. The SI Dimension Group $\mathbb{Z}^8$ and Nominal-Kind Refinement

### 1.1 Free Abelian Group Structure of `Dimension`

In `crates/thaum-core/src/dimension.rs`, a runtime physical dimension is represented by the 8-tuple of signed `i16` exponents

```rust
pub struct Dimension {
    length: i16,              // L (meter, m)
    amount: i16,              // N (mole, mol)
    time: i16,                // T (second, s)
    mass: i16,                // M (kilogram, kg)
    temperature: i16,         // Θ (kelvin, K)
    current: i16,             // I (ampere, A)
    angle: i16,               // A (radian, rad)
    luminous_intensity: i16,  // J (candela, cd)
}
```

exported in canonical basis order by `Dimension::to_exponents(self) -> [i16; 8]` and reconstructed by `Dimension::from_exponents([i16; 8])`.

**Theorem 1.1 (Free Abelian Dimension Group).** *Over exact integer exponents $\mathbb{Z}^8$ (with `Dimension::combine` and `Dimension::power` enforcing checked `i16` overflow rejection via `ParseQuantityError`), the set of physical dimensions forms the free abelian group of rank $8$:*

$$\mathcal{D} \cong (\mathbb{Z}^8, +, \mathbf{0}),$$

*with basis generators $e_L, e_N, e_T, e_M, e_\Theta, e_I, e_A, e_J$ corresponding to `(L, N, T, M, Θ, I, A, J)`.*

*Proof.*
- **Identity:** `Dimension::DIMENSIONLESS` $= (0, 0, 0, 0, 0, 0, 0, 0) = \mathbf{0}$.
- **Group operation (product):** `d1.product(d2)` delegates to `d1.combine(d2, 1)`, adding exponents componentwise: $(d_1 + d_2)_i = (d_1)_i + (d_2)_i$. Associativity and commutativity follow componentwise from $(\mathbb{Z}, +)$.
- **Inverses (quotient and reciprocal):** `d1.combine(d2, -1)` computes $(d_1 - d_2)_i$; `d.power(-1)` computes $-d$.
- **Integer powers ($\mathbb{Z}$-module action):** `d.power(k)` computes `Dimension::DIMENSIONLESS.combine(d, k)` $= k \cdot d$.
- **Overflow soundness:** Every exponent addition and multiplication uses `i16::checked_mul` and `i16::checked_add`; arithmetic wraparound is impossible and always yields `Err(ParseQuantityError)`. $\blacksquare$

**Boundary Policy for Dimensionless Plane and Solid Angles (`Dimension::accepts_input`).** While `thaum` elevates plane angle `A` (`rad`) and solid angle `A^2` (`sr`) to an explicit 7th coordinate in $\mathbb{Z}^8$ so `Angle`, `AngularVelocity`, and `SolidAngle` remain strongly separated in Rust types, the SI Brochure writes $\mathrm{rad} = 1$ and $\mathrm{sr} = 1$ in coherent base-unit expressions. Consequently, `Dimension::accepts_input(self, actual)` returns `true` iff either `self == actual`, or `self` is one of the six angular/photometric/radiometric dimensions

$$\{\texttt{ANGLE},\, \texttt{SOLID\_ANGLE},\, \texttt{LUMINOUS\_FLUX},\, \texttt{ILLUMINANCE},\, \texttt{RADIANT\_INTENSITY},\, \texttt{RADIANCE}\}$$

and `actual == Dimension { angle: 0, ..self }`. This preserves strict typing inside Rust while accepting coherent SI text inputs at parser boundaries.

### 1.2 Nominal-Kind Refinement over $\mathbb{Z}^8$

Dimensional analysis alone maps physical quantities via a **non-injective** forgetful projection

$$\pi : \mathcal{K} \longrightarrow \mathcal{D} \cong \mathbb{Z}^8, \qquad K \longmapsto \texttt{<K as LinearKind>::DIMENSION}.$$

Multiple physically incompatible quantities inhabit the same fiber $\pi^{-1}(d)$:

| Dimension $d \in \mathbb{Z}^8$ | Distinct Nominal Kinds $K \in \pi^{-1}(d)$ | Canonical SI Units |
| :--- | :--- | :--- |
| $L^2 T^{-2}$ (`VELOCITY_SQUARED`) | `AbsorbedDose`, `EquivalentDose`, `VelocitySquared` (`SpecificEnergy`), `SpecificEnthalpy`, `SpecificInternalEnergy`, `HeatingValue` | `Gy`, `Sv`, `m^2/s^2`, `J/kg` |
| $T^{-1}$ (`INVERSE_TIME`) | `InverseTime` (alias `Frequency`), `Activity` (alias `Radioactivity`) | `s^-1` (`Hz`), `Bq` |
| $L^2 M T^{-2}$ (`ENERGY`) | `Energy` (`InternalEnergy`, `Enthalpy`), `Torque`, `ForceLengthProduct` | `J`, `N*m`, `N*m` |
| $L^{-1} M T^{-2}$ (`PRESSURE`) | `Pressure` (`ElasticModulus`, `BulkModulus`), `PressureDifference`, `EnergyDensity` | `Pa`, `Pa`, `J/m^3` |
| $L^2 T^{-2} \Theta^{-1}$ (`SPECIFIC_HEAT_CAPACITY`) | `SpecificHeatCapacity`, `SpecificEntropy`, `SpecificGasConstant` | `J/(kg*K)` |
| $L^2 T^{-1}$ (`THERMAL_DIFFUSIVITY`) | `ThermalDiffusivity`, `KinematicViscosity` | `m^2/s` |
| $L^2 M T^{-1}$ (`ANGULAR_MOMENTUM`) | `AngularMomentum`, `Action` | `kg*m^2/s`, `J*s` |

In `crates/thaum-core/src/quantity/parametric/mod.rs`, every linear physical quantity is parameterized by a zero-sized nominal kind marker `K` and a backing scalar representation `R`:

```rust
#[repr(transparent)]
pub struct Quantity<K, R = f64>(pub(crate) R, PhantomData<fn() -> K>);
```

Each built-in kind marker in `thaum_core::kinds` (generated at build time from `crates/thaum-core/data/quantities.csv` by `crates/thaum-core/build/registry.rs`) implements:
- `LinearKind` (extensible to downstream user kinds via `define_quantity!`), supplying `NAME`, `LABEL`, `SI_UNIT`, `DISPLAY_SYMBOL`, `WIRE_BASE_UNIT`, `WIRE_PREFIXABLE`, and `DIMENSION`;
- `BuiltinLinearKind: LinearKind + sealed_kind::Sealed` (sealed to built-in registry kinds), supplying the runtime tag `const KIND: PhysicalKind`.

All arithmetic operators on `Quantity<K, R>` (`crates/thaum-core/src/quantity/parametric/ops.rs`) are gated by explicit nominal kind-algebra traits rather than exponent arithmetic on `Dimension`:
- **Addition/subtraction:** `impl<K, R: Add<Output = R>> Add<Quantity<K, R>> for Quantity<K, R>` requires identical nominal kind `K` and identical backing type `R`.
- **Blanket universal rules:**
  - `impl<K: LinearKind> DivKind<K> for K { type Output = kinds::Number; }` ($K / K = \text{dimensionless}$),
  - `impl<K: LinearKind> MulKind<kinds::Ratio> for K { type Output = K; }` (plus generated `Ratio * K -> K` and `K / Ratio -> K`).
- **Registered nominal operators:** `MulKind<Rhs>`, `DivKind<Rhs>`, `ReciprocalKind`, `SqrtKind`, `ThermodynamicMulKind`, `ThermodynamicDivKind`, and (under feature `linear`) `DotKind<Rhs>` and `CrossKind<Rhs>`, all emitted exclusively from validated entries in `crates/thaum-core/data/relationships.csv` via `Registry::kinds_module`.
- **Runtime parity:** `PhysicalKind::product(self, rhs)` (generated in `OUT_DIR/physical_kinds.rs`) mirrors the exact same `Mul` relation table for runtime block assembly.

**Theorem 1.2 (Nominal Non-Conflation Soundness).** *In the typed calculus of `Quantity<K, R>`:*
1. *Distinct nominal kinds $K_1 \neq K_2$ cannot be added, subtracted, compared, or assigned even when $\pi(K_1) = \pi(K_2)$. In particular, `AbsorbedDose + EquivalentDose`, `Frequency + Activity`, and `Energy + Torque` are ill-typed (`E0308`).*
2. *No binary multiplication or division exists between $K_1$ and $K_2$ unless explicitly witnessed by `MulKind` / `DivKind` in `relationships.csv`. In particular:*
   - *Scalar multiplication `Force * Length` evaluates to the neutral intermediate `ForceLengthProduct` (`product,Force,Length,ForceLengthProduct`), which is distinct from both `Energy` and `Torque`. Direct assignment to `Energy` or `Torque` fails to compile; disambiguation must be explicit via `From<Quantity<kinds::ForceLengthProduct, R>>` (`crates/thaum-core/src/quantity/special.rs`) or geometrically via vector inner/outer products:*
     - *`DotKind`: `Force · Length -> Energy` (work $W = \mathbf{F} \cdot \mathbf{d}$),*
     - *`CrossKind`: `Length × Force -> Torque` (moment $\boldsymbol{\tau} = \mathbf{r} \times \mathbf{F}$).*
   - *Reciprocal `1 / Time` yields `InverseTime` (`Frequency`), never `Activity`, whereas `Activity * Time -> Number` and `1 / Activity -> Time` are registered asymmetrically.*
3. *Every registered operation is dimensionally compatible: if $K_1 \star K_2 \to K_3$ is emitted for $\star \in \{\texttt{Mul}, \texttt{DotProduct}, \texttt{CrossProduct}\}$, then $\pi(K_3) = \pi(K_1) + \pi(K_2)$ (and $\pi(K_3) = \pi(K_1) - \pi(K_2)$ for `Div`, $2\,\pi(K_{\text{root}}) = \pi(K_{\text{sq}})$ for `SqrtKind`), up to the coherent $\mathrm{rad}=1$ convention where angular rates couple to linear/electrical quantities (e.g., `Action * AngularVelocity -> Energy`, `AngularVelocity * Inductance -> Resistance`).*
4. *Distinct backing precisions (`f32` vs `f64`) are disjoint types (`Quantity<K, f32> != Quantity<K, f64>`) because `PhantomData<fn() -> K>` and `R` are invariant in binary operator signatures.*

*Proof.* Immediate from Rust's coherence and trait-resolution rules: `Add`/`Sub`/`PartialEq`/`PartialOrd` are implemented only on homogeneous `(Quantity<K, R>, Quantity<K, R>)`, and `Mul`/`Div` on `(Quantity<A, R>, Quantity<B, R>)` require `A: MulKind<B>` / `A: DivKind<B>` with output mapped through `KindOutput<R>`. Because `kinds::*` are distinct nominal empty `struct`s, no implicit coercion connects distinct kinds in the same $\pi$-fiber. In `build/registry.rs`, `add(...)` rejects any duplicate or conflicting `(lhs, op, rhs) -> output` triple at build time, guaranteeing determinism of the partial algebra. $\blacksquare$

---

## 2. Affine Torsor Laws

### 2.1 Abstract Torsor Axioms

Let $(V, +, 0)$ be an additive abelian group (or real vector space) of **differences / displacements**, and let $P$ be a nonempty set of **points** (affine states). A **$(V)$-torsor** (affine space over $V$) is a tuple $(P, V, \oplus, \ominus)$ equipped with an action $\oplus : P \times V \to P$ and a difference map $\ominus : P \times P \to V$ satisfying, for all $p, q \in P$ and $u, v \in V$:

1. **Identity:** $p \oplus 0 = p$.
2. **Associativity (compatibility with $V$):** $(p \oplus u) \oplus v = p \oplus (u + v)$.
3. **Free and transitive action (bijectivity of $v \mapsto p \oplus v$):** For every $p, q \in P$, there exists a unique $v = q \ominus p \in V$ such that $p \oplus (q \ominus p) = q$.
4. **Chasles' relation:** $(r \ominus q) + (q \ominus p) = r \ominus p$ and $(p \oplus v) \ominus p = v$.
5. **Absence of point addition:** There is no canonical binary operation $P \times P \to P$, because a sum of two points depends on the choice of origin $o \in P$: $(p - o) + (q - o) + o = p + q - o$ shifts under translation $o \mapsto o + c$.

When a physical space is additionally restricted to a proper subset $P \subset A$ of an ambient affine space $A$ (such as nonnegative absolute pressure $p \ge 0$), $\oplus$ becomes a **partial action** $P \times V \rightharpoonup P$ whose domain is $\{ (p, v) : p \oplus v \in P \}$, modeled in Rust by fallible checked translation returning `Result<P, Err>`.

`thaum` enforces these axioms across three distinct physical domains.

---

### 2.2 Thermodynamic Temperature: `Temperature<R>` over `TemperatureDifference<R>`

**Implementation:** `crates/thaum-core/src/quantity/temperature.rs`, `crates/thaum-core/src/unit/scale.rs`, `crates/thaum-core/data/si_units.csv`, `crates/thaum-core/data/imperial_units.csv`, `crates/thaum-simd/src/lib.rs`, `crates/thaum-core/src/state.rs`.

`Temperature<R = f64>` is a `#[repr(transparent)]` wrapper storing canonical thermodynamic temperature in kelvin ($\mathrm{K}$, origin $0\,\mathrm{K} = \texttt{Temperature::ABSOLUTE\_ZERO}$). Its difference space is the linear quantity $V = \texttt{Quantity<kinds::TemperatureDifference, R>}$.

- **Torsor operations implemented (`temperature.rs`):**
  - `Sub<Temperature<R>> for Temperature<R> -> Quantity<kinds::TemperatureDifference, R>` ($T_2 \ominus T_1 = T_2 - T_1$),
  - `Add<TemperatureDifference> for Temperature` and symmetric `Add<Temperature> for TemperatureDifference` ($T \oplus \Delta T = \Delta T \oplus T$),
  - `Sub<TemperatureDifference> for Temperature` ($T \ominus \Delta T = T \oplus (-\Delta T)$), plus `AddAssign` and `SubAssign`.
- **Forbidden point addition:** `Add<Temperature<R>> for Temperature<R>` is **not implemented** (compile error `E0308`).
- **Affine scale conversions (`AffineScale`):** A temperature unit `TemperatureUnit<Q, S>` pairs a linear step `linear: LinearScale` with an SI origin offset `offset: f64`:
  $$T_{\mathrm{K}} = \text{to\_si}(x) = \text{linear}(x) + \text{offset}, \qquad x = \text{from\_si}(T_{\mathrm{K}}) = \text{linear}^{-1}(T_{\mathrm{K}} - \text{offset}).$$
  In `data/si_units.csv` and `data/imperial_units.csv`, the exact catalog definitions are:
  - **Kelvin (`kelvin`):** $T_{\mathrm{K}} = 1 \cdot x + 0$, exact metadata `scale = (1, 1, 0, 0)`, `offset = (0, 1, 0, 0)`.
  - **Celsius (`degree_celsius` / `celsius`):** $T_{\mathrm{K}} = 1 \cdot x + 273.15$, exact metadata `scale = (1, 1, 0, 0)`, `offset = (27315, 1, -2, 0)`.
  - **Fahrenheit (`degree_fahrenheit` / `fahrenheit`):** $T_{\mathrm{K}} = \frac{5}{9} x + \frac{45967}{180}$ (since $\frac{5}{9}(x - 32) + 273.15 = \frac{5}{9} x + \frac{27315}{100} - \frac{160}{9} = \frac{5}{9} x + \frac{45967}{180}$), exact metadata `scale = (5, 9, 0, 0)`, `offset = (45967, 180, 0, 0)`.
  - Point units cannot be multiplied by scalars (`20.0 * celsius` fails to compile); construction requires explicit `celsius.at(20.0)` and extraction requires `t.in_unit(celsius)`. Differences use separate linear units (`delta_kelvin`, `delta_celsius`, `delta_fahrenheit`).
  - **Shared-origin preservation:** `AffineScale::convert_to` checks `if self.offset == target.offset` and bypasses the offset round-trip, applying `self.linear.convert_to(raw, target.linear)` directly.
- **Kelvin-origin thermodynamic scaling:** Because physical thermodynamic temperature has a canonical zero at $0\,\mathrm{K}$ (unlike Celsius or Fahrenheit), `Temperature<R>` intentionally supports **Kelvin-referenced** multiplicative laws:
  - Ratio of absolute temperatures: `Temperature / Temperature -> Number` (Carnot efficiency $1 - T_c / T_h$).
  - Dimensionless scaling: `Temperature * Number`, `Temperature * Ratio`, `Temperature * f64` (scaling Kelvin distance from absolute zero).
  - Radiation and thermodynamic laws: `Temperature * Temperature -> TemperatureSquared`, `Temperature::fourth_power -> TemperatureFourthPower` ($\sigma T^4$), and registered `ThermodynamicMulKind` / `ThermodynamicDivKind` (e.g., `HeatCapacity * Temperature -> Energy`, `Energy / Temperature -> HeatCapacity`, `Length * Temperature -> WavelengthTemperature`, `VoltagePerTemperature * Temperature -> Voltage`).
- **Compile-time exclusion from linear reductions:**
  - `Temperature<F>` does **not** implement `Coordinate`, `Accumulable`, or `core::iter::Sum`. Thus `[t1, t2].iter().sum()` and `Accumulator::<Temperature>::new()` are rejected at compile time.
  - In `crates/thaum-simd/src/lib.rs`, `Temperature` implements `ScalarStorage<F>`, `SimdElement`, and `SimdTemperature`, enabling valid point-wise kernels (`all_finite`, `min_max`, `clamp_into`, `temperatures_to_celsius_slice`, `temperatures_from_celsius_slice`, `temperatures_to_kelvin_slice`, `temperatures_to_unit_slice`). Conversely, all linear-space bulk kernels — `sum_blocked_neumaier`, `dot_blocked_neumaier`, `prefix_sum_into`, `axpy_into`, `add_slice`, `sub_slice`, `scale_slice`, `axpy_slice`, `abs_slice`, `sum_abs`, `max_abs`, `norm_l2` — require `Q: Coordinate`, so calling them on `&[Temperature]` fails with `E0277`.
- **State-space contract (`crates/thaum-core/src/state.rs`):** `Temperature<F>` implements `StateSpace` and `AffineState` with `type Increment = TemperatureDifference` (via `LocalValue::Difference`), so ODE solvers integrate $\dot{T} \in \texttt{TemperatureRate}$ into increments $\Delta T$ without ever adding two `Temperature` points.

---

### 2.3 Framed Euclidean Points: `Point3<F, Q>` and `Point2<Q, F>`

**Implementation:** `crates/thaum-geometry/src/point.rs`, `crates/thaum-geometry/src/planar.rs`, `crates/thaum-core/src/frame.rs`, `crates/thaum-core/src/vector/mod.rs`.

- **3D points:** `Point3<F, Q: FamilyTypes = family::f64::Values>` is `#[repr(transparent)]` over `Vector<Q::Length, 3, F>`, statically restricted to length coordinates (`SpatialLength` / `kinds::Length`) in coordinate frame `F`.
- **2D points:** `Point2<Q, F = ()>` is `#[repr(C)]` with fields `{ pub x: Q, pub y: Q, frame: PhantomData<fn() -> F> }`, supporting both floating-point `Length` and exact integer DBU coordinates (`Quantity<kinds::Length, i64>`).
- **Exact torsor algebra:**
  - Point difference:
    - `Point3<F, Q> - Point3<F, P> -> Vector<<Common<Q, P> as FamilyTypes>::Length, 3, F>`,
    - `Point2<Q, F> - Point2<Q, F> -> Vector<Q, 2, F>`.
  - Displacement action:
    - `Point3<F, Q> ± Vector<L, 3, F> -> Point3<F, Common<Q, L::Family>>` (with `L: FamilyScalar<Kind = kinds::Length>`), plus `AddAssign` / `SubAssign`,
    - `Point2<Q, F> ± Vector<Q, 2, F> -> Point2<Q, F>`, plus `AddAssign` / `SubAssign`.
  - Forbidden operations: Neither `Point3 + Point3` nor `Point2 + Point2` is implemented (`E0308`), and `Point3` deliberately does **not** implement `QuantitySpace` (it implements `StateSpace` and `AffineState` with `Increment = Vector<Length, 3, F>` in `crates/thaum-geometry/src/state.rs`).
- **Coordinate-frame invariance:** Both `Vector<Q, N, F>` and `Point3<F, Q>` / `Point2<Q, F>` carry `PhantomData<fn() -> F>`, making the frame parameter invariant. `Unframed` (`crates/thaum-core/src/frame.rs`) is an ordinary concrete label, never a wildcard. Consequently, `Point3<FrameA> - Point3<FrameB>`, `Vector<Length, 3, FrameA> + Vector<Length, 3, FrameB>`, and `a.dot(b)` across distinct frames are all compile-time errors (`E0308`). Converting coordinates between frames requires an explicit `FrameRotation<A, B>` or `RigidTransform3<A, B>` (`p_B = R_{A\to B} p_A + t_B`).

---

### 2.4 Referenced Pressures: `AbsolutePressure<R>` and `GaugePressure<R>`

**Implementation:** `crates/thaum-core/src/quantity/pressure.rs`, `crates/thaum-core/src/measurement.rs`, `crates/thaum-core/src/state.rs`.

Physical pressure measurements refer to either **vacuum** ($p_{\text{abs}} \ge 0$) or an **external ambient reference** ($p_{\text{gauge}} = p_{\text{abs}} - p_{\text{ref}} \in \mathbb{R}$), while pressure changes lie in the shared difference space $V = \texttt{Quantity<kinds::PressureDifference, R>}$. Both wrappers are `#[repr(transparent)]` over `Quantity<kinds::Pressure, R>`.

- **Domain invariant of `AbsolutePressure<F>`:** Every safe constructor (`AbsolutePressure::new`, `Quantity::<kinds::Pressure, F>::absolute`, `AbsolutePressure::checked_add`, `GaugePressure::absolute`, `LocalValue::try_from_nominal_si_f64`) enforces:
  $$p \text{ is finite} \quad \wedge \quad p \ge 0\,\mathrm{Pa},$$
  returning `Err(PressureError)` (or `StateError::OutsideDomain` in `StateSpace::retract`) otherwise. Because `AbsolutePressure<F>` is a **half-space torsor** $P_{\ge 0} = [0, \infty)$ over $V = \mathbb{R}$:
  - `AbsolutePressure - AbsolutePressure -> PressureDifference` is total (on finite inputs).
  - Translation `AbsolutePressure::checked_add(PressureDifference) -> Result<AbsolutePressure, PressureError>` is fallible so vacuum bounds cannot be crossed silently.
  - `AbsolutePressure` implements `LocalValue` (with `Difference = PressureDifference`) but deliberately does **not** implement `UncertainValue` (whose `from_nominal_si_f64` assumes all finite `f64` coordinates are valid) and does **not** implement `ScalarStorage` (whose `&mut [f64]` cast could write negative values bypassing `AbsolutePressure::new`).
- **Full torsor structure of `GaugePressure<F>`:** `GaugePressure::new` requires finiteness (allowing negative vacuum-gauge readings). It implements:
  - `GaugePressure - GaugePressure -> PressureDifference`,
  - `GaugePressure + PressureDifference -> GaugePressure` and `GaugePressure - PressureDifference -> GaugePressure`.
- **Forbidden cross-reference and point-point additions:** Neither `AbsolutePressure + AbsolutePressure` (`E0369`), `GaugePressure + GaugePressure`, nor `GaugePressure + AbsolutePressure` (`E0308`) exists.
- **Exact reference conversion homomorphism:** Switching reference requires supplying the explicit ambient reference $p_{\text{ref}} \in \texttt{AbsolutePressure<F>}$:
  - `p_abs.gauge(p_ref) -> GaugePressure`: $p_g = p_a - p_{\text{ref}}$,
  - `p_gauge.absolute(p_ref) -> Result<AbsolutePressure, PressureError>`: $p_a = p_g + p_{\text{ref}}$, checking $p_a \ge 0$ and finiteness.
  - Round-trip law: For any valid $p_a, p_{\text{ref}} \ge 0$, `(p_a.gauge(p_ref)).absolute(p_ref) == Ok(p_a)` (up to floating-point rounding of $p_a - p_{\text{ref}} + p_{\text{ref}}$).

---

## 3. Exact Base-10 Prefix Scaling, `Reading<Q, S>`, and Representation Soundness

### 3.1 Exact Power-of-Ten Representation in IEEE-754 `f64`

**Lemma 3.1 (Exact Decimal Powers in `binary64`).** *In IEEE-754 `f64` (53-bit significand), $10^k$ is representable with zero rounding error if and only if $0 \le k \le 22$. For every integer $k \ge 1$, the negative power $10^{-k} = 2^{-k} \cdot 5^{-k}$ has an infinite non-terminating binary expansion and is never exact in binary floating point.*

*Proof.* Write $10^k = 2^k \cdot 5^k$. Because the factor $2^k$ only adjusts the binary exponent (which holds up to $2^{1023}$), $10^k$ is exact iff the odd integer $5^k$ fits in 53 bits, i.e. $5^k < 2^{53} = 9{,}007{,}199{,}254{,}740{,}992$. Direct check:

$$5^{22} = 2{,}384{,}185{,}791{,}015{,}625 < 2^{53} < 11{,}920{,}928{,}955{,}078{,}125 = 5^{23}.$$

Conversely, for $k \ge 1$, $5^k \nmid 2^m$ for any $m \ge 0$, so $10^{-k}$ has no finite dyadic representation. $\blacksquare$

**Consequence in `thaum-core` (`crates/thaum-core/src/unit.rs`, `unit/scale.rs`, `unit/spec.rs`, `si.rs`):**
- Multiplying by a rounded reciprocal `x * 1e-3` can differ by $1\,\mathrm{ULP}$ from the correctly rounded IEEE-754 quotient `x / 1000.0` (which is exact to $0.5\,\mathrm{ULP}$ because $1000.0 = 10^3$ is exact).
- `pow10_exact(exp: u8)` provides exact `f64` constants for $10^1, \dots, 10^{22}$, and `inv_scale_for_exact_pow10(pow10: i16)` maps every sub-unit decimal exponent $-22 \le \text{pow10} \le -1$ to `Some(10^{-pow10})`.
- Every unit's conversion is represented as `LinearScale`:
  ```rust
  pub enum LinearScale {
      Multiply(f64), // raw * factor -> SI
      Divide(f64),   // raw / divisor -> SI  (exact decimal denominator)
  }
  ```
- Inversion `LinearScale::inverse` swaps `Multiply(f) <-> Divide(f)` without ever computing a rounded `1.0 / f`.
- `combine_scales` (`crates/thaum-core/src/unit.rs`) preserves exact power-of-10 divisors across products and quotients of units (`Compound<L, R, DIVIDE>`) and runtime parsing (`crates/thaum-core/src/si.rs::resolve_base`), using `exact_pow10_product` and `exact_pow10_quotient` whenever the combined exponent remains in $[-22, -1]$.
- **Overflow/underflow-safe scale-to-scale conversion (`LinearScale::convert_to`):**
  1. If `self == target`, returns `value` bit-for-bit untouched (preserving `-0.0`, subnormals, and extreme magnitudes).
  2. If both scales are exact powers of 10 (`is_exact_pow10_f64`), common powers cancel in one operation (e.g., $\mathrm{km} \to \mathrm{Mm}$ divides by $1000$ directly without overflowing meters).
  3. If the intermediate SI value `si = self.apply(value)` overflows or becomes subnormal while `value` is finite and nonzero, `convert_to` falls back to `broomstick_core::Scaled<f64>` wide-exponent arithmetic (`apply_wide`), separating significand and extended exponent until the final rounding step.
- **Exact deferred rational metadata (`crates/thaum-core/src/exact.rs`):** Under feature `exact`, `exact::Scale { n: u128, d: u128, decimal: i16, pi: i16 }` stores exact unit definitions of the form

  $$s = \frac{n}{d} \cdot 10^{\text{decimal}} \cdot \pi^{\text{pi}}$$

  with overflow-checked `combine`, `power`, and `shifted` (using $\gcd$ cancellation before multiplying `u128` numerators/denominators), so `thaum-interval`'s `CertifiedUnit` can enclose conversions with directed rounding rather than inheriting `f64` scale roundoff.

### 3.2 Lossless Raw Storage in `Reading<Q, S>`

**Implementation:** `crates/thaum-core/src/reading.rs`, `reading/arithmetic.rs`, `reading/temperature.rs`, `unit/spec.rs`.

```rust
#[repr(transparent)]
pub struct Reading<Q: ReadingQuantity, S> {
    raw: Q::Raw,
    scale: PhantomData<fn() -> S>,
}
```

- **Zero-overhead static scale witness:** For linear quantities, `S: StaticUnit` (`Named<E>` or `Compound<L, R, DIVIDE>`) is zero-sized and carries its conversion exclusively in types (`S::SPEC`). Erased runtime scales (`RuntimeScale`, `Defined<'a>`) do not implement `StaticUnit`, so `meter.erase().reading(2.0)` fails to compile. For temperature points, `S: TemperatureScale` encodes the point unit and its associated difference scale `S::Difference: StaticUnit`.
- **Avoidance of intermediate SI quantization:** `millimeter.reading(86.0)` stores the exact bit pattern `86.0` (including the sign of zero) without multiplying by `1e-3` (which in `f32` or `f64` would round `86.0 / 1000.0 = 0.086` to a binary approximation).
  - Same-scale `+`, `-`, `Neg`, `min`, `max`, `clamp`, and `Accumulable` / `Iterator::sum` (`Neumaier`) execute directly on `raw` with zero scaling error.
  - Cross-scale `Reading::in_unit` and `Reading::convert_to` call `LinearScale::convert_to` (or `AffineScale::convert_to` for `Reading<Temperature<F>, S>`), avoiding intermediate `f32` SI quantization and preserving exact bits on identical scales.
  - Products and quotients (`Reading<A, L> * Reading<B, R>` and `/`) retain the compound scale when `Unit<A, L> * Unit<B, R>` yields a `Unit<Q, S>`, or use wide-exponent `Scaled<f64>` arithmetic (`ProductResult` / `QuotientResult` in `reading/arithmetic.rs`) when units cancel to `Number<P>`, preventing spurious intermediate overflow.
  - Checked conversion helpers (`try_into_quantity`, `try_convert_to`, `try_reading_from`) reject non-finite inputs (`ReadingError::NonFinite`), overflow (`ReadingError::Overflow`), and nonzero-to-zero underflow (`ReadingError::Underflow`), with `ReadingError::check_affine` explicitly allowing nonzero-to-zero maps across shifted temperature origins (e.g., $273.15\,\mathrm{K} \mapsto 0\,^\circ\mathrm{C}$).

### 3.3 Representation and Memory-Layout Soundness (`PhysicalQuantity` and `ScalarStorage`)

**Implementation:** `crates/thaum-core/src/physical_quantity.rs`, `crates/thaum-core/src/quantity/parametric/scalar_impls.rs`.

Zero-copy interoperation between typed quantity slices/boxes/views and raw numeric buffers (`&[T]`, `&mut [T]`, `Box<[T]>`, `MatrixView`, `VectorView`) relies on two sealed `unsafe` traits:

1. **`unsafe trait PhysicalQuantity<T: Arithmetic>: sealed::Sealed + Copy + 'static`**
   - Implemented exclusively for `f32`, `f64`, `Number<f32>`, `Number<f64>`, `Quantity<K, f32>`, `Quantity<K, f64>` (for `K: BuiltinLinearKind`), `Complex<Q>` (for `Q: PhysicalQuantity<f32>` or `PhysicalQuantity<f64>`).
   - Guarantees bidirectional layout equivalence, canonical SI bit semantics, and linear scalar field correspondence.
2. **`unsafe trait ScalarStorage<T: Arithmetic>: storage::Sealed<T> + Copy + 'static`**
   - Governs **memory layout only**, not algebraic linearity.
   - Implemented for every `Q: PhysicalQuantity<T>` **plus** `Temperature<f32>` and `Temperature<f64>`.

**Theorem 3.2 (Soundness of Zero-Copy Reinterpretation Casts).** *Every slice, box, and strided-view reinterpretation in `ScalarStorage<T>` (`scalars`, `scalars_mut`, `from_scalars`, `from_scalars_mut`, `into_scalar_box`, `from_scalar_box`, `scalar_view`, `scalar_view_mut`, `scalar_vector_view`, `scalar_vector_view_mut`) is free of Undefined Behavior under Rust's memory and Stacked/Tree Borrows models.*

*Proof.* Four soundness obligations must hold for a bidirectional pointer cast between `Self` and `T`:
1. **Identical size and alignment:**
   - `Quantity<K, R>`, `Number<R>`, and `Temperature<R>` are all annotated `#[repr(transparent)]` over a single field of type `R` plus at most one zero-sized 1-aligned `PhantomData<fn() -> K>`. By the Rust Reference's `repr(transparent)` guarantee, each has the exact size, alignment, and ABI of `R`.
   - `Complex<Q>` (`broomstick_complex::Complex`) is `#[repr(C)] struct Complex<Q> { pub re: Q, pub im: Q }`. Because `Q` has the exact size and alignment of `f32` (resp. `f64`), `Complex<Q>` has the exact size, alignment, field offsets, and padding (none) of `Complex<f32>` (resp. `Complex<f64>`).
   - Every method of `ScalarStorage<T>` forces evaluation of the compile-time witness
     ```rust
     const ASSERT_LAYOUT: () = {
         assert!(core::mem::size_of::<Self>() == core::mem::size_of::<T>());
         assert!(core::mem::align_of::<Self>() == core::mem::align_of::<T>());
     };
     ```
     and `PhysicalQuantity::into_field` carries an identical `const` block assertion.
2. **Bidirectional bit validity (no niche or value invariant):**
   - For every implementor (`f32`, `f64`, `Number<F>`, `Quantity<K, F>`, `Temperature<F>`, `Complex<Q>`), every bit pattern of `T` — including `-0.0`, subnormals, infinities, and arbitrary NaN payloads — is a valid value of `Self`, and conversely. No normalization or range invariant is assumed by `Self`.
3. **Aliasing, lifetime, provenance, and drop safety:**
   - Slice casts (`from_raw_parts` / `from_raw_parts_mut`) tie the returned borrow's lifetime directly to the input borrow, preserving shared/exclusive aliasing discipline and pointer provenance.
   - `into_scalar_box` / `from_scalar_box` transfer ownership of `Box<[Self]>` $\leftrightarrow$ `Box<[T]>` via `Box::into_raw` / `Box::from_raw` with identical global-allocator `Layout` (`size_of`, `align_of`, and slice length preserved) and trivial `Copy` elements (no custom `Drop`).
   - Strided views (`MatrixView::cast::<T>`, `VectorView::cast::<T>`) preserve stride geometry and borrow exclusivity identically.
4. **Sealed exclusion of invariant-bearing types:**
   - Because `storage::Sealed<T>` and `physical_quantity::sealed::Sealed` are crate-private, external crates cannot forge unsafe implementations.
   - **`Enclosure<Q>` is deliberately excluded:** `Enclosure<Q>` (`crates/thaum-interval/src/lib.rs`) is `#[repr(transparent)]` over `broomstick_interval::Interval<Q::Scalar>`, which stores two endpoints plus empty-set state (width $2\times$ a scalar, and carries strict validity invariants: no NaN endpoints, `lo <= hi`, no infinite point `[+inf, +inf]`). Reinterpreting `&mut [f64]` as `&mut [Enclosure<Q>]` would violate both layout size and interval invariants.
   - **`AbsolutePressure<F>` and `GaugePressure<F>` are deliberately excluded:** `AbsolutePressure<F>` enforces $p \ge 0$ and finiteness, and `GaugePressure<F>` enforces finiteness; allowing `&mut [f64]` aliasing via `ScalarStorage` would let callers write negative or NaN values without passing through `AbsolutePressure::new` / `GaugePressure::new`. $\blacksquare$

---

## 4. Verification Cross-References

| Invariant / Proof Obligation | Verification Artifact | Scope Covered |
| :--- | :--- | :--- |
| Dimensional mismatches, nominal kind separation (`Gy`/`Sv`, `Hz`/`Bq`, `J`/`N·m`, `Force * Length`), affine torsor exclusions (`Temperature + Temperature`, `thaum-simd` reductions, `Point3 + Point3`, `Gauge + Absolute`, `Absolute + Absolute`), frame safety, precision isolation, spectral/log safety | `tests/compile_fail/safety_matrix.md` | Exhaustive `compile_fail` matrix with pinned `rustc` diagnostic codes (`E0308`, `E0369`, `E0277`) across all 6 safety domains |
| SI 2019 exact defining constants, CODATA 2022 measured & derived constants, WGS 84, IAU 2015 provenance metadata, typed electromagnetic & quantum identities | `tests/codata_si_audit.rs` | Bit-exact IEEE-754 `f64`/`f32` verification, `ConstantMetadata::describes`/`standard_uncertainty` kind & precision isolation, typed dimensional identity audits |
| Independent 80-digit `Decimal` verification of `crates/thaum-core/src/constants.rs` | `scripts/verify_codata_2022.py` | Parses Rust source directly, audits all 5 collections against BIPM SI 2019 / NIST CODATA 2022 / NGA WGS 84 / IAU 2015 with $\le 1$–$2\,\mathrm{ULP}$ bounds |
| Memory layout, provenance, NaN-payload / `-0.0` round-trips, `Box<[T]>` ownership transfers, empty slices, strided `MatrixView`/`VectorView` casts, `Complex<Voltage>` casts | `tests/scalar_storage.rs` | Verified under Miri for Stacked/Tree Borrows soundness across `f32`, `f64`, `Number`, `Length`, `Temperature`, and `Complex<Voltage>` |
| Generated exhaustive catalog parser vs unit-constant cross-checks (`f32` and `f64`) | `crates/thaum-core/build/generate.rs` (`OUT_DIR/si_tests.rs`) | Every SI and imperial unit export, prefix combination, alias, and `exact::Scale` definition |
