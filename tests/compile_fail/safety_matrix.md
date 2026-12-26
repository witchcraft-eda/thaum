# Compile-Fail Type-Safety Matrix

Systematic verification of `thaum`'s compile-time physical, affine, coordinate-frame, precision, and signal-processing invariants through the public `thaum::*` facade. Every snippet sets up valid inputs, specifies the expected compiler diagnostic code, and contains a single illegal operation that must be rejected by the compiler.

## 1. Dimensional Mismatches

Adding `Length` and `Time` is rejected:

```compile_fail,E0308
use thaum::f64::*;

let length: Length = 2.0 * meter;
let duration: Time = 3.0 * second;
let _ = length + duration;
```

Adding `Voltage` and `Current` is rejected:

```compile_fail,E0308
use thaum::f64::*;

let potential: Voltage = 5.0 * volt;
let flow: Current = 2.0 * ampere;
let _ = potential + flow;
```

Adding `Force` and `Energy` is rejected:

```compile_fail,E0308
use thaum::f64::*;

let load: Force = 10.0 * newton;
let work: Energy = 20.0 * joule;
let _ = load + work;
```

Assigning `Time` to `Length` is rejected:

```compile_fail,E0308
use thaum::f64::*;

let duration: Time = 4.0 * second;
let _distance: Length = duration;
```

## 2. Nominal Kind Separation

Adding `Gray` (`AbsorbedDose`) and `Sievert` (`EquivalentDose`) is rejected despite identical SI dimensions (`m²/s²`):

```compile_fail,E0308
use thaum::f64::*;

let absorbed: AbsorbedDose = 1.0 * gray;
let equivalent: EquivalentDose = 1.0 * sievert;
let _ = absorbed + equivalent;
```

Adding `Hertz` (`Frequency`) and `Becquerel` (`Activity`) is rejected despite identical SI dimensions (`s⁻¹`):

```compile_fail,E0308
use thaum::f64::*;

let freq: Frequency = 50.0 * hertz;
let activity: Activity = 50.0 * becquerel;
let _ = freq + activity;
```

Adding `Energy` and `Torque` is rejected despite identical SI dimensions (`kg·m²/s²`):

```compile_fail,E0308
use thaum::f64::*;

let work: Energy = 10.0 * joule;
let moment: Torque = 10.0 * newton_meter;
let _ = work + moment;
```

Multiplying scalar `Force` by `Length` directly into `Energy` is rejected because `N·m` is ambiguous between work and torque:

```compile_fail,E0369
use thaum::f64::*;

let force: Force = 10.0 * newton;
let lever: Length = 2.0 * meter;
let _work: Energy = force * lever;
```

Multiplying scalar `Force` by `Length` directly into `Torque` is rejected because `N·m` is ambiguous between work and torque:

```compile_fail,E0369
use thaum::f64::*;

let force: Force = 10.0 * newton;
let lever: Length = 2.0 * meter;
let _moment: Torque = force * lever;
```

## 3. Affine Torsor Safety

Adding two absolute temperature points is rejected:

```compile_fail,E0308
use thaum::f64::*;

let t1: Temperature = celsius.at(20.0);
let t2: Temperature = celsius.at(30.0);
let _ = t1 + t2;
```

Summing temperature points through `thaum::simd::sum_blocked_neumaier` is rejected:

```compile_fail,E0277
use thaum::f64::*;

let temps: [Temperature; 2] = [celsius.at(20.0), celsius.at(30.0)];
let _ = thaum::simd::sum_blocked_neumaier(&temps);
```

Computing prefix sums of temperature points through `thaum::simd::prefix_sum_into` is rejected:

```compile_fail,E0277
use thaum::f64::*;

let temps: [Temperature; 1] = [celsius.at(20.0)];
let mut out: [Temperature; 1] = [celsius.at(0.0)];
let _ = thaum::simd::prefix_sum_into(&temps, &mut out);
```

Adding two affine 3D points (`Point3 + Point3`) is rejected:

```compile_fail,E0308
use thaum::geometry::f64::*;

struct World;
impl Frame for World {}

let p1: Point3<World> = World::point([1.0, 2.0, 3.0] * meter);
let p2: Point3<World> = World::point([4.0, 5.0, 6.0] * meter);
let _ = p1 + p2;
```

Adding a `GaugePressure` and an `AbsolutePressure` is rejected:

```compile_fail,E0308
use thaum::f64::*;

let gauge: GaugePressure = GaugePressure::new(50_000.0 * pascal).unwrap();
let absolute: AbsolutePressure = AbsolutePressure::new(101_325.0 * pascal).unwrap();
let _ = gauge + absolute;
```

Adding two `AbsolutePressure` points is rejected:

```compile_fail,E0369
use thaum::f64::*;

let p1: AbsolutePressure = AbsolutePressure::new(101_325.0 * pascal).unwrap();
let p2: AbsolutePressure = AbsolutePressure::new(200_000.0 * pascal).unwrap();
let _ = p1 + p2;
```

## 4. Coordinate-Frame Safety

Adding vectors expressed in distinct frames (`FrameA` and `FrameB`) is rejected:

```compile_fail,E0308
use thaum::f64::*;

struct FrameA;
impl Frame for FrameA {}

struct FrameB;
impl Frame for FrameB {}

let a: Vector<Length, 3, FrameA> = FrameA::vector([1.0, 0.0, 0.0] * meter);
let b: Vector<Length, 3, FrameB> = FrameB::vector([0.0, 1.0, 0.0] * meter);
let _ = a + b;
```

Taking the dot product of vectors in distinct frames (`FrameA` and `FrameB`) is rejected:

```compile_fail,E0308
use thaum::f64::*;

struct FrameA;
impl Frame for FrameA {}

struct FrameB;
impl Frame for FrameB {}

let a: Vector<Length, 3, FrameA> = FrameA::vector([1.0, 2.0, 3.0] * meter);
let b: Vector<Length, 3, FrameB> = FrameB::vector([4.0, 5.0, 6.0] * meter);
let _ = a.dot(b);
```

Composing rotations with mismatched intermediate frames (`FrameRotation<FrameA, FrameB> * FrameRotation<FrameC, FrameD>`) is rejected:

```compile_fail,E0308
use thaum::geometry::f64::*;

struct FrameA;
struct FrameB;
struct FrameC;
struct FrameD;

let r_ab: FrameRotation<FrameA, FrameB> =
    FrameRotation::from_quaternion([1.0, 0.0, 0.0, 0.0]).unwrap();
let r_cd: FrameRotation<FrameC, FrameD> =
    FrameRotation::from_quaternion([1.0, 0.0, 0.0, 0.0]).unwrap();
let _ = r_ab * r_cd;
```

Applying `RigidTransform3<FrameA, FrameB>` to a `Point3<FrameC>` is rejected:

```compile_fail,E0308
use thaum::geometry::f64::*;

struct FrameA;
struct FrameB;
struct FrameC;
impl Frame for FrameB {}
impl Frame for FrameC {}

let rot: FrameRotation<FrameA, FrameB> =
    FrameRotation::from_quaternion([1.0, 0.0, 0.0, 0.0]).unwrap();
let pose: RigidTransform3<FrameA, FrameB> =
    RigidTransform3::from_parts(rot, FrameB::vector([1.0, 0.0, 0.0] * meter));
let point: Point3<FrameC> = FrameC::point([2.0, 3.0, 4.0] * meter);
let _ = pose.transform_point(point);
```

Subtracting points expressed in distinct frames (`Point3<FrameA> - Point3<FrameB>`) is rejected:

```compile_fail,E0308
use thaum::geometry::f64::*;

struct FrameA;
impl Frame for FrameA {}

struct FrameB;
impl Frame for FrameB {}

let a: Point3<FrameA> = FrameA::point([1.0, 0.0, 0.0] * meter);
let b: Point3<FrameB> = FrameB::point([0.0, 1.0, 0.0] * meter);
let _ = a - b;
```

## 5. Precision Isolation

Adding `thaum::f32::Length` and `thaum::f64::Length` is rejected:

```compile_fail,E0308
let single: thaum::f32::Length = 1.0_f32 * thaum::f32::meter;
let double: thaum::f64::Length = 1.0_f64 * thaum::f64::meter;
let _ = single + double;
```

Adding `Enclosure<thaum::f32::Length>` and `Enclosure<thaum::f64::Length>` is rejected:

```compile_fail,E0308
use thaum::interval::Enclosure;

let single: Enclosure<thaum::f32::Length> =
    Enclosure::point(1.0_f32 * thaum::f32::meter).unwrap();
let double: Enclosure<thaum::f64::Length> =
    Enclosure::point(1.0_f64 * thaum::f64::meter).unwrap();
let _ = single + double;
```

Constructing a `DynamicVector<thaum::f32::Voltage>` from `thaum::f64::Voltage` elements is rejected:

```compile_fail,E0308
use thaum::arrays::DynamicVector;

let v_f64: thaum::f64::Voltage = 3.3_f64 * thaum::f64::volt;
let _vec: DynamicVector<thaum::f32::Voltage> = DynamicVector::from(vec![v_f64]);
```

Accumulating a `DynamicVector<thaum::f64::Voltage>` into a `DynamicVector<thaum::f32::Voltage>` via `try_add_assign` is rejected:

```compile_fail,E0308
use thaum::arrays::DynamicVector;

let mut lhs: DynamicVector<thaum::f32::Voltage> =
    DynamicVector::from(vec![1.0_f32 * thaum::f32::volt]);
let rhs: DynamicVector<thaum::f64::Voltage> =
    DynamicVector::from(vec![2.0_f64 * thaum::f64::volt]);
let _ = lhs.try_add_assign(&rhs);
```

## 6. Signals & Spectral Safety

Adding two absolute power levels (`Dbm + Dbm`) is rejected:

```compile_fail,E0308
use thaum::signals::Dbm;

let p1 = Dbm::new(0.0);
let p2 = Dbm::new(0.0);
let _ = p1 + p2;
```

Adding incompatible logarithmic references (`Dbm + Dbv`) is rejected:

```compile_fail,E0308
use thaum::signals::{Dbm, Dbv};

let power_level = Dbm::new(0.0);
let voltage_level = Dbv::new(0.0);
let _ = power_level + voltage_level;
```

Adding amplitude spectral density (`VoltageNoiseDensity`, `V/√Hz`) and power spectral density (`VoltagePsd`, `V²/Hz`) is rejected:

```compile_fail,E0308
use thaum::signals::{VoltageNoiseDensity, VoltagePsd};

let asd = VoltageNoiseDensity::from_nv_per_rthz(1.0);
let psd = VoltagePsd::from_v2_per_hz(1e-18);
let _ = asd + psd;
```

Assigning `thaum::series::spectral::welch_psd` (`Trace<Frequency, VoltagePsd>`) to `Trace<Frequency, VoltageNoiseDensity>` is rejected:

```compile_fail,E0308
use thaum::f64::*;
use thaum::series::Trace;
use thaum::series::spectral::{WelchOptions, welch_psd};
use thaum::signals::VoltageNoiseDensity;

let times: Vec<Time> = (0..64).map(|i| (i as f64 / 1000.0) * second).collect();
let volts: Vec<Voltage> = vec![1.0 * volt; 64];
let trace = Trace::new(times, volts).unwrap();
let _wrong: Trace<Frequency, VoltageNoiseDensity> =
    welch_psd(&trace, WelchOptions::new(32)).unwrap();
```

Calling `thaum::series::spectral::rfft` on a spatial `Trace<Length, Voltage>` instead of a `Trace<Time, Voltage>` is rejected:

```compile_fail,E0308
use thaum::f64::*;
use thaum::series::Trace;
use thaum::series::spectral::rfft;

let positions: Vec<Length> = (0..16).map(|i| (i as f64) * millimeter).collect();
let volts: Vec<Voltage> = vec![1.0 * volt; 16];
let trace: Trace<Length, Voltage> = Trace::new(positions, volts).unwrap();
let _ = rfft(&trace);
```

## 7. SPICE / RF / IC Semiconductor & Engineering Pack Safety

Adding `SheetResistance` (`Ω/□`) and `Resistance` (`Ω`) is rejected:

```compile_fail,E0308
use thaum::f64::*;
use thaum::signals::SheetResistance;

let r_sq: SheetResistance = SheetResistance::from_ohms_per_square(100.0);
let r: Resistance = 50.0 * ohm;
let _ = r_sq + r;
```

Adding `GateCapPerWidth` (`fF/µm`) and `GmPerWidth` (`mS/mm`) is rejected:

```compile_fail,E0308
use thaum::signals::{GateCapPerWidth, GmPerWidth};

let cgg_w: GateCapPerWidth = GateCapPerWidth::from_ff_per_um(1.2);
let gm_w: GmPerWidth = GmPerWidth::from_ms_per_mm(600.0);
let _ = cgg_w + gm_w;
```

Adding `TransconductanceEfficiency` (`gₘ/I_D`, `V⁻¹`) and `Voltage` (`V`) is rejected:

```compile_fail,E0308
use thaum::f64::*;
use thaum::signals::TransconductanceEfficiency;

let gm_id: TransconductanceEfficiency = TransconductanceEfficiency::from_per_volt(15.0);
let v: Voltage = 1.0 * volt;
let _ = gm_id + v;
```

Adding phase-noise spectral density (`DbcPerHz`, `dBc/Hz`) and absolute power level (`Dbm`, `dBm`) is rejected:

```compile_fail,E0308
use thaum::signals::{DbcPerHz, Dbm};

let phase_noise: DbcPerHz = DbcPerHz::new(-120.0);
let power_level: Dbm = Dbm::new(0.0);
let _ = phase_noise + power_level;
```

Adding `DataSize` (`thaum::packs::information`) and `Length` is rejected:

```compile_fail,E0308
use thaum::f64::*;
use thaum::packs::information::DataSize;

let payload: DataSize = DataSize::from_kilobytes(4.0);
let distance: Length = 10.0 * meter;
let _ = payload + distance;
```

## 8. `SE(3)` Kinematics, Spatial Power & Dual Quaternions

Pairing a `SpatialForce<FrameA>` with a `SpatialVelocity<FrameB>` via `.power(...)` is rejected:

```compile_fail,E0308
use thaum::geometry::f64::*;

struct FrameA;
impl Frame for FrameA {}

struct FrameB;
impl Frame for FrameB {}

let wrench: SpatialForce<FrameA> = SpatialForce::new(
    FrameA::vector([10.0, 0.0, 0.0] * newton),
    FrameA::vector([0.0, 2.0, 0.0] * newton_meter),
);
let twist: SpatialVelocity<FrameB> = SpatialVelocity::new(
    FrameB::vector([3.0, 0.0, 0.0] * meter / second),
    FrameB::vector([0.0, 5.0, 0.0] * radian / second),
);
let _ = wrench.power(twist);
```

Composing dual quaternions with mismatched intermediate frames (`DualQuaternion<FrameA, FrameB> * DualQuaternion<FrameC, FrameD>`) is rejected:

```compile_fail,E0277
use thaum::geometry::f64::*;

struct FrameA;
struct FrameB;
struct FrameC;
struct FrameD;

let dq_ab: DualQuaternion<FrameA, FrameB> =
    DualQuaternion::from_real_dual([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]).unwrap();
let dq_cd: DualQuaternion<FrameC, FrameD> =
    DualQuaternion::from_real_dual([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]).unwrap();
let _ = dq_ab * dq_cd;
```

Applying `RigidTransform3<FrameA, FrameB>::transform_spatial_velocity` to a `SpatialVelocity<FrameC>` is rejected:

```compile_fail,E0308
use thaum::geometry::f64::*;

struct FrameA;
struct FrameB;
struct FrameC;
impl Frame for FrameB {}
impl Frame for FrameC {}

let rot: FrameRotation<FrameA, FrameB> =
    FrameRotation::from_quaternion([1.0, 0.0, 0.0, 0.0]).unwrap();
let pose: RigidTransform3<FrameA, FrameB> =
    RigidTransform3::from_parts(rot, FrameB::vector([1.0, 0.0, 0.0] * meter));
let twist: SpatialVelocity<FrameC> = SpatialVelocity::new(
    FrameC::vector([1.0, 0.0, 0.0] * meter / second),
    FrameC::vector([0.0, 0.0, 1.0] * radian / second),
);
let _ = pose.transform_spatial_velocity(twist);
```

## 9. Typed Continuum Meshes & Discrete Operators (`thaum::mesh`)

Passing nodal `Current` instead of `Voltage` to `grad_tetrahedral` (`MagneticFieldStrength`) and assigning the result to `Vec<Vector3<ElectricFieldStrength, World>>` is rejected:

```compile_fail,E0308
use thaum::geometry::f64::*;
use thaum::mesh::{RegionId, StructuredGrid3D, grad_tetrahedral};

struct World;
impl Frame for World {}

let grid = StructuredGrid3D::<World>::uniform(
    Point3::origin(),
    1.0 * meter,
    1.0 * meter,
    1.0 * meter,
    1,
    1,
    1,
)
.unwrap();
let mesh = grid.into_tetrahedral_mesh(RegionId(0));
let currents: Vec<Current> = vec![1.0 * ampere; mesh.vertex_count()];
let _wrong: Vec<Vector3<ElectricFieldStrength, World>> =
    grad_tetrahedral(&mesh, &currents).unwrap();
```

Constructing a `StructuredGrid3D<FrameA>` from a mismatched-frame origin `Point3<FrameB>` is rejected:

```compile_fail,E0308
use thaum::geometry::f64::*;
use thaum::mesh::StructuredGrid3D;

struct FrameA;
impl Frame for FrameA {}

struct FrameB;
impl Frame for FrameB {}

let origin: Point3<FrameB> = FrameB::point([0.0, 0.0, 0.0] * meter);
let _ = StructuredGrid3D::<FrameA>::uniform(
    origin,
    1.0 * meter,
    1.0 * meter,
    1.0 * meter,
    1,
    1,
    1,
);
```

Assigning `curl_tetrahedral` of `MagneticFieldStrength` (`CurrentDensity`) to `Vec<Vector3<ElectricFieldStrength, World>>` is rejected:

```compile_fail,E0308
use thaum::geometry::f64::*;
use thaum::mesh::{RegionId, StructuredGrid3D, curl_tetrahedral};

struct World;
impl Frame for World {}

let grid = StructuredGrid3D::<World>::uniform(
    Point3::origin(),
    1.0 * meter,
    1.0 * meter,
    1.0 * meter,
    1,
    1,
    1,
)
.unwrap();
let mesh = grid.into_tetrahedral_mesh(RegionId(0));
let h_field: Vec<Vector3<MagneticFieldStrength, World>> =
    vec![World::vector([1.0, 0.0, 0.0] * ampere_per_meter); mesh.vertex_count()];
let _wrong: Vec<Vector3<ElectricFieldStrength, World>> =
    curl_tetrahedral(&mesh, &h_field).unwrap();
```

## 10. Reverse AD & Taylor Model Safety

Adding `RevQuantity<Length>` and `RevQuantity<Time>` is rejected:

```compile_fail,E0308
use thaum::autodiff::{RevQuantity, TapeNode, TypedReverseTape};
use thaum::f64::*;

let mut nodes = [TapeNode::<f64>::empty(); 16];
let tape = TypedReverseTape::from_scratch(&mut nodes);
let length: RevQuantity<'_, '_, Length> = tape.var(2.0 * meter);
let duration: RevQuantity<'_, '_, Time> = tape.var(3.0 * second);
let _ = length + duration;
```

Adding `TypedTaylorModel<Length, Length, 5>` and `TypedTaylorModel<Length, Time, 5>` is rejected:

```compile_fail,E0308
use thaum::f64::*;
use thaum::interval::{Enclosure, TypedTaylorModel};

let domain = Enclosure::from_bounds(1.0 * meter, 2.0 * meter).unwrap();
let length: TypedTaylorModel<Length, Length, 5> = TypedTaylorModel::variable(domain).unwrap();
let duration: TypedTaylorModel<Length, Time, 5> =
    TypedTaylorModel::constant(1.0 * second).unwrap();
let _ = length + duration;
```

Adding `MultiTaylorModel<Voltage, 2>` and `MultiTaylorModel<Current, 2>` is rejected:

```compile_fail,E0308
use thaum::f64::*;
use thaum::interval::{Enclosure, MultiTaylorModel};

let voltage: MultiTaylorModel<Voltage, 2> =
    MultiTaylorModel::variable(0, Enclosure::from_bounds(4.9 * volt, 5.1 * volt).unwrap())
        .unwrap();
let current: MultiTaylorModel<Current, 2> =
    MultiTaylorModel::variable(1, Enclosure::from_bounds(0.9 * ampere, 1.1 * ampere).unwrap())
        .unwrap();
let _ = voltage + current;
```
