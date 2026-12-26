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
