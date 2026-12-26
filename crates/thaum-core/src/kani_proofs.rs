//! Formal verification proof harnesses checked under Kani (`#[cfg(kani)]`).
//!
//! Covers core algebraic, scaling, affine-torsor, domain-boundary, and dynamic-dimension
//! safety invariants of `thaum-core` using `#![forbid(unsafe_code)]`-compatible code.

#[cfg(feature = "alloc")]
use crate::DynQuantity;
use crate::dbu::{DbuBox, DbuCoord, DbuError, DbuLength, DbuScale};
#[cfg(feature = "alloc")]
use crate::dimension::Dimension;
use crate::f64::{
    AbsolutePressure, Pressure, PressureDifference, Temperature, TemperatureDifference,
};
use crate::unit::pow10_exact;
use crate::{Coordinate, Magnitude, Rounding, SiPrefix};

#[cfg(feature = "alloc")]
fn symbolic_bounded_dimension() -> Dimension {
    let mut exponents = [0_i16; 8];

    for slot in &mut exponents {
        let e: i8 = kani::any();

        kani::assume((-16..=16).contains(&e));

        *slot = i16::from(e);
    }

    Dimension::from_exponents(exponents)
}

/// Prove that `Dimension` satisfies the free abelian group laws (identity, commutativity,
/// associativity, inverse, and division cancellation) for all bounded exponent 8-tuples.
#[cfg(feature = "alloc")]
#[kani::proof]
fn dimension_abelian_group_laws() {
    let a = symbolic_bounded_dimension();
    let b = symbolic_bounded_dimension();
    let c = symbolic_bounded_dimension();

    assert_eq!(Dimension::from_exponents(a.to_exponents()), a);

    // Identity law.
    assert_eq!(a.product(Dimension::DIMENSIONLESS), Ok(a));
    assert_eq!(Dimension::DIMENSIONLESS.product(a), Ok(a));

    // Commutativity.
    let ab = a.product(b).expect("bounded product cannot overflow");
    let ba = b.product(a).expect("bounded product cannot overflow");

    assert_eq!(ab, ba);

    // Associativity.
    let bc = b.product(c).expect("bounded product cannot overflow");
    let ab_c = ab.product(c).expect("bounded product cannot overflow");
    let a_bc = a.product(bc).expect("bounded product cannot overflow");

    assert_eq!(ab_c, a_bc);

    // Additive inverse of exponents (multiplicative inverse of dimension).
    let inv_a = a.power(-1).expect("bounded inverse cannot overflow");

    assert_eq!(a.product(inv_a), Ok(Dimension::DIMENSIONLESS));
    assert_eq!(inv_a.product(a), Ok(Dimension::DIMENSIONLESS));

    // Division cancellation: (a / b) * b == a, (a * b) / b == a, and a / b == a * b^-1.
    let a_div_b = a.combine(b, -1).expect("bounded quotient cannot overflow");
    let inv_b = b.power(-1).expect("bounded inverse cannot overflow");

    assert_eq!(a_div_b.product(b), Ok(a));
    assert_eq!(ab.combine(b, -1), Ok(a));
    assert_eq!(a.product(inv_b), Ok(a_div_b));
}

/// Prove that every entry in `SiPrefix::ALL` has a strictly positive finite scaling factor,
/// exact symmetric negative-exponent pairing across `SiPrefix::ALL`, and exact `pow10_exact`
/// base-10 scaling for all exponents within IEEE-754 `f64`'s exact power-of-ten range `|e| <= 22`.
#[kani::proof]
fn si_prefix_exact_power_of_ten_invariants() {
    let idx: usize = kani::any();

    kani::assume(idx < SiPrefix::ALL.len());

    let prefix = SiPrefix::ALL[idx];
    let mirror = SiPrefix::ALL[SiPrefix::ALL.len() - 1 - idx];

    let exp = prefix.exponent();
    let mirror_exp = mirror.exponent();

    assert!(exp != 0);
    assert!((-30..=30).contains(&exp));
    assert_eq!(exp, -mirror_exp);

    let factor = prefix.factor();
    let to_base_one = prefix.to_base(1.0);
    let from_base_one = prefix.from_base(1.0);

    assert!(factor.is_finite() && factor > 0.0);
    assert!(to_base_one.is_finite() && to_base_one > 0.0);
    assert!(from_base_one.is_finite() && from_base_one > 0.0);
    assert_eq!(prefix.to_base(0.0), 0.0);
    assert_eq!(prefix.from_base(0.0), 0.0);

    let abs_exp = exp.unsigned_abs();

    if abs_exp <= 22 {
        let exact_pow = pow10_exact(abs_exp).expect("10^|e| is exact in f64 for |e| <= 22");

        assert!(exact_pow.is_finite() && exact_pow > 0.0);

        if exp > 0 {
            assert_eq!(factor, exact_pow);
            assert_eq!(to_base_one, exact_pow);
            assert_eq!(mirror.from_base(1.0), exact_pow);
        } else {
            assert_eq!(from_base_one, exact_pow);
            assert_eq!(mirror.to_base(1.0), exact_pow);
        }

        assert_eq!(to_base_one, mirror.from_base(1.0));
        assert_eq!(from_base_one, mirror.to_base(1.0));
    } else {
        assert!(pow10_exact(abs_exp).is_none());
    }
}

/// Prove affine torsor invariants for `Temperature`:
/// - zero-translation identity (`t + 0 == t`, `t - t == 0`),
/// - `(t + dt) - t` preserves finiteness and matches `dt` within `1e-9` relative error on
///   physically bounded Kelvin points and well-conditioned temperature differences,
/// - `Temperature::from_kelvin` preserves IEEE-754 bits transparently while
///   `Temperature::ensure_within(Temperature::ABSOLUTE_ZERO..)` rejects all NaN and negative
///   Kelvin values and `is_finite` matches the backing scalar.
#[kani::proof]
fn temperature_affine_torsor_invariants() {
    let t_k: f64 = kani::any();
    let dt_k: f64 = kani::any();

    kani::assume(t_k.is_finite() && (0.0..=1.0e4).contains(&t_k));
    kani::assume(dt_k.is_finite());

    let abs_dt = Magnitude::abs(dt_k);

    kani::assume((1.0e-2..=1.0e4).contains(&abs_dt));

    let t = Temperature::from_kelvin(t_k);
    let dt = TemperatureDifference::from_si(dt_k);

    // Zero-difference torsor identity.
    assert_eq!(t + TemperatureDifference::ZERO, t);
    assert_eq!(t - t, TemperatureDifference::ZERO);

    // Translation and inverse difference round-trip.
    let shifted = t + dt;
    let recovered = shifted - t;
    let recovered_k = recovered.into_si();

    assert!(shifted.is_finite());
    assert!(recovered.is_finite());

    let abs_err = Magnitude::abs(recovered_k - dt_k);

    assert!(abs_err <= 1.0e-9 * abs_dt);

    // Bit-preserving constructor and physical domain guard rejecting NaN and negative Kelvin.
    let raw_k: f64 = kani::any();
    let raw_t = Temperature::from_kelvin(raw_k);

    assert_eq!(raw_t.as_kelvin().to_bits(), raw_k.to_bits());
    assert_eq!(raw_t.is_finite(), raw_k.is_finite());
    assert_eq!(raw_t.is_nan(), raw_k.is_nan());

    let physical_check = raw_t.ensure_within(Temperature::ABSOLUTE_ZERO..);

    if raw_k.is_nan() || raw_k < 0.0 {
        assert!(physical_check.is_err());
    } else {
        assert!(physical_check.is_ok());
    }
}

/// Prove that `AbsolutePressure::new` succeeds if and only if the input pressure is finite and
/// non-negative (`p.is_finite() && p >= 0.0`), and that `AbsolutePressure::checked_add` enforces
/// the exact same vacuum non-negativity invariant on shifted pressures.
#[kani::proof]
fn absolute_pressure_non_negative_invariant() {
    let p_pa: f64 = kani::any();
    let dp_pa: f64 = kani::any();

    let p = Pressure::from_si(p_pa);
    let constructed = AbsolutePressure::new(p);

    if p_pa.is_finite() && p_pa >= 0.0 {
        let abs_p = constructed.expect("finite non-negative pressure must construct");

        assert!(abs_p.is_finite());
        assert!(abs_p.pressure().into_si() >= 0.0);
        assert_eq!(abs_p.pressure().into_si().to_bits(), p_pa.to_bits());

        let dp = PressureDifference::from_si(dp_pa);
        let shifted = abs_p.checked_add(dp);
        let sum = p_pa + dp_pa;

        if sum.is_finite() && sum >= 0.0 {
            let shifted_p = shifted.expect("finite non-negative shifted pressure must succeed");

            assert!(shifted_p.is_finite());
            assert!(shifted_p.pressure().into_si() >= 0.0);
        } else {
            assert!(shifted.is_err());
        }
    } else {
        assert!(constructed.is_err());
    }
}

/// Prove that `DynQuantity::try_add` succeeds if and only if both linear operands have equal
/// physical `Dimension`, preserves that dimension on success, and computes the exact SI sum.
#[cfg(feature = "alloc")]
#[kani::proof]
fn dyn_quantity_dimension_safety() {
    let lhs_dim = symbolic_bounded_dimension();
    let rhs_dim = symbolic_bounded_dimension();

    let lhs_si: f64 = kani::any();
    let rhs_si: f64 = kani::any();

    kani::assume(lhs_si.is_finite() && rhs_si.is_finite());

    let lhs = DynQuantity::from_si(lhs_si, lhs_dim);
    let rhs = DynQuantity::from_si(rhs_si, rhs_dim);

    let sum_result = lhs.try_add(&rhs);

    if lhs_dim == rhs_dim {
        let sum = sum_result.expect("matching dimensions must add cleanly");

        assert_eq!(sum.dimension(), lhs.dimension());
        assert_eq!(sum.dimension(), rhs.dimension());
        assert_eq!(sum.kind(), None);
        assert_eq!(sum.si(), lhs_si + rhs_si);
    } else {
        assert!(sum_result.is_err());
    }
}

/// Prove zero-drift `DbuLength <-> f64::Length` round-trips, exact `NANOMETER <-> PICOMETER`
/// rescaling identity, and non-wrapping checked integer arithmetic across the full `i64` domain
/// (including `i64::MIN` and `i64::MAX` boundaries).
#[kani::proof]
fn dbu_length_roundtrip_and_checked_arithmetic() {
    let scale = DbuScale::NANOMETER;

    let ticks: i64 = kani::any();

    kani::assume((-1_000_000_000..=1_000_000_000).contains(&ticks));

    let len = DbuLength::new(ticks, scale);

    assert_eq!(
        DbuLength::from_length_rounded(len.to_length(), scale, Rounding::Nearest),
        Ok(len)
    );

    let in_pm = len
        .rescale_exact(DbuScale::PICOMETER)
        .expect("bounded nm ticks must rescale losslessly to pm");

    assert_eq!(in_pm.ticks(), ticks * 1_000);
    assert_eq!(in_pm.rescale_exact(DbuScale::NANOMETER), Ok(len));

    let a_ticks: i64 = kani::any();
    let b_ticks: i64 = kani::any();

    let a = DbuLength::new(a_ticks, scale);
    let b = DbuLength::new(b_ticks, scale);

    let exact_sum = i128::from(a_ticks) + i128::from(b_ticks);

    match a.checked_add(b) {
        Ok(sum) => assert_eq!(i128::from(sum.ticks()), exact_sum),
        Err(DbuError::Overflow) => assert!(i64::try_from(exact_sum).is_err()),
        Err(_) => panic!("same-scale checked_add can only fail with Overflow"),
    }

    let exact_diff = i128::from(a_ticks) - i128::from(b_ticks);

    match a.checked_sub(b) {
        Ok(diff) => assert_eq!(i128::from(diff.ticks()), exact_diff),
        Err(DbuError::Overflow) => assert!(i64::try_from(exact_diff).is_err()),
        Err(_) => panic!("same-scale checked_sub can only fail with Overflow"),
    }

    let exact_neg = -i128::from(a_ticks);

    match a.checked_neg() {
        Ok(neg) => assert_eq!(i128::from(neg.ticks()), exact_neg),
        Err(DbuError::Overflow) => assert_eq!(a_ticks, i64::MIN),
        Err(_) => panic!("checked_neg can only fail with Overflow"),
    }

    let min_len = DbuLength::new(i64::MIN, scale);
    let max_len = DbuLength::new(i64::MAX, scale);
    let one = DbuLength::new(1, scale);

    assert_eq!(max_len.checked_add(one), Err(DbuError::Overflow));
    assert_eq!(min_len.checked_sub(one), Err(DbuError::Overflow));
    assert_eq!(min_len.checked_neg(), Err(DbuError::Overflow));
    assert_eq!(min_len.checked_abs(), Err(DbuError::Overflow));
    assert_eq!(
        max_len.rescale_exact(DbuScale::PICOMETER),
        Err(DbuError::Overflow)
    );

    let max_area = max_len
        .checked_area(max_len)
        .expect("i64::MAX * i64::MAX must fit in i128 DbuArea");

    assert_eq!(
        max_area.ticks_sq(),
        i128::from(i64::MAX) * i128::from(i64::MAX)
    );
}

/// Prove exact `i128` `orient2d_exact` antisymmetry and degeneracy for bounded `DbuCoord` triples,
/// plus `DbuBox` corner containment, non-negative dimensions, and `DbuArea` consistency.
#[kani::proof]
fn dbu_orient2d_antisymmetry_and_box_invariants() {
    const BOUND: i64 = 1_000_000_000_000;

    let scale = DbuScale::NANOMETER;

    let ax: i64 = kani::any();
    let ay: i64 = kani::any();
    let bx: i64 = kani::any();
    let by: i64 = kani::any();
    let cx: i64 = kani::any();
    let cy: i64 = kani::any();

    kani::assume((-BOUND..=BOUND).contains(&ax));
    kani::assume((-BOUND..=BOUND).contains(&ay));
    kani::assume((-BOUND..=BOUND).contains(&bx));
    kani::assume((-BOUND..=BOUND).contains(&by));
    kani::assume((-BOUND..=BOUND).contains(&cx));
    kani::assume((-BOUND..=BOUND).contains(&cy));

    let a = DbuCoord::new(ax, ay, scale);
    let b = DbuCoord::new(bx, by, scale);
    let c = DbuCoord::new(cx, cy, scale);

    let o_abc = DbuCoord::orient2d_exact(a, b, c)
        .expect("bounded coordinates cannot overflow i128 orient2d");
    let o_acb = DbuCoord::orient2d_exact(a, c, b)
        .expect("bounded coordinates cannot overflow i128 orient2d");
    let o_abb = DbuCoord::orient2d_exact(a, b, b).expect("degenerate orient2d cannot overflow");

    assert_eq!(o_abc, -o_acb);
    assert_eq!(o_abb, 0);

    let min_x = ax.min(bx);
    let max_x = ax.max(bx);
    let min_y = ay.min(by);
    let max_y = ay.max(by);

    let min_pt = DbuCoord::new(min_x, min_y, scale);
    let max_pt = DbuCoord::new(max_x, max_y, scale);

    let bbox = DbuBox::new(min_pt, max_pt).expect("ordered corners form a valid DbuBox");

    assert_eq!(bbox.contains(min_pt), Ok(true));
    assert_eq!(bbox.contains(max_pt), Ok(true));
    assert_eq!(bbox.contains(a), Ok(true));
    assert_eq!(bbox.contains(b), Ok(true));

    let w = bbox.width().expect("bounded box width fits in i64");
    let h = bbox.height().expect("bounded box height fits in i64");
    let area = bbox.area().expect("bounded box area fits in i128");

    assert!(w.ticks() >= 0);
    assert!(h.ticks() >= 0);
    assert_eq!(w.checked_area(h), Ok(area));
    assert!(area.ticks_sq() >= 0);

    if min_x < max_x {
        assert_eq!(
            DbuBox::from_coords(max_x, min_y, min_x, max_y, scale),
            Err(DbuError::InvalidBounds)
        );
    }
}
