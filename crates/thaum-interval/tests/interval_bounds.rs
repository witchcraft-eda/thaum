//! Integration tests for interval bounds.

use thaum::f64::*;
use thaum_interval::{Enclosure, EnclosureError, Interval, Split};

#[test]
fn debug_is_human_readable_and_display_is_wire_format() {
    let v = Enclosure::from_bounds(1.0 * volt, 2.0 * volt).unwrap();
    let dbg = format!("{v:?}");
    assert!(
        dbg.contains("voltage") && dbg.contains('V') && dbg.contains("1.0") && dbg.contains("2.0"),
        "got {dbg}"
    );
    let disp = v.to_string();
    assert!(disp.starts_with("enclosure/v1;voltage;64;"));
    assert_eq!(disp.parse::<Enclosure<Voltage>>().unwrap(), v);

    let empty = Enclosure::<Voltage>::empty();
    assert!(format!("{empty:?}").contains("empty"));
}

#[test]
fn interval_interop_and_bounds_helpers() {
    let enc = Enclosure::from_midpoint_radius(10.0 * volt, 0.5 * volt).unwrap();
    assert!(enc.contains(9.5 * volt));
    assert!(enc.contains(10.5 * volt));
    assert!(enc.radius().unwrap() >= 0.5 * volt);
    assert!(enc.radius().unwrap() <= 0.500001 * volt);

    assert_eq!(
        Enclosure::from_midpoint_radius(10.0 * volt, -1.0 * volt),
        Err(EnclosureError::ReversedBounds)
    );
    assert_eq!(
        Enclosure::from_midpoint_radius(f64::NAN * volt, 1.0 * volt),
        Err(EnclosureError::NaN)
    );

    let raw: Interval<f64> = enc.into_inner();
    assert_eq!(Enclosure::<Voltage>::from_interval(raw), enc);
    assert_eq!(Enclosure::<Voltage>::from(raw), enc);
    assert_eq!(enc.as_interval(), &raw);

    let crossing = Enclosure::from_bounds(-3.0 * volt, 5.0 * volt).unwrap();
    assert_eq!(crossing.mignitude(), Some(0.0 * volt));
    assert_eq!(crossing.magnitude(), Some(5.0 * volt));
    assert_eq!(
        crossing.abs(),
        Enclosure::from_bounds(0.0 * volt, 5.0 * volt).unwrap()
    );

    let negative = Enclosure::from_bounds(-5.0 * volt, -2.0 * volt).unwrap();
    assert_eq!(negative.mignitude(), Some(2.0 * volt));
    assert_eq!(negative.magnitude(), Some(5.0 * volt));
    assert_eq!(
        negative.abs(),
        Enclosure::from_bounds(2.0 * volt, 5.0 * volt).unwrap()
    );

    let a = Enclosure::from_bounds(1.0 * meter, 4.0 * meter).unwrap();
    let b = Enclosure::from_bounds(2.0 * meter, 3.0 * meter).unwrap();
    assert_eq!(
        a.min(b),
        Enclosure::from_bounds(1.0 * meter, 3.0 * meter).unwrap()
    );
    assert_eq!(
        a.max(b),
        Enclosure::from_bounds(2.0 * meter, 4.0 * meter).unwrap()
    );

    let hyp = Enclosure::point(3.0 * meter)
        .unwrap()
        .hypot(Enclosure::point(4.0 * meter).unwrap());
    assert!(hyp.contains(5.0 * meter));
}

#[test]
fn mul_add_recip_and_div_split() {
    let r = Enclosure::from_bounds(2.0 * ohm, 4.0 * ohm).unwrap();
    let i = Enclosure::from_bounds(1.0 * ampere, 2.0 * ampere).unwrap();
    let v0 = Enclosure::point(1.0 * volt).unwrap();
    let v: Enclosure<Voltage> = r.mul_add(i, v0);
    assert!(v.contains(3.0 * volt));
    assert!(v.contains(9.0 * volt));

    let g: Enclosure<ElectricalConductance> = r.recip().unwrap();
    assert!(g.contains(0.25 * siemens));
    assert!(g.contains(0.5 * siemens));

    let num = Enclosure::point(1.0 * volt).unwrap();
    let denom = Enclosure::from_bounds(-2.0 * ohm, 4.0 * ohm).unwrap();
    match num.div_split(denom) {
        Split::Two(left, right) => {
            assert!(left.contains(-0.5 * ampere));
            assert!(left.contains(-1e6 * ampere));
            assert!(right.contains(0.25 * ampere));
            assert!(right.contains(1e6 * ampere));
            assert!(!left.contains(0.0 * ampere));
            assert!(!right.contains(0.0 * ampere));
        }
        other => panic!("expected Split::Two, got {other:?}"),
    }
}

#[test]
fn elementary_functions_enclose_true_values() {
    let x = Enclosure::from_bounds(0.5_f64, 1.5_f64).unwrap();
    let ex = x.exp();
    assert!(ex.contains(0.5_f64.exp()));
    assert!(ex.contains(1.0_f64.exp()));
    assert!(ex.contains(1.5_f64.exp()));

    let lx = ex.ln().unwrap();
    assert!(lx.contains(0.5_f64));
    assert!(lx.contains(1.5_f64));
    assert_eq!(
        Enclosure::from_bounds(-1.0_f64, 1.0_f64).unwrap().ln(),
        Err(EnclosureError::OutsideDomain)
    );

    let angle = Enclosure::from_bounds(0.1 * radian, 0.5 * radian).unwrap();
    let t = angle.tan().unwrap();
    // Exact tan(0.1_f64) = 0.100334672085450550665... (note: platform libm tan(0.1) can be >1 ULP off!)
    assert!(t.contains(0.100_334_672_085_450_56_f64.into()));
    assert!(t.contains(0.25_f64.tan().into()));
    assert!(t.contains(0.546_302_489_843_790_5_f64.into()));

    let pole = Enclosure::from_bounds(1.0 * radian, 2.0 * radian).unwrap();
    assert_eq!(pole.tan(), Err(EnclosureError::OutsideDomain));

    let unit = Enclosure::from_bounds(0.0_f64, 1.0_f64).unwrap();
    let at = unit.atan_angle();
    assert!(at.contains(0.0 * radian));
    assert!(at.contains(45.0 * degree));

    let sq = Enclosure::from_bounds(-2.0_f64, 3.0_f64)
        .unwrap()
        .powi(2)
        .unwrap();
    assert_eq!(sq.lower(), Some(0.0));
    assert!(sq.contains(9.0));
}

#[test]
fn parse_bounds_equal_mixed_units_and_large_ratio() {
    let enc = Enclosure::<Length>::parse_bounds("100 cm", "1 m").unwrap();
    assert!(enc.contains(1.0 * meter));
    let reversed = Enclosure::<Length>::parse_bounds("100.0001 cm", "1 m");
    assert_eq!(reversed, Err(EnclosureError::ReversedBounds));
}

#[cfg(feature = "linalg")]
#[test]
fn krawczyk_equilibrates_poorly_scaled_systems_and_certifies_spectral_radius_below_one() {
    use thaum_arrays::{DynamicMatrix, DynamicVector};
    use thaum_interval::krawczyk_solve;

    // Badly scaled 2x2 matrix with 1e-8 and 1e8 rows/columns.
    let a = DynamicMatrix::from_row_major_vec(
        2,
        2,
        vec![
            Enclosure::from_bounds(0.999e-8_f64, 1.001e-8_f64).unwrap(),
            Enclosure::point(0.0_f64).unwrap(),
            Enclosure::point(1.0_f64).unwrap(),
            Enclosure::from_bounds(0.999e8_f64, 1.001e8_f64).unwrap(),
        ],
    )
    .unwrap();
    let b = DynamicVector::from(vec![
        Enclosure::point(2.0e-8_f64).unwrap(),
        Enclosure::point(2.0_f64 + 3.0e8_f64).unwrap(),
    ]);
    let sol = krawczyk_solve(a.view(), b.view()).unwrap();
    assert!(sol[0].contains(2.0));
    assert!(sol[1].contains(3.0));
}
