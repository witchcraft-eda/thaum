//! Integration tests for norms.

use thaum_arrays::f64::*;

#[test]
fn fixed_and_dynamic_norms_agree_on_non_finite_components() {
    for values in [[f64::NAN, f64::INFINITY], [f64::INFINITY, f64::NAN]] {
        let fixed = values * meter;
        let dynamic = DynamicVector::from_vec(values.map(|v| v * meter).to_vec());
        assert!(fixed.norm().in_unit(meter).is_nan());
        assert!(dynamic.view().norm().in_unit(meter).is_nan());
    }
}
