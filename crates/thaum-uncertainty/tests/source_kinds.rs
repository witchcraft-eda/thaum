//! Integration tests for source kinds.

use thaum::f64::*;
use thaum_uncertainty::{UncertaintyError, UncertaintyModel};

#[test]
fn typed_sources_and_constant_metadata_check_kind_before_binding() {
    let mut model = UncertaintyModel::new();
    let r = model.independent("R", 20.0 * ohm, 2.0 * ohm).unwrap();
    let id = r.sensitivities_si()[0].0;
    assert!(matches!(
        model.bind_source(2.0 * meter, id),
        Err(UncertaintyError::KindMismatch)
    ));
    assert_eq!(
        model
            .bind_source(3.0 * ohm, id)
            .unwrap()
            .try_standard_uncertainty(&model),
        Ok(2.0 * ohm)
    );
    let mass = constants::codata2022::info::electron_mass;
    assert!(mass.standard_uncertainty::<Length>().is_none());
    assert!(matches!(
        model.constant_from_metadata("x", 1.0 * meter, mass),
        Err(UncertaintyError::KindMismatch)
    ));
    assert_eq!(model.num_sources(), 1);

    let foreign = UncertaintyModel::new();
    assert_eq!(
        r.try_standard_uncertainty(&foreign),
        Err(UncertaintyError::UnknownSource)
    );
    assert_eq!(
        r.try_correlation(&foreign, &r),
        Err(UncertaintyError::UnknownSource)
    );
    let c = model
        .independent("constant", 1.0 * volt, 0.0 * volt)
        .unwrap();
    assert_eq!(r.try_correlation(&model, &c), Ok(None));
}

#[test]
fn heterogeneous_sources_retain_their_own_kinds() {
    let mut model = UncertaintyModel::new();
    let (a, b) = model
        .correlated_pair(
            "a",
            1.0 * meter,
            0.2 * meter,
            "b",
            2.0 * second,
            0.3 * second,
            0.5,
        )
        .unwrap();
    assert!(matches!(
        model.bind_source(a.nominal(), b.sensitivities_si()[0].0),
        Err(UncertaintyError::KindMismatch)
    ));
    let ids = model.correlated_sources(["x"], [[1.0]]).unwrap();
    assert!(matches!(
        model.bind_source(1.0 * meter, ids[0]),
        Err(UncertaintyError::UntypedSource)
    ));
    assert!(model.bind_source_si(1.0 * meter, ids[0]).is_ok());
}

#[cfg(target_pointer_width = "64")]
#[test]
fn oversized_covariance_views_are_rejected_before_copying() {
    use thaum_arrays::MatrixView;
    use thaum_uncertainty::CovarianceInput;

    let n = 1_usize << 30;
    let broadcast = MatrixView::from_strided(&[1.0], n, n, 0, 0).unwrap();
    assert_eq!(
        broadcast.extract_flat_si(n),
        Err(UncertaintyError::CovarianceAllocation { dimension: n })
    );
}
