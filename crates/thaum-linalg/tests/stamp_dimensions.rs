//! Integration tests for stamp dimensions.

#![cfg(feature = "sparse")]

use thaum::f64::*;
use thaum_linalg::{OperatorError, PartitionedSpace, TypedCoo};

#[test]
fn runtime_stamps_preserve_angle_dimensions() {
    for column_major in [false, true] {
        let mut input = PartitionedSpace::builder();
        input.push_block::<Time>("time", 1);

        let mut output = PartitionedSpace::builder();
        output.push_block::<Angle>("angle", 1);

        let mut entries = TypedCoo::<f64, u32>::new(input.build(), output.build());
        assert!(matches!(
            entries.push(0, 0, 1.0 * hertz),
            Err(OperatorError::DimensionMismatch { .. })
        ));

        let entry = entries.push(0, 0, 1.0 * revolution / second).unwrap();
        let (mat, slots) = if column_major {
            entries.compile_csc()
        } else {
            entries.compile_csr()
        }
        .unwrap();
        assert_eq!(mat.values(), &[std::f64::consts::TAU]);
        slots.try_slot(entry).unwrap();
    }
}

#[test]
fn matching_dimensions_do_not_imply_a_product() {
    let mut time = PartitionedSpace::builder();
    time.push_block::<Time>("time", 1);

    let mut output = PartitionedSpace::builder();
    output.push_block::<Torque>("torque", 1);
    output.push_block::<Energy>("work", 1);

    let mut coo = TypedCoo::<f64, u32>::new(time.build(), output.build());
    assert!(matches!(
        coo.push(0, 0, 1.0 * watt),
        Err(OperatorError::DimensionMismatch { .. })
    ));
    coo.push(1, 0, 1.0 * watt).unwrap();

    let (matrix, _) = coo.compile_csc().unwrap();
    assert_eq!(matrix.values(), &[1.0]);
}

#[test]
fn angular_products_follow_the_typed_rules() {
    let mut speed = PartitionedSpace::builder();
    speed.push_block::<AngularVelocity>("speed", 1);
    let mut power = PartitionedSpace::builder();
    power.push_block::<Power>("power", 1);

    let mut coo = TypedCoo::<f64, u32>::new(speed.build(), power.build());
    coo.push(0, 0, 1.0 * newton_meter).unwrap();
}

#[test]
fn oversize_block_does_not_change_the_space() {
    let mut builder = PartitionedSpace::<f64>::builder();
    builder.try_push_block::<Time>("t", 1).unwrap();
    assert!(matches!(
        builder.try_push_block::<Length>("x", usize::MAX),
        Err(OperatorError::BlockOverflow { .. })
    ));
    assert_eq!(builder.build().try_zeros().unwrap().len(), 1);
}
