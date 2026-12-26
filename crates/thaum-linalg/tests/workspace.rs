//! Integration tests for workspace.

#![cfg(feature = "sparse")]

use thaum::f64::*;
use thaum_linalg::{
    Executor, MemBuffer, MemStack, PartitionedSpace, ScaleDescriptor, SolveError, TypedCoo,
    TypedSparseLuWorkspace,
};

#[test]
fn retry_after_failed_update_and_reject_unrelated_spaces() {
    let mut inputs = PartitionedSpace::<f64>::builder();
    let v = inputs.push_block::<Voltage>("voltage", 1);
    let inputs = inputs.build();
    let mut outputs = PartitionedSpace::<f64>::builder();
    let i = outputs.push_block::<Current>("current", 1);
    let outputs = outputs.build();
    let mut coo = TypedCoo::<f64, u32>::new(inputs.clone(), outputs.clone());
    let t = coo.push_block(&i, 0, &v, 0, 2.0 * siemens).unwrap();
    let (mut matrix, slots) = coo.compile_csc().unwrap();
    let slot = slots.try_slot(t).unwrap();
    let mut ws = TypedSparseLuWorkspace::analyze(&matrix, ScaleDescriptor::uniform(1, 1)).unwrap();
    let mut rhs = outputs.try_zeros().unwrap();
    rhs.block_mut(&i)[0] = 4.0 * ampere;

    let mut x = ws.factor(&matrix).unwrap().solve(&rhs).unwrap();
    assert_eq!(x.block(&v)[0], 2.0 * volt);

    matrix.fill_zero();
    assert!(ws.factor(&matrix).is_err());
    matrix.try_set(slot, 4.0 * siemens).unwrap();
    let mut buffer = MemBuffer::new(ws.factor_scratch_req(Executor::Seq));
    let mut lu = ws
        .factor_with_scratch(&matrix, Executor::Seq, MemStack::new(&mut buffer))
        .unwrap();
    assert!(
        lu.solve_into_with_scratch(&rhs, &mut x, Executor::Seq, MemStack::new(&mut []))
            .is_err()
    );
    assert!(matches!(
        lu.solve_into(&inputs.zeros(), &mut x),
        Err(SolveError::SpaceMismatch)
    ));
    assert_eq!(x.block(&v)[0], 2.0 * volt);

    let (x, report) = lu.solve_with_report(&rhs).unwrap();
    assert_eq!(x.block(&v)[0], 1.0 * volt);
    assert_eq!(report.error.componentwise_backward(), Some(0.0));

    let unrelated = TypedCoo::<f64, u32>::new(outputs, inputs)
        .compile_csc()
        .unwrap()
        .0;
    assert!(matches!(
        ws.factor(&unrelated),
        Err(SolveError::SpaceMismatch)
    ));
}
