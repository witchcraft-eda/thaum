//! Fixed-length ownership, explicit sharing, and mutation contracts.
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use thaum::ShapeError;
use thaum_arrays::{
    DynamicMatrix, DynamicVector, QuantityMatrixViewExt, SharedMatrix, SharedVector,
};

#[derive(Debug, PartialEq)]
struct NonClone(String);

#[test]
fn boxed_buffers_transfer_without_cloning_or_reallocating() {
    let buffer = vec![NonClone("first".into()), NonClone("second".into())].into_boxed_slice();
    let pointer = buffer.as_ptr();
    let matrix = DynamicMatrix::from_row_major_boxed_slice(1, 2, buffer).unwrap();
    assert_eq!(matrix.as_buffer().as_ptr(), pointer);
    let buffer = matrix.into_boxed_slice();
    assert_eq!(buffer.as_ptr(), pointer);
    let vector = DynamicVector::from_boxed_slice(buffer);
    let values = vector.into_vec();
    assert_eq!(values.as_ptr(), pointer);
    assert_eq!(values.capacity(), 2);
    assert_eq!(values[1].0, "second");

    let matrix = DynamicMatrix::from_row_major_vec(2, 1, values).unwrap();
    assert_eq!(matrix.as_buffer().as_ptr(), pointer);
    let values = matrix.into_vec();
    assert_eq!(values.as_ptr(), pointer);
}

#[test]
fn boxed_owners_clone_components_and_remain_independently_mutable() {
    let mut matrix =
        DynamicMatrix::from_row_major_vec(1, 2, vec![String::from("a"), String::from("b")])
            .unwrap();
    let mut copy = matrix.clone();
    matrix.view_mut()[(0, 0)].push('1');
    copy.view_mut()[(0, 1)].push('2');
    assert_eq!(matrix.as_buffer(), ["a1", "b"]);
    assert_eq!(copy.as_buffer(), ["a", "b2"]);
    assert_ne!(matrix.as_buffer().as_ptr(), copy.as_buffer().as_ptr());
}

#[test]
fn shared_clones_do_not_require_cloneable_components_and_retain_the_buffer() {
    let source: Arc<Box<[NonClone]>> = Arc::new(Box::<[_]>::from([
        NonClone("one".into()),
        NonClone("two".into()),
    ]));
    let pointer = source.as_ptr();
    let matrix = SharedMatrix::from_row_major_arc(1, 2, source.clone()).unwrap();
    let snapshot = matrix.clone();
    assert_eq!(Arc::strong_count(&source), 3);
    assert_eq!(snapshot.shape(), (1, 2));
    assert_eq!(snapshot.as_buffer().as_ptr(), pointer);
    drop(matrix);
    drop(source);
    assert_eq!(snapshot[(0, 1)].0, "two");
    let buffer = snapshot.into_arc();
    assert_eq!(buffer.as_ptr(), pointer);

    let vector = DynamicVector::from(vec![NonClone("moved".into())]).into_shared();
    let clone = vector.clone();
    assert_eq!(vector.as_slice().as_ptr(), clone.as_slice().as_ptr());
    drop(vector);
    assert_eq!(clone[0].0, "moved");
    let vector = SharedVector::from_arc(clone.into_arc());
    assert_eq!(vector[0].0, "moved");
}

#[test]
fn try_mutation_never_copies_and_requires_arc_unique_access() {
    let source: Arc<Box<[NonClone]>> = Arc::new(Box::<[_]>::from([
        NonClone("a".into()),
        NonClone("b".into()),
    ]));
    let weak = Arc::downgrade(&source);
    let pointer = source.as_ptr();
    let mut matrix = SharedMatrix::from_row_major_arc(1, 2, source).unwrap();
    assert!(matrix.try_view_mut().is_none());
    drop(weak);
    let clone = matrix.clone();
    assert!(matrix.try_view_mut().is_none());
    drop(clone);
    matrix.try_view_mut().unwrap()[(0, 1)].0.push('!');
    assert_eq!(matrix[(0, 1)].0, "b!");
    assert_eq!(matrix.as_buffer().as_ptr(), pointer);

    let mut vector = SharedVector::from_arc(matrix.into_arc());
    vector.try_view_mut().unwrap()[0].0.push('?');
    assert_eq!(vector[0].0, "a?");
}

#[derive(Debug)]
struct Counted {
    value: i32,
    clones: Arc<AtomicUsize>,
}

impl Clone for Counted {
    fn clone(&self) -> Self {
        self.clones.fetch_add(1, Ordering::SeqCst);
        Self {
            value: self.value,
            clones: self.clones.clone(),
        }
    }
}

#[test]
fn copy_on_write_clones_only_when_shared_and_preserves_snapshots() {
    let clones = Arc::new(AtomicUsize::new(0));
    let mut matrix = DynamicMatrix::from_row_major_vec(
        1,
        2,
        vec![
            Counted {
                value: 1,
                clones: clones.clone(),
            },
            Counted {
                value: 2,
                clones: clones.clone(),
            },
        ],
    )
    .unwrap()
    .into_shared();
    assert_eq!(clones.load(Ordering::SeqCst), 0);
    let pointer = matrix.as_buffer().as_ptr();
    matrix.make_view_mut()[(0, 0)].value = 3;
    assert_eq!(matrix.as_buffer().as_ptr(), pointer);
    assert_eq!(clones.load(Ordering::SeqCst), 0);

    let snapshot = matrix.clone();
    matrix.make_view_mut()[(0, 0)].value = 4;
    assert_eq!(clones.load(Ordering::SeqCst), 2);
    assert_eq!(snapshot[(0, 0)].value, 3);
    assert_eq!(matrix[(0, 0)].value, 4);
    assert_ne!(matrix.as_buffer().as_ptr(), snapshot.as_buffer().as_ptr());
    matrix.make_view_mut()[(0, 1)].value = 5;
    assert_eq!(clones.load(Ordering::SeqCst), 2);

    let mut vector = SharedVector::from_arc(matrix.into_arc());
    let snapshot = vector.clone();
    vector.make_view_mut()[1].value = 6;
    assert_eq!(clones.load(Ordering::SeqCst), 4);
    assert_eq!(snapshot[1].value, 5);
    assert_eq!(vector[1].value, 6);
}

#[test]
fn copy_on_write_dissociates_weak_references_without_component_clones() {
    let clones = Arc::new(AtomicUsize::new(0));
    let source: Arc<Box<[Counted]>> = Arc::new(Box::<[_]>::from([Counted {
        value: 1,
        clones: clones.clone(),
    }]));
    let weak = Arc::downgrade(&source);
    let mut vector = SharedVector::from_arc(source);
    assert!(vector.try_view_mut().is_none());
    vector.make_view_mut()[0].value = 2;
    assert_eq!(clones.load(Ordering::SeqCst), 0);
    assert!(weak.upgrade().is_none());
    assert_eq!(vector[0].value, 2);
}

#[test]
fn shared_shapes_validate_and_empty_dimensions_survive_conversions() {
    assert_eq!(
        SharedMatrix::<i32>::from_row_major_arc(2, 2, Arc::new(Box::<[_]>::from([1, 2, 3])))
            .unwrap_err(),
        ShapeError::LengthMismatch {
            expected: 4,
            actual: 3
        }
    );
    assert!(matches!(
        SharedMatrix::<i32>::from_row_major_arc(usize::MAX, 2, Arc::new(Box::<[_]>::from([]))),
        Err(ShapeError::DimensionOverflow { .. })
    ));
    assert!(DynamicMatrix::<i32>::from_row_major_boxed_slice(1, 1, Box::new([])).is_err());

    for (rows, cols) in [(0, 7), (9, 0), (usize::MAX, 0)] {
        let mut shared = DynamicMatrix::<i32>::from_row_major_boxed_slice(rows, cols, Box::new([]))
            .unwrap()
            .into_shared();
        assert_eq!(shared.shape(), (rows, cols));
        assert_eq!(shared.clone().shape(), (rows, cols));
        assert_eq!(shared.try_view_mut().unwrap().shape(), (rows, cols));
        assert_eq!(shared.view().to_owned().shape(), (rows, cols));
        assert_eq!(
            SharedMatrix::from_row_major_arc(rows, cols, shared.into_arc())
                .unwrap()
                .shape(),
            (rows, cols)
        );
    }
}

#[cfg(feature = "model")]
#[test]
fn shared_buffers_feed_typed_operations_families_and_threads() {
    use thaum::assert_close;
    use thaum::family::{OrdinaryFamily, f64::Values};
    use thaum_arrays::f64::*;

    fn ordinary<T: OrdinaryFamily<Family = Values>>(_: &T) {}

    let stiffness = DynamicMatrix::from_rows(vec![vec![2.0 * newton / meter; 2]; 2])
        .unwrap()
        .into_shared();
    let displacement = DynamicVector::from_vec(vec![1.0 * meter; 2]).into_shared();
    ordinary(&stiffness);
    ordinary(&displacement);
    let force: DynamicVector<Force> = stiffness.view().apply(displacement.view()).unwrap();
    assert_eq!(force.as_slice(), [4.0 * newton; 2]);
    let lifted = stiffness.view().lift::<Values>();
    assert_close!(
        stiffness.view(),
        lifted.view(),
        Tolerance::from_absolute(Stiffness::ZERO).unwrap()
    );
    assert_close!(
        &displacement,
        &displacement.clone(),
        Tolerance::from_absolute(Length::ZERO).unwrap()
    );
    assert_eq!((&displacement).into_iter().count(), 2);
    assert_eq!((&stiffness).into_iter().count(), 4);

    let worker = stiffness.clone();
    let result = std::thread::spawn(move || worker.view().apply(displacement.view()).unwrap())
        .join()
        .unwrap();
    assert_eq!(result, force);
}

#[cfg(feature = "serde")]
#[test]
fn serde_preserves_formats_and_constructs_independent_shared_buffers() {
    use thaum_arrays::f64::*;

    #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    struct Component(String);

    let matrix =
        DynamicMatrix::from_rows(vec![vec![2.0 * newton / meter, 3.0 * newton / meter]]).unwrap();
    let encoded = serde_json::to_string(&matrix).unwrap();
    let shared: SharedMatrix<Stiffness> = serde_json::from_str(&encoded).unwrap();
    assert_eq!(serde_json::to_string(&shared).unwrap(), encoded);
    assert_eq!(shared.shape(), matrix.shape());
    assert_eq!(shared.as_buffer(), matrix.as_buffer());
    let mut decoded: SharedMatrix<Stiffness> = serde_json::from_str(&encoded).unwrap();
    decoded.try_view_mut().unwrap()[(0, 0)] = 5.0 * newton / meter;
    assert_eq!(shared[(0, 0)], 2.0 * newton / meter);
    assert!(
        serde_json::from_str::<SharedMatrix<Stiffness>>(r#"{"rows":2,"cols":2,"data":["1N/m"]}"#)
            .is_err()
    );

    let vector = SharedVector::from_arc(Arc::new(Box::<[_]>::from([Component(
        "no Clone bound".into(),
    )])));
    let encoded = serde_json::to_string(&vector).unwrap();
    let decoded: SharedVector<Component> = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, vector.clone());

    let empty = DynamicMatrix::<Length>::try_zeros(0, 7)
        .unwrap()
        .into_shared();
    let encoded = serde_json::to_string(&empty).unwrap();
    let decoded: SharedMatrix<Length> = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded.shape(), (0, 7));
}
