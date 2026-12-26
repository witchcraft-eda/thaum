//! A separate single-test process keeps the allocation counter out of other tests.

#![cfg(feature = "autodiff")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use thaum::accumulation::Accumulator;
use thaum_geometry::f64::*;

struct Counter;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOCATOR: Counter = Counter;
// Forward the allocation contract unchanged to System and only count calls.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.realloc(ptr, layout, size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
struct Body;
impl Frame for Body {}
struct World;
impl Frame for World {}

#[test]
fn transforms_and_fixed_size_accumulators_do_not_allocate() {
    TRACK.store(true, SeqCst);
    let pose = RigidTransform3::<Body, World>::new(
        Rotation3::from_axis_angle([1., 2., 3.].into(), 30. * degree).unwrap(),
        World::vector([1., 2., 3.] * meter),
    );
    let p = Body::point(black_box([0.1, 0.2, 0.3]) * meter);
    let f = Body::vector(black_box([1., 2., 3.]) * newton);
    black_box(pose * p);
    black_box(pose.transform_vector(f));
    black_box(pose.then(pose.inverse()));
    let differentiated =
        <thaum::family::f64::Perturbations as thaum::QuantityFamily>::constant(pose);
    black_box(differentiated.try_transform_point(p).unwrap());
    black_box(differentiated.transform_point(p));
    black_box(differentiated * p);
    black_box(differentiated.try_transform_vector(f).unwrap());
    let moving_force = f.map(|value| thaum_autodiff::Dual::new(value, value));
    black_box(pose.try_transform_vector(moving_force).unwrap());
    black_box(pose.try_then(differentiated.inverse()).unwrap());
    let mut scalar = Accumulator::<Force>::new();
    let mut vector = Accumulator::<Vector3<Force, Body>>::new();
    let mut matrix = Accumulator::<Matrix2<Force>>::new();
    let mut seeded = Accumulator::<thaum_autodiff::Dual<Force, [Force; 4]>>::new();
    for _ in 0..100 {
        scalar.add(black_box(f[0]));
        vector.add(black_box(f));
        matrix.add(black_box(Matrix2::from_array([[f[0], f[1]], [f[1], f[2]]])));
        seeded.add(black_box(thaum_autodiff::Dual::new(f[0], [f[1]; 4])));
    }
    black_box((
        scalar.total(),
        vector.total(),
        matrix.total(),
        seeded.total(),
    ));
    #[cfg(feature = "euclid")]
    {
        use thaum_geometry::backends::EuclidRigidTransform3;

        let e = black_box(EuclidRigidTransform3::from_transform(pose));

        black_box(e.transform_point(p));
        black_box(e.transform_vector(f));
        black_box(e.then(e.inverse()));
    }

    #[cfg(feature = "nalgebra")]
    {
        use thaum_geometry::backends::NalgebraRigidTransform3;

        let n = black_box(NalgebraRigidTransform3::from_transform(pose));

        black_box(n.transform_point(p));
        black_box(n.transform_vector(f));
        black_box(n.then(n.inverse()));
    }
    TRACK.store(false, SeqCst);
    assert_eq!(ALLOCATIONS.load(SeqCst), 0);
}
