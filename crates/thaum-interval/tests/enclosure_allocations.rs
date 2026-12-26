//! Integration tests for enclosure allocations.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
};
use thaum_arrays::f64::*;
use thaum_interval::{self as enclosure, Enclosure};
struct Counter;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOCATOR: Counter = Counter;
// Forward each allocation unchanged to System. This isolated process counts
// arithmetic and common conversion paths, after constructing bulk inputs.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[test]
fn conversions_and_prepared_arithmetic_do_not_allocate_in_either_precision() {
    let length = Enclosure::<Length>::parse_bounds("1.99 cm", "2.01 cm").unwrap();
    let time = Enclosure::<Time>::parse_bounds("0.9 s", "1.1 s").unwrap();
    let single_length =
        Enclosure::<thaum::f32::Length>::parse_bounds("1.99 cm", "2.01 cm").unwrap();
    let single_time = Enclosure::<thaum::f32::Time>::parse_bounds("0.9 s", "1.1 s").unwrap();
    let mut output64 = [Enclosure::empty(); 256];
    let mut output32 = [Enclosure::empty(); 256];
    let a64 = [Enclosure::point(1.1f64).unwrap(); 256];
    let a32 = [Enclosure::point(1.1f32).unwrap(); 256];
    TRACK.store(true, SeqCst);
    for _ in 0..100 {
        macro_rules! scalar_paths {
            ($f:ident) => {{
                use thaum::$f::{Length, Temperature};
                black_box(Enclosure::<Length>::parse_bounds("100 cm", "101 cm").unwrap());
                black_box(Enclosure::<Length>::parse_bounds("1 in", "2.54 cm").unwrap());
                black_box(Enclosure::<Temperature>::parse_bounds("0 degC", "1 degC").unwrap());
                black_box(Enclosure::<Temperature>::parse_bounds("0 degC", "273.15 K").unwrap());
                black_box(
                    Enclosure::<Temperature>::parse_bounds("-273.15 degC", "-273.15 degC").unwrap(),
                );
                black_box(
                    Enclosure::<Temperature>::parse_bounds(
                        "-273.14999999999999999999 degC",
                        "-273.14999999999999999999 degC",
                    )
                    .unwrap(),
                );
                for (a, b) in [
                    ($f::from_bits(1), $f::from_bits(1)),
                    ($f::MAX, $f::MAX),
                    (-$f::MAX, $f::MAX),
                    ($f::from_bits(1), $f::MAX),
                ] {
                    black_box(
                        Enclosure::<$f>::from_bounds(black_box(a), black_box(b))
                            .unwrap()
                            .midpoint(),
                    );
                }
            }};
        }
        scalar_paths!(f32);
        scalar_paths!(f64);
        black_box(length.in_unit(black_box(centimeter)).unwrap());
        black_box(Enclosure::<Length>::from_readings(1.0, 2.0, black_box(centimeter)).unwrap());
        black_box(
            single_length
                .in_unit(black_box(thaum::f32::centimeter))
                .unwrap(),
        );
        black_box(
            Enclosure::<thaum::f32::Length>::from_readings(
                1.0,
                2.0,
                black_box(thaum::f32::centimeter),
            )
            .unwrap(),
        );
        let l = black_box(length);
        let t = black_box(time);
        black_box(l + l);
        black_box(l - l);
        black_box(l.square());
        black_box(l.checked_div(t).unwrap());
        macro_rules! batch {
            ($a:ident,$out:ident) => {{
                use thaum::{Matrix, Vector};
                use thaum_arrays::{MatrixView, MatrixViewMut, VectorView, VectorViewMut};
                let fixed = Matrix::from_array([[$a[0]; 2]; 2]);
                let vector = Vector::from_array([$a[0]; 2]);
                black_box(black_box(fixed) * black_box(fixed));
                black_box(fixed * black_box(vector));
                black_box(vector.dot(black_box(vector)));
                black_box(vector.view().dot(vector.view()).unwrap());
                black_box(black_box($a[0]) * vector);
                let mut assigned = vector;
                assigned += vector;
                assigned -= vector;
                assigned *= $a[0];
                black_box(assigned);
                enclosure::add_into(black_box(&$a), black_box(&$a), black_box(&mut $out)).unwrap();
                enclosure::sub_into(&$a, &$a, &mut $out).unwrap();
                enclosure::mul_into(&$a, &$a, &mut $out).unwrap();
                enclosure::checked_div_into(&$a, &$a, &mut $out).unwrap();
                black_box(enclosure::sum(black_box(&$a)));
                black_box(enclosure::dot(black_box(&$a), black_box(&$a)).unwrap());
                MatrixView::from_row_major(&$a, 16, 16)
                    .unwrap()
                    .matmul_into(
                        MatrixView::from_row_major(&$a, 16, 16).unwrap(),
                        MatrixViewMut::from_row_major(&mut $out, 16, 16).unwrap(),
                    )
                    .unwrap();
                MatrixView::from_row_major(&$a, 16, 16)
                    .unwrap()
                    .apply_into(
                        VectorView::from_slice(&$a[..16]),
                        VectorViewMut::from_slice(&mut $out[..16]),
                    )
                    .unwrap();
                black_box(&$out);
            }};
        }
        batch!(a32, output32);
        batch!(a64, output64);
        let l = black_box(single_length);
        let t = black_box(single_time);
        black_box(l + l);
        black_box(l - l);
        black_box(l.square());
        black_box(l.checked_div(t).unwrap());
    }
    TRACK.store(false, SeqCst);
    assert_eq!(ALLOCATIONS.load(SeqCst), 0);
}
