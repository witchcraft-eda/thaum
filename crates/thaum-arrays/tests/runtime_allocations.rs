//! A separate single-test process keeps the allocation counter out of other tests.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use thaum::accumulation::Neumaier;
use thaum_arrays::f64::*;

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

#[test]
fn borrowed_dynamic_operations_do_not_allocate() {
    let a = DynamicMatrix::from_rows(vec![vec![2.0 * newton / meter; 16]; 8]).unwrap();
    let x = DynamicVector::from_vec(vec![1.0 * meter; 16]);
    let factors = DynamicVector::from_vec(vec![1.0; 16]);
    let tolerance = Tolerance::from_absolute(Length::ZERO).unwrap();
    let matrix_tolerance = Tolerance::from_absolute(Stiffness::ZERO).unwrap();
    let b = DynamicMatrix::from_rows(vec![vec![1.0 * meter; 4]; 16]).unwrap();
    let mut y = DynamicVector::<Force>::zeros(8);
    let mut c = DynamicMatrix::<Force>::try_zeros(4, 8).unwrap();
    let mut dense_c = DynamicMatrix::<Force>::try_zeros(8, 4).unwrap();
    let mut bulk = DynamicMatrix::<Force>::try_zeros(8, 4).unwrap();
    let mut vector_bulk = DynamicVector::<Force>::zeros(8);
    let shared_a = a.clone().into_shared();
    let padded_layout = MatrixLayout::col_major(8, 16, 11).unwrap();
    let padded_a =
        DynamicMatrix::from_fn_with_layout(padded_layout, f64::NAN * newton / meter, |_, _| {
            2.0 * newton / meter
        })
        .unwrap()
        .into_shared();
    let mut shared_y = DynamicVector::<Force>::zeros(8).into_shared();
    let recoverable = DynamicMatrix::<Force>::try_zeros(2, 3)
        .unwrap()
        .into_shared();
    let recovered_pointer = recoverable.as_buffer().as_ptr();
    let gemm_a = DynamicMatrix::from_fn_with_layout(
        MatrixLayout::strided(35, 257, 1556, 3).unwrap(),
        f64::NAN,
        |_, _| 2.0,
    )
    .unwrap();
    let gemm_b = DynamicMatrix::from_fn_with_layout(
        MatrixLayout::strided(257, 65, 404, 3).unwrap(),
        f64::NAN,
        |_, _| 3.0,
    )
    .unwrap();
    let mut gemm_c =
        DynamicMatrix::<f64>::zeros_with_layout(MatrixLayout::strided(35, 65, 404, 3).unwrap())
            .unwrap();
    let cached_a = DynamicMatrix::from_fn_with_layout(
        MatrixLayout::strided(256, 513, 3092, 3).unwrap(),
        f64::NAN,
        |_, _| 2.0,
    )
    .unwrap();
    let cached_b = DynamicMatrix::from_fn_with_layout(
        MatrixLayout::strided(513, 257, 1556, 3).unwrap(),
        f64::NAN,
        |_, _| 3.0,
    )
    .unwrap();
    let mut cached_c =
        DynamicMatrix::<f64>::zeros_with_layout(MatrixLayout::strided(256, 257, 1556, 3).unwrap())
            .unwrap();
    let wide_a = DynamicMatrix::try_from_fn(67, 129, |_, _| 2.0 * newton / meter).unwrap();
    let wide_b = DynamicMatrix::try_from_fn(129, 31, |_, _| 3.0 * meter).unwrap();
    let mut wide_c = DynamicMatrix::<Force>::try_zeros(67, 31).unwrap();
    let strided_a = DynamicMatrix::try_from_fn(16, 32, |_, _| 2.0 * newton / meter).unwrap();
    let mut strided_c = DynamicMatrix::<Force>::try_zeros(16, 8).unwrap();
    // Warm up one-time hardware/SME2 OnceLock initialization before enabling allocation tracking.
    a.view().matmul_into(b.view(), dense_c.view_mut()).unwrap();

    #[cfg(feature = "linalg")]
    let mut gemm_mem = thaum_arrays::MemBuffer::new(
        wide_a
            .view()
            .matmul_scratch_req(wide_b.view(), thaum_arrays::Executor::Seq)
            .unwrap(),
    );
    TRACK.store(true, SeqCst);

    #[cfg(feature = "linalg")]
    wide_a
        .view()
        .reverse_rows()
        .matmul_into_with_scratch(
            wide_b.view(),
            wide_c.view_mut(),
            thaum_arrays::Executor::Seq,
            thaum_arrays::MemStack::new(&mut gemm_mem),
        )
        .unwrap();
    let recovered = recoverable.try_into_owned().unwrap();
    cached_a
        .view()
        .matmul_into(cached_b.view(), cached_c.view_mut())
        .unwrap();
    wide_a
        .view()
        .matmul_into(wide_b.view(), wide_c.view_mut())
        .unwrap();
    gemm_a
        .view()
        .matmul_into(gemm_b.view(), gemm_c.view_mut())
        .unwrap();
    for _ in 0..100 {
        let view = black_box(a.view());
        let handle = shared_a.clone();
        let block = padded_a.submatrix(0..8, 0..16).unwrap();
        block
            .view()
            .apply_into(x.view(), shared_y.try_view_mut().unwrap())
            .unwrap();
        black_box(block.view().col_major_leading_dimension());
        handle
            .view()
            .apply_into(x.view(), shared_y.try_view_mut().unwrap())
            .unwrap();
        shared_y.make_view_mut().fill(0.0 * newton);
        black_box(handle.view().frobenius_norm());
        let _ = black_box(view.slice(0..8, 0..16).unwrap().transpose());
        black_box(x.view().dot(factors.view()).unwrap());
        black_box(x.view().dot_accurate(factors.view()).unwrap());
        black_box(x.view().dot_with::<Neumaier, _>(factors.view()).unwrap());
        black_box(x.view().norm());
        black_box(view.transpose().frobenius_norm());
        black_box(view.is_finite());
        black_box(tolerance.is_close(&x, &x));
        black_box(matrix_tolerance.scaled_error(view.transpose(), view.transpose()));
        view.apply_into(black_box(x.view()), y.view_mut()).unwrap();
        view.matmul_into(black_box(b.view()), c.view_mut().into_transpose())
            .unwrap();
        view.matmul_into(black_box(b.view()), dense_c.view_mut())
            .unwrap();
        bulk.view_mut().copy_from(dense_c.view()).unwrap();
        bulk.view_mut().map_in_place(|q| *q *= 0.5);
        for mut row in bulk.view_mut().into_rows() {
            row.map_in_place(|q| *q *= 2.0);
        }
        for (mut column, source) in bulk.view_mut().into_columns().zip(dense_c.view().columns()) {
            column.copy_from(source).unwrap();
            black_box(column.iter().sum::<Force>());
        }
        vector_bulk.view_mut().fill(-1.0 * newton);
        vector_bulk.view_mut().copy_from(y.view()).unwrap();
        for q in &mut vector_bulk {
            *q *= 2.0;
        }

        let (mut left, mut right) = dense_c.view_mut().split_at_columns(2).unwrap();
        black_box(left.column_mut(1).unwrap().as_mut_slice().unwrap());
        let _ = black_box(right.column_mut(0).unwrap().split_at(4).unwrap());
        let _ = black_box(view.row(0).unwrap());
        let _ = black_box(view.column(0).unwrap());
        let input = strided_a
            .view()
            .slice_with_step(0..16, 0..32, (2, 2))
            .unwrap();
        let output = strided_c
            .view_mut()
            .into_slice_with_step(0..16, 0..8, (2, 2))
            .unwrap();
        input.matmul_into(b.view(), output).unwrap();
        input.apply_into(x.view(), y.view_mut()).unwrap();
    }
    TRACK.store(false, SeqCst);
    assert_eq!(recovered.as_buffer().as_ptr(), recovered_pointer);
    assert_eq!(ALLOCATIONS.load(SeqCst), 0);
    assert_eq!(gemm_c[(34, 64)], 1542.0);
    assert_eq!(cached_c[(255, 256)], 3078.0);
    assert_eq!(wide_c[(66, 30)], 774.0 * newton);
    assert_eq!(y[0], 32.0 * newton);
    assert_eq!(c[(0, 0)], 32.0 * newton);
    assert_eq!(bulk[(0, 0)], 32.0 * newton);
    assert_eq!(vector_bulk[0], 64.0 * newton);
    assert_eq!(strided_c[(0, 0)], 32.0 * newton);
    assert_eq!(strided_c[(1, 1)], 0.0 * newton);
}
