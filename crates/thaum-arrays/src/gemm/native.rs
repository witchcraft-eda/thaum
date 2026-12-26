//! Typed layout witnesses, zero-cost scalar view casts, and the checked adapter to `gemmstone-kernels`.
use crate::{MatrixView, MatrixViewMut, VectorView, VectorViewMut};
use core::ops::Mul;
use gemmstone_core::{ConjTrans, Executor, MemStack, One};
use gemmstone_kernels::{Accum, GemmDispatchOptions, GemmScalar, MixedInput, RealGemmScalar};
use thaum::Coordinate;

/// A result also needs linear coordinate arithmetic in its backing precision.
pub(super) trait NativeOutput:
    Coordinate<Scalar: NativeScalar>
    + thaum::PhysicalQuantity<<Self as Coordinate>::Scalar>
    + thaum::Zero
{
}
impl<Q> NativeOutput for Q where
    Q: Coordinate<Scalar: NativeScalar>
        + thaum::PhysicalQuantity<<Q as Coordinate>::Scalar>
        + thaum::Zero
{
}

/// Inputs may include absolute temperatures in registered products.
pub(super) trait NativeInput: thaum::ScalarStorage<Self::Scalar> {
    type Scalar: NativeScalar;
}
macro_rules! native_input {
    ($ty:ty, $scalar:ty) => {
        impl NativeInput for $ty {
            type Scalar = $scalar;
        }
    };
}
native_input!(thaum::f32::Temperature, f32);
native_input!(thaum::f64::Temperature, f64);
native_input!(f32, f32);
native_input!(f64, f64);
native_input!(thaum::Number<f32>, f32);
native_input!(thaum::Number<f64>, f64);
thaum::__thaum_linear_kinds!(f32, native_input);
thaum::__thaum_linear_kinds!(f64, native_input);

#[inline(always)]
fn cast_input<Q: NativeInput>(view: MatrixView<'_, Q>) -> MatrixView<'_, Q::Scalar> {
    Q::scalar_view(view)
}

#[inline(always)]
fn cast_output<Q: NativeOutput>(view: MatrixViewMut<'_, Q>) -> MatrixViewMut<'_, Q::Scalar> {
    <Q as thaum::ScalarStorage<Q::Scalar>>::scalar_view_mut(view)
}

pub(super) trait NativeScalar: RealGemmScalar {
    fn into_mixed_input(view: MatrixView<'_, Self>) -> MixedInput<'_>;

    fn dispatch_mixed(
        left: MixedInput<'_>,
        right: MixedInput<'_>,
        output: MatrixViewMut<'_, Self>,
        accum: Accum,
        alpha: Self,
        exec: Executor<'_>,
        stack: &mut MemStack,
    );
}

#[inline(always)]
fn seq_gemm_options(exec: Executor<'_>) -> GemmDispatchOptions {
    let mut opts = GemmDispatchOptions::for_executor(exec);
    if exec.lanes() <= 1 {
        opts.max_parallel_lanes = Some(1);
    }
    opts
}

impl NativeScalar for f32 {
    #[inline(always)]
    fn into_mixed_input(view: MatrixView<'_, Self>) -> MixedInput<'_> {
        MixedInput::F32(view)
    }

    #[inline(always)]
    fn dispatch_mixed(
        left: MixedInput<'_>,
        right: MixedInput<'_>,
        output: MatrixViewMut<'_, Self>,
        accum: Accum,
        alpha: Self,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) {
        if let (MixedInput::F32(a), MixedInput::F32(b)) = (left, right)
            && exec.lanes() <= 1
        {
            gemmstone_kernels::gemm_with_options(
                a,
                b,
                output,
                accum,
                alpha,
                exec,
                seq_gemm_options(exec),
                stack,
            )
            .expect("validated GEMM shapes");
        } else {
            gemmstone_kernels::gemm_mixed(left, right, output, accum, alpha, exec, stack)
                .expect("validated GEMM shapes");
        }
    }
}

impl NativeScalar for f64 {
    #[inline(always)]
    fn into_mixed_input(view: MatrixView<'_, Self>) -> MixedInput<'_> {
        MixedInput::F64(view)
    }

    #[inline(always)]
    fn dispatch_mixed(
        left: MixedInput<'_>,
        right: MixedInput<'_>,
        output: MatrixViewMut<'_, Self>,
        accum: Accum,
        alpha: Self,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) {
        if let (MixedInput::F64(a), MixedInput::F64(b)) = (left, right)
            && exec.lanes() <= 1
        {
            gemmstone_kernels::gemm_with_options(
                a,
                b,
                output,
                accum,
                alpha,
                exec,
                seq_gemm_options(exec),
                stack,
            )
            .expect("validated GEMM shapes");
        } else {
            gemmstone_kernels::gemm_mixed(left, right, output, accum, alpha, exec, stack)
                .expect("validated GEMM shapes");
        }
    }
}

/// Typed GEMV dispatch via `gemmstone_kernels::panel::gemv` for same-precision real products.
#[inline(always)]
pub(super) fn apply<Q, T>(
    left: MatrixView<'_, Q>,
    right: VectorView<'_, T>,
    output: VectorViewMut<'_, Q::Output>,
) where
    Q: NativeInput + Mul<T>,
    T: NativeInput<Scalar = Q::Scalar>,
    Q::Output: NativeOutput<Scalar = Q::Scalar>,
{
    assert_eq!(left.ncols(), right.len());
    assert_eq!(left.nrows(), output.len());
    let a = Q::scalar_view(left);
    let x = T::scalar_vector_view(right);
    let y = <Q::Output as thaum::ScalarStorage<Q::Scalar>>::scalar_vector_view_mut(output);
    gemmstone_kernels::panel::gemv(a, ConjTrans::NoTrans, x, y, Accum::Replace, Q::Scalar::ONE)
        .expect("validated GEMV shapes");
}

/// Typed GEMM dispatch using caller-supplied `(&Executor, &mut MemStack)`.
#[inline(always)]
pub(super) fn multiply_with_scratch<Q: NativeInput + Mul<T>, T: NativeInput>(
    left: MatrixView<'_, Q>,
    right: MatrixView<'_, T>,
    output: MatrixViewMut<'_, Q::Output>,
    accum: Accum,
    alpha: <Q::Output as Coordinate>::Scalar,
    exec: Executor<'_>,
    stack: &mut MemStack,
) where
    Q::Output: NativeOutput,
{
    let a = Q::Scalar::into_mixed_input(cast_input(left));
    let b = T::Scalar::into_mixed_input(cast_input(right));
    let c = cast_output(output);
    <Q::Output as Coordinate>::Scalar::dispatch_mixed(a, b, c, accum, alpha, exec, stack);
}

// 128-byte-aligned stack scratch for legacy no-scratch `matmul_into` calls.
// Sized to 128 KiB so standard 128×128 panels avoid downshifting while remaining
// allocation-free and comfortably within standard thread stack budgets.
const LOCAL_SCRATCH_BYTES: usize = 128 * 1024;

#[repr(C, align(128))]
struct LocalScratch([core::mem::MaybeUninit<u8>; LOCAL_SCRATCH_BYTES]);

#[inline(never)]
fn dispatch_with_local_scratch<S: NativeScalar>(
    a: MixedInput<'_>,
    b: MixedInput<'_>,
    c: MatrixViewMut<'_, S>,
) {
    let mut scratch = LocalScratch([core::mem::MaybeUninit::uninit(); LOCAL_SCRATCH_BYTES]);
    S::dispatch_mixed(
        a,
        b,
        c,
        Accum::Replace,
        S::ONE,
        Executor::Seq,
        MemStack::new(&mut scratch.0),
    );
}

// Expose fixed-shape dimensions to the shared engine so small products can be
// unrolled without probing a local scratch frame.
#[inline(always)]
pub(super) fn multiply<Q: NativeInput + Mul<T>, T: NativeInput>(
    left: MatrixView<'_, Q>,
    right: MatrixView<'_, T>,
    output: MatrixViewMut<'_, Q::Output>,
) where
    Q::Output: NativeOutput,
{
    assert_eq!(left.ncols(), right.nrows());
    assert_eq!(output.shape(), (left.nrows(), right.ncols()));
    let a = Q::Scalar::into_mixed_input(cast_input(left));
    let b = T::Scalar::into_mixed_input(cast_input(right));
    let c = cast_output(output);
    if left.nrows() < 4
        || right.ncols() < 4
        || left.ncols() < 8
        || (left.nrows() <= 8 && right.ncols() <= 8 && left.ncols() <= 8)
    {
        <Q::Output as Coordinate>::Scalar::dispatch_mixed(
            a,
            b,
            c,
            Accum::Replace,
            <Q::Output as Coordinate>::Scalar::ONE,
            Executor::Seq,
            MemStack::new(&mut []),
        );
    } else {
        dispatch_with_local_scratch(a, b, c);
    }
}

#[inline(never)]
fn dispatch_complex_with_local_scratch<S: GemmScalar>(
    a: MatrixView<'_, S>,
    b: MatrixView<'_, S>,
    c: MatrixViewMut<'_, S>,
) {
    let mut scratch = LocalScratch([core::mem::MaybeUninit::uninit(); LOCAL_SCRATCH_BYTES]);
    gemmstone_kernels::gemm_with_options(
        a,
        b,
        c,
        Accum::Replace,
        S::ONE,
        Executor::Seq,
        seq_gemm_options(Executor::Seq),
        MemStack::new(&mut scratch.0),
    )
    .expect("validated complex GEMM shapes");
}

#[inline(always)]
pub(super) fn complex_multiply<S, Q, R>(
    left: MatrixView<'_, thaum::Complex<Q>>,
    right: MatrixView<'_, thaum::Complex<R>>,
    output: MatrixViewMut<'_, thaum::Complex<Q::Output>>,
) where
    S: GemmScalar,
    Q: Copy + Mul<R>,
    R: Copy,
    Q::Output: Copy,
    thaum::Complex<Q>: thaum::ScalarStorage<S>,
    thaum::Complex<R>: thaum::ScalarStorage<S>,
    thaum::Complex<Q::Output>: thaum::ScalarStorage<S>,
{
    assert_eq!(left.ncols(), right.nrows());
    assert_eq!(output.shape(), (left.nrows(), right.ncols()));
    let a = <thaum::Complex<Q> as thaum::ScalarStorage<S>>::scalar_view(left);
    let b = <thaum::Complex<R> as thaum::ScalarStorage<S>>::scalar_view(right);
    let c = <thaum::Complex<Q::Output> as thaum::ScalarStorage<S>>::scalar_view_mut(output);
    if left.nrows() < 4
        || right.ncols() < 4
        || left.ncols() < 8
        || (left.nrows() <= 8 && right.ncols() <= 8 && left.ncols() <= 8)
    {
        gemmstone_kernels::gemm_with_options(
            a,
            b,
            c,
            Accum::Replace,
            S::ONE,
            Executor::Seq,
            seq_gemm_options(Executor::Seq),
            MemStack::new(&mut []),
        )
        .expect("validated complex GEMM shapes");
    } else {
        dispatch_complex_with_local_scratch(a, b, c);
    }
}

#[inline(always)]
pub(super) fn complex_multiply_with_scratch<S, Q, R>(
    left: MatrixView<'_, thaum::Complex<Q>>,
    right: MatrixView<'_, thaum::Complex<R>>,
    output: MatrixViewMut<'_, thaum::Complex<Q::Output>>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) where
    S: GemmScalar,
    Q: Copy + Mul<R>,
    R: Copy,
    Q::Output: Copy,
    thaum::Complex<Q>: thaum::ScalarStorage<S>,
    thaum::Complex<R>: thaum::ScalarStorage<S>,
    thaum::Complex<Q::Output>: thaum::ScalarStorage<S>,
{
    let a = <thaum::Complex<Q> as thaum::ScalarStorage<S>>::scalar_view(left);
    let b = <thaum::Complex<R> as thaum::ScalarStorage<S>>::scalar_view(right);
    let c = <thaum::Complex<Q::Output> as thaum::ScalarStorage<S>>::scalar_view_mut(output);
    gemmstone_kernels::gemm_with_options(
        a,
        b,
        c,
        Accum::Replace,
        S::ONE,
        exec,
        seq_gemm_options(exec),
        stack,
    )
    .expect("validated complex GEMM shapes");
}

#[inline(always)]
pub(super) fn complex_apply<S, Q, R>(
    left: MatrixView<'_, thaum::Complex<Q>>,
    right: VectorView<'_, thaum::Complex<R>>,
    output: VectorViewMut<'_, thaum::Complex<Q::Output>>,
) where
    S: GemmScalar,
    Q: Copy + Mul<R>,
    R: Copy,
    Q::Output: Copy,
    thaum::Complex<Q>: thaum::ScalarStorage<S>,
    thaum::Complex<R>: thaum::ScalarStorage<S>,
    thaum::Complex<Q::Output>: thaum::ScalarStorage<S>,
{
    assert_eq!(left.ncols(), right.len());
    assert_eq!(left.nrows(), output.len());
    let a = <thaum::Complex<Q> as thaum::ScalarStorage<S>>::scalar_view(left);
    let x = <thaum::Complex<R> as thaum::ScalarStorage<S>>::scalar_vector_view(right);
    let y = <thaum::Complex<Q::Output> as thaum::ScalarStorage<S>>::scalar_vector_view_mut(output);
    gemmstone_kernels::panel::gemv(a, ConjTrans::NoTrans, x, y, Accum::Replace, S::ONE)
        .expect("validated complex GEMV shapes");
}

#[cfg(test)]
mod output_tests {
    use thaum::ScalarStorage;
    #[test]
    fn registered_output_bits_match_canonical_scalars() {
        fn check32<Q: super::NativeOutput<Scalar = f32> + super::NativeInput<Scalar = f32>>() {
            for bits in [
                0u32,
                0x8000_0000,
                1,
                0x3f80_0000,
                0x7f80_0000,
                0xff80_0000,
                0x7fc0_1234,
            ] {
                let mut values = [Q::from_si(0.0)];
                <Q as ScalarStorage<f32>>::scalars_mut(&mut values)[0] = f32::from_bits(bits);
                assert_eq!(values[0].into_si().to_bits(), bits);
                assert_eq!(
                    <Q as ScalarStorage<f32>>::scalars(&values)[0].to_bits(),
                    bits
                );
            }
        }
        fn check64<Q: super::NativeOutput<Scalar = f64> + super::NativeInput<Scalar = f64>>() {
            for bits in [
                0u64,
                0x8000_0000_0000_0000,
                1,
                0x3ff0_0000_0000_0000,
                0x7ff0_0000_0000_0000,
                0xfff0_0000_0000_0000,
                0x7ff8_0000_dead_beef,
            ] {
                let mut values = [Q::from_si(0.0)];
                <Q as ScalarStorage<f64>>::scalars_mut(&mut values)[0] = f64::from_bits(bits);
                assert_eq!(values[0].into_si().to_bits(), bits);
                assert_eq!(
                    <Q as ScalarStorage<f64>>::scalars(&values)[0].to_bits(),
                    bits
                );
            }
        }
        check32::<f32>();
        check64::<f64>();
        check32::<thaum::Number<f32>>();
        check64::<thaum::Number<f64>>();
        macro_rules! check {
            ($ty:ty,f32) => {
                check32::<$ty>()
            };
            ($ty:ty,f64) => {
                check64::<$ty>()
            };
        }
        thaum::__thaum_linear_kinds!(f32, check);
        thaum::__thaum_linear_kinds!(f64, check);
    }

    #[test]
    fn absolute_temperature_input_bits_are_canonical_kelvin() {
        for value in [
            0.0,
            1.0,
            f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let q = thaum::f32::kelvin.at(value);
            let scalar = thaum::f32::Temperature::scalars(&[q])[0];
            assert_eq!(scalar.to_bits(), q.in_unit(thaum::f32::kelvin).to_bits());
        }
        for value in [
            0.0,
            1.0,
            f64::from_bits(1),
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let q = thaum::f64::kelvin.at(value);
            let scalar = thaum::f64::Temperature::scalars(&[q])[0];
            assert_eq!(scalar.to_bits(), q.in_unit(thaum::f64::kelvin).to_bits());
        }
    }

    #[test]
    fn scalar_stores_into_quantity_siblings_preserve_shared_cells() {
        fn check<Q: super::NativeOutput>() {
            use crate::{DynamicMatrix, MatrixLayout};
            use thaum::{One, RealScalar};
            let mut parent = DynamicMatrix::from_fn_with_layout(
                MatrixLayout::row_major(5, 13, 17).unwrap(),
                Q::from_si(Q::Scalar::from_usize(99).unwrap()),
                |r, c| Q::from_si(Q::Scalar::from_usize(r + c).unwrap()),
            )
            .unwrap();
            {
                let (left, mut right) = parent.view_mut().split_at_columns(7).unwrap();
                let left = left.as_view();
                let row = left.row(1).unwrap();
                let shared = row.as_slice().unwrap();
                let expected_strides = right.strides();
                let mut right_scalars = super::cast_output(right.reborrow());
                assert_eq!(right_scalars.strides(), expected_strides);
                for r in 0..5 {
                    for c in 0..6 {
                        right_scalars[(r, c)] = Q::Scalar::one();
                    }
                }
                for (c, value) in shared.iter().enumerate() {
                    assert!(value.into_si() == Q::Scalar::from_usize(1 + c).unwrap());
                }
            }
            for r in 0..5 {
                for c in 0..13 {
                    let expected = if c < 7 {
                        Q::Scalar::from_usize(r + c).unwrap()
                    } else {
                        Q::Scalar::one()
                    };
                    assert!(parent[(r, c)].into_si() == expected);
                }
                assert!(
                    parent.as_buffer()[r * 17 + 13..(r + 1) * 17]
                        .iter()
                        .all(|q| q.into_si() == Q::Scalar::from_usize(99).unwrap())
                );
            }
        }
        check::<thaum::f32::Force>();
        check::<thaum::f64::Force>();
    }
}
