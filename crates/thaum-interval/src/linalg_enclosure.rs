//! Dense LU requires a sealed `KernelScalar`. Intervals use the enclosure solver below.
//! ```compile_fail
//! use thaum_interval::Enclosure;
//! use gemmstone_dense::Lu;
//! fn bad(m: gemmstone_core::MatrixView<'_, Enclosure<f64>>, stack: &mut gemmstone_core::MemStack) {
//!     let _ = Lu::factor_with_scratch(m, gemmstone_dense::LuOptions::default().equilibrate(false), gemmstone_core::Executor::Seq, &mut *stack);
//! }
//! ```
//!
//! Certified interval linear system enclosures `[A] * x = [b]` via Krawczyk contraction.
//!
//! Couples [`Enclosure<Q>`] outward-rounded interval arithmetic with `gemmstone_dense::Lu`
//! midpoint preconditioning with the `linalg` feature.
//!
//! Given a square `n × n` interval matrix `[A]` and length-`n` interval right-hand
//! side `[b]`, the solver:
//! 1. Factors `A_tilde = mid([A])` via `gemmstone_dense::Lu` to obtain an approximate
//!    floating-point inverse `R ≈ A_tilde⁻¹` and midpoint iterate
//!    `x_tilde = R * mid([b])`.
//! 2. Evaluates the outward-rounded residual enclosure `[z] = [R] * ([b] - [A] * [x_tilde])`
//!    and contraction matrix `[C] = I - [R] * [A]`.
//! 3. Verifies the infinity-norm bound `‖[C]‖∞ < 1` with upward rounding and
//!    inflates `[z]` to a candidate box `[Δ]`. It iterates the Krawczyk map
//!    `K([Δ]) = [z] + [C] [Δ]` until the result lies strictly inside `[Δ]`
//!    in every coordinate.
//! 4. The norm bound ensures every `A ∈ [A]` is nonsingular. By Brouwer's
//!    fixed-point theorem, the inclusion guarantees that `[x_tilde] + K([Δ])`
//!    contains every solution `A⁻¹ b` for `A ∈ [A]` and `b ∈ [b]`.
//!    If verification fails, the solver returns [`EnclosureSolveError::ContractionFailed`].

use alloc::vec::Vec;
use core::ops::{Add, Div, Mul, Sub};

use super::{Enclosure, EnclosureScalar, EnclosureValue, Endpoint};
use broomstick_interval::conversion::Rounding;
use thaum::{Coordinate, Matrix, RealScalar, Vector};
use thaum_arrays::{
    DynamicMatrix, DynamicVector, GemmProduct, MatrixView, VectorView, VectorViewMut,
};

/// Backing floating-point precisions supported by [`krawczyk_solve`].
pub trait KrawczykScalar:
    RealScalar + EnclosureScalar + EnclosureValue<Scalar = Self> + gemmstone_kernels::GemmScalar
{
}

impl KrawczykScalar for f32 {}
impl KrawczykScalar for f64 {}

/// Failures when attempting to compute a certified interval linear system enclosure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum EnclosureSolveError {
    /// The coefficient matrix was not square or did not match the right-hand side length.
    #[error("interval matrix shape {matrix:?} is incompatible with {rhs} right-hand side entries")]
    DimensionMismatch {
        /// Shape `(rows, cols)` of the interval coefficient matrix.
        matrix: (usize, usize),
        /// Number of entries in the right-hand side vector.
        rhs: usize,
    },
    /// At least one entry in `[A]` or `[b]` was empty.
    #[error("interval linear system contains an empty enclosure")]
    EmptyInput,
    /// At least one entry in `[A]` or `[b]` was unbounded.
    #[error("interval linear system contains an unbounded enclosure")]
    UnboundedInput,
    /// Midpoint factorization or Krawczyk contraction failed to certify solution containment.
    #[error("Krawczyk contraction failed to certify nonsingularity and solution containment")]
    ContractionFailed,
    /// Shape validation or buffer allocation failed.
    #[error(transparent)]
    Shape(#[from] thaum::ShapeError),
    /// Scratch workspace for the dense midpoint LU factorization could not be allocated.
    #[error("unable to allocate factorization scratch space")]
    ScratchAllocation,
}

fn reserved<T>(elements: usize) -> Result<Vec<T>, EnclosureSolveError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|_| thaum::ShapeError::AllocationFailed { elements })?;
    Ok(values)
}

fn empty_buffer<F: KrawczykScalar>(len: usize) -> Result<Vec<Enclosure<F>>, EnclosureSolveError> {
    let mut values = reserved(len)?;
    values.resize(len, Enclosure::<F>::empty());
    Ok(values)
}

const MAX_KRAWCZYK_ITERATIONS: usize = 20;
const POST_VERIFICATION_REFINEMENTS: usize = 2;

/// Enclose every solution `x = A⁻¹ b` for `A ∈ [A]` and `b ∈ [b]` in a square
/// interval system. The result preserves physical quantity types (`X = B / A`).
///
/// Supports both dimensionless systems (`Enclosure<Number>`, `Enclosure<f64>`, `Enclosure<f32>`)
/// and homogeneous typed physical systems (such as `Enclosure<ElectricalConductance>`
/// matrices with `Enclosure<Current>` right-hand sides yielding `Enclosure<Voltage>`).
///
/// ```
/// use thaum_arrays::f64::*;
/// use thaum_interval::{Enclosure,krawczyk_solve};
///
/// let g1 = Enclosure::from_bounds(0.99 * siemens, 1.01 * siemens)?;
/// let g2 = Enclosure::from_bounds(1.98 * siemens, 2.02 * siemens)?;
/// let a = DynamicMatrix::from_row_major_vec(2, 2, vec![
///     g1 + g2, -g2,
///     -g2, g2 + g1,
/// ])?;
/// let b = DynamicVector::from(vec![
///     Enclosure::point(3.0 * ampere)?,
///     Enclosure::point(0.0 * ampere)?,
/// ]);
///
/// let v: DynamicVector<Enclosure<Voltage>> = krawczyk_solve(a.view(), b.view())?;
/// assert!(v[0].contains(1.8 * volt));
/// assert!(v[1].contains(1.2 * volt));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Returns [`EnclosureSolveError::DimensionMismatch`] if `a` is not square or does not match
/// `b`, [`EnclosureSolveError::EmptyInput`] or [`EnclosureSolveError::UnboundedInput`] if any
/// entry of `a` or `b` is empty or unbounded, [`EnclosureSolveError::ContractionFailed`] if
/// verification fails to certify nonsingularity and containment, or
/// [`EnclosureSolveError::Shape`] / [`EnclosureSolveError::ScratchAllocation`] if workspace
/// allocation fails.
pub fn krawczyk_solve<A, B>(
    a: MatrixView<'_, Enclosure<A>>,
    b: VectorView<'_, Enclosure<B>>,
) -> Result<DynamicVector<Enclosure<<B as Div<A>>::Output>>, EnclosureSolveError>
where
    A: Coordinate
        + EnclosureValue<Scalar = <A as Coordinate>::Scalar>
        + Mul<<B as Div<A>>::Output, Output = B>,
    B: Coordinate<Scalar = <A as Coordinate>::Scalar>
        + EnclosureValue<Scalar = <A as Coordinate>::Scalar>
        + Div<A>,
    <B as Div<A>>::Output: Coordinate<Scalar = <A as Coordinate>::Scalar>
        + EnclosureValue<Scalar = <A as Coordinate>::Scalar>
        + Add<Output = <B as Div<A>>::Output>
        + Sub<Output = <B as Div<A>>::Output>,
    <A as Coordinate>::Scalar: KrawczykScalar,
{
    krawczyk_solve_with_exec(a, b, gemmstone_core::Executor::Seq)
}

/// Variant of [`krawczyk_solve`] accepting an explicit `gemmstone` [`Executor`](gemmstone_core::Executor)
/// for the dense midpoint LU factorization and multi-RHS inverse preconditioning step.
///
/// # Errors
///
/// Returns [`EnclosureSolveError::DimensionMismatch`] if `a` is not square or does not match
/// `b`, [`EnclosureSolveError::EmptyInput`] or [`EnclosureSolveError::UnboundedInput`] if any
/// entry of `a` or `b` is empty or unbounded, [`EnclosureSolveError::ContractionFailed`] if
/// verification fails to certify nonsingularity and containment, or
/// [`EnclosureSolveError::Shape`] / [`EnclosureSolveError::ScratchAllocation`] if workspace
/// allocation fails.
pub fn krawczyk_solve_with_exec<A, B>(
    a: MatrixView<'_, Enclosure<A>>,
    b: VectorView<'_, Enclosure<B>>,
    exec: gemmstone_core::Executor<'_>,
) -> Result<DynamicVector<Enclosure<<B as Div<A>>::Output>>, EnclosureSolveError>
where
    A: Coordinate
        + EnclosureValue<Scalar = <A as Coordinate>::Scalar>
        + Mul<<B as Div<A>>::Output, Output = B>,
    B: Coordinate<Scalar = <A as Coordinate>::Scalar>
        + EnclosureValue<Scalar = <A as Coordinate>::Scalar>
        + Div<A>,
    <B as Div<A>>::Output: Coordinate<Scalar = <A as Coordinate>::Scalar>
        + EnclosureValue<Scalar = <A as Coordinate>::Scalar>
        + Add<Output = <B as Div<A>>::Output>
        + Sub<Output = <B as Div<A>>::Output>,
    <A as Coordinate>::Scalar: KrawczykScalar,
{
    type F<A> = <A as Coordinate>::Scalar;
    type X<A, B> = <B as Div<A>>::Output;

    let (nrows, ncols) = a.shape();
    if nrows != ncols || b.len() != nrows {
        return Err(EnclosureSolveError::DimensionMismatch {
            matrix: (nrows, ncols),
            rhs: b.len(),
        });
    }
    let n = nrows;
    if n == 0 {
        return Ok(DynamicVector::from(Vec::new()));
    }

    // Reinterpret typed enclosures into canonical SI scalar enclosures preserving exact endpoint bits.
    let area = n
        .checked_mul(n)
        .ok_or(thaum::ShapeError::DimensionOverflow { rows: n, cols: n })?;
    let mut a_scalar = reserved(area)?;
    for r in 0..n {
        for c in 0..n {
            a_scalar.push(to_scalar_enclosure::<A>(a[(r, c)])?);
        }
    }
    let mut b_scalar = reserved(n)?;
    for i in 0..n {
        b_scalar.push(to_scalar_enclosure::<B>(b[i])?);
    }

    let x_scalar = krawczyk_solve_scalar::<F<A>>(n, &a_scalar, &b_scalar, exec)?;
    let mut x_typed = reserved(n)?;
    x_typed.extend(x_scalar.into_iter().map(from_scalar_enclosure::<X<A, B>>));
    Ok(DynamicVector::from(x_typed))
}

/// Fixed-size `N × N` wrapper around [`krawczyk_solve`] for stack-sized [`Matrix`] and [`Vector`].
///
/// # Errors
///
/// Returns [`EnclosureSolveError::EmptyInput`] or [`EnclosureSolveError::UnboundedInput`] if
/// any entry of `a` or `b` is empty or unbounded, [`EnclosureSolveError::ContractionFailed`]
/// if verification fails to certify nonsingularity and containment, or
/// [`EnclosureSolveError::Shape`] / [`EnclosureSolveError::ScratchAllocation`] if workspace
/// allocation fails.
pub fn krawczyk_solve_fixed<A, B, const N: usize>(
    a: &Matrix<Enclosure<A>, N, N>,
    b: &Vector<Enclosure<B>, N>,
) -> Result<Vector<Enclosure<<B as Div<A>>::Output>, N>, EnclosureSolveError>
where
    A: Coordinate
        + EnclosureValue<Scalar = <A as Coordinate>::Scalar>
        + Mul<<B as Div<A>>::Output, Output = B>,
    B: Coordinate<Scalar = <A as Coordinate>::Scalar>
        + EnclosureValue<Scalar = <A as Coordinate>::Scalar>
        + Div<A>,
    <B as Div<A>>::Output: Coordinate<Scalar = <A as Coordinate>::Scalar>
        + EnclosureValue<Scalar = <A as Coordinate>::Scalar>
        + Add<Output = <B as Div<A>>::Output>
        + Sub<Output = <B as Div<A>>::Output>,
    <A as Coordinate>::Scalar: KrawczykScalar,
{
    let dyn_sol = krawczyk_solve(a.view(), b.view())?;
    Ok(Vector::from_array(core::array::from_fn(|i| dyn_sol[i])))
}

#[inline]
fn to_scalar_enclosure<Q>(enc: Enclosure<Q>) -> Result<Enclosure<Q::Scalar>, EnclosureSolveError>
where
    Q: EnclosureValue,
    Q::Scalar: KrawczykScalar,
{
    let Some((lo, hi)) = enc.inner.endpoints() else {
        return Err(EnclosureSolveError::EmptyInput);
    };
    if !lo.is_finite() || !hi.is_finite() {
        return Err(EnclosureSolveError::UnboundedInput);
    }
    Ok(Enclosure::raw(Some((lo, hi))))
}

#[inline]
fn from_scalar_enclosure<Q>(enc: Enclosure<Q::Scalar>) -> Enclosure<Q>
where
    Q: EnclosureValue,
    Q::Scalar: KrawczykScalar,
{
    Enclosure::raw(enc.inner.endpoints())
}

fn safe_power_of_two_scale<F: KrawczykScalar>(max_mag: f64, exp_limit: i32) -> (i32, F) {
    if !(max_mag > 0.0 && max_mag.is_finite()) {
        return (0, F::ONE);
    }
    let exp = ((max_mag.to_bits() >> 52) as i32) - 1023;
    let shift = (-exp).clamp(-exp_limit, exp_limit);
    let scale_f64 = f64::from_bits(((shift + 1023) as u64) << 52);
    (shift, <F as RealScalar>::from_f64(scale_f64))
}

fn endpoint_exponent_safe<F: KrawczykScalar>(enc: Enclosure<F>, shift: i32, max_exp: i32) -> bool {
    let Some((lo, hi)) = enc.inner.endpoints() else {
        return false;
    };
    for v in [lo.to_float(), hi.to_float()] {
        let abs = RealScalar::to_f64(v).abs();
        if abs == 0.0 {
            continue;
        }
        if !abs.is_finite() {
            return false;
        }
        let exp = ((abs.to_bits() >> 52) as i32) - 1023;
        let shifted = exp + shift;
        if shifted > max_exp || shifted < -max_exp {
            return false;
        }
    }
    true
}

type EquilibratedSystem<F> = (Vec<Enclosure<F>>, Vec<Enclosure<F>>, Vec<F>);

/// Exact power-of-two row/column equilibration `D_r [A] D_c` when safe against
/// exponent overflow/underflow. Multiplying binary endpoints by a normal power
/// of two introduces zero rounding error and preserves exact containment.
fn equilibrate_power_of_two<F: KrawczykScalar>(
    n: usize,
    a_flat: &[Enclosure<F>],
    b_slice: &[Enclosure<F>],
) -> Result<EquilibratedSystem<F>, EnclosureSolveError> {
    let (exp_limit, max_exp) = if Endpoint::<F>::BITS == 32 {
        (50_i32, 110_i32)
    } else {
        (450_i32, 950_i32)
    };

    let mut a_eq = reserved(a_flat.len())?;
    a_eq.extend_from_slice(a_flat);
    let mut b_eq = reserved(n)?;
    b_eq.extend_from_slice(b_slice);

    // Row equilibration D_r.
    for i in 0..n {
        let mut r_max = 0.0_f64;
        for j in 0..n {
            let (lo, hi) = a_eq[i * n + j].inner.endpoints().expect("checked bounded");
            let mag = RealScalar::to_f64(lo.abs().max(hi.abs()).to_float());
            if mag > r_max {
                r_max = mag;
            }
        }
        let (shift, scale_f) = safe_power_of_two_scale::<F>(r_max, exp_limit);
        if shift == 0 {
            continue;
        }
        let row_safe = endpoint_exponent_safe(b_eq[i], shift, max_exp)
            && (0..n).all(|j| endpoint_exponent_safe(a_eq[i * n + j], shift, max_exp));
        if row_safe {
            let s =
                Enclosure::point(scale_f).map_err(|_| EnclosureSolveError::ContractionFailed)?;
            b_eq[i] *= s;
            for j in 0..n {
                a_eq[i * n + j] *= s;
            }
        }
    }

    // Column equilibration D_c.
    let mut col_scales = reserved(n)?;
    for j in 0..n {
        let mut c_max = 0.0_f64;
        for i in 0..n {
            let (lo, hi) = a_eq[i * n + j].inner.endpoints().expect("checked bounded");
            let mag = RealScalar::to_f64(lo.abs().max(hi.abs()).to_float());
            if mag > c_max {
                c_max = mag;
            }
        }
        let (shift, scale_f) = safe_power_of_two_scale::<F>(c_max, exp_limit);
        let col_safe =
            shift != 0 && (0..n).all(|i| endpoint_exponent_safe(a_eq[i * n + j], shift, max_exp));
        if col_safe {
            let s =
                Enclosure::point(scale_f).map_err(|_| EnclosureSolveError::ContractionFailed)?;
            for i in 0..n {
                a_eq[i * n + j] *= s;
            }
            col_scales.push(scale_f);
        } else {
            col_scales.push(F::ONE);
        }
    }

    Ok((a_eq, b_eq, col_scales))
}

fn krawczyk_solve_scalar<F: KrawczykScalar>(
    n: usize,
    a_flat: &[Enclosure<F>],
    b_slice: &[Enclosure<F>],
    exec: gemmstone_core::Executor<'_>,
) -> Result<Vec<Enclosure<F>>, EnclosureSolveError> {
    // 0. Exact power-of-two equilibration D_r [A] D_c y = D_r [b], x = D_c y.
    let (a_eq, b_eq, col_scales) = equilibrate_power_of_two(n, a_flat, b_slice)?;

    // 1. Build floating-point midpoint matrix mid([A_eq]) and midpoint vector mid([b_eq]).
    let mut a_mid = gemmstone_dense::Mat::<F>::try_zeros(n, n)?;
    for i in 0..n {
        for j in 0..n {
            a_mid[(i, j)] = a_eq[i * n + j]
                .midpoint()
                .ok_or(EnclosureSolveError::UnboundedInput)?;
        }
    }
    let mut b_mid = reserved(n)?;
    for &bi in &b_eq {
        b_mid.push(bi.midpoint().ok_or(EnclosureSolveError::UnboundedInput)?);
    }

    // 2. Factor mid([A]) via `gemmstone_dense::Lu` to approximate its inverse R
    //    and the midpoint solution x_tilde = R * mid([b]).
    let scratch_req = gemmstone_dense::Lu::<F>::factor_scratch_req(n, exec)
        .or(gemmstone_dense::Lu::<F>::solve_scratch_req_for(n, n, exec));
    let mut scratch_buf = gemmstone_core::MemBuffer::try_new(scratch_req)
        .map_err(|_| EnclosureSolveError::ScratchAllocation)?;
    let stack = gemmstone_core::MemStack::new(&mut scratch_buf);

    let lu = gemmstone_dense::Lu::factor_with_scratch(
        a_mid.view(),
        gemmstone_dense::LuOptions::default(),
        exec,
        &mut *stack,
    )
    .map_err(|_| EnclosureSolveError::ContractionFailed)?;

    let mut r_mat = gemmstone_dense::Mat::<F>::try_zeros(n, n)?;
    for i in 0..n {
        r_mat[(i, i)] = F::ONE;
    }
    lu.solve_in_place(
        r_mat.view_mut(),
        gemmstone_dense::ConjTrans::NoTrans,
        exec,
        &mut *stack,
    )
    .map_err(|_| EnclosureSolveError::ContractionFailed)?;

    let mut r_enc_flat = reserved(a_flat.len())?;
    let mut x_tilde = reserved(n)?;
    let mut x_tilde_enc = reserved(n)?;
    for i in 0..n {
        let mut acc = F::ZERO;
        for j in 0..n {
            let rij = r_mat[(i, j)];
            if !gemmstone_core::Arithmetic::is_finite(rij) {
                return Err(EnclosureSolveError::ContractionFailed);
            }
            r_enc_flat
                .push(Enclosure::point(rij).map_err(|_| EnclosureSolveError::ContractionFailed)?);
            acc = gemmstone_core::Arithmetic::mul_add(rij, b_mid[j], acc);
        }
        if !gemmstone_core::Arithmetic::is_finite(acc) {
            return Err(EnclosureSolveError::ContractionFailed);
        }
        x_tilde.push(acc);
        x_tilde_enc
            .push(Enclosure::point(acc).map_err(|_| EnclosureSolveError::ContractionFailed)?);
    }

    let a_mat = DynamicMatrix::from_row_major_vec(n, n, a_eq)
        .map_err(|_| EnclosureSolveError::ContractionFailed)?;
    let r_enc_mat = DynamicMatrix::from_row_major_vec(n, n, r_enc_flat)
        .map_err(|_| EnclosureSolveError::ContractionFailed)?;

    // 3. Certified outward-rounded residual [z] = R * ([b] - [A] * x_tilde).
    //    Parenthesization `([b] - [A] * x_tilde)` BEFORE multiplying by `R` is mandatory!
    let mut a_xtilde = empty_buffer::<F>(n)?;
    <Enclosure<F> as GemmProduct<Enclosure<F>>>::apply(
        a_mat.view(),
        VectorView::from_slice(&x_tilde_enc),
        VectorViewMut::from_slice(&mut a_xtilde),
    );

    let mut residual = reserved(n)?;
    for i in 0..n {
        let ri = b_eq[i] - a_xtilde[i];
        if !ri.is_bounded() {
            return Err(EnclosureSolveError::ContractionFailed);
        }
        residual.push(ri);
    }

    let mut z_vec = empty_buffer::<F>(n)?;
    <Enclosure<F> as GemmProduct<Enclosure<F>>>::apply(
        r_enc_mat.view(),
        VectorView::from_slice(&residual),
        VectorViewMut::from_slice(&mut z_vec),
    );
    for &zi in &z_vec {
        if !zi.is_bounded() {
            return Err(EnclosureSolveError::ContractionFailed);
        }
    }

    // 4. Certified contraction matrix [C] = I - R * [A].
    let mut ra_mat = DynamicMatrix::from_row_major_vec(n, n, empty_buffer::<F>(a_flat.len())?)
        .map_err(|_| EnclosureSolveError::ContractionFailed)?;
    <Enclosure<F> as GemmProduct<Enclosure<F>>>::gemm(
        r_enc_mat.view(),
        a_mat.view(),
        ra_mat.view_mut(),
    );

    let zero_pt = Enclosure::point(F::ZERO).expect("zero is a finite point");
    let one_pt = Enclosure::point(F::ONE).expect("one is a finite point");
    let mut c_flat = reserved(a_flat.len())?;
    let one_enc = Endpoint::<F>::from_float(F::ONE);
    let mut max_row_norm = Endpoint::<F>::ZERO;

    for i in 0..n {
        let mut row_sum = Endpoint::<F>::ZERO;
        for j in 0..n {
            let diag = if i == j { one_pt } else { zero_pt };
            let cij = diag - ra_mat[(i, j)];
            let Some((lo, hi)) = cij.inner.endpoints() else {
                return Err(EnclosureSolveError::ContractionFailed);
            };
            if !lo.is_finite() || !hi.is_finite() {
                return Err(EnclosureSolveError::ContractionFailed);
            }
            let mag = lo.abs().max(hi.abs());
            // Certified upward-rounded row 1-norm accumulation.
            row_sum = row_sum
                .add_round(mag, Rounding::Up)
                .map_err(|_| EnclosureSolveError::ContractionFailed)?;
            c_flat.push(cij);
        }
        if !row_sum.is_finite() {
            return Err(EnclosureSolveError::ContractionFailed);
        }
        max_row_norm = max_row_norm.max(row_sum);
    }

    // 5. Strict interior inclusion `K([Δ]) ⊂ int([Δ])` (Rump's theorem / Brouwer
    //    fixed-point theorem) certifies both `ρ(|I - R A|) < 1` (nonsingularity of
    //    R and every A ∈ [A]) and solution containment even when `‖[C]‖∞ >= 1`.
    let c_mat = DynamicMatrix::from_row_major_vec(n, n, c_flat)
        .map_err(|_| EnclosureSolveError::ContractionFailed)?;

    // 6. Construct the initial inflated candidate box [Δ] around [z].
    let alpha_f64: f64 = RealScalar::to_f64(max_row_norm.to_float());
    let inv_one_minus_alpha = if max_row_norm < one_enc {
        1.0_f64 / (1.0_f64 - alpha_f64).max(1e-12_f64)
    } else {
        4.0_f64
    };
    let mut z_inf_f64 = 0.0_f64;
    for &zi in &z_vec {
        let (lo, hi) = zi.inner.endpoints().expect("checked bounded");
        let mag = RealScalar::to_f64(lo.abs().max(hi.abs()).to_float());
        if mag > z_inf_f64 {
            z_inf_f64 = mag;
        }
    }
    let x_inf_f64 = x_tilde
        .iter()
        .fold(0.0_f64, |m, &v| m.max(RealScalar::to_f64(v).abs()));

    // A subnormal padding floor gives [Δ] a nonempty interior
    // even when `[z] == [0, 0]` on an exact floating-point system.
    let subnormal_pad = Endpoint::<F>::from_bits(4);
    let eps_f64 = RealScalar::to_f64(F::EPSILON);
    let base_pad_f = <F as RealScalar>::from_f64(
        (z_inf_f64 * inv_one_minus_alpha * 0.25_f64).max(16.0_f64 * eps_f64 * x_inf_f64),
    );
    let base_pad = if gemmstone_core::Arithmetic::is_finite(base_pad_f) && base_pad_f > F::ZERO {
        Endpoint::from_float(base_pad_f).max(subnormal_pad)
    } else {
        subnormal_pad
    };

    let rel_scale = Endpoint::<F>::from_float(<F as RealScalar>::from_f64(0.125_f64));
    let mut delta = inflate_box::<F>(&z_vec, rel_scale, base_pad)?;
    let mut c_delta = empty_buffer::<F>(n)?;
    let mut k_vec = empty_buffer::<F>(n)?;

    // 7. Iterate K([Δ]) = [z] + [C] [Δ] until the result lies strictly inside [Δ].
    let mut certified = false;
    for _iter in 0..MAX_KRAWCZYK_ITERATIONS {
        <Enclosure<F> as GemmProduct<Enclosure<F>>>::apply(
            c_mat.view(),
            VectorView::from_slice(&delta),
            VectorViewMut::from_slice(&mut c_delta),
        );
        for i in 0..n {
            k_vec[i] = z_vec[i] + c_delta[i];
            if !k_vec[i].is_bounded() {
                return Err(EnclosureSolveError::ContractionFailed);
            }
        }

        if strict_interior_subset(&k_vec, &delta) {
            certified = true;
            // Intersecting a verified Krawczyk image with its parent box preserves
            // rigorous containment while tightening endpoints.
            for i in 0..n {
                delta[i] = k_vec[i].intersection(delta[i]);
            }
            break;
        }

        delta = inflate_box::<F>(&k_vec, rel_scale, subnormal_pad)?;
    }

    if !certified {
        return Err(EnclosureSolveError::ContractionFailed);
    }

    // Perform post-verification monotone Krawczyk intersection refinements.
    for _ in 0..POST_VERIFICATION_REFINEMENTS {
        <Enclosure<F> as GemmProduct<Enclosure<F>>>::apply(
            c_mat.view(),
            VectorView::from_slice(&delta),
            VectorViewMut::from_slice(&mut c_delta),
        );
        for i in 0..n {
            let next_i = (z_vec[i] + c_delta[i]).intersection(delta[i]);
            if next_i.is_bounded() {
                delta[i] = next_i;
            }
        }
    }

    // 8. Return outward-rounded [x] = D_c * ([x_tilde] + [Δ]).
    let mut solution = reserved(n)?;
    for i in 0..n {
        let yi = x_tilde_enc[i] + delta[i];
        let scale =
            Enclosure::point(col_scales[i]).map_err(|_| EnclosureSolveError::ContractionFailed)?;
        let xi = yi * scale;
        if !xi.is_bounded() {
            return Err(EnclosureSolveError::ContractionFailed);
        }
        solution.push(xi);
    }

    Ok(solution)
}

/// Check that `K([Δ])` lies strictly inside `[Δ]` along every coordinate.
/// Both endpoints must satisfy `Δᵢ.lo < Kᵢ.lo ≤ Kᵢ.hi < Δᵢ.hi`.
fn strict_interior_subset<F: KrawczykScalar>(
    inner: &[Enclosure<F>],
    outer: &[Enclosure<F>],
) -> bool {
    for (&k_i, &d_i) in inner.iter().zip(outer) {
        let (Some((k_lo, k_hi)), Some((d_lo, d_hi))) =
            (k_i.inner.endpoints(), d_i.inner.endpoints())
        else {
            return false;
        };
        if !d_lo.is_finite()
            || !d_hi.is_finite()
            || !k_lo.is_finite()
            || !k_hi.is_finite()
            || d_lo >= k_lo
            || k_hi >= d_hi
        {
            return false;
        }
    }
    true
}

/// Expand each end of `[lo, hi]` by
/// `max(rel * max(hi - lo, |lo|, |hi|), min_pad)` using directed kernel rounding.
fn inflate_box<F: KrawczykScalar>(
    src: &[Enclosure<F>],
    rel: Endpoint<F>,
    min_pad: Endpoint<F>,
) -> Result<Vec<Enclosure<F>>, EnclosureSolveError> {
    let mut out = reserved(src.len())?;
    for &item in src {
        let Some((lo, hi)) = item.inner.endpoints() else {
            return Err(EnclosureSolveError::ContractionFailed);
        };
        if !lo.is_finite() || !hi.is_finite() {
            return Err(EnclosureSolveError::ContractionFailed);
        }
        let width = hi
            .add_round(-lo, Rounding::Up)
            .map_err(|_| EnclosureSolveError::ContractionFailed)?;
        let mag = lo.abs().max(hi.abs());
        let ref_size = width.max(mag);
        let scaled_pad = rel
            .mul_round(ref_size, Rounding::Up)
            .map_err(|_| EnclosureSolveError::ContractionFailed)?;
        let pad = scaled_pad.max(min_pad);

        let new_lo = lo
            .add_round(-pad, Rounding::Down)
            .map_err(|_| EnclosureSolveError::ContractionFailed)?;
        let new_hi = hi
            .add_round(pad, Rounding::Up)
            .map_err(|_| EnclosureSolveError::ContractionFailed)?;
        if !new_lo.is_finite() || !new_hi.is_finite() {
            return Err(EnclosureSolveError::ContractionFailed);
        }
        out.push(Enclosure::raw(Some((new_lo, new_hi))));
    }
    Ok(out)
}
