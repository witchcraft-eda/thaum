use std::fmt;
use std::marker::PhantomData;
use std::ops::{Deref, Div, Mul};

use gemmstone::{ColPivQr, Mat, Svd, SvdJob};
use gemmstone_core::{
    Arithmetic, Executor, Float, KernelScalar, MatrixView, MemBuffer, ProductAccumulator, Scaled,
    VectorView, Zero,
};
use thaum::{Coordinate, PhysicalQuantity, ScalarStorage};
use thaum_arrays::{DynamicMatrix, DynamicVector};

use crate::SolveError;

/// Diagnostics returned by dense least-squares and minimum-norm solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeastSquaresReport<R> {
    /// Numerical rank used in the solve.
    pub rank: usize,
    /// Estimated 2-norm condition number (`σ_max / σ_min` for SVD, or `|R_{0,0} / R_{r-1,r-1}|`
    /// for QR; `+∞` if rank-deficient or `0` if empty).
    pub condition_number: R,
    /// Euclidean residual norm `‖A x − b‖₂` in canonical SI units of the right-hand side `b`.
    pub residual_norm_si: R,
    /// Relative residual `‖A x − b‖₂ / ‖b‖₂` (`0` when `‖b‖₂ == 0`).
    pub relative_residual: R,
}

impl<R: Copy> LeastSquaresReport<R> {
    /// Convert the canonical SI residual norm `‖A x − b‖₂` into a typed physical quantity `B`.
    #[inline]
    pub fn residual_norm<B: Coordinate<Scalar = R>>(&self) -> B {
        B::from_si(self.residual_norm_si)
    }
}

/// Solve rectangular least-squares and minimum-norm systems using `coefficient × unknown ≈ rhs`.
///
/// ```
/// use thaum_linalg::{f64::*, prelude::*};
///
/// let currents = DynamicMatrix::from_rows(vec![
///     vec![1.0 * ampere],
///     vec![1.0 * ampere],
///     vec![1.0 * ampere],
///     vec![1.0 * ampere],
/// ])?;
/// let voltages = DynamicVector::from_vec(vec![
///     11.0 * volt,
///     9.0 * volt,
///     11.0 * volt,
///     9.0 * volt,
/// ]);
///
/// let (resistances, report) = currents.solve_least_squares(&voltages)?;
///
/// assert_eq!(report.rank, 1);
/// assert!((resistances[0] - 10.0 * ohm).abs() < 1e-12 * ohm);
/// assert!((report.residual_norm::<Voltage>() - 2.0 * volt).abs() < 1e-12 * volt);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// Solution units are checked at compile time:
///
/// ```compile_fail
/// use thaum_linalg::{f64::*, prelude::*};
///
/// let currents = DynamicMatrix::from_rows(vec![
///     vec![1.0 * ampere],
///     vec![2.0 * ampere],
/// ])
/// .unwrap();
/// let voltages = DynamicVector::from_vec(vec![10.0 * volt, 20.0 * volt]);
/// let (_wrong, _report): (DynamicVector<Length>, _) =
///     currents.solve_least_squares(&voltages).unwrap();
/// ```
pub trait DynamicLeastSquares<Q: PhysicalQuantity<T>, T: KernelScalar> {
    /// Compute a reusable column-pivoted Householder QR factorization (`A P = Q R`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Backend`] if the matrix contains non-finite values, allocation fails,
    /// or dense QR factorization fails.
    fn factor_qr(&self) -> Result<DynamicQr<Q, T>, SolveError>;

    /// Compute a reusable thin Singular Value Decomposition (`A = U Σ Vᴴ`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Backend`] if the matrix contains non-finite values, allocation fails,
    /// or dense SVD computation fails.
    fn factor_svd(&self) -> Result<DynamicSvd<Q, T>, SolveError>;

    /// Solve `min_x ‖A x − rhs‖₂` via column-pivoted QR, inferring solution units from
    /// `rhs / coefficient`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != nrows`, or
    /// [`SolveError::Backend`] if factorization, solving, or residual evaluation fails.
    fn solve_least_squares<B, X, S>(
        &self,
        rhs: &DynamicVector<B, S>,
    ) -> Result<(DynamicVector<X>, LeastSquaresReport<T::Real>), SolveError>
    where
        B: PhysicalQuantity<T> + Div<Q, Output = X>,
        X: PhysicalQuantity<T>,
        Q: Mul<X, Output = B>,
        S: Deref,
        S::Target: AsRef<[B]>,
    {
        self.factor_qr()?.solve_least_squares(rhs)
    }

    /// Solve the minimum-norm least-squares problem `x = A⁺ rhs` via thin SVD, inferring
    /// solution units from `rhs / coefficient`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != nrows`, or
    /// [`SolveError::Backend`] if SVD computation, solving, or residual evaluation fails.
    fn solve_min_norm<B, X, S>(
        &self,
        rhs: &DynamicVector<B, S>,
    ) -> Result<(DynamicVector<X>, LeastSquaresReport<T::Real>), SolveError>
    where
        B: PhysicalQuantity<T> + Div<Q, Output = X>,
        X: PhysicalQuantity<T>,
        Q: Mul<X, Output = B>,
        S: Deref,
        S::Target: AsRef<[B]>,
    {
        self.factor_svd()?.solve_min_norm(rhs)
    }
}

impl<Q: PhysicalQuantity<T>, T: KernelScalar, S: Deref> DynamicLeastSquares<Q, T>
    for DynamicMatrix<Q, S>
where
    S::Target: AsRef<[Q]>,
{
    fn factor_qr(&self) -> Result<DynamicQr<Q, T>, SolveError> {
        DynamicQr::factor_view(self.view())
    }

    fn factor_svd(&self) -> Result<DynamicSvd<Q, T>, SolveError> {
        DynamicSvd::compute_view(self.view())
    }
}

impl<Q: PhysicalQuantity<T>, T: KernelScalar> DynamicLeastSquares<Q, T> for MatrixView<'_, Q> {
    fn factor_qr(&self) -> Result<DynamicQr<Q, T>, SolveError> {
        DynamicQr::factor_view(*self)
    }

    fn factor_svd(&self) -> Result<DynamicSvd<Q, T>, SolveError> {
        DynamicSvd::compute_view(*self)
    }
}

/// Reusable column-pivoted Householder QR factorization (`A P = Q R`) with coefficients
/// of physical type `Q`.
///
/// Supports arbitrary `m × n` matrices across `f32`, `f64`, `Complex<f32>`, and `Complex<f64>`.
///
/// ```
/// use thaum_linalg::{f64::*, prelude::*};
///
/// let currents = DynamicMatrix::from_rows(vec![
///     vec![1.0 * ampere],
///     vec![2.0 * ampere],
///     vec![3.0 * ampere],
/// ])?;
/// let voltages = DynamicVector::from_vec(vec![10.0 * volt, 20.0 * volt, 30.0 * volt]);
///
/// let qr = DynamicQr::factor(&currents)?;
/// let (resistances, report) = qr.solve_least_squares(&voltages)?;
///
/// assert_eq!(qr.nrows(), 3);
/// assert_eq!(qr.ncols(), 1);
/// assert_eq!(report.rank, 1);
/// assert!((resistances[0] - 10.0 * ohm).abs() < 1e-12 * ohm);
/// assert!(report.residual_norm::<Voltage>() < 1e-12 * volt);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct DynamicQr<Q, T: KernelScalar> {
    qr: ColPivQr<T>,
    original: Mat<T>,
    coefficient: PhantomData<fn() -> Q>,
}

impl<Q, T: KernelScalar> Clone for DynamicQr<Q, T> {
    fn clone(&self) -> Self {
        Self {
            qr: self.qr.clone(),
            original: self.original.clone(),
            coefficient: PhantomData,
        }
    }
}

impl<Q, T: KernelScalar> fmt::Debug for DynamicQr<Q, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamicQr")
            .field("nrows", &self.qr.nrows())
            .field("ncols", &self.qr.ncols())
            .field("col_perm", &self.qr.col_perm())
            .finish_non_exhaustive()
    }
}

impl<Q: PhysicalQuantity<T>, T: KernelScalar> DynamicQr<Q, T> {
    /// Factor an owned or shared `m × n` typed matrix via column-pivoted Householder QR.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Backend`] if the matrix contains non-finite values, allocation fails,
    /// or dense QR factorization fails.
    pub fn factor<S>(matrix: &DynamicMatrix<Q, S>) -> Result<Self, SolveError>
    where
        S: Deref,
        S::Target: AsRef<[Q]>,
    {
        Self::factor_view(matrix.view())
    }

    /// Factor a borrowed `m × n` typed matrix view via column-pivoted Householder QR.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Backend`] if the matrix contains non-finite values, allocation fails,
    /// or dense QR factorization fails.
    pub fn factor_view(matrix: MatrixView<'_, Q>) -> Result<Self, SolveError> {
        let scalar_view = Q::scalar_view(matrix);
        let original = Mat::try_from_view(scalar_view).map_err(gemmstone_core::SolveError::from)?;
        let qr = ColPivQr::new(original.view())?;

        Ok(Self {
            qr,
            original,
            coefficient: PhantomData,
        })
    }

    /// Number of rows in the factored matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.qr.nrows()
    }

    /// Number of columns in the factored matrix.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.qr.ncols()
    }

    /// Column pivot permutation (`len == ncols`) satisfying `(A P)[:, j] = A[:, perm[j]]`.
    #[inline]
    pub fn column_permutation(&self) -> &[usize] {
        self.qr.col_perm()
    }

    /// Default relative rank cutoff `max(m, n) * EPSILON`.
    #[inline]
    pub fn default_rcond(&self) -> T::Real {
        self.qr.default_rtol()
    }

    /// Numerical rank determined at relative pivot threshold `rcond`.
    #[inline]
    pub fn rank(&self, rcond: T::Real) -> usize {
        self.qr.numerical_rank(rcond)
    }

    /// Solve `min_x ‖A x − rhs‖₂` using [`Self::default_rcond`], inferring solution units from
    /// `rhs / coefficient`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != nrows`, or
    /// [`SolveError::Backend`] if allocation, solving, or residual evaluation fails.
    pub fn solve_least_squares<B, X, S>(
        &self,
        rhs: &DynamicVector<B, S>,
    ) -> Result<(DynamicVector<X>, LeastSquaresReport<T::Real>), SolveError>
    where
        B: PhysicalQuantity<T> + Div<Q, Output = X>,
        X: PhysicalQuantity<T>,
        Q: Mul<X, Output = B>,
        S: Deref,
        S::Target: AsRef<[B]>,
    {
        self.solve_least_squares_with_rcond(rhs, self.default_rcond())
    }

    /// Solve `min_x ‖A x − rhs‖₂` with an explicit relative rank cutoff `rcond`, inferring
    /// solution units from `rhs / coefficient`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != nrows`, or
    /// [`SolveError::Backend`] if `rcond` is invalid, `rhs` contains non-finite values,
    /// allocation fails, or solving fails.
    pub fn solve_least_squares_with_rcond<B, X, S>(
        &self,
        rhs: &DynamicVector<B, S>,
        rcond: T::Real,
    ) -> Result<(DynamicVector<X>, LeastSquaresReport<T::Real>), SolveError>
    where
        B: PhysicalQuantity<T> + Div<Q, Output = X>,
        X: PhysicalQuantity<T>,
        Q: Mul<X, Output = B>,
        S: Deref,
        S::Target: AsRef<[B]>,
    {
        let m = self.nrows();
        let n = self.ncols();

        if rhs.len() != m {
            return Err(SolveError::DimensionMismatch {
                operand: "rhs",
                expected: (m, 1),
                actual: (rhs.len(), 1),
            });
        }

        let exec = Executor::Seq;
        let rhs_view = B::scalar_vector_view(rhs.view());

        let mut out = DynamicVector::try_from_fn(n, |_| X::from_field(T::ZERO))
            .map_err(gemmstone_core::SolveError::from)?;
        let out_view = X::scalar_vector_view_mut(out.view_mut());

        let req = ColPivQr::<T>::solve_scratch_req(m, n, 1, exec);
        let mut scratch = MemBuffer::new(req);

        let rank = self.qr.solve_vec_least_squares_into(
            rhs_view,
            out_view,
            Some(rcond),
            exec,
            &mut scratch,
        )?;

        let (residual_norm_si, relative_residual) = compute_residual_metrics(
            self.original.view(),
            rhs_view,
            X::scalar_vector_view(out.view()),
        )?;

        let report = LeastSquaresReport {
            rank,
            condition_number: self.condition_number_for_rank(rank),
            residual_norm_si,
            relative_residual,
        };

        Ok((out, report))
    }

    /// Solve `min_X ‖A X − rhs‖_F` for multiple right-hand sides with relative rank cutoff
    /// `rcond`, returning `(solution, rank)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != nrows`, or
    /// [`SolveError::Backend`] if `rcond` is invalid, `rhs` contains non-finite values,
    /// allocation fails, or solving fails.
    pub fn solve_least_squares_multi<B, X, S>(
        &self,
        rhs: &DynamicMatrix<B, S>,
        rcond: T::Real,
    ) -> Result<(DynamicMatrix<X>, usize), SolveError>
    where
        B: PhysicalQuantity<T> + Div<Q, Output = X>,
        X: PhysicalQuantity<T>,
        Q: Mul<X, Output = B>,
        S: Deref,
        S::Target: AsRef<[B]>,
    {
        let m = self.nrows();
        let n = self.ncols();
        let nrhs = rhs.ncols();

        if rhs.nrows() != m {
            return Err(SolveError::DimensionMismatch {
                operand: "rhs",
                expected: (m, nrhs),
                actual: rhs.shape(),
            });
        }

        let exec = Executor::Seq;
        let rhs_view = B::scalar_view(rhs.view());

        let mut out = DynamicMatrix::try_from_fn(n, nrhs, |_, _| X::from_field(T::ZERO))
            .map_err(gemmstone_core::SolveError::from)?;
        let out_view = X::scalar_view_mut(out.view_mut());

        let req = ColPivQr::<T>::solve_scratch_req(m, n, nrhs, exec);
        let mut scratch = MemBuffer::new(req);

        let rank = self.qr.solve_least_squares_into(
            rhs_view,
            out_view,
            Some(rcond),
            exec,
            &mut scratch,
        )?;

        Ok((out, rank))
    }

    fn condition_number_for_rank(&self, rank: usize) -> T::Real {
        let k_max = self.nrows().min(self.ncols());

        if k_max == 0 {
            return T::Real::ZERO;
        }

        if rank < k_max {
            return T::Real::INFINITY;
        }

        let factors = self.qr.factors();
        let mut r_max = T::Real::ZERO;
        let mut r_min = T::Real::INFINITY;

        for i in 0..rank {
            let diag = factors[(i, i)].abs();
            r_max = r_max.max(diag);
            r_min = r_min.min(diag);
        }

        if r_max <= T::Real::ZERO || r_min <= T::Real::ZERO {
            return T::Real::INFINITY;
        }

        Scaled::new(r_max).ratio(Scaled::new(r_min))
    }
}

/// Reusable thin Singular Value Decomposition (`A = U Σ Vᴴ`) with coefficients of
/// physical type `Q`.
///
/// Supports arbitrary `m × n` matrices across `f32`, `f64`, `Complex<f32>`, and `Complex<f64>`,
/// returning physically typed singular values and Moore–Penrose minimum-norm solutions `x = A⁺ b`.
///
/// ```
/// use thaum_linalg::{f64::*, prelude::*};
///
/// let currents = DynamicMatrix::from_rows(vec![vec![3.0 * ampere, 4.0 * ampere]])?;
/// let voltages = DynamicVector::from_vec(vec![25.0 * volt]);
///
/// let svd = DynamicSvd::compute(&currents)?;
/// let (resistances, report) = svd.solve_min_norm(&voltages)?;
///
/// assert_eq!(report.rank, 1);
/// assert!((svd.singular_values()[0] - 5.0 * ampere).abs() < 1e-12 * ampere);
/// assert!((resistances[0] - 3.0 * ohm).abs() < 1e-12 * ohm);
/// assert!((resistances[1] - 4.0 * ohm).abs() < 1e-12 * ohm);
/// assert!(report.residual_norm::<Voltage>() < 1e-12 * volt);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// Solution units are checked at compile time:
///
/// ```compile_fail
/// use thaum_linalg::{f64::*, prelude::*};
///
/// let currents = DynamicMatrix::from_rows(vec![vec![3.0 * ampere, 4.0 * ampere]]).unwrap();
/// let voltages = DynamicVector::from_vec(vec![25.0 * volt]);
/// let svd = DynamicSvd::compute(&currents).unwrap();
/// let (_wrong, _report): (DynamicVector<Time>, _) = svd.solve_min_norm(&voltages).unwrap();
/// ```
pub struct DynamicSvd<Q, T: KernelScalar> {
    svd: Svd<T>,
    original: Mat<T>,
    coefficient: PhantomData<fn() -> Q>,
}

impl<Q, T: KernelScalar> Clone for DynamicSvd<Q, T> {
    fn clone(&self) -> Self {
        Self {
            svd: self.svd.clone(),
            original: self.original.clone(),
            coefficient: PhantomData,
        }
    }
}

impl<Q, T: KernelScalar> fmt::Debug for DynamicSvd<Q, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamicSvd")
            .field("nrows", &self.svd.nrows())
            .field("ncols", &self.svd.ncols())
            .field("singular_values", &self.svd.singular_values())
            .finish_non_exhaustive()
    }
}

impl<Q: PhysicalQuantity<T>, T: KernelScalar> DynamicSvd<Q, T> {
    /// Compute the thin Singular Value Decomposition of an owned or shared `m × n` typed matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Backend`] if the matrix contains non-finite values, allocation fails,
    /// or dense SVD computation fails.
    pub fn compute<S>(matrix: &DynamicMatrix<Q, S>) -> Result<Self, SolveError>
    where
        S: Deref,
        S::Target: AsRef<[Q]>,
    {
        Self::compute_view(matrix.view())
    }

    /// Compute the thin Singular Value Decomposition of a borrowed `m × n` typed matrix view.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Backend`] if the matrix contains non-finite values, allocation fails,
    /// or dense SVD computation fails.
    pub fn compute_view(matrix: MatrixView<'_, Q>) -> Result<Self, SolveError> {
        let scalar_view = Q::scalar_view(matrix);
        let original = Mat::try_from_view(scalar_view).map_err(gemmstone_core::SolveError::from)?;
        let svd = Svd::new(original.view(), SvdJob::Thin)?;

        Ok(Self {
            svd,
            original,
            coefficient: PhantomData,
        })
    }

    /// Number of rows in the decomposed matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.svd.nrows()
    }

    /// Number of columns in the decomposed matrix.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.svd.ncols()
    }

    /// Non-negative singular values in descending order in canonical SI units of `Q`.
    #[inline]
    pub fn singular_values_si(&self) -> &[T::Real] {
        self.svd.singular_values()
    }

    /// Non-negative singular values in descending order as typed quantities of type `Q`.
    pub fn singular_values(&self) -> DynamicVector<Q>
    where
        Q: Coordinate<Scalar = T::Real>,
    {
        self.svd
            .singular_values()
            .iter()
            .copied()
            .map(Q::from_si)
            .collect()
    }

    /// Default relative rank cutoff `max(m, n) * EPSILON`.
    #[inline]
    pub fn default_rcond(&self) -> T::Real {
        self.svd.default_rtol()
    }

    /// Numerical rank determined at relative singular-value threshold `rcond`.
    #[inline]
    pub fn rank(&self, rcond: T::Real) -> usize {
        self.svd.numerical_rank(rcond)
    }

    /// Estimated 2-norm condition number `σ_max / σ_min`.
    ///
    /// Returns `0` for an empty matrix (`nrows == 0` or `ncols == 0`), and `+∞` when the matrix
    /// is numerically rank-deficient at [`Self::default_rcond`] (including zero matrices).
    #[inline]
    pub fn condition_number(&self) -> T::Real {
        let rank = self.rank(self.default_rcond());
        self.condition_number_for_rank(rank)
    }

    /// Solve the minimum-norm least-squares problem `x = A⁺ rhs` using [`Self::default_rcond`],
    /// preserving physical units `B / Q = X`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != nrows`, or
    /// [`SolveError::Backend`] if allocation, solving, or residual evaluation fails.
    pub fn solve_min_norm<B, X, S>(
        &self,
        rhs: &DynamicVector<B, S>,
    ) -> Result<(DynamicVector<X>, LeastSquaresReport<T::Real>), SolveError>
    where
        B: PhysicalQuantity<T> + Div<Q, Output = X>,
        X: PhysicalQuantity<T>,
        Q: Mul<X, Output = B>,
        S: Deref,
        S::Target: AsRef<[B]>,
    {
        self.solve_min_norm_with_rcond(rhs, self.default_rcond())
    }

    /// Solve the minimum-norm least-squares problem `x = A⁺ rhs` with an explicit relative
    /// singular-value cutoff `rcond`, preserving physical units `B / Q = X`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != nrows`, or
    /// [`SolveError::Backend`] if `rcond` is invalid, `rhs` contains non-finite values,
    /// allocation fails, or solving fails.
    pub fn solve_min_norm_with_rcond<B, X, S>(
        &self,
        rhs: &DynamicVector<B, S>,
        rcond: T::Real,
    ) -> Result<(DynamicVector<X>, LeastSquaresReport<T::Real>), SolveError>
    where
        B: PhysicalQuantity<T> + Div<Q, Output = X>,
        X: PhysicalQuantity<T>,
        Q: Mul<X, Output = B>,
        S: Deref,
        S::Target: AsRef<[B]>,
    {
        let m = self.nrows();
        let n = self.ncols();

        if rhs.len() != m {
            return Err(SolveError::DimensionMismatch {
                operand: "rhs",
                expected: (m, 1),
                actual: (rhs.len(), 1),
            });
        }

        let exec = Executor::Seq;
        let rhs_view = B::scalar_vector_view(rhs.view());

        let mut out = DynamicVector::try_from_fn(n, |_| X::from_field(T::ZERO))
            .map_err(gemmstone_core::SolveError::from)?;
        let out_view = X::scalar_vector_view_mut(out.view_mut());

        let req = Svd::<T>::solve_scratch_req(m, n, 1, exec);
        let mut scratch = MemBuffer::new(req);

        let rank = self.svd.solve_vec_min_norm_into(
            rhs_view,
            out_view,
            Some(rcond),
            exec,
            &mut scratch,
        )?;

        let (residual_norm_si, relative_residual) = compute_residual_metrics(
            self.original.view(),
            rhs_view,
            X::scalar_vector_view(out.view()),
        )?;

        let report = LeastSquaresReport {
            rank,
            condition_number: self.condition_number_for_rank(rank),
            residual_norm_si,
            relative_residual,
        };

        Ok((out, report))
    }

    /// Solve `X = A⁺ rhs` for multiple right-hand sides with relative singular-value cutoff
    /// `rcond`, returning `(solution, rank)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != nrows`, or
    /// [`SolveError::Backend`] if `rcond` is invalid, `rhs` contains non-finite values,
    /// allocation fails, or solving fails.
    pub fn solve_min_norm_multi<B, X, S>(
        &self,
        rhs: &DynamicMatrix<B, S>,
        rcond: T::Real,
    ) -> Result<(DynamicMatrix<X>, usize), SolveError>
    where
        B: PhysicalQuantity<T> + Div<Q, Output = X>,
        X: PhysicalQuantity<T>,
        Q: Mul<X, Output = B>,
        S: Deref,
        S::Target: AsRef<[B]>,
    {
        let m = self.nrows();
        let n = self.ncols();
        let nrhs = rhs.ncols();

        if rhs.nrows() != m {
            return Err(SolveError::DimensionMismatch {
                operand: "rhs",
                expected: (m, nrhs),
                actual: rhs.shape(),
            });
        }

        let exec = Executor::Seq;
        let rhs_view = B::scalar_view(rhs.view());

        let mut out = DynamicMatrix::try_from_fn(n, nrhs, |_, _| X::from_field(T::ZERO))
            .map_err(gemmstone_core::SolveError::from)?;
        let out_view = X::scalar_view_mut(out.view_mut());

        let req = Svd::<T>::solve_scratch_req(m, n, nrhs, exec);
        let mut scratch = MemBuffer::new(req);

        let rank =
            self.svd
                .solve_min_norm_into(rhs_view, out_view, Some(rcond), exec, &mut scratch)?;

        Ok((out, rank))
    }

    fn condition_number_for_rank(&self, rank: usize) -> T::Real {
        let svs = self.svd.singular_values();
        let k_max = svs.len();

        if k_max == 0 {
            return T::Real::ZERO;
        }

        if rank < k_max {
            return T::Real::INFINITY;
        }

        let s_max = svs[0];
        let s_min = svs[k_max - 1];

        if s_max <= T::Real::ZERO || s_min <= T::Real::ZERO {
            return T::Real::INFINITY;
        }

        Scaled::new(s_max).ratio(Scaled::new(s_min))
    }
}

fn compute_residual_metrics<T: KernelScalar>(
    original: MatrixView<'_, T>,
    rhs: VectorView<'_, T>,
    sol: VectorView<'_, T>,
) -> Result<(T::Real, T::Real), SolveError> {
    let (m, n) = original.shape();

    if m == 0 {
        return Ok((T::Real::ZERO, T::Real::ZERO));
    }

    let mut res_norm = Scaled::<T::Real>::ZERO;
    let mut rhs_norm = Scaled::<T::Real>::ZERO;

    for i in 0..m {
        let bi = rhs[i];
        rhs_norm = rhs_norm.hypot(Scaled::new(bi.abs()));

        let mut acc = ProductAccumulator::<T>::new();
        acc.sub_term(bi);

        for j in 0..n {
            acc.add_product(original[(i, j)], sol[j]);
        }

        let ri = acc.abs_total();

        if !ri.is_finite() {
            return Err(SolveError::NonFinite);
        }

        res_norm = res_norm.hypot(ri);
    }

    let residual_norm_si = res_norm.rounded();

    if !residual_norm_si.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    let relative_residual = if rhs_norm.is_zero() {
        T::Real::ZERO
    } else {
        let rel = res_norm.ratio(rhs_norm);

        if !rel.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        rel
    };

    Ok((residual_norm_si, relative_residual))
}
