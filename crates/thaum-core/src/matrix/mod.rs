mod ops;

use crate::Zero;
use crate::{Coordinate, MatrixView, MatrixViewMut, SolveError, Unit, Vector};
use core::ops::{Div, Index, IndexMut, Mul};

/// A uniform-quantity matrix stored as row arrays. Vectors are column vectors.
///
/// `diagonal` comes from the imported precision's `MatrixDiagonal` trait.
/// `from_array` is a generic, input-driven conversion and supports constants.
/// Each output component sums products in index order, starting at zero.
/// Matrix multiplication uses the component types' ordinary `Mul` and `Add`
/// operations. Use `left.view().matmul(right.view())` from `thaum-arrays`
/// for accelerated products with its `linalg` feature. Those kernels may
/// fuse operations and round differently.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let stiffness = [[2.0, -1.0], [-1.0, 2.0]] * (20.0 * newton / meter);
/// let displacement = [2.0, 0.0] * centimeter;
/// let force = stiffness * displacement;
/// let solver = stiffness.factorize()?;
/// let recovered = solver.solve(force)?;
/// assert!((recovered - displacement).norm().in_unit(meter) < 1e-12);
/// let identity = Matrix2::identity(); // MatrixIdentity comes from the precision import.
/// assert_eq!(identity * force, force);
/// # Ok::<(), thaum::SolveError>(())
/// ```
///
/// Shapes and coefficient/input relationships are checked at compile time:
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let invalid = Matrix2::identity() * Vector3::new(1.0, 2.0, 3.0);
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let a = Matrix::<f64, 2, 3>::from_array([[1.0; 3]; 2]);
/// let b = Matrix::<f64, 2, 4>::from_array([[1.0; 4]; 2]);
/// let invalid = a * b;
/// ```
///
/// Direct solves are only defined for square matrices:
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let rectangular = Matrix::from_array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
/// let invalid = rectangular.solve(Vector2::new(1.0, 2.0));
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let stiffness = Matrix2::identity() * (20.0 * newton / meter);
/// let invalid = stiffness.solve([1.0, 2.0] * second);
/// ```
///
/// Identity is dimensionless; physical diagonal matrices require coefficients:
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let invalid = Matrix2::<Stiffness>::identity();
/// ```
///
/// Torque and energy remain distinct, including after resolving an ambiguous product:
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// let torque: Torque = ((2.0 * newton) * (10.0 * centimeter)).into();
/// let energy: Energy = torque;
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix<Q, const ROWS: usize, const COLS: usize> {
    rows: [[Q; COLS]; ROWS],
}

/// A 2×2 uniform-quantity matrix.
pub type Matrix2<Q> = Matrix<Q, 2, 2>;
/// A 3×3 uniform-quantity matrix.
pub type Matrix3<Q> = Matrix<Q, 3, 3>;

type SquareLu<F, const N: usize> = crate::solver::Lu<[[F; N]; N], [F; N], [usize; N]>;

/// Reusable direct LU factorization retaining the coefficient quantity kind.
/// Stores fixed-size arrays and shares the equilibrated partial-pivoting solver
/// with `LinearMap`. Each `solve` reuses the decomposition without allocation.
#[derive(Clone, Copy, Debug)]
pub struct MatrixFactorization<Q: Coordinate, const N: usize> {
    factorization: SquareLu<Q::Scalar, N>,
    quantity: core::marker::PhantomData<fn() -> Q>,
}

impl<Q, const R: usize, const C: usize> Matrix<Q, R, C> {
    /// Construct a matrix from row-major arrays.
    pub const fn from_array(rows: [[Q; C]; R]) -> Self {
        Self { rows }
    }

    /// Unwrap the matrix into its underlying row-major arrays.
    pub fn into_array(self) -> [[Q; C]; R] {
        self.rows
    }

    /// Borrow the underlying row-major arrays.
    pub fn as_array(&self) -> &[[Q; C]; R] {
        &self.rows
    }

    /// Mutably borrow the underlying row-major arrays.
    pub fn as_mut_array(&mut self) -> &mut [[Q; C]; R] {
        &mut self.rows
    }

    /// Borrow the matrix as a strided view for use with `thaum-arrays`.
    #[inline]
    pub fn view(&self) -> MatrixView<'_, Q> {
        MatrixView::from_row_major(self.as_array().as_flattened(), R, C).expect("fixed shape")
    }

    /// Borrow the matrix as a mutable strided view for use with `thaum-arrays`.
    #[inline]
    pub fn view_mut(&mut self) -> MatrixViewMut<'_, Q> {
        MatrixViewMut::from_row_major(self.as_mut_array().as_flattened_mut(), R, C)
            .expect("fixed shape")
    }

    /// Apply `f` to every entry, returning a matrix with the same shape.
    pub fn map<T>(self, mut f: impl FnMut(Q) -> T) -> Matrix<T, R, C> {
        Matrix::from_array(self.rows.map(|row| row.map(&mut f)))
    }
}

impl<Q: Copy, const R: usize, const C: usize> Matrix<Q, R, C> {
    /// Return the transposed matrix with rows and columns swapped.
    pub fn transpose(self) -> Matrix<Q, C, R> {
        Matrix::from_array(core::array::from_fn(|r| {
            core::array::from_fn(|c| self.rows[c][r])
        }))
    }
}

impl<Q: Default, const R: usize, const C: usize> Default for Matrix<Q, R, C> {
    fn default() -> Self {
        Self::from_array(core::array::from_fn(|_| {
            core::array::from_fn(|_| Q::default())
        }))
    }
}

impl<Q, const R: usize, const C: usize> From<[[Q; C]; R]> for Matrix<Q, R, C> {
    fn from(rows: [[Q; C]; R]) -> Self {
        Self::from_array(rows)
    }
}

impl<Q, const R: usize, const C: usize> From<Matrix<Q, R, C>> for [[Q; C]; R] {
    fn from(matrix: Matrix<Q, R, C>) -> Self {
        matrix.rows
    }
}

impl<Q, const R: usize, const C: usize> Index<(usize, usize)> for Matrix<Q, R, C> {
    type Output = Q;

    fn index(&self, (row, column): (usize, usize)) -> &Q {
        &self.rows[row][column]
    }
}

impl<Q, const R: usize, const C: usize> IndexMut<(usize, usize)> for Matrix<Q, R, C> {
    fn index_mut(&mut self, (row, column): (usize, usize)) -> &mut Q {
        &mut self.rows[row][column]
    }
}

impl<Q: Coordinate, const R: usize, const C: usize> Matrix<Q, R, C> {
    /// Extract all entries in a compatible measurement unit.
    pub fn in_unit<S: crate::UnitSpec>(self, unit: Unit<Q, S>) -> Matrix<Q::Scalar, R, C>
    where
        Q: Div<Unit<Q, S>>,
        Q::Output: Into<Q::Scalar>,
    {
        self.map(|q| (q / unit).into())
    }
}

impl<Q: Coordinate, const N: usize> Matrix<Q, N, N> {
    /// Compute an equilibrated partial-pivoting LU factorization of this square matrix.
    ///
    /// # Errors
    ///
    /// Returns `SolveError::NonFinite` if any entry is `NaN` or infinite,
    /// `SolveError::Singular` if the matrix is singular or numerically singular,
    /// or `SolveError::OutOfRange` if intermediate scaling exceeds the backing
    /// float's representable range.
    pub fn factorize(self) -> Result<MatrixFactorization<Q, N>, SolveError> {
        Ok(MatrixFactorization {
            factorization: crate::solver::Lu::factorize(
                self.rows.map(|row| row.map(Coordinate::into_si)),
                [Q::Scalar::zero(); N],
                [0; N],
            )?,
            quantity: core::marker::PhantomData,
        })
    }

    /// Solve using the registered relationship `coefficient * unknown = rhs`.
    ///
    /// # Errors
    ///
    /// Returns `SolveError` if factorization or back-substitution fails (for
    /// example `SolveError::Singular`, `SolveError::NonFinite`,
    /// `SolveError::OutOfRange`, or `SolveError::Inaccurate`).
    pub fn solve<T>(self, rhs: Vector<T, N>) -> Result<Vector<<T as Div<Q>>::Output, N>, SolveError>
    where
        Q::Scalar: crate::RealScalar,
        T: Coordinate<Scalar = Q::Scalar> + Div<Q>,
        <T as Div<Q>>::Output: Coordinate<Scalar = Q::Scalar>,
        Q: Mul<<T as Div<Q>>::Output, Output = T>,
    {
        self.factorize()?.solve(rhs)
    }
}

impl<Q: Coordinate, const N: usize> MatrixFactorization<Q, N> {
    /// Solve `coefficient * unknown = rhs` using this precomputed LU factorization.
    ///
    /// # Errors
    ///
    /// Returns `SolveError::NonFinite` if `rhs` or an intermediate value is
    /// non-finite, `SolveError::OutOfRange` if scaling or the solution exceeds
    /// the representable range, or `SolveError::Inaccurate` if the solution fails
    /// the componentwise backward-error check.
    pub fn solve<T>(
        &self,
        rhs: Vector<T, N>,
    ) -> Result<Vector<<T as Div<Q>>::Output, N>, SolveError>
    where
        Q::Scalar: crate::RealScalar,
        T: Coordinate<Scalar = Q::Scalar> + Div<Q>,
        <T as Div<Q>>::Output: Coordinate<Scalar = Q::Scalar>,
        Q: Mul<<T as Div<Q>>::Output, Output = T>,
    {
        let values = rhs.into_array().map(Coordinate::into_si);
        let mut result = [Q::Scalar::zero(); N];
        self.factorization.solve(&values, &mut result)?;

        Ok(Vector::from_array(result.map(Coordinate::from_si)))
    }
}

impl<Q: crate::FloatClassification, const R: usize, const C: usize> Matrix<Q, R, C> {
    /// Whether every component is finite. Empty shapes return true.
    pub fn is_finite(&self) -> bool {
        self.rows
            .iter()
            .flatten()
            .all(crate::FloatClassification::is_finite)
    }
}

impl<Q: Coordinate, const R: usize, const C: usize> Matrix<Q, R, C>
where
    Q::Scalar: crate::RealScalar,
{
    /// Matrix-vector product with compensated f64 accumulation. Intermediate
    /// products must fit f64. Ordinary `*` retains its original float semantics.
    pub fn mul_vector_accurate<T>(self, rhs: Vector<T, C>) -> Vector<<Q as Mul<T>>::Output, R>
    where
        Q: Mul<T>,
        T: Coordinate<Scalar = Q::Scalar>,
        <Q as Mul<T>>::Output: Coordinate<Scalar = Q::Scalar>,
    {
        use crate::RealScalar;
        Vector::from_array(self.rows.map(|row| {
            let mut sum = crate::Accumulator::<f64>::new();

            for (a, b) in row.into_iter().zip(rhs.into_array()) {
                sum.add_product(a.into_si().to_f64(), b.into_si().to_f64());
            }
            Coordinate::from_si(Q::Scalar::from_f64(sum.total()))
        }))
    }
}

impl<S: crate::UnitSpec, U: Copy, T: crate::UnitMul<U, S>, const R: usize, const C: usize>
    crate::UnitMul<U, S> for Matrix<T, R, C>
{
    type Output = Matrix<T::Output, R, C>;

    fn unit_mul(self, unit: Unit<U, S>) -> Self::Output {
        self.map(|q| unit * q)
    }
}
