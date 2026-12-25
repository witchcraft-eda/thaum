use super::{MatrixLayout, MatrixView, MatrixViewMut, ShapeError, count, shape};
use alloc::{boxed::Box, sync::Arc, vec::Vec};
use broomstick_views::MatrixStorage;
use core::ops::{Add, Deref, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Range, Sub};
use thaum::Matrix;
use thaum::Zero;

/// A fixed-length matrix owner with checked offset and element strides.
/// Generated matrices and `from_rows` pack columns, as in `gemmstone::Mat`.
/// Use [`Self::from_row_major_vec`] for row-major data or [`Self::from_parts`]
/// for padding, offsets and general injective strides. Computation operates on borrowed views.
///
/// ```
/// use thaum_arrays::f32::*;
/// let stiffness = DynamicMatrix::from_rows(vec![
///     vec![2.0 * newton / meter, -1.0 * newton / meter],
///     vec![-1.0 * newton / meter, 2.0 * newton / meter],
/// ])?;
/// let displacement = DynamicVector::from_vec(vec![1.0 * centimeter; 2]);
/// let mut force = DynamicVector::zeros(2);
/// stiffness.view().apply_into(displacement.view(), force.view_mut())?;
/// assert_eq!(force[0], 0.01 * newton);
/// # Ok::<(), thaum_arrays::ShapeError>(())
/// ```
///
/// Quantity mismatches remain compile-time errors:
/// ```compile_fail
/// use thaum_arrays::f64::*;
/// let a = DynamicMatrix::from_rows(vec![vec![1.0 * newton / meter]]).unwrap();
/// let x = DynamicVector::from_vec(vec![1.0 * second]);
/// let mut y = DynamicVector::<Force>::zeros(1);
/// a.view().apply_into(x.view(), y.view_mut()).unwrap();
/// ```
///
/// Affine points do not enable linear products:
/// ```compile_fail
/// use thaum_arrays::f64::*;
/// let a = DynamicMatrix::from_rows(vec![vec![celsius.at(20.0)]]).unwrap();
/// let x = DynamicVector::from_vec(vec![2.0]);
/// let invalid = a.view().apply(x.view());
/// ```
pub struct DynamicMatrix<Q, B = Box<[Q]>> {
    storage: MatrixStorage<Q, B>,
}

/// Shared ownership of a boxed buffer descriptor. Sharing and unique recovery
/// retain the element allocation. Submatrices retain their parent leading dimension.
///
/// ```
/// use thaum_arrays::{DynamicMatrix, MatrixLayout};
/// let layout = MatrixLayout::col_major(3, 3, 4)?;
/// let a = DynamicMatrix::from_fn_with_layout(layout, -1, |r, c| (r + 3 * c) as i32)?;
/// let pointer = a.as_buffer().as_ptr();
/// let shared = a.into_shared();
/// assert_eq!(shared.as_buffer().as_ptr(), pointer);
/// let block = shared.submatrix(1..3, 1..3)?;
/// assert_eq!(block.strides(), (1, 4));
/// assert_eq!(block[(0, 0)], 4);
/// # Ok::<(), thaum_arrays::ShapeError>(())
/// ```
///
/// Shared mutation must be explicitly requested:
/// ```compile_fail
/// use thaum_arrays::DynamicMatrix;
/// let mut shared = DynamicMatrix::from_row_major_vec(1, 1, vec![1]).unwrap().into_shared();
/// shared.view_mut()[(0, 0)] = 2;
/// ```
pub type SharedMatrix<Q> = DynamicMatrix<Q, Arc<Box<[Q]>>>;

impl<Q, B: core::fmt::Debug> core::fmt::Debug for DynamicMatrix<Q, B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DynamicMatrix")
            .field("rows", &self.storage.layout().shape().0)
            .field("cols", &self.storage.layout().shape().1)
            .field("strides", &self.storage.layout().strides())
            .field("offset", &self.storage.layout().offset())
            .field("data", self.storage.backing())
            .finish()
    }
}

impl<Q, B: Clone> Clone for DynamicMatrix<Q, B> {
    fn clone(&self) -> Self {
        Self {
            storage: self.storage.clone(),
        }
    }
}

impl<Q: PartialEq, B: Deref, C: Deref> PartialEq<DynamicMatrix<Q, C>> for DynamicMatrix<Q, B>
where
    B::Target: AsRef<[Q]>,
    C::Target: AsRef<[Q]>,
{
    fn eq(&self, other: &DynamicMatrix<Q, C>) -> bool {
        self.shape() == other.shape() && self.view().iter().eq(other.view().iter())
    }
}

impl<Q: Eq, B: Deref> Eq for DynamicMatrix<Q, B> where B::Target: AsRef<[Q]> {}

impl<Q> DynamicMatrix<Q> {
    /// Build a packed column-major matrix, calling `f(row, col)` down each column.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `rows * cols` overflows or buffer allocation fails.
    pub fn try_from_fn(
        rows: usize,
        cols: usize,
        f: impl FnMut(usize, usize) -> Q,
    ) -> Result<Self, ShapeError> {
        let mut storage = MatrixStorage::empty();
        storage.resize_col_major_with(rows, cols, f)?;
        let (layout, data) = storage.into_parts();
        Self::from_parts(layout, data.into_boxed_slice())
    }

    /// Initialize the complete physical buffer, then visit logical entries once
    /// in row-major order. Padding and prefixes are initialized with `padding`.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if allocating `layout.buffer_len()` elements fails or
    /// indexing the layout fails.
    pub fn from_fn_with_layout(
        layout: MatrixLayout,
        padding: Q,
        mut f: impl FnMut(usize, usize) -> Q,
    ) -> Result<Self, ShapeError>
    where
        Q: Clone,
    {
        let mut data = crate::reserved(layout.buffer_len())?;
        data.resize(layout.buffer_len(), padding);
        if layout.is_empty() {
            return Self::from_parts(layout, data.into_boxed_slice());
        }
        for r in 0..layout.shape().0 {
            for c in 0..layout.shape().1 {
                data[layout.index(r, c)?] = f(r, c);
            }
        }
        Self::from_parts(layout, data.into_boxed_slice())
    }

    /// Adopt packed row-major data, with consecutive columns in each row.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `rows * cols` overflows or `data.len() != rows * cols`.
    pub fn from_row_major_vec(rows: usize, cols: usize, data: Vec<Q>) -> Result<Self, ShapeError> {
        Self::from_row_major_boxed_slice(rows, cols, data.into_boxed_slice())
    }

    /// Adopt a packed row-major allocation without copying.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `rows * cols` overflows or `data.len() != rows * cols`.
    pub fn from_row_major_boxed_slice(
        rows: usize,
        cols: usize,
        data: Box<[Q]>,
    ) -> Result<Self, ShapeError> {
        Self::from_packed(MatrixLayout::packed_row_major(rows, cols)?, data)
    }

    /// Adopt packed column-major data, with consecutive rows in each column.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `rows * cols` overflows or `data.len() != rows * cols`.
    pub fn from_col_major_vec(rows: usize, cols: usize, data: Vec<Q>) -> Result<Self, ShapeError> {
        let layout = MatrixLayout::packed_col_major(rows, cols)?;
        Self::from_packed(layout, data.into_boxed_slice())
    }

    fn from_packed(layout: MatrixLayout, data: Box<[Q]>) -> Result<Self, ShapeError> {
        if layout.len() != data.len() {
            return Err(ShapeError::LengthMismatch {
                expected: layout.len(),
                actual: data.len(),
            });
        }
        Self::from_parts(layout, data)
    }

    /// Attach a checked layout without packing or moving elements. Additional
    /// backing elements outside the layout are retained as physical storage.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `data` is shorter than `layout.buffer_len()`.
    pub fn from_parts(layout: MatrixLayout, data: Box<[Q]>) -> Result<Self, ShapeError> {
        Self::from_buffer(layout, data)
    }

    /// Transfer the complete physical allocation, including padding and prefixes.
    pub fn into_boxed_slice(self) -> Box<[Q]> {
        self.storage.into_parts().1
    }

    /// Transfer the complete physical allocation. Use `into_parts` to retain layout.
    pub fn into_vec(self) -> Vec<Q> {
        self.into_boxed_slice().into_vec()
    }

    /// Allocate only an Arc control block; elements stay at the same address.
    pub fn into_shared(self) -> SharedMatrix<Q> {
        let (layout, data) = self.into_parts();
        SharedMatrix::from_arc_with_layout(layout, Arc::new(data))
            .expect("validated matrix storage")
    }

    /// All physical storage, including padding and entries outside a submatrix.
    pub fn as_buffer_mut(&mut self) -> &mut [Q] {
        self.storage.as_buffer_mut()
    }

    /// Logical row-major entries only, when they form a contiguous slice.
    pub fn as_row_major_slice_mut(&mut self) -> Option<&mut [Q]> {
        self.storage.as_row_major_slice_mut()
    }

    /// Logical column-major entries without padding.
    pub fn as_col_major_slice_mut(&mut self) -> Option<&mut [Q]> {
        self.storage.as_col_major_slice_mut()
    }

    /// Borrow a mutable view of this matrix.
    pub fn view_mut(&mut self) -> MatrixViewMut<'_, Q> {
        self.storage.view_mut()
    }

    /// Borrow a mutable submatrix view over `rows × cols`.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `rows` or `cols` is inverted or exceeds the matrix dimensions.
    pub fn slice_mut(
        &mut self,
        rows: Range<usize>,
        cols: Range<usize>,
    ) -> Result<MatrixViewMut<'_, Q>, ShapeError> {
        self.view_mut().into_slice(rows, cols)
    }

    /// Add `rhs` elementwise into `self`. Rejects shape mismatches before mutating.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `self.shape() != rhs.shape()`.
    pub fn try_add_assign<R, C>(&mut self, rhs: &DynamicMatrix<R, C>) -> Result<(), ShapeError>
    where
        Q: Copy + Add<R, Output = Q>,
        R: Copy,
        C: Deref,
        C::Target: AsRef<[R]>,
    {
        shape(self.shape(), rhs.shape())?;
        let (nrows, ncols) = self.shape();
        for c in 0..ncols {
            for r in 0..nrows {
                let value = self[(r, c)] + rhs[(r, c)];
                self[(r, c)] = value;
            }
        }
        Ok(())
    }

    /// Subtract `rhs` elementwise from `self`. Rejects shape mismatches before mutating.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `self.shape() != rhs.shape()`.
    pub fn try_sub_assign<R, C>(&mut self, rhs: &DynamicMatrix<R, C>) -> Result<(), ShapeError>
    where
        Q: Copy + Sub<R, Output = Q>,
        R: Copy,
        C: Deref,
        C::Target: AsRef<[R]>,
    {
        shape(self.shape(), rhs.shape())?;
        let (nrows, ncols) = self.shape();
        for c in 0..ncols {
            for r in 0..nrows {
                let value = self[(r, c)] - rhs[(r, c)];
                self[(r, c)] = value;
            }
        }
        Ok(())
    }

    /// Compute `self += alpha * rhs` in place. Rejects shape mismatches before mutating.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `self.shape() != rhs.shape()`.
    pub fn axpy<S, R, C>(&mut self, alpha: S, rhs: &DynamicMatrix<R, C>) -> Result<(), ShapeError>
    where
        S: Copy + Mul<R>,
        R: Copy,
        Q: Copy + Add<S::Output, Output = Q>,
        C: Deref,
        C::Target: AsRef<[R]>,
    {
        shape(self.shape(), rhs.shape())?;
        let (nrows, ncols) = self.shape();
        for c in 0..ncols {
            for r in 0..nrows {
                let value = self[(r, c)] + alpha * rhs[(r, c)];
                self[(r, c)] = value;
            }
        }
        Ok(())
    }

    /// Scale every logical element of `self` in place by `factor`.
    pub fn scale<S>(&mut self, factor: S)
    where
        S: Copy,
        Q: Copy + Mul<S, Output = Q>,
    {
        self.view_mut().map_in_place(|q| *q = *q * factor);
    }

    /// Transform logical entries, excluding padding, without requiring `Clone` or `Copy`.
    ///
    /// Preserves packed column-major and packed row-major layouts directly without an
    /// intermediate transpose. Padded row-major matrices pack to row-major; padded
    /// column-major or general strided matrices pack to column-major.
    pub fn map<T>(self, f: impl FnMut(Q) -> T) -> DynamicMatrix<T> {
        let (rows, cols) = self.shape();
        let layout = self.storage.layout();
        let tight = layout.offset() == 0 && self.len() == self.as_buffer().len();
        if tight && self.as_col_major_slice().is_some() {
            let mapped = self.into_vec().into_iter().map(f).collect();
            return DynamicMatrix::from_col_major_vec(rows, cols, mapped)
                .expect("owner dimensions validated");
        }
        if tight && self.as_row_major_slice().is_some() {
            let mapped = self.into_vec().into_iter().map(f).collect();
            return DynamicMatrix::from_row_major_vec(rows, cols, mapped)
                .expect("owner dimensions validated");
        }
        let prefer_row_major = self.view().row_major_leading_dimension().is_some()
            && self.view().col_major_leading_dimension().is_none();
        if prefer_row_major {
            DynamicMatrix::from_row_major_vec(
                rows,
                cols,
                self.into_logical_vec().into_iter().map(f).collect(),
            )
            .expect("owner dimensions validated")
        } else {
            let mut slots: Vec<Option<Q>> = self.into_vec().into_iter().map(Some).collect();
            let mut mapped = Vec::with_capacity(layout.len());
            let mut f = f;
            for c in 0..cols {
                for r in 0..rows {
                    let index = layout
                        .index(r, c)
                        .expect("logical index within owner dimensions");
                    mapped.push(f(slots[index].take().expect("injective owner layout")));
                }
            }
            DynamicMatrix::from_col_major_vec(rows, cols, mapped)
                .expect("owner dimensions validated")
        }
    }

    pub(super) fn into_logical_vec(self) -> Vec<Q> {
        if self.storage.layout().offset() == 0
            && self.storage.layout().layout().contiguous()
            && self.len() == self.as_buffer().len()
        {
            return self.into_vec();
        }
        let layout = self.storage.layout();
        // Option storage supports moving arbitrary non-Clone entries in logical
        // order with safe Rust; unused physical entries are dropped normally.
        let mut slots: Vec<Option<Q>> = self.into_vec().into_iter().map(Some).collect();
        (0..layout.len())
            .map(|i| {
                let r = i / layout.layout().cols();
                let c = i % layout.layout().cols();
                let index = layout
                    .index(r, c)
                    .expect("logical index within owner dimensions");
                slots[index].take().expect("injective owner layout")
            })
            .collect()
    }
}

impl<Q: Zero + Clone> DynamicMatrix<Q> {
    /// Allocate a packed column-major matrix of zeros.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `rows * cols` overflows or buffer allocation fails.
    pub fn try_zeros(rows: usize, cols: usize) -> Result<Self, ShapeError> {
        Self::try_from_fn(rows, cols, |_, _| Q::zero())
    }

    /// Allocate a matrix of zeros (including padding) matching `layout`.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if buffer allocation fails or layout indexing fails.
    pub fn zeros_with_layout(layout: MatrixLayout) -> Result<Self, ShapeError> {
        Self::from_fn_with_layout(layout, Q::zero(), |_, _| Q::zero())
    }
}

impl<Q, B: Deref> DynamicMatrix<Q, B>
where
    B::Target: AsRef<[Q]>,
{
    fn from_buffer(layout: MatrixLayout, data: B) -> Result<Self, ShapeError> {
        Ok(Self {
            storage: MatrixStorage::new(layout, data)?,
        })
    }

    /// Physical layout descriptor (dimensions, strides, and offset).
    pub fn layout(&self) -> MatrixLayout {
        self.storage.layout()
    }

    /// Number of logical rows.
    pub fn nrows(&self) -> usize {
        self.storage.layout().layout().rows()
    }

    /// Number of logical columns.
    pub fn ncols(&self) -> usize {
        self.storage.layout().layout().cols()
    }

    /// Logical dimensions as `(nrows, ncols)`.
    pub fn shape(&self) -> (usize, usize) {
        self.storage.layout().shape()
    }

    /// Element strides as `(row_stride, col_stride)`.
    pub fn strides(&self) -> (usize, usize) {
        self.storage.layout().strides()
    }

    /// Number of logical entries, excluding padding and parent storage.
    pub fn len(&self) -> usize {
        self.storage.layout().len()
    }

    /// Returns `true` if the matrix has zero logical entries.
    pub fn is_empty(&self) -> bool {
        self.storage.layout().is_empty()
    }

    /// Full backing allocation. Its length can exceed the logical entry count.
    pub fn as_buffer(&self) -> &[Q] {
        self.storage.as_buffer()
    }

    /// Logical row-major entries only, when contiguous. Padding is never included.
    pub fn as_row_major_slice(&self) -> Option<&[Q]> {
        self.view().as_row_major_slice()
    }

    /// Logical column-major entries without padding.
    pub fn as_col_major_slice(&self) -> Option<&[Q]> {
        self.view().as_col_major_slice()
    }

    /// Borrow an immutable view of this matrix.
    pub fn view(&self) -> MatrixView<'_, Q> {
        self.storage.view()
    }

    /// Borrow a submatrix view over `rows × cols`.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `rows` or `cols` is inverted or exceeds the matrix dimensions.
    pub fn slice(
        &self,
        rows: Range<usize>,
        cols: Range<usize>,
    ) -> Result<MatrixView<'_, Q>, ShapeError> {
        self.view().slice(rows, cols)
    }

    /// Elementwise sum `self + rhs`, validating shapes before allocating.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `self.shape() != rhs.shape()` or output allocation fails.
    pub fn try_add<R, C>(
        &self,
        rhs: &DynamicMatrix<R, C>,
    ) -> Result<DynamicMatrix<Q::Output>, ShapeError>
    where
        Q: Copy + Add<R>,
        R: Copy,
        C: Deref,
        C::Target: AsRef<[R]>,
    {
        shape(self.shape(), rhs.shape())?;
        let (rows, cols) = self.shape();
        DynamicMatrix::try_from_fn(rows, cols, |r, c| self[(r, c)] + rhs[(r, c)])
    }

    /// Elementwise difference `self - rhs`, validating shapes before allocating.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `self.shape() != rhs.shape()` or output allocation fails.
    pub fn try_sub<R, C>(
        &self,
        rhs: &DynamicMatrix<R, C>,
    ) -> Result<DynamicMatrix<Q::Output>, ShapeError>
    where
        Q: Copy + Sub<R>,
        R: Copy,
        C: Deref,
        C::Target: AsRef<[R]>,
    {
        shape(self.shape(), rhs.shape())?;
        let (rows, cols) = self.shape();
        DynamicMatrix::try_from_fn(rows, cols, |r, c| self[(r, c)] - rhs[(r, c)])
    }

    /// Transfer the buffer descriptor and full layout without touching elements.
    pub fn into_parts(self) -> (MatrixLayout, B) {
        self.storage.into_parts()
    }

    /// Copy this matrix into a fixed-size [`Matrix`] when its shape matches `(R, C)`.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `self.shape() != (R, C)`.
    pub fn try_to_fixed<const R: usize, const C: usize>(
        &self,
    ) -> Result<Matrix<Q, R, C>, ShapeError>
    where
        Q: Copy,
    {
        use super::QuantityMatrixViewExt;
        self.view().try_to_fixed()
    }
}

impl<Q> SharedMatrix<Q> {
    /// Wrap a packed row-major shared buffer with the given dimensions.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `rows * cols` overflows or `data.len() != rows * cols`.
    pub fn from_row_major_arc(
        rows: usize,
        cols: usize,
        data: Arc<Box<[Q]>>,
    ) -> Result<Self, ShapeError> {
        let expected = count(rows, cols)?;
        if data.len() != expected {
            return Err(ShapeError::LengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        Self::from_arc_with_layout(MatrixLayout::packed_row_major(rows, cols)?, data)
    }

    /// Wrap a shared buffer with an explicit checked [`MatrixLayout`].
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `data` is shorter than `layout.buffer_len()`.
    pub fn from_arc_with_layout(
        layout: MatrixLayout,
        data: Arc<Box<[Q]>>,
    ) -> Result<Self, ShapeError> {
        Self::from_buffer(layout, data)
    }

    /// Unwrap the underlying shared buffer handle, discarding layout metadata.
    pub fn into_arc(self) -> Arc<Box<[Q]>> {
        self.into_parts().1
    }

    /// Share a submatrix without packing. Retains the parent's allocation,
    /// physical strides, and leading dimension after the parent is dropped.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `rows` or `cols` is inverted or exceeds the matrix dimensions.
    pub fn submatrix(&self, rows: Range<usize>, cols: Range<usize>) -> Result<Self, ShapeError> {
        self.clone().into_submatrix(rows, cols)
    }

    /// Restrict this shared matrix in place to the submatrix `rows × cols`.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] if `rows` or `cols` is inverted or exceeds the matrix dimensions.
    pub fn into_submatrix(
        self,
        rows: Range<usize>,
        cols: Range<usize>,
    ) -> Result<Self, ShapeError> {
        Ok(Self {
            storage: self.storage.into_submatrix(rows, cols)?,
        })
    }

    /// Recover the complete boxed buffer and selected layout without moving
    /// elements. Fails only while another strong owner exists.
    ///
    /// # Errors
    ///
    /// Returns `Err(self)` if another strong `Arc` handle references the backing buffer.
    pub fn try_into_owned(self) -> Result<DynamicMatrix<Q>, Self> {
        let (layout, data) = self.into_parts();
        match Arc::try_unwrap(data) {
            Ok(data) => {
                Ok(DynamicMatrix::from_parts(layout, data).expect("validated matrix storage"))
            }
            Err(data) => {
                Err(Self::from_arc_with_layout(layout, data).expect("validated matrix storage"))
            }
        }
    }

    /// Unique access only; never copies. Other strong or weak handles cause None.
    pub fn try_view_mut(&mut self) -> Option<MatrixViewMut<'_, Q>> {
        self.storage.try_view_mut()
    }

    /// Explicit copy-on-write of the backing buffer. Offset, padding, and
    /// leading dimension are preserved. Component cloning follows Q::clone.
    pub fn make_view_mut(&mut self) -> MatrixViewMut<'_, Q>
    where
        Q: Clone,
    {
        self.storage.make_view_mut()
    }
}

impl<Q, const R: usize, const C: usize> From<Matrix<Q, R, C>> for DynamicMatrix<Q> {
    fn from(value: Matrix<Q, R, C>) -> Self {
        let mut rows = value.into_array().map(IntoIterator::into_iter);
        Self::try_from_fn(R, C, |r, _| rows[r].next().expect("fixed row length"))
            .expect("fixed dimensions fit")
    }
}

impl<Q: Copy, B: Deref, const R: usize, const C: usize> TryFrom<&DynamicMatrix<Q, B>>
    for Matrix<Q, R, C>
where
    B::Target: AsRef<[Q]>,
{
    type Error = ShapeError;

    fn try_from(value: &DynamicMatrix<Q, B>) -> Result<Self, ShapeError> {
        value.try_to_fixed()
    }
}

impl<Q, B: Deref> Index<(usize, usize)> for DynamicMatrix<Q, B>
where
    B::Target: AsRef<[Q]>,
{
    type Output = Q;

    fn index(&self, (r, c): (usize, usize)) -> &Q {
        &self.storage[(r, c)]
    }
}

impl<Q> IndexMut<(usize, usize)> for DynamicMatrix<Q> {
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut Q {
        &mut self.storage[(r, c)]
    }
}

impl<Q: Neg> Neg for DynamicMatrix<Q> {
    type Output = DynamicMatrix<Q::Output>;

    fn neg(self) -> Self::Output {
        self.map(Neg::neg)
    }
}

impl<Q: Copy + Neg, B: Deref> Neg for &DynamicMatrix<Q, B>
where
    B::Target: AsRef<[Q]>,
{
    type Output = DynamicMatrix<Q::Output>;

    fn neg(self) -> Self::Output {
        let (rows, cols) = self.shape();
        DynamicMatrix::try_from_fn(rows, cols, |r, c| -self[(r, c)])
            .expect("owner dimensions validated")
    }
}

macro_rules! matrix_scalar_ops {
    ($scalar:ty) => {
        impl<Q: Mul<$scalar>> Mul<$scalar> for DynamicMatrix<Q> {
            type Output = DynamicMatrix<Q::Output>;

            fn mul(self, rhs: $scalar) -> Self::Output {
                self.map(|q| q * rhs)
            }
        }

        impl<Q: Copy + Mul<$scalar>, B: Deref> Mul<$scalar> for &DynamicMatrix<Q, B>
        where
            B::Target: AsRef<[Q]>,
        {
            type Output = DynamicMatrix<Q::Output>;

            fn mul(self, rhs: $scalar) -> Self::Output {
                let (rows, cols) = self.shape();
                DynamicMatrix::try_from_fn(rows, cols, |r, c| self[(r, c)] * rhs)
                    .expect("owner dimensions validated")
            }
        }

        impl<Q> Mul<DynamicMatrix<Q>> for $scalar
        where
            $scalar: Mul<Q>,
        {
            type Output = DynamicMatrix<<$scalar as Mul<Q>>::Output>;

            fn mul(self, rhs: DynamicMatrix<Q>) -> Self::Output {
                rhs.map(|q| self * q)
            }
        }

        impl<Q: Copy, B: Deref> Mul<&DynamicMatrix<Q, B>> for $scalar
        where
            $scalar: Mul<Q>,
            B::Target: AsRef<[Q]>,
        {
            type Output = DynamicMatrix<<$scalar as Mul<Q>>::Output>;

            fn mul(self, rhs: &DynamicMatrix<Q, B>) -> Self::Output {
                let (rows, cols) = rhs.shape();
                DynamicMatrix::try_from_fn(rows, cols, |r, c| self * rhs[(r, c)])
                    .expect("owner dimensions validated")
            }
        }

        impl<Q: Div<$scalar>> Div<$scalar> for DynamicMatrix<Q> {
            type Output = DynamicMatrix<Q::Output>;

            fn div(self, rhs: $scalar) -> Self::Output {
                self.map(|q| q / rhs)
            }
        }

        impl<Q: Copy + Div<$scalar>, B: Deref> Div<$scalar> for &DynamicMatrix<Q, B>
        where
            B::Target: AsRef<[Q]>,
        {
            type Output = DynamicMatrix<Q::Output>;

            fn div(self, rhs: $scalar) -> Self::Output {
                let (rows, cols) = self.shape();
                DynamicMatrix::try_from_fn(rows, cols, |r, c| self[(r, c)] / rhs)
                    .expect("owner dimensions validated")
            }
        }

        impl<Q: Copy + Mul<$scalar, Output = Q>> MulAssign<$scalar> for DynamicMatrix<Q> {
            fn mul_assign(&mut self, rhs: $scalar) {
                self.scale(rhs);
            }
        }

        impl<Q: Copy + Div<$scalar, Output = Q>> DivAssign<$scalar> for DynamicMatrix<Q> {
            fn div_assign(&mut self, rhs: $scalar) {
                self.view_mut().map_in_place(|q| *q = *q / rhs);
            }
        }
    };
}
matrix_scalar_ops!(f32);
matrix_scalar_ops!(f64);

/// Failure to build a dense matrix from a collection of rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RowsError {
    /// Matrix dimensions exceed the addressable range.
    Shape(ShapeError),
    /// A row has a different length from the first row.
    RaggedRow {
        /// Zero-based row number.
        row: usize,
        /// Width of the first row.
        expected: usize,
        /// Width of the mismatched row.
        actual: usize,
    },
}

impl core::fmt::Display for RowsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape(error) => error.fmt(f),
            Self::RaggedRow {
                row,
                expected,
                actual,
            } => write!(f, "row {row} has length {actual}, expected {expected}"),
        }
    }
}

impl core::error::Error for RowsError {}

impl From<RowsError> for ShapeError {
    fn from(error: RowsError) -> Self {
        match error {
            RowsError::Shape(error) => error,
            RowsError::RaggedRow {
                expected, actual, ..
            } => Self::LengthMismatch { expected, actual },
        }
    }
}

impl<Q> TryFrom<Vec<Vec<Q>>> for DynamicMatrix<Q> {
    type Error = RowsError;

    fn try_from(rows: Vec<Vec<Q>>) -> Result<Self, Self::Error> {
        let nrows = rows.len();
        let cols = rows.first().map_or(0, Vec::len);
        count(nrows, cols).map_err(RowsError::Shape)?;
        for (row, values) in rows.iter().enumerate() {
            if values.len() != cols {
                return Err(RowsError::RaggedRow {
                    row,
                    expected: cols,
                    actual: values.len(),
                });
            }
        }
        let mut entries = crate::reserved(nrows).map_err(RowsError::Shape)?;
        entries.extend(rows.into_iter().map(IntoIterator::into_iter));
        Self::try_from_fn(nrows, cols, |r, _| {
            entries[r].next().expect("checked row length")
        })
        .map_err(RowsError::Shape)
    }
}
