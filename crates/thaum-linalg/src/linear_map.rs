use crate::SolveError;
use crate::solver::{
    BlockResidual, ErrorMeasure, ScaleDescriptor, SolveReport, check_scratch, normalized_residual,
    rescale_checked, scaled_norm,
};
use gemmstone_core::{ConjTrans, MatrixView, Scaled, VectorView};
use thaum::{LinearMap, LinearMapFactorization, QuantitySpace};

/// Positive reference values tied to the input and output types of a linear map.
///
/// ```compile_fail
/// use thaum_linalg::{f64::*, prelude::*};
/// let map = LinearMap::<Voltage, Current>::from_si_rows([[1.]]);
/// let scales = MapScales::new(1.0 * meter, 1.0 * second).unwrap();
/// map.factor(scales).unwrap();
/// ```
#[derive(Debug, Clone)]
pub struct MapScales<A, B, R: gemmstone_core::KernelReal> {
    raw: ScaleDescriptor<R>,
    spaces: std::marker::PhantomData<fn(A) -> B>,
}

impl<A, B, R> MapScales<A, B, R>
where
    R: gemmstone_core::KernelReal,
    A: QuantitySpace<Scalar = R>,
    B: QuantitySpace<Scalar = R>,
{
    /// Construct positive reference scales from sample input and output quantities.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidScale`] if any input or output coordinate is non-finite or non-positive.
    pub fn new(input: A, output: B) -> Result<Self, SolveError> {
        let raw = ScaleDescriptor::from_raw(
            input.into_coordinates().as_ref().to_vec(),
            output.into_coordinates().as_ref().to_vec(),
        )?;
        Ok(Self {
            raw,
            spaces: std::marker::PhantomData,
        })
    }
}

/// Compute diagnostics for an existing fixed-size factorization.
pub trait LinearMapFactorizationExt<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>> {
    /// Solve `A x = b` and report componentwise backward error using `scales` (`D_x`, `D_b`) and the retained original map coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `scales` or `original` dimensions do not match,
    /// [`SolveError::Fixed`] if the solve fails, or [`SolveError::Backend`] if residual reporting fails.
    fn solve_with_report<R>(
        &self,
        original: LinearMap<A, B>,
        rhs: B,
        scales: &MapScales<A, B, R>,
    ) -> Result<(A, SolveReport<R>), SolveError>
    where
        R: gemmstone_core::KernelReal,
        A: QuantitySpace<Scalar = R>;
}

impl<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>> LinearMapFactorizationExt<A, B>
    for LinearMapFactorization<A, B>
{
    fn solve_with_report<R>(
        &self,
        original: LinearMap<A, B>,
        rhs: B,
        scales: &MapScales<A, B, R>,
    ) -> Result<(A, SolveReport<R>), SolveError>
    where
        R: gemmstone_core::KernelReal,
        A: QuantitySpace<Scalar = R>,
    {
        let n = A::DIMENSION;
        if scales.raw.d_x().len() != n || scales.raw.d_b().len() != n {
            return Err(SolveError::DimensionMismatch {
                operand: "scales",
                expected: (n, n),
                actual: (scales.raw.d_b().len(), scales.raw.d_x().len()),
            });
        }

        let b_values = rhs.into_coordinates();
        let x_values = self
            .solve(B::from_coordinates(b_values))?
            .into_coordinates();
        let sol = A::from_coordinates(x_values);

        let report = dense_report(&original, b_values.as_ref(), x_values.as_ref(), scales)?;
        Ok((sol, report))
    }
}

fn dense_report<A, B, R>(
    original: &LinearMap<A, B>,
    rhs: &[R],
    solution: &[R],
    scales: &MapScales<A, B, R>,
) -> Result<SolveReport<R>, SolveError>
where
    A: QuantitySpace<Scalar = R>,
    B: QuantitySpace<Scalar = R>,
    R: gemmstone_core::KernelReal,
{
    let n = A::DIMENSION;
    let mut flat_a = Vec::with_capacity(n * n);
    for row in original.si_rows().as_ref() {
        flat_a.extend_from_slice(row.as_ref());
    }
    let a_view =
        MatrixView::from_row_major(&flat_a, n, n).map_err(|_| SolveError::DimensionMismatch {
            operand: "linear map rows",
            expected: (n, n),
            actual: (flat_a.len(), 1),
        })?;
    let mut physical_residuals = Vec::with_capacity(n);
    let mut norm_r = Scaled::new(R::ZERO);
    let backward_error = gemmstone::dense::refine::backward_error_with_residuals(
        a_view,
        ConjTrans::NoTrans,
        VectorView::from_slice(rhs),
        VectorView::from_slice(solution),
        |i, residual| {
            norm_r = norm_r.hypot(residual.quotient(Scaled::new(scales.raw.d_b()[i])));
            let magnitude = residual.rounded();
            physical_residuals.push(BlockResidual {
                name: "coordinate",
                kind_name: "canonical_si",
                max_abs_si: magnitude,
                l2_si: magnitude,
            });
        },
    )
    .map_err(SolveError::from)?;
    let normalized_residual = normalized_residual(norm_r, scaled_norm(rhs, scales.raw.d_b()));
    Ok(SolveReport {
        physical_residuals,
        normalized_residual: Some(normalized_residual),
        error: ErrorMeasure::ComponentwiseBackward(backward_error),
        condition_estimate: None,
        #[cfg(feature = "sparse")]
        refactor_status: None,
        iterations: None,
        termination_reason: None,
    })
}

pub use gemmstone::dense::LuOptions as DenseLuOptions;

/// Accelerated factorization for a typed map.
pub trait LinearMapExt<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>> {
    /// Apply physical reference scales and factor using automatic scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if the map is not square, [`SolveError::DimensionMismatch`]
    /// if `scales` dimensions do not match, or [`SolveError::NonFinite`], [`SolveError::OutOfRange`],
    /// or [`SolveError::Backend`] if rescaling or factorization fails.
    fn factor<R>(
        self,
        scales: MapScales<A, B, R>,
    ) -> Result<NormalizedLinearMapLu<A, B, R>, SolveError>
    where
        Self: Sized,
        R: gemmstone::kernels::GemmScalar + gemmstone_core::KernelReal,
        A: QuantitySpace<Scalar = R>,
    {
        let mut scratch = crate::MemBuffer::new(gemmstone::Lu::<R>::factor_scratch_req(
            A::DIMENSION,
            crate::Executor::Seq,
        ));
        self.factor_with_scratch(
            DenseLuOptions::default().equilibrate(false),
            scales,
            crate::Executor::Seq,
            crate::MemStack::new(&mut scratch),
        )
    }

    /// Set dense LU options and provide fixed scratch for a physically scaled map.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if the map is not square, [`SolveError::DimensionMismatch`]
    /// if `scales` dimensions do not match, or [`SolveError::NonFinite`], [`SolveError::OutOfRange`],
    /// or [`SolveError::Backend`] if rescaling, scratch allocation, or factorization fails.
    fn factor_with_scratch<R>(
        self,
        options: DenseLuOptions<R>,
        scales: MapScales<A, B, R>,
        exec: gemmstone_core::Executor<'_>,
        stack: &mut gemmstone_core::MemStack,
    ) -> Result<NormalizedLinearMapLu<A, B, R>, SolveError>
    where
        R: gemmstone::kernels::GemmScalar + gemmstone_core::KernelReal,
        A: QuantitySpace<Scalar = R>;
}

impl<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>> LinearMapExt<A, B>
    for LinearMap<A, B>
{
    fn factor_with_scratch<R>(
        self,
        options: DenseLuOptions<R>,
        scales: MapScales<A, B, R>,
        exec: gemmstone_core::Executor<'_>,
        stack: &mut gemmstone_core::MemStack,
    ) -> Result<NormalizedLinearMapLu<A, B, R>, SolveError>
    where
        R: gemmstone::kernels::GemmScalar + gemmstone_core::KernelReal,
        A: QuantitySpace<Scalar = R>,
    {
        if A::DIMENSION != B::DIMENSION {
            return Err(SolveError::NonSquare {
                rows: B::DIMENSION,
                cols: A::DIMENSION,
            });
        }
        let n = A::DIMENSION;
        if scales.raw.d_x().len() != n || scales.raw.d_b().len() != n {
            return Err(SolveError::DimensionMismatch {
                operand: "scales",
                expected: (n, n),
                actual: (scales.raw.d_b().len(), scales.raw.d_x().len()),
            });
        }
        let mut a_hat = gemmstone::dense::Mat::<R>::try_zeros(n, n)
            .map_err(gemmstone_core::SolveError::from)?;
        for (i, row) in self.si_rows().as_ref().iter().enumerate() {
            let db = scales.raw.d_b()[i];
            for (j, &val) in row.as_ref().iter().enumerate() {
                a_hat[(i, j)] = rescale_checked(val, scales.raw.d_x()[j], db)?;
            }
        }
        let lu = gemmstone::dense::Lu::factor_with_scratch(a_hat.view(), options, exec, stack)
            .map_err(SolveError::from)?;
        Ok(NormalizedLinearMapLu {
            original: self,
            lu,
            scales,
        })
    }
}

/// Reusable normalized dense LU factorization for a [`LinearMap`] backed by `gemmstone::dense::Lu`.
pub struct NormalizedLinearMapLu<
    A: QuantitySpace,
    B: QuantitySpace<Scalar = A::Scalar>,
    R: gemmstone::kernels::GemmScalar + gemmstone_core::KernelReal,
> {
    original: LinearMap<A, B>,
    lu: gemmstone::dense::Lu<R>,
    scales: MapScales<A, B, R>,
}

impl<A, B, R> std::fmt::Debug for NormalizedLinearMapLu<A, B, R>
where
    A: QuantitySpace,
    B: QuantitySpace<Scalar = A::Scalar>,
    R: gemmstone::kernels::GemmScalar + gemmstone_core::KernelReal,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NormalizedLinearMapLu")
            .field("dimension", &A::DIMENSION)
            .finish_non_exhaustive()
    }
}

impl<A, B, R> NormalizedLinearMapLu<A, B, R>
where
    A: QuantitySpace<Scalar = R>,
    B: QuantitySpace<Scalar = R>,
    R: gemmstone::kernels::GemmScalar + gemmstone_core::KernelReal,
{
    /// Scratch memory required by [`Self::solve_with_scratch`] and [`Self::solve_with_report`].
    pub fn solve_scratch_req(
        &self,
        exec: gemmstone_core::Executor<'_>,
    ) -> gemmstone_core::StackReq {
        self.lu.solve_scratch_req(1, exec)
    }

    /// Solve without computing residuals.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if scaling, unscaling, or the underlying dense LU solve fails.
    pub fn solve(&self, rhs: B) -> Result<A, SolveError> {
        let exec = crate::Executor::Seq;
        let mut scratch = crate::MemBuffer::new(self.solve_scratch_req(exec));
        self.solve_with_scratch(rhs, exec, crate::MemStack::new(&mut scratch))
    }

    /// Reuse fixed scratch. Coordinates stay in the map's fixed-size arrays.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if `stack` is too small, or [`SolveError`] if
    /// scaling, unscaling, execution cancellation, or the underlying dense LU solve fails.
    pub fn solve_with_scratch(
        &self,
        rhs: B,
        exec: crate::Executor<'_>,
        stack: &mut crate::MemStack,
    ) -> Result<A, SolveError> {
        let x = self.solve_coordinates(rhs.into_coordinates().as_ref(), exec, stack)?;
        Ok(A::from_coordinates(x))
    }

    fn solve_coordinates(
        &self,
        b: &[R],
        exec: crate::Executor<'_>,
        stack: &mut crate::MemStack,
    ) -> Result<A::Array<R>, SolveError> {
        check_scratch(stack, self.solve_scratch_req(exec))?;
        let mut work = A::splat(R::ZERO);
        self.scales.raw.scale_rhs(b, work.as_mut())?;
        self.lu.solve_vec_in_place(
            gemmstone_core::VectorViewMut::from_slice(work.as_mut()),
            ConjTrans::NoTrans,
            exec,
            stack,
        )?;
        self.scales.raw.unscale_solution_in_place(work.as_mut())?;
        Ok(work)
    }

    /// Solve `A x = b` using `stack` and return the solution together with a physical [`SolveReport`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if `stack` is too small, or [`SolveError`] if
    /// scaling, solving, unscaling, or residual reporting fails.
    pub fn solve_with_report(
        &self,
        rhs: B,
        exec: gemmstone_core::Executor<'_>,
        stack: &mut gemmstone_core::MemStack,
    ) -> Result<(A, SolveReport<R>), SolveError> {
        let b = rhs.into_coordinates();
        let x = self.solve_coordinates(b.as_ref(), exec, stack)?;
        let report = dense_report(&self.original, b.as_ref(), x.as_ref(), &self.scales)?;
        Ok((A::from_coordinates(x), report))
    }
}
