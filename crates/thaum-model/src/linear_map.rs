use crate::Zero;
use crate::{Coordinate, QuantitySpace, SolveError, SpaceField, SpaceValue};
use core::ops::Mul;

/// Relationship between a coordinate type and its time derivative.
/// The catalog supplies the relationship even for primitive scalar inputs.
pub trait RateOf<T> {
    /// Time-derivative space corresponding to `T`.
    type Rate;
}

type Rate<D, T> = <D as RateOf<T>>::Rate;

/// A map between named quantity spaces. Coefficients are checked by the builder
/// before being stored as canonical SI numbers in fixed-size arrays.
///
pub struct LinearMap<From: QuantitySpace, To: QuantitySpace<Scalar = From::Scalar>, D = ()> {
    rates: core::marker::PhantomData<fn() -> D>,
    rows: To::Array<From::Array<From::Scalar>>,
}

impl<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>, D> core::fmt::Debug
    for LinearMap<A, B, D>
where
    A::Scalar: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list()
            .entries(self.rows.as_ref().iter().map(AsRef::as_ref))
            .finish()
    }
}

impl<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>, D> Copy for LinearMap<A, B, D> {}
impl<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>, D> Clone for LinearMap<A, B, D> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Typed construction API shared by both `linear_map!` forms.
pub struct LinearMapBuilder<From: QuantitySpace, To: QuantitySpace<Scalar = From::Scalar>, D = ()> {
    map: LinearMap<From, To, D>,
}

impl<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>, D> core::fmt::Debug
    for LinearMapBuilder<A, B, D>
where
    A::Scalar: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LinearMapBuilder")
            .field("map", &self.map)
            .finish()
    }
}

impl<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>, D> LinearMap<A, B, D> {
    // A change and its rate per SI second have the same coordinate layout.
    fn apply_coordinates(&self, coordinates: &[A::Scalar], output: &mut [A::Scalar]) {
        for (row, value) in self.rows.as_ref().iter().zip(output) {
            for (entry, coordinate) in row.as_ref().iter().zip(coordinates) {
                *value += *entry * *coordinate;
            }
        }
    }

    /// Import coefficients expressed in canonical SI coordinates.
    /// Each row corresponds to one output, with one column per input.
    /// Prefer [`Self::builder`] when the coefficient quantities are known.
    pub fn from_si_rows(rows: B::Array<A::Array<A::Scalar>>) -> Self {
        Self {
            rows,
            rates: core::marker::PhantomData,
        }
    }

    /// Borrow the canonical SI coefficients in output-by-input order.
    pub fn si_rows(&self) -> &B::Array<A::Array<A::Scalar>> {
        &self.rows
    }

    /// Start building a zero-initialized [`LinearMap`] between spaces `A` and `B`.
    pub fn builder() -> LinearMapBuilder<A, B, D> {
        LinearMapBuilder {
            map: Self {
                rates: core::marker::PhantomData,
                rows: B::splat(A::splat(A::Scalar::zero())),
            },
        }
    }

    /// Compose with a map whose output space is this map's input space.
    pub fn compose<C: QuantitySpace<Scalar = A::Scalar>>(
        self,
        rhs: LinearMap<C, A, D>,
    ) -> LinearMap<C, B, D> {
        let mut result = LinearMap::<C, B, D>::builder().build();

        for (row, output) in self.rows.as_ref().iter().zip(result.rows.as_mut()) {
            for (factor, rhs_row) in row.as_ref().iter().zip(rhs.rows.as_ref()) {
                for (out, value) in output.as_mut().iter_mut().zip(rhs_row.as_ref()) {
                    *out += *factor * *value;
                }
            }
        }
        result
    }

    /// Solve a square map using row/column equilibration and partial pivoting.
    /// Zero or numerically singular pivots and non-finite values return errors.
    /// Unrepresentable intermediate scaling or results return `OutOfRange`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if the map is non-square, singular, non-finite, or out of range.
    pub fn solve(self, rhs: B) -> Result<A, SolveError>
    where
        A::Scalar: crate::RealScalar,
    {
        self.factorize()?.solve(rhs)
    }

    /// Factor once and reuse for several right-hand sides of the same space.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if the map is non-square, singular, non-finite, or out of range.
    pub fn factorize(self) -> Result<LinearMapFactorization<A, B>, SolveError> {
        if A::DIMENSION != B::DIMENSION {
            return Err(SolveError::NonSquare);
        }

        Ok(LinearMapFactorization {
            factorization: gemmstone_fixed::Lu::factorize(
                self.rows,
                A::splat(A::Scalar::zero()),
                A::splat(0usize),
            )?,
        })
    }
}

/// A physically compatible coefficient stored in a map's selected precision.
#[doc(hidden)]
pub trait MapCoefficient<I, O, F>: Mul<I, Output = O> {
    fn into_coefficient(self) -> F;
}

// Only bare f64 literals can narrow to f32. Coordinates with a physical
// kind must match the target precision exactly.
trait CoefficientPrecision<C, F> {
    fn convert(self) -> F;
}
impl<C, F> CoefficientPrecision<C, F> for F {
    fn convert(self) -> F {
        self
    }
}
impl CoefficientPrecision<f64, f32> for f64 {
    fn convert(self) -> f32 {
        self as f32
    }
}

impl<I, O, C, F> MapCoefficient<I, O, F> for C
where
    C: Coordinate + Mul<I, Output = O>,
    C::Repr: CoefficientPrecision<C, F>,
{
    fn into_coefficient(self) -> F {
        <C::Repr as CoefficientPrecision<C, F>>::convert(self.into_scalar())
    }
}

/// Maps a scalar or fixed vector field to its element quantity kind and component count.
pub trait FieldComponents<Elem, const N: usize>: SpaceValue {}

impl<Q: Coordinate + SpaceValue> FieldComponents<Q, 1> for Q {}

impl<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>, D> LinearMapBuilder<A, B, D> {
    /// Assign a coefficient with a type satisfying `coefficient * input = output`.
    /// For vector fields a scalar/quantity coefficient scales each corresponding
    /// component, producing a diagonal block in the flattened matrix.
    /// Omitted entries are zero. Assigning an entry again replaces its value.
    pub fn coefficient<I, O, C>(
        mut self,
        output: SpaceField<B, O>,
        input: SpaceField<A, I>,
        value: C,
    ) -> Self
    where
        I: SpaceValue<Scalar = A::Scalar>,
        O: SpaceValue<Scalar = A::Scalar>,
        C: MapCoefficient<I, O, A::Scalar>,
    {
        assert_eq!(
            I::DIMENSION,
            O::DIMENSION,
            "scalar coefficients must preserve field shape"
        );

        let value = value.into_coefficient();
        for component in 0..I::DIMENSION {
            self.map.rows.as_mut()[output.index + component].as_mut()[input.index + component] =
                value;
        }
        self
    }

    /// Assign an entry or block by evaluating a linear expression on unit SI basis inputs.
    ///
    /// This supports direct divisions such as `state.force / mass` where `1 / mass`
    /// has no registered reciprocal kind, as well as matrix-vector products on vector fields.
    #[doc(hidden)]
    pub fn coefficient_from_fn<I, O, F>(
        mut self,
        output: SpaceField<B, O>,
        input: SpaceField<A, I>,
        f: F,
    ) -> Self
    where
        I: SpaceValue<Scalar = A::Scalar>,
        O: SpaceValue<Scalar = A::Scalar>,
        F: Fn(I) -> O,
    {
        let mut in_buf = A::splat(A::Scalar::zero());
        let mut out_buf = B::splat(A::Scalar::zero());
        for col_offset in 0..I::DIMENSION {
            in_buf.as_mut()[col_offset] = broomstick_core::One::one();
            let basis = I::read_coordinates(&in_buf.as_ref()[..I::DIMENSION]);
            in_buf.as_mut()[col_offset] = A::Scalar::zero();
            let out = f(basis);
            O::write_coordinates(out, &mut out_buf.as_mut()[..O::DIMENSION]);
            for row_offset in 0..O::DIMENSION {
                self.map.rows.as_mut()[output.index + row_offset].as_mut()
                    [input.index + col_offset] = out_buf.as_ref()[row_offset];
            }
        }
        self
    }

    /// Assign a general `R × C` matrix block mapping a `C`-component input field (`I`)
    /// into an `R`-component output field (`O`), checking `K * IElem = OElem` at compile time.
    ///
    /// Supports vector→vector, vector→scalar, scalar→vector, and scalar→scalar blocks.
    /// Repeated assignments to the same `(output, input)` block replace previous entries.
    ///
    pub fn block<I, O, IElem, OElem, K, const R: usize, const C: usize>(
        mut self,
        output: SpaceField<B, O>,
        input: SpaceField<A, I>,
        matrix: impl Into<[[K; C]; R]>,
    ) -> Self
    where
        I: FieldComponents<IElem, C, Scalar = A::Scalar>,
        O: FieldComponents<OElem, R, Scalar = A::Scalar>,
        K: MapCoefficient<IElem, OElem, A::Scalar> + Copy,
    {
        for (r, row) in matrix.into().into_iter().enumerate() {
            for (c, value) in row.into_iter().enumerate() {
                self.map.rows.as_mut()[output.index + r].as_mut()[input.index + c] =
                    value.into_coefficient();
            }
        }
        self
    }

    /// Finalize and return the constructed [`LinearMap`].
    pub fn build(self) -> LinearMap<A, B, D> {
        self.map
    }
}

impl<A, B, D: RateOf<A> + RateOf<B>> LinearMap<A, B, D>
where
    A: QuantitySpace,
    B: QuantitySpace<Scalar = A::Scalar>,
    Rate<D, A>: QuantitySpace<Scalar = A::Scalar>,
    Rate<D, B>: QuantitySpace<Scalar = A::Scalar>,
{
    /// Apply the same coefficients to the time rates of the input and output spaces.
    pub fn apply_rate(self, rates: Rate<D, A>) -> Rate<D, B> {
        Self::check_rate_dimensions();
        let mut output = Rate::<D, B>::splat(A::Scalar::zero());
        self.apply_coordinates(rates.into_coordinates().as_ref(), output.as_mut());
        Rate::<D, B>::from_coordinates(output)
    }

    fn check_rate_dimensions() {
        assert_eq!(
            A::DIMENSION,
            Rate::<D, A>::DIMENSION,
            "rate space must preserve input coordinates"
        );
        assert_eq!(
            B::DIMENSION,
            Rate::<D, B>::DIMENSION,
            "rate space must preserve output coordinates"
        );
    }

    /// Retain the coefficients in a map between time rates for composition or solving.
    pub fn rate_map(self) -> LinearMap<Rate<D, A>, Rate<D, B>, D> {
        Self::check_rate_dimensions();
        let mut rows = Rate::<D, B>::splat(Rate::<D, A>::splat(A::Scalar::zero()));
        for (target, source) in rows.as_mut().iter_mut().zip(self.rows.as_ref()) {
            target.as_mut().copy_from_slice(source.as_ref());
        }
        LinearMap::from_si_rows(rows)
    }
}

impl<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>, D> Mul<A> for LinearMap<A, B, D> {
    type Output = B;

    fn mul(self, rhs: A) -> B {
        let coordinates = rhs.into_coordinates();
        let mut output = B::splat(A::Scalar::zero());

        self.apply_coordinates(coordinates.as_ref(), output.as_mut());
        B::from_coordinates(output)
    }
}

/// Reusable LU decomposition retaining both input and output quantity spaces.
/// Retains the original coefficients to check each solution's backward error.
pub struct LinearMapFactorization<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>> {
    factorization: SpaceLu<A, B>,
}

impl<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>> core::fmt::Debug
    for LinearMapFactorization<A, B>
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LinearMapFactorization")
            .field("dimension", &A::DIMENSION)
            .finish_non_exhaustive()
    }
}

type Coordinates<S> = <S as QuantitySpace>::Array<<S as QuantitySpace>::Scalar>;
type SpaceLu<A, B> = gemmstone_fixed::Lu<
    <B as QuantitySpace>::Array<Coordinates<A>>,
    Coordinates<A>,
    <A as QuantitySpace>::Array<usize>,
>;
impl<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>> LinearMapFactorization<A, B> {
    /// Solve for `x` in `map * x = rhs` using the cached factorization.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `rhs` or the resulting solution is non-finite or out of range.
    pub fn solve(&self, rhs: B) -> Result<A, SolveError>
    where
        A::Scalar: crate::RealScalar,
    {
        let values = rhs.into_coordinates();
        let mut result = A::splat(A::Scalar::zero());
        self.factorization.solve(values.as_ref(), result.as_mut())?;

        Ok(A::from_coordinates(result))
    }
}

impl<A: QuantitySpace, B: QuantitySpace<Scalar = A::Scalar>, D> LinearMap<A, B, D>
where
    A::Scalar: crate::RealScalar,
{
    /// Apply with compensated f64 accumulation. Intermediate products must fit f64.
    pub fn apply_accurate(self, input: A) -> B {
        use crate::RealScalar;
        let coordinates = input.into_coordinates();
        let mut output = B::splat(A::Scalar::zero());

        for (row, value) in self.rows.as_ref().iter().zip(output.as_mut()) {
            let mut sum = broomstick_sum::Accumulator::<f64>::new();

            for (a, b) in row.as_ref().iter().zip(coordinates.as_ref()) {
                sum.add_product(a.to_f64(), b.to_f64());
            }
            *value = A::Scalar::from_f64(sum.total());
        }
        B::from_coordinates(output)
    }
}
