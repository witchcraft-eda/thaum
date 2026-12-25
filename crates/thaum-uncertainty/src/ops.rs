//! Typed physical arithmetic rules for [`Uncertain`].

use std::borrow::Borrow;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use thaum::{LocalValue, One, Zero};

use super::{Sensitivities, Uncertain, UncertainRecip, UncertainSqrt, UncertainValue};
use thaum::Number;

#[inline]
fn add_uncertain<Q, R>(lhs: &Uncertain<Q>, rhs: &Uncertain<R>) -> Uncertain<Q::Output>
where
    Q: UncertainValue + Add<R>,
    R: UncertainValue,
    Q::Output: UncertainValue,
{
    Uncertain {
        nominal: lhs.nominal + rhs.nominal,
        sensitivities: lhs
            .sensitivities
            .linear_combination(1.0, &rhs.sensitivities, 1.0),
    }
}

#[inline]
fn sub_uncertain<Q, R>(lhs: &Uncertain<Q>, rhs: &Uncertain<R>) -> Uncertain<Q::Output>
where
    Q: UncertainValue + Sub<R>,
    R: UncertainValue,
    Q::Output: UncertainValue,
{
    Uncertain {
        nominal: lhs.nominal - rhs.nominal,
        sensitivities: lhs
            .sensitivities
            .linear_combination(1.0, &rhs.sensitivities, -1.0),
    }
}

#[inline]
fn mul_uncertain<Q, R>(lhs: &Uncertain<Q>, rhs: &Uncertain<R>) -> Uncertain<Q::Output>
where
    Q: UncertainValue + Mul<R>,
    R: UncertainValue,
    Q::Output: UncertainValue,
{
    let q_si = lhs.nominal.nominal_si_f64();
    let r_si = rhs.nominal.nominal_si_f64();
    Uncertain {
        nominal: lhs.nominal * rhs.nominal,
        sensitivities: lhs
            .sensitivities
            .linear_combination(r_si, &rhs.sensitivities, q_si),
    }
}

// Combine derivatives source by source before rounding to f64. The
// coefficients of dq and dr can overflow or underflow on their own.
#[inline]
fn quotient_rule<R: UncertainValue>(
    numerator_si: f64,
    numerator_sens: &Sensitivities,
    rhs: &Uncertain<R>,
) -> (f64, Sensitivities) {
    let r = rhs.nominal.nominal_si_f64();
    let quotient = numerator_si / r;
    let [inv, adjust] = super::reciprocal_factors(r);
    let sensitivities = numerator_sens.combine(&rhs.sensitivities, |dq, dr| {
        if dr == 0.0 {
            return dq / r;
        }
        thaum::sum_products([
            [dq, r, inv, inv, adjust, adjust],
            [-dr, numerator_si, inv, inv, adjust, adjust],
        ])
    });
    (quotient, sensitivities)
}

#[inline]
fn div_uncertain<Q, R>(lhs: &Uncertain<Q>, rhs: &Uncertain<R>) -> Uncertain<Q::Output>
where
    Q: UncertainValue + Div<R>,
    R: UncertainValue,
    Q::Output: UncertainValue,
{
    let (_, sensitivities) = quotient_rule(lhs.nominal.nominal_si_f64(), &lhs.sensitivities, rhs);
    Uncertain {
        nominal: lhs.nominal / rhs.nominal,
        sensitivities,
    }
}

#[inline]
fn div_exact_numerator<R: UncertainRecip>(
    numerator_si: f64,
    rhs: &Uncertain<R>,
) -> Uncertain<R::Output> {
    let (quotient, sensitivities) = quotient_rule(numerator_si, &Sensitivities::empty(), rhs);
    Uncertain {
        nominal: R::Output::from_nominal_si_f64(quotient),
        sensitivities,
    }
}

// --- Uncertain <op> Uncertain (owned and borrowed combinations) ---

macro_rules! impl_uncertain_pair_op {
    ($trait:ident, $method:ident, $helper:ident) => {
        impl<Q, R> $trait<Uncertain<R>> for Uncertain<Q>
        where
            Q: UncertainValue + $trait<R>,
            R: UncertainValue,
            Q::Output: UncertainValue,
        {
            type Output = Uncertain<Q::Output>;

            #[inline]
            fn $method(self, rhs: Uncertain<R>) -> Self::Output {
                $helper(&self, &rhs)
            }
        }

        impl<Q, R> $trait<&Uncertain<R>> for Uncertain<Q>
        where
            Q: UncertainValue + $trait<R>,
            R: UncertainValue,
            Q::Output: UncertainValue,
        {
            type Output = Uncertain<Q::Output>;

            #[inline]
            fn $method(self, rhs: &Uncertain<R>) -> Self::Output {
                $helper(&self, rhs)
            }
        }

        impl<Q, R> $trait<Uncertain<R>> for &Uncertain<Q>
        where
            Q: UncertainValue + $trait<R>,
            R: UncertainValue,
            Q::Output: UncertainValue,
        {
            type Output = Uncertain<Q::Output>;

            #[inline]
            fn $method(self, rhs: Uncertain<R>) -> Self::Output {
                $helper(self, &rhs)
            }
        }

        impl<Q, R> $trait<&Uncertain<R>> for &Uncertain<Q>
        where
            Q: UncertainValue + $trait<R>,
            R: UncertainValue,
            Q::Output: UncertainValue,
        {
            type Output = Uncertain<Q::Output>;

            #[inline]
            fn $method(self, rhs: &Uncertain<R>) -> Self::Output {
                $helper(self, rhs)
            }
        }
    };
}

impl_uncertain_pair_op!(Add, add, add_uncertain);
impl_uncertain_pair_op!(Sub, sub, sub_uncertain);
impl_uncertain_pair_op!(Mul, mul, mul_uncertain);
impl_uncertain_pair_op!(Div, div, div_uncertain);

impl<Q> Neg for Uncertain<Q>
where
    Q: UncertainValue + Neg,
    Q::Output: UncertainValue,
{
    type Output = Uncertain<Q::Output>;

    #[inline]
    fn neg(mut self) -> Self::Output {
        self.sensitivities.scale_in_place(-1.0);
        Uncertain {
            nominal: -self.nominal,
            sensitivities: self.sensitivities,
        }
    }
}

impl<Q> Neg for &Uncertain<Q>
where
    Q: UncertainValue + Neg,
    Q::Output: UncertainValue,
{
    type Output = Uncertain<Q::Output>;

    #[inline]
    fn neg(self) -> Self::Output {
        Uncertain {
            nominal: -self.nominal,
            sensitivities: self.sensitivities.scaled(-1.0),
        }
    }
}

// --- Uncertain <op> Deterministic RHS (scalars, Number, and typed quantities) ---

impl<Q, R> Add<R> for Uncertain<Q>
where
    Q: UncertainValue + Add<R>,
    R: UncertainValue,
    Q::Output: UncertainValue,
{
    type Output = Uncertain<Q::Output>;

    #[inline]
    fn add(self, rhs: R) -> Self::Output {
        Uncertain {
            nominal: self.nominal + rhs,
            sensitivities: self.sensitivities,
        }
    }
}

impl<Q, R> Add<R> for &Uncertain<Q>
where
    Q: UncertainValue + Add<R>,
    R: UncertainValue,
    Q::Output: UncertainValue,
{
    type Output = Uncertain<Q::Output>;

    #[inline]
    fn add(self, rhs: R) -> Self::Output {
        Uncertain {
            nominal: self.nominal + rhs,
            sensitivities: self.sensitivities.clone(),
        }
    }
}

impl<Q, R> Sub<R> for Uncertain<Q>
where
    Q: UncertainValue + Sub<R>,
    R: UncertainValue,
    Q::Output: UncertainValue,
{
    type Output = Uncertain<Q::Output>;

    #[inline]
    fn sub(self, rhs: R) -> Self::Output {
        Uncertain {
            nominal: self.nominal - rhs,
            sensitivities: self.sensitivities,
        }
    }
}

impl<Q, R> Sub<R> for &Uncertain<Q>
where
    Q: UncertainValue + Sub<R>,
    R: UncertainValue,
    Q::Output: UncertainValue,
{
    type Output = Uncertain<Q::Output>;

    #[inline]
    fn sub(self, rhs: R) -> Self::Output {
        Uncertain {
            nominal: self.nominal - rhs,
            sensitivities: self.sensitivities.clone(),
        }
    }
}

impl<Q, R> Mul<R> for Uncertain<Q>
where
    Q: UncertainValue + Mul<R>,
    R: UncertainValue,
    Q::Output: UncertainValue,
{
    type Output = Uncertain<Q::Output>;

    #[inline]
    fn mul(mut self, rhs: R) -> Self::Output {
        self.sensitivities.scale_in_place(rhs.nominal_si_f64());
        Uncertain {
            nominal: self.nominal * rhs,
            sensitivities: self.sensitivities,
        }
    }
}

impl<Q, R> Mul<R> for &Uncertain<Q>
where
    Q: UncertainValue + Mul<R>,
    R: UncertainValue,
    Q::Output: UncertainValue,
{
    type Output = Uncertain<Q::Output>;

    #[inline]
    fn mul(self, rhs: R) -> Self::Output {
        Uncertain {
            nominal: self.nominal * rhs,
            sensitivities: self.sensitivities.scaled(rhs.nominal_si_f64()),
        }
    }
}

impl<Q, R> Div<R> for Uncertain<Q>
where
    Q: UncertainValue + Div<R>,
    R: UncertainValue,
    Q::Output: UncertainValue,
{
    type Output = Uncertain<Q::Output>;

    #[inline]
    fn div(mut self, rhs: R) -> Self::Output {
        self.sensitivities.div_in_place(rhs.nominal_si_f64());
        Uncertain {
            nominal: self.nominal / rhs,
            sensitivities: self.sensitivities,
        }
    }
}

impl<Q, R> Div<R> for &Uncertain<Q>
where
    Q: UncertainValue + Div<R>,
    R: UncertainValue,
    Q::Output: UncertainValue,
{
    type Output = Uncertain<Q::Output>;

    #[inline]
    fn div(self, rhs: R) -> Self::Output {
        Uncertain {
            nominal: self.nominal / rhs,
            sensitivities: self.sensitivities.divided(rhs.nominal_si_f64()),
        }
    }
}

// --- Deterministic LHS <op> Uncertain RHS ---

macro_rules! impl_left_scalar_and_number {
    ($scalar:ty) => {
        // Left multiplication by `$scalar` or `Number<$scalar>` puts `R` on the LEFT of
        // `Mul<$scalar>` (and requires `R: UncertainValue`), avoiding `$lhs: Mul<R>` trait recursion!
        impl<R> Mul<Uncertain<R>> for $scalar
        where
            R: UncertainValue<Scalar = $scalar> + Mul<$scalar, Output = R>,
        {
            type Output = Uncertain<R>;
            #[inline]
            fn mul(self, rhs: Uncertain<R>) -> Self::Output {
                rhs * self
            }
        }

        impl<R> Mul<&Uncertain<R>> for $scalar
        where
            R: UncertainValue<Scalar = $scalar> + Mul<$scalar, Output = R>,
        {
            type Output = Uncertain<R>;
            #[inline]
            fn mul(self, rhs: &Uncertain<R>) -> Self::Output {
                rhs * self
            }
        }

        impl<R> Div<Uncertain<R>> for $scalar
        where
            R: UncertainRecip<Scalar = $scalar>,
            R::Output: Mul<$scalar, Output = R::Output>,
        {
            type Output = Uncertain<R::Output>;
            #[inline]
            fn div(self, rhs: Uncertain<R>) -> Self::Output {
                div_exact_numerator(self.nominal_si_f64(), &rhs)
            }
        }

        impl<R> Div<&Uncertain<R>> for $scalar
        where
            R: UncertainRecip<Scalar = $scalar>,
            R::Output: Mul<$scalar, Output = R::Output>,
        {
            type Output = Uncertain<R::Output>;
            #[inline]
            fn div(self, rhs: &Uncertain<R>) -> Self::Output {
                div_exact_numerator(self.nominal_si_f64(), rhs)
            }
        }

        impl<R> Mul<Uncertain<R>> for Number<$scalar>
        where
            R: UncertainValue<Scalar = $scalar> + Mul<Number<$scalar>, Output = R>,
        {
            type Output = Uncertain<R>;
            #[inline]
            fn mul(self, rhs: Uncertain<R>) -> Self::Output {
                rhs * self
            }
        }

        impl<R> Mul<&Uncertain<R>> for Number<$scalar>
        where
            R: UncertainValue<Scalar = $scalar> + Mul<Number<$scalar>, Output = R>,
        {
            type Output = Uncertain<R>;
            #[inline]
            fn mul(self, rhs: &Uncertain<R>) -> Self::Output {
                rhs * self
            }
        }

        impl<R> Div<Uncertain<R>> for Number<$scalar>
        where
            R: UncertainRecip<Scalar = $scalar>,
            R::Output: Mul<Number<$scalar>, Output = R::Output>,
        {
            type Output = Uncertain<R::Output>;
            #[inline]
            fn div(self, rhs: Uncertain<R>) -> Self::Output {
                div_exact_numerator(self.nominal_si_f64(), &rhs)
            }
        }

        impl<R> Div<&Uncertain<R>> for Number<$scalar>
        where
            R: UncertainRecip<Scalar = $scalar>,
            R::Output: Mul<Number<$scalar>, Output = R::Output>,
        {
            type Output = Uncertain<R::Output>;
            #[inline]
            fn div(self, rhs: &Uncertain<R>) -> Self::Output {
                div_exact_numerator(self.nominal_si_f64(), rhs)
            }
        }
    };
}

// Left-hand `+` and `-` is intentionally restricted to affine `Temperature` points
// (`celsius.at(20.0) + dt`, `t0 - t_uncertain`) rather than linear `Zero` coordinates,
// preserving unique `Q: Add<?W>` type inference for `Dual<Q, D> + Dual::zero()`.
macro_rules! impl_left_concrete_add_sub {
    ($lhs:ty, $rhs:ty => $out:ty) => {
        impl Add<Uncertain<$rhs>> for $lhs {
            type Output = Uncertain<$out>;
            #[inline]
            fn add(self, rhs: Uncertain<$rhs>) -> Self::Output {
                Uncertain {
                    nominal: self + rhs.nominal,
                    sensitivities: rhs.sensitivities,
                }
            }
        }

        impl Add<&Uncertain<$rhs>> for $lhs {
            type Output = Uncertain<$out>;
            #[inline]
            fn add(self, rhs: &Uncertain<$rhs>) -> Self::Output {
                Uncertain {
                    nominal: self + rhs.nominal,
                    sensitivities: rhs.sensitivities.clone(),
                }
            }
        }

        impl Sub<Uncertain<$rhs>> for $lhs {
            type Output = Uncertain<$out>;
            #[inline]
            fn sub(self, rhs: Uncertain<$rhs>) -> Self::Output {
                Uncertain {
                    nominal: self - rhs.nominal,
                    sensitivities: rhs.sensitivities.scaled(-1.0),
                }
            }
        }

        impl Sub<&Uncertain<$rhs>> for $lhs {
            type Output = Uncertain<$out>;
            #[inline]
            fn sub(self, rhs: &Uncertain<$rhs>) -> Self::Output {
                Uncertain {
                    nominal: self - rhs.nominal,
                    sensitivities: rhs.sensitivities.scaled(-1.0),
                }
            }
        }
    };
}

impl_left_scalar_and_number!(f32);
impl_left_scalar_and_number!(f64);

macro_rules! impl_left_temperature_affine {
    ($prec:ident) => {
        impl_left_concrete_add_sub!(
            thaum::$prec::Temperature,
            thaum::$prec::TemperatureDifference => thaum::$prec::Temperature
        );
        impl Sub<Uncertain<thaum::$prec::Temperature>> for thaum::$prec::Temperature {
            type Output = Uncertain<thaum::$prec::TemperatureDifference>;
            #[inline]
            fn sub(self, rhs: Uncertain<thaum::$prec::Temperature>) -> Self::Output {
                Uncertain {
                    nominal: self - rhs.nominal,
                    sensitivities: rhs.sensitivities.scaled(-1.0),
                }
            }
        }
        impl Sub<&Uncertain<thaum::$prec::Temperature>> for thaum::$prec::Temperature {
            type Output = Uncertain<thaum::$prec::TemperatureDifference>;
            #[inline]
            fn sub(self, rhs: &Uncertain<thaum::$prec::Temperature>) -> Self::Output {
                Uncertain {
                    nominal: self - rhs.nominal,
                    sensitivities: rhs.sensitivities.scaled(-1.0),
                }
            }
        }
    };
}
impl_left_temperature_affine!(f32);
impl_left_temperature_affine!(f64);

// --- Compound assignment ---

impl<Q, R> AddAssign<R> for Uncertain<Q>
where
    Q: UncertainValue,
    for<'a> &'a Uncertain<Q>: Add<R, Output = Uncertain<Q>>,
{
    #[inline]
    fn add_assign(&mut self, rhs: R) {
        *self = &*self + rhs;
    }
}

impl<Q, R> SubAssign<R> for Uncertain<Q>
where
    Q: UncertainValue,
    for<'a> &'a Uncertain<Q>: Sub<R, Output = Uncertain<Q>>,
{
    #[inline]
    fn sub_assign(&mut self, rhs: R) {
        *self = &*self - rhs;
    }
}

impl<Q, R> MulAssign<R> for Uncertain<Q>
where
    Q: UncertainValue,
    for<'a> &'a Uncertain<Q>: Mul<R, Output = Uncertain<Q>>,
{
    #[inline]
    fn mul_assign(&mut self, rhs: R) {
        *self = &*self * rhs;
    }
}

impl<Q, R> DivAssign<R> for Uncertain<Q>
where
    Q: UncertainValue,
    for<'a> &'a Uncertain<Q>: Div<R, Output = Uncertain<Q>>,
{
    #[inline]
    fn div_assign(&mut self, rhs: R) {
        *self = &*self / rhs;
    }
}

// --- Unary reciprocal & square root preserving nominal quantity kinds ---

// Dividing a quantity by its own kind identifies the right dimensionless
// numerator for both number wrappers and primitive scalars.
impl<Q> UncertainRecip for Q
where
    Q: UncertainValue + Div<Q>,
    <Q as Div<Q>>::Output: One + Div<Q>,
    <<Q as Div<Q>>::Output as Div<Q>>::Output: UncertainValue<Scalar = Q::Scalar>,
{
    type Output = <<Q as Div<Q>>::Output as Div<Q>>::Output;

    #[inline]
    fn recip_nominal(self) -> <Self as UncertainRecip>::Output {
        <Q as Div<Q>>::Output::one() / self
    }
}

impl<Q> UncertainSqrt for Q
where
    Q: UncertainValue,
    Q: SqrtNominal,
{
    type Output = <Q as SqrtNominal>::Root;

    #[inline]
    fn sqrt_nominal(self) -> Self::Output {
        <Q as SqrtNominal>::sqrt_val(self)
    }
}

#[doc(hidden)]
pub trait SqrtNominal: UncertainValue {
    type Root: UncertainValue<Scalar = Self::Scalar>;
    fn sqrt_val(self) -> Self::Root;
}

impl SqrtNominal for f32 {
    type Root = f32;
    #[inline]
    fn sqrt_val(self) -> f32 {
        self.sqrt()
    }
}

impl SqrtNominal for f64 {
    type Root = f64;
    #[inline]
    fn sqrt_val(self) -> f64 {
        self.sqrt()
    }
}

impl SqrtNominal for Number<f32> {
    type Root = Number<f32>;
    #[inline]
    fn sqrt_val(self) -> Number<f32> {
        self.sqrt()
    }
}

impl SqrtNominal for Number<f64> {
    type Root = Number<f64>;
    #[inline]
    fn sqrt_val(self) -> Number<f64> {
        self.sqrt()
    }
}

macro_rules! impl_quantity_sqrt {
    ($prec:ident) => {
        impl SqrtNominal for thaum::$prec::Area {
            type Root = thaum::$prec::Length;
            #[inline]
            fn sqrt_val(self) -> Self::Root {
                self.sqrt()
            }
        }
        impl SqrtNominal for thaum::$prec::TimeSquared {
            type Root = thaum::$prec::Time;
            #[inline]
            fn sqrt_val(self) -> Self::Root {
                self.sqrt()
            }
        }
        impl SqrtNominal for thaum::$prec::VelocitySquared {
            type Root = thaum::$prec::Velocity;
            #[inline]
            fn sqrt_val(self) -> Self::Root {
                self.sqrt()
            }
        }
        impl SqrtNominal for thaum::$prec::SolidAngle {
            type Root = thaum::$prec::Angle;
            #[inline]
            fn sqrt_val(self) -> Self::Root {
                self.sqrt()
            }
        }
        impl SqrtNominal for thaum::$prec::InverseTimeSquared {
            type Root = thaum::$prec::InverseTime;
            #[inline]
            fn sqrt_val(self) -> Self::Root {
                self.sqrt()
            }
        }
        impl SqrtNominal for thaum::$prec::TemperatureSquared {
            type Root = thaum::$prec::TemperatureDifference;
            #[inline]
            fn sqrt_val(self) -> Self::Root {
                self.sqrt()
            }
        }
        impl SqrtNominal for thaum::$prec::TemperatureFourthPower {
            type Root = thaum::$prec::TemperatureSquared;
            #[inline]
            fn sqrt_val(self) -> Self::Root {
                self.sqrt()
            }
        }
        impl SqrtNominal for thaum::$prec::Ratio {
            type Root = thaum::$prec::Ratio;
            #[inline]
            fn sqrt_val(self) -> Self::Root {
                use thaum::Coordinate;
                Self::from_si(self.into_si().sqrt())
            }
        }
    };
}
impl_quantity_sqrt!(f32);
impl_quantity_sqrt!(f64);

impl<Q: UncertainRecip> Uncertain<Q> {
    /// Reciprocal `1 / self`, preserving registered inverse quantity kinds
    /// (for example `Uncertain<Resistance>` -> `Uncertain<ElectricalConductance>`).
    #[inline]
    pub fn recip(&self) -> Uncertain<Q::Output> {
        let (_, sensitivities) = quotient_rule(1.0, &Sensitivities::empty(), self);
        Uncertain {
            nominal: self.nominal.recip_nominal(),
            sensitivities,
        }
    }
}

impl<Q: UncertainSqrt> Uncertain<Q> {
    /// Square root `sqrt(self)`, preserving registered root quantity kinds
    /// (for example `Uncertain<Area>` -> `Uncertain<Length>`).
    #[inline]
    pub fn sqrt(&self) -> Uncertain<Q::Output> {
        let nominal = self.nominal.sqrt_nominal();
        let root_si = nominal.nominal_si_f64();
        let deriv = 1.0 / (2.0 * root_si);
        Uncertain {
            nominal,
            sensitivities: self.sensitivities.scaled(deriv),
        }
    }
}

// --- Dimensionless elementary functions (`exp`, `ln`, `sin`, `cos`, `sin_cos`, `atan2`, `powi`) ---

macro_rules! impl_dimensionless_functions {
    ($ty:ty, $scalar:ident, $to_s:expr, $from_s:expr) => {
        impl Uncertain<$ty> {
            /// Exponential `exp(self)` for a dimensionless uncertain value.
            #[inline]
            pub fn exp(&self) -> Self {
                let x_s: $scalar = ($to_s)(self.nominal);
                let y_s = x_s.exp();
                let deriv = (x_s as f64).exp();
                Self {
                    nominal: ($from_s)(y_s),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// Natural logarithm `ln(self)` for a dimensionless uncertain value.
            #[inline]
            pub fn ln(&self) -> Self {
                let x_s: $scalar = ($to_s)(self.nominal);
                let y_s = x_s.ln();
                let deriv = if x_s > (0.0 as $scalar) {
                    1.0 / (x_s as f64)
                } else {
                    f64::NAN
                };
                Self {
                    nominal: ($from_s)(y_s),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// Sine `sin(self)` for a dimensionless radian-valued uncertain quantity.
            #[inline]
            pub fn sin(&self) -> Self {
                let x_s: $scalar = ($to_s)(self.nominal);
                let (s, _) = x_s.sin_cos();
                let deriv = (x_s as f64).cos();
                Self {
                    nominal: ($from_s)(s),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// Cosine `cos(self)` for a dimensionless radian-valued uncertain quantity.
            #[inline]
            pub fn cos(&self) -> Self {
                let x_s: $scalar = ($to_s)(self.nominal);
                let (_, c) = x_s.sin_cos();
                let deriv = -(x_s as f64).sin();
                Self {
                    nominal: ($from_s)(c),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// Simultaneous `(sin(self), cos(self))` preserving exact source correlation
            /// between the sine and cosine outputs (`sin^2 + cos^2` has zero uncertainty!).
            #[inline]
            pub fn sin_cos(&self) -> (Self, Self) {
                let x_s: $scalar = ($to_s)(self.nominal);
                let (s, c) = x_s.sin_cos();
                let (s64, c64) = (x_s as f64).sin_cos();
                (
                    Self {
                        nominal: ($from_s)(s),
                        sensitivities: self.sensitivities.scaled(c64),
                    },
                    Self {
                        nominal: ($from_s)(c),
                        sensitivities: self.sensitivities.scaled(-s64),
                    },
                )
            }

            /// Four-quadrant arctangent `atan2(self, x)` using `hypot`-scaled derivatives
            /// `(x/r)/r * dy - (y/r)/r * dx` to prevent intermediate overflow or underflow.
            #[inline]
            pub fn atan2(&self, x: impl Borrow<Self>) -> Self {
                let x_ref = x.borrow();
                let y_s: $scalar = ($to_s)(self.nominal);
                let x_s: $scalar = ($to_s)(x_ref.nominal);
                let y64 = y_s as f64;
                let x64 = x_s as f64;
                let r = x64.hypot(y64);
                let dy_coeff = (x64 / r) / r;
                let dx_coeff = -((y64 / r) / r);
                Self {
                    nominal: ($from_s)(y_s.atan2(x_s)),
                    sensitivities: self.sensitivities.linear_combination(
                        dy_coeff,
                        &x_ref.sensitivities,
                        dx_coeff,
                    ),
                }
            }

            /// Integer power `self^exponent`. Exponent `0` produces an exact `1` with
            /// zero propagated uncertainty.
            #[inline]
            pub fn powi(&self, exponent: i32) -> Self {
                if exponent == 0 {
                    return Self::exact(($from_s)(1.0 as $scalar));
                }
                if exponent == 1 {
                    return self.clone();
                }
                let x_s: $scalar = ($to_s)(self.nominal);
                let x64 = x_s as f64;
                let slope = match exponent.checked_sub(1) {
                    Some(power) => x64.powi(power),
                    None => x64.powi(exponent) / x64,
                };
                let deriv = f64::from(exponent) * slope;
                Self {
                    nominal: ($from_s)(x_s.powi(exponent)),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// Tangent `tan(self)` for a dimensionless radian-valued uncertain value.
            #[inline]
            pub fn tan(&self) -> Self {
                let x_s: $scalar = ($to_s)(self.nominal);
                let inv_c = 1.0 / (x_s as f64).cos();
                let deriv = inv_c * inv_c;
                Self {
                    nominal: ($from_s)(x_s.tan()),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// Inverse sine `asin(self)` in radians.
            #[inline]
            pub fn asin(&self) -> Self {
                let x_s: $scalar = ($to_s)(self.nominal);
                let x64 = x_s as f64;
                let deriv = 1.0 / ((1.0 - x64) * (1.0 + x64)).sqrt();
                Self {
                    nominal: ($from_s)(x_s.asin()),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// Inverse cosine `acos(self)` in radians.
            #[inline]
            pub fn acos(&self) -> Self {
                let x_s: $scalar = ($to_s)(self.nominal);
                let x64 = x_s as f64;
                let deriv = -1.0 / ((1.0 - x64) * (1.0 + x64)).sqrt();
                Self {
                    nominal: ($from_s)(x_s.acos()),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// Inverse tangent `atan(self)` in radians.
            #[inline]
            pub fn atan(&self) -> Self {
                let x_s: $scalar = ($to_s)(self.nominal);
                let x64 = x_s as f64;
                let inv_h = 1.0 / x64.hypot(1.0);
                let deriv = inv_h * inv_h;
                Self {
                    nominal: ($from_s)(x_s.atan()),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// Typed inverse sine `asin(self)` returning an [`Uncertain<Angle>`].
            #[inline]
            pub fn asin_angle(&self) -> Uncertain<thaum::$scalar::Angle> {
                use thaum::Coordinate;
                let x_s: $scalar = ($to_s)(self.nominal);
                let x64 = x_s as f64;
                let deriv = 1.0 / ((1.0 - x64) * (1.0 + x64)).sqrt();
                Uncertain {
                    nominal: thaum::$scalar::Angle::from_si(x_s.asin()),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// Typed inverse cosine `acos(self)` returning an [`Uncertain<Angle>`].
            #[inline]
            pub fn acos_angle(&self) -> Uncertain<thaum::$scalar::Angle> {
                use thaum::Coordinate;
                let x_s: $scalar = ($to_s)(self.nominal);
                let x64 = x_s as f64;
                let deriv = -1.0 / ((1.0 - x64) * (1.0 + x64)).sqrt();
                Uncertain {
                    nominal: thaum::$scalar::Angle::from_si(x_s.acos()),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// Typed inverse tangent `atan(self)` returning an [`Uncertain<Angle>`].
            #[inline]
            pub fn atan_angle(&self) -> Uncertain<thaum::$scalar::Angle> {
                use thaum::Coordinate;
                let x_s: $scalar = ($to_s)(self.nominal);
                let x64 = x_s as f64;
                let inv_h = 1.0 / x64.hypot(1.0);
                let deriv = inv_h * inv_h;
                Uncertain {
                    nominal: thaum::$scalar::Angle::from_si(x_s.atan()),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// Hyperbolic sine `sinh(self)`.
            #[inline]
            pub fn sinh(&self) -> Self {
                let x_s: $scalar = ($to_s)(self.nominal);
                Self {
                    nominal: ($from_s)(x_s.sinh()),
                    sensitivities: self.sensitivities.scaled((x_s as f64).cosh()),
                }
            }

            /// Hyperbolic cosine `cosh(self)`.
            #[inline]
            pub fn cosh(&self) -> Self {
                let x_s: $scalar = ($to_s)(self.nominal);
                Self {
                    nominal: ($from_s)(x_s.cosh()),
                    sensitivities: self.sensitivities.scaled((x_s as f64).sinh()),
                }
            }

            /// Hyperbolic tangent `tanh(self)`.
            #[inline]
            pub fn tanh(&self) -> Self {
                let x_s: $scalar = ($to_s)(self.nominal);
                let inv_c = 1.0 / (x_s as f64).cosh();
                Self {
                    nominal: ($from_s)(x_s.tanh()),
                    sensitivities: self.sensitivities.scaled(inv_c * inv_c),
                }
            }

            /// Base-2 exponential `2^self`.
            #[inline]
            pub fn exp2(&self) -> Self {
                let x_s: $scalar = ($to_s)(self.nominal);
                let deriv = (x_s as f64).exp2() * std::f64::consts::LN_2;
                Self {
                    nominal: ($from_s)(x_s.exp2()),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// Base-10 logarithm `log10(self)`.
            #[inline]
            pub fn log10(&self) -> Self {
                let x_s: $scalar = ($to_s)(self.nominal);
                let deriv = if x_s > (0.0 as $scalar) {
                    1.0 / ((x_s as f64) * std::f64::consts::LN_10)
                } else {
                    f64::NAN
                };
                Self {
                    nominal: ($from_s)(x_s.log10()),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// Base-2 logarithm `log2(self)`.
            #[inline]
            pub fn log2(&self) -> Self {
                let x_s: $scalar = ($to_s)(self.nominal);
                let deriv = if x_s > (0.0 as $scalar) {
                    1.0 / ((x_s as f64) * std::f64::consts::LN_2)
                } else {
                    f64::NAN
                };
                Self {
                    nominal: ($from_s)(x_s.log2()),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// General real power `self^exponent`, propagating uncertainty from both
            /// base and exponent while preserving shared-source correlation.
            #[inline]
            pub fn powf(&self, exponent: impl Borrow<Self>) -> Self {
                let y_ref = exponent.borrow();
                let x_s: $scalar = ($to_s)(self.nominal);
                let y_s: $scalar = ($to_s)(y_ref.nominal);
                let x64 = x_s as f64;
                let y64 = y_s as f64;
                let val_s = x_s.powf(y_s);
                let dx = if y64 == 0.0 {
                    0.0
                } else {
                    y64 * x64.powf(y64 - 1.0)
                };
                let sensitivities = if y_ref.sensitivities.is_empty() {
                    self.sensitivities.scaled(dx)
                } else {
                    let dy = x64.powf(y64) * x64.ln();
                    self.sensitivities
                        .linear_combination(dx, &y_ref.sensitivities, dy)
                };
                Self {
                    nominal: ($from_s)(val_s),
                    sensitivities,
                }
            }
        }
    };
}

impl_dimensionless_functions!(f32, f32, |v: f32| v, |v: f32| v);
impl_dimensionless_functions!(f64, f64, |v: f64| v, |v: f64| v);
impl_dimensionless_functions!(
    Number<f32>,
    f32,
    |v: Number<f32>| v.into_inner(),
    Number::from_inner
);
impl_dimensionless_functions!(
    Number<f64>,
    f64,
    |v: Number<f64>| v.into_inner(),
    Number::from_inner
);
impl_dimensionless_functions!(
    thaum::f32::Ratio,
    f32,
    |v: thaum::f32::Ratio| thaum::Coordinate::into_si(v),
    <thaum::f32::Ratio as thaum::Coordinate>::from_si
);
impl_dimensionless_functions!(
    thaum::f64::Ratio,
    f64,
    |v: thaum::f64::Ratio| thaum::Coordinate::into_si(v),
    <thaum::f64::Ratio as thaum::Coordinate>::from_si
);

// --- Typed `Angle` trigonometry & two-coordinate `atan2_angle` ---

macro_rules! impl_angle_functions {
    ($prec:ident, $scalar:ty) => {
        impl Uncertain<thaum::$prec::Angle> {
            /// Sine of a typed uncertain angle, returning a dimensionless `Uncertain<Number>`.
            #[inline]
            pub fn sin(&self) -> Uncertain<Number<$scalar>> {
                let rad = thaum::Coordinate::into_si(self.nominal) as f64;
                Uncertain {
                    nominal: self.nominal.sin(),
                    sensitivities: self.sensitivities.scaled(rad.cos()),
                }
            }

            /// Cosine of a typed uncertain angle, returning a dimensionless `Uncertain<Number>`.
            #[inline]
            pub fn cos(&self) -> Uncertain<Number<$scalar>> {
                let rad = thaum::Coordinate::into_si(self.nominal) as f64;
                Uncertain {
                    nominal: self.nominal.cos(),
                    sensitivities: self.sensitivities.scaled(-rad.sin()),
                }
            }

            /// Tangent of a typed uncertain angle, returning a dimensionless `Uncertain<Number>`.
            #[inline]
            pub fn tan(&self) -> Uncertain<Number<$scalar>> {
                let rad_s = thaum::Coordinate::into_si(self.nominal);
                let inv_c = 1.0 / (rad_s as f64).cos();
                Uncertain {
                    nominal: Number::from_inner(rad_s.tan()),
                    sensitivities: self.sensitivities.scaled(inv_c * inv_c),
                }
            }

            /// Simultaneous `(sin, cos)` of a typed uncertain angle preserving correlation.
            #[inline]
            pub fn sin_cos(&self) -> (Uncertain<Number<$scalar>>, Uncertain<Number<$scalar>>) {
                let (s_nom, c_nom) = self.nominal.sin_cos();
                let (s64, c64) = (thaum::Coordinate::into_si(self.nominal) as f64).sin_cos();
                (
                    Uncertain {
                        nominal: s_nom,
                        sensitivities: self.sensitivities.scaled(c64),
                    },
                    Uncertain {
                        nominal: c_nom,
                        sensitivities: self.sensitivities.scaled(-s64),
                    },
                )
            }
        }
    };
}

impl_angle_functions!(f32, f32);
impl_angle_functions!(f64, f64);

impl<Q> Uncertain<Q>
where
    Q: thaum::Coordinate + UncertainValue<Scalar = <Q as thaum::Coordinate>::Scalar>,
    <Q as thaum::Coordinate>::Scalar: thaum::AngleScalar,
{
    /// Typed four-quadrant angle `atan2(self, x)` from two uncertain coordinates of the
    /// same linear quantity kind (such as `(y: Uncertain<Length>, x: Uncertain<Length>)`).
    #[inline]
    pub fn atan2_angle(
        &self,
        x: impl Borrow<Self>,
    ) -> Uncertain<<<Q as thaum::Coordinate>::Scalar as thaum::AngleScalar>::Angle> {
        use thaum::{Coordinate, RealScalar};
        let x_ref = x.borrow();
        let y_s = self.nominal.into_si();
        let x_s = x_ref.nominal.into_si();
        let y64 = y_s.to_f64();
        let x64 = x_s.to_f64();
        let r = x64.hypot(y64);
        let dy_coeff = (x64 / r) / r;
        let dx_coeff = -((y64 / r) / r);
        Uncertain {
            nominal: <<Q as Coordinate>::Scalar as thaum::AngleScalar>::Angle::from_si(
                y_s.atan2(x_s),
            ),
            sensitivities: self.sensitivities.linear_combination(
                dy_coeff,
                &x_ref.sensitivities,
                dx_coeff,
            ),
        }
    }

    /// Euclidean hypotenuse `sqrt(self^2 + other^2)` for two uncertain coordinates of
    /// the same linear quantity kind, avoiding intermediate overflow/underflow.
    #[inline]
    pub fn hypot(&self, other: impl Borrow<Self>) -> Self {
        use thaum::RealScalar;
        let other_ref = other.borrow();
        let x_s = self.nominal.into_si();
        let y_s = other_ref.nominal.into_si();
        let x64 = x_s.to_f64();
        let y64 = y_s.to_f64();
        let r64 = x64.hypot(y64);
        let dx = x64 / r64;
        let dy = y64 / r64;
        Uncertain {
            nominal: Q::from_si(x_s.hypot(y_s)),
            sensitivities: self
                .sensitivities
                .linear_combination(dx, &other_ref.sensitivities, dy),
        }
    }

    /// Absolute value `|self|` for a linear uncertain coordinate.
    /// Non-differentiable at exact zero (propagates `NaN` sensitivities if uncertain at `0`).
    #[inline]
    pub fn abs(&self) -> Self {
        use thaum::{Magnitude, RealScalar};
        let x_s = self.nominal.into_si();
        let x64 = x_s.to_f64();
        let sensitivities = if self.sensitivities.is_empty() {
            Sensitivities::empty()
        } else if x64 > 0.0 {
            self.sensitivities.clone()
        } else if x64 < 0.0 {
            self.sensitivities.scaled(-1.0)
        } else {
            self.sensitivities.scaled(f64::NAN)
        };
        Uncertain {
            nominal: Q::from_si(x_s.abs()),
            sensitivities,
        }
    }
}

impl<Q: UncertainValue> From<Q> for Uncertain<Q> {
    #[inline]
    fn from(value: Q) -> Self {
        Self::exact(value)
    }
}

// --- Sum support for iterators of linear uncertain quantities ---

impl<Q> std::iter::Sum for Uncertain<Q>
where
    Q: UncertainValue + Zero + Add<Output = Q>,
{
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        let mut nominal = Q::zero();
        let mut pairs = Vec::new();
        for item in iter {
            nominal = nominal + item.nominal;
            pairs.extend_from_slice(item.sensitivities.as_slice());
        }
        Self {
            nominal,
            sensitivities: Sensitivities::from_unsorted_pairs(pairs),
        }
    }
}

impl<'a, Q> std::iter::Sum<&'a Uncertain<Q>> for Uncertain<Q>
where
    Q: UncertainValue + Zero + Add<Output = Q> + 'a,
{
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        let mut nominal = Q::zero();
        let mut pairs = Vec::new();
        for item in iter {
            nominal = nominal + item.nominal;
            pairs.extend_from_slice(item.sensitivities.as_slice());
        }
        Self {
            nominal,
            sensitivities: Sensitivities::from_unsorted_pairs(pairs),
        }
    }
}
