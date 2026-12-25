use super::{Enclosure, EnclosureError, EnclosureValue};
/// Registered square roots retain their physical output kind.
pub trait EnclosureRoot: EnclosureValue {
    /// Physical quantity kind produced by taking the square root of `Self`.
    type Root: EnclosureValue<Scalar = Self::Scalar>;
}
impl<Q: EnclosureRoot> Enclosure<Q> {
    /// Strict-domain square root; empty propagates before checking the domain.
    /// Intersect explicitly to clip.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `self` is nonempty and extends below zero.
    pub fn sqrt(self) -> Result<Enclosure<Q::Root>, EnclosureError> {
        Ok(Enclosure::wrap(self.inner.sqrt()?))
    }
}
impl EnclosureRoot for f32 {
    type Root = Self;
}
impl EnclosureRoot for f64 {
    type Root = Self;
}
impl EnclosureRoot for thaum::Number<f32> {
    type Root = Self;
}
impl EnclosureRoot for thaum::Number<f64> {
    type Root = Self;
}

macro_rules! angles {
    ($f:ident) => {
        impl Enclosure<thaum::$f::Angle> {
            /// Sine of a typed angle enclosure.
            pub fn sin(self) -> Enclosure<thaum::Number<$f>> {
                Enclosure::wrap(self.inner.sin())
            }
            /// Cosine of a typed angle enclosure.
            pub fn cos(self) -> Enclosure<thaum::Number<$f>> {
                Enclosure::wrap(self.inner.cos())
            }
            /// Tangent of a typed angle enclosure.
            ///
            /// # Errors
            ///
            /// Returns [`EnclosureError::OutsideDomain`] if `self` is nonempty and contains a
            /// pole `π/2 + kπ` or is unbounded.
            pub fn tan(self) -> Result<Enclosure<thaum::Number<$f>>, EnclosureError> {
                Ok(Enclosure::wrap(self.inner.tan()?))
            }
        }
    };
}
angles!(f32);
angles!(f64);

macro_rules! dimensionless_functions {
    ($ty:ty, $f:ident) => {
        impl Enclosure<$ty> {
            /// Natural exponential `e^x`.
            pub fn exp(self) -> Self {
                Self::wrap(self.inner.exp())
            }
            /// Natural logarithm `ln(x)`.
            ///
            /// # Errors
            ///
            /// Returns [`EnclosureError::OutsideDomain`] if `self` is nonempty and contains
            /// any value `<= 0`.
            pub fn ln(self) -> Result<Self, EnclosureError> {
                Ok(Self::wrap(self.inner.ln()?))
            }
            /// Sine of a dimensionless radian-valued enclosure.
            pub fn sin(self) -> Self {
                Self::wrap(self.inner.sin())
            }
            /// Cosine of a dimensionless radian-valued enclosure.
            pub fn cos(self) -> Self {
                Self::wrap(self.inner.cos())
            }
            /// Tangent of a dimensionless radian-valued enclosure.
            ///
            /// # Errors
            ///
            /// Returns [`EnclosureError::OutsideDomain`] if `self` is nonempty and contains a
            /// pole `π/2 + kπ` or is unbounded.
            pub fn tan(self) -> Result<Self, EnclosureError> {
                Ok(Self::wrap(self.inner.tan()?))
            }
            /// Principal inverse tangent `atan(x)` in radians as the same dimensionless type.
            pub fn atan(self) -> Self {
                Self::wrap(self.inner.atan())
            }
            /// Principal inverse tangent `atan(x)` as a typed [`Angle`](thaum::f64::Angle).
            pub fn atan_angle(self) -> Enclosure<thaum::$f::Angle> {
                Enclosure::wrap(self.inner.atan())
            }
            /// Integer power `self^exp`.
            ///
            /// # Errors
            ///
            /// Returns [`EnclosureError::DivisionByZero`] for negative `exp` when `self` is
            /// nonempty and contains zero.
            pub fn powi(self, exp: i32) -> Result<Self, EnclosureError> {
                Ok(Self::wrap(self.inner.powi(exp)?))
            }
        }
    };
}

dimensionless_functions!(f32, f32);
dimensionless_functions!(f64, f64);
dimensionless_functions!(thaum::Number<f32>, f32);
dimensionless_functions!(thaum::Number<f64>, f64);
dimensionless_functions!(thaum::f32::Ratio, f32);
dimensionless_functions!(thaum::f64::Ratio, f64);
