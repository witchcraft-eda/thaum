use crate::{RotationError, quaternion};
use core::ops::Mul;
use thaum::{AngleScalar, Coordinate, Elementary, Float, Magnitude, RealScalar, Vector};

/// A right-handed active rotation of column vectors, stored as a unit quaternion.
/// `(a * b) * v` applies b first, then a. Quaternion order is [w, x, y, z].
/// Construction normalizes, and composition renormalizes to control drift.
/// q and -q describe the same rotation; use angle_to rather than component equality.
/// Rotations are not additive QuantitySpace coordinates.
///
/// ```
/// use thaum_geometry::f64::*;
/// let r = Rotation3::from_axis_angle(Vector3::new(0.0, 0.0, 1.0), 90.0 * degree)?;
/// let v = r * ([1.0, 0.0, 0.0] * meter);
/// assert!((v - [0.0, 1.0, 0.0] * meter).norm() < 1e-14 * meter);
/// # Ok::<(), thaum_geometry::RotationError>(())
/// ```
///
/// ```compile_fail
/// use thaum_geometry::f64::*;
/// let invalid = Rotation3::identity() + Rotation3::identity();
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Rotation3<F: AngleScalar> {
    quaternion: [F; 4],
}

impl<F: AngleScalar> Rotation3<F> {
    /// Identity (zero-angle) rotation.
    pub fn identity() -> Self {
        Self {
            quaternion: [
                F::from_f64(1.0),
                F::from_f64(0.0),
                F::from_f64(0.0),
                F::from_f64(0.0),
            ],
        }
    }

    /// Construct a rotation by normalizing a `[w, x, y, z]` quaternion.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if any component is non-finite, or
    /// [`RotationError::ZeroQuaternion`] if the quaternion has zero norm.
    pub fn from_quaternion(quaternion: [F; 4]) -> Result<Self, RotationError> {
        Self::from_f64(quaternion.map(RealScalar::to_f64))
    }

    fn from_f64(q: [f64; 4]) -> Result<Self, RotationError> {
        let q = quaternion::normalize(q, RotationError::ZeroQuaternion)?;

        Ok(Self {
            quaternion: q.map(F::from_f64),
        })
    }

    #[cfg(feature = "autodiff")]
    pub(crate) fn from_quaternion_raw(quaternion: [F; 4]) -> Self {
        Self { quaternion }
    }

    fn normalized_quaternion(self) -> [f64; 4] {
        let q = self.quaternion.map(RealScalar::to_f64);
        let norm = q
            .iter()
            .fold(0.0_f64, |sum, value| Float::hypot(sum, *value));
        q.map(|value| value / norm)
    }

    /// Unit quaternion components in `[w, x, y, z]` order.
    pub fn quaternion(self) -> [F; 4] {
        self.quaternion
    }

    /// Right-handed active turn about the x axis.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `angle` is not finite.
    pub fn from_rotation_x(angle: F::Angle) -> Result<Self, RotationError> {
        Self::from_coordinate_axis([1.0, 0.0, 0.0], angle)
    }

    /// Right-handed active turn about the y axis.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `angle` is not finite.
    pub fn from_rotation_y(angle: F::Angle) -> Result<Self, RotationError> {
        Self::from_coordinate_axis([0.0, 1.0, 0.0], angle)
    }

    /// Right-handed active turn about the z axis.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `angle` is not finite.
    pub fn from_rotation_z(angle: F::Angle) -> Result<Self, RotationError> {
        Self::from_coordinate_axis([0.0, 0.0, 1.0], angle)
    }

    fn from_coordinate_axis(axis: [f64; 3], angle: F::Angle) -> Result<Self, RotationError> {
        Self::from_f64(quaternion::from_axis_angle(axis, angle.into_si().to_f64())?)
    }

    /// The axis may have any nonzero magnitude. It is normalized on construction.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `axis` or `angle` is non-finite, or
    /// [`RotationError::ZeroAxis`] if `axis` has zero magnitude.
    pub fn from_axis_angle(axis: Vector<F, 3>, angle: F::Angle) -> Result<Self, RotationError> {
        Self::from_f64(quaternion::from_axis_angle(
            axis.into_array().map(RealScalar::to_f64),
            angle.into_si().to_f64(),
        )?)
    }

    /// Rotation vector: direction is the axis, magnitude is the angle in radians.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if any component of `axis` is non-finite.
    pub fn from_scaled_axis(axis: Vector<F::Angle, 3>) -> Result<Self, RotationError> {
        Self::from_f64(quaternion::from_scaled_axis(
            axis.into_array().map(|v| v.into_si().to_f64()),
        )?)
    }

    /// Shortest rotation vector, with angle in [0, pi]. The axis sign at pi
    /// is not unique; equivalent quaternion signs produce the same rotation.
    pub fn scaled_axis(self) -> Vector<F::Angle, 3> {
        Vector::from_array(
            quaternion::scaled_axis(self.normalized_quaternion())
                .map(|v| F::Angle::from_si(F::from_f64(v))),
        )
    }

    /// Compose in reading order: apply `self`, then `next` (`next * self`).
    #[inline]
    pub fn then(self, next: Self) -> Self {
        next * self
    }

    /// Construct from a proper `3 × 3` orthonormal rotation matrix (`Rᵀ R ≈ I`, `det(R) > 0`)
    /// using Shepperd's numerically stable trace/diagonal selection.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if any entry of `mat` is non-finite, or
    /// [`RotationError::ZeroAxis`] if `mat` is not orthonormal with determinant `+1`.
    pub fn from_matrix(mat: thaum::Matrix<F, 3, 3>) -> Result<Self, RotationError> {
        let m = mat.into_array().map(|row| row.map(RealScalar::to_f64));
        if m.iter().flatten().any(|v| !v.is_finite()) {
            return Err(RotationError::NonFinite);
        }
        // Verify orthogonality (Rᵀ R ≈ I) and properness (det(R) > 0).
        let tol = if core::mem::size_of::<F>() == 4 {
            1e-4_f64
        } else {
            1e-7_f64
        };
        for i in 0..3 {
            for j in 0..3 {
                let dot = m[0][i] * m[0][j] + m[1][i] * m[1][j] + m[2][i] * m[2][j];
                let expected = if i == j { 1.0 } else { 0.0 };
                if Magnitude::abs(dot - expected) > tol {
                    return Err(RotationError::ZeroAxis);
                }
            }
        }
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        if det <= 0.0 || Magnitude::abs(det - 1.0) > tol {
            return Err(RotationError::ZeroAxis);
        }

        let trace = m[0][0] + m[1][1] + m[2][2];
        let q = if trace > 0.0 {
            let s = Elementary::sqrt(trace + 1.0) * 2.0;
            [
                0.25 * s,
                (m[2][1] - m[1][2]) / s,
                (m[0][2] - m[2][0]) / s,
                (m[1][0] - m[0][1]) / s,
            ]
        } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
            let s = Elementary::sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0;
            [
                (m[2][1] - m[1][2]) / s,
                0.25 * s,
                (m[0][1] + m[1][0]) / s,
                (m[0][2] + m[2][0]) / s,
            ]
        } else if m[1][1] > m[2][2] {
            let s = Elementary::sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0;
            [
                (m[0][2] - m[2][0]) / s,
                (m[0][1] + m[1][0]) / s,
                0.25 * s,
                (m[1][2] + m[2][1]) / s,
            ]
        } else {
            let s = Elementary::sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0;
            [
                (m[1][0] - m[0][1]) / s,
                (m[0][2] + m[2][0]) / s,
                (m[1][2] + m[2][1]) / s,
                0.25 * s,
            ]
        };
        Self::from_f64(q)
    }

    /// Shortest-arc rotation mapping direction `from` onto direction `to`.
    /// Accepts any typed or dimensionless 3D vector; rejects zero or non-finite inputs.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if either vector contains non-finite components,
    /// or [`RotationError::ZeroAxis`] if either vector has zero magnitude.
    pub fn rotation_between<V: Coordinate<Scalar = F>>(
        from: Vector<V, 3>,
        to: Vector<V, 3>,
    ) -> Result<Self, RotationError> {
        let u = quaternion::normalize(
            from.into_array().map(|c| c.into_si().to_f64()),
            RotationError::ZeroAxis,
        )?;
        let v = quaternion::normalize(
            to.into_array().map(|c| c.into_si().to_f64()),
            RotationError::ZeroAxis,
        )?;
        let dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        let cross = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        if dot < -1.0 + 1e-12 {
            // Antiparallel vectors: choose an orthogonal axis deterministically.
            let ortho = if Magnitude::abs(u[0]) < 0.9 {
                [0.0, -u[2], u[1]]
            } else {
                [-u[2], 0.0, u[0]]
            };
            let axis = quaternion::normalize(ortho, RotationError::ZeroAxis)?;
            return Self::from_f64([0.0, axis[0], axis[1], axis[2]]);
        }
        Self::from_f64([1.0 + dot, cross[0], cross[1], cross[2]])
    }

    /// Dimensionless matrix acting on column vectors, suitable for adapters.
    pub fn to_matrix(self) -> thaum::Matrix<F, 3, 3> {
        let [w, x, y, z] = self.normalized_quaternion();
        thaum::Matrix::from_array(
            [
                [
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y - z * w),
                    2.0 * (x * z + y * w),
                ],
                [
                    2.0 * (x * y + z * w),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z - x * w),
                ],
                [
                    2.0 * (x * z - y * w),
                    2.0 * (y * z + x * w),
                    1.0 - 2.0 * (x * x + y * y),
                ],
            ]
            .map(|row| row.map(F::from_f64)),
        )
    }

    /// Inverse (conjugate) rotation.
    pub fn inverse(self) -> Self {
        Self {
            quaternion: quaternion::conjugate(self.quaternion),
        }
    }

    /// Shortest angular separation, in [0, pi].
    pub fn angle_to(self, other: Self) -> F::Angle {
        let [w, x, y, z] = (self.inverse() * other).quaternion.map(RealScalar::to_f64);
        let imag = Float::hypot(Float::hypot(x, y), z);
        F::Angle::from_si(F::from_f64(2.0 * Float::atan2(imag, Magnitude::abs(w))))
    }

    /// Shortest-path spherical interpolation. q and -q interpolate identically.
    /// For an exact half-turn the two paths tie. Choose the arc between the
    /// representatives whose first nonzero quaternion components are positive.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::InvalidFraction`] if `fraction` is outside `[0, 1]` or NaN,
    /// or [`RotationError::NonFinite`] if normalization produces non-finite components.
    pub fn slerp(self, other: Self, fraction: F) -> Result<Self, RotationError> {
        let t = fraction.to_f64();

        if !(0.0..=1.0).contains(&t) {
            return Err(RotationError::InvalidFraction);
        }

        // Normalize again in working precision, particularly for f32 storage.
        let a = self.normalized_quaternion();
        let mut b = other.normalized_quaternion();
        let dot: f64 = a.iter().zip(b).map(|(a, b)| a * b).sum();

        // Lexicographic comparison ignores signed zeros. At a tie, aligning the
        // signs of both representatives also makes the reverse arc retraceable.
        if dot < 0.0 || (dot == 0.0 && (a < [0.0; 4]) != (b < [0.0; 4])) {
            b = b.map(|v| -v);
        }

        // Kahan's half-angle formula avoids acos cancellation near dot = 1.
        let diff = core::array::from_fn::<f64, 4, _>(|i| b[i] - a[i]);
        let sum = core::array::from_fn::<f64, 4, _>(|i| b[i] + a[i]);
        let d_norm = diff.iter().fold(0.0_f64, |acc, v| Float::hypot(acc, *v));
        let s_norm = sum.iter().fold(0.0_f64, |acc, v| Float::hypot(acc, *v));
        let theta = 2.0 * Float::atan2(d_norm, s_norm);

        let (left, right) = if theta < 1e-8 {
            (1.0 - t, t)
        } else {
            let sin_t = Elementary::sin(theta);
            (
                Elementary::sin((1.0 - t) * theta) / sin_t,
                Elementary::sin(t * theta) / sin_t,
            )
        };
        Self::from_f64(core::array::from_fn(|i| a[i] * left + b[i] * right))
    }
}

impl<F: AngleScalar> thaum::ToleranceValue<F::Angle> for Rotation3<F> {
    fn tolerance_error(self, expected: Self, absolute: F::Angle, relative: F) -> f64 {
        let sep = self.angle_to(expected);
        sep.tolerance_error(F::Angle::from_si(F::from_f64(0.0)), absolute, relative)
    }
}

impl<F: AngleScalar> Mul for Rotation3<F> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        // Normalized ordinary representations keep their product finite.
        Self::from_f64(
            quaternion::compose(
                self.quaternion.map(RealScalar::to_f64),
                rhs.quaternion.map(RealScalar::to_f64),
            )
            .expect("unit quaternion product"),
        )
        .expect("representable unit quaternion")
    }
}

impl<F: AngleScalar, Q: Coordinate<Scalar = F>> Mul<Vector<Q, 3>> for Rotation3<F> {
    type Output = Vector<Q, 3>;

    fn mul(self, rhs: Vector<Q, 3>) -> Self::Output {
        let q = self.normalized_quaternion();
        let v = rhs.into_array().map(|v| v.into_si().to_f64());
        Vector::from_array(quaternion::rotate(q, v).map(|v| Q::from_si(F::from_f64(v))))
    }
}

macro_rules! rotation_integration {
    ($scalar:ty) => {
        impl crate::Rotation3<$scalar> {
            /// Integrate body-frame angular velocity over a constant-rate step.
            ///
            /// # Errors
            ///
            /// Returns [`crate::RotationError::NonFinite`] if `omega * dt` contains
            /// non-finite components.
            pub fn integrate_body(
                self,
                omega: thaum::Vector<AngularVelocity, 3>,
                dt: Time,
            ) -> Result<Self, crate::RotationError> {
                Ok(self * Self::from_scaled_axis(omega * dt)?)
            }

            /// Integrate world-frame angular velocity over a constant-rate step.
            ///
            /// # Errors
            ///
            /// Returns [`crate::RotationError::NonFinite`] if `omega * dt` contains
            /// non-finite components.
            pub fn integrate_world(
                self,
                omega: thaum::Vector<AngularVelocity, 3>,
                dt: Time,
            ) -> Result<Self, crate::RotationError> {
                Ok(Self::from_scaled_axis(omega * dt)? * self)
            }
        }
    };
}

pub(crate) use rotation_integration;

#[cfg(feature = "serde")]
mod serde_impl {
    use super::*;

    impl<F: AngleScalar + serde::Serialize> serde::Serialize for Rotation3<F> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serde::Serialize::serialize(&self.quaternion(), serializer)
        }
    }

    impl<'de, F: AngleScalar + serde::Deserialize<'de>> serde::Deserialize<'de> for Rotation3<F> {
        fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            let q = <[F; 4] as serde::Deserialize>::deserialize(deserializer)?;
            Self::from_quaternion(q).map_err(serde::de::Error::custom)
        }
    }
}
