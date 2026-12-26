//! Full `SE(3)` Lie-group exponential/logarithm maps, adjoint representations,
//! 4th-order Baker–Campbell–Hausdorff expansions on `so(3)` and `se(3)`, unit
//! dual quaternions with ScLERP, geodesics, and cumulative cubic B-splines.
//!
//! All core Lie-group operations, dual quaternions, and geodesics are pure
//! `#![no_std]` with zero heap allocation. Cumulative cubic B-splines
//! ([`So3CubicSpline`] and [`Se3CubicSpline`]) require `feature = "alloc"`.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use thaum::f64::{Angle, AngularVelocity, Length, Time};
use thaum::{
    Coordinate, Elementary, Float, Magnitude, Number, RotationError, Unframed, Vector, Zero, family,
};

use crate::{FrameRotation, Point3, RigidTransform3, SpatialVelocity, quaternion};

// ---------------------------------------------------------------------------
// Internal numeric helpers (pure `#![no_std]`, zero alloc)
// ---------------------------------------------------------------------------

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vec3_norm(v: [f64; 3]) -> f64 {
    Float::hypot(Float::hypot(v[0], v[1]), v[2])
}

#[inline]
fn dot4(a: [f64; 4], b: [f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

#[inline]
fn all_finite<const N: usize>(values: [f64; N]) -> bool {
    values.iter().all(|v| v.is_finite())
}

/// Apply the `SO(3)` left Jacobian `V(φ) = I + c1 [φ]_× + c2 [φ]_×²` to `rho`.
///
/// Uses an 8th-order-accurate Taylor expansion below `θ = 0.05` rad and
/// cancellation-free `2 sin²(θ/2) / θ²` above, achieving full `f64` precision
/// across all rotation angles.
fn left_jacobian_mul(phi: [f64; 3], rho: [f64; 3]) -> [f64; 3] {
    let theta = vec3_norm(phi);
    let t2 = theta * theta;

    let (c1, c2) = if theta < 0.05 {
        let c1 = 0.5 - t2 * (1.0 / 24.0 - t2 * (1.0 / 720.0 - t2 / 40_320.0));
        let c2 = 1.0 / 6.0 - t2 * (1.0 / 120.0 - t2 * (1.0 / 5_040.0 - t2 / 362_880.0));
        (c1, c2)
    } else {
        let half_sin = Elementary::sin(0.5 * theta);
        let c1 = (2.0 * half_sin * half_sin) / t2;
        let c2 = (theta - Elementary::sin(theta)) / (t2 * theta);
        (c1, c2)
    };

    let first = cross3(phi, rho);
    let second = cross3(phi, first);

    core::array::from_fn(|i| rho[i] + c1 * first[i] + c2 * second[i])
}

/// Apply the inverse `SO(3)` left Jacobian `V⁻¹(φ) = I - ½ [φ]_× + b [φ]_×²` to `t`.
///
/// Uses `(half * cos(half)) / sin(half)` above `θ = 0.05` rad so there is no
/// tangent pole at `θ = π`, and an 8th-order Taylor expansion below `θ = 0.05` rad.
fn left_jacobian_inverse_mul(phi: [f64; 3], t: [f64; 3]) -> [f64; 3] {
    let theta = vec3_norm(phi);
    let t2 = theta * theta;

    let b = if theta < 0.05 {
        1.0 / 12.0 + t2 * (1.0 / 720.0 + t2 * (1.0 / 30_240.0 + t2 / 1_209_600.0))
    } else {
        let half = 0.5 * theta;
        let (s, c) = Elementary::sin_cos(half);
        (1.0 - (half * c) / s) / t2
    };

    let first = cross3(phi, t);
    let second = cross3(phi, first);

    core::array::from_fn(|i| t[i] - 0.5 * first[i] + b * second[i])
}

/// Normalize a dual quaternion `(real, dual)` to unit real norm (`‖q_r‖ = 1`)
/// and exact orthogonality (`q_r · q_d = 0`).
fn normalize_dual_quaternion(
    real: [f64; 4],
    dual: [f64; 4],
) -> Result<([f64; 4], [f64; 4]), RotationError> {
    if !all_finite(real) || !all_finite(dual) {
        return Err(RotationError::NonFinite);
    }

    let mut scale = 0.0_f64;
    for value in real {
        scale = scale.max(Magnitude::abs(value));
    }

    if scale == 0.0 {
        return Err(RotationError::ZeroQuaternion);
    }

    let scaled = real.map(|v| v / scale);
    let norm_scaled = scaled.iter().fold(0.0_f64, |acc, v| Float::hypot(acc, *v));
    let inv_norm = 1.0 / (norm_scaled * scale);

    if !inv_norm.is_finite() {
        return Err(RotationError::NonFinite);
    }

    let q_r = scaled.map(|v| v / norm_scaled);
    let q_d_scaled = dual.map(|v| v * inv_norm);
    let proj = dot4(q_r, q_d_scaled);
    let q_d = core::array::from_fn(|i| q_d_scaled[i] - proj * q_r[i]);

    if !all_finite(q_r) || !all_finite(q_d) {
        return Err(RotationError::NonFinite);
    }

    Ok((q_r, q_d))
}

#[inline]
fn se3_bracket_raw(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3])) -> ([f64; 3], [f64; 3]) {
    let (rho_a, phi_a) = a;
    let (rho_b, phi_b) = b;
    let c1 = cross3(phi_a, rho_b);
    let c2 = cross3(phi_b, rho_a);
    let lin = [c1[0] - c2[0], c1[1] - c2[1], c1[2] - c2[2]];
    let ang = cross3(phi_a, phi_b);

    (lin, ang)
}

#[cfg(feature = "alloc")]
#[inline]
fn cumulative_cubic_basis(u: f64) -> [f64; 3] {
    let u2 = u * u;
    let u3 = u2 * u;

    [
        (5.0 + 3.0 * u - 3.0 * u2 + u3) / 6.0,
        (1.0 + 3.0 * u + 3.0 * u2 - 2.0 * u3) / 6.0,
        u3 / 6.0,
    ]
}

#[cfg(feature = "alloc")]
#[inline]
fn cumulative_cubic_basis_deriv(u: f64) -> [f64; 3] {
    let om = 1.0 - u;
    let u2 = u * u;

    [0.5 * om * om, 0.5 * (1.0 + 2.0 * u - 2.0 * u2), 0.5 * u2]
}

#[cfg(feature = "alloc")]
fn locate_spline_segment(
    t: Time,
    segment_duration: Time,
    segment_count: usize,
) -> Result<(usize, f64), RotationError> {
    let t_si = t.into_si();
    let dt_si = segment_duration.into_si();

    if !t_si.is_finite() || !dt_si.is_finite() {
        return Err(RotationError::NonFinite);
    }

    let total_si = dt_si * (segment_count as f64);

    if t_si < 0.0 || t_si > total_si {
        return Err(RotationError::InvalidFraction);
    }

    let tau = t_si / dt_si;
    let seg = (Float::floor(tau) as usize).min(segment_count - 1);
    let u = (tau - (seg as f64)).clamp(0.0, 1.0);

    Ok((seg, u))
}

// ---------------------------------------------------------------------------
// `Se3Twist` — tangent element of `se(3)` in exponential coordinates
// ---------------------------------------------------------------------------

/// Tangent element of the Lie algebra `se(3)` expressed in frame `F`:
/// exponential coordinates `(linear, angular) = (ρ, φ)` satisfying
/// `exp(ρ, φ) = (exp([φ]_×), V(φ) ρ)`.
///
/// Distinct from [`crate::PoseIncrement`], which uses a product chart where
/// translation and rotation decouple; `Se3Twist` couples them through the
/// `SO(3)` left Jacobian `V(φ)` to parameterize screw motions in `SE(3)`.
pub struct Se3Twist<F = Unframed> {
    /// Translational exponential coordinate `ρ` expressed in frame `F`.
    pub linear: Vector<Length, 3, F>,
    /// Rotational exponential coordinate `φ` (scaled axis in radians) in frame `F`.
    pub angular: Vector<Angle, 3, F>,
}

impl<F> Copy for Se3Twist<F> {}

impl<F> Clone for Se3Twist<F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F> PartialEq for Se3Twist<F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.linear == other.linear && self.angular == other.angular
    }
}

impl<F> Default for Se3Twist<F> {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl<F> fmt::Debug for Se3Twist<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Se3Twist")
            .field("linear", &self.linear)
            .field("angular", &self.angular)
            .finish()
    }
}

impl<F> Zero for Se3Twist<F> {
    const ZERO: Self = Self::ZERO;

    #[inline]
    fn is_zero(&self) -> bool {
        self.linear.is_zero() && self.angular.is_zero()
    }
}

impl<F> Se3Twist<F> {
    /// Zero `se(3)` tangent element in frame `F`.
    pub const ZERO: Self = Self {
        linear: Vector::ZERO,
        angular: Vector::ZERO,
    };

    /// Construct an `se(3)` twist from framed linear and angular exponential coordinates.
    #[inline]
    pub const fn new(linear: Vector<Length, 3, F>, angular: Vector<Angle, 3, F>) -> Self {
        Self { linear, angular }
    }

    /// Construct an `se(3)` twist by asserting frame `F` on component arrays.
    #[inline]
    pub fn from_components(linear: [Length; 3], angular: [Angle; 3]) -> Self {
        Self {
            linear: crate::framed(linear),
            angular: crate::framed(angular),
        }
    }

    /// True if all six twist coordinates are finite.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.linear.is_finite() && self.angular.is_finite()
    }
}

impl<F> Add for Se3Twist<F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            linear: self.linear + rhs.linear,
            angular: self.angular + rhs.angular,
        }
    }
}

impl<F> AddAssign for Se3Twist<F> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.linear += rhs.linear;
        self.angular += rhs.angular;
    }
}

impl<F> Sub for Se3Twist<F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            linear: self.linear - rhs.linear,
            angular: self.angular - rhs.angular,
        }
    }
}

impl<F> SubAssign for Se3Twist<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.linear -= rhs.linear;
        self.angular -= rhs.angular;
    }
}

impl<F> Neg for Se3Twist<F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            linear: -self.linear,
            angular: -self.angular,
        }
    }
}

impl<F> Mul<f64> for Se3Twist<F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self {
            linear: self.linear * rhs,
            angular: self.angular * rhs,
        }
    }
}

impl<F> MulAssign<f64> for Se3Twist<F> {
    #[inline]
    fn mul_assign(&mut self, rhs: f64) {
        self.linear *= rhs;
        self.angular *= rhs;
    }
}

impl<F> Mul<Se3Twist<F>> for f64 {
    type Output = Se3Twist<F>;

    #[inline]
    fn mul(self, rhs: Se3Twist<F>) -> Se3Twist<F> {
        rhs * self
    }
}

impl<F> Div<f64> for Se3Twist<F> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self {
            linear: self.linear / rhs,
            angular: self.angular / rhs,
        }
    }
}

impl<F> DivAssign<f64> for Se3Twist<F> {
    #[inline]
    fn div_assign(&mut self, rhs: f64) {
        self.linear /= rhs;
        self.angular /= rhs;
    }
}

// ---------------------------------------------------------------------------
// `SE(3)` Exponential, Logarithm, and Adjoint on `RigidTransform3`
// ---------------------------------------------------------------------------

impl<A, B> RigidTransform3<A, B, family::f64::Values> {
    /// Exact `SE(3)` exponential map `exp(ρ, φ) = (exp([φ]_×), V(φ) ρ)`.
    ///
    /// Both `twist.linear` (`ρ`) and `twist.angular` (`φ`) are expressed in
    /// destination frame `B`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if any component of `twist` or the
    /// resulting rotation or translation is non-finite.
    pub fn exp(twist: Se3Twist<B>) -> Result<Self, RotationError> {
        let rho = twist.linear.into_array().map(Coordinate::into_si);
        let phi = twist.angular.into_array().map(Coordinate::into_si);

        if !all_finite(rho) || !all_finite(phi) {
            return Err(RotationError::NonFinite);
        }

        let rotation = FrameRotation::<A, B>::from_scaled_axis(twist.angular)?;
        let translation = left_jacobian_mul(phi, rho);

        if !all_finite(translation) {
            return Err(RotationError::NonFinite);
        }

        Self::try_from_parts(rotation, crate::framed(translation.map(Length::from_si)))
    }

    /// Exact principal-branch `SE(3)` logarithm `log(R, t) = (V⁻¹(φ) t, log(R))`
    /// with rotation angle `‖φ‖ ∈ [0, π]`.
    ///
    /// Returns exponential coordinates expressed in destination frame `B`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if any rotation, translation, or
    /// resulting twist component is non-finite, or [`RotationError::ZeroQuaternion`]
    /// if the stored quaternion has zero norm.
    pub fn log(self) -> Result<Se3Twist<B>, RotationError> {
        let q_raw = self.rotation().quaternion().map(Number::into_inner);
        let q = quaternion::normalize(q_raw, RotationError::ZeroQuaternion)?;
        let t = self.translation().into_array().map(Coordinate::into_si);

        if !all_finite(t) {
            return Err(RotationError::NonFinite);
        }

        let phi = quaternion::scaled_axis(q);
        let rho = left_jacobian_inverse_mul(phi, t);

        if !all_finite(phi) || !all_finite(rho) {
            return Err(RotationError::NonFinite);
        }

        Ok(Se3Twist {
            linear: crate::framed(rho.map(Length::from_si)),
            angular: crate::framed(phi.map(Angle::from_si)),
        })
    }

    /// `6 × 6` `SE(3)` adjoint matrix `Ad_T = [[R, [t]_× R], [0, R]]` in SI units
    /// with `[vx, vy, vz, wx, wy, wz]` component ordering (row-major).
    ///
    /// Satisfies the group homomorphism `Ad(T2 * T1) == Ad(T2) * Ad(T1)` and
    /// `Ad(T⁻¹) == Ad(T)⁻¹`.
    pub fn adjoint_matrix(self) -> [[f64; 6]; 6] {
        let r = self.rotation().to_matrix().into_array();
        let t = self.translation().into_array().map(Coordinate::into_si);
        let skew_t = [[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]];

        let txr: [[f64; 3]; 3] = core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                skew_t[i][0] * r[0][j] + skew_t[i][1] * r[1][j] + skew_t[i][2] * r[2][j]
            })
        });

        core::array::from_fn(|i| {
            core::array::from_fn(|j| match (i < 3, j < 3) {
                (true, true) => r[i][j],
                (true, false) => txr[i][j - 3],
                (false, true) => 0.0,
                (false, false) => r[i - 3][j - 3],
            })
        })
    }

    /// Map an `se(3)` twist from frame `A` to frame `B` via the adjoint action
    /// `Ad_T`, satisfying `T * exp(ξ) * T⁻¹ == exp(T.adjoint_twist(ξ))`.
    pub fn adjoint_twist(self, twist: Se3Twist<A>) -> Se3Twist<B> {
        let angular = self.rotation() * twist.angular;
        let rho_rot = (self.rotation() * twist.linear)
            .into_array()
            .map(Coordinate::into_si);
        let t_si = self.translation().into_array().map(Coordinate::into_si);
        let phi_b_si = angular.into_array().map(Coordinate::into_si);
        let tx_phi = cross3(t_si, phi_b_si);
        let linear = crate::framed(core::array::from_fn(|i| {
            Length::from_si(rho_rot[i] + tx_phi[i])
        }));

        Se3Twist { linear, angular }
    }
}

// ---------------------------------------------------------------------------
// 4th-order Baker–Campbell–Hausdorff (`so3_bch` and `se3_bch`)
// ---------------------------------------------------------------------------

/// 4th-order Dynkin / Baker–Campbell–Hausdorff approximation on `so(3)`:
///
/// `so3_bch(a, b) = a + b + ½[a, b] + 1/12 ([a, [a, b]] + [b, [b, a]]) - 1/24 [b, [a, [a, b]]]`
///
/// where `[u, v] = u × v`, matching `log(exp(a) * exp(b))` to `O(‖a‖⁵ + ‖b‖⁵)`.
pub fn so3_bch<F>(a: Vector<Angle, 3, F>, b: Vector<Angle, 3, F>) -> Vector<Angle, 3, F> {
    let av = a.into_array().map(Coordinate::into_si);
    let bv = b.into_array().map(Coordinate::into_si);

    let ab = cross3(av, bv);
    let a_ab = cross3(av, ab);
    let ba = [-ab[0], -ab[1], -ab[2]];
    let b_ba = cross3(bv, ba);
    let b_a_ab = cross3(bv, a_ab);

    let out = core::array::from_fn(|i| {
        Angle::from_si(av[i] + bv[i] + 0.5 * ab[i] + (a_ab[i] + b_ba[i]) / 12.0 - b_a_ab[i] / 24.0)
    });

    crate::framed(out)
}

/// 4th-order Dynkin / Baker–Campbell–Hausdorff approximation on `se(3)`:
///
/// `se3_bch(a, b) = a + b + ½[a, b] + 1/12 ([a, [a, b]] + [b, [b, a]]) - 1/24 [b, [a, [a, b]]]`
///
/// using the exact `se(3)` Lie bracket
/// `[(ρ₁, φ₁), (ρ₂, φ₂)] = (φ₁ × ρ₂ - φ₂ × ρ₁, φ₁ × φ₂)`, matching
/// `log(exp(a) * exp(b))` to `O(‖a‖⁵ + ‖b‖⁵)`.
pub fn se3_bch<F>(a: Se3Twist<F>, b: Se3Twist<F>) -> Se3Twist<F> {
    let av = (
        a.linear.into_array().map(Coordinate::into_si),
        a.angular.into_array().map(Coordinate::into_si),
    );
    let bv = (
        b.linear.into_array().map(Coordinate::into_si),
        b.angular.into_array().map(Coordinate::into_si),
    );

    let ab = se3_bracket_raw(av, bv);
    let a_ab = se3_bracket_raw(av, ab);
    let ba = (ab.0.map(|v| -v), ab.1.map(|v| -v));
    let b_ba = se3_bracket_raw(bv, ba);
    let b_a_ab = se3_bracket_raw(bv, a_ab);

    let lin = core::array::from_fn(|i| {
        Length::from_si(
            av.0[i] + bv.0[i] + 0.5 * ab.0[i] + (a_ab.0[i] + b_ba.0[i]) / 12.0 - b_a_ab.0[i] / 24.0,
        )
    });
    let ang = core::array::from_fn(|i| {
        Angle::from_si(
            av.1[i] + bv.1[i] + 0.5 * ab.1[i] + (a_ab.1[i] + b_ba.1[i]) / 12.0 - b_a_ab.1[i] / 24.0,
        )
    });

    Se3Twist {
        linear: crate::framed(lin),
        angular: crate::framed(ang),
    }
}

// ---------------------------------------------------------------------------
// Unit Dual Quaternions (`DualQuaternion<A, B>`)
// ---------------------------------------------------------------------------

/// Frame-checked unit dual quaternion representing a proper rigid transform
/// from frame `A` to frame `B`.
///
/// Stored as `q̂ = q_r + ε q_d` where `q_r` is a unit rotation quaternion in
/// `[w, x, y, z]` order and `q_d = ½ (0, t_B) ⊗ q_r` satisfies `q_r · q_d = 0`.
pub struct DualQuaternion<A, B> {
    real: [f64; 4],
    dual: [f64; 4],
    frames: PhantomData<fn(A) -> B>,
}

impl<A, B> Copy for DualQuaternion<A, B> {}

impl<A, B> Clone for DualQuaternion<A, B> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<A, B> fmt::Debug for DualQuaternion<A, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DualQuaternion")
            .field("real", &self.real)
            .field("dual", &self.dual)
            .finish()
    }
}

impl<F> DualQuaternion<F, F> {
    /// Identity unit dual quaternion (`q_r = [1, 0, 0, 0]`, `q_d = [0, 0, 0, 0]`).
    #[inline]
    pub const fn identity() -> Self {
        Self {
            real: [1.0, 0.0, 0.0, 0.0],
            dual: [0.0, 0.0, 0.0, 0.0],
            frames: PhantomData,
        }
    }
}

impl<A, B> DualQuaternion<A, B> {
    /// Construct a unit dual quaternion from raw `(real, dual)` quaternion parts,
    /// normalizing `real` to unit length and projecting `dual` to enforce `q_r · q_d = 0`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if any input or normalized component is
    /// non-finite, or [`RotationError::ZeroQuaternion`] if `real` has zero norm.
    pub fn from_real_dual(real: [f64; 4], dual: [f64; 4]) -> Result<Self, RotationError> {
        let (q_r, q_d) = normalize_dual_quaternion(real, dual)?;

        Ok(Self {
            real: q_r,
            dual: q_d,
            frames: PhantomData,
        })
    }

    /// Convert a [`RigidTransform3`] into its isomorphic unit dual quaternion
    /// `q_r + ε (½ (0, t_B) ⊗ q_r)`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if any rotation or translation component
    /// is non-finite, or [`RotationError::ZeroQuaternion`] if the quaternion has zero norm.
    pub fn from_rigid_transform(
        transform: RigidTransform3<A, B, family::f64::Values>,
    ) -> Result<Self, RotationError> {
        let q_r = quaternion::normalize(
            transform.rotation().quaternion().map(Number::into_inner),
            RotationError::ZeroQuaternion,
        )?;
        let t = transform
            .translation()
            .into_array()
            .map(Coordinate::into_si);

        if !all_finite(t) {
            return Err(RotationError::NonFinite);
        }

        let q_d = quaternion::product([0.0, t[0], t[1], t[2]], q_r).map(|v| 0.5 * v);

        if !all_finite(q_d) {
            return Err(RotationError::NonFinite);
        }

        Ok(Self {
            real: q_r,
            dual: q_d,
            frames: PhantomData,
        })
    }

    /// Convert this unit dual quaternion back into a [`RigidTransform3`].
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if any component is non-finite, or
    /// [`RotationError::ZeroQuaternion`] if the real quaternion has zero norm.
    pub fn to_rigid_transform(self) -> Result<RigidTransform3<A, B>, RotationError> {
        let (q_r, q_d) = normalize_dual_quaternion(self.real, self.dual)?;
        let t_quat = quaternion::product(q_d, quaternion::conjugate(q_r)).map(|v| 2.0 * v);

        if !all_finite(t_quat) {
            return Err(RotationError::NonFinite);
        }

        let rotation = FrameRotation::<A, B>::from_quaternion(q_r)?;
        let translation = crate::framed([t_quat[1], t_quat[2], t_quat[3]].map(Length::from_si));

        RigidTransform3::try_from_parts(rotation, translation)
    }

    /// Real (rotational) unit quaternion `[w, x, y, z]`.
    #[inline]
    pub const fn real_part(self) -> [f64; 4] {
        self.real
    }

    /// Dual (translational) quaternion `½ (0, t_B) ⊗ q_r`.
    #[inline]
    pub const fn dual_part(self) -> [f64; 4] {
        self.dual
    }

    /// Inverse unit dual quaternion `(q_r*, q_d*)`, mapping frame `B` back to frame `A`.
    #[inline]
    pub fn inverse(self) -> DualQuaternion<B, A> {
        DualQuaternion {
            real: quaternion::conjugate(self.real),
            dual: quaternion::conjugate(self.dual),
            frames: PhantomData,
        }
    }

    /// Compose in reading order: apply `self` (`A -> B`), then `next` (`B -> C`).
    #[inline]
    pub fn then<C>(self, next: DualQuaternion<B, C>) -> DualQuaternion<A, C> {
        next * self
    }

    /// Transform a 3D point from frame `A` to frame `B`.
    pub fn transform_point(self, point: Point3<A>) -> Point3<B> {
        let p = point.coordinates().into_array().map(Coordinate::into_si);
        let rotated = quaternion::rotate(self.real, p);
        let t_quat = quaternion::product(self.dual, quaternion::conjugate(self.real));
        let coords = core::array::from_fn(|i| Length::from_si(rotated[i] + 2.0 * t_quat[i + 1]));

        Point3::from_origin_displacement(crate::framed(coords))
    }

    /// Screw linear interpolation (ScLERP) between two unit dual quaternions
    /// for `fraction ∈ [0, 1]`.
    ///
    /// Aligns the double-cover sign so `dot(q_r0, q_r1) >= 0` (shortest screw
    /// path) and matches the `SE(3)` geodesic `T0 * exp(u * log(T0⁻¹ * T1))`
    /// identically across all angles, including pure translations and half turns.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::InvalidFraction`] if `fraction` is NaN or outside
    /// `[0, 1]`, [`RotationError::NonFinite`] if any input or intermediate value is
    /// non-finite, or [`RotationError::ZeroQuaternion`] if a real part has zero norm.
    pub fn sclerp(self, other: Self, fraction: f64) -> Result<Self, RotationError> {
        if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
            return Err(RotationError::InvalidFraction);
        }

        let (a_r, a_d) = normalize_dual_quaternion(self.real, self.dual)?;
        let (mut b_r, mut b_d) = normalize_dual_quaternion(other.real, other.dual)?;
        let dot = dot4(a_r, b_r);

        if dot < 0.0 || (dot == 0.0 && (a_r < [0.0; 4]) != (b_r < [0.0; 4])) {
            b_r = b_r.map(|v| -v);
            b_d = b_d.map(|v| -v);
        }

        let a = Self {
            real: a_r,
            dual: a_d,
            frames: PhantomData,
        };
        let b_aligned = Self {
            real: b_r,
            dual: b_d,
            frames: PhantomData,
        };

        let delta_dq: DualQuaternion<A, A> = a.inverse() * b_aligned;
        let delta_twist = delta_dq.to_rigid_transform()?.log()?;
        let step_t = RigidTransform3::<A, A>::exp(delta_twist * fraction)?;
        let step_dq = DualQuaternion::from_rigid_transform(step_t)?;

        Ok(a * step_dq)
    }
}

impl<A, B, C> Mul<DualQuaternion<A, B>> for DualQuaternion<B, C> {
    type Output = DualQuaternion<A, C>;

    fn mul(self, rhs: DualQuaternion<A, B>) -> DualQuaternion<A, C> {
        let real = quaternion::product(self.real, rhs.real);
        let d1 = quaternion::product(self.real, rhs.dual);
        let d2 = quaternion::product(self.dual, rhs.real);
        let dual = core::array::from_fn(|i| d1[i] + d2[i]);

        let (real, dual) = normalize_dual_quaternion(real, dual)
            .expect("unit dual quaternion product; inputs must be finite and normalized");

        DualQuaternion {
            real,
            dual,
            frames: PhantomData,
        }
    }
}

impl<A, B> Mul<Point3<A>> for DualQuaternion<A, B> {
    type Output = Point3<B>;

    #[inline]
    fn mul(self, rhs: Point3<A>) -> Point3<B> {
        self.transform_point(rhs)
    }
}

// ---------------------------------------------------------------------------
// Geodesics on `SO(3)` and `SE(3)`
// ---------------------------------------------------------------------------

/// Constant-velocity geodesic on `SO(3)` connecting `start` to `end`:
/// `R(u) = R₀ exp(u [φ_A]_×)` for `u ∈ [0, 1]`, where `φ_A = log(R₀⁻¹ R₁)`.
pub struct So3Geodesic<A, B> {
    start: FrameRotation<A, B>,
    end: FrameRotation<A, B>,
    delta: Vector<Angle, 3, A>,
}

impl<A, B> Copy for So3Geodesic<A, B> {}

impl<A, B> Clone for So3Geodesic<A, B> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<A, B> fmt::Debug for So3Geodesic<A, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("So3Geodesic")
            .field("start", &self.start)
            .field("end", &self.end)
            .field("delta", &self.delta)
            .finish()
    }
}

impl<A, B> So3Geodesic<A, B> {
    /// Construct the shortest geodesic on `SO(3)` from `start` to `end`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] or [`RotationError::ZeroQuaternion`]
    /// if either endpoint quaternion is invalid or non-finite.
    pub fn new(
        start: FrameRotation<A, B>,
        end: FrameRotation<A, B>,
    ) -> Result<Self, RotationError> {
        let rel = start.inverse().try_compose(end)?;
        let delta = rel.scaled_axis();

        if !delta.is_finite() {
            return Err(RotationError::NonFinite);
        }

        Ok(Self { start, end, delta })
    }

    /// Start orientation `R(0)`.
    #[inline]
    pub const fn start(&self) -> FrameRotation<A, B> {
        self.start
    }

    /// End orientation `R(1)`.
    #[inline]
    pub const fn end(&self) -> FrameRotation<A, B> {
        self.end
    }

    /// Sample the geodesic at parameter `u ∈ [0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::InvalidFraction`] if `u` is NaN or outside `[0, 1]`,
    /// or [`RotationError::NonFinite`] / [`RotationError::ZeroQuaternion`] if
    /// rotation composition fails.
    pub fn sample(&self, u: f64) -> Result<FrameRotation<A, B>, RotationError> {
        if !u.is_finite() || !(0.0..=1.0).contains(&u) {
            return Err(RotationError::InvalidFraction);
        }

        let step = FrameRotation::<A, A>::from_scaled_axis(self.delta * u)?;

        self.start.try_compose(step)
    }

    /// Constant body-frame (frame `A`) angular velocity along the geodesic over
    /// the given positive `duration`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `duration` is non-finite or the
    /// resulting velocity overflows, or [`RotationError::InvalidFraction`] if
    /// `duration <= 0`.
    pub fn angular_velocity(
        &self,
        duration: Time,
    ) -> Result<Vector<AngularVelocity, 3, A>, RotationError> {
        let dt = duration.into_si();

        if !dt.is_finite() {
            return Err(RotationError::NonFinite);
        }

        if dt <= 0.0 {
            return Err(RotationError::InvalidFraction);
        }

        let omega = self.delta / duration;

        if !omega.is_finite() {
            return Err(RotationError::NonFinite);
        }

        Ok(omega)
    }
}

/// Constant-velocity screw geodesic on `SE(3)` connecting `start` to `end`:
/// `T(u) = exp(u ξ_B) T₀ = T₀ exp(u ξ_A)` for `u ∈ [0, 1]`, where
/// `ξ_B = log(T₁ T₀⁻¹)`.
pub struct Se3Geodesic<A, B> {
    start: RigidTransform3<A, B>,
    end: RigidTransform3<A, B>,
    twist: Se3Twist<B>,
}

impl<A, B> Copy for Se3Geodesic<A, B> {}

impl<A, B> Clone for Se3Geodesic<A, B> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<A, B> fmt::Debug for Se3Geodesic<A, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Se3Geodesic")
            .field("start", &self.start)
            .field("end", &self.end)
            .field("twist", &self.twist)
            .finish()
    }
}

impl<A, B> Se3Geodesic<A, B> {
    /// Construct the shortest screw geodesic on `SE(3)` from `start` to `end`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] or [`RotationError::ZeroQuaternion`]
    /// if either endpoint transform is invalid or non-finite.
    pub fn new(
        start: RigidTransform3<A, B>,
        end: RigidTransform3<A, B>,
    ) -> Result<Self, RotationError> {
        let rel = end.try_compose(start.try_inverse()?)?;
        let twist = rel.log()?;

        Ok(Self { start, end, twist })
    }

    /// Start pose `T(0)`.
    #[inline]
    pub const fn start(&self) -> RigidTransform3<A, B> {
        self.start
    }

    /// End pose `T(1)`.
    #[inline]
    pub const fn end(&self) -> RigidTransform3<A, B> {
        self.end
    }

    /// Sample the geodesic at parameter `u ∈ [0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::InvalidFraction`] if `u` is NaN or outside `[0, 1]`,
    /// or [`RotationError::NonFinite`] / [`RotationError::ZeroQuaternion`] if
    /// `SE(3)` evaluation fails.
    pub fn sample(&self, u: f64) -> Result<RigidTransform3<A, B>, RotationError> {
        if !u.is_finite() || !(0.0..=1.0).contains(&u) {
            return Err(RotationError::InvalidFraction);
        }

        let step = RigidTransform3::<B, B>::exp(self.twist * u)?;

        step.try_compose(self.start)
    }

    /// Constant spatial velocity (twist) expressed in destination frame `B`
    /// along the geodesic over the given positive `duration`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `duration` is non-finite or the
    /// resulting velocity overflows, or [`RotationError::InvalidFraction`] if
    /// `duration <= 0`.
    pub fn spatial_velocity(&self, duration: Time) -> Result<SpatialVelocity<B>, RotationError> {
        let dt = duration.into_si();

        if !dt.is_finite() {
            return Err(RotationError::NonFinite);
        }

        if dt <= 0.0 {
            return Err(RotationError::InvalidFraction);
        }

        let velocity = SpatialVelocity {
            linear: self.twist.linear / duration,
            angular: self.twist.angular / duration,
        };

        if !velocity.is_finite() {
            return Err(RotationError::NonFinite);
        }

        Ok(velocity)
    }
}

// ---------------------------------------------------------------------------
// Cumulative Uniform Cubic B-Splines on `SO(3)` and `SE(3)` (`alloc`)
// ---------------------------------------------------------------------------

/// Kim–Kim–Shin cumulative uniform cubic B-spline on `SO(3)` over `N >= 4`
/// control orientations with uniform `segment_duration`.
///
/// On segment `s ∈ {0, …, N - 4}` with local parameter `u ∈ [0, 1]`:
///
/// `R(u) = R_s exp(B̃₁(u) φ₁) exp(B̃₂(u) φ₂) exp(B̃₃(u) φ₃)`
///
/// where `φ_k = log(R_{s+k-1}⁻¹ R_{s+k})` and `B̃₁, B̃₂, B̃₃` are the cumulative
/// uniform cubic B-spline basis functions, guaranteeing `C²` continuity across
/// all interior knot boundaries.
#[cfg(feature = "alloc")]
pub struct So3CubicSpline<A, B> {
    control_points: Vec<FrameRotation<A, B>>,
    increments: Vec<Vector<Angle, 3, A>>,
    segment_duration: Time,
}

#[cfg(feature = "alloc")]
impl<A, B> Clone for So3CubicSpline<A, B> {
    fn clone(&self) -> Self {
        Self {
            control_points: self.control_points.clone(),
            increments: self.increments.clone(),
            segment_duration: self.segment_duration,
        }
    }
}

#[cfg(feature = "alloc")]
impl<A, B> fmt::Debug for So3CubicSpline<A, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("So3CubicSpline")
            .field("control_points", &self.control_points)
            .field("segment_duration", &self.segment_duration)
            .finish()
    }
}

#[cfg(feature = "alloc")]
impl<A, B> So3CubicSpline<A, B> {
    /// Construct a cumulative uniform cubic B-spline on `SO(3)` from at least
    /// four control orientations and a positive uniform `segment_duration`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::InvalidFraction`] if fewer than 4 control points
    /// are given or `segment_duration <= 0`, or [`RotationError::NonFinite`] /
    /// [`RotationError::ZeroQuaternion`] if any control orientation or duration is
    /// non-finite or degenerate.
    pub fn new(
        control_points: Vec<FrameRotation<A, B>>,
        segment_duration: Time,
    ) -> Result<Self, RotationError> {
        let dt = segment_duration.into_si();

        if !dt.is_finite() {
            return Err(RotationError::NonFinite);
        }

        if control_points.len() < 4 || dt <= 0.0 {
            return Err(RotationError::InvalidFraction);
        }

        let mut increments = Vec::with_capacity(control_points.len() - 1);

        for pair in control_points.windows(2) {
            let rel = pair[0].inverse().try_compose(pair[1])?;
            let phi = rel.scaled_axis();

            if !phi.is_finite() {
                return Err(RotationError::NonFinite);
            }

            increments.push(phi);
        }

        Ok(Self {
            control_points,
            increments,
            segment_duration,
        })
    }

    /// Number of uniform cubic segments (`control_points.len() - 3`).
    #[inline]
    pub fn segment_count(&self) -> usize {
        self.control_points.len() - 3
    }

    /// Duration of each uniform cubic segment.
    #[inline]
    pub const fn segment_duration(&self) -> Time {
        self.segment_duration
    }

    /// Total spline duration `segment_count() * segment_duration()`.
    #[inline]
    pub fn total_duration(&self) -> Time {
        self.segment_duration * (self.segment_count() as f64)
    }

    /// Borrow the underlying control orientations.
    #[inline]
    pub fn control_points(&self) -> &[FrameRotation<A, B>] {
        &self.control_points
    }

    /// Evaluate the spline orientation `R(t)` at `t ∈ [0, total_duration()]`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `t` is non-finite or arithmetic
    /// overflows, or [`RotationError::InvalidFraction`] if `t` lies outside
    /// `[0, total_duration()]`.
    pub fn sample(&self, t: Time) -> Result<FrameRotation<A, B>, RotationError> {
        let (seg, u) = locate_spline_segment(t, self.segment_duration, self.segment_count())?;
        let [b1, b2, b3] = cumulative_cubic_basis(u);

        let a1 = FrameRotation::<A, A>::from_scaled_axis(self.increments[seg] * b1)?;
        let a2 = FrameRotation::<A, A>::from_scaled_axis(self.increments[seg + 1] * b2)?;
        let a3 = FrameRotation::<A, A>::from_scaled_axis(self.increments[seg + 2] * b3)?;

        let r1 = self.control_points[seg].try_compose(a1)?;
        let r2 = r1.try_compose(a2)?;

        r2.try_compose(a3)
    }

    /// Evaluate the exact analytic spatial angular velocity `ω_B(t)` in frame `B`
    /// satisfying `Ṙ(t) = [ω_B(t)]_× R(t)`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `t` is non-finite or arithmetic
    /// overflows, or [`RotationError::InvalidFraction`] if `t` lies outside
    /// `[0, total_duration()]`.
    pub fn angular_velocity(
        &self,
        t: Time,
    ) -> Result<Vector<AngularVelocity, 3, B>, RotationError> {
        let (seg, u) = locate_spline_segment(t, self.segment_duration, self.segment_count())?;
        let [b1, b2, _] = cumulative_cubic_basis(u);
        let [db1, db2, db3] = cumulative_cubic_basis_deriv(u);

        let a1 = FrameRotation::<A, A>::from_scaled_axis(self.increments[seg] * b1)?;
        let a2 = FrameRotation::<A, A>::from_scaled_axis(self.increments[seg + 1] * b2)?;

        let r0 = self.control_points[seg];
        let r1 = r0.try_compose(a1)?;
        let r2 = r1.try_compose(a2)?;

        let term1 = r0.try_transform_vector(self.increments[seg])? * db1;
        let term2 = r1.try_transform_vector(self.increments[seg + 1])? * db2;
        let term3 = r2.try_transform_vector(self.increments[seg + 2])? * db3;
        let omega = (term1 + term2 + term3) / self.segment_duration;

        if !omega.is_finite() {
            return Err(RotationError::NonFinite);
        }

        Ok(omega)
    }
}

/// Cumulative uniform cubic B-spline on `SE(3)` over `N >= 4` control poses
/// with uniform `segment_duration`.
///
/// On segment `s ∈ {0, …, N - 4}` with local parameter `u ∈ [0, 1]`:
///
/// `T(u) = T_s exp(B̃₁(u) ξ₁) exp(B̃₂(u) ξ₂) exp(B̃₃(u) ξ₃)`
///
/// where `ξ_k = log(T_{s+k-1}⁻¹ T_{s+k})` and `B̃₁, B̃₂, B̃₃` are the cumulative
/// uniform cubic B-spline basis functions, guaranteeing `C²` continuity across
/// all interior knot boundaries.
#[cfg(feature = "alloc")]
pub struct Se3CubicSpline<A, B> {
    control_points: Vec<RigidTransform3<A, B>>,
    increments: Vec<Se3Twist<A>>,
    segment_duration: Time,
}

#[cfg(feature = "alloc")]
impl<A, B> Clone for Se3CubicSpline<A, B> {
    fn clone(&self) -> Self {
        Self {
            control_points: self.control_points.clone(),
            increments: self.increments.clone(),
            segment_duration: self.segment_duration,
        }
    }
}

#[cfg(feature = "alloc")]
impl<A, B> fmt::Debug for Se3CubicSpline<A, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Se3CubicSpline")
            .field("control_points", &self.control_points)
            .field("segment_duration", &self.segment_duration)
            .finish()
    }
}

#[cfg(feature = "alloc")]
impl<A, B> Se3CubicSpline<A, B> {
    /// Construct a cumulative uniform cubic B-spline on `SE(3)` from at least
    /// four control poses and a positive uniform `segment_duration`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::InvalidFraction`] if fewer than 4 control points
    /// are given or `segment_duration <= 0`, or [`RotationError::NonFinite`] /
    /// [`RotationError::ZeroQuaternion`] if any control pose or duration is
    /// non-finite or degenerate.
    pub fn new(
        control_points: Vec<RigidTransform3<A, B>>,
        segment_duration: Time,
    ) -> Result<Self, RotationError> {
        let dt = segment_duration.into_si();

        if !dt.is_finite() {
            return Err(RotationError::NonFinite);
        }

        if control_points.len() < 4 || dt <= 0.0 {
            return Err(RotationError::InvalidFraction);
        }

        let mut increments = Vec::with_capacity(control_points.len() - 1);

        for pair in control_points.windows(2) {
            let rel = pair[0].try_inverse()?.try_compose(pair[1])?;
            increments.push(rel.log()?);
        }

        Ok(Self {
            control_points,
            increments,
            segment_duration,
        })
    }

    /// Number of uniform cubic segments (`control_points.len() - 3`).
    #[inline]
    pub fn segment_count(&self) -> usize {
        self.control_points.len() - 3
    }

    /// Duration of each uniform cubic segment.
    #[inline]
    pub const fn segment_duration(&self) -> Time {
        self.segment_duration
    }

    /// Total spline duration `segment_count() * segment_duration()`.
    #[inline]
    pub fn total_duration(&self) -> Time {
        self.segment_duration * (self.segment_count() as f64)
    }

    /// Borrow the underlying control poses.
    #[inline]
    pub fn control_points(&self) -> &[RigidTransform3<A, B>] {
        &self.control_points
    }

    /// Evaluate the spline pose `T(t)` at `t ∈ [0, total_duration()]`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `t` is non-finite or arithmetic
    /// overflows, or [`RotationError::InvalidFraction`] if `t` lies outside
    /// `[0, total_duration()]`.
    pub fn sample(&self, t: Time) -> Result<RigidTransform3<A, B>, RotationError> {
        let (seg, u) = locate_spline_segment(t, self.segment_duration, self.segment_count())?;
        let [b1, b2, b3] = cumulative_cubic_basis(u);

        let e1 = RigidTransform3::<A, A>::exp(self.increments[seg] * b1)?;
        let e2 = RigidTransform3::<A, A>::exp(self.increments[seg + 1] * b2)?;
        let e3 = RigidTransform3::<A, A>::exp(self.increments[seg + 2] * b3)?;

        let t1 = self.control_points[seg].try_compose(e1)?;
        let t2 = t1.try_compose(e2)?;

        t2.try_compose(e3)
    }

    /// Evaluate the exact analytic spatial velocity `V_B(t)` in frame `B`
    /// satisfying `Ṫ(t) T(t)⁻¹ = V̂_B(t)`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `t` is non-finite or arithmetic
    /// overflows, or [`RotationError::InvalidFraction`] if `t` lies outside
    /// `[0, total_duration()]`.
    pub fn spatial_velocity(&self, t: Time) -> Result<SpatialVelocity<B>, RotationError> {
        let (seg, u) = locate_spline_segment(t, self.segment_duration, self.segment_count())?;
        let [b1, b2, _] = cumulative_cubic_basis(u);
        let [db1, db2, db3] = cumulative_cubic_basis_deriv(u);

        let e1 = RigidTransform3::<A, A>::exp(self.increments[seg] * b1)?;
        let e2 = RigidTransform3::<A, A>::exp(self.increments[seg + 1] * b2)?;

        let t0 = self.control_points[seg];
        let t1 = t0.try_compose(e1)?;
        let t2 = t1.try_compose(e2)?;

        let term1 = t0.adjoint_twist(self.increments[seg]) * db1;
        let term2 = t1.adjoint_twist(self.increments[seg + 1]) * db2;
        let term3 = t2.adjoint_twist(self.increments[seg + 2]) * db3;
        let dxi_du = term1 + term2 + term3;

        let velocity = SpatialVelocity {
            linear: dxi_du.linear / self.segment_duration,
            angular: dxi_du.angular / self.segment_duration,
        };

        if !velocity.is_finite() {
            return Err(RotationError::NonFinite);
        }

        Ok(velocity)
    }
}
