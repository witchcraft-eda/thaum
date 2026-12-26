//! Spatial velocities (twists), spatial forces (wrenches), typed mechanical power
//! pairing, and `SE(3)` adjoint / coadjoint frame transport.
//!
//! Conventions match the rest of `thaum-geometry`: active right-handed rigid
//! transforms `p_B = R p_A + t_B` with frame-checked 3D vectors.

use core::fmt;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use thaum::f64::{AngularVelocity, Force, Power, Torque, Velocity};
use thaum::{Unframed, Vector, Zero, family};

use crate::RigidTransform3;

/// Spatial velocity (6D twist) expressed in frame `F`:
/// linear velocity of the point instantaneously coincident with the origin of `F`,
/// paired with the rigid body's angular velocity in `F`.
pub struct SpatialVelocity<F = Unframed> {
    /// Linear velocity component expressed in frame `F`.
    pub linear: Vector<Velocity, 3, F>,
    /// Angular velocity component expressed in frame `F`.
    pub angular: Vector<AngularVelocity, 3, F>,
}

impl<F> Copy for SpatialVelocity<F> {}

impl<F> Clone for SpatialVelocity<F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F> PartialEq for SpatialVelocity<F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.linear == other.linear && self.angular == other.angular
    }
}

impl<F> Default for SpatialVelocity<F> {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl<F> fmt::Debug for SpatialVelocity<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpatialVelocity")
            .field("linear", &self.linear)
            .field("angular", &self.angular)
            .finish()
    }
}

impl<F> Zero for SpatialVelocity<F> {
    const ZERO: Self = Self::ZERO;

    #[inline]
    fn is_zero(&self) -> bool {
        self.linear.is_zero() && self.angular.is_zero()
    }
}

impl<F> SpatialVelocity<F> {
    /// Zero spatial velocity in frame `F`.
    pub const ZERO: Self = Self {
        linear: Vector::ZERO,
        angular: Vector::ZERO,
    };

    /// Construct a spatial velocity from framed linear and angular velocity vectors.
    #[inline]
    pub const fn new(
        linear: Vector<Velocity, 3, F>,
        angular: Vector<AngularVelocity, 3, F>,
    ) -> Self {
        Self { linear, angular }
    }

    /// Construct a spatial velocity by asserting frame `F` on component arrays.
    #[inline]
    pub fn from_components(linear: [Velocity; 3], angular: [AngularVelocity; 3]) -> Self {
        Self {
            linear: crate::framed(linear),
            angular: crate::framed(angular),
        }
    }

    /// True if every linear and angular velocity component is finite.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.linear.is_finite() && self.angular.is_finite()
    }

    /// Exact mechanical power pairing with a same-frame spatial force (wrench):
    /// `force · linear + torque · angular`.
    #[inline]
    pub fn power(self, wrench: SpatialForce<F>) -> Power {
        wrench.power(self)
    }
}

impl<F> Add for SpatialVelocity<F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            linear: self.linear + rhs.linear,
            angular: self.angular + rhs.angular,
        }
    }
}

impl<F> AddAssign for SpatialVelocity<F> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.linear += rhs.linear;
        self.angular += rhs.angular;
    }
}

impl<F> Sub for SpatialVelocity<F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            linear: self.linear - rhs.linear,
            angular: self.angular - rhs.angular,
        }
    }
}

impl<F> SubAssign for SpatialVelocity<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.linear -= rhs.linear;
        self.angular -= rhs.angular;
    }
}

impl<F> Neg for SpatialVelocity<F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            linear: -self.linear,
            angular: -self.angular,
        }
    }
}

impl<F> Mul<f64> for SpatialVelocity<F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self {
            linear: self.linear * rhs,
            angular: self.angular * rhs,
        }
    }
}

impl<F> MulAssign<f64> for SpatialVelocity<F> {
    #[inline]
    fn mul_assign(&mut self, rhs: f64) {
        self.linear *= rhs;
        self.angular *= rhs;
    }
}

impl<F> Mul<SpatialVelocity<F>> for f64 {
    type Output = SpatialVelocity<F>;

    #[inline]
    fn mul(self, rhs: SpatialVelocity<F>) -> SpatialVelocity<F> {
        rhs * self
    }
}

impl<F> Div<f64> for SpatialVelocity<F> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self {
            linear: self.linear / rhs,
            angular: self.angular / rhs,
        }
    }
}

impl<F> DivAssign<f64> for SpatialVelocity<F> {
    #[inline]
    fn div_assign(&mut self, rhs: f64) {
        self.linear /= rhs;
        self.angular /= rhs;
    }
}

/// Spatial force (6D wrench) expressed in frame `F`:
/// net force vector paired with net torque about the origin of `F`.
pub struct SpatialForce<F = Unframed> {
    /// Linear force component expressed in frame `F`.
    pub force: Vector<Force, 3, F>,
    /// Torque (moment about the origin of `F`) expressed in frame `F`.
    pub torque: Vector<Torque, 3, F>,
}

impl<F> Copy for SpatialForce<F> {}

impl<F> Clone for SpatialForce<F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F> PartialEq for SpatialForce<F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.force == other.force && self.torque == other.torque
    }
}

impl<F> Default for SpatialForce<F> {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl<F> fmt::Debug for SpatialForce<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpatialForce")
            .field("force", &self.force)
            .field("torque", &self.torque)
            .finish()
    }
}

impl<F> Zero for SpatialForce<F> {
    const ZERO: Self = Self::ZERO;

    #[inline]
    fn is_zero(&self) -> bool {
        self.force.is_zero() && self.torque.is_zero()
    }
}

impl<F> SpatialForce<F> {
    /// Zero spatial force in frame `F`.
    pub const ZERO: Self = Self {
        force: Vector::ZERO,
        torque: Vector::ZERO,
    };

    /// Construct a spatial force from framed force and torque vectors.
    #[inline]
    pub const fn new(force: Vector<Force, 3, F>, torque: Vector<Torque, 3, F>) -> Self {
        Self { force, torque }
    }

    /// Construct a spatial force by asserting frame `F` on component arrays.
    #[inline]
    pub fn from_components(force: [Force; 3], torque: [Torque; 3]) -> Self {
        Self {
            force: crate::framed(force),
            torque: crate::framed(torque),
        }
    }

    /// True if every force and torque component is finite.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.force.is_finite() && self.torque.is_finite()
    }

    /// Exact mechanical power pairing with a same-frame spatial velocity (twist):
    /// `force · linear + torque · angular`.
    #[inline]
    pub fn power(self, velocity: SpatialVelocity<F>) -> Power {
        self.force.dot(velocity.linear) + self.torque.dot(velocity.angular)
    }
}

impl<F> Add for SpatialForce<F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            force: self.force + rhs.force,
            torque: self.torque + rhs.torque,
        }
    }
}

impl<F> AddAssign for SpatialForce<F> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.force += rhs.force;
        self.torque += rhs.torque;
    }
}

impl<F> Sub for SpatialForce<F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            force: self.force - rhs.force,
            torque: self.torque - rhs.torque,
        }
    }
}

impl<F> SubAssign for SpatialForce<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.force -= rhs.force;
        self.torque -= rhs.torque;
    }
}

impl<F> Neg for SpatialForce<F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            force: -self.force,
            torque: -self.torque,
        }
    }
}

impl<F> Mul<f64> for SpatialForce<F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self {
            force: self.force * rhs,
            torque: self.torque * rhs,
        }
    }
}

impl<F> MulAssign<f64> for SpatialForce<F> {
    #[inline]
    fn mul_assign(&mut self, rhs: f64) {
        self.force *= rhs;
        self.torque *= rhs;
    }
}

impl<F> Mul<SpatialForce<F>> for f64 {
    type Output = SpatialForce<F>;

    #[inline]
    fn mul(self, rhs: SpatialForce<F>) -> SpatialForce<F> {
        rhs * self
    }
}

impl<F> Div<f64> for SpatialForce<F> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self {
            force: self.force / rhs,
            torque: self.torque / rhs,
        }
    }
}

impl<F> DivAssign<f64> for SpatialForce<F> {
    #[inline]
    fn div_assign(&mut self, rhs: f64) {
        self.force /= rhs;
        self.torque /= rhs;
    }
}

impl<A, B> RigidTransform3<A, B, family::f64::Values> {
    /// Transport a spatial velocity (twist) from frame `A` to frame `B` via the
    /// active `SE(3)` adjoint map `Ad_T = [[R, [t]_× R], [0, R]]`:
    ///
    /// - `ω_B = R ω_A`
    /// - `v_B = R v_A + t_B × (R ω_A)`
    #[inline]
    pub fn transform_spatial_velocity(self, twist: SpatialVelocity<A>) -> SpatialVelocity<B> {
        let angular = self.rotation() * twist.angular;
        let linear = self.rotation() * twist.linear + self.translation().cross(angular);

        SpatialVelocity { linear, angular }
    }

    /// Transport a spatial force (wrench) from frame `A` to frame `B` via the
    /// dual `SE(3)` coadjoint map `Ad_{T⁻¹}ᵀ = [[R, 0], [[t]_× R, R]]`:
    ///
    /// - `f_B = R f_A`
    /// - `τ_B = R τ_A + t_B × (R f_A)`
    ///
    /// Preserves mechanical power identically:
    /// `T.transform_spatial_force(w).power(T.transform_spatial_velocity(v)) == w.power(v)`.
    #[inline]
    pub fn transform_spatial_force(self, wrench: SpatialForce<A>) -> SpatialForce<B> {
        let force = self.rotation() * wrench.force;
        let torque = self.rotation() * wrench.torque + self.translation().cross(force);

        SpatialForce { force, torque }
    }
}

#[cfg(feature = "serde")]
mod serde_spatial {
    use super::*;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    impl Serialize for SpatialVelocity<Unframed> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            #[derive(Serialize)]
            struct Raw<'a> {
                linear: &'a Vector<Velocity, 3>,
                angular: &'a Vector<AngularVelocity, 3>,
            }

            Raw {
                linear: &self.linear,
                angular: &self.angular,
            }
            .serialize(serializer)
        }
    }

    impl<'de> Deserialize<'de> for SpatialVelocity<Unframed> {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Raw {
                linear: Vector<Velocity, 3>,
                angular: Vector<AngularVelocity, 3>,
            }

            let raw = Raw::deserialize(deserializer)?;

            Ok(Self {
                linear: raw.linear,
                angular: raw.angular,
            })
        }
    }

    impl Serialize for SpatialForce<Unframed> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            #[derive(Serialize)]
            struct Raw<'a> {
                force: &'a Vector<Force, 3>,
                torque: &'a Vector<Torque, 3>,
            }

            Raw {
                force: &self.force,
                torque: &self.torque,
            }
            .serialize(serializer)
        }
    }

    impl<'de> Deserialize<'de> for SpatialForce<Unframed> {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Raw {
                force: Vector<Force, 3>,
                torque: Vector<Torque, 3>,
            }

            let raw = Raw::deserialize(deserializer)?;

            Ok(Self {
                force: raw.force,
                torque: raw.torque,
            })
        }
    }
}
