//! Euclid can store length quantities directly:
//! ```
//! use thaum::f64::*;
//!
//! struct Body;
//!
//! let a = euclid::Point3D::<Length, Body>::new(1. * meter, 0. * meter, 0. * meter);
//! let b = euclid::Point3D::<Length, Body>::new(0. * meter, 0. * meter, 0. * meter);
//! let delta = a - b;
//! assert_eq!(delta.x, 1. * meter);
//! ```
//! But its native cross product is not our heterogeneous length × force → torque:
//! ```compile_fail
//! use thaum::f64::*;
//!
//! struct Body;
//!
//! let arm = euclid::Vector3D::<Length, Body>::new(1. * meter, 0. * meter, 0. * meter);
//! let force = euclid::Vector3D::<Force, Body>::new(0. * newton, 2. * newton, 0. * newton);
//! let _ = arm.cross(force);
//! ```

use ::euclid::{Point3D, RigidTransform3D, Rotation3D, Vector3D};

use crate::{Point3, RigidTransform3};
use thaum::{Coordinate, Vector, Vector3};

use super::checked_pose;

/// Frame-checked `f64` 3D rigid transform backed by `euclid::RigidTransform3D`.
pub struct EuclidRigidTransform3<A, B> {
    raw: RigidTransform3D<f64, A, B>,
}

impl<A, B> core::fmt::Debug for EuclidRigidTransform3<A, B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EuclidRigidTransform3")
            .field("raw", &self.raw)
            .finish()
    }
}

impl<A, B> Copy for EuclidRigidTransform3<A, B> {}

impl<A, B> Clone for EuclidRigidTransform3<A, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<A, B> EuclidRigidTransform3<A, B> {
    /// Convert a checked [`RigidTransform3`] into a Euclid-backed rigid transform.
    pub fn from_transform(pose: RigidTransform3<A, B>) -> Self {
        let [w, x, y, z] = pose.rotation().into_unframed().quaternion();
        let [tx, ty, tz] = pose
            .translation()
            .into_unframed()
            .into_array()
            .map(Coordinate::into_si);

        Self {
            raw: RigidTransform3D {
                rotation: Rotation3D::unit_quaternion(x, y, z, w),
                translation: Vector3D::new(tx, ty, tz),
            },
        }
    }

    /// Transform a framed 3D point from frame `A` to frame `B`.
    pub fn transform_point(self, point: Point3<A>) -> Point3<B> {
        let [x, y, z] = point
            .coordinates()
            .into_unframed()
            .into_array()
            .map(Coordinate::into_si);
        let result =
            self.raw.rotation.transform_point3d(Point3D::new(x, y, z)) + self.raw.translation;

        Point3::from_coordinates(Vector::from_array(
            [result.x, result.y, result.z].map(thaum::f64::Length::from_si),
        ))
    }

    /// Rotate a framed free vector from frame `A` into frame `B` without translation.
    pub fn transform_vector<Q: Coordinate<Scalar = f64>>(
        self,
        vector: Vector3<Q, A>,
    ) -> Vector3<Q, B> {
        let [x, y, z] = vector.into_unframed().into_array().map(Coordinate::into_si);
        let result = self.raw.rotation.transform_vector3d(Vector3D::new(x, y, z));

        Vector3::from_unframed(Vector::from_array(
            [result.x, result.y, result.z].map(Q::from_si),
        ))
    }

    /// Inverse rigid transform mapping frame `B` back to frame `A`.
    pub fn inverse(self) -> EuclidRigidTransform3<B, A> {
        EuclidRigidTransform3 {
            raw: self.raw.inverse(),
        }
    }

    /// Compose in reading order: apply `self` (`A -> B`), then `next` (`B -> C`).
    pub fn then<C>(self, next: EuclidRigidTransform3<B, C>) -> EuclidRigidTransform3<A, C> {
        EuclidRigidTransform3 {
            raw: self.raw.then(&next.raw),
        }
    }

    /// Import a tagged backend pose. Rechecks its quaternion and SI-meter translation;
    /// backend constructors can create unchecked or non-finite representations.
    ///
    /// # Errors
    ///
    /// Returns [`thaum::RotationError::NonFinite`] if the quaternion or translation is
    /// non-finite, or [`thaum::RotationError::ZeroQuaternion`] if the quaternion has zero norm.
    pub fn try_from_raw(raw: RigidTransform3D<f64, A, B>) -> Result<Self, thaum::RotationError> {
        let r = raw.rotation;
        let t = raw.translation;

        Ok(Self::from_transform(checked_pose(
            [r.r, r.i, r.j, r.k],
            [t.x, t.y, t.z],
        )?))
    }

    /// Extract the underlying `euclid::RigidTransform3D` in SI meters.
    pub fn into_raw(self) -> RigidTransform3D<f64, A, B> {
        self.raw
    }

    /// Convert back into a validated [`RigidTransform3`].
    ///
    /// # Errors
    ///
    /// Returns [`thaum::RotationError::NonFinite`] if the stored quaternion or translation
    /// is non-finite, or [`thaum::RotationError::ZeroQuaternion`] if the quaternion has zero norm.
    pub fn into_transform(self) -> Result<RigidTransform3<A, B>, thaum::RotationError> {
        let r = self.raw.rotation;
        let t = self.raw.translation;

        checked_pose([r.r, r.i, r.j, r.k], [t.x, t.y, t.z])
    }
}
