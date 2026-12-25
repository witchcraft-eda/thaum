//! The nalgebra adapter retains frame checks:
//! ```compile_fail
//! use thaum_geometry::{backends::NalgebraRigidTransform3, FramePoints, RigidTransform3};
//! use thaum::f64::*;
//!
//! struct Body; struct World; impl Frame for World {}
//! let pose = NalgebraRigidTransform3::from_transform(RigidTransform3::<Body, Body>::identity());
//! let _ = pose.transform_point(World::point([1., 0., 0.] * meter));
//! ```

use ::nalgebra::{
    Isometry3, Point3 as RawPoint3, Quaternion, Translation3, UnitQuaternion, Vector3 as RawVector3,
};
use core::marker::PhantomData;

use crate::{Point3, RigidTransform3};
use thaum::{Coordinate, Vector, Vector3};

use super::checked_pose;

/// Nalgebra's native isometry has no source/destination tags; this owns those.
pub struct NalgebraRigidTransform3<A, B> {
    raw: Isometry3<f64>,
    frames: PhantomData<fn(A) -> B>,
}

impl<A, B> core::fmt::Debug for NalgebraRigidTransform3<A, B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NalgebraRigidTransform3")
            .field("raw", &self.raw)
            .finish()
    }
}

impl<A, B> Copy for NalgebraRigidTransform3<A, B> {}

impl<A, B> Clone for NalgebraRigidTransform3<A, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<A, B> NalgebraRigidTransform3<A, B> {
    /// Convert a checked [`RigidTransform3`] into a nalgebra-backed rigid transform.
    pub fn from_transform(pose: RigidTransform3<A, B>) -> Self {
        let [w, x, y, z] = pose.rotation().into_unframed().quaternion();
        let [tx, ty, tz] = pose
            .translation()
            .into_unframed()
            .into_array()
            .map(Coordinate::into_si);

        Self {
            raw: Isometry3::from_parts(
                Translation3::new(tx, ty, tz),
                UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z)),
            ),
            frames: PhantomData,
        }
    }

    /// Transform a framed 3D point from frame `A` to frame `B`.
    pub fn transform_point(self, point: Point3<A>) -> Point3<B> {
        let [x, y, z] = point
            .coordinates()
            .into_unframed()
            .into_array()
            .map(Coordinate::into_si);
        let result = self.raw.transform_point(&RawPoint3::new(x, y, z));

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
        let result = self.raw.transform_vector(&RawVector3::new(x, y, z));

        Vector3::from_unframed(Vector::from_array(
            [result.x, result.y, result.z].map(Q::from_si),
        ))
    }

    /// Inverse rigid transform mapping frame `B` back to frame `A`.
    pub fn inverse(self) -> NalgebraRigidTransform3<B, A> {
        NalgebraRigidTransform3 {
            raw: self.raw.inverse(),
            frames: PhantomData,
        }
    }

    /// Compose in reading order: apply `self` (`A -> B`), then `next` (`B -> C`).
    pub fn then<C>(self, next: NalgebraRigidTransform3<B, C>) -> NalgebraRigidTransform3<A, C> {
        NalgebraRigidTransform3 {
            raw: next.raw * self.raw,
            frames: PhantomData,
        }
    }

    /// Explicitly assert source/destination labels on an untagged backend pose.
    /// Translation is SI meters. Revalidates and normalizes the quaternion.
    ///
    /// # Errors
    ///
    /// Returns [`thaum::RotationError::NonFinite`] if the quaternion or translation is
    /// non-finite, or [`thaum::RotationError::ZeroQuaternion`] if the quaternion has zero norm.
    pub fn try_from_raw_assert_frames(raw: Isometry3<f64>) -> Result<Self, thaum::RotationError> {
        let r = raw.rotation.quaternion();
        let t = raw.translation.vector;

        Ok(Self::from_transform(checked_pose(
            [r.w, r.i, r.j, r.k],
            [t.x, t.y, t.z],
        )?))
    }

    /// Explicitly discard the static frames at a backend boundary.
    pub fn into_raw(self) -> Isometry3<f64> {
        self.raw
    }

    /// Convert back into a validated [`RigidTransform3`].
    ///
    /// # Errors
    ///
    /// Returns [`thaum::RotationError::NonFinite`] if the stored quaternion or translation
    /// is non-finite, or [`thaum::RotationError::ZeroQuaternion`] if the quaternion has zero norm.
    pub fn into_transform(self) -> Result<RigidTransform3<A, B>, thaum::RotationError> {
        let r = self.raw.rotation.quaternion();
        let t = self.raw.translation.vector;

        checked_pose([r.w, r.i, r.j, r.k], [t.x, t.y, t.z])
    }
}
