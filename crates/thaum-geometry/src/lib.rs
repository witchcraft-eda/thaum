#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![forbid(unsafe_code)]
//! Frame-safe length points and proper rigid transforms. Rotations are active,
//! right-handed, and act on column vectors. `b * a` applies a first, then b.
//! Re-expressing velocity components does not compute motion in a moving frame.
//!
//! ## Spatial Mechanics and Dual-Quaternion Frame Safety
//!
//! Spatial power pairings and dual-quaternion compositions enforce matching
//! frames at compile time:
//!
//! ```
//! use thaum_geometry::f64::*;
//!
//! struct Body;
//! impl Frame for Body {}
//! struct World;
//! impl Frame for World {}
//! struct Camera;
//! impl Frame for Camera {}
//!
//! let wrench = SpatialForce::<Body>::new(
//!     Body::vector([10.0, 0.0, 0.0] * newton),
//!     Body::vector([0.0, 2.0, 0.0] * newton_meter),
//! );
//! let twist = SpatialVelocity::<Body>::new(
//!     Body::vector([3.0, 0.0, 0.0] * meter / second),
//!     Body::vector([0.0, 5.0, 0.0] * radian / second),
//! );
//! assert_eq!(wrench.power(twist), 40.0 * watt);
//!
//! let dq_bw = DualQuaternion::<Body, World>::from_rigid_transform(
//!     RigidTransform3::from_rotation(FrameRotation::new(Rotation3::identity())),
//! )?;
//! let dq_wc = DualQuaternion::<World, Camera>::from_rigid_transform(
//!     RigidTransform3::from_rotation(FrameRotation::new(Rotation3::identity())),
//! )?;
//! let _dq_bc: DualQuaternion<Body, Camera> = dq_wc * dq_bw;
//! # Ok::<(), thaum_geometry::RotationError>(())
//! ```
//!
//! Spatial power pairing rejects mismatched frames:
//!
//! ```compile_fail
//! use thaum_geometry::f64::*;
//!
//! struct FrameA;
//! impl Frame for FrameA {}
//! struct FrameB;
//! impl Frame for FrameB {}
//!
//! let wrench = SpatialForce::<FrameA>::new(
//!     FrameA::vector([10.0, 0.0, 0.0] * newton),
//!     FrameA::vector([0.0, 2.0, 0.0] * newton_meter),
//! );
//! let twist = SpatialVelocity::<FrameB>::new(
//!     FrameB::vector([3.0, 0.0, 0.0] * meter / second),
//!     FrameB::vector([0.0, 5.0, 0.0] * radian / second),
//! );
//! let _ = wrench.power(twist);
//! ```
//!
//! Dual-quaternion composition rejects non-adjoining frames:
//!
//! ```compile_fail
//! use thaum_geometry::f64::*;
//!
//! struct A;
//! struct B;
//! struct C;
//! struct D;
//!
//! let dq_ab = DualQuaternion::<A, B>::from_rigid_transform(
//!     RigidTransform3::from_rotation(FrameRotation::new(Rotation3::identity())),
//! )
//! .unwrap();
//! let dq_cd = DualQuaternion::<C, D>::from_rigid_transform(
//!     RigidTransform3::from_rotation(FrameRotation::new(Rotation3::identity())),
//! )
//! .unwrap();
//! let _ = dq_ab * dq_cd;
//! ```

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(all(test, not(feature = "std")))]
extern crate std;

mod promotion;
mod representation;
#[doc(hidden)]
pub use promotion::DimensionlessKind;
use thaum::family::{Common, FamilyScalar, LiftFrom, Merge, Repr, kinds};

/// Representation selected by a rotation and a vector's family.
#[doc(hidden)]
pub type VectorValue<Q, V> = Repr<V, Common<Q, <V as FamilyScalar>::Family>>;
/// Representation selected by orientation, angular velocity and duration.
#[doc(hidden)]
pub type Integrated<Q, W, T> =
    Common<Common<Q, <W as FamilyScalar>::Family>, <T as FamilyScalar>::Family>;

#[cfg(feature = "alloc")]
mod frame_tree;
mod planar;
mod point;
mod pose;
mod quaternion;
mod rotation;
mod se3;
mod spatial;
mod unframed;
#[cfg(feature = "alloc")]
pub use frame_tree::{FrameId, FrameTree, FrameTreeError};
pub use planar::{Aabb2, FrameRotation2, Point2, Rect2, RigidTransform2, Rotation2};
pub use point::{Point3, SpatialLength};
pub use pose::RigidTransform3;
#[doc(hidden)]
pub use rotation::IntegratedRotation;
pub use rotation::{FrameRotation, OrdinaryGeometry};
pub use se3::{DualQuaternion, Se3Geodesic, Se3Twist, So3Geodesic, se3_bch, so3_bch};
#[cfg(feature = "alloc")]
pub use se3::{Se3CubicSpline, So3CubicSpline};
pub use spatial::{SpatialForce, SpatialVelocity};
pub use thaum::RotationError;
pub use unframed::Rotation3;

mod state;
pub use state::PoseIncrement;

#[cfg(feature = "autodiff")]
mod differentiation;
#[cfg(feature = "autodiff")]
pub use differentiation::DualRotation3;

#[cfg(any(feature = "euclid", feature = "nalgebra"))]
pub mod backends;

#[cfg(all(doctest, feature = "autodiff", feature = "serde"))]
#[doc = include_str!("contracts.md")]
mod contracts {}

fn framed<V, const N: usize, F>(values: [V; N]) -> thaum::Vector<V, N, F> {
    thaum::Vector::from_array(values).assert_frame()
}

/// Adds point construction to every [`thaum::Frame`].
pub trait FramePoints: thaum::Frame {
    /// Assert length coordinates measured from this frame's origin. Accepts a
    /// typed array or an unframed vector; already framed values remain rejected.
    fn point<L: SpatialLength>(
        coordinates: impl Into<thaum::Vector<L, 3>>,
    ) -> Point3<Self, L::Family> {
        Point3 {
            coordinates: coordinates.into().assert_frame(),
        }
    }
}
impl<F: thaum::Frame> FramePoints for F {}

macro_rules! precision {
    ($p:ident) => {
        pub use crate::FramePoints;
        pub use thaum::$p::*;
        #[doc = concat!("Unframed 2D active rotation using `", stringify!($p), "`.")]
        pub type Rotation2 = crate::Rotation2<$p>;
        #[doc = concat!("Frame-checked 2D active rotation using `", stringify!($p), "`.")]
        pub type FrameRotation2<A, B> = crate::FrameRotation2<A, B, $p>;
        #[doc = concat!("Frame-checked 2D rigid transform defaulting to `", stringify!($p), "` lengths.")]
        pub type RigidTransform2<A, B, Q = Length> = crate::RigidTransform2<A, B, Q, $p>;
        #[doc = concat!("2D point defaulting to `", stringify!($p), "` lengths.")]
        pub type Point2<Q = Length, F = ()> = crate::Point2<Q, F>;
        #[doc = concat!("Axis-aligned 2D rectangle defaulting to `", stringify!($p), "` lengths.")]
        pub type Rect2<Q = Length, F = ()> = crate::Rect2<Q, F>;
        #[doc = concat!("Axis-aligned 2D bounding box defaulting to `", stringify!($p), "` lengths.")]
        pub type Aabb2<Q = Length, F = ()> = crate::Aabb2<Q, F>;
        #[doc = concat!("Unframed 3D active rotation using `", stringify!($p), "`.")]
        pub type Rotation3 = crate::Rotation3<$p>;
        #[cfg(feature = "autodiff")]
        #[doc = concat!("Differentiated unframed 3D active rotation using `", stringify!($p), "`.")]
        pub type DualRotation3 = crate::DualRotation3<$p>;
        crate::unframed::rotation_integration!($p);
        #[doc = concat!("Framed 3D length point defaulting to `", stringify!($p), "` values.")]
        pub type Point3<F, Q = thaum::family::$p::Values> = crate::Point3<F, Q>;
        #[doc = concat!("Framed 3D pose increment defaulting to `", stringify!($p), "` values.")]
        pub type PoseIncrement<F, Q = thaum::family::$p::Values> = crate::PoseIncrement<F, Q>;
        #[doc = concat!("Frame-checked 3D active rotation defaulting to `", stringify!($p), "` values.")]
        pub type FrameRotation<A, B, Q = thaum::family::$p::Values> = crate::FrameRotation<A, B, Q>;
        #[doc = concat!("Frame-checked 3D rigid transform defaulting to `", stringify!($p), "` values.")]
        pub type RigidTransform3<A, B, Q = thaum::family::$p::Values> =
            crate::RigidTransform3<A, B, Q>;
    };
}

/// Double-precision quantities and framed geometry.
pub mod f64 {
    precision!(f64);

    pub use crate::{
        DualQuaternion, Se3Geodesic, Se3Twist, So3Geodesic, SpatialForce, SpatialVelocity, se3_bch,
        so3_bch,
    };
    #[cfg(feature = "alloc")]
    pub use crate::{FrameId, FrameTree, FrameTreeError, Se3CubicSpline, So3CubicSpline};
}

/// Single-precision quantities and framed geometry.
pub mod f32 {
    precision!(f32);
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}
