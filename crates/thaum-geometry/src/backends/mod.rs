//! Optional f64 adapters with the same typed public boundary as the owned API.
//! Backend numeric point coordinates and translations are always SI meters.
//! Vector coordinates use the canonical SI scale of their own quantity kind.
//!
//! Enable `euclid` or `nalgebra` independently to select an adapter.

use crate::RigidTransform3;
use thaum::{Coordinate, Vector};

#[cfg(feature = "euclid")]
mod euclid;
#[cfg(feature = "nalgebra")]
mod nalgebra;

#[cfg(feature = "euclid")]
pub use euclid::EuclidRigidTransform3;
#[cfg(feature = "nalgebra")]
pub use nalgebra::NalgebraRigidTransform3;

fn checked_pose<A, B>(
    q: [f64; 4],
    t: [f64; 3],
) -> Result<RigidTransform3<A, B>, thaum::RotationError> {
    if !t.iter().all(|v| v.is_finite()) {
        return Err(thaum::RotationError::NonFinite);
    }

    Ok(RigidTransform3::new(
        crate::Rotation3::from_quaternion(q)?,
        Vector::from_array(t.map(thaum::f64::Length::from_si)).assert_frame(),
    ))
}
