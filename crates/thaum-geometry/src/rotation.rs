use super::{
    Common, DimensionlessKind, FamilyScalar, LiftFrom, Merge, VectorValue, kinds,
    promotion::{Working, checked_vector, from_working, number as lift_number, rotate, working},
    representation::check_vector,
};
use crate::quaternion;
use core::{marker::PhantomData, ops::Mul};
use thaum::{
    RotationError, Vector,
    family::{self, ConstantRepresentation, FamilyTypes, RepresentationValue, lift},
};

fn number<Q: FamilyTypes>(x: f64) -> Q::Number {
    Q::Number::constant_from_si(x)
}

/// A checked proper rotation from A to B, stored as [w, x, y, z].
/// Static markers add no storage. The quantity family also controls its quaternion
/// representation; differentiated construction and composition retain tangents.
#[repr(transparent)]
pub struct FrameRotation<A, B, Q: FamilyTypes = family::f64::Values> {
    quaternion: [Q::Number; 4],
    frames: PhantomData<fn(A) -> B>,
}
impl<A, B, Q: FamilyTypes> Copy for FrameRotation<A, B, Q> {}
impl<A, B, Q: FamilyTypes> Clone for FrameRotation<A, B, Q> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<A, B, Q: FamilyTypes> FrameRotation<A, B, Q> {
    /// Assert source/destination labels on quaternion input. Normalizes and rejects
    /// zero/non-finite values, including non-finite differentiated components.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if any input or normalized component is
    /// non-finite, or [`RotationError::ZeroQuaternion`] if the quaternion has zero norm.
    pub fn from_quaternion<N: FamilyScalar>(quaternion: [N; 4]) -> Result<Self, RotationError>
    where
        N::Kind: DimensionlessKind,
        Q: LiftFrom<N::Family>,
    {
        let quaternion = quaternion.map(|v| working(lift_number::<N, Q>(v)));
        Self::from_working(quaternion::normalize(
            quaternion,
            RotationError::ZeroQuaternion,
        )?)
    }

    fn from_working(quaternion: [Working<Q>; 4]) -> Result<Self, RotationError> {
        let quaternion = quaternion.map(from_working::<Q::Number>);
        if quaternion.iter().any(|v| !v.finite()) {
            return Err(RotationError::NonFinite);
        }
        Ok(Self {
            quaternion,
            frames: PhantomData,
        })
    }

    #[cfg(feature = "autodiff")]
    pub(crate) fn from_quaternion_raw(quaternion: [Q::Number; 4]) -> Self {
        Self {
            quaternion,
            frames: PhantomData,
        }
    }

    /// Unit quaternion components in `[w, x, y, z]` order.
    pub fn quaternion(self) -> [Q::Number; 4] {
        self.quaternion
    }

    /// Axis is expressed in the destination frame. This constructor asserts the
    /// alignment of source and destination axes before applying the active turn.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `axis`, `angle`, or the resulting
    /// quaternion is non-finite, or [`RotationError::ZeroAxis`] if `axis` is zero.
    pub fn from_axis_angle<N: FamilyScalar, G: FamilyScalar<Kind = kinds::Angle>>(
        axis: Vector<N, 3, B>,
        angle: G,
    ) -> Result<Self, RotationError>
    where
        N::Kind: DimensionlessKind,
        Q: LiftFrom<N::Family>,
        Q: LiftFrom<G::Family>,
    {
        let axis = axis.into_array().map(|v| working(lift_number::<N, Q>(v)));
        let angle = working(lift::<G, Q>(angle));
        Self::from_working(quaternion::from_axis_angle(axis, angle)?)
    }

    /// Assert a rotation vector in the destination frame, with magnitude in radians.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `axis` or the resulting quaternion is
    /// non-finite.
    pub fn from_scaled_axis<G: FamilyScalar<Kind = kinds::Angle>>(
        axis: Vector<G, 3, B>,
    ) -> Result<Self, RotationError>
    where
        Q: LiftFrom<G::Family>,
    {
        let axis = axis.into_array().map(|v| working(lift::<G, Q>(v)));
        Self::from_working(quaternion::from_scaled_axis(axis)?)
    }

    /// Inverse rotation mapping frame `B` back to frame `A`.
    pub fn inverse(self) -> FrameRotation<B, A, Q> {
        FrameRotation {
            quaternion: quaternion::conjugate(self.quaternion),
            frames: PhantomData,
        }
    }

    pub(super) fn into_family<R: FamilyTypes + LiftFrom<Q>>(self) -> FrameRotation<A, B, R> {
        FrameRotation {
            quaternion: self.quaternion.map(lift::<_, R>),
            frames: PhantomData,
        }
    }

    /// Re-express a vector, rejecting non-finite inputs or results. Either
    /// differentiated operand determines the output family; all tangents survive.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `vector` or the rotated output
    /// (including derivatives) is non-finite.
    pub fn try_transform_vector<V: FamilyScalar>(
        self,
        vector: Vector<V, 3, A>,
    ) -> Result<Vector<VectorValue<Q, V>, 3, B>, RotationError>
    where
        Q: Merge<V::Family>,
    {
        let vector = checked_vector::<V, Common<Q, V::Family>, _>(vector)?;
        let rotation = self.into_family::<Common<Q, V::Family>>();
        check_vector(crate::framed(rotate::<Common<Q, V::Family>, _>(
            rotation.quaternion,
            vector.into_array(),
        )?))
    }
    /// Compose in reading order. Use `try_then` to return arithmetic failures.
    pub fn then<C, P: FamilyTypes>(
        self,
        next: FrameRotation<B, C, P>,
    ) -> FrameRotation<A, C, Common<Q, P>>
    where
        Q: Merge<P>,
    {
        self.try_then(next)
            .expect("finite unit quaternion product; use try_then for checked arithmetic")
    }
    /// Checked reading-order composition, preserving derivatives in either operand.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] or [`RotationError::ZeroQuaternion`] if
    /// the quaternion product is non-finite or degenerates to zero norm.
    pub fn try_then<C, P: FamilyTypes>(
        self,
        next: FrameRotation<B, C, P>,
    ) -> Result<FrameRotation<A, C, Common<Q, P>>, RotationError>
    where
        Q: Merge<P>,
    {
        let left = next.into_family::<Common<Q, P>>();
        let right = self.into_family::<Common<Q, P>>();
        FrameRotation::from_working(quaternion::compose(
            left.quaternion.map(working),
            right.quaternion.map(working),
        )?)
    }

    /// Checked mathematical composition: applies previous first, then self.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] or [`RotationError::ZeroQuaternion`] if
    /// the quaternion product is non-finite or degenerates to zero norm.
    pub fn try_compose<From, P: FamilyTypes>(
        self,
        previous: FrameRotation<From, A, P>,
    ) -> Result<FrameRotation<From, B, Common<Q, P>>, RotationError>
    where
        Q: Merge<P>,
    {
        let left = self.into_family::<Common<Q, P>>();
        let right = previous.into_family::<Common<Q, P>>();
        FrameRotation::from_working(quaternion::compose(
            left.quaternion.map(working),
            right.quaternion.map(working),
        )?)
    }

    /// Assert a right-handed turn about the destination frame's x axis.
    /// Source and destination axes are assumed aligned before the turn.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `angle` or the resulting quaternion is non-finite.
    pub fn from_rotation_x<G: FamilyScalar<Kind = kinds::Angle>>(
        angle: G,
    ) -> Result<Self, RotationError>
    where
        Q: LiftFrom<G::Family>,
    {
        let angle = lift::<G, Q>(angle);
        Self::from_coordinate_axis([1.0, 0.0, 0.0], angle)
    }

    /// Assert a right-handed turn about the destination frame's y axis.
    /// Source and destination axes are assumed aligned before the turn.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `angle` or the resulting quaternion is non-finite.
    pub fn from_rotation_y<G: FamilyScalar<Kind = kinds::Angle>>(
        angle: G,
    ) -> Result<Self, RotationError>
    where
        Q: LiftFrom<G::Family>,
    {
        let angle = lift::<G, Q>(angle);
        Self::from_coordinate_axis([0.0, 1.0, 0.0], angle)
    }

    /// Assert a right-handed turn about the destination frame's z axis.
    /// Source and destination axes are assumed aligned before the turn.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `angle` or the resulting quaternion is non-finite.
    pub fn from_rotation_z<G: FamilyScalar<Kind = kinds::Angle>>(
        angle: G,
    ) -> Result<Self, RotationError>
    where
        Q: LiftFrom<G::Family>,
    {
        let angle = lift::<G, Q>(angle);
        Self::from_coordinate_axis([0.0, 0.0, 1.0], angle)
    }
    fn from_coordinate_axis(axis: [f64; 3], angle: Q::Angle) -> Result<Self, RotationError> {
        let axis = axis.map(|v| working(number::<Q>(v)));
        Self::from_working(quaternion::from_axis_angle(axis, working(angle))?)
    }
    /// Shortest rotation vector in the destination frame; local logarithm with a
    /// branch cut at pi. At identity its analytic derivative is retained.
    pub fn scaled_axis(self) -> Vector<Q::Angle, 3, B> {
        let q = quaternion::normalize(self.quaternion.map(working), RotationError::ZeroQuaternion)
            .expect("checked rotation in working precision");
        crate::framed(quaternion::scaled_axis(q).map(from_working::<Q::Angle>))
    }
    /// Right perturbation in the source frame. Fixed rates or durations are
    /// lifted; a differentiated rate or duration also promotes the orientation.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] or [`RotationError::ZeroQuaternion`] if
    /// `omega * dt` or the composed orientation is non-finite or invalid.
    pub fn integrate_body<
        W: FamilyScalar<Kind = kinds::AngularVelocity>,
        T: FamilyScalar<Kind = kinds::Time>,
    >(
        self,
        omega: Vector<W, 3, A>,
        dt: T,
    ) -> Result<IntegratedRotation<A, B, Q, W, T>, RotationError>
    where
        Q: Merge<W::Family>,
        Common<Q, W::Family>: Merge<T::Family>,
    {
        let orientation = self
            .into_family::<Common<Q, W::Family>>()
            .into_family::<super::Integrated<Q, W, T>>();
        let omega = omega
            .map(lift::<W, Common<Q, W::Family>>)
            .map(lift::<_, super::Integrated<Q, W, T>>);
        let dt = lift::<T, super::Integrated<Q, W, T>>(dt);
        orientation.try_compose(
            FrameRotation::<A, A, super::Integrated<Q, W, T>>::from_scaled_axis(omega * dt)?,
        )
    }

    /// Left perturbation in the destination frame, with the same promotion rules.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] or [`RotationError::ZeroQuaternion`] if
    /// `omega * dt` or the composed orientation is non-finite or invalid.
    pub fn integrate_world<
        W: FamilyScalar<Kind = kinds::AngularVelocity>,
        T: FamilyScalar<Kind = kinds::Time>,
    >(
        self,
        omega: Vector<W, 3, B>,
        dt: T,
    ) -> Result<IntegratedRotation<A, B, Q, W, T>, RotationError>
    where
        Q: Merge<W::Family>,
        Common<Q, W::Family>: Merge<T::Family>,
    {
        let orientation = self
            .into_family::<Common<Q, W::Family>>()
            .into_family::<super::Integrated<Q, W, T>>();
        let omega = omega
            .map(lift::<W, Common<Q, W::Family>>)
            .map(lift::<_, super::Integrated<Q, W, T>>);
        let dt = lift::<T, super::Integrated<Q, W, T>>(dt);
        orientation.try_then(
            FrameRotation::<B, B, super::Integrated<Q, W, T>>::from_scaled_axis(omega * dt)?,
        )
    }
}

impl<F, Q: FamilyTypes> FrameRotation<F, F, Q> {
    /// Identity rotation within a single frame.
    pub fn identity() -> Self {
        Self {
            quaternion: [
                number::<Q>(1.0),
                number::<Q>(0.0),
                number::<Q>(0.0),
                number::<Q>(0.0),
            ],
            frames: PhantomData,
        }
    }
}
impl<A, B, C, Q: FamilyTypes + Merge<P>, P: FamilyTypes> Mul<FrameRotation<A, B, P>>
    for FrameRotation<B, C, Q>
{
    type Output = FrameRotation<A, C, Common<Q, P>>;
    fn mul(self, rhs: FrameRotation<A, B, P>) -> Self::Output {
        self.try_compose(rhs)
            .expect("finite unit quaternion product; use try_compose for checked arithmetic")
    }
}
impl<A, B, Q: FamilyTypes + Merge<V::Family>, V: FamilyScalar> Mul<Vector<V, 3, A>>
    for FrameRotation<A, B, Q>
{
    type Output = Vector<VectorValue<Q, V>, 3, B>;
    fn mul(self, rhs: Vector<V, 3, A>) -> Self::Output {
        let rotation = self.into_family::<Common<Q, V::Family>>();
        let vector = rhs.map(lift::<V, Common<Q, V::Family>>);
        crate::framed(
            rotate::<Common<Q, V::Family>, _>(rotation.quaternion, vector.into_array()).expect(
                "finite quaternion arithmetic; use try_transform_vector for checked arithmetic",
            ),
        )
    }
}

/// Ordinary rotation adapter boundary. External backends cannot silently erase
/// a differentiated representation.
#[doc(hidden)]
pub trait OrdinaryGeometry: FamilyTypes {
    type Scalar: thaum::AngleScalar;
    fn lift_rotation(raw: crate::Rotation3<Self::Scalar>) -> [Self::Number; 4];
    fn lower_rotation(q: [Self::Number; 4]) -> crate::Rotation3<Self::Scalar>;
}
macro_rules! ordinary {
    ($p:ident) => {
        impl OrdinaryGeometry for family::$p::Values {
            type Scalar = $p;
            fn lift_rotation(raw: crate::Rotation3<$p>) -> [Self::Number; 4] {
                raw.quaternion().map(thaum::Number::from_inner)
            }
            fn lower_rotation(q: [Self::Number; 4]) -> crate::Rotation3<$p> {
                crate::Rotation3::from_quaternion(q.map(thaum::Number::into_inner))
                    .expect("checked quaternion")
            }
        }
    };
}
ordinary!(f32);
ordinary!(f64);
impl<A, B, Q: OrdinaryGeometry> FrameRotation<A, B, Q> {
    /// Shortest-path spherical interpolation between rotations with the same
    /// source and destination frames. The fraction must be finite and in [0, 1].
    /// Available for ordinary f32/f64 families; uses the ordinary rotation kernel.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::InvalidFraction`] if `fraction` is outside `[0, 1]` or NaN,
    /// or [`RotationError::NonFinite`] if normalization produces non-finite components.
    pub fn slerp(self, other: Self, fraction: Q::Scalar) -> Result<Self, RotationError> {
        Ok(Self::new(
            self.into_unframed()
                .slerp(other.into_unframed(), fraction)?,
        ))
    }

    /// Shortest angular separation in [0, pi], evaluated in the ordinary kernel.
    pub fn angle_to(self, other: Self) -> <Q::Scalar as thaum::AngleScalar>::Angle {
        self.into_unframed().angle_to(other.into_unframed())
    }

    /// Dimensionless `3 × 3` rotation matrix acting on column vectors.
    pub fn to_matrix(self) -> thaum::Matrix<Q::Scalar, 3, 3> {
        self.into_unframed().to_matrix()
    }

    /// Assert frames on a proper orthonormal `3 × 3` rotation matrix.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if any matrix entry is non-finite, or
    /// [`RotationError::ZeroAxis`] if `mat` is not a proper orthonormal matrix.
    pub fn from_matrix(mat: thaum::Matrix<Q::Scalar, 3, 3>) -> Result<Self, RotationError> {
        Ok(Self::new(crate::Rotation3::from_matrix(mat)?))
    }

    /// Shortest-arc rotation aligning direction `from` (in frame `A`) with `to` (in frame `B`).
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if either vector contains non-finite components,
    /// or [`RotationError::ZeroAxis`] if either vector has zero magnitude.
    pub fn rotation_between<V: thaum::Coordinate<Scalar = Q::Scalar>>(
        from: Vector<V, 3, A>,
        to: Vector<V, 3, B>,
    ) -> Result<Self, RotationError> {
        Ok(Self::new(crate::Rotation3::rotation_between(
            from.into_unframed(),
            to.into_unframed(),
        )?))
    }
    /// Assert the frames of an existing checked unframed rotation.
    pub fn new(rotation: crate::Rotation3<Q::Scalar>) -> Self {
        Self {
            quaternion: Q::lift_rotation(rotation),
            frames: PhantomData,
        }
    }
    /// Explicitly discard frame metadata for a numeric backend.
    pub fn into_unframed(self) -> crate::Rotation3<Q::Scalar> {
        Q::lower_rotation(self.quaternion)
    }
}

impl<A, B, Q: OrdinaryGeometry> thaum::ToleranceValue<<Q::Scalar as thaum::AngleScalar>::Angle>
    for FrameRotation<A, B, Q>
{
    fn tolerance_error(
        self,
        expected: Self,
        absolute: <Q::Scalar as thaum::AngleScalar>::Angle,
        relative: Q::Scalar,
    ) -> f64 {
        self.into_unframed()
            .tolerance_error(expected.into_unframed(), absolute, relative)
    }
}

impl<A, B, Q: FamilyTypes> core::fmt::Debug for FrameRotation<A, B, Q>
where
    Q::Number: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FrameRotation")
            .field("quaternion", &self.quaternion)
            .finish()
    }
}

/// Rotation family selected from orientation, angular velocity and duration.
#[doc(hidden)]
pub type IntegratedRotation<A, B, Q, W, T> = FrameRotation<A, B, super::Integrated<Q, W, T>>;
