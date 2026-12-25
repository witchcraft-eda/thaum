use super::{
    Common, FamilyScalar, FrameRotation, LiftFrom, Merge, Point3, VectorValue, kinds,
    representation::check_vector, rotation::OrdinaryGeometry,
};
use core::ops::Mul;
use thaum::family::lift;
use thaum::{
    Vector,
    family::{self, FamilyTypes},
};

/// Proper rigid coordinate transform from A to B: `p_b = R * p_a + t_b`.
/// Translation is expressed in B. Forces and velocities are free vectors: only
/// their components rotate. Moving-frame dynamics require additional terms.
pub struct RigidTransform3<A, B, Q: FamilyTypes = family::f64::Values> {
    rotation: FrameRotation<A, B, Q>,
    translation: Vector<Q::Length, 3, B>,
}
impl<A, B, Q: FamilyTypes> Copy for RigidTransform3<A, B, Q> {}
impl<A, B, Q: FamilyTypes> Clone for RigidTransform3<A, B, Q> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<A, B, Q: FamilyTypes> RigidTransform3<A, B, Q> {
    /// A rotation with zero translation: source and destination origins coincide.
    pub fn from_rotation(rotation: FrameRotation<A, B, Q>) -> Self {
        Self::from_parts(rotation, Point3::<B, Q>::origin().coordinates())
    }
    /// Combine rotation and translation, rejecting non-finite translation components.
    ///
    /// # Errors
    ///
    /// Returns [`thaum::RotationError::NonFinite`] if any translation component or
    /// derivative is non-finite.
    #[allow(clippy::type_complexity)]
    pub fn try_from_parts<L: FamilyScalar<Kind = kinds::Length>>(
        rotation: FrameRotation<A, B, Q>,
        translation: Vector<L, 3, B>,
    ) -> Result<RigidTransform3<A, B, Common<Q, L::Family>>, thaum::RotationError>
    where
        Q: Merge<L::Family>,
    {
        let translation = check_vector(translation.map(lift::<L, Common<Q, L::Family>>))?;
        Ok(RigidTransform3 {
            rotation: rotation.into_family::<Common<Q, L::Family>>(),
            translation,
        })
    }
    /// Combine rotation and translation, retaining derivatives from either.
    pub fn from_parts<L: FamilyScalar<Kind = kinds::Length>>(
        rotation: FrameRotation<A, B, Q>,
        translation: Vector<L, 3, B>,
    ) -> RigidTransform3<A, B, Common<Q, L::Family>>
    where
        Q: Merge<L::Family>,
    {
        RigidTransform3 {
            rotation: rotation.into_family::<Common<Q, L::Family>>(),
            translation: translation.map(lift::<L, Common<Q, L::Family>>),
        }
    }
    pub(super) fn into_family<R: FamilyTypes + LiftFrom<Q>>(self) -> RigidTransform3<A, B, R> {
        RigidTransform3 {
            rotation: self.rotation.into_family(),
            translation: self.translation.map(lift::<_, R>),
        }
    }
    /// Rotational component from frame `A` to frame `B`.
    pub fn rotation(self) -> FrameRotation<A, B, Q> {
        self.rotation
    }

    /// Translation vector expressed in frame `B`.
    pub fn translation(self) -> Vector<Q::Length, 3, B> {
        self.translation
    }

    /// Transform a point. A differentiated pose or point determines the output
    /// family, while ordinary operands contribute zero tangents.
    pub fn transform_point<P: FamilyTypes>(self, point: Point3<A, P>) -> Point3<B, Common<Q, P>>
    where
        Q: Merge<P>,
    {
        let pose = self.into_family::<Common<Q, P>>();
        let point = point.into_family::<Common<Q, P>>();
        Point3::from_origin_displacement(pose.rotation * point.coordinates() + pose.translation)
    }

    /// Checked point application, including all input values, derivatives and
    /// promoted arithmetic results. Frames and quantity kinds remain checked.
    ///
    /// # Errors
    ///
    /// Returns [`thaum::RotationError::NonFinite`] if the translation, point, or
    /// transformed result (including derivatives) is non-finite.
    pub fn try_transform_point<P: FamilyTypes>(
        self,
        point: Point3<A, P>,
    ) -> Result<Point3<B, Common<Q, P>>, thaum::RotationError>
    where
        Q: Merge<P>,
    {
        let pose = self.into_family::<Common<Q, P>>();
        let point = point.into_family::<Common<Q, P>>();
        let translation = check_vector(pose.translation)?;
        let rotated = pose.rotation.try_transform_vector(point.coordinates())?;
        Ok(Point3::from_origin_displacement(check_vector(
            rotated + translation,
        )?))
    }

    /// Re-express components without moving-frame dynamics or translation.
    pub fn transform_vector<V: FamilyScalar>(
        self,
        vector: Vector<V, 3, A>,
    ) -> Vector<VectorValue<Q, V>, 3, B>
    where
        Q: Merge<V::Family>,
    {
        self.rotation * vector
    }

    /// Checked vector application, retaining derivatives in either operand.
    /// Translation is unused and is not validated.
    ///
    /// # Errors
    ///
    /// Returns [`thaum::RotationError::NonFinite`] if `vector` or the rotated
    /// result (including derivatives) is non-finite.
    pub fn try_transform_vector<V: FamilyScalar>(
        self,
        vector: Vector<V, 3, A>,
    ) -> Result<Vector<VectorValue<Q, V>, 3, B>, thaum::RotationError>
    where
        Q: Merge<V::Family>,
    {
        self.rotation.try_transform_vector(vector)
    }

    /// Inverse rigid transform mapping frame `B` back to frame `A`.
    pub fn inverse(self) -> RigidTransform3<B, A, Q> {
        let rotation = self.rotation.inverse();
        RigidTransform3::from_parts(rotation, -(rotation * self.translation))
    }

    /// Invert the transform, rejecting non-finite translation inputs or results,
    /// including derivatives. The inverse translation is `-R^-1 t`.
    ///
    /// # Errors
    ///
    /// Returns [`thaum::RotationError::NonFinite`] if the translation or inverted
    /// translation (including derivatives) is non-finite.
    pub fn try_inverse(self) -> Result<RigidTransform3<B, A, Q>, thaum::RotationError> {
        let rotation = self.rotation.inverse();
        Ok(RigidTransform3::from_parts(
            rotation,
            -rotation.try_transform_vector(self.translation)?,
        ))
    }

    /// Compose in reading order, preserving derivatives in either operand.
    pub fn then<C, P: FamilyTypes>(
        self,
        next: RigidTransform3<B, C, P>,
    ) -> RigidTransform3<A, C, Common<Q, P>>
    where
        Q: Merge<P>,
    {
        next.into_family::<Common<Q, P>>() * self.into_family::<Common<Q, P>>()
    }

    /// Checked reading-order composition, including translation and derivatives.
    ///
    /// # Errors
    ///
    /// Returns [`thaum::RotationError::NonFinite`] or [`thaum::RotationError::ZeroQuaternion`]
    /// if the composed rotation or translation (including derivatives) is invalid or non-finite.
    pub fn try_then<C, P: FamilyTypes>(
        self,
        next: RigidTransform3<B, C, P>,
    ) -> Result<RigidTransform3<A, C, Common<Q, P>>, thaum::RotationError>
    where
        Q: Merge<P>,
    {
        next.into_family::<Common<Q, P>>()
            .try_compose(self.into_family::<Common<Q, P>>())
    }

    /// Checked mathematical composition: applies previous first, then self.
    ///
    /// # Errors
    ///
    /// Returns [`thaum::RotationError::NonFinite`] or [`thaum::RotationError::ZeroQuaternion`]
    /// if the composed rotation or translation (including derivatives) is invalid or non-finite.
    pub fn try_compose<From, P: FamilyTypes>(
        self,
        previous: RigidTransform3<From, A, P>,
    ) -> Result<RigidTransform3<From, B, Common<Q, P>>, thaum::RotationError>
    where
        Q: Merge<P>,
    {
        let left = self.into_family::<Common<Q, P>>();
        let right = previous.into_family::<Common<Q, P>>();
        let rotation = left.rotation.try_compose(right.rotation)?;
        let translation = left
            .try_transform_point(Point3::<A, Common<Q, P>>::from_origin_displacement(
                right.translation,
            ))?
            .coordinates();
        Ok(RigidTransform3::from_parts(rotation, translation))
    }
}

impl<A, B, Q: OrdinaryGeometry> RigidTransform3<A, B, Q> {
    /// Assert the frames of a checked unframed rotation; translation is already framed.
    pub fn new(
        rotation: crate::Rotation3<Q::Scalar>,
        translation: Vector<Q::Length, 3, B>,
    ) -> Self {
        Self::from_parts(FrameRotation::new(rotation), translation)
    }

    /// Interpolate between two rigid transforms via SLERP on rotation and linear
    /// interpolation on translation (`fraction ∈ [0, 1]`).
    ///
    /// # Errors
    ///
    /// Returns [`thaum::RotationError::InvalidFraction`] if `fraction` is outside `[0, 1]`
    /// or NaN, or [`thaum::RotationError::NonFinite`] if any translation or interpolated
    /// component is non-finite.
    pub fn slerp(self, other: Self, fraction: Q::Scalar) -> Result<Self, thaum::RotationError>
    where
        Q::Length: thaum::Coordinate<Scalar = Q::Scalar>,
    {
        use thaum::{Coordinate, RealScalar};
        let rot = self.rotation.slerp(other.rotation, fraction)?;
        let t = fraction.to_f64();
        let a = self.translation.into_array();
        let b = other.translation.into_array();
        let mut out = [Q::Length::from_si(Q::Scalar::from_f64(0.0)); 3];
        for i in 0..3 {
            let av = a[i].into_si().to_f64();
            let bv = b[i].into_si().to_f64();
            if !av.is_finite() || !bv.is_finite() {
                return Err(thaum::RotationError::NonFinite);
            }
            let v = av + t * (bv - av);
            if !v.is_finite() {
                return Err(thaum::RotationError::NonFinite);
            }
            out[i] = Q::Length::from_si(Q::Scalar::from_f64(v));
        }
        Ok(Self {
            rotation: rot,
            translation: Vector::from_array(out).assert_frame(),
        })
    }
}
impl<F, Q: FamilyTypes> RigidTransform3<F, F, Q> {
    /// Translate within one frame without rotating. Cross-frame construction
    /// requires an explicitly asserted rotation, even when its angle is zero.
    pub fn from_translation<L: FamilyScalar<Kind = kinds::Length>>(
        translation: Vector<L, 3, F>,
    ) -> Self
    where
        Q: LiftFrom<L::Family>,
    {
        Self {
            rotation: FrameRotation::identity(),
            translation: translation.map(lift::<L, Q>),
        }
    }
    /// Identity rigid transform within a single frame.
    pub fn identity() -> Self {
        Self::from_rotation(FrameRotation::identity())
    }
}
impl<A, B, Q: FamilyTypes + Merge<P>, P: FamilyTypes> Mul<Point3<A, P>>
    for RigidTransform3<A, B, Q>
{
    type Output = Point3<B, Common<Q, P>>;
    fn mul(self, rhs: Point3<A, P>) -> Self::Output {
        self.transform_point(rhs)
    }
}
impl<A, B, C, Q: FamilyTypes + Merge<P>, P: FamilyTypes> Mul<RigidTransform3<A, B, P>>
    for RigidTransform3<B, C, Q>
{
    type Output = RigidTransform3<A, C, Common<Q, P>>;
    fn mul(self, rhs: RigidTransform3<A, B, P>) -> Self::Output {
        let left = self.into_family::<Common<Q, P>>();
        let right = rhs.into_family::<Common<Q, P>>();
        RigidTransform3::from_parts(
            left.rotation * right.rotation,
            left.rotation * right.translation + left.translation,
        )
    }
}

impl<A, B, Q: FamilyTypes> core::fmt::Debug for RigidTransform3<A, B, Q>
where
    Q::Number: core::fmt::Debug,
    Q::Length: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RigidTransform3")
            .field("rotation", &self.rotation)
            .field("translation", &self.translation)
            .finish()
    }
}
