use super::{
    DimensionlessKind, FrameRotation, Point3, PoseIncrement, RigidTransform3, Rotation3,
    VectorValue, quaternion,
};
use core::ops::Mul;
use thaum::{
    AngleScalar, Coordinate, Number, RealScalar, RotationError, Unframed, Vector,
    differentiation::{DifferentiableSpace, DifferentiableState, Dual, SeededSpace, SeededState},
    family::{self, FamilyScalar, LiftFrom, Merge, kinds},
    state::{BodyUpdate, WorldUpdate},
};

/// First-order differentiated unframed 3D active rotation stored as a dual unit quaternion.
///
/// Produced by seeding a [`Rotation3`] in either the [`BodyUpdate`] or [`WorldUpdate`] chart.
/// Supports composition, inversion, vector rotation, and conversion to an unframed
/// [`FrameRotation`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct DualRotation3<F: AngleScalar> {
    quaternion: [Dual<F, F>; 4],
}

impl<F: AngleScalar> DualRotation3<F> {
    /// Identity (zero-angle) rotation with zero derivatives.
    pub fn identity() -> Self {
        let zero = F::from_f64(0.0);

        Self {
            quaternion: [
                Dual::new(F::from_f64(1.0), zero),
                Dual::new(zero, zero),
                Dual::new(zero, zero),
                Dual::new(zero, zero),
            ],
        }
    }

    /// Lift an ordinary [`Rotation3`] into a differentiated rotation with zero tangents.
    pub fn constant(rotation: Rotation3<F>) -> Self {
        let zero = F::from_f64(0.0);

        Self {
            quaternion: rotation.quaternion().map(|c| Dual::new(c, zero)),
        }
    }

    /// Dual unit quaternion components in `[w, x, y, z]` order.
    pub fn quaternion(self) -> [Dual<F, F>; 4] {
        self.quaternion
    }

    /// Inverse (conjugate) differentiated rotation.
    pub fn inverse(self) -> Self {
        Self {
            quaternion: quaternion::conjugate(self.quaternion),
        }
    }
}

impl<F: AngleScalar> From<Rotation3<F>> for DualRotation3<F> {
    fn from(rotation: Rotation3<F>) -> Self {
        Self::constant(rotation)
    }
}

fn seed_body_quaternion<F: RealScalar>(q: [F; 4], direction: [F; 3]) -> [Dual<F, F>; 4] {
    let q0 = q.map(RealScalar::to_f64);
    let [dx, dy, dz] = direction.map(RealScalar::to_f64);
    let q_dot = quaternion::product(q0, [0.0, dx, dy, dz]).map(|v| 0.5 * v);

    core::array::from_fn(|i| Dual::new(q[i], F::from_f64(q_dot[i])))
}

fn seed_world_quaternion<F: RealScalar>(q: [F; 4], direction: [F; 3]) -> [Dual<F, F>; 4] {
    let q0 = q.map(RealScalar::to_f64);
    let [dx, dy, dz] = direction.map(RealScalar::to_f64);
    let q_dot = quaternion::product([0.0, dx, dy, dz], q0).map(|v| 0.5 * v);

    core::array::from_fn(|i| Dual::new(q[i], F::from_f64(q_dot[i])))
}

fn split_body_quaternion<F: RealScalar>(q: [Dual<F, F>; 4]) -> ([F; 4], [F; 3]) {
    let primal = q.map(|c| c.value);
    let q0 = primal.map(RealScalar::to_f64);
    let q_dot = q.map(|c| c.tangent.to_f64());
    let [_, tx, ty, tz] = quaternion::product(quaternion::conjugate(q0), q_dot);

    (primal, [tx, ty, tz].map(|v| F::from_f64(2.0 * v)))
}

fn split_world_quaternion<F: RealScalar>(q: [Dual<F, F>; 4]) -> ([F; 4], [F; 3]) {
    let primal = q.map(|c| c.value);
    let q0 = primal.map(RealScalar::to_f64);
    let q_dot = q.map(|c| c.tangent.to_f64());
    let [_, tx, ty, tz] = quaternion::product(q_dot, quaternion::conjugate(q0));

    (primal, [tx, ty, tz].map(|v| F::from_f64(2.0 * v)))
}

macro_rules! ordinary {
    ($p:ident) => {
        impl<F> DifferentiableState for Point3<F, family::$p::Values> {
            type Seeded = Point3<F, family::$p::Perturbations>;

            fn seed_state(self, direction: Vector<thaum::$p::Length, 3, F>) -> Self::Seeded {
                Point3::from_origin_displacement(self.coordinates().seed(direction))
            }
        }

        impl<F> SeededState for Point3<F, family::$p::Perturbations> {
            type Values = Point3<F, family::$p::Values>;

            fn split_state(self) -> (Self::Values, Vector<thaum::$p::Length, 3, F>) {
                let (value, tangent) = self.coordinates().split();

                (Point3::from_origin_displacement(value), tangent)
            }
        }

        impl<F> DifferentiableSpace for PoseIncrement<F, family::$p::Values> {
            type Seeded = PoseIncrement<F, family::$p::Perturbations>;

            fn seed(self, direction: Self) -> Self::Seeded {
                PoseIncrement {
                    translation: self.translation.seed(direction.translation),
                    rotation: self.rotation.seed(direction.rotation),
                }
            }
        }

        impl<F> SeededSpace for PoseIncrement<F, family::$p::Perturbations> {
            type Values = PoseIncrement<F, family::$p::Values>;

            fn split(self) -> (Self::Values, Self::Values) {
                let (t_val, t_tan) = self.translation.split();
                let (r_val, r_tan) = self.rotation.split();

                (
                    PoseIncrement {
                        translation: t_val,
                        rotation: r_val,
                    },
                    PoseIncrement {
                        translation: t_tan,
                        rotation: r_tan,
                    },
                )
            }
        }

        impl<A, B> DifferentiableState<BodyUpdate> for FrameRotation<A, B, family::$p::Values> {
            type Seeded = FrameRotation<A, B, family::$p::Perturbations>;

            fn seed_state(self, direction: Vector<thaum::$p::Angle, 3, A>) -> Self::Seeded {
                let q = self.quaternion().map(Number::into_inner);
                let dir = direction.into_array().map(Coordinate::into_si);
                let seeded = seed_body_quaternion(q, dir).map(Number::from_inner);

                FrameRotation::from_quaternion_raw(seeded)
            }
        }

        impl<A, B> SeededState<BodyUpdate> for FrameRotation<A, B, family::$p::Perturbations> {
            type Values = FrameRotation<A, B, family::$p::Values>;

            fn split_state(self) -> (Self::Values, Vector<thaum::$p::Angle, 3, A>) {
                let q = self.quaternion().map(Number::into_inner);
                let (primal, tangent) = split_body_quaternion(q);

                (
                    FrameRotation::from_quaternion_raw(primal.map(Number::from_inner)),
                    crate::framed(tangent.map(thaum::$p::Angle::from_si)),
                )
            }
        }

        impl<A, B> DifferentiableState<WorldUpdate> for FrameRotation<A, B, family::$p::Values> {
            type Seeded = FrameRotation<A, B, family::$p::Perturbations>;

            fn seed_state(self, direction: Vector<thaum::$p::Angle, 3, B>) -> Self::Seeded {
                let q = self.quaternion().map(Number::into_inner);
                let dir = direction.into_array().map(Coordinate::into_si);
                let seeded = seed_world_quaternion(q, dir).map(Number::from_inner);

                FrameRotation::from_quaternion_raw(seeded)
            }
        }

        impl<A, B> SeededState<WorldUpdate> for FrameRotation<A, B, family::$p::Perturbations> {
            type Values = FrameRotation<A, B, family::$p::Values>;

            fn split_state(self) -> (Self::Values, Vector<thaum::$p::Angle, 3, B>) {
                let q = self.quaternion().map(Number::into_inner);
                let (primal, tangent) = split_world_quaternion(q);

                (
                    FrameRotation::from_quaternion_raw(primal.map(Number::from_inner)),
                    crate::framed(tangent.map(thaum::$p::Angle::from_si)),
                )
            }
        }

        impl<A, B> DifferentiableState<BodyUpdate> for RigidTransform3<A, B, family::$p::Values> {
            type Seeded = RigidTransform3<A, B, family::$p::Perturbations>;

            fn seed_state(self, direction: PoseIncrement<A, family::$p::Values>) -> Self::Seeded {
                let rotation = DifferentiableState::<BodyUpdate>::seed_state(
                    self.rotation(),
                    direction.rotation,
                );
                let translation_tangent = self
                    .rotation()
                    .try_transform_vector(direction.translation)
                    .unwrap_or_else(|_| crate::framed([thaum::$p::Length::from_si(<$p>::NAN); 3]));
                let translation = self.translation().seed(translation_tangent);

                RigidTransform3::from_parts(rotation, translation)
            }
        }

        impl<A, B> SeededState<BodyUpdate> for RigidTransform3<A, B, family::$p::Perturbations> {
            type Values = RigidTransform3<A, B, family::$p::Values>;

            fn split_state(self) -> (Self::Values, PoseIncrement<A, family::$p::Values>) {
                let (rotation_val, rotation_tan) =
                    SeededState::<BodyUpdate>::split_state(self.rotation());
                let (translation_val, translation_tan_b) = self.translation().split();
                let translation_tan_a = rotation_val
                    .inverse()
                    .try_transform_vector(translation_tan_b)
                    .unwrap_or_else(|_| crate::framed([thaum::$p::Length::from_si(<$p>::NAN); 3]));

                (
                    RigidTransform3::from_parts(rotation_val, translation_val),
                    PoseIncrement {
                        translation: translation_tan_a,
                        rotation: rotation_tan,
                    },
                )
            }
        }

        impl<A, B> DifferentiableState<WorldUpdate> for RigidTransform3<A, B, family::$p::Values> {
            type Seeded = RigidTransform3<A, B, family::$p::Perturbations>;

            fn seed_state(self, direction: PoseIncrement<B, family::$p::Values>) -> Self::Seeded {
                let rotation = DifferentiableState::<WorldUpdate>::seed_state(
                    self.rotation(),
                    direction.rotation,
                );
                let translation = self.translation().seed(direction.translation);

                RigidTransform3::from_parts(rotation, translation)
            }
        }

        impl<A, B> SeededState<WorldUpdate> for RigidTransform3<A, B, family::$p::Perturbations> {
            type Values = RigidTransform3<A, B, family::$p::Values>;

            fn split_state(self) -> (Self::Values, PoseIncrement<B, family::$p::Values>) {
                let (rotation_val, rotation_tan) =
                    SeededState::<WorldUpdate>::split_state(self.rotation());
                let (translation_val, translation_tan) = self.translation().split();

                (
                    RigidTransform3::from_parts(rotation_val, translation_val),
                    PoseIncrement {
                        translation: translation_tan,
                        rotation: rotation_tan,
                    },
                )
            }
        }

        impl DualRotation3<$p> {
            /// View this differentiated rotation as an unframed [`FrameRotation`].
            pub fn as_frame_rotation(
                self,
            ) -> FrameRotation<Unframed, Unframed, family::$p::Perturbations> {
                FrameRotation::from_quaternion_raw(self.quaternion.map(Number::from_inner))
            }

            /// Wrap an unframed differentiated [`FrameRotation`] as a [`DualRotation3`].
            pub fn from_frame_rotation(
                rotation: FrameRotation<Unframed, Unframed, family::$p::Perturbations>,
            ) -> Self {
                Self {
                    quaternion: rotation.quaternion().map(Number::into_inner),
                }
            }

            /// Construct a differentiated rotation by normalizing a `[w, x, y, z]` dual quaternion.
            ///
            /// # Errors
            ///
            /// Returns [`RotationError::NonFinite`] if any value or tangent is non-finite, or
            /// [`RotationError::ZeroQuaternion`] if the quaternion has zero norm.
            pub fn from_quaternion(quaternion: [Dual<$p, $p>; 4]) -> Result<Self, RotationError> {
                FrameRotation::<Unframed, Unframed, family::$p::Perturbations>::from_quaternion(
                    quaternion,
                )
                .map(Self::from_frame_rotation)
            }

            /// Construct a differentiated rotation from an axis and angle, retaining derivatives
            /// from either operand.
            ///
            /// # Errors
            ///
            /// Returns [`RotationError::NonFinite`] if `axis`, `angle`, or the resulting
            /// quaternion is non-finite, or [`RotationError::ZeroAxis`] if `axis` has zero norm.
            pub fn from_axis_angle<N: FamilyScalar, G: FamilyScalar<Kind = kinds::Angle>>(
                axis: Vector<N, 3>,
                angle: G,
            ) -> Result<Self, RotationError>
            where
                N::Kind: DimensionlessKind,
                family::$p::Perturbations: LiftFrom<N::Family> + LiftFrom<G::Family>,
            {
                FrameRotation::<Unframed, Unframed, family::$p::Perturbations>::from_axis_angle(
                    axis, angle,
                )
                .map(Self::from_frame_rotation)
            }

            /// Construct a differentiated rotation from a rotation vector (axis times angle).
            ///
            /// # Errors
            ///
            /// Returns [`RotationError::NonFinite`] if `axis` or the resulting quaternion
            /// (including derivatives) is non-finite.
            pub fn from_scaled_axis<G: FamilyScalar<Kind = kinds::Angle>>(
                axis: Vector<G, 3>,
            ) -> Result<Self, RotationError>
            where
                family::$p::Perturbations: LiftFrom<G::Family>,
            {
                FrameRotation::<Unframed, Unframed, family::$p::Perturbations>::from_scaled_axis(
                    axis,
                )
                .map(Self::from_frame_rotation)
            }

            /// Right-handed active turn about the x axis, retaining angle derivatives.
            ///
            /// # Errors
            ///
            /// Returns [`RotationError::NonFinite`] if `angle` or the resulting quaternion is
            /// non-finite.
            pub fn from_rotation_x<G: FamilyScalar<Kind = kinds::Angle>>(
                angle: G,
            ) -> Result<Self, RotationError>
            where
                family::$p::Perturbations: LiftFrom<G::Family>,
            {
                FrameRotation::<Unframed, Unframed, family::$p::Perturbations>::from_rotation_x(
                    angle,
                )
                .map(Self::from_frame_rotation)
            }

            /// Right-handed active turn about the y axis, retaining angle derivatives.
            ///
            /// # Errors
            ///
            /// Returns [`RotationError::NonFinite`] if `angle` or the resulting quaternion is
            /// non-finite.
            pub fn from_rotation_y<G: FamilyScalar<Kind = kinds::Angle>>(
                angle: G,
            ) -> Result<Self, RotationError>
            where
                family::$p::Perturbations: LiftFrom<G::Family>,
            {
                FrameRotation::<Unframed, Unframed, family::$p::Perturbations>::from_rotation_y(
                    angle,
                )
                .map(Self::from_frame_rotation)
            }

            /// Right-handed active turn about the z axis, retaining angle derivatives.
            ///
            /// # Errors
            ///
            /// Returns [`RotationError::NonFinite`] if `angle` or the resulting quaternion is
            /// non-finite.
            pub fn from_rotation_z<G: FamilyScalar<Kind = kinds::Angle>>(
                angle: G,
            ) -> Result<Self, RotationError>
            where
                family::$p::Perturbations: LiftFrom<G::Family>,
            {
                FrameRotation::<Unframed, Unframed, family::$p::Perturbations>::from_rotation_z(
                    angle,
                )
                .map(Self::from_frame_rotation)
            }

            /// Shortest rotation vector (local logarithm) retaining first-order derivatives,
            /// including at identity.
            pub fn scaled_axis(self) -> Vector<Dual<thaum::$p::Angle, thaum::$p::Angle>, 3> {
                self.as_frame_rotation().scaled_axis()
            }

            /// Rotate an unframed 3D vector, propagating derivatives from both the rotation
            /// and the vector.
            pub fn rotate<V: FamilyScalar>(
                self,
                vector: Vector<V, 3>,
            ) -> Vector<VectorValue<family::$p::Perturbations, V>, 3>
            where
                family::$p::Perturbations: Merge<V::Family>,
            {
                self.as_frame_rotation() * vector
            }

            /// Checked vector rotation, rejecting non-finite inputs or results (including
            /// derivatives).
            ///
            /// # Errors
            ///
            /// Returns [`RotationError::NonFinite`] if `vector`, this rotation, or the rotated
            /// result (including derivatives) is non-finite.
            pub fn try_rotate<V: FamilyScalar>(
                self,
                vector: Vector<V, 3>,
            ) -> Result<Vector<VectorValue<family::$p::Perturbations, V>, 3>, RotationError>
            where
                family::$p::Perturbations: Merge<V::Family>,
            {
                self.as_frame_rotation().try_transform_vector(vector)
            }

            /// Compose in reading order: apply `self`, then `next` (`next * self`).
            pub fn then(self, next: Self) -> Self {
                Self::from_frame_rotation(self.as_frame_rotation().then(next.as_frame_rotation()))
            }

            /// Checked reading-order composition: apply `self`, then `next`.
            ///
            /// # Errors
            ///
            /// Returns [`RotationError::NonFinite`] or [`RotationError::ZeroQuaternion`] if
            /// the quaternion product is non-finite or degenerates to zero norm.
            pub fn try_then(self, next: Self) -> Result<Self, RotationError> {
                self.as_frame_rotation()
                    .try_then(next.as_frame_rotation())
                    .map(Self::from_frame_rotation)
            }

            /// Checked mathematical composition: apply `previous` first, then `self`.
            ///
            /// # Errors
            ///
            /// Returns [`RotationError::NonFinite`] or [`RotationError::ZeroQuaternion`] if
            /// the quaternion product is non-finite or degenerates to zero norm.
            pub fn try_compose(self, previous: Self) -> Result<Self, RotationError> {
                self.as_frame_rotation()
                    .try_compose(previous.as_frame_rotation())
                    .map(Self::from_frame_rotation)
            }
        }

        impl Mul for DualRotation3<$p> {
            type Output = Self;

            fn mul(self, rhs: Self) -> Self {
                Self::from_frame_rotation(self.as_frame_rotation() * rhs.as_frame_rotation())
            }
        }

        impl Mul<Rotation3<$p>> for DualRotation3<$p> {
            type Output = Self;

            fn mul(self, rhs: Rotation3<$p>) -> Self {
                self * Self::constant(rhs)
            }
        }

        impl Mul<DualRotation3<$p>> for Rotation3<$p> {
            type Output = DualRotation3<$p>;

            fn mul(self, rhs: DualRotation3<$p>) -> DualRotation3<$p> {
                DualRotation3::constant(self) * rhs
            }
        }

        impl<V: FamilyScalar> Mul<Vector<V, 3>> for DualRotation3<$p>
        where
            family::$p::Perturbations: Merge<V::Family>,
        {
            type Output = Vector<VectorValue<family::$p::Perturbations, V>, 3>;

            fn mul(self, rhs: Vector<V, 3>) -> Self::Output {
                self.rotate(rhs)
            }
        }

        impl DifferentiableState<BodyUpdate> for Rotation3<$p> {
            type Seeded = DualRotation3<$p>;

            fn seed_state(self, direction: Vector<thaum::$p::Angle, 3>) -> Self::Seeded {
                let dir = direction.into_array().map(Coordinate::into_si);

                DualRotation3 {
                    quaternion: seed_body_quaternion(self.quaternion(), dir),
                }
            }
        }

        impl SeededState<BodyUpdate> for DualRotation3<$p> {
            type Values = Rotation3<$p>;

            fn split_state(self) -> (Self::Values, Vector<thaum::$p::Angle, 3>) {
                let (primal, tangent) = split_body_quaternion(self.quaternion);

                (
                    Rotation3::from_quaternion_raw(primal),
                    Vector::from_array(tangent.map(thaum::$p::Angle::from_si)),
                )
            }
        }

        impl DifferentiableState<WorldUpdate> for Rotation3<$p> {
            type Seeded = DualRotation3<$p>;

            fn seed_state(self, direction: Vector<thaum::$p::Angle, 3>) -> Self::Seeded {
                let dir = direction.into_array().map(Coordinate::into_si);

                DualRotation3 {
                    quaternion: seed_world_quaternion(self.quaternion(), dir),
                }
            }
        }

        impl SeededState<WorldUpdate> for DualRotation3<$p> {
            type Values = Rotation3<$p>;

            fn split_state(self) -> (Self::Values, Vector<thaum::$p::Angle, 3>) {
                let (primal, tangent) = split_world_quaternion(self.quaternion);

                (
                    Rotation3::from_quaternion_raw(primal),
                    Vector::from_array(tangent.map(thaum::$p::Angle::from_si)),
                )
            }
        }
    };
}
ordinary!(f32);
ordinary!(f64);
