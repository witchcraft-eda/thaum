use super::{FrameRotation, Point3, RigidTransform3, Rotation3};
use thaum::TimeDerivative;
use thaum::differentiation::PerSecond;
use thaum::state::{BodyUpdate, StepPath, WorldUpdate};
use thaum::{Accumulable, Elementary, Float, Magnitude, SumAlgorithm};
use thaum::{QuantityFamily, QuantitySpace, StateError, StateSpace, Vector, family};

/// Cartesian translation and local angular increment in one explicit frame.
/// For a pose, this is a product chart, not an SE(3) exponential/twist: body
/// translations use the reference orientation, independently of angular change.
pub struct PoseIncrement<F, Q: family::FamilyTypes = family::f64::Values> {
    /// Linear translation increment expressed in frame `F`.
    pub translation: Vector<Q::Length, 3, F>,
    /// Local rotation vector increment expressed in frame `F`.
    pub rotation: Vector<Q::Angle, 3, F>,
}

impl<F, Q: family::FamilyTypes> core::fmt::Debug for PoseIncrement<F, Q>
where
    Q::Length: core::fmt::Debug,
    Q::Angle: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PoseIncrement")
            .field("translation", &self.translation)
            .field("rotation", &self.rotation)
            .finish()
    }
}
impl<F, Q: family::FamilyTypes> Copy for PoseIncrement<F, Q> {}
impl<F, Q: family::FamilyTypes> Clone for PoseIncrement<F, Q> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<F, Q: family::FamilyTypes> PartialEq for PoseIncrement<F, Q>
where
    Q::Length: PartialEq,
    Q::Angle: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.translation == other.translation && self.rotation == other.rotation
    }
}
impl<F, Q: family::FamilyTypes> thaum::Zero for PoseIncrement<F, Q>
where
    Q::Length: thaum::Zero,
    Q::Angle: thaum::Zero,
{
    const ZERO: Self = Self {
        translation: Vector::ZERO,
        rotation: Vector::ZERO,
    };

    #[inline]
    fn is_zero(&self) -> bool {
        self.translation.is_zero() && self.rotation.is_zero()
    }
}

type Rate<D> = <D as TimeDerivative>::Rate;

#[derive(Clone, Copy)]
enum Chart {
    Body,
    World,
}

// For R = R0 exp(u) the body angular velocity is J_r(u) u'. For
// R = exp(u) R0 the world angular velocity is J_l(u) u'. Both Jacobians
// and their inverses have the form I + a [u]x + b [u]x².
fn angular_rate<F: thaum::RealScalar>(
    axis: [F; 3],
    rate: [F; 3],
    chart: Chart,
    inverse: bool,
) -> Option<[F; 3]> {
    fn cross([x, y, z]: [f64; 3], [a, b, c]: [f64; 3]) -> [f64; 3] {
        [y * c - z * b, z * a - x * c, x * b - y * a]
    }
    let u = axis.map(thaum::RealScalar::to_f64);
    let v = rate.map(thaum::RealScalar::to_f64);
    let theta = Float::hypot(Float::hypot(u[0], u[1]), u[2]);
    // Stay on the principal branch used by difference() and dense output.
    if theta > core::f64::consts::PI * (1.0 + 4.0 * F::EPSILON.to_f64()) {
        return None;
    }
    let sign = match chart {
        Chart::Body => -1.0,
        Chart::World => 1.0,
    };
    let t2 = theta * theta;
    let (a, b) = if inverse {
        let half = 0.5 * theta;
        let b = if theta < 0.01 {
            1.0 / 12.0 + t2 * (1.0 / 720.0 + t2 / 30240.0)
        } else {
            (1.0 - half / Elementary::tan(half)) / t2
        };
        (-0.5 * sign, b)
    } else if theta < 0.01 {
        (
            sign * (0.5 - t2 * (1.0 / 24.0 - t2 / 720.0)),
            1.0 / 6.0 - t2 * (1.0 / 120.0 - t2 / 5040.0),
        )
    } else {
        (
            sign * (1.0 - Elementary::cos(theta)) / t2,
            (1.0 - Elementary::sin(theta) / theta) / t2,
        )
    };
    let first = cross(u, v);
    let second = cross(u, first);
    let result = core::array::from_fn(|i| F::from_f64(v[i] + a * first[i] + b * second[i]));
    result.iter().all(|x| x.is_finite()).then_some(result)
}

// A single step reverses by negating its own rotation vector. For two
// stages retain the quaternion sign through composition. The usual shortest
// logarithm would turn a forward 200° into a backward 160°.
fn rotation_history<F: thaum::RealScalar>(
    path: StepPath<[F; 3]>,
    chart: Chart,
) -> Result<[F; 3], StateError> {
    use crate::quaternion;

    let (first, second) = match path {
        StepPath::Endpoints => return Err(StateError::AmbiguousHistory),
        StepPath::Single(axis) => return Ok(axis.map(|v| -v)),
        StepPath::TwoStages { first, second } => (first, second),
    };

    let a = quaternion::from_scaled_axis(first.map(thaum::RealScalar::to_f64))?;
    let b = quaternion::from_scaled_axis(second.map(thaum::RealScalar::to_f64))?;
    let turn = match chart {
        Chart::Body => quaternion::compose(a, b)?,
        Chart::World => quaternion::compose(b, a)?,
    };

    let [w, x, y, z] = turn;
    let axis = if w >= 0. {
        quaternion::scaled_axis(turn)
    } else {
        // At a full turn the axis is undefined. Include both stages'
        // half-turn roundoff allowance and the composition error.
        let norm = Float::hypot(Float::hypot(x, y), z);
        if norm <= 16. * F::EPSILON.to_f64() {
            return Err(StateError::AmbiguousHistory);
        }
        let angle = 2. * Float::atan2(norm, w);
        [x, y, z].map(|v| angle * (v / norm))
    };
    Ok(axis.map(|v| F::from_f64(-v)))
}

macro_rules! rotation_rates {
    ($chart:expr) => {
        fn history_difference(
            self,
            _current: Self,
            path: StepPath<Self::Increment>,
        ) -> Result<Self::Increment, StateError> {
            rotation_history(path.map(|step| step.into_coordinates()), $chart)
                .map(Vector::from_coordinates)
        }

        fn rate_to_chart(
            at: Self::Increment,
            rate: Rate<Self::Increment>,
        ) -> Option<Rate<Self::Increment>> {
            Some(Vector::from_coordinates(angular_rate(
                at.into_coordinates(),
                rate.into_coordinates(),
                $chart,
                true,
            )?))
        }
        fn rate_from_chart(
            at: Self::Increment,
            rate: Rate<Self::Increment>,
        ) -> Option<Rate<Self::Increment>> {
            Some(Vector::from_coordinates(angular_rate(
                at.into_coordinates(),
                rate.into_coordinates(),
                $chart,
                false,
            )?))
        }
    };
}

macro_rules! pose_rates {
    ($chart:expr, $frame:ident, $p:ident) => {
        fn rate_to_chart(
            at: Self::Increment,
            rate: Rate<Self::Increment>,
        ) -> Option<Rate<Self::Increment>> {
            // Body translations are expressed in the frame at the start of the step.
            let mut change = rate.integrated(1.0 * thaum::$p::second);
            change.rotation = Vector::from_coordinates(angular_rate(
                at.rotation.into_coordinates(),
                change.rotation.into_coordinates(),
                $chart,
                true,
            )?);
            if matches!($chart, Chart::Body) {
                let turn = FrameRotation::<$frame, $frame, family::$p::Values>::from_scaled_axis(
                    at.rotation,
                )
                .ok()?;
                change.translation = turn * change.translation;
            }
            Some(PerSecond::over(change, 1.0 * thaum::$p::second))
        }
        fn rate_from_chart(
            at: Self::Increment,
            rate: Rate<Self::Increment>,
        ) -> Option<Rate<Self::Increment>> {
            let mut change = rate.integrated(1.0 * thaum::$p::second);
            change.rotation = Vector::from_coordinates(angular_rate(
                at.rotation.into_coordinates(),
                change.rotation.into_coordinates(),
                $chart,
                false,
            )?);
            if matches!($chart, Chart::Body) {
                let turn = FrameRotation::<$frame, $frame, family::$p::Values>::from_scaled_axis(
                    at.rotation,
                )
                .ok()?;
                change.translation = turn.inverse() * change.translation;
            }
            Some(PerSecond::over(change, 1.0 * thaum::$p::second))
        }
    };
}

macro_rules! ordinary {
    ($p:ident) => {
        impl<A, B> FrameRotation<A, B, family::$p::Values> {
            /// Apply a right angular increment in the source/body frame.
            ///
            /// # Errors
            ///
            /// Returns a [`StateError`] if `increment` or the updated orientation is non-finite.
            pub fn retract_body(
                self,
                increment: Vector<thaum::$p::Angle, 3, A>,
            ) -> Result<Self, StateError> {
                StateSpace::<BodyUpdate>::retract(self, increment)
            }

            /// Apply a left angular increment in the destination/world frame.
            ///
            /// # Errors
            ///
            /// Returns a [`StateError`] if `increment` or the updated orientation is non-finite.
            pub fn retract_world(
                self,
                increment: Vector<thaum::$p::Angle, 3, B>,
            ) -> Result<Self, StateError> {
                StateSpace::<WorldUpdate>::retract(self, increment)
            }

            /// Local source-frame increment at reference that reaches self.
            ///
            /// # Errors
            ///
            /// Returns a [`StateError`] if the relative rotation composition fails or is non-finite.
            pub fn difference_body(
                self,
                reference: Self,
            ) -> Result<Vector<thaum::$p::Angle, 3, A>, StateError> {
                StateSpace::<BodyUpdate>::difference(self, reference)
            }

            /// Local destination-frame increment at reference that reaches self.
            ///
            /// # Errors
            ///
            /// Returns a [`StateError`] if the relative rotation composition fails or is non-finite.
            pub fn difference_world(
                self,
                reference: Self,
            ) -> Result<Vector<thaum::$p::Angle, 3, B>, StateError> {
                StateSpace::<WorldUpdate>::difference(self, reference)
            }
        }
        impl<A, B> RigidTransform3<A, B, family::$p::Values> {
            fn body_translation_difference(
                self,
                reference: Self,
            ) -> Result<Vector<thaum::$p::Length, 3, A>, StateError> {
                let translation = reference.rotation().inverse()
                    * self.translation().difference(reference.translation())?;
                if !translation.is_finite() {
                    return Err(StateError::NonFinite);
                }
                Ok(translation)
            }

            /// Apply source-frame translation and rotation in the local product chart.
            ///
            /// # Errors
            ///
            /// Returns a [`StateError`] if `increment`, the rotated translation, or the
            /// updated pose is non-finite.
            pub fn retract_body(
                self,
                increment: PoseIncrement<A, family::$p::Values>,
            ) -> Result<Self, StateError> {
                StateSpace::<BodyUpdate>::retract(self, increment)
            }

            /// Apply destination-frame translation and rotation in the local product chart.
            ///
            /// # Errors
            ///
            /// Returns a [`StateError`] if `increment` or the updated pose is non-finite.
            pub fn retract_world(
                self,
                increment: PoseIncrement<B, family::$p::Values>,
            ) -> Result<Self, StateError> {
                StateSpace::<WorldUpdate>::retract(self, increment)
            }

            /// Local source-frame increment at reference that reaches self.
            ///
            /// # Errors
            ///
            /// Returns a [`StateError`] if the translation difference or relative rotation
            /// is non-finite.
            pub fn difference_body(
                self,
                reference: Self,
            ) -> Result<PoseIncrement<A, family::$p::Values>, StateError> {
                StateSpace::<BodyUpdate>::difference(self, reference)
            }

            /// Local destination-frame increment at reference that reaches self.
            ///
            /// # Errors
            ///
            /// Returns a [`StateError`] if the translation difference or relative rotation
            /// is non-finite.
            pub fn difference_world(
                self,
                reference: Self,
            ) -> Result<PoseIncrement<B, family::$p::Values>, StateError> {
                StateSpace::<WorldUpdate>::difference(self, reference)
            }
        }
        impl<F> QuantitySpace for PoseIncrement<F, family::$p::Values> {
            type Scalar = $p;
            type Array<T: Copy> = [T; 6];
            const DIMENSION: usize = 6;
            fn splat<T: Copy>(v: T) -> [T; 6] {
                [v; 6]
            }
            fn into_coordinates(self) -> [$p; 6] {
                let t = self.translation.into_coordinates();
                let r = self.rotation.into_coordinates();
                [t[0], t[1], t[2], r[0], r[1], r[2]]
            }
            fn from_coordinates(v: [$p; 6]) -> Self {
                Self {
                    translation: Vector::from_coordinates([v[0], v[1], v[2]]),
                    rotation: Vector::from_coordinates([v[3], v[4], v[5]]),
                }
            }
        }
        impl<F> family::OrdinaryFamily for PoseIncrement<F, family::$p::Values> {
            type Family = family::$p::Values;
        }

        impl<F, Q: QuantityFamily> family::FamilyConstant<Q>
            for PoseIncrement<F, family::$p::Values>
        {
            type Output = PoseIncrement<F, Q>;

            fn lift(self) -> Self::Output {
                PoseIncrement {
                    translation: Q::constant(self.translation),
                    rotation: Q::constant(self.rotation),
                }
            }
        }

        impl<F> family::OrdinaryFamily for Point3<F, family::$p::Values> {
            type Family = family::$p::Values;
        }

        impl<F, Q: QuantityFamily> family::FamilyConstant<Q> for Point3<F, family::$p::Values> {
            type Output = Point3<F, Q>;

            fn lift(self) -> Self::Output {
                Point3::from_origin_displacement(Q::constant(self.coordinates()))
            }
        }

        impl<A, B> family::OrdinaryFamily for FrameRotation<A, B, family::$p::Values> {
            type Family = family::$p::Values;
        }

        impl<A, B, Q: QuantityFamily> family::FamilyConstant<Q>
            for FrameRotation<A, B, family::$p::Values>
        {
            type Output = FrameRotation<A, B, Q>;

            fn lift(self) -> Self::Output {
                FrameRotation::from_quaternion(self.quaternion().map(Q::constant))
                    .expect("constant checked rotation")
            }
        }

        impl<A, B> family::OrdinaryFamily for RigidTransform3<A, B, family::$p::Values> {
            type Family = family::$p::Values;
        }

        impl<A, B, Q: QuantityFamily> family::FamilyConstant<Q>
            for RigidTransform3<A, B, family::$p::Values>
        {
            type Output = RigidTransform3<A, B, Q>;

            fn lift(self) -> Self::Output {
                RigidTransform3::from_parts(
                    Q::constant(self.rotation()),
                    Q::constant(self.translation()),
                )
            }
        }

        impl family::OrdinaryFamily for Rotation3<$p> {
            type Family = family::$p::Values;
        }

        impl Rotation3<$p> {
            /// Apply a right angular increment in the source/body frame.
            ///
            /// # Errors
            ///
            /// Returns a [`StateError`] if `self`, `increment`, or the updated orientation
            /// is non-finite.
            pub fn retract_body(
                self,
                increment: Vector<thaum::$p::Angle, 3>,
            ) -> Result<Self, StateError> {
                StateSpace::<BodyUpdate>::retract(self, increment)
            }

            /// Apply a left angular increment in the destination/world frame.
            ///
            /// # Errors
            ///
            /// Returns a [`StateError`] if `self`, `increment`, or the updated orientation
            /// is non-finite.
            pub fn retract_world(
                self,
                increment: Vector<thaum::$p::Angle, 3>,
            ) -> Result<Self, StateError> {
                StateSpace::<WorldUpdate>::retract(self, increment)
            }

            /// Local source-frame increment at `reference` that reaches `self`.
            ///
            /// # Errors
            ///
            /// Returns a [`StateError`] if either orientation is non-finite or the relative
            /// rotation composition fails.
            pub fn difference_body(
                self,
                reference: Self,
            ) -> Result<Vector<thaum::$p::Angle, 3>, StateError> {
                StateSpace::<BodyUpdate>::difference(self, reference)
            }

            /// Local destination-frame increment at `reference` that reaches `self`.
            ///
            /// # Errors
            ///
            /// Returns a [`StateError`] if either orientation is non-finite or the relative
            /// rotation composition fails.
            pub fn difference_world(
                self,
                reference: Self,
            ) -> Result<Vector<thaum::$p::Angle, 3>, StateError> {
                StateSpace::<WorldUpdate>::difference(self, reference)
            }
        }

        impl StateSpace<BodyUpdate> for Rotation3<$p> {
            type Increment = Vector<thaum::$p::Angle, 3>;
            rotation_rates!(Chart::Body);

            fn retract(self, d: Self::Increment) -> Result<Self, StateError> {
                if !StateSpace::<BodyUpdate>::is_finite(self) {
                    return Err(StateError::NonFinite);
                }

                let base =
                    FrameRotation::<thaum::Unframed, thaum::Unframed, family::$p::Values>::new(
                        self,
                    );

                Ok(StateSpace::<BodyUpdate>::retract(base, d)?.into_unframed())
            }

            fn difference(self, reference: Self) -> Result<Self::Increment, StateError> {
                if !StateSpace::<BodyUpdate>::is_finite(self)
                    || !StateSpace::<BodyUpdate>::is_finite(reference)
                {
                    return Err(StateError::NonFinite);
                }

                if self.quaternion() == reference.quaternion() {
                    return Ok(Vector::from_coordinates([0.; 3]));
                }

                let current =
                    FrameRotation::<thaum::Unframed, thaum::Unframed, family::$p::Values>::new(
                        self,
                    );
                let base =
                    FrameRotation::<thaum::Unframed, thaum::Unframed, family::$p::Values>::new(
                        reference,
                    );

                StateSpace::<BodyUpdate>::difference(current, base)
            }

            fn is_finite(self) -> bool {
                self.quaternion().iter().all(|c| c.is_finite())
            }

            fn error_reference(
                self,
                _next: Self,
                step_increment: Self::Increment,
            ) -> Self::Increment {
                let mut coords = step_increment.into_coordinates();
                for c in &mut coords {
                    *c = Magnitude::abs(*c).max(1.0);
                }
                Self::Increment::from_coordinates(coords)
            }
        }

        impl StateSpace<WorldUpdate> for Rotation3<$p> {
            type Increment = Vector<thaum::$p::Angle, 3>;
            rotation_rates!(Chart::World);

            fn retract(self, d: Self::Increment) -> Result<Self, StateError> {
                if !StateSpace::<WorldUpdate>::is_finite(self) {
                    return Err(StateError::NonFinite);
                }

                let base =
                    FrameRotation::<thaum::Unframed, thaum::Unframed, family::$p::Values>::new(
                        self,
                    );

                Ok(StateSpace::<WorldUpdate>::retract(base, d)?.into_unframed())
            }

            fn difference(self, reference: Self) -> Result<Self::Increment, StateError> {
                if !StateSpace::<WorldUpdate>::is_finite(self)
                    || !StateSpace::<WorldUpdate>::is_finite(reference)
                {
                    return Err(StateError::NonFinite);
                }

                if self.quaternion() == reference.quaternion() {
                    return Ok(Vector::from_coordinates([0.; 3]));
                }

                let current =
                    FrameRotation::<thaum::Unframed, thaum::Unframed, family::$p::Values>::new(
                        self,
                    );
                let base =
                    FrameRotation::<thaum::Unframed, thaum::Unframed, family::$p::Values>::new(
                        reference,
                    );

                StateSpace::<WorldUpdate>::difference(current, base)
            }

            fn is_finite(self) -> bool {
                self.quaternion().iter().all(|c| c.is_finite())
            }

            fn error_reference(
                self,
                _next: Self,
                step_increment: Self::Increment,
            ) -> Self::Increment {
                let mut coords = step_increment.into_coordinates();
                for c in &mut coords {
                    *c = Magnitude::abs(*c).max(1.0);
                }
                Self::Increment::from_coordinates(coords)
            }
        }

        impl<F> thaum::AffineState for Point3<F, family::$p::Values> {
            fn displacement(self) -> Self::Increment {
                self.coordinates()
            }

            fn try_from_origin(value: Self::Increment) -> Result<Self, StateError> {
                Ok(Self::from_origin_displacement(
                    thaum::AffineState::try_from_origin(value)?,
                ))
            }
        }

        impl<F> StateSpace for Point3<F, family::$p::Values> {
            type Increment = Vector<thaum::$p::Length, 3, F>;

            fn chart_origin(self) -> Self::Increment {
                self.coordinates()
            }

            fn chart_state(self, coordinates: Self::Increment) -> Result<Self, StateError> {
                thaum::AffineState::try_from_origin(coordinates)
            }

            fn retract(self, d: Self::Increment) -> Result<Self, StateError> {
                Ok(Self::from_origin_displacement(
                    self.coordinates().retract(d)?,
                ))
            }
            fn difference(self, reference: Self) -> Result<Self::Increment, StateError> {
                self.coordinates().difference(reference.coordinates())
            }
            fn is_finite(self) -> bool {
                self.coordinates().is_finite()
            }
            fn error_reference(
                self,
                next: Self,
                step_increment: Self::Increment,
            ) -> Self::Increment {
                self.coordinates()
                    .error_reference(next.coordinates(), step_increment)
            }
        }
        impl<A, B> StateSpace<BodyUpdate> for FrameRotation<A, B, family::$p::Values> {
            type Increment = Vector<thaum::$p::Angle, 3, A>;
            rotation_rates!(Chart::Body);
            fn retract(self, d: Self::Increment) -> Result<Self, StateError> {
                Ok(self.try_compose(
                    FrameRotation::<A, A, family::$p::Values>::from_scaled_axis(d)?,
                )?)
            }
            fn difference(self, reference: Self) -> Result<Self::Increment, StateError> {
                if !StateSpace::<BodyUpdate>::is_finite(self)
                    || !StateSpace::<BodyUpdate>::is_finite(reference)
                {
                    return Err(StateError::NonFinite);
                }

                if self.quaternion() == reference.quaternion() {
                    return Ok(Vector::from_coordinates([0.; 3]));
                }

                Ok(reference.inverse().try_compose(self)?.scaled_axis())
            }
            fn is_finite(self) -> bool {
                self.quaternion().iter().all(|c| c.is_finite())
            }
            fn error_reference(
                self,
                _next: Self,
                step_increment: Self::Increment,
            ) -> Self::Increment {
                let mut coords = step_increment.into_coordinates();
                for c in &mut coords {
                    *c = Magnitude::abs(*c).max(1.0);
                }
                Self::Increment::from_coordinates(coords)
            }
        }
        impl<A, B> StateSpace<WorldUpdate> for FrameRotation<A, B, family::$p::Values> {
            type Increment = Vector<thaum::$p::Angle, 3, B>;
            rotation_rates!(Chart::World);
            fn retract(self, d: Self::Increment) -> Result<Self, StateError> {
                Ok(
                    self.try_then(FrameRotation::<B, B, family::$p::Values>::from_scaled_axis(
                        d,
                    )?)?,
                )
            }
            fn difference(self, reference: Self) -> Result<Self::Increment, StateError> {
                if !StateSpace::<WorldUpdate>::is_finite(self)
                    || !StateSpace::<WorldUpdate>::is_finite(reference)
                {
                    return Err(StateError::NonFinite);
                }

                if self.quaternion() == reference.quaternion() {
                    return Ok(Vector::from_coordinates([0.; 3]));
                }

                Ok(self.try_compose(reference.inverse())?.scaled_axis())
            }
            fn is_finite(self) -> bool {
                self.quaternion().iter().all(|c| c.is_finite())
            }
            fn error_reference(
                self,
                _next: Self,
                step_increment: Self::Increment,
            ) -> Self::Increment {
                let mut coords = step_increment.into_coordinates();
                for c in &mut coords {
                    *c = Magnitude::abs(*c).max(1.0);
                }
                Self::Increment::from_coordinates(coords)
            }
        }
        impl<A, B> StateSpace<BodyUpdate> for RigidTransform3<A, B, family::$p::Values> {
            type Increment = PoseIncrement<A, family::$p::Values>;
            pose_rates!(Chart::Body, A, $p);
            fn history_difference(
                self,
                current: Self,
                path: StepPath<Self::Increment>,
            ) -> Result<Self::Increment, StateError> {
                Ok(PoseIncrement {
                    translation: self.body_translation_difference(current)?,
                    rotation: StateSpace::<BodyUpdate>::history_difference(
                        self.rotation(),
                        current.rotation(),
                        path.map(|step| step.rotation),
                    )?,
                })
            }

            fn retract(self, d: Self::Increment) -> Result<Self, StateError> {
                if !d.into_coordinates().iter().all(|v| v.is_finite()) {
                    return Err(StateError::NonFinite);
                }
                let t = self
                    .translation()
                    .retract(self.rotation() * d.translation)?;
                Ok(Self::from_parts(
                    StateSpace::<BodyUpdate>::retract(self.rotation(), d.rotation)?,
                    t,
                ))
            }
            fn difference(self, reference: Self) -> Result<Self::Increment, StateError> {
                Ok(PoseIncrement {
                    translation: self.body_translation_difference(reference)?,
                    rotation: StateSpace::<BodyUpdate>::difference(
                        self.rotation(),
                        reference.rotation(),
                    )?,
                })
            }

            fn error_reference(self, next: Self, step: Self::Increment) -> Self::Increment {
                let local = self.rotation().inverse();
                let start = local * self.translation();
                let end = local * next.translation();
                PoseIncrement {
                    translation: start.error_reference(end, step.translation),
                    rotation: StateSpace::<BodyUpdate>::error_reference(
                        self.rotation(),
                        next.rotation(),
                        step.rotation,
                    ),
                }
            }

            fn is_finite(self) -> bool {
                StateSpace::<BodyUpdate>::is_finite(self.rotation())
                    && self.translation().is_finite()
            }
        }
        impl<A, B> StateSpace<WorldUpdate> for RigidTransform3<A, B, family::$p::Values> {
            type Increment = PoseIncrement<B, family::$p::Values>;
            pose_rates!(Chart::World, B, $p);
            fn history_difference(
                self,
                current: Self,
                path: StepPath<Self::Increment>,
            ) -> Result<Self::Increment, StateError> {
                Ok(PoseIncrement {
                    translation: self.translation().difference(current.translation())?,
                    rotation: StateSpace::<WorldUpdate>::history_difference(
                        self.rotation(),
                        current.rotation(),
                        path.map(|step| step.rotation),
                    )?,
                })
            }

            fn retract(self, d: Self::Increment) -> Result<Self, StateError> {
                let t = self.translation().retract(d.translation)?;
                Ok(Self::from_parts(
                    StateSpace::<WorldUpdate>::retract(self.rotation(), d.rotation)?,
                    t,
                ))
            }
            fn difference(self, reference: Self) -> Result<Self::Increment, StateError> {
                Ok(PoseIncrement {
                    translation: self.translation().difference(reference.translation())?,
                    rotation: StateSpace::<WorldUpdate>::difference(
                        self.rotation(),
                        reference.rotation(),
                    )?,
                })
            }

            fn error_reference(self, next: Self, step: Self::Increment) -> Self::Increment {
                let start = self.translation();
                let end = next.translation();
                PoseIncrement {
                    translation: start.error_reference(end, step.translation),
                    rotation: StateSpace::<WorldUpdate>::error_reference(
                        self.rotation(),
                        next.rotation(),
                        step.rotation,
                    ),
                }
            }

            fn is_finite(self) -> bool {
                StateSpace::<BodyUpdate>::is_finite(self.rotation())
                    && self.translation().is_finite()
            }
        }
    };
}
ordinary!(f32);
ordinary!(f64);

impl<F, Q: family::FamilyTypes> thaum::TimeDerivative for PoseIncrement<F, Q> {
    type Rate = thaum::differentiation::PerSecond<Self>;
    type Time = Q::Time;
}

impl<F, Q: family::FamilyTypes> core::ops::Add for PoseIncrement<F, Q> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            translation: self.translation + rhs.translation,
            rotation: self.rotation + rhs.rotation,
        }
    }
}
impl<F, Q: family::FamilyTypes> core::ops::Sub for PoseIncrement<F, Q> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            translation: self.translation - rhs.translation,
            rotation: self.rotation - rhs.rotation,
        }
    }
}
impl<F, Q: family::FamilyTypes> core::ops::Neg for PoseIncrement<F, Q> {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            translation: -self.translation,
            rotation: -self.rotation,
        }
    }
}
impl<F, Q: family::FamilyTypes> core::ops::AddAssign for PoseIncrement<F, Q> {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl<F, Q: family::FamilyTypes> core::ops::SubAssign for PoseIncrement<F, Q> {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}
impl<F, Q, N> core::ops::Mul<N> for PoseIncrement<F, Q>
where
    Q: family::FamilyTypes,
    N: thaum::VectorFactor,
    Q::Length: core::ops::Mul<N, Output = Q::Length>,
    Q::Angle: core::ops::Mul<N, Output = Q::Angle>,
{
    type Output = Self;
    fn mul(self, rhs: N) -> Self {
        Self {
            translation: self.translation * rhs,
            rotation: self.rotation * rhs,
        }
    }
}
impl<F, Q, N> core::ops::Div<N> for PoseIncrement<F, Q>
where
    Q: family::FamilyTypes,
    N: thaum::VectorFactor,
    Q::Length: core::ops::Div<N, Output = Q::Length>,
    Q::Angle: core::ops::Div<N, Output = Q::Angle>,
{
    type Output = Self;
    fn div(self, rhs: N) -> Self {
        Self {
            translation: self.translation / rhs,
            rotation: self.rotation / rhs,
        }
    }
}

impl<F, Q: family::FamilyTypes> Accumulable for PoseIncrement<F, Q> {
    type Total = Self;
    type State<A: SumAlgorithm> = (
        <Vector<Q::Length, 3, F> as Accumulable>::State<A>,
        <Vector<Q::Angle, 3, F> as Accumulable>::State<A>,
    );

    fn start<A: SumAlgorithm>() -> Self::State<A> {
        (
            <Vector<Q::Length, 3, F>>::start::<A>(),
            <Vector<Q::Angle, 3, F>>::start::<A>(),
        )
    }

    fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>) {
        self.translation.accumulate::<A>(&mut state.0);
        self.rotation.accumulate::<A>(&mut state.1);
    }

    fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
        <Vector<Q::Length, 3, F>>::merge::<A>(&mut state.0, other.0);
        <Vector<Q::Angle, 3, F>>::merge::<A>(&mut state.1, other.1);
    }

    fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self {
        let translation = <Vector<Q::Length, 3, F>>::finish::<A>(state.0);
        let rotation = <Vector<Q::Angle, 3, F>>::finish::<A>(state.1);
        Self {
            translation,
            rotation,
        }
    }
}

impl<F, Q: family::FamilyTypes> core::iter::Sum for PoseIncrement<F, Q> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        thaum::SumExt::sum_with::<thaum::Neumaier>(iter)
    }
}

impl<'a, F, Q: family::FamilyTypes> core::iter::Sum<&'a Self> for PoseIncrement<F, Q> {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().sum()
    }
}
