//! 2D points, axis-aligned rectangles (`Rect2` / `Aabb2`), 2D rotations (`Rotation2`,
//! `FrameRotation2`), and 2D rigid transforms (`RigidTransform2`).
//!
//! `Point2<Q, F>` and `Rect2<Q, F>` work seamlessly with both floating-point typed
//! lengths (`thaum::f64::Length`, `thaum::f32::Length`) and integer fixed-point DBU
//! quantities (`thaum::Quantity<thaum::kinds::Length, i64>`, `i32`, `i64`), unifying
//! rectilinear layout geometry, DRC spacing boxes, and floating-point 2D kinematics.

use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use core::ops::{Add, AddAssign, Mul, Sub, SubAssign};

use thaum::{
    AngleScalar, Coordinate, DbuScale, Elementary, Float, Magnitude, Matrix, RealScalar,
    RotationError, Rounding, Vector, Zero,
};

/// A 2D point with coordinates of type `Q` in frame `F` (default `()` for unframed).
///
/// Unlike [`Vector<Q, 2, F>`], subtracting two points produces a displacement vector
/// (`Point2 - Point2 -> Vector<Q, 2, F>`), and adding a displacement translates the point
/// (`Point2 + Vector<Q, 2, F> -> Point2`).
#[repr(C)]
pub struct Point2<Q, F = ()> {
    /// Horizontal coordinate.
    pub x: Q,
    /// Vertical coordinate.
    pub y: Q,
    frame: PhantomData<fn() -> F>,
}

impl<Q: Copy, F> Copy for Point2<Q, F> {}

impl<Q: Clone, F> Clone for Point2<Q, F> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            x: self.x.clone(),
            y: self.y.clone(),
            frame: PhantomData,
        }
    }
}

impl<Q: PartialEq, F> PartialEq for Point2<Q, F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.x == other.x && self.y == other.y
    }
}

impl<Q: Eq, F> Eq for Point2<Q, F> {}

impl<Q: Hash, F> Hash for Point2<Q, F> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.x.hash(state);
        self.y.hash(state);
    }
}

impl<Q: fmt::Debug, F> fmt::Debug for Point2<Q, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Point2")
            .field("x", &self.x)
            .field("y", &self.y)
            .finish()
    }
}

impl<Q, F> Point2<Q, F> {
    /// Construct a 2D point from `x` and `y` coordinates.
    #[inline]
    pub const fn new(x: Q, y: Q) -> Self {
        Self {
            x,
            y,
            frame: PhantomData,
        }
    }

    /// Return the origin point `(0, 0)` in frame `F`.
    #[inline]
    pub fn origin() -> Self
    where
        Q: Zero,
    {
        Self::new(Q::zero(), Q::zero())
    }

    /// Construct a point from a `[x, y]` coordinate array.
    #[inline]
    pub fn from_array([x, y]: [Q; 2]) -> Self {
        Self::new(x, y)
    }

    /// Extract the coordinates as `[x, y]`.
    #[inline]
    pub fn into_array(self) -> [Q; 2] {
        [self.x, self.y]
    }

    /// Interpret a displacement from the frame origin as a point.
    #[inline]
    pub fn from_origin_displacement(v: Vector<Q, 2, F>) -> Self
    where
        Q: Copy,
    {
        Self::from_array(v.into_array())
    }

    /// Return the displacement vector from the frame origin to this point.
    #[inline]
    pub fn coordinates(self) -> Vector<Q, 2, F>
    where
        Q: Copy,
    {
        Vector::from_array([self.x, self.y]).assert_frame()
    }

    /// Tag an unframed point with frame `G`.
    #[inline]
    pub fn assert_frame<G>(self) -> Point2<Q, G> {
        Point2::new(self.x, self.y)
    }

    /// Discard frame tag.
    #[inline]
    pub fn unframed(self) -> Point2<Q, ()> {
        Point2::new(self.x, self.y)
    }

    /// Transform both coordinates with `f`, preserving the frame marker.
    #[inline]
    pub fn map<R>(self, mut f: impl FnMut(Q) -> R) -> Point2<R, F> {
        Point2::new(f(self.x), f(self.y))
    }
}

impl<Q: Copy + Sub<Output = Q>, F> Point2<Q, F> {
    /// Euclidean distance between two floating-point points in the same frame.
    #[inline]
    pub fn distance(self, other: Self) -> Q
    where
        Q: Coordinate,
        Q::Scalar: RealScalar,
    {
        let dx = (self.x - other.x).into_si().to_f64();
        let dy = (self.y - other.y).into_si().to_f64();
        Q::from_si(Q::Scalar::from_f64(Float::hypot(dx, dy)))
    }
}

impl<Q: Copy + Add<Output = Q>, F> Add<Vector<Q, 2, F>> for Point2<Q, F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Vector<Q, 2, F>) -> Self {
        let [dx, dy] = rhs.into_array();
        Self::new(self.x + dx, self.y + dy)
    }
}

impl<Q: Copy + AddAssign, F> AddAssign<Vector<Q, 2, F>> for Point2<Q, F> {
    #[inline]
    fn add_assign(&mut self, rhs: Vector<Q, 2, F>) {
        let [dx, dy] = rhs.into_array();
        self.x += dx;
        self.y += dy;
    }
}

impl<Q: Copy + Sub<Output = Q>, F> Sub<Vector<Q, 2, F>> for Point2<Q, F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Vector<Q, 2, F>) -> Self {
        let [dx, dy] = rhs.into_array();
        Self::new(self.x - dx, self.y - dy)
    }
}

impl<Q: Copy + SubAssign, F> SubAssign<Vector<Q, 2, F>> for Point2<Q, F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Vector<Q, 2, F>) {
        let [dx, dy] = rhs.into_array();
        self.x -= dx;
        self.y -= dy;
    }
}

impl<Q: Copy + Sub<Output = Q>, F> Sub for Point2<Q, F> {
    type Output = Vector<Q, 2, F>;

    #[inline]
    fn sub(self, rhs: Self) -> Vector<Q, 2, F> {
        Vector::from_array([self.x - rhs.x, self.y - rhs.y]).assert_frame()
    }
}

impl<F> Point2<thaum::Quantity<thaum::kinds::Length, i64>, F> {
    /// Convert an integer DBU point to floating-point [`thaum::f64::Length`] coordinates.
    #[inline]
    pub fn to_length_point(self, scale: DbuScale) -> Point2<thaum::f64::Length, F> {
        Point2::new(scale.to_quantity(self.x), scale.to_quantity(self.y))
    }

    /// Snap a floating-point [`thaum::f64::Length`] point to the nearest integer DBU grid point.
    #[inline]
    pub fn from_length_point_round(
        p: Point2<thaum::f64::Length, F>,
        scale: DbuScale,
    ) -> Option<Self> {
        Some(Self::new(
            scale.try_from_quantity(p.x, Rounding::Nearest).ok()?,
            scale.try_from_quantity(p.y, Rounding::Nearest).ok()?,
        ))
    }
}

/// Axis-aligned 2D rectangle `[min.x, max.x] × [min.y, max.y]` with `min <= max`
/// enforced at construction.
///
/// Works with both floating-point typed lengths (`Rect2<Length>`) and exact integer
/// DBU coordinates (`Rect2<Quantity<Length, i64>>`, `Rect2<i64>`, `Rect2<i32>`).
#[repr(C)]
pub struct Rect2<Q, F = ()> {
    min: Point2<Q, F>,
    max: Point2<Q, F>,
}

/// Alias for [`Rect2`] matching common bounding-box terminology.
pub type Aabb2<Q, F = ()> = Rect2<Q, F>;

impl<Q: Copy, F> Copy for Rect2<Q, F> {}

impl<Q: Clone, F> Clone for Rect2<Q, F> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            min: self.min.clone(),
            max: self.max.clone(),
        }
    }
}

impl<Q: PartialEq, F> PartialEq for Rect2<Q, F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.min == other.min && self.max == other.max
    }
}

impl<Q: Eq, F> Eq for Rect2<Q, F> {}

impl<Q: Hash, F> Hash for Rect2<Q, F> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.min.hash(state);
        self.max.hash(state);
    }
}

impl<Q: fmt::Debug, F> fmt::Debug for Rect2<Q, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Rect2")
            .field("min", &self.min)
            .field("max", &self.max)
            .finish()
    }
}

fn partial_min<Q: PartialOrd + Copy>(a: Q, b: Q) -> Option<Q> {
    if a <= b {
        Some(a)
    } else if b < a {
        Some(b)
    } else {
        None
    }
}

fn partial_max<Q: PartialOrd + Copy>(a: Q, b: Q) -> Option<Q> {
    if a >= b {
        Some(a)
    } else if b > a {
        Some(b)
    } else {
        None
    }
}

impl<Q: Copy + PartialOrd, F> Rect2<Q, F> {
    /// Construct a rectangle requiring `min.x <= max.x` and `min.y <= max.y`
    /// (rejects reversed or NaN bounds).
    #[inline]
    pub fn new(min: Point2<Q, F>, max: Point2<Q, F>) -> Option<Self> {
        (min.x <= max.x && min.y <= max.y).then_some(Self { min, max })
    }

    /// Construct a rectangle from any two opposite corners, ordering `min` and `max`.
    /// Returns `None` if any coordinate is unordered (e.g. NaN).
    #[inline]
    pub fn from_corners(a: Point2<Q, F>, b: Point2<Q, F>) -> Option<Self> {
        let min_x = partial_min(a.x, b.x)?;
        let max_x = partial_max(a.x, b.x)?;
        let min_y = partial_min(a.y, b.y)?;
        let max_y = partial_max(a.y, b.y)?;
        Some(Self {
            min: Point2::new(min_x, min_y),
            max: Point2::new(max_x, max_y),
        })
    }

    /// Construct from `(x, y)` origin and non-negative `(width, height)`.
    #[inline]
    pub fn from_xywh(x: Q, y: Q, width: Q, height: Q) -> Option<Self>
    where
        Q: Add<Output = Q>,
    {
        Self::new(Point2::new(x, y), Point2::new(x + width, y + height))
    }

    /// Construct a degenerate single-point bounding box.
    #[inline]
    pub fn from_point(p: Point2<Q, F>) -> Option<Self> {
        Self::new(p, p)
    }

    /// Smallest axis-aligned bounding box containing every point in `points`.
    pub fn from_points(points: impl IntoIterator<Item = Point2<Q, F>>) -> Option<Self> {
        let mut iter = points.into_iter();
        let first = iter.next()?;
        let mut rect = Self::from_point(first)?;
        for p in iter {
            rect = rect.include_point(p)?;
        }
        Some(rect)
    }

    /// Lower-left corner `(min.x, min.y)`.
    #[inline]
    pub const fn min(self) -> Point2<Q, F> {
        self.min
    }

    /// Upper-right corner `(max.x, max.y)`.
    #[inline]
    pub const fn max(self) -> Point2<Q, F> {
        self.max
    }

    /// Minimum `x` coordinate.
    #[inline]
    pub const fn min_x(self) -> Q {
        self.min.x
    }

    /// Maximum `x` coordinate.
    #[inline]
    pub const fn max_x(self) -> Q {
        self.max.x
    }

    /// Minimum `y` coordinate.
    #[inline]
    pub const fn min_y(self) -> Q {
        self.min.y
    }

    /// Maximum `y` coordinate.
    #[inline]
    pub const fn max_y(self) -> Q {
        self.max.y
    }

    /// Re-tag this rectangle with frame `G`.
    #[inline]
    pub fn assert_frame<G>(self) -> Rect2<Q, G> {
        Rect2 {
            min: self.min.assert_frame(),
            max: self.max.assert_frame(),
        }
    }

    /// Discard the frame marker.
    #[inline]
    pub fn unframed(self) -> Rect2<Q, ()> {
        Rect2 {
            min: self.min.unframed(),
            max: self.max.unframed(),
        }
    }

    /// Horizontal extent `max.x - min.x`.
    #[inline]
    pub fn width(self) -> Q
    where
        Q: Sub<Output = Q>,
    {
        self.max.x - self.min.x
    }

    /// Vertical extent `max.y - min.y`.
    #[inline]
    pub fn height(self) -> Q
    where
        Q: Sub<Output = Q>,
    {
        self.max.y - self.min.y
    }

    /// Physical area `width * height` (for `Length` this returns `thaum::Area`).
    #[inline]
    pub fn area(self) -> <Q as Mul<Q>>::Output
    where
        Q: Sub<Output = Q> + Mul<Q>,
    {
        self.width() * self.height()
    }

    /// Perimeter `2 * (width + height)`.
    #[inline]
    pub fn perimeter(self) -> Q
    where
        Q: Sub<Output = Q> + Add<Output = Q>,
    {
        let half = self.width() + self.height();
        half + half
    }

    /// True if width or height is zero.
    #[inline]
    pub fn is_degenerate(self) -> bool {
        self.min.x == self.max.x || self.min.y == self.max.y
    }

    /// Inclusive point containment test.
    #[inline]
    pub fn contains_point(self, p: Point2<Q, F>) -> bool {
        p.x >= self.min.x && p.x <= self.max.x && p.y >= self.min.y && p.y <= self.max.y
    }

    /// True if every point of `other` lies inside `self`.
    #[inline]
    pub fn contains_rect(self, other: Self) -> bool {
        other.min.x >= self.min.x
            && other.max.x <= self.max.x
            && other.min.y >= self.min.y
            && other.max.y <= self.max.y
    }

    /// True if the closed rectangles share at least one point (including edges/corners).
    #[inline]
    pub fn touches(self, other: Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
    }

    /// True if the open interiors overlap (`min_x < other.max_x && max_x > other.min_x && ...`).
    #[inline]
    pub fn intersects_strict(self, other: Self) -> bool {
        self.min.x < other.max.x
            && self.max.x > other.min.x
            && self.min.y < other.max.y
            && self.max.y > other.min.y
    }

    /// Closed intersection of two rectangles, or `None` if disjoint.
    #[inline]
    pub fn intersection(self, other: Self) -> Option<Self> {
        let min_x = partial_max(self.min.x, other.min.x)?;
        let max_x = partial_min(self.max.x, other.max.x)?;
        let min_y = partial_max(self.min.y, other.min.y)?;
        let max_y = partial_min(self.max.y, other.max.y)?;
        Self::new(Point2::new(min_x, min_y), Point2::new(max_x, max_y))
    }

    /// Smallest bounding box containing both `self` and `other`.
    #[inline]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: Point2::new(
                if self.min.x <= other.min.x {
                    self.min.x
                } else {
                    other.min.x
                },
                if self.min.y <= other.min.y {
                    self.min.y
                } else {
                    other.min.y
                },
            ),
            max: Point2::new(
                if self.max.x >= other.max.x {
                    self.max.x
                } else {
                    other.max.x
                },
                if self.max.y >= other.max.y {
                    self.max.y
                } else {
                    other.max.y
                },
            ),
        }
    }

    /// Extend the bounding box to include `p`.
    #[inline]
    pub fn include_point(self, p: Point2<Q, F>) -> Option<Self> {
        Some(Self {
            min: Point2::new(partial_min(self.min.x, p.x)?, partial_min(self.min.y, p.y)?),
            max: Point2::new(partial_max(self.max.x, p.x)?, partial_max(self.max.y, p.y)?),
        })
    }

    /// Translate the rectangle by a same-frame displacement vector.
    #[inline]
    pub fn translate(self, delta: Vector<Q, 2, F>) -> Self
    where
        Q: Add<Output = Q>,
    {
        Self {
            min: self.min + delta,
            max: self.max + delta,
        }
    }

    /// Inflate all four sides outward by `dx` horizontally and `dy` vertically.
    /// Negative margins shrink the box; returns `None` if the box inverts.
    #[inline]
    pub fn inflate(self, dx: Q, dy: Q) -> Option<Self>
    where
        Q: Add<Output = Q> + Sub<Output = Q>,
    {
        Self::new(
            Point2::new(self.min.x - dx, self.min.y - dy),
            Point2::new(self.max.x + dx, self.max.y + dy),
        )
    }

    /// Expand uniformly on all four sides by `margin`.
    #[inline]
    pub fn expand(self, margin: Q) -> Option<Self>
    where
        Q: Add<Output = Q> + Sub<Output = Q>,
    {
        self.inflate(margin, margin)
    }

    /// Axis-wise separation `(dx, dy)` between two rectangles (zero along overlapping axes).
    #[inline]
    pub fn axis_separation(self, other: Self) -> (Q, Q)
    where
        Q: Zero + Sub<Output = Q>,
    {
        let dx = if self.max.x < other.min.x {
            other.min.x - self.max.x
        } else if other.max.x < self.min.x {
            self.min.x - other.max.x
        } else {
            Q::zero()
        };
        let dy = if self.max.y < other.min.y {
            other.min.y - self.max.y
        } else if other.max.y < self.min.y {
            self.min.y - other.max.y
        } else {
            Q::zero()
        };
        (dx, dy)
    }

    /// Manhattan separation `dx + dy` between two rectangles (zero if touching/overlapping).
    #[inline]
    pub fn manhattan_distance_to(self, other: Self) -> Q
    where
        Q: Zero + Add<Output = Q> + Sub<Output = Q>,
    {
        let (dx, dy) = self.axis_separation(other);
        dx + dy
    }

    /// Geometric center of a floating-point rectangle.
    #[inline]
    pub fn center(self) -> Point2<Q, F>
    where
        Q: Coordinate,
        Q::Scalar: RealScalar,
    {
        let cx = f64::midpoint(self.min.x.into_si().to_f64(), self.max.x.into_si().to_f64());
        let cy = f64::midpoint(self.min.y.into_si().to_f64(), self.max.y.into_si().to_f64());
        Point2::new(
            Q::from_si(Q::Scalar::from_f64(cx)),
            Q::from_si(Q::Scalar::from_f64(cy)),
        )
    }

    /// Euclidean separation between two floating-point rectangles (zero if touching).
    #[inline]
    pub fn distance_to(self, other: Self) -> Q
    where
        Q: Coordinate + Zero + Sub<Output = Q>,
        Q::Scalar: RealScalar,
    {
        let (dx, dy) = self.axis_separation(other);
        Q::from_si(Q::Scalar::from_f64(Float::hypot(
            dx.into_si().to_f64(),
            dy.into_si().to_f64(),
        )))
    }
}

impl<F> Rect2<thaum::Quantity<thaum::kinds::Length, i64>, F> {
    /// Convert an exact integer DBU rectangle into floating-point [`thaum::f64::Length`] bounds.
    #[inline]
    pub fn to_length_rect(self, scale: DbuScale) -> Rect2<thaum::f64::Length, F> {
        Rect2 {
            min: self.min.to_length_point(scale),
            max: self.max.to_length_point(scale),
        }
    }

    /// Snap a floating-point [`thaum::f64::Length`] rectangle outward (floor `min`, ceil `max`)
    /// onto the integer DBU grid so the integer box conservatively encloses the continuous box.
    #[inline]
    pub fn from_length_rect_outward(
        rect: Rect2<thaum::f64::Length, F>,
        scale: DbuScale,
    ) -> Option<Self> {
        let min = Point2::new(
            scale.try_from_quantity(rect.min.x, Rounding::Floor).ok()?,
            scale.try_from_quantity(rect.min.y, Rounding::Floor).ok()?,
        );
        let max = Point2::new(
            scale.try_from_quantity(rect.max.x, Rounding::Ceil).ok()?,
            scale.try_from_quantity(rect.max.y, Rounding::Ceil).ok()?,
        );
        Self::new(min, max)
    }

    /// Snap a floating-point [`thaum::f64::Length`] rectangle by rounding each edge to the nearest DBU.
    #[inline]
    pub fn from_length_rect_round(
        rect: Rect2<thaum::f64::Length, F>,
        scale: DbuScale,
    ) -> Option<Self> {
        let min = Point2::from_length_point_round(rect.min, scale)?;
        let max = Point2::from_length_point_round(rect.max, scale)?;
        Self::new(min, max)
    }
}

/// Active counter-clockwise 2D rotation stored as normalized `(cos θ, sin θ)`.
#[derive(Clone, Copy, Debug)]
pub struct Rotation2<F: AngleScalar> {
    cos: F,
    sin: F,
}

impl<F: AngleScalar> Rotation2<F> {
    /// Identity (zero-angle) rotation.
    #[inline]
    pub fn identity() -> Self {
        Self {
            cos: F::from_f64(1.0),
            sin: F::from_f64(0.0),
        }
    }

    /// Construct a counter-clockwise active rotation by `angle`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `angle` is not finite.
    pub fn from_angle(angle: F::Angle) -> Result<Self, RotationError> {
        let rad = angle.into_si().to_f64();
        if !rad.is_finite() {
            return Err(RotationError::NonFinite);
        }
        let (s, c) = Elementary::sin_cos(rad);
        Ok(Self {
            cos: F::from_f64(c),
            sin: F::from_f64(s),
        })
    }

    /// Construct from a nonzero `(cos, sin)` pair, normalizing in `f64`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `cos` or `sin` is not finite, or
    /// [`RotationError::ZeroAxis`] if their Euclidean norm is zero or non-finite.
    pub fn from_cos_sin(cos: F, sin: F) -> Result<Self, RotationError> {
        let c = cos.to_f64();
        let s = sin.to_f64();
        if !c.is_finite() || !s.is_finite() {
            return Err(RotationError::NonFinite);
        }
        let norm = Float::hypot(c, s);
        if norm == 0.0 || !norm.is_finite() {
            return Err(RotationError::ZeroAxis);
        }
        Ok(Self {
            cos: F::from_f64(c / norm),
            sin: F::from_f64(s / norm),
        })
    }

    /// Cosine component `cos θ`.
    #[inline]
    pub fn cos(self) -> F {
        self.cos
    }

    /// Sine component `sin θ`.
    #[inline]
    pub fn sin(self) -> F {
        self.sin
    }

    /// Principal rotation angle in `(-π, π]`.
    #[inline]
    pub fn angle(self) -> F::Angle {
        F::Angle::from_si(F::from_f64(Float::atan2(
            self.sin.to_f64(),
            self.cos.to_f64(),
        )))
    }

    /// Inverse rotation by `-θ`.
    #[inline]
    pub fn inverse(self) -> Self {
        Self {
            cos: self.cos,
            sin: F::from_f64(-self.sin.to_f64()),
        }
    }

    /// Compose in reading order: apply `self`, then `next`.
    #[inline]
    pub fn then(self, next: Self) -> Self {
        next * self
    }

    /// Shortest angular separation in `[0, π]`.
    #[inline]
    pub fn angle_to(self, other: Self) -> F::Angle {
        let rel = self.inverse() * other;
        F::Angle::from_si(F::from_f64(Magnitude::abs(Float::atan2(
            rel.sin.to_f64(),
            rel.cos.to_f64(),
        ))))
    }

    /// Shortest-arc interpolation between two 2D rotations (`fraction ∈ [0, 1]`).
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::InvalidFraction`] if `fraction` is outside `[0, 1]` or NaN,
    /// or [`RotationError::NonFinite`] if the interpolated angle is not finite.
    pub fn slerp(self, other: Self, fraction: F) -> Result<Self, RotationError> {
        let t = fraction.to_f64();
        if !(0.0..=1.0).contains(&t) {
            return Err(RotationError::InvalidFraction);
        }
        let rel = self.inverse() * other;
        let delta = Float::atan2(rel.sin.to_f64(), rel.cos.to_f64());
        let step = Self::from_angle(F::Angle::from_si(F::from_f64(t * delta)))?;
        Ok(self * step)
    }

    /// Dimensionless `2 × 2` rotation matrix acting on column vectors.
    #[inline]
    pub fn to_matrix(self) -> Matrix<F, 2, 2> {
        let neg_sin = F::from_f64(-self.sin.to_f64());
        Matrix::from_array([[self.cos, neg_sin], [self.sin, self.cos]])
    }
}

impl<F: AngleScalar> Mul for Rotation2<F> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let (c1, s1) = (self.cos.to_f64(), self.sin.to_f64());
        let (c2, s2) = (rhs.cos.to_f64(), rhs.sin.to_f64());
        let c = c1 * c2 - s1 * s2;
        let s = s1 * c2 + c1 * s2;
        let norm = Float::hypot(c, s);
        Self {
            cos: F::from_f64(c / norm),
            sin: F::from_f64(s / norm),
        }
    }
}

impl<F: AngleScalar, Q: Coordinate<Scalar = F>> Mul<Vector<Q, 2>> for Rotation2<F> {
    type Output = Vector<Q, 2>;

    fn mul(self, rhs: Vector<Q, 2>) -> Vector<Q, 2> {
        let (c, s) = (self.cos.to_f64(), self.sin.to_f64());
        let [x, y] = rhs.into_array().map(|v| v.into_si().to_f64());
        Vector::from_array([
            Q::from_si(F::from_f64(c * x - s * y)),
            Q::from_si(F::from_f64(s * x + c * y)),
        ])
    }
}

impl<F: AngleScalar> thaum::ToleranceValue<F::Angle> for Rotation2<F> {
    fn tolerance_error(self, expected: Self, absolute: F::Angle, relative: F) -> f64 {
        let angle = self.angle_to(expected);
        angle.tolerance_error(F::Angle::from_si(F::from_f64(0.0)), absolute, relative)
    }
}

/// Frame-checked 2D active rotation from frame `A` to frame `B`.
#[repr(transparent)]
pub struct FrameRotation2<A, B, F: AngleScalar = f64> {
    raw: Rotation2<F>,
    frames: PhantomData<fn(A) -> B>,
}

impl<A, B, F: AngleScalar> Copy for FrameRotation2<A, B, F> {}
impl<A, B, F: AngleScalar> Clone for FrameRotation2<A, B, F> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<A, B, F: AngleScalar> fmt::Debug for FrameRotation2<A, B, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FrameRotation2")
            .field("cos", &self.raw.cos)
            .field("sin", &self.raw.sin)
            .finish()
    }
}

impl<F: AngleScalar, FrameTag> FrameRotation2<FrameTag, FrameTag, F> {
    /// Identity rotation within a single frame.
    #[inline]
    pub fn identity() -> Self {
        Self::new(Rotation2::identity())
    }
}

impl<A, B, F: AngleScalar> FrameRotation2<A, B, F> {
    /// Assert source frame `A` and destination frame `B` on an unframed [`Rotation2`].
    #[inline]
    pub const fn new(raw: Rotation2<F>) -> Self {
        Self {
            raw,
            frames: PhantomData,
        }
    }

    /// Construct a framed counter-clockwise rotation by `angle`.
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::NonFinite`] if `angle` is not finite.
    #[inline]
    pub fn from_angle(angle: F::Angle) -> Result<Self, RotationError> {
        Ok(Self::new(Rotation2::from_angle(angle)?))
    }

    /// Discard frame markers and return the underlying [`Rotation2`].
    #[inline]
    pub const fn into_unframed(self) -> Rotation2<F> {
        self.raw
    }

    /// Principal rotation angle in `(-π, π]`.
    #[inline]
    pub fn angle(self) -> F::Angle {
        self.raw.angle()
    }

    /// Dimensionless `2 × 2` rotation matrix acting on column vectors.
    #[inline]
    pub fn to_matrix(self) -> Matrix<F, 2, 2> {
        self.raw.to_matrix()
    }

    /// Inverse rotation mapping frame `B` back to frame `A`.
    #[inline]
    pub fn inverse(self) -> FrameRotation2<B, A, F> {
        FrameRotation2::new(self.raw.inverse())
    }

    /// Compose in reading order: apply `self` (`A -> B`), then `next` (`B -> C`).
    #[inline]
    pub fn then<C>(self, next: FrameRotation2<B, C, F>) -> FrameRotation2<A, C, F> {
        FrameRotation2::new(self.raw.then(next.raw))
    }

    /// Shortest angular separation in `[0, π]`.
    #[inline]
    pub fn angle_to(self, other: Self) -> F::Angle {
        self.raw.angle_to(other.raw)
    }

    /// Shortest-arc interpolation between two framed rotations (`fraction ∈ [0, 1]`).
    ///
    /// # Errors
    ///
    /// Returns [`RotationError::InvalidFraction`] if `fraction` is outside `[0, 1]` or NaN,
    /// or [`RotationError::NonFinite`] if the interpolated angle is not finite.
    #[inline]
    pub fn slerp(self, other: Self, fraction: F) -> Result<Self, RotationError> {
        Ok(Self::new(self.raw.slerp(other.raw, fraction)?))
    }
}

impl<A, B, C, F: AngleScalar> Mul<FrameRotation2<A, B, F>> for FrameRotation2<B, C, F> {
    type Output = FrameRotation2<A, C, F>;

    #[inline]
    fn mul(self, rhs: FrameRotation2<A, B, F>) -> FrameRotation2<A, C, F> {
        FrameRotation2::new(self.raw * rhs.raw)
    }
}

impl<A, B, F: AngleScalar, Q: Coordinate<Scalar = F>> Mul<Vector<Q, 2, A>>
    for FrameRotation2<A, B, F>
{
    type Output = Vector<Q, 2, B>;

    #[inline]
    fn mul(self, rhs: Vector<Q, 2, A>) -> Vector<Q, 2, B> {
        (self.raw * rhs.into_unframed()).assert_frame()
    }
}

/// Frame-checked 2D rigid transform `p_b = R * p_a + t_b`.
pub struct RigidTransform2<A, B, Q = thaum::f64::Length, F: AngleScalar = f64> {
    rotation: FrameRotation2<A, B, F>,
    translation: Vector<Q, 2, B>,
}

impl<A, B, Q: Copy, F: AngleScalar> Copy for RigidTransform2<A, B, Q, F> {}
impl<A, B, Q: Clone, F: AngleScalar> Clone for RigidTransform2<A, B, Q, F> {
    fn clone(&self) -> Self {
        Self {
            rotation: self.rotation,
            translation: self.translation.clone(),
        }
    }
}
impl<A, B, Q: fmt::Debug, F: AngleScalar> fmt::Debug for RigidTransform2<A, B, Q, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RigidTransform2")
            .field("rotation", &self.rotation)
            .field("translation", &self.translation)
            .finish()
    }
}

impl<FrameTag, Q: Copy + Zero, F: AngleScalar> RigidTransform2<FrameTag, FrameTag, Q, F> {
    /// Identity rigid transform within a single frame.
    #[inline]
    pub fn identity() -> Self {
        Self {
            rotation: FrameRotation2::identity(),
            translation: Vector::from_array([Q::zero(), Q::zero()]).assert_frame(),
        }
    }

    /// Pure translation within a single frame with identity rotation.
    #[inline]
    pub fn from_translation(translation: Vector<Q, 2, FrameTag>) -> Self {
        Self {
            rotation: FrameRotation2::identity(),
            translation,
        }
    }
}

impl<A, B, Q, F> RigidTransform2<A, B, Q, F>
where
    Q: Coordinate<Scalar = F> + Copy + Add<Output = Q> + Sub<Output = Q> + PartialOrd,
    F: AngleScalar,
{
    /// Construct a 2D rigid transform from its rotation and destination-frame translation.
    #[inline]
    pub fn from_parts(rotation: FrameRotation2<A, B, F>, translation: Vector<Q, 2, B>) -> Self {
        Self {
            rotation,
            translation,
        }
    }

    /// Rotational component from frame `A` to frame `B`.
    #[inline]
    pub fn rotation(self) -> FrameRotation2<A, B, F> {
        self.rotation
    }

    /// Translation vector expressed in frame `B`.
    #[inline]
    pub fn translation(self) -> Vector<Q, 2, B> {
        self.translation
    }

    /// Apply rotation and translation to map `point` from frame `A` to frame `B`.
    #[inline]
    pub fn transform_point(self, point: Point2<Q, A>) -> Point2<Q, B> {
        let rotated: Vector<Q, 2, B> = self.rotation * point.coordinates();
        Point2::from_origin_displacement(rotated + self.translation)
    }

    /// Rotate a free vector from frame `A` into frame `B` without applying translation.
    #[inline]
    pub fn transform_vector<V: Coordinate<Scalar = F>>(
        self,
        vector: Vector<V, 2, A>,
    ) -> Vector<V, 2, B> {
        self.rotation * vector
    }

    /// Axis-aligned bounding box in frame `B` enclosing the transformed corners of `rect`.
    pub fn transform_rect_aabb(self, rect: Rect2<Q, A>) -> Option<Rect2<Q, B>> {
        let corners = [
            Point2::new(rect.min.x, rect.min.y),
            Point2::new(rect.max.x, rect.min.y),
            Point2::new(rect.max.x, rect.max.y),
            Point2::new(rect.min.x, rect.max.y),
        ];
        Rect2::from_points(corners.into_iter().map(|c| self.transform_point(c)))
    }

    /// Inverse rigid transform mapping frame `B` back to frame `A`.
    #[inline]
    pub fn inverse(self) -> RigidTransform2<B, A, Q, F> {
        let inv_r = self.rotation.inverse();
        let neg_t = Vector::from_array(
            self.translation
                .into_array()
                .map(|v| Q::from_si(F::from_f64(-v.into_si().to_f64()))),
        )
        .assert_frame();
        RigidTransform2::from_parts(inv_r, inv_r * neg_t)
    }

    /// Compose in reading order: apply `self` (`A -> B`), then `next` (`B -> C`).
    #[inline]
    pub fn then<C>(self, next: RigidTransform2<B, C, Q, F>) -> RigidTransform2<A, C, Q, F> {
        let rot = self.rotation.then(next.rotation);
        let trans = (next.rotation * self.translation) + next.translation;
        RigidTransform2::from_parts(rot, trans)
    }
}

impl<A, B, Q, F> Mul<Point2<Q, A>> for RigidTransform2<A, B, Q, F>
where
    Q: Coordinate<Scalar = F> + Copy + Add<Output = Q> + Sub<Output = Q> + PartialOrd,
    F: AngleScalar,
{
    type Output = Point2<Q, B>;

    #[inline]
    fn mul(self, rhs: Point2<Q, A>) -> Point2<Q, B> {
        self.transform_point(rhs)
    }
}

impl<A, B, C, Q, F> Mul<RigidTransform2<A, B, Q, F>> for RigidTransform2<B, C, Q, F>
where
    Q: Coordinate<Scalar = F> + Copy + Add<Output = Q> + Sub<Output = Q> + PartialOrd,
    F: AngleScalar,
{
    type Output = RigidTransform2<A, C, Q, F>;

    #[inline]
    fn mul(self, rhs: RigidTransform2<A, B, Q, F>) -> RigidTransform2<A, C, Q, F> {
        rhs.then(self)
    }
}

#[cfg(feature = "serde")]
mod serde_planar {
    use super::*;
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

    impl<Q: Serialize, F> Serialize for Point2<Q, F> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            (&self.x, &self.y).serialize(serializer)
        }
    }

    impl<'de, Q: Deserialize<'de>, F> Deserialize<'de> for Point2<Q, F> {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            let (x, y) = <(Q, Q)>::deserialize(deserializer)?;
            Ok(Self::new(x, y))
        }
    }

    impl<Q: Serialize + Copy, F> Serialize for Rect2<Q, F> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            #[derive(Serialize)]
            struct Raw<'a, Q> {
                min: (&'a Q, &'a Q),
                max: (&'a Q, &'a Q),
            }
            Raw {
                min: (&self.min.x, &self.min.y),
                max: (&self.max.x, &self.max.y),
            }
            .serialize(serializer)
        }
    }

    impl<'de, Q: Deserialize<'de> + Copy + PartialOrd, F> Deserialize<'de> for Rect2<Q, F> {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Raw<Q> {
                min: (Q, Q),
                max: (Q, Q),
            }
            let raw = Raw::<Q>::deserialize(deserializer)?;
            Self::new(
                Point2::new(raw.min.0, raw.min.1),
                Point2::new(raw.max.0, raw.max.1),
            )
            .ok_or_else(|| D::Error::custom("Rect2 requires min <= max in both axes"))
        }
    }
}
