use super::{Common, FamilyScalar, LiftFrom, Merge, kinds};
use core::ops::{Add, AddAssign, Sub, SubAssign};
use thaum::family::lift;
use thaum::{
    Vector,
    family::ConstantRepresentation,
    family::{self, FamilyTypes},
};

/// A position measured from frame F's origin. Only length coordinates are allowed.
/// Points are affine: subtract two points for a displacement; add a displacement
/// to move a point. Points do not implement `QuantitySpace`.
#[repr(transparent)]
pub struct Point3<F, Q: FamilyTypes = family::f64::Values> {
    pub(crate) coordinates: Vector<Q::Length, 3, F>,
}
impl<F, Q: FamilyTypes> Copy for Point3<F, Q> {}
impl<F, Q: FamilyTypes> Clone for Point3<F, Q> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<F, Q: FamilyTypes> core::fmt::Debug for Point3<F, Q>
where
    Q::Length: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("Point3").field(&self.coordinates).finish()
    }
}
impl<F, Q: FamilyTypes> PartialEq for Point3<F, Q> {
    fn eq(&self, rhs: &Self) -> bool {
        self.coordinates == rhs.coordinates
    }
}
impl<F, Q: FamilyTypes> Point3<F, Q> {
    /// This frame's origin, with zero derivatives in a differentiated family.
    pub fn origin() -> Self {
        Self::from_origin_displacement(crate::framed([Q::Length::constant_from_si(0.0); 3]))
    }
    /// Assert the origin and frame of incoming length coordinates.
    pub fn from_coordinates<L: FamilyScalar<Kind = kinds::Length>>(
        coordinates: Vector<L, 3>,
    ) -> Self
    where
        Q: LiftFrom<L::Family>,
    {
        Self {
            coordinates: coordinates.map(lift::<L, Q>).assert_frame(),
        }
    }
    /// Interpret a framed displacement from the frame's origin as a position.
    pub fn from_origin_displacement<L: FamilyScalar<Kind = kinds::Length>>(
        coordinates: Vector<L, 3, F>,
    ) -> Self
    where
        Q: LiftFrom<L::Family>,
    {
        Self {
            coordinates: coordinates.map(lift::<L, Q>),
        }
    }
    /// Displacement from this frame's origin, retaining the frame.
    pub fn coordinates(self) -> Vector<Q::Length, 3, F> {
        self.coordinates
    }
    pub(super) fn into_family<R: FamilyTypes + LiftFrom<Q>>(self) -> Point3<F, R> {
        Point3 {
            coordinates: self.coordinates.map(lift::<_, R>),
        }
    }
}
impl<F, Q: FamilyTypes + Merge<P>, P: FamilyTypes> Sub<Point3<F, P>> for Point3<F, Q> {
    type Output = Vector<<Common<Q, P> as FamilyTypes>::Length, 3, F>;
    fn sub(self, rhs: Point3<F, P>) -> Self::Output {
        self.into_family::<Common<Q, P>>().coordinates
            - rhs.into_family::<Common<Q, P>>().coordinates
    }
}
impl<F, Q: FamilyTypes + Merge<L::Family>, L: FamilyScalar<Kind = kinds::Length>>
    Add<Vector<L, 3, F>> for Point3<F, Q>
{
    type Output = Point3<F, Common<Q, L::Family>>;
    fn add(self, rhs: Vector<L, 3, F>) -> Self::Output {
        let point = self.into_family::<Common<Q, L::Family>>();
        Point3 {
            coordinates: point.coordinates + rhs.map(lift::<L, Common<Q, L::Family>>),
        }
    }
}
impl<F, Q: FamilyTypes + Merge<L::Family>, L: FamilyScalar<Kind = kinds::Length>>
    Sub<Vector<L, 3, F>> for Point3<F, Q>
{
    type Output = Point3<F, Common<Q, L::Family>>;
    fn sub(self, rhs: Vector<L, 3, F>) -> Self::Output {
        let point = self.into_family::<Common<Q, L::Family>>();
        Point3 {
            coordinates: point.coordinates - rhs.map(lift::<L, Common<Q, L::Family>>),
        }
    }
}
impl<F, Q: FamilyTypes, L: FamilyScalar<Kind = kinds::Length>> AddAssign<Vector<L, 3, F>>
    for Point3<F, Q>
where
    Q: LiftFrom<L::Family>,
{
    fn add_assign(&mut self, rhs: Vector<L, 3, F>) {
        self.coordinates = self.coordinates + rhs.map(lift::<L, Q>);
    }
}
impl<F, Q: FamilyTypes, L: FamilyScalar<Kind = kinds::Length>> SubAssign<Vector<L, 3, F>>
    for Point3<F, Q>
where
    Q: LiftFrom<L::Family>,
{
    fn sub_assign(&mut self, rhs: Vector<L, 3, F>) {
        self.coordinates = self.coordinates - rhs.map(lift::<L, Q>);
    }
}

/// Infer a coherent family at a spatial length input boundary.
pub trait SpatialLength: Copy {
    /// Quantity family whose length representation is `Self`.
    type Family: FamilyTypes<Length = Self>;
}

macro_rules! lengths {
    ($p:ident) => {
        impl SpatialLength for thaum::$p::Length {
            type Family = family::$p::Values;
        }
        #[cfg(feature = "autodiff")]
        impl SpatialLength for thaum::differentiation::Dual<thaum::$p::Length, thaum::$p::Length> {
            type Family = family::$p::Perturbations;
        }
    };
}
lengths!(f32);
lengths!(f64);

macro_rules! point_tolerance {
    ($precision:ident) => {
        impl<F> thaum::ToleranceValue<thaum::$precision::Length>
            for Point3<F, thaum::family::$precision::Values>
        {
            fn tolerance_error(
                self,
                expected: Self,
                absolute: thaum::$precision::Length,
                relative: $precision,
            ) -> f64 {
                self.coordinates()
                    .tolerance_error(expected.coordinates(), absolute, relative)
            }
        }
    };
}
point_tolerance!(f32);
point_tolerance!(f64);
