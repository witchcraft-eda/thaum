use super::{FrameRotation, Point3, RigidTransform3};
use thaum::{
    QuantityFamily, Vector,
    differentiation::{DifferentiableSpace, DifferentiableState, SeededSpace, SeededState},
    family,
};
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
        impl<F, Q: QuantityFamily> family::FamilyConstant<Q> for Point3<F, family::$p::Values> {
            type Output = Point3<F, Q>;
            fn lift(self) -> Self::Output {
                Point3::from_origin_displacement(Q::constant(self.coordinates()))
            }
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
    };
}
ordinary!(f32);
ordinary!(f64);
