//! Compile-time experiment for a kind parameter independent of the stored value.
//! Keep this private until the same approach covers the catalog, affine points
//! and the diagnostics users see for incompatible quantities.
use std::marker::PhantomData;
use std::mem::{align_of_val, size_of_val};
use std::ops::{Div, Mul};

#[repr(transparent)]
struct Quantity<K, R>(R, PhantomData<K>);
struct Length;
struct Time;
struct Speed;
struct Unit<K, R>(PhantomData<(K, R)>);

trait DivideKind<Rhs> {
    type Output;
}
impl DivideKind<Time> for Length {
    type Output = Speed;
}
impl<K, L, R: Div<Output = R>> Div<Quantity<L, R>> for Quantity<K, R>
where
    K: DivideKind<L>,
{
    type Output = Quantity<K::Output, R>;
    fn div(self, rhs: Quantity<L, R>) -> Self::Output {
        Quantity(self.0 / rhs.0, PhantomData)
    }
}

macro_rules! precision {
    ($module:ident,$ty:ty) => {
        mod $module {
            use super::*;
            const METER: Unit<Length, $ty> = Unit(PhantomData);
            const SECOND: Unit<Time, $ty> = Unit(PhantomData);
            impl<K> Mul<Unit<K, $ty>> for $ty {
                type Output = Quantity<K, $ty>;
                fn mul(self, _: Unit<K, $ty>) -> Self::Output {
                    Quantity(self, PhantomData)
                }
            }
            #[test]
            fn literal_inference_and_catalog_agreement() {
                let speed = (6.0 * METER) / (2.0 * SECOND);
                let typed: Quantity<Speed, $ty> = speed;
                use thaum::$module::{meter, second};
                let current = (6.0 * meter) / (2.0 * second);
                assert_eq!(typed.0, current.in_unit(meter / second));
                assert_eq!(size_of_val(&typed), size_of_val(&current));
                assert_eq!(align_of_val(&typed), align_of::<$ty>());
            }
        }
    };
}
precision!(f32, f32);
precision!(f64, f64);
