macro_rules! default_sum {
    ([$($generics:tt)*] $ty:ty) => {
        impl<$($generics)*> core::iter::Sum for $ty {
            fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
                crate::SumExt::sum_with::<crate::Neumaier>(iter)
            }
        }

        impl<'a, $($generics)*> core::iter::Sum<&'a $ty> for $ty
        where
            Self: 'a,
        {
            fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
                crate::SumExt::sum_with::<crate::Neumaier>(iter)
            }
        }
    };
}

pub(crate) use default_sum;
