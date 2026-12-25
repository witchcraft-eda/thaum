use super::{Vector, VectorFactor};
use crate::Zero;
use crate::{Accumulable, SumAlgorithm};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

impl<Q: Zero, const N: usize, F> Zero for Vector<Q, N, F> {
    const ZERO: Self = Self::from_framed_array([const { Q::ZERO }; N]);

    fn is_zero(&self) -> bool {
        self.components.iter().all(Zero::is_zero)
    }
}

impl<Q, const N: usize, F> Vector<Q, N, F> {
    fn zip<R, O>(self, rhs: Vector<R, N, F>, mut f: impl FnMut(Q, R) -> O) -> Vector<O, N, F> {
        let mut right = rhs.components.into_iter();
        self.map(|left| f(left, right.next().unwrap()))
    }
}

impl<Q: Add<R>, R, const N: usize, F> Add<Vector<R, N, F>> for Vector<Q, N, F> {
    type Output = Vector<Q::Output, N, F>;

    fn add(self, rhs: Vector<R, N, F>) -> Self::Output {
        self.zip(rhs, |a, b| a + b)
    }
}

impl<Q: Sub<R>, R, const N: usize, F> Sub<Vector<R, N, F>> for Vector<Q, N, F> {
    type Output = Vector<Q::Output, N, F>;

    fn sub(self, rhs: Vector<R, N, F>) -> Self::Output {
        self.zip(rhs, |a, b| a - b)
    }
}

impl<Q: AddAssign<R>, R, const N: usize, F> AddAssign<Vector<R, N, F>> for Vector<Q, N, F> {
    fn add_assign(&mut self, rhs: Vector<R, N, F>) {
        for (a, b) in self.components.iter_mut().zip(rhs.components) {
            *a += b;
        }
    }
}

impl<Q: SubAssign<R>, R, const N: usize, F> SubAssign<Vector<R, N, F>> for Vector<Q, N, F> {
    fn sub_assign(&mut self, rhs: Vector<R, N, F>) {
        for (a, b) in self.components.iter_mut().zip(rhs.components) {
            *a -= b;
        }
    }
}

impl<Q: Neg, const N: usize, F> Neg for Vector<Q, N, F> {
    type Output = Vector<Q::Output, N, F>;

    fn neg(self) -> Self::Output {
        self.map(Neg::neg)
    }
}

impl<Q: Mul<R>, R: VectorFactor, const N: usize, F> Mul<R> for Vector<Q, N, F> {
    type Output = Vector<Q::Output, N, F>;

    fn mul(self, rhs: R) -> Self::Output {
        self.map(|q| q * rhs)
    }
}

impl<Q: Div<R>, R: VectorFactor, const N: usize, F> Div<R> for Vector<Q, N, F> {
    type Output = Vector<Q::Output, N, F>;

    fn div(self, rhs: R) -> Self::Output {
        self.map(|q| q / rhs)
    }
}

impl<Q: Accumulable<Total = Q>, const N: usize, F> Accumulable for Vector<Q, N, F> {
    type Total = Self;
    type State<A: SumAlgorithm> = <[Q; N] as Accumulable>::State<A>;

    fn start<A: SumAlgorithm>() -> Self::State<A> {
        <[Q; N]>::start::<A>()
    }

    fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>) {
        self.components.accumulate::<A>(state);
    }

    fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
        <[Q; N]>::merge::<A>(state, other);
    }

    fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self {
        Self::from_framed_array(<[Q; N]>::finish::<A>(state))
    }
}

crate::accumulation::default_sum!([Q: Accumulable<Total = Q>, const N: usize, F] Vector<Q, N, F>);

impl<Q: MulAssign<Factor>, Factor: VectorFactor, const N: usize, F> MulAssign<Factor>
    for Vector<Q, N, F>
{
    fn mul_assign(&mut self, rhs: Factor) {
        for value in &mut self.components {
            *value *= rhs;
        }
    }
}

impl<Q: DivAssign<Factor>, Factor: VectorFactor, const N: usize, F> DivAssign<Factor>
    for Vector<Q, N, F>
{
    fn div_assign(&mut self, rhs: Factor) {
        for value in &mut self.components {
            *value /= rhs;
        }
    }
}
