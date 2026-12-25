use super::Matrix;
use crate::Zero;
use crate::{Accumulable, SumAlgorithm};
use crate::{Vector, VectorFactor};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

impl<Q: Zero, const R: usize, const C: usize> Zero for Matrix<Q, R, C> {
    const ZERO: Self = Self::from_array([const { [const { Q::ZERO }; C] }; R]);

    fn is_zero(&self) -> bool {
        self.rows.iter().flatten().all(Zero::is_zero)
    }
}

impl<Q, const R: usize, const C: usize> Matrix<Q, R, C> {
    fn zip<T, O>(self, rhs: Matrix<T, R, C>, mut f: impl FnMut(Q, T) -> O) -> Matrix<O, R, C> {
        let mut right = rhs.rows.into_iter();
        Matrix::from_array(self.rows.map(|row| {
            let mut right = right.next().unwrap().into_iter();
            row.map(|value| f(value, right.next().unwrap()))
        }))
    }
}

impl<Q: Add<T>, T, const R: usize, const C: usize> Add<Matrix<T, R, C>> for Matrix<Q, R, C> {
    type Output = Matrix<Q::Output, R, C>;

    fn add(self, rhs: Matrix<T, R, C>) -> Self::Output {
        self.zip(rhs, |a, b| a + b)
    }
}

impl<Q: Sub<T>, T, const R: usize, const C: usize> Sub<Matrix<T, R, C>> for Matrix<Q, R, C> {
    type Output = Matrix<Q::Output, R, C>;

    fn sub(self, rhs: Matrix<T, R, C>) -> Self::Output {
        self.zip(rhs, |a, b| a - b)
    }
}

impl<Q: AddAssign<T>, T, const R: usize, const C: usize> AddAssign<Matrix<T, R, C>>
    for Matrix<Q, R, C>
{
    fn add_assign(&mut self, rhs: Matrix<T, R, C>) {
        for (row, right) in self.rows.iter_mut().zip(rhs.rows) {
            for (a, b) in row.iter_mut().zip(right) {
                *a += b;
            }
        }
    }
}

impl<Q: SubAssign<T>, T, const R: usize, const C: usize> SubAssign<Matrix<T, R, C>>
    for Matrix<Q, R, C>
{
    fn sub_assign(&mut self, rhs: Matrix<T, R, C>) {
        for (row, right) in self.rows.iter_mut().zip(rhs.rows) {
            for (a, b) in row.iter_mut().zip(right) {
                *a -= b;
            }
        }
    }
}

impl<Q: Neg, const R: usize, const C: usize> Neg for Matrix<Q, R, C> {
    type Output = Matrix<Q::Output, R, C>;

    fn neg(self) -> Self::Output {
        self.map(Neg::neg)
    }
}

impl<Q: Mul<T>, T: VectorFactor, const R: usize, const C: usize> Mul<T> for Matrix<Q, R, C> {
    type Output = Matrix<Q::Output, R, C>;

    fn mul(self, rhs: T) -> Self::Output {
        self.map(|q| q * rhs)
    }
}

impl<Q: Div<T>, T: VectorFactor, const R: usize, const C: usize> Div<T> for Matrix<Q, R, C> {
    type Output = Matrix<Q::Output, R, C>;

    fn div(self, rhs: T) -> Self::Output {
        self.map(|q| q / rhs)
    }
}

impl<Q: Copy + Mul<T>, T: Copy, const R: usize, const C: usize> Mul<Vector<T, C>>
    for Matrix<Q, R, C>
where
    Q::Output: Copy + Zero,
{
    type Output = Vector<Q::Output, R>;

    #[inline]
    fn mul(self, rhs: Vector<T, C>) -> Self::Output {
        Vector::from_array(core::array::from_fn(|r| {
            (0..C).fold(Q::Output::zero(), |sum, k| sum + self.rows[r][k] * rhs[k])
        }))
    }
}

impl<Q: Copy + Mul<T>, T: Copy, const R: usize, const K: usize, const C: usize> Mul<Matrix<T, K, C>>
    for Matrix<Q, R, K>
where
    Q::Output: Copy + Zero,
{
    type Output = Matrix<Q::Output, R, C>;

    #[inline]
    fn mul(self, rhs: Matrix<T, K, C>) -> Self::Output {
        Matrix::from_array(core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                (0..K).fold(Q::Output::zero(), |sum, k| {
                    sum + self.rows[r][k] * rhs.rows[k][c]
                })
            })
        }))
    }
}

impl<Q: Accumulable<Total = Q>, const R: usize, const C: usize> Accumulable for Matrix<Q, R, C> {
    type Total = Self;
    type State<A: SumAlgorithm> = <[[Q; C]; R] as Accumulable>::State<A>;

    fn start<A: SumAlgorithm>() -> Self::State<A> {
        <[[Q; C]; R]>::start::<A>()
    }

    fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>) {
        self.rows.accumulate::<A>(state);
    }

    fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
        <[[Q; C]; R]>::merge::<A>(state, other);
    }

    fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self {
        Self::from_array(<[[Q; C]; R]>::finish::<A>(state))
    }
}

crate::accumulation::default_sum!([Q: Accumulable<Total = Q>, const R: usize, const C: usize] Matrix<Q, R, C>);

impl<Q: MulAssign<Factor>, Factor: VectorFactor, const R: usize, const C: usize> MulAssign<Factor>
    for Matrix<Q, R, C>
{
    fn mul_assign(&mut self, rhs: Factor) {
        for value in self.rows.iter_mut().flatten() {
            *value *= rhs;
        }
    }
}

impl<Q: DivAssign<Factor>, Factor: VectorFactor, const R: usize, const C: usize> DivAssign<Factor>
    for Matrix<Q, R, C>
{
    fn div_assign(&mut self, rhs: Factor) {
        for value in self.rows.iter_mut().flatten() {
            *value /= rhs;
        }
    }
}
