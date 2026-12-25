//! Fixed matrix products use ordinary multiplication. Dots use the selected algebra.
use thaum::{DotProduct, Matrix, Vector, Zero};
use thaum_arrays::{QuantityVectorViewExt, VectorView};

#[derive(Clone, Copy, Debug, PartialEq)]
struct Total(i32);

impl std::ops::Add for Total {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

impl Zero for Total {
    const ZERO: Self = Self(0);

    fn is_zero(&self) -> bool {
        self.0 == 0
    }
}

#[derive(Clone, Copy)]
struct Component(i32);

impl std::ops::Mul for Component {
    type Output = Total;

    fn mul(self, rhs: Self) -> Total {
        Total(self.0 * rhs.0)
    }
}

impl DotProduct for Component {
    type Output = Total;

    fn dot_component(self, rhs: Self) -> Total {
        // The registered dot product can differ from ordinary multiplication.
        Total(2 * self.0 * rhs.0)
    }
}

#[test]
fn fixed_products_preserve_the_registered_algebra() {
    let matrix = Matrix::from_array([[Component(1), Component(2)], [Component(3), Component(4)]]);
    let vector = Vector::from_array([Component(5), Component(6)]);

    assert_eq!(
        (matrix * matrix).into_array(),
        [[Total(7), Total(10)], [Total(15), Total(22)]]
    );
    assert_eq!((matrix * vector).into_array(), [Total(17), Total(39)]);
    assert_eq!(vector.dot(vector), Total(122));
    assert_eq!(vector.view().dot(vector.view()).unwrap(), Total(122));
    let interleaved = [Component(5), Component(99), Component(6)];
    let strided = VectorView::from_strided(&interleaved, 2, 2).unwrap();
    assert_eq!(strided.dot(vector.view()).unwrap(), Total(122));
    assert_eq!(vector.view().dot(strided).unwrap(), Total(122));
    let empty = Vector::<Component, 0>::from_array([]);
    assert_eq!(empty.dot(empty), Total(0));
    let empty = Matrix::<Component, 2, 0>::from_array([[], []]);
    assert_eq!(
        (empty * Matrix::<Component, 0, 1>::from_array([])).into_array(),
        [[Total(0)], [Total(0)]]
    );
}
