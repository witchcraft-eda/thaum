//! Fixed-shape wire formats. Public accessors keep serialization independent of storage.

use crate::{Matrix, Vector};

impl<Q: serde::Serialize, const N: usize> serde::Serialize for Vector<Q, N> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeTuple;
        let mut tuple = serializer.serialize_tuple(N)?;

        for component in self.as_array() {
            tuple.serialize_element(component)?;
        }
        tuple.end()
    }
}

impl<'de, Q: serde::Deserialize<'de>, const N: usize> serde::Deserialize<'de> for Vector<Q, N> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor<Q, const N: usize>(core::marker::PhantomData<Q>);
        impl<'de, Q: serde::Deserialize<'de>, const N: usize> serde::de::Visitor<'de> for Visitor<Q, N> {
            type Value = Vector<Q, N>;

            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(f, "an array of {N} vector components")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                // Option storage keeps partially deserialized values safely owned on error.
                let mut components: [Option<Q>; N] = core::array::from_fn(|_| None);

                for (i, slot) in components.iter_mut().enumerate() {
                    *slot = Some(
                        seq.next_element()?
                            .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?,
                    );
                }

                if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(serde::de::Error::invalid_length(N + 1, &self));
                }

                Ok(Vector::from_array(components.map(Option::unwrap)))
            }
        }
        deserializer.deserialize_tuple(N, Visitor::<Q, N>(core::marker::PhantomData))
    }
}

impl<Q: serde::Serialize, const R: usize, const C: usize> serde::Serialize for Matrix<Q, R, C> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeTuple;
        let mut tuple = serializer.serialize_tuple(R)?;

        for row in self.as_array() {
            let row = Vector::from_array(core::array::from_fn::<_, C, _>(|i| &row[i]));
            tuple.serialize_element(&row)?;
        }
        tuple.end()
    }
}

impl<'de, Q: serde::Deserialize<'de>, const R: usize, const C: usize> serde::Deserialize<'de>
    for Matrix<Q, R, C>
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let rows = <Vector<Vector<Q, C>, R> as serde::Deserialize>::deserialize(deserializer)?;

        Ok(Self::from_array(rows.into_array().map(Vector::into_array)))
    }
}
