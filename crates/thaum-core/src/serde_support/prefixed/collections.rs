// Shared by fixed-unit adapters in units and thaum-signals.
#[doc(hidden)]
#[macro_export]
macro_rules! __thaum_serde_collections {
    ($ty:ty) => {
        struct Field<T>(T);

        impl<'de> serde::Deserialize<'de> for Field<$ty> {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                self::deserialize(deserializer).map(Self)
            }
        }

        impl serde::Serialize for Field<&$ty> {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                self::serialize(self.0, serializer)
            }
        }

        /// Apply the scalar adapter to an optional field.
        pub mod option {
            use super::*;
            use serde::Deserialize;

            /// Serialize an optional value using the parent module's adapter.
            ///
            /// # Errors
            ///
            /// Returns a serializer error if the inner value cannot be serialized or serialization fails.
            pub fn serialize<S: Serializer>(
                value: &Option<$ty>,
                serializer: S,
            ) -> Result<S::Ok, S::Error> {
                match value {
                    Some(v) => serializer.serialize_some(&Field(v)),
                    None => serializer.serialize_none(),
                }
            }

            /// Deserialize an optional value using the parent module's adapter.
            ///
            /// # Errors
            ///
            /// Returns a deserializer error if the input is malformed or the inner value fails to parse.
            pub fn deserialize<'de, D: Deserializer<'de>>(
                deserializer: D,
            ) -> Result<Option<$ty>, D::Error> {
                Option::<Field<$ty>>::deserialize(deserializer).map(|opt| opt.map(|w| w.0))
            }
        }

        /// Apply the scalar adapter to a vector.
        pub mod vec {
            extern crate alloc;
            use super::*;
            use alloc::vec::Vec;
            use serde::{Deserialize, ser::SerializeSeq};

            /// Serialize a slice of values using the parent module's adapter.
            ///
            /// # Errors
            ///
            /// Returns a serializer error if any element cannot be serialized or serialization fails.
            pub fn serialize<S: Serializer>(
                values: &[$ty],
                serializer: S,
            ) -> Result<S::Ok, S::Error> {
                let mut seq = serializer.serialize_seq(Some(values.len()))?;
                for v in values {
                    seq.serialize_element(&Field(v))?;
                }
                seq.end()
            }

            /// Deserialize a sequence of values into a `Vec` using the parent module's adapter.
            ///
            /// # Errors
            ///
            /// Returns a deserializer error if the input is not a sequence or any element fails to parse.
            pub fn deserialize<'de, D: Deserializer<'de>>(
                deserializer: D,
            ) -> Result<Vec<$ty>, D::Error> {
                Vec::<Field<$ty>>::deserialize(deserializer)
                    .map(|v| v.into_iter().map(|w| w.0).collect())
            }
        }

        /// Apply the scalar adapter to an optional vector.
        pub mod option_vec {
            extern crate alloc;
            use super::*;
            use alloc::vec::Vec;
            use serde::{Deserialize, Serialize};

            /// Serialize an optional vector of values using the parent module's adapter.
            ///
            /// # Errors
            ///
            /// Returns a serializer error if any element cannot be serialized or serialization fails.
            pub fn serialize<S: Serializer>(
                values: &Option<Vec<$ty>>,
                serializer: S,
            ) -> Result<S::Ok, S::Error> {
                struct Slice<'a>(&'a [$ty]);
                impl Serialize for Slice<'_> {
                    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                        vec::serialize(self.0, serializer)
                    }
                }
                match values {
                    Some(v) => serializer.serialize_some(&Slice(v)),
                    None => serializer.serialize_none(),
                }
            }

            /// Deserialize an optional sequence of values using the parent module's adapter.
            ///
            /// # Errors
            ///
            /// Returns a deserializer error if the input is malformed or any element fails to parse.
            pub fn deserialize<'de, D: Deserializer<'de>>(
                deserializer: D,
            ) -> Result<Option<Vec<$ty>>, D::Error> {
                Option::<Vec<Field<$ty>>>::deserialize(deserializer)
                    .map(|opt| opt.map(|v| v.into_iter().map(|w| w.0).collect()))
            }
        }

        /// Apply the scalar adapter to a two-element array.
        pub mod pair {
            use super::*;
            use serde::{Deserialize, Serialize};

            /// Serialize a two-element array using the parent module's adapter.
            ///
            /// # Errors
            ///
            /// Returns a serializer error if either element cannot be serialized or serialization fails.
            pub fn serialize<S: Serializer>(
                values: &[$ty; 2],
                serializer: S,
            ) -> Result<S::Ok, S::Error> {
                [Field(&values[0]), Field(&values[1])].serialize(serializer)
            }

            /// Deserialize a two-element array using the parent module's adapter.
            ///
            /// # Errors
            ///
            /// Returns a deserializer error if the input is not a two-element sequence or either element fails to parse.
            pub fn deserialize<'de, D: Deserializer<'de>>(
                deserializer: D,
            ) -> Result<[$ty; 2], D::Error> {
                let [a, b] = <[Field<$ty>; 2]>::deserialize(deserializer)?;
                Ok([a.0, b.0])
            }
        }

        /// Apply the scalar adapter to the values of a `BTreeMap`.
        pub mod btree_map {
            extern crate alloc;
            use super::*;
            use alloc::collections::BTreeMap;
            use serde::{Deserialize, Serialize, ser::SerializeMap};

            /// Serialize a `BTreeMap`, formatting its values with the parent module's adapter.
            ///
            /// # Errors
            ///
            /// Returns a serializer error if any key or value cannot be serialized or serialization fails.
            pub fn serialize<K, S>(map: &BTreeMap<K, $ty>, serializer: S) -> Result<S::Ok, S::Error>
            where
                K: Ord + Serialize,
                S: Serializer,
            {
                let mut ser = serializer.serialize_map(Some(map.len()))?;
                for (k, v) in map {
                    ser.serialize_entry(k, &Field(v))?;
                }
                ser.end()
            }

            /// Deserialize a `BTreeMap`, parsing its values with the parent module's adapter.
            ///
            /// # Errors
            ///
            /// Returns a deserializer error if the input is not a map or any key or value fails to deserialize.
            pub fn deserialize<'de, K, D>(deserializer: D) -> Result<BTreeMap<K, $ty>, D::Error>
            where
                K: Ord + Deserialize<'de>,
                D: Deserializer<'de>,
            {
                BTreeMap::<K, Field<$ty>>::deserialize(deserializer)
                    .map(|m| m.into_iter().map(|(k, w)| (k, w.0)).collect())
            }
        }
    };
}
