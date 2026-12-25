use super::{Catalog, CatalogQuantity};
use core::marker::PhantomData;

impl Catalog {
    /// Deserialize a quantity string with this catalog explicitly supplied as context.
    ///
    /// # Errors
    ///
    /// Returns a deserializer error if the input is not a string or fails to parse as
    /// `Q` under this catalog.
    pub fn deserialize<'de, Q: CatalogQuantity, D: serde::Deserializer<'de>>(
        &self,
        deserializer: D,
    ) -> Result<Q, D::Error> {
        crate::serde_support::deserialize_with(
            deserializer,
            "a quantity string containing a value and units from the supplied catalog",
            |text| self.parse(text),
        )
    }

    /// Make a Serde seed for embedding this catalog in a larger deserialization flow.
    pub fn seed<Q: CatalogQuantity>(&self) -> CatalogSeed<'_, Q> {
        CatalogSeed {
            catalog: self,
            quantity: PhantomData,
        }
    }
}

/// A quantity deserialization seed carrying an explicit catalog.
#[derive(Debug)]
pub struct CatalogSeed<'a, Q> {
    catalog: &'a Catalog,
    quantity: PhantomData<fn() -> Q>,
}

impl<'de, Q: CatalogQuantity> serde::de::DeserializeSeed<'de> for CatalogSeed<'_, Q> {
    type Value = Q;

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<Q, D::Error> {
        self.catalog.deserialize(deserializer)
    }
}
