//! Multi-channel [`Dataset`] sharing a single validated `Arc<[X]>` independent axis.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::{SeriesError, Trace, TraceError, UnitSeries};
use thaum::{ParseQuantityError, SampleValue, SeriesSample};

/// A typed [`Trace`] sharing an `Arc<[X]>` axis extracted from a [`Dataset`].
pub type SharedTrace<X, Y> = Trace<X, Y, Arc<[X]>, Vec<Y>>;

/// A collection of named measurement columns aligned to one shared, strictly increasing
/// independent axis (`Arc<[X]>`). Extracting a typed [`Trace`] clones only the `Arc` handle
/// for the axis rather than copying the coordinate array.
#[derive(Clone, Debug, PartialEq)]
pub struct Dataset<X> {
    axis: Arc<[X]>,
    columns: BTreeMap<String, UnitSeries>,
}

fn validate_axis<X: SampleValue>(axis: &[X]) -> Result<(), TraceError> {
    if axis.len() < 2 {
        return Err(TraceError::TooFewKnots {
            axis: 0,
            count: axis.len(),
        });
    }
    let first = axis[0].sample_value();
    if !first.is_finite() {
        return Err(TraceError::NonFiniteKnot { axis: 0, index: 0 });
    }
    let mut prev = first;
    for (index, &x) in axis.iter().enumerate().skip(1) {
        let cur = x.sample_value();
        if !cur.is_finite() {
            return Err(TraceError::NonFiniteKnot { axis: 0, index });
        }
        if cur <= prev {
            return Err(TraceError::NonIncreasing { axis: 0, index });
        }
        prev = cur;
    }
    if !(prev - first).is_finite() {
        return Err(TraceError::AxisTooWide { axis: 0 });
    }
    Ok(())
}

impl<X: SampleValue> Dataset<X> {
    /// Create an empty multi-channel dataset over a validated strictly increasing axis.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if `axis` has fewer than two points, contains a non-finite
    /// value, is not strictly increasing, or spans a non-finite width.
    pub fn new(axis: Vec<X>) -> Result<Self, TraceError> {
        validate_axis(&axis)?;
        Ok(Self {
            axis: Arc::from(axis),
            columns: BTreeMap::new(),
        })
    }

    /// Create a dataset from an already-shared `Arc<[X]>` axis.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if `axis` has fewer than two points, contains a non-finite
    /// value, is not strictly increasing, or spans a non-finite width.
    pub fn from_shared_axis(axis: Arc<[X]>) -> Result<Self, TraceError> {
        validate_axis(&axis)?;
        Ok(Self {
            axis,
            columns: BTreeMap::new(),
        })
    }

    /// Borrow the shared independent axis slice.
    #[inline]
    pub fn axis(&self) -> &[X] {
        &self.axis
    }

    /// Clone the `Arc` handle to the shared independent axis.
    #[inline]
    pub fn shared_axis(&self) -> Arc<[X]> {
        Arc::clone(&self.axis)
    }

    /// Number of points along the shared axis.
    #[inline]
    pub fn len(&self) -> usize {
        self.axis.len()
    }

    /// Always `false` for a valid dataset.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.axis.is_empty()
    }

    /// Number of named signal columns stored in the dataset.
    #[inline]
    pub fn column_count(&self) -> usize {
        self.columns.len()
    }

    /// Iterator over column names in deterministic sorted order.
    pub fn column_names(&self) -> impl Iterator<Item = &str> {
        self.columns.keys().map(String::as_str)
    }

    /// Borrow a runtime-typed column by name.
    pub fn column(&self, name: &str) -> Option<&UnitSeries> {
        self.columns.get(name)
    }

    /// Insert a runtime-typed [`UnitSeries`] column after checking that its length matches the axis.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::LengthMismatch`] if `series.len()` does not match the
    /// dataset axis length.
    pub fn insert_column(
        &mut self,
        name: impl Into<String>,
        series: UnitSeries,
    ) -> Result<(), SeriesError> {
        if series.len() != self.axis.len() {
            return Err(SeriesError::LengthMismatch {
                samples: series.len(),
                coordinates: self.axis.len(),
            });
        }
        self.columns.insert(name.into(), series);
        Ok(())
    }

    /// Insert a strongly-typed sample slice as a named column.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if `values.len()` does not match the dataset axis
    /// length or if converting `values` into a [`UnitSeries`] fails.
    pub fn insert_samples<Y: SeriesSample>(
        &mut self,
        name: impl Into<String>,
        values: &[Y],
    ) -> Result<(), ParseQuantityError> {
        if values.len() != self.axis.len() {
            return Err(ParseQuantityError::new(format!(
                "column length {} does not match axis length {}",
                values.len(),
                self.axis.len()
            )));
        }
        let series = UnitSeries::from_samples(values)?;
        self.columns.insert(name.into(), series);
        Ok(())
    }

    /// Extract a named column as a strongly-typed [`Trace`] sharing this dataset's `Arc<[X]>` axis.
    ///
    /// # Errors
    ///
    /// Returns [`ParseQuantityError`] if no column named `name` exists, if the column
    /// cannot be converted to `Y`, or if constructing the [`Trace`] fails.
    pub fn trace<Y: SeriesSample>(
        &self,
        name: &str,
    ) -> Result<SharedTrace<X, Y>, ParseQuantityError> {
        let col = self
            .columns
            .get(name)
            .ok_or_else(|| ParseQuantityError::new(format!("unknown dataset column '{name}'")))?;
        let values = col.to_samples::<Y>()?;
        Trace::from_columns(Arc::clone(&self.axis), values)
            .map_err(|e| ParseQuantityError::new(e.to_string()))
    }
}

#[cfg(feature = "serde")]
mod serialization {
    use super::*;
    use serde::{
        Deserialize, Deserializer, Serialize, Serializer,
        de::Error as _,
        ser::{Error as _, SerializeStruct},
    };

    impl<X: SeriesSample> Serialize for Dataset<X> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let axis = UnitSeries::from_samples(&self.axis).map_err(S::Error::custom)?;
            let mut st = serializer.serialize_struct("Dataset", 2)?;
            st.serialize_field("axis", &axis)?;
            st.serialize_field("columns", &self.columns)?;
            st.end()
        }
    }

    impl<'de, X: SeriesSample> Deserialize<'de> for Dataset<X> {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct RawDataset {
                axis: UnitSeries,
                columns: BTreeMap<String, UnitSeries>,
            }

            let raw = RawDataset::deserialize(deserializer)?;
            let axis = raw.axis.to_samples::<X>().map_err(D::Error::custom)?;
            let mut ds = Self::new(axis).map_err(D::Error::custom)?;
            for (name, series) in raw.columns {
                ds.insert_column(name, series).map_err(D::Error::custom)?;
            }
            Ok(ds)
        }
    }
}
