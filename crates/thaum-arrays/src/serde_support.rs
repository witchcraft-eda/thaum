//! Runtime owners use component Serde implementations without erasing units.
use crate::{DynamicMatrix, DynamicVector, MatrixView, SharedMatrix, SharedVector};
use alloc::vec::Vec;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

impl<Q: Serialize, B: core::ops::Deref> Serialize for DynamicVector<Q, B>
where
    B::Target: AsRef<[Q]>,
{
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_slice().serialize(serializer)
    }
}

impl<'de, Q: Deserialize<'de>> Deserialize<'de> for DynamicVector<Q> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::<Q>::deserialize(deserializer).map(Self::from)
    }
}

impl<Q: Serialize, B: core::ops::Deref> Serialize for DynamicMatrix<Q, B>
where
    B::Target: AsRef<[Q]>,
{
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Explicit dimensions preserve 0×N and N×0 shapes that nested rows lose.
        #[derive(Serialize)]
        struct MatrixRef<'a, Q> {
            rows: usize,
            cols: usize,
            data: LogicalData<'a, Q>,
        }

        MatrixRef {
            rows: self.nrows(),
            cols: self.ncols(),
            data: LogicalData(self.view()),
        }
        .serialize(serializer)
    }
}

// Serialize only logical row-major entries. Padding is neither read nor packed,
// and components need not be Clone. Layout remains a storage concern.
struct LogicalData<'a, Q>(MatrixView<'a, Q>);

impl<Q: Serialize> Serialize for LogicalData<'_, Q> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for q in self.0.iter() {
            seq.serialize_element(q)?;
        }
        seq.end()
    }
}

impl<'de, Q: Deserialize<'de>> Deserialize<'de> for DynamicMatrix<Q> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct MatrixData<Q> {
            rows: usize,
            cols: usize,
            data: Vec<Q>,
        }

        let matrix = MatrixData::deserialize(deserializer)?;

        Self::from_row_major_vec(matrix.rows, matrix.cols, matrix.data)
            .map_err(serde::de::Error::custom)
    }
}

impl<'de, Q: Deserialize<'de>> Deserialize<'de> for SharedVector<Q> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        DynamicVector::<Q>::deserialize(deserializer).map(DynamicVector::into_shared)
    }
}

impl<'de, Q: Deserialize<'de>> Deserialize<'de> for SharedMatrix<Q> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        DynamicMatrix::<Q>::deserialize(deserializer).map(DynamicMatrix::into_shared)
    }
}
