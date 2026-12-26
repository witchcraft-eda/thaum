//! Opt-in Apache Arrow and Apache Parquet columnar export and import for `thaum-series`.
//!
//! Every exported Arrow [`Field`] carries explicit unit metadata ([`META_PREFIX`],
//! [`META_UNIT`], and optional [`META_QUANTITY_KIND`]), and every [`Schema`] identifies the
//! independent axis via [`META_AXIS_COLUMN`] so physical units round-trip losslessly.

use alloc::borrow::ToOwned;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use arrow_array::{Array, ArrayRef, Float64Array, RecordBatch};
use arrow_schema::{ArrowError, DataType, Field, Schema};
use thaum::{ParseQuantityError, QuantityKind, SeriesSample};

use crate::{Dataset, SeriesError, Trace, TraceError, UnitSeries, WaveformPyramid};

/// Arrow field metadata key storing the canonical ASCII base unit symbol (for example `"V"` or `"s"`).
pub const META_UNIT: &str = "thaum.unit";

/// Arrow field metadata key storing the canonical ASCII SI prefix (for example `"m"`, `"n"`, or `""`).
pub const META_PREFIX: &str = "thaum.prefix";

/// Arrow field metadata key storing the nominal [`QuantityKind`] name (for example `"voltage"`).
pub const META_QUANTITY_KIND: &str = "thaum.quantity_kind";

/// Arrow schema metadata key naming the independent axis column.
pub const META_AXIS_COLUMN: &str = "thaum.axis_column";

/// Arrow schema metadata key recording the pyramid level index (`"0"` for raw samples, `"1"`+ for coarse buckets).
pub const META_LOD_LEVEL: &str = "thaum.lod_level";

/// Arrow schema metadata key recording the pyramid fanout factor.
pub const META_LOD_FANOUT: &str = "thaum.lod_fanout";

/// Parquet footer `KeyValue` metadata key storing compact embedded LOD pyramid summaries
/// (versioned binary-LE Base64 on write; decodes both binary and legacy JSON on read).
pub const META_LOD_PYRAMID_JSON: &str = "thaum.lod_pyramids";

/// Errors returned when converting between `thaum-series` types and Apache Arrow / Parquet.
#[derive(Debug, thiserror::Error)]
pub enum ArrowSeriesError {
    /// Underlying Apache Arrow schema or array error.
    #[error("arrow error: {0}")]
    Arrow(#[from] ArrowError),
    /// Underlying Apache Parquet read or write error.
    #[cfg(feature = "parquet")]
    #[error("parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    /// Unit header parsing or typed sample conversion error.
    #[error("unit or quantity error: {0}")]
    Parse(#[from] ParseQuantityError),
    /// Multi-channel series operation error.
    #[error("series error: {0}")]
    Series(#[from] SeriesError),
    /// Underlying trace or pyramid validation error.
    #[error("trace error: {0}")]
    Trace(#[from] TraceError),
    /// Arrow schema or embedded metadata failed validation.
    #[error("invalid arrow schema: {0}")]
    InvalidSchema(String),
}

/// Compact numeric 4-tuple `(first, min, max, last)` summary of a single coarse LOD pyramid
/// bucket stored in Parquet footer metadata.
///
/// Coordinates `x_start`, `x_min`, `x_max`, and `x_end` use the axis column's stored
/// `(prefix, unit)` scale; `y_first`, `y_min`, `y_max`, and `y_last` use the signal column's
/// stored scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodBucketSummary {
    /// Coarse pyramid level index (`1` for the first coarse level, `2` for the next, etc.).
    pub level: usize,
    /// Axis coordinate of the first raw sample covered by this bucket.
    pub x_start: f64,
    /// Value of the first raw sample covered by this bucket.
    pub y_first: f64,
    /// Axis coordinate of the minimum value inside this bucket.
    pub x_min: f64,
    /// Minimum value inside this bucket.
    pub y_min: f64,
    /// Axis coordinate of the maximum value inside this bucket.
    pub x_max: f64,
    /// Maximum value inside this bucket.
    pub y_max: f64,
    /// Axis coordinate of the last raw sample covered by this bucket.
    pub x_end: f64,
    /// Value of the last raw sample covered by this bucket.
    pub y_last: f64,
}

fn unit_series_to_field(name: &str, series: &UnitSeries) -> Field {
    let mut meta = BTreeMap::new();
    meta.insert(META_PREFIX.to_owned(), series.prefix().to_owned());
    meta.insert(META_UNIT.to_owned(), series.unit().to_owned());

    if let Some(kind) = series.quantity_kind() {
        meta.insert(META_QUANTITY_KIND.to_owned(), kind.as_str().to_owned());
    }

    Field::new(name, DataType::Float64, false).with_metadata(meta)
}

fn array_to_f64_vec(col_name: &str, array: &ArrayRef) -> Result<Vec<f64>, ArrowSeriesError> {
    let arr = array
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| {
            ArrowSeriesError::InvalidSchema(format!(
                "column '{col_name}' must have Float64 data type, found {}",
                array.data_type()
            ))
        })?;

    if arr.null_count() > 0 {
        return Err(ArrowSeriesError::InvalidSchema(format!(
            "column '{col_name}' contains {} null values",
            arr.null_count()
        )));
    }

    Ok(arr.values().to_vec())
}

fn field_to_unit_series(field: &Field, values: Vec<f64>) -> Result<UnitSeries, ArrowSeriesError> {
    let unit = field.metadata().get(META_UNIT).ok_or_else(|| {
        ArrowSeriesError::InvalidSchema(format!(
            "column '{}' is missing required '{}' metadata",
            field.name(),
            META_UNIT
        ))
    })?;

    let prefix = field.metadata().get(META_PREFIX).map_or("", String::as_str);

    let mut series = UnitSeries::new(prefix, unit, values)?;

    if let Some(kind_name) = field.metadata().get(META_QUANTITY_KIND) {
        let kind = QuantityKind::from_name(kind_name).ok_or_else(|| {
            ArrowSeriesError::InvalidSchema(format!(
                "unknown quantity kind '{kind_name}' on column '{}'",
                field.name()
            ))
        })?;

        series = series.with_kind(kind)?;
    }

    Ok(series)
}

fn schema_and_columns_to_dataset<X: SeriesSample>(
    schema: &Schema,
    columns: Vec<Vec<f64>>,
) -> Result<Dataset<X>, ArrowSeriesError> {
    if schema.fields().len() != columns.len() {
        return Err(ArrowSeriesError::InvalidSchema(format!(
            "schema has {} fields but {} columns were decoded",
            schema.fields().len(),
            columns.len()
        )));
    }

    let axis_name = schema.metadata().get(META_AXIS_COLUMN).ok_or_else(|| {
        ArrowSeriesError::InvalidSchema(format!(
            "schema is missing required '{META_AXIS_COLUMN}' metadata"
        ))
    })?;

    let axis_idx = schema.index_of(axis_name)?;

    let mut named_columns = Vec::with_capacity(columns.len());

    for (field, values) in schema.fields().iter().zip(columns) {
        let series = field_to_unit_series(field, values)?;
        named_columns.push((field.name().clone(), series));
    }

    let axis_samples = named_columns[axis_idx].1.to_samples::<X>()?;
    let mut dataset = Dataset::new(axis_samples)?;

    for (idx, (name, series)) in named_columns.into_iter().enumerate() {
        if idx == axis_idx {
            continue;
        }

        dataset.insert_column(name, series)?;
    }

    Ok(dataset)
}

/// Export a multi-channel [`Dataset`] as an Apache Arrow [`RecordBatch`] with explicit
/// unit metadata on every column and [`META_AXIS_COLUMN`] in schema metadata.
///
/// # Errors
///
/// Returns [`ArrowSeriesError::InvalidSchema`] if `axis_name` is empty or collides with a
/// signal column in `dataset`, [`ArrowSeriesError::Parse`] if converting the axis into a
/// [`UnitSeries`] fails, or [`ArrowSeriesError::Arrow`] if building the [`RecordBatch`] fails.
pub fn dataset_to_record_batch<X: SeriesSample>(
    dataset: &Dataset<X>,
    axis_name: &str,
) -> Result<RecordBatch, ArrowSeriesError> {
    if axis_name.is_empty() {
        return Err(ArrowSeriesError::InvalidSchema(
            "axis column name must not be empty".to_owned(),
        ));
    }

    if dataset.column(axis_name).is_some() {
        return Err(ArrowSeriesError::InvalidSchema(format!(
            "axis column name '{axis_name}' collides with an existing dataset column"
        )));
    }

    let axis_series = UnitSeries::from_samples(dataset.axis())?;

    let mut fields = Vec::with_capacity(1 + dataset.column_count());
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(1 + dataset.column_count());

    fields.push(unit_series_to_field(axis_name, &axis_series));
    arrays.push(Arc::new(Float64Array::from(axis_series.into_values())));

    for name in dataset.column_names() {
        let series = dataset
            .column(name)
            .expect("column_names iterator only yields existing keys");

        fields.push(unit_series_to_field(name, series));
        arrays.push(Arc::new(Float64Array::from_iter_values(
            series.values().iter().copied(),
        )));
    }

    let mut schema_meta = BTreeMap::new();
    schema_meta.insert(META_AXIS_COLUMN.to_owned(), axis_name.to_owned());

    let schema = Arc::new(Schema::new_with_metadata(fields, schema_meta));

    Ok(RecordBatch::try_new(schema, arrays)?)
}

/// Reconstruct a typed multi-channel [`Dataset`] from an Apache Arrow [`RecordBatch`]
/// carrying `thaum` unit metadata.
///
/// # Errors
///
/// Returns [`ArrowSeriesError::InvalidSchema`] if required metadata is missing, a column is
/// not non-null `Float64`, or a quantity kind is unknown; [`ArrowSeriesError::Arrow`] if the
/// named axis column does not exist; [`ArrowSeriesError::Parse`] if unit headers or samples
/// are incompatible with `X`; or [`ArrowSeriesError::Trace`] / [`ArrowSeriesError::Series`]
/// if validating the dataset fails.
pub fn dataset_from_record_batch<X: SeriesSample>(
    batch: &RecordBatch,
) -> Result<Dataset<X>, ArrowSeriesError> {
    let schema = batch.schema();
    let mut columns = Vec::with_capacity(batch.num_columns());

    for (idx, field) in schema.fields().iter().enumerate() {
        columns.push(array_to_f64_vec(field.name(), batch.column(idx))?);
    }

    schema_and_columns_to_dataset::<X>(&schema, columns)
}

/// Export a single typed [`Trace`] as a two-column Apache Arrow [`RecordBatch`] with
/// explicit unit metadata on both columns.
///
/// # Errors
///
/// Returns [`ArrowSeriesError::InvalidSchema`] if `axis_name` or `value_name` is empty or
/// equal, [`ArrowSeriesError::Parse`] if converting samples into [`UnitSeries`] fails, or
/// [`ArrowSeriesError::Arrow`] if constructing the [`RecordBatch`] fails.
pub fn trace_to_record_batch<X, Y, A, B>(
    trace: &Trace<X, Y, A, B>,
    axis_name: &str,
    value_name: &str,
) -> Result<RecordBatch, ArrowSeriesError>
where
    X: SeriesSample,
    Y: SeriesSample,
    A: AsRef<[X]>,
    B: AsRef<[Y]>,
{
    if axis_name.is_empty() || value_name.is_empty() {
        return Err(ArrowSeriesError::InvalidSchema(
            "axis and value column names must not be empty".to_owned(),
        ));
    }

    if axis_name == value_name {
        return Err(ArrowSeriesError::InvalidSchema(format!(
            "axis and value column names must differ, both were '{axis_name}'"
        )));
    }

    let axis_series = UnitSeries::from_samples(trace.axis())?;
    let value_series = UnitSeries::from_samples(trace.values())?;

    let fields = alloc::vec![
        unit_series_to_field(axis_name, &axis_series),
        unit_series_to_field(value_name, &value_series),
    ];

    let arrays: Vec<ArrayRef> = alloc::vec![
        Arc::new(Float64Array::from(axis_series.into_values())),
        Arc::new(Float64Array::from(value_series.into_values())),
    ];

    let mut schema_meta = BTreeMap::new();
    schema_meta.insert(META_AXIS_COLUMN.to_owned(), axis_name.to_owned());

    let schema = Arc::new(Schema::new_with_metadata(fields, schema_meta));

    Ok(RecordBatch::try_new(schema, arrays)?)
}

/// Reconstruct a typed [`Trace`] from named `axis_name` and `value_name` columns in an
/// Apache Arrow [`RecordBatch`].
///
/// # Errors
///
/// Returns [`ArrowSeriesError::Arrow`] if either column is absent from `batch`,
/// [`ArrowSeriesError::InvalidSchema`] if either column is not non-null `Float64` or lacks
/// valid unit metadata, [`ArrowSeriesError::Parse`] if units or values are incompatible with
/// `X` or `Y`, or [`ArrowSeriesError::Trace`] if the resulting trace fails validation.
pub fn trace_from_record_batch<X: SeriesSample, Y: SeriesSample>(
    batch: &RecordBatch,
    axis_name: &str,
    value_name: &str,
) -> Result<Trace<X, Y>, ArrowSeriesError> {
    let schema = batch.schema();
    let axis_idx = schema.index_of(axis_name)?;
    let value_idx = schema.index_of(value_name)?;

    let axis_vals = array_to_f64_vec(axis_name, batch.column(axis_idx))?;
    let value_vals = array_to_f64_vec(value_name, batch.column(value_idx))?;

    let axis_series = field_to_unit_series(schema.field(axis_idx), axis_vals)?;
    let value_series = field_to_unit_series(schema.field(value_idx), value_vals)?;

    let xs = axis_series.to_samples::<X>()?;
    let ys = value_series.to_samples::<Y>()?;

    Ok(Trace::new(xs, ys)?)
}

/// Export all levels of a [`WaveformPyramid`] as a vector of typed Arrow [`RecordBatch`]es.
///
/// Batch `0` holds the full-resolution level-0 waveform (`axis_name`, `value_name`). Each
/// subsequent batch `level >= 1` holds the coarse 4-tuple [`crate::PyramidBucket`] table with
/// columns `x_start`, `y_first`, `x_min`, `y_min`, `x_max`, `y_max`, `x_end`, and `y_last`,
/// each carrying explicit unit metadata and schema-level [`META_LOD_LEVEL`] and
/// [`META_LOD_FANOUT`] annotations.
///
/// # Errors
///
/// Returns [`ArrowSeriesError::InvalidSchema`] if `axis_name` or `value_name` is empty or
/// equal, [`ArrowSeriesError::Parse`] if converting any level column into a [`UnitSeries`]
/// fails, or [`ArrowSeriesError::Arrow`] if constructing any [`RecordBatch`] fails.
pub fn pyramid_to_record_batches<X: SeriesSample, Y: SeriesSample>(
    pyramid: &WaveformPyramid<X, Y>,
    axis_name: &str,
    value_name: &str,
) -> Result<Vec<RecordBatch>, ArrowSeriesError> {
    if axis_name.is_empty() || value_name.is_empty() {
        return Err(ArrowSeriesError::InvalidSchema(
            "axis and value column names must not be empty".to_owned(),
        ));
    }

    if axis_name == value_name {
        return Err(ArrowSeriesError::InvalidSchema(format!(
            "axis and value column names must differ, both were '{axis_name}'"
        )));
    }

    let fanout_str = pyramid.fanout().to_string();
    let mut batches = Vec::with_capacity(pyramid.level_count());

    // Level 0: full-resolution raw waveform.
    let axis_series = UnitSeries::from_samples(pyramid.axis())?;
    let value_series = UnitSeries::from_samples(pyramid.values())?;

    let l0_fields = alloc::vec![
        unit_series_to_field(axis_name, &axis_series),
        unit_series_to_field(value_name, &value_series),
    ];

    let l0_arrays: Vec<ArrayRef> = alloc::vec![
        Arc::new(Float64Array::from(axis_series.into_values())),
        Arc::new(Float64Array::from(value_series.into_values())),
    ];

    let mut l0_meta = BTreeMap::new();
    l0_meta.insert(META_AXIS_COLUMN.to_owned(), axis_name.to_owned());
    l0_meta.insert(META_LOD_LEVEL.to_owned(), "0".to_owned());
    l0_meta.insert(META_LOD_FANOUT.to_owned(), fanout_str.clone());

    let l0_schema = Arc::new(Schema::new_with_metadata(l0_fields, l0_meta));
    batches.push(RecordBatch::try_new(l0_schema, l0_arrays)?);

    // Coarse levels 1..level_count(): typed bucket summary tables.
    for level in 1..pyramid.level_count() {
        let buckets = pyramid
            .level_buckets(level)
            .expect("coarse level index within level_count");

        let mut x_start = Vec::with_capacity(buckets.len());
        let mut y_first = Vec::with_capacity(buckets.len());
        let mut x_min = Vec::with_capacity(buckets.len());
        let mut y_min = Vec::with_capacity(buckets.len());
        let mut x_max = Vec::with_capacity(buckets.len());
        let mut y_max = Vec::with_capacity(buckets.len());
        let mut x_end = Vec::with_capacity(buckets.len());
        let mut y_last = Vec::with_capacity(buckets.len());

        for bucket in buckets {
            x_start.push(bucket.x_start);
            y_first.push(bucket.y_first);
            x_min.push(bucket.x_min);
            y_min.push(bucket.y_min);
            x_max.push(bucket.x_max);
            y_max.push(bucket.y_max);
            x_end.push(bucket.x_end);
            y_last.push(bucket.y_last);
        }

        let s_x_start = UnitSeries::from_samples(&x_start)?;
        let s_y_first = UnitSeries::from_samples(&y_first)?;
        let s_x_min = UnitSeries::from_samples(&x_min)?;
        let s_y_min = UnitSeries::from_samples(&y_min)?;
        let s_x_max = UnitSeries::from_samples(&x_max)?;
        let s_y_max = UnitSeries::from_samples(&y_max)?;
        let s_x_end = UnitSeries::from_samples(&x_end)?;
        let s_y_last = UnitSeries::from_samples(&y_last)?;

        let fields = alloc::vec![
            unit_series_to_field("x_start", &s_x_start),
            unit_series_to_field("y_first", &s_y_first),
            unit_series_to_field("x_min", &s_x_min),
            unit_series_to_field("y_min", &s_y_min),
            unit_series_to_field("x_max", &s_x_max),
            unit_series_to_field("y_max", &s_y_max),
            unit_series_to_field("x_end", &s_x_end),
            unit_series_to_field("y_last", &s_y_last),
        ];

        let arrays: Vec<ArrayRef> = alloc::vec![
            Arc::new(Float64Array::from(s_x_start.into_values())),
            Arc::new(Float64Array::from(s_y_first.into_values())),
            Arc::new(Float64Array::from(s_x_min.into_values())),
            Arc::new(Float64Array::from(s_y_min.into_values())),
            Arc::new(Float64Array::from(s_x_max.into_values())),
            Arc::new(Float64Array::from(s_y_max.into_values())),
            Arc::new(Float64Array::from(s_x_end.into_values())),
            Arc::new(Float64Array::from(s_y_last.into_values())),
        ];

        let mut meta = BTreeMap::new();
        meta.insert(META_AXIS_COLUMN.to_owned(), axis_name.to_owned());
        meta.insert(META_LOD_LEVEL.to_owned(), level.to_string());
        meta.insert(META_LOD_FANOUT.to_owned(), fanout_str.clone());

        let schema = Arc::new(Schema::new_with_metadata(fields, meta));
        batches.push(RecordBatch::try_new(schema, arrays)?);
    }

    Ok(batches)
}

#[cfg(feature = "parquet")]
mod parquet_support {
    use alloc::borrow::ToOwned;
    use alloc::collections::BTreeMap;
    use alloc::format;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    use arrow_array::{Array, Float64Array};
    use bytes::Bytes;
    use parquet::arrow::ArrowWriter;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::file::metadata::KeyValue;
    use parquet::file::properties::WriterProperties;
    use thaum::SeriesSample;

    use super::{
        ArrowSeriesError, LodBucketSummary, META_LOD_PYRAMID_JSON, dataset_to_record_batch,
        schema_and_columns_to_dataset,
    };
    use crate::pyramid::{PyramidBucket, build_coarse_levels_borrowed};
    use crate::{Dataset, TraceError};

    /// Versioned ASCII prefix identifying compact binary-LE Base64 LOD pyramid metadata.
    const LOD_BINARY_PREFIX: &str = "THLOD1:";

    const BASE64_TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    const BASE64_DECODE: [u8; 256] = {
        let mut table = [0xFFu8; 256];
        let mut i = 0usize;

        while i < 64 {
            table[BASE64_TABLE[i] as usize] = i as u8;
            i += 1;
        }

        table
    };

    const BYTES_PER_BUCKET: usize = 8 * 8;

    type ColumnCoarseLevels<'a> = (&'a str, Vec<Vec<PyramidBucket<f64, f64>>>);

    fn encode_base64_with_prefix(prefix: &str, input: &[u8]) -> String {
        let encoded_len = input.len().div_ceil(3) * 4;
        let mut out = Vec::with_capacity(prefix.len() + encoded_len);

        out.extend_from_slice(prefix.as_bytes());

        let (chunks, rem) = input.as_chunks::<3>();

        for &[b0, b1, b2] in chunks {
            let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);

            out.push(BASE64_TABLE[((n >> 18) & 0x3F) as usize]);
            out.push(BASE64_TABLE[((n >> 12) & 0x3F) as usize]);
            out.push(BASE64_TABLE[((n >> 6) & 0x3F) as usize]);
            out.push(BASE64_TABLE[(n & 0x3F) as usize]);
        }

        match rem {
            [b0] => {
                let n = u32::from(*b0) << 16;

                out.push(BASE64_TABLE[((n >> 18) & 0x3F) as usize]);
                out.push(BASE64_TABLE[((n >> 12) & 0x3F) as usize]);
                out.push(b'=');
                out.push(b'=');
            }
            [b0, b1] => {
                let n = (u32::from(*b0) << 16) | (u32::from(*b1) << 8);

                out.push(BASE64_TABLE[((n >> 18) & 0x3F) as usize]);
                out.push(BASE64_TABLE[((n >> 12) & 0x3F) as usize]);
                out.push(BASE64_TABLE[((n >> 6) & 0x3F) as usize]);
                out.push(b'=');
            }
            _ => {}
        }

        String::from_utf8(out).expect("ASCII prefix and Base64 output are valid UTF-8")
    }

    fn decode_base64(input: &str) -> Result<Vec<u8>, ArrowSeriesError> {
        let bytes = input.as_bytes();

        if !bytes.len().is_multiple_of(4) {
            return Err(ArrowSeriesError::InvalidSchema(
                "malformed binary LOD pyramid Base64 length".to_owned(),
            ));
        }

        if bytes.is_empty() {
            return Ok(Vec::new());
        }

        let quad_count = bytes.len() / 4;
        let padding = usize::from(bytes[bytes.len() - 1] == b'=')
            + usize::from(bytes[bytes.len() - 2] == b'=');
        let mut out = Vec::with_capacity(quad_count * 3 - padding);

        let (quads, _) = bytes.as_chunks::<4>();

        for (quad_idx, &[c0, c1, c2, c3]) in quads.iter().enumerate() {
            let is_last = quad_idx + 1 == quads.len();

            let v0 = BASE64_DECODE[c0 as usize];
            let v1 = BASE64_DECODE[c1 as usize];

            if v0 == 0xFF || v1 == 0xFF {
                return Err(ArrowSeriesError::InvalidSchema(
                    "invalid Base64 character in binary LOD pyramid metadata".to_owned(),
                ));
            }

            if c2 == b'=' {
                if !is_last || c3 != b'=' || (v1 & 0x0F) != 0 {
                    return Err(ArrowSeriesError::InvalidSchema(
                        "invalid Base64 padding in binary LOD pyramid metadata".to_owned(),
                    ));
                }

                out.push((v0 << 2) | (v1 >> 4));
            } else if c3 == b'=' {
                let v2 = BASE64_DECODE[c2 as usize];

                if !is_last || v2 == 0xFF || (v2 & 0x03) != 0 {
                    return Err(ArrowSeriesError::InvalidSchema(
                        "invalid Base64 padding in binary LOD pyramid metadata".to_owned(),
                    ));
                }

                out.push((v0 << 2) | (v1 >> 4));
                out.push((v1 << 4) | (v2 >> 2));
            } else {
                let v2 = BASE64_DECODE[c2 as usize];
                let v3 = BASE64_DECODE[c3 as usize];

                if v2 == 0xFF || v3 == 0xFF {
                    return Err(ArrowSeriesError::InvalidSchema(
                        "invalid Base64 character in binary LOD pyramid metadata".to_owned(),
                    ));
                }

                out.push((v0 << 2) | (v1 >> 4));
                out.push((v1 << 4) | (v2 >> 2));
                out.push((v2 << 6) | v3);
            }
        }

        Ok(out)
    }

    #[inline]
    fn push_clean_f64_le(out: &mut Vec<u8>, value: f64) -> Result<(), ArrowSeriesError> {
        if !value.is_finite() {
            return Err(ArrowSeriesError::InvalidSchema(
                "cannot encode non-finite LOD bucket coordinate".to_owned(),
            ));
        }

        let clean = if value == 0.0 { 0.0 } else { value };
        out.extend_from_slice(&clean.to_le_bytes());

        Ok(())
    }

    fn encode_lod_pyramids_binary(
        fanout: usize,
        columns: &[ColumnCoarseLevels<'_>],
    ) -> Result<String, ArrowSeriesError> {
        let fanout_u64 = u64::try_from(fanout).map_err(|_| {
            ArrowSeriesError::InvalidSchema("LOD fanout exceeds u64 range".to_owned())
        })?;
        let col_count_u32 = u32::try_from(columns.len()).map_err(|_| {
            ArrowSeriesError::InvalidSchema("LOD column count exceeds u32 range".to_owned())
        })?;

        let mut bin_len = 8usize + 4usize;

        for (name, levels) in columns {
            bin_len = bin_len.checked_add(4 + name.len() + 4).ok_or_else(|| {
                ArrowSeriesError::InvalidSchema("LOD metadata size overflow".to_owned())
            })?;

            for buckets in levels {
                let buckets_bytes = buckets
                    .len()
                    .checked_mul(BYTES_PER_BUCKET)
                    .and_then(|n| n.checked_add(8))
                    .ok_or_else(|| {
                        ArrowSeriesError::InvalidSchema("LOD metadata size overflow".to_owned())
                    })?;

                bin_len = bin_len.checked_add(buckets_bytes).ok_or_else(|| {
                    ArrowSeriesError::InvalidSchema("LOD metadata size overflow".to_owned())
                })?;
            }
        }

        let mut raw = Vec::with_capacity(bin_len);

        raw.extend_from_slice(&fanout_u64.to_le_bytes());
        raw.extend_from_slice(&col_count_u32.to_le_bytes());

        for (name, levels) in columns {
            let name_bytes = name.as_bytes();
            let name_len = u32::try_from(name_bytes.len()).map_err(|_| {
                ArrowSeriesError::InvalidSchema("LOD column name length exceeds u32".to_owned())
            })?;
            let level_count = u32::try_from(levels.len()).map_err(|_| {
                ArrowSeriesError::InvalidSchema("LOD level count exceeds u32".to_owned())
            })?;

            raw.extend_from_slice(&name_len.to_le_bytes());
            raw.extend_from_slice(name_bytes);
            raw.extend_from_slice(&level_count.to_le_bytes());

            for (level_idx, buckets) in levels.iter().enumerate() {
                let level_u32 = u32::try_from(level_idx + 1).map_err(|_| {
                    ArrowSeriesError::InvalidSchema("LOD level index exceeds u32".to_owned())
                })?;
                let bucket_count = u32::try_from(buckets.len()).map_err(|_| {
                    ArrowSeriesError::InvalidSchema("LOD bucket count exceeds u32".to_owned())
                })?;

                raw.extend_from_slice(&level_u32.to_le_bytes());
                raw.extend_from_slice(&bucket_count.to_le_bytes());

                for bucket in buckets {
                    push_clean_f64_le(&mut raw, bucket.x_start)?;
                    push_clean_f64_le(&mut raw, bucket.y_first)?;
                    push_clean_f64_le(&mut raw, bucket.x_min)?;
                    push_clean_f64_le(&mut raw, bucket.y_min)?;
                    push_clean_f64_le(&mut raw, bucket.x_max)?;
                    push_clean_f64_le(&mut raw, bucket.y_max)?;
                    push_clean_f64_le(&mut raw, bucket.x_end)?;
                    push_clean_f64_le(&mut raw, bucket.y_last)?;
                }
            }
        }

        Ok(encode_base64_with_prefix(LOD_BINARY_PREFIX, &raw))
    }

    struct BinaryCursor<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> BinaryCursor<'a> {
        fn new(bytes: &'a [u8]) -> Self {
            Self { bytes, pos: 0 }
        }

        fn remaining(&self) -> usize {
            self.bytes.len().saturating_sub(self.pos)
        }

        fn read_exact(&mut self, len: usize) -> Result<&'a [u8], ArrowSeriesError> {
            let end = self.pos.checked_add(len).ok_or_else(|| {
                ArrowSeriesError::InvalidSchema("truncated binary LOD pyramid metadata".to_owned())
            })?;

            if end > self.bytes.len() {
                return Err(ArrowSeriesError::InvalidSchema(
                    "truncated binary LOD pyramid metadata".to_owned(),
                ));
            }

            let slice = &self.bytes[self.pos..end];
            self.pos = end;

            Ok(slice)
        }

        fn read_u32(&mut self) -> Result<u32, ArrowSeriesError> {
            let bytes = self.read_exact(4)?;

            Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }

        fn read_u64(&mut self) -> Result<u64, ArrowSeriesError> {
            let bytes = self.read_exact(8)?;

            Ok(u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]))
        }

        fn read_finite_f64(&mut self) -> Result<f64, ArrowSeriesError> {
            let bytes = self.read_exact(8)?;
            let value = f64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);

            if !value.is_finite() {
                return Err(ArrowSeriesError::InvalidSchema(
                    "non-finite float in binary LOD pyramid metadata".to_owned(),
                ));
            }

            Ok(value)
        }
    }

    fn decode_lod_pyramids_binary(
        encoded: &str,
    ) -> Result<BTreeMap<String, Vec<LodBucketSummary>>, ArrowSeriesError> {
        let raw = decode_base64(encoded)?;
        let mut cursor = BinaryCursor::new(&raw);

        let fanout_u64 = cursor.read_u64()?;
        let fanout = usize::try_from(fanout_u64).map_err(|_| {
            ArrowSeriesError::InvalidSchema(format!(
                "invalid LOD fanout {fanout_u64} in Parquet metadata"
            ))
        })?;

        if fanout < 2 {
            return Err(ArrowSeriesError::InvalidSchema(format!(
                "invalid LOD fanout {fanout} in Parquet metadata"
            )));
        }

        let col_count = cursor.read_u32()? as usize;
        let mut columns = BTreeMap::new();

        for _ in 0..col_count {
            let name_len = cursor.read_u32()? as usize;
            let name_bytes = cursor.read_exact(name_len)?;
            let col_name = core::str::from_utf8(name_bytes)
                .map_err(|_| {
                    ArrowSeriesError::InvalidSchema(
                        "invalid UTF-8 column name in binary LOD pyramid metadata".to_owned(),
                    )
                })?
                .to_owned();

            let level_count = cursor.read_u32()? as usize;
            let mut summaries = Vec::new();

            for _ in 0..level_count {
                let level = cursor.read_u32()? as usize;

                if level == 0 {
                    return Err(ArrowSeriesError::InvalidSchema(
                        "coarse LOD bucket level must be >= 1".to_owned(),
                    ));
                }

                let bucket_count = cursor.read_u32()? as usize;
                let needed_bytes = bucket_count.checked_mul(BYTES_PER_BUCKET).ok_or_else(|| {
                    ArrowSeriesError::InvalidSchema(
                        "truncated binary LOD pyramid metadata".to_owned(),
                    )
                })?;

                if needed_bytes > cursor.remaining() {
                    return Err(ArrowSeriesError::InvalidSchema(
                        "truncated binary LOD pyramid metadata".to_owned(),
                    ));
                }

                summaries.reserve(bucket_count);

                for _ in 0..bucket_count {
                    summaries.push(LodBucketSummary {
                        level,
                        x_start: cursor.read_finite_f64()?,
                        y_first: cursor.read_finite_f64()?,
                        x_min: cursor.read_finite_f64()?,
                        y_min: cursor.read_finite_f64()?,
                        x_max: cursor.read_finite_f64()?,
                        y_max: cursor.read_finite_f64()?,
                        x_end: cursor.read_finite_f64()?,
                        y_last: cursor.read_finite_f64()?,
                    });
                }
            }

            columns.insert(col_name, summaries);
        }

        if cursor.remaining() != 0 {
            return Err(ArrowSeriesError::InvalidSchema(
                "trailing bytes after binary LOD pyramid metadata".to_owned(),
            ));
        }

        Ok(columns)
    }

    fn decode_lod_pyramids(
        payload: &str,
    ) -> Result<BTreeMap<String, Vec<LodBucketSummary>>, ArrowSeriesError> {
        if let Some(encoded) = payload.strip_prefix(LOD_BINARY_PREFIX) {
            decode_lod_pyramids_binary(encoded)
        } else {
            decode_lod_pyramids_json(payload)
        }
    }

    struct JsonCursor<'a> {
        src: &'a str,
        pos: usize,
    }

    impl<'a> JsonCursor<'a> {
        fn new(src: &'a str) -> Self {
            Self { src, pos: 0 }
        }

        fn remaining(&self) -> &'a str {
            &self.src[self.pos..]
        }

        fn skip_ws(&mut self) {
            let trimmed = self.remaining().trim_start_matches([' ', '\t', '\r', '\n']);
            self.pos = self.src.len() - trimmed.len();
        }

        fn peek_byte(&self) -> Option<u8> {
            self.src.as_bytes().get(self.pos).copied()
        }

        fn expect_byte(&mut self, expected: u8) -> Result<(), ArrowSeriesError> {
            self.skip_ws();

            match self.peek_byte() {
                Some(b) if b == expected => {
                    self.pos += 1;
                    Ok(())
                }
                other => Err(ArrowSeriesError::InvalidSchema(format!(
                    "malformed LOD pyramid JSON at byte {}: expected '{}', found {:?}",
                    self.pos, expected as char, other
                ))),
            }
        }

        fn parse_string(&mut self) -> Result<String, ArrowSeriesError> {
            self.expect_byte(b'"')?;

            let mut out = String::new();

            loop {
                let mut chars = self.remaining().chars();
                let ch = chars.next().ok_or_else(|| {
                    ArrowSeriesError::InvalidSchema(
                        "unterminated string in LOD pyramid JSON".to_owned(),
                    )
                })?;

                self.pos += ch.len_utf8();

                match ch {
                    '"' => return Ok(out),
                    '\\' => {
                        let esc = self.remaining().chars().next().ok_or_else(|| {
                            ArrowSeriesError::InvalidSchema(
                                "unterminated escape in LOD pyramid JSON".to_owned(),
                            )
                        })?;

                        self.pos += esc.len_utf8();

                        match esc {
                            '"' => out.push('"'),
                            '\\' => out.push('\\'),
                            '/' => out.push('/'),
                            'b' => out.push('\x08'),
                            'f' => out.push('\x0c'),
                            'n' => out.push('\n'),
                            'r' => out.push('\r'),
                            't' => out.push('\t'),
                            'u' => {
                                let hex = self.remaining().get(..4).ok_or_else(|| {
                                    ArrowSeriesError::InvalidSchema(
                                        "truncated \\u escape in LOD pyramid JSON".to_owned(),
                                    )
                                })?;

                                let code = u32::from_str_radix(hex, 16).map_err(|_| {
                                    ArrowSeriesError::InvalidSchema(format!(
                                        "invalid \\u escape '{hex}' in LOD pyramid JSON"
                                    ))
                                })?;

                                let decoded = char::from_u32(code).ok_or_else(|| {
                                    ArrowSeriesError::InvalidSchema(format!(
                                        "invalid Unicode scalar U+{code:04X} in LOD pyramid JSON"
                                    ))
                                })?;

                                self.pos += 4;
                                out.push(decoded);
                            }
                            other => {
                                return Err(ArrowSeriesError::InvalidSchema(format!(
                                    "unsupported escape '\\{other}' in LOD pyramid JSON"
                                )));
                            }
                        }
                    }
                    other => out.push(other),
                }
            }
        }

        fn parse_number_token(&mut self) -> Result<&'a str, ArrowSeriesError> {
            self.skip_ws();

            let start = self.pos;
            let bytes = self.src.as_bytes();

            while let Some(&b) = bytes.get(self.pos) {
                if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.pos += 1;
                } else {
                    break;
                }
            }

            if self.pos == start {
                return Err(ArrowSeriesError::InvalidSchema(format!(
                    "expected number at byte {} in LOD pyramid JSON",
                    self.pos
                )));
            }

            Ok(&self.src[start..self.pos])
        }

        fn parse_usize(&mut self) -> Result<usize, ArrowSeriesError> {
            let token = self.parse_number_token()?;

            token.parse::<usize>().map_err(|_| {
                ArrowSeriesError::InvalidSchema(format!(
                    "invalid integer '{token}' in LOD pyramid JSON"
                ))
            })
        }

        fn parse_f64(&mut self) -> Result<f64, ArrowSeriesError> {
            let token = self.parse_number_token()?;
            let value = token.parse::<f64>().map_err(|_| {
                ArrowSeriesError::InvalidSchema(format!(
                    "invalid float '{token}' in LOD pyramid JSON"
                ))
            })?;

            if !value.is_finite() {
                return Err(ArrowSeriesError::InvalidSchema(format!(
                    "non-finite float '{token}' in LOD pyramid JSON"
                )));
            }

            Ok(value)
        }

        fn parse_bucket(&mut self) -> Result<LodBucketSummary, ArrowSeriesError> {
            self.expect_byte(b'[')?;
            let level = self.parse_usize()?;
            self.expect_byte(b',')?;
            let x_start = self.parse_f64()?;
            self.expect_byte(b',')?;
            let y_first = self.parse_f64()?;
            self.expect_byte(b',')?;
            let x_min = self.parse_f64()?;
            self.expect_byte(b',')?;
            let y_min = self.parse_f64()?;
            self.expect_byte(b',')?;
            let x_max = self.parse_f64()?;
            self.expect_byte(b',')?;
            let y_max = self.parse_f64()?;
            self.expect_byte(b',')?;
            let x_end = self.parse_f64()?;
            self.expect_byte(b',')?;
            let y_last = self.parse_f64()?;
            self.expect_byte(b']')?;

            Ok(LodBucketSummary {
                level,
                x_start,
                y_first,
                x_min,
                y_min,
                x_max,
                y_max,
                x_end,
                y_last,
            })
        }

        fn parse_columns(
            &mut self,
        ) -> Result<BTreeMap<String, Vec<LodBucketSummary>>, ArrowSeriesError> {
            self.expect_byte(b'{')?;
            self.skip_ws();

            let mut columns = BTreeMap::new();

            if self.peek_byte() == Some(b'}') {
                self.pos += 1;

                return Ok(columns);
            }

            loop {
                let col_name = self.parse_string()?;
                self.expect_byte(b':')?;
                self.expect_byte(b'[')?;
                self.skip_ws();

                let mut buckets = Vec::new();

                if self.peek_byte() != Some(b']') {
                    loop {
                        buckets.push(self.parse_bucket()?);
                        self.skip_ws();

                        match self.peek_byte() {
                            Some(b',') => {
                                self.pos += 1;
                            }
                            Some(b']') => break,
                            other => {
                                return Err(ArrowSeriesError::InvalidSchema(format!(
                                    "expected ',' or ']' in LOD bucket array, found {other:?}"
                                )));
                            }
                        }
                    }
                }

                self.expect_byte(b']')?;
                columns.insert(col_name, buckets);
                self.skip_ws();

                match self.peek_byte() {
                    Some(b',') => {
                        self.pos += 1;
                    }
                    Some(b'}') => {
                        self.pos += 1;
                        break;
                    }
                    other => {
                        return Err(ArrowSeriesError::InvalidSchema(format!(
                            "expected ',' or '}}' in LOD columns object, found {other:?}"
                        )));
                    }
                }
            }

            Ok(columns)
        }
    }

    fn decode_lod_pyramids_json(
        payload: &str,
    ) -> Result<BTreeMap<String, Vec<LodBucketSummary>>, ArrowSeriesError> {
        let mut cursor = JsonCursor::new(payload);
        cursor.expect_byte(b'{')?;
        cursor.skip_ws();

        let mut fanout: Option<usize> = None;
        let mut columns: Option<BTreeMap<String, Vec<LodBucketSummary>>> = None;

        if cursor.peek_byte() != Some(b'}') {
            loop {
                let key = cursor.parse_string()?;
                cursor.expect_byte(b':')?;

                match key.as_str() {
                    "fanout" => {
                        let parsed = cursor.parse_usize()?;

                        if parsed < 2 {
                            return Err(ArrowSeriesError::InvalidSchema(format!(
                                "invalid LOD fanout {parsed} in Parquet metadata"
                            )));
                        }

                        fanout = Some(parsed);
                    }
                    "columns" => {
                        columns = Some(cursor.parse_columns()?);
                    }
                    other => {
                        return Err(ArrowSeriesError::InvalidSchema(format!(
                            "unexpected field '{other}' in LOD pyramid metadata"
                        )));
                    }
                }

                cursor.skip_ws();

                match cursor.peek_byte() {
                    Some(b',') => {
                        cursor.pos += 1;
                    }
                    Some(b'}') => {
                        cursor.pos += 1;
                        break;
                    }
                    other => {
                        return Err(ArrowSeriesError::InvalidSchema(format!(
                            "expected ',' or '}}' in LOD pyramid object, found {other:?}"
                        )));
                    }
                }
            }
        } else {
            cursor.pos += 1;
        }

        cursor.skip_ws();

        if cursor.pos != payload.len() {
            return Err(ArrowSeriesError::InvalidSchema(
                "trailing characters after LOD pyramid JSON payload".to_owned(),
            ));
        }

        if fanout.is_none() {
            return Err(ArrowSeriesError::InvalidSchema(
                "LOD pyramid JSON payload is missing 'fanout'".to_owned(),
            ));
        }

        columns.ok_or_else(|| {
            ArrowSeriesError::InvalidSchema(
                "LOD pyramid JSON payload is missing 'columns'".to_owned(),
            )
        })
    }

    fn read_dataset_from_builder<X: SeriesSample>(
        builder: ParquetRecordBatchReaderBuilder<Bytes>,
    ) -> Result<Dataset<X>, ArrowSeriesError> {
        let schema = builder.schema().clone();
        let num_cols = schema.fields().len();
        let num_rows = usize::try_from(builder.metadata().file_metadata().num_rows()).unwrap_or(0);
        let reader = builder.build()?;

        let mut col_buffers: Vec<Vec<f64>> = (0..num_cols)
            .map(|_| Vec::with_capacity(num_rows))
            .collect();

        for batch_result in reader {
            let batch = batch_result?;

            if batch.num_columns() != num_cols {
                return Err(ArrowSeriesError::InvalidSchema(format!(
                    "expected {num_cols} columns in Parquet batch, got {}",
                    batch.num_columns()
                )));
            }

            for (col_idx, array) in batch.columns().iter().enumerate() {
                let field_name = schema.field(col_idx).name();
                let arr = array
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| {
                        ArrowSeriesError::InvalidSchema(format!(
                            "column '{field_name}' must have Float64 data type, found {}",
                            array.data_type()
                        ))
                    })?;

                if arr.null_count() > 0 {
                    return Err(ArrowSeriesError::InvalidSchema(format!(
                        "column '{field_name}' contains {} null values",
                        arr.null_count()
                    )));
                }

                col_buffers[col_idx].extend_from_slice(arr.values());
            }
        }

        schema_and_columns_to_dataset::<X>(&schema, col_buffers)
    }

    /// Serialize a typed multi-channel [`Dataset`] to Apache Parquet format, preserving all
    /// Arrow unit and quantity-kind metadata in the Parquet footer.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowSeriesError`] if converting `dataset` to an Arrow [`RecordBatch`](arrow_array::RecordBatch)
    /// fails or if writing the Parquet stream fails.
    pub fn write_dataset_parquet<X: SeriesSample, W: std::io::Write + Send>(
        dataset: &Dataset<X>,
        axis_name: &str,
        writer: W,
    ) -> Result<(), ArrowSeriesError> {
        let batch = dataset_to_record_batch(dataset, axis_name)?;
        let mut arrow_writer = ArrowWriter::try_new(writer, batch.schema(), None)?;

        arrow_writer.write(&batch)?;
        arrow_writer.close()?;

        Ok(())
    }

    /// Deserialize a typed multi-channel [`Dataset`] from Apache Parquet bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowSeriesError`] if decoding the Parquet file fails, if any column lacks
    /// valid `thaum` unit metadata or contains nulls, or if the data fails [`Dataset`] validation.
    pub fn read_dataset_parquet<X: SeriesSample>(
        bytes: Bytes,
    ) -> Result<Dataset<X>, ArrowSeriesError> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)?;

        read_dataset_from_builder::<X>(builder)
    }

    /// Serialize a typed [`Dataset`] to Apache Parquet and embed precomputed per-column
    /// coarse LOD zoom pyramid summaries in the Parquet footer under [`META_LOD_PYRAMID_JSON`].
    ///
    /// # Errors
    ///
    /// Returns [`ArrowSeriesError::Trace`] with [`TraceError::Shape`] if `fanout < 2`, or
    /// another [`ArrowSeriesError`] if building the Arrow batch, computing pyramids, or
    /// writing the Parquet stream fails.
    pub fn write_dataset_with_pyramids_parquet<X: SeriesSample, W: std::io::Write + Send>(
        dataset: &Dataset<X>,
        axis_name: &str,
        fanout: usize,
        writer: W,
    ) -> Result<(), ArrowSeriesError> {
        if fanout < 2 {
            return Err(ArrowSeriesError::Trace(TraceError::Shape));
        }

        let batch = dataset_to_record_batch(dataset, axis_name)?;
        let axis_idx = batch.schema().index_of(axis_name)?;
        let axis_array = batch
            .column(axis_idx)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| {
                ArrowSeriesError::InvalidSchema(format!(
                    "axis column '{axis_name}' must be Float64"
                ))
            })?;

        let axis_values: &[f64] = axis_array.values();
        let mut col_levels = Vec::with_capacity(dataset.column_count());

        for name in dataset.column_names() {
            let series = dataset
                .column(name)
                .expect("column_names iterator only yields existing keys");
            let levels = build_coarse_levels_borrowed(axis_values, series.values(), fanout)?;

            col_levels.push((name, levels));
        }

        let payload = encode_lod_pyramids_binary(fanout, &col_levels)?;
        let props = WriterProperties::builder()
            .set_key_value_metadata(Some(vec![KeyValue::new(
                META_LOD_PYRAMID_JSON.to_owned(),
                payload,
            )]))
            .build();

        let mut arrow_writer = ArrowWriter::try_new(writer, batch.schema(), Some(props))?;
        arrow_writer.write(&batch)?;
        arrow_writer.close()?;

        Ok(())
    }

    /// Map from dataset column name to its embedded coarse LOD pyramid buckets.
    pub type LodPyramidMap = BTreeMap<String, Vec<LodBucketSummary>>;

    /// Deserialize a typed [`Dataset`] and its embedded per-column coarse LOD pyramid
    /// summaries from Apache Parquet bytes.
    ///
    /// If the Parquet footer does not contain [`META_LOD_PYRAMID_JSON`], an empty map is
    /// returned alongside the decoded [`Dataset`].
    ///
    /// # Errors
    ///
    /// Returns [`ArrowSeriesError`] if reading the Parquet file fails, if embedded pyramid
    /// metadata is malformed, or if reconstructing the typed [`Dataset`] fails.
    pub fn read_dataset_with_pyramids_parquet<X: SeriesSample>(
        bytes: Bytes,
    ) -> Result<(Dataset<X>, LodPyramidMap), ArrowSeriesError> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)?;

        let pyramids = match builder
            .metadata()
            .file_metadata()
            .key_value_metadata()
            .and_then(|kvs| {
                kvs.iter()
                    .find(|kv| kv.key == META_LOD_PYRAMID_JSON)
                    .and_then(|kv| kv.value.as_deref())
            }) {
            Some(payload) => decode_lod_pyramids(payload)?,
            None => BTreeMap::new(),
        };

        let dataset = read_dataset_from_builder::<X>(builder)?;

        Ok((dataset, pyramids))
    }
}

#[cfg(feature = "parquet")]
pub use parquet_support::{
    LodPyramidMap, read_dataset_parquet, read_dataset_with_pyramids_parquet, write_dataset_parquet,
    write_dataset_with_pyramids_parquet,
};
