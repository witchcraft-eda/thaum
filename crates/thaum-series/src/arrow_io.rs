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

/// Parquet footer `KeyValue` metadata key storing compact embedded LOD pyramid summaries as JSON.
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

    Ok(arr.values().iter().copied().collect())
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
        arrays.push(Arc::new(Float64Array::from(series.values().to_vec())));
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
    use core::fmt::Write as _;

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
    use crate::{Dataset, TraceError, WaveformPyramid};

    fn write_json_escaped(out: &mut String, text: &str) {
        out.push('"');

        for ch in text.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\x08' => out.push_str("\\b"),
                '\x0c' => out.push_str("\\f"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }

        out.push('"');
    }

    fn write_json_f64(out: &mut String, value: f64) -> Result<(), ArrowSeriesError> {
        if !value.is_finite() {
            return Err(ArrowSeriesError::InvalidSchema(
                "cannot encode non-finite LOD bucket coordinate".to_owned(),
            ));
        }

        let clean = if value == 0.0 { 0.0 } else { value };
        let abs = clean.abs();

        if clean != 0.0 && !(1e-6..1e15).contains(&abs) {
            let _ = write!(out, "{clean:e}");
        } else {
            let _ = write!(out, "{clean}");
        }

        Ok(())
    }

    fn encode_lod_pyramids_json(
        fanout: usize,
        pyramids: &BTreeMap<String, Vec<LodBucketSummary>>,
    ) -> Result<String, ArrowSeriesError> {
        let mut out = String::new();
        let _ = write!(out, "{{\"fanout\":{fanout},\"columns\":{{");

        for (col_idx, (name, buckets)) in pyramids.iter().enumerate() {
            if col_idx > 0 {
                out.push(',');
            }

            write_json_escaped(&mut out, name);
            out.push_str(":[");

            for (b_idx, bucket) in buckets.iter().enumerate() {
                if b_idx > 0 {
                    out.push(',');
                }

                let _ = write!(out, "[{},", bucket.level);
                write_json_f64(&mut out, bucket.x_start)?;
                out.push(',');
                write_json_f64(&mut out, bucket.y_first)?;
                out.push(',');
                write_json_f64(&mut out, bucket.x_min)?;
                out.push(',');
                write_json_f64(&mut out, bucket.y_min)?;
                out.push(',');
                write_json_f64(&mut out, bucket.x_max)?;
                out.push(',');
                write_json_f64(&mut out, bucket.y_max)?;
                out.push(',');
                write_json_f64(&mut out, bucket.x_end)?;
                out.push(',');
                write_json_f64(&mut out, bucket.y_last)?;
                out.push(']');
            }

            out.push(']');
        }

        out.push_str("}}");

        Ok(out)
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
        let reader = builder.build()?;

        let mut col_buffers: Vec<Vec<f64>> = vec![Vec::new(); num_cols];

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
        let mut pyramids: BTreeMap<String, Vec<LodBucketSummary>> = BTreeMap::new();

        for name in dataset.column_names() {
            let series = dataset
                .column(name)
                .expect("column_names iterator only yields existing keys");
            let pyramid =
                WaveformPyramid::<f64, f64>::from_slices(axis_values, series.values(), fanout)?;

            let mut summaries = Vec::new();

            for level in 1..pyramid.level_count() {
                let buckets = pyramid
                    .level_buckets(level)
                    .expect("coarse level index within level_count");

                for bucket in buckets {
                    summaries.push(LodBucketSummary {
                        level,
                        x_start: bucket.x_start,
                        y_first: bucket.y_first,
                        x_min: bucket.x_min,
                        y_min: bucket.y_min,
                        x_max: bucket.x_max,
                        y_max: bucket.y_max,
                        x_end: bucket.x_end,
                        y_last: bucket.y_last,
                    });
                }
            }

            pyramids.insert(name.to_owned(), summaries);
        }

        let payload = encode_lod_pyramids_json(fanout, &pyramids)?;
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
            Some(payload) => decode_lod_pyramids_json(payload)?,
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
