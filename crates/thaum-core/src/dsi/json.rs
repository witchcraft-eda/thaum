use alloc::borrow::{Cow, ToOwned};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use serde::de::{
    self, Deserialize, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor,
};
use serde_json::{Map, Number, Value};

use super::types::{
    DsiCoverageInterval, DsiDistribution, DsiError, DsiExpandedUncertainty, RawDsiReal,
};

// --- JSON encoding ---

fn json_number(value: f64) -> Result<Value, DsiError> {
    if !value.is_finite() {
        return Err(DsiError::NonFinite);
    }

    let clean = crate::format::normalize_zero(value);

    Number::from_f64(clean)
        .map(Value::Number)
        .ok_or(DsiError::NonFinite)
}

fn raw_real_to_json_map(raw: &RawDsiReal) -> Result<Map<String, Value>, DsiError> {
    let mut map = Map::new();

    if let Some(ref label) = raw.label {
        map.insert("si:label".to_owned(), Value::String(label.clone()));
    }

    map.insert("si:value".to_owned(), json_number(raw.value)?);
    map.insert("si:unit".to_owned(), Value::String(raw.unit.clone()));

    if let Some(ref dt) = raw.date_time {
        map.insert("si:dateTime".to_owned(), Value::String(dt.clone()));
    }

    if let Some(ref eu) = raw.expanded_uncertainty {
        eu.validate()?;

        let mut eu_map = Map::new();
        eu_map.insert("si:uncertainty".to_owned(), json_number(eu.uncertainty)?);
        eu_map.insert(
            "si:coverageFactor".to_owned(),
            json_number(eu.coverage_factor)?,
        );
        eu_map.insert(
            "si:coverageProbability".to_owned(),
            json_number(eu.coverage_probability)?,
        );

        if let Some(ref dist) = eu.distribution {
            eu_map.insert(
                "si:distribution".to_owned(),
                Value::String(dist.as_str().to_owned()),
            );
        }

        map.insert("si:expandedUnc".to_owned(), Value::Object(eu_map));
    }

    if let Some(ref ci) = raw.coverage_interval {
        ci.validate()?;

        let mut ci_map = Map::new();
        ci_map.insert(
            "si:standardUnc".to_owned(),
            json_number(ci.standard_uncertainty)?,
        );
        ci_map.insert("si:intervalMin".to_owned(), json_number(ci.interval_min)?);
        ci_map.insert("si:intervalMax".to_owned(), json_number(ci.interval_max)?);
        ci_map.insert(
            "si:coverageProbability".to_owned(),
            json_number(ci.coverage_probability)?,
        );

        if let Some(ref dist) = ci.distribution {
            ci_map.insert(
                "si:distribution".to_owned(),
                Value::String(dist.as_str().to_owned()),
            );
        }

        map.insert("si:coverageInterval".to_owned(), Value::Object(ci_map));
    }

    Ok(map)
}

pub(super) fn raw_real_to_json_string(raw: &RawDsiReal) -> Result<String, DsiError> {
    let inner = raw_real_to_json_map(raw)?;
    let mut root = Map::new();
    root.insert("si:real".to_owned(), Value::Object(inner));

    serde_json::to_string(&Value::Object(root))
        .map_err(|err| DsiError::InvalidJson(err.to_string()))
}

pub(super) fn real_list_to_json_string<T>(
    label: Option<&str>,
    items: &[T],
    mut to_raw: impl FnMut(&T) -> Result<RawDsiReal, DsiError>,
) -> Result<String, DsiError> {
    let mut inner = Map::new();

    if let Some(label) = label {
        inner.insert("si:label".to_owned(), Value::String(label.to_owned()));
    }

    let mut array = Vec::with_capacity(items.len());

    for item in items {
        let raw = to_raw(item)?;
        array.push(Value::Object(raw_real_to_json_map(&raw)?));
    }

    inner.insert("si:real".to_owned(), Value::Array(array));

    let mut root = Map::new();
    root.insert("si:realList".to_owned(), Value::Object(inner));

    serde_json::to_string(&Value::Object(root))
        .map_err(|err| DsiError::InvalidJson(err.to_string()))
}

// --- Zero-DOM streaming JSON decoding ---

#[inline]
fn fail_with<E: de::Error>(slot: &mut Option<DsiError>, err: DsiError) -> E {
    if slot.is_none() {
        *slot = Some(err);
    }
    E::custom("d-si parse error")
}

#[inline]
fn mark_field<E: de::Error>(
    seen_prefixed: &mut u16,
    seen_unprefixed: &mut u16,
    bit: u16,
    is_prefixed: bool,
    prefixed: &str,
    unprefixed: &str,
    err: &mut Option<DsiError>,
) -> Result<(), E> {
    if is_prefixed {
        *seen_prefixed |= bit;
    } else {
        *seen_unprefixed |= bit;
    }

    if (*seen_prefixed & *seen_unprefixed & bit) != 0 {
        return Err(fail_with(
            err,
            DsiError::InvalidJson(format!(
                "duplicate JSON keys '{prefixed}' and '{unprefixed}'"
            )),
        ));
    }

    Ok(())
}

/// Zero-copy JSON object key deserializer borrowing directly from the input when unescaped.
struct KeyStr<'de>(Cow<'de, str>);

impl<'de> Deserialize<'de> for KeyStr<'de> {
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;

        impl<'de> Visitor<'de> for KeyVisitor {
            type Value = KeyStr<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object key string")
            }

            #[inline]
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(KeyStr(Cow::Borrowed(v)))
            }

            #[inline]
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(KeyStr(Cow::Owned(v.to_owned())))
            }

            #[inline]
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(KeyStr(Cow::Owned(v)))
            }
        }

        deserializer.deserialize_str(KeyVisitor)
    }
}

struct FiniteF64Seed<'a> {
    field: &'static str,
    err: &'a mut Option<DsiError>,
}

impl<'de> DeserializeSeed<'de> for FiniteF64Seed<'_> {
    type Value = f64;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for FiniteF64Seed<'_> {
    type Value = f64;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a finite JSON number for '{}'", self.field)
    }

    #[inline]
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
        if !v.is_finite() {
            return Err(fail_with(self.err, DsiError::NonFinite));
        }
        Ok(v)
    }

    #[inline]
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Ok(v as f64)
    }

    #[inline]
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(v as f64)
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!(
                "JSON field '{}' must be a finite number",
                self.field
            )),
        ))
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!(
                "JSON field '{}' must be a finite number",
                self.field
            )),
        ))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!(
                "JSON field '{}' must be a finite number",
                self.field
            )),
        ))
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!(
                "JSON field '{}' must be a finite number",
                self.field
            )),
        ))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!(
                "JSON field '{}' must be a finite number",
                self.field
            )),
        ))
    }

    fn visit_map<A: MapAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!(
                "JSON field '{}' must be a finite number",
                self.field
            )),
        ))
    }
}

struct OptStringSeed<'a> {
    field: &'static str,
    err: &'a mut Option<DsiError>,
}

impl<'de> DeserializeSeed<'de> for OptStringSeed<'_> {
    type Value = Option<String>;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for OptStringSeed<'_> {
    type Value = Option<String>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a string or null for '{}'", self.field)
    }

    #[inline]
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    #[inline]
    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    #[inline]
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(Some(v.to_owned()))
    }

    #[inline]
    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(Some(v))
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("JSON field '{}' must be a string", self.field)),
        ))
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("JSON field '{}' must be a string", self.field)),
        ))
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("JSON field '{}' must be a string", self.field)),
        ))
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("JSON field '{}' must be a string", self.field)),
        ))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("JSON field '{}' must be a string", self.field)),
        ))
    }

    fn visit_map<A: MapAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("JSON field '{}' must be a string", self.field)),
        ))
    }
}

struct OptDistributionSeed<'a> {
    err: &'a mut Option<DsiError>,
}

impl<'de> DeserializeSeed<'de> for OptDistributionSeed<'_> {
    type Value = Option<DsiDistribution>;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for OptDistributionSeed<'_> {
    type Value = Option<DsiDistribution>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a distribution string or null")
    }

    #[inline]
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    #[inline]
    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    #[inline]
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(Some(DsiDistribution::parse(v)))
    }

    #[inline]
    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(Some(DsiDistribution::parse(&v)))
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson("JSON field 'si:distribution' must be a string".to_owned()),
        ))
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson("JSON field 'si:distribution' must be a string".to_owned()),
        ))
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson("JSON field 'si:distribution' must be a string".to_owned()),
        ))
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson("JSON field 'si:distribution' must be a string".to_owned()),
        ))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson("JSON field 'si:distribution' must be a string".to_owned()),
        ))
    }

    fn visit_map<A: MapAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson("JSON field 'si:distribution' must be a string".to_owned()),
        ))
    }
}

struct OptExpandedUncSeed<'a> {
    v2_names: bool,
    field_name: &'static str,
    err: &'a mut Option<DsiError>,
}

impl<'de> DeserializeSeed<'de> for OptExpandedUncSeed<'_> {
    type Value = Option<DsiExpandedUncertainty>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for OptExpandedUncSeed<'_> {
    type Value = Option<DsiExpandedUncertainty>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a JSON object or null for '{}'", self.field_name)
    }

    #[inline]
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    #[inline]
    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut seen_prefixed: u16 = 0;
        let mut seen_unprefixed: u16 = 0;

        let mut uncertainty: Option<f64> = None;
        let mut coverage_factor: Option<f64> = None;
        let mut coverage_probability: Option<f64> = None;
        let mut distribution: Option<DsiDistribution> = None;

        while let Some(KeyStr(key)) = map.next_key::<KeyStr<'de>>()? {
            match key.as_ref() {
                "si:uncertainty" if !self.v2_names => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 0,
                        true,
                        "si:uncertainty",
                        "uncertainty",
                        self.err,
                    )?;
                    uncertainty = Some(map.next_value_seed(FiniteF64Seed {
                        field: "si:uncertainty",
                        err: self.err,
                    })?);
                }
                "uncertainty" if !self.v2_names => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 0,
                        false,
                        "si:uncertainty",
                        "uncertainty",
                        self.err,
                    )?;
                    uncertainty = Some(map.next_value_seed(FiniteF64Seed {
                        field: "si:uncertainty",
                        err: self.err,
                    })?);
                }
                "si:valueExpandedMU" if self.v2_names => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 0,
                        true,
                        "si:valueExpandedMU",
                        "valueExpandedMU",
                        self.err,
                    )?;
                    uncertainty = Some(map.next_value_seed(FiniteF64Seed {
                        field: "si:valueExpandedMU",
                        err: self.err,
                    })?);
                }
                "valueExpandedMU" if self.v2_names => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 0,
                        false,
                        "si:valueExpandedMU",
                        "valueExpandedMU",
                        self.err,
                    )?;
                    uncertainty = Some(map.next_value_seed(FiniteF64Seed {
                        field: "si:valueExpandedMU",
                        err: self.err,
                    })?);
                }
                "si:coverageFactor" | "coverageFactor" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 1,
                        key.starts_with("si:"),
                        "si:coverageFactor",
                        "coverageFactor",
                        self.err,
                    )?;
                    coverage_factor = Some(map.next_value_seed(FiniteF64Seed {
                        field: "si:coverageFactor",
                        err: self.err,
                    })?);
                }
                "si:coverageProbability" | "coverageProbability" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 2,
                        key.starts_with("si:"),
                        "si:coverageProbability",
                        "coverageProbability",
                        self.err,
                    )?;
                    coverage_probability = Some(map.next_value_seed(FiniteF64Seed {
                        field: "si:coverageProbability",
                        err: self.err,
                    })?);
                }
                "si:distribution" | "distribution" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 3,
                        key.starts_with("si:"),
                        "si:distribution",
                        "distribution",
                        self.err,
                    )?;
                    distribution = map.next_value_seed(OptDistributionSeed { err: self.err })?;
                }
                _ => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }

        let unc_field = if self.v2_names {
            "si:valueExpandedMU"
        } else {
            "si:uncertainty"
        };

        let Some(uncertainty) = uncertainty else {
            return Err(fail_with(
                self.err,
                DsiError::InvalidJson(format!("missing required JSON field '{unc_field}'")),
            ));
        };
        let Some(coverage_factor) = coverage_factor else {
            return Err(fail_with(
                self.err,
                DsiError::InvalidJson("missing required JSON field 'si:coverageFactor'".to_owned()),
            ));
        };
        let Some(coverage_probability) = coverage_probability else {
            return Err(fail_with(
                self.err,
                DsiError::InvalidJson(
                    "missing required JSON field 'si:coverageProbability'".to_owned(),
                ),
            ));
        };

        match DsiExpandedUncertainty::new(
            uncertainty,
            coverage_factor,
            coverage_probability,
            distribution,
        ) {
            Ok(eu) => Ok(Some(eu)),
            Err(e) => Err(fail_with(self.err, e)),
        }
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("'{}' must be a JSON object", self.field_name)),
        ))
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("'{}' must be a JSON object", self.field_name)),
        ))
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("'{}' must be a JSON object", self.field_name)),
        ))
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("'{}' must be a JSON object", self.field_name)),
        ))
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("'{}' must be a JSON object", self.field_name)),
        ))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("'{}' must be a JSON object", self.field_name)),
        ))
    }
}

struct OptCoverageIntervalSeed<'a> {
    v2_names: bool,
    field_name: &'static str,
    err: &'a mut Option<DsiError>,
}

impl<'de> DeserializeSeed<'de> for OptCoverageIntervalSeed<'_> {
    type Value = Option<DsiCoverageInterval>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for OptCoverageIntervalSeed<'_> {
    type Value = Option<DsiCoverageInterval>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a JSON object or null for '{}'", self.field_name)
    }

    #[inline]
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    #[inline]
    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut seen_prefixed: u16 = 0;
        let mut seen_unprefixed: u16 = 0;

        let mut standard_uncertainty: Option<f64> = None;
        let mut interval_min: Option<f64> = None;
        let mut interval_max: Option<f64> = None;
        let mut coverage_probability: Option<f64> = None;
        let mut distribution: Option<DsiDistribution> = None;

        while let Some(KeyStr(key)) = map.next_key::<KeyStr<'de>>()? {
            match key.as_ref() {
                "si:standardUnc" if !self.v2_names => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 0,
                        true,
                        "si:standardUnc",
                        "standardUnc",
                        self.err,
                    )?;
                    standard_uncertainty = Some(map.next_value_seed(FiniteF64Seed {
                        field: "si:standardUnc",
                        err: self.err,
                    })?);
                }
                "standardUnc" if !self.v2_names => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 0,
                        false,
                        "si:standardUnc",
                        "standardUnc",
                        self.err,
                    )?;
                    standard_uncertainty = Some(map.next_value_seed(FiniteF64Seed {
                        field: "si:standardUnc",
                        err: self.err,
                    })?);
                }
                "si:valueStandardMU" if self.v2_names => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 0,
                        true,
                        "si:valueStandardMU",
                        "valueStandardMU",
                        self.err,
                    )?;
                    standard_uncertainty = Some(map.next_value_seed(FiniteF64Seed {
                        field: "si:valueStandardMU",
                        err: self.err,
                    })?);
                }
                "valueStandardMU" if self.v2_names => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 0,
                        false,
                        "si:valueStandardMU",
                        "valueStandardMU",
                        self.err,
                    )?;
                    standard_uncertainty = Some(map.next_value_seed(FiniteF64Seed {
                        field: "si:valueStandardMU",
                        err: self.err,
                    })?);
                }
                "si:intervalMin" | "intervalMin" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 1,
                        key.starts_with("si:"),
                        "si:intervalMin",
                        "intervalMin",
                        self.err,
                    )?;
                    interval_min = Some(map.next_value_seed(FiniteF64Seed {
                        field: "si:intervalMin",
                        err: self.err,
                    })?);
                }
                "si:intervalMax" | "intervalMax" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 2,
                        key.starts_with("si:"),
                        "si:intervalMax",
                        "intervalMax",
                        self.err,
                    )?;
                    interval_max = Some(map.next_value_seed(FiniteF64Seed {
                        field: "si:intervalMax",
                        err: self.err,
                    })?);
                }
                "si:coverageProbability" | "coverageProbability" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 3,
                        key.starts_with("si:"),
                        "si:coverageProbability",
                        "coverageProbability",
                        self.err,
                    )?;
                    coverage_probability = Some(map.next_value_seed(FiniteF64Seed {
                        field: "si:coverageProbability",
                        err: self.err,
                    })?);
                }
                "si:distribution" | "distribution" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 4,
                        key.starts_with("si:"),
                        "si:distribution",
                        "distribution",
                        self.err,
                    )?;
                    distribution = map.next_value_seed(OptDistributionSeed { err: self.err })?;
                }
                _ => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }

        let std_field = if self.v2_names {
            "si:valueStandardMU"
        } else {
            "si:standardUnc"
        };

        let Some(standard_uncertainty) = standard_uncertainty else {
            return Err(fail_with(
                self.err,
                DsiError::InvalidJson(format!("missing required JSON field '{std_field}'")),
            ));
        };
        let Some(interval_min) = interval_min else {
            return Err(fail_with(
                self.err,
                DsiError::InvalidJson("missing required JSON field 'si:intervalMin'".to_owned()),
            ));
        };
        let Some(interval_max) = interval_max else {
            return Err(fail_with(
                self.err,
                DsiError::InvalidJson("missing required JSON field 'si:intervalMax'".to_owned()),
            ));
        };
        let Some(coverage_probability) = coverage_probability else {
            return Err(fail_with(
                self.err,
                DsiError::InvalidJson(
                    "missing required JSON field 'si:coverageProbability'".to_owned(),
                ),
            ));
        };

        match DsiCoverageInterval::new(
            standard_uncertainty,
            interval_min,
            interval_max,
            coverage_probability,
            distribution,
        ) {
            Ok(ci) => Ok(Some(ci)),
            Err(e) => Err(fail_with(self.err, e)),
        }
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("'{}' must be a JSON object", self.field_name)),
        ))
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("'{}' must be a JSON object", self.field_name)),
        ))
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("'{}' must be a JSON object", self.field_name)),
        ))
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("'{}' must be a JSON object", self.field_name)),
        ))
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("'{}' must be a JSON object", self.field_name)),
        ))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(format!("'{}' must be a JSON object", self.field_name)),
        ))
    }
}

struct OptMuUnivariateSeed<'a> {
    err: &'a mut Option<DsiError>,
}

impl<'de> DeserializeSeed<'de> for OptMuUnivariateSeed<'_> {
    type Value = Option<(Option<DsiExpandedUncertainty>, Option<DsiCoverageInterval>)>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for OptMuUnivariateSeed<'_> {
    type Value = Option<(Option<DsiExpandedUncertainty>, Option<DsiCoverageInterval>)>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON object or null for 'si:measurementUncertaintyUnivariate'")
    }

    #[inline]
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    #[inline]
    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut seen_prefixed: u16 = 0;
        let mut seen_unprefixed: u16 = 0;
        let mut expanded: Option<DsiExpandedUncertainty> = None;
        let mut coverage: Option<DsiCoverageInterval> = None;

        while let Some(KeyStr(key)) = map.next_key::<KeyStr<'de>>()? {
            match key.as_ref() {
                "si:expandedMU" | "expandedMU" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 0,
                        key.starts_with("si:"),
                        "si:expandedMU",
                        "expandedMU",
                        self.err,
                    )?;
                    expanded = map.next_value_seed(OptExpandedUncSeed {
                        v2_names: true,
                        field_name: "si:expandedMU",
                        err: self.err,
                    })?;
                }
                "si:coverageIntervalMU" | "coverageIntervalMU" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 1,
                        key.starts_with("si:"),
                        "si:coverageIntervalMU",
                        "coverageIntervalMU",
                        self.err,
                    )?;
                    coverage = map.next_value_seed(OptCoverageIntervalSeed {
                        v2_names: true,
                        field_name: "si:coverageIntervalMU",
                        err: self.err,
                    })?;
                }
                _ => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }

        Ok(Some((expanded, coverage)))
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(
                "'si:measurementUncertaintyUnivariate' must be a JSON object".to_owned(),
            ),
        ))
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(
                "'si:measurementUncertaintyUnivariate' must be a JSON object".to_owned(),
            ),
        ))
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(
                "'si:measurementUncertaintyUnivariate' must be a JSON object".to_owned(),
            ),
        ))
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(
                "'si:measurementUncertaintyUnivariate' must be a JSON object".to_owned(),
            ),
        ))
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(
                "'si:measurementUncertaintyUnivariate' must be a JSON object".to_owned(),
            ),
        ))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(
                "'si:measurementUncertaintyUnivariate' must be a JSON object".to_owned(),
            ),
        ))
    }
}

struct RealObjectSeed<'a> {
    allow_wrapped: bool,
    not_object_msg: &'static str,
    err: &'a mut Option<DsiError>,
}

impl<'de> DeserializeSeed<'de> for RealObjectSeed<'_> {
    type Value = RawDsiReal;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for RealObjectSeed<'_> {
    type Value = RawDsiReal;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a D-SI real JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut seen_prefixed: u16 = 0;
        let mut seen_unprefixed: u16 = 0;

        let mut wrapped: Option<RawDsiReal> = None;
        let mut label: Option<String> = None;
        let mut value: Option<f64> = None;
        let mut unit: Option<String> = None;
        let mut date_time: Option<String> = None;
        let mut expanded_uncertainty: Option<DsiExpandedUncertainty> = None;
        let mut coverage_interval: Option<DsiCoverageInterval> = None;
        let mut mu_univariate: Option<(
            Option<DsiExpandedUncertainty>,
            Option<DsiCoverageInterval>,
        )> = None;

        while let Some(KeyStr(key)) = map.next_key::<KeyStr<'de>>()? {
            if self.allow_wrapped && (key == "si:real" || key == "real") {
                mark_field(
                    &mut seen_prefixed,
                    &mut seen_unprefixed,
                    1 << 0,
                    key == "si:real",
                    "si:real",
                    "real",
                    self.err,
                )?;
                wrapped = Some(map.next_value_seed(RealObjectSeed {
                    allow_wrapped: false,
                    not_object_msg: "'si:real' must be a JSON object",
                    err: self.err,
                })?);
                continue;
            }

            if wrapped.is_some() {
                let _ = map.next_value::<IgnoredAny>()?;
                continue;
            }

            match key.as_ref() {
                "si:label" | "label" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 1,
                        key.starts_with("si:"),
                        "si:label",
                        "label",
                        self.err,
                    )?;
                    label = map.next_value_seed(OptStringSeed {
                        field: "si:label",
                        err: self.err,
                    })?;
                }
                "si:value" | "value" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 2,
                        key.starts_with("si:"),
                        "si:value",
                        "value",
                        self.err,
                    )?;
                    value = Some(map.next_value_seed(FiniteF64Seed {
                        field: "si:value",
                        err: self.err,
                    })?);
                }
                "si:unit" | "unit" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 3,
                        key.starts_with("si:"),
                        "si:unit",
                        "unit",
                        self.err,
                    )?;
                    unit = map.next_value_seed(OptStringSeed {
                        field: "si:unit",
                        err: self.err,
                    })?;
                }
                "si:dateTime" | "dateTime" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 4,
                        key.starts_with("si:"),
                        "si:dateTime",
                        "dateTime",
                        self.err,
                    )?;
                    date_time = map.next_value_seed(OptStringSeed {
                        field: "si:dateTime",
                        err: self.err,
                    })?;
                }
                "si:expandedUnc" | "expandedUnc" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 5,
                        key.starts_with("si:"),
                        "si:expandedUnc",
                        "expandedUnc",
                        self.err,
                    )?;
                    expanded_uncertainty = map.next_value_seed(OptExpandedUncSeed {
                        v2_names: false,
                        field_name: "si:expandedUnc",
                        err: self.err,
                    })?;
                }
                "si:coverageInterval" | "coverageInterval" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 6,
                        key.starts_with("si:"),
                        "si:coverageInterval",
                        "coverageInterval",
                        self.err,
                    )?;
                    coverage_interval = map.next_value_seed(OptCoverageIntervalSeed {
                        v2_names: false,
                        field_name: "si:coverageInterval",
                        err: self.err,
                    })?;
                }
                "si:measurementUncertaintyUnivariate" | "measurementUncertaintyUnivariate" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 7,
                        key.starts_with("si:"),
                        "si:measurementUncertaintyUnivariate",
                        "measurementUncertaintyUnivariate",
                        self.err,
                    )?;
                    mu_univariate = map.next_value_seed(OptMuUnivariateSeed { err: self.err })?;
                }
                _ => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }

        if let Some(raw) = wrapped {
            return Ok(raw);
        }

        let Some(value) = value else {
            return Err(fail_with(
                self.err,
                DsiError::InvalidJson("missing required JSON field 'si:value'".to_owned()),
            ));
        };
        let Some(unit) = unit else {
            return Err(fail_with(
                self.err,
                DsiError::InvalidJson("missing required JSON field 'si:unit'".to_owned()),
            ));
        };

        if let Some((exp_mu, ci_mu)) = mu_univariate {
            if let Some(exp_mu) = exp_mu {
                if expanded_uncertainty.is_some() {
                    return Err(fail_with(
                        self.err,
                        DsiError::InvalidJson(
                            "duplicate expanded uncertainty specification".to_owned(),
                        ),
                    ));
                }
                expanded_uncertainty = Some(exp_mu);
            }
            if let Some(ci_mu) = ci_mu {
                if coverage_interval.is_some() {
                    return Err(fail_with(
                        self.err,
                        DsiError::InvalidJson(
                            "duplicate coverage interval specification".to_owned(),
                        ),
                    ));
                }
                coverage_interval = Some(ci_mu);
            }
        }

        Ok(RawDsiReal {
            label,
            value,
            unit,
            date_time,
            expanded_uncertainty,
            coverage_interval,
        })
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }
}

struct RealArraySeed<'a, T, F> {
    build: &'a mut F,
    err: &'a mut Option<DsiError>,
    _marker: core::marker::PhantomData<T>,
}

impl<'de, T, F> DeserializeSeed<'de> for RealArraySeed<'_, T, F>
where
    F: FnMut(RawDsiReal) -> Result<T, DsiError>,
{
    type Value = Vec<T>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de, T, F> Visitor<'de> for RealArraySeed<'_, T, F>
where
    F: FnMut(RawDsiReal) -> Result<T, DsiError>,
{
    type Value = Vec<T>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON array of D-SI real objects")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));

        while let Some(raw) = seq.next_element_seed(RealObjectSeed {
            allow_wrapped: true,
            not_object_msg: "each entry in 'si:real' must be a JSON object",
            err: self.err,
        })? {
            match (self.build)(raw) {
                Ok(built) => items.push(built),
                Err(e) => return Err(fail_with(self.err, e)),
            }
        }

        Ok(items)
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson("'si:real' inside 'si:realList' must be a JSON array".to_owned()),
        ))
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson("'si:real' inside 'si:realList' must be a JSON array".to_owned()),
        ))
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson("'si:real' inside 'si:realList' must be a JSON array".to_owned()),
        ))
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson("'si:real' inside 'si:realList' must be a JSON array".to_owned()),
        ))
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson("'si:real' inside 'si:realList' must be a JSON array".to_owned()),
        ))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson("'si:real' inside 'si:realList' must be a JSON array".to_owned()),
        ))
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson("'si:real' inside 'si:realList' must be a JSON array".to_owned()),
        ))
    }

    fn visit_map<A: MapAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson("'si:real' inside 'si:realList' must be a JSON array".to_owned()),
        ))
    }
}

struct RealListObjectSeed<'a, T, F> {
    allow_wrapped: bool,
    not_object_msg: &'static str,
    build: &'a mut F,
    err: &'a mut Option<DsiError>,
    _marker: core::marker::PhantomData<T>,
}

impl<'de, T, F> DeserializeSeed<'de> for RealListObjectSeed<'_, T, F>
where
    F: FnMut(RawDsiReal) -> Result<T, DsiError>,
{
    type Value = (Option<String>, Vec<T>);

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de, T, F> Visitor<'de> for RealListObjectSeed<'_, T, F>
where
    F: FnMut(RawDsiReal) -> Result<T, DsiError>,
{
    type Value = (Option<String>, Vec<T>);

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a D-SI realList JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut seen_prefixed: u16 = 0;
        let mut seen_unprefixed: u16 = 0;

        let mut wrapped: Option<(Option<String>, Vec<T>)> = None;
        let mut label: Option<String> = None;
        let mut items: Option<Vec<T>> = None;

        while let Some(KeyStr(key)) = map.next_key::<KeyStr<'de>>()? {
            if self.allow_wrapped && (key == "si:realList" || key == "realList") {
                mark_field(
                    &mut seen_prefixed,
                    &mut seen_unprefixed,
                    1 << 0,
                    key == "si:realList",
                    "si:realList",
                    "realList",
                    self.err,
                )?;
                wrapped = Some(map.next_value_seed(RealListObjectSeed {
                    allow_wrapped: false,
                    not_object_msg: "'si:realList' must be a JSON object",
                    build: self.build,
                    err: self.err,
                    _marker: core::marker::PhantomData,
                })?);
                continue;
            }

            if wrapped.is_some() {
                let _ = map.next_value::<IgnoredAny>()?;
                continue;
            }

            match key.as_ref() {
                "si:label" | "label" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 1,
                        key.starts_with("si:"),
                        "si:label",
                        "label",
                        self.err,
                    )?;
                    label = map.next_value_seed(OptStringSeed {
                        field: "si:label",
                        err: self.err,
                    })?;
                }
                "si:real" | "real" => {
                    mark_field(
                        &mut seen_prefixed,
                        &mut seen_unprefixed,
                        1 << 2,
                        key.starts_with("si:"),
                        "si:real",
                        "real",
                        self.err,
                    )?;
                    items = Some(map.next_value_seed(RealArraySeed {
                        build: self.build,
                        err: self.err,
                        _marker: core::marker::PhantomData,
                    })?);
                }
                _ => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }

        if let Some(res) = wrapped {
            return Ok(res);
        }

        let Some(items) = items else {
            return Err(fail_with(
                self.err,
                DsiError::InvalidJson(
                    "missing required 'si:real' array in 'si:realList'".to_owned(),
                ),
            ));
        };

        Ok((label, items))
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(fail_with(
            self.err,
            DsiError::InvalidJson(self.not_object_msg.to_owned()),
        ))
    }
}

pub(super) fn parse_raw_real_from_json(json: &str) -> Result<RawDsiReal, DsiError> {
    let mut err_slot: Option<DsiError> = None;
    let mut de = serde_json::Deserializer::from_str(json);

    let seed = RealObjectSeed {
        allow_wrapped: true,
        not_object_msg: "expected a JSON object",
        err: &mut err_slot,
    };

    match seed.deserialize(&mut de) {
        Ok(raw) => {
            if let Some(err) = err_slot {
                return Err(err);
            }
            de.end()
                .map_err(|err| DsiError::InvalidJson(err.to_string()))?;
            Ok(raw)
        }
        Err(err) => Err(err_slot.unwrap_or_else(|| DsiError::InvalidJson(err.to_string()))),
    }
}

pub(super) fn parse_real_list_from_json<T>(
    json: &str,
    mut build: impl FnMut(RawDsiReal) -> Result<T, DsiError>,
) -> Result<(Option<String>, Vec<T>), DsiError> {
    let mut err_slot: Option<DsiError> = None;
    let mut de = serde_json::Deserializer::from_str(json);

    let seed = RealListObjectSeed {
        allow_wrapped: true,
        not_object_msg: "expected a JSON object",
        build: &mut build,
        err: &mut err_slot,
        _marker: core::marker::PhantomData,
    };

    match seed.deserialize(&mut de) {
        Ok(list) => {
            if let Some(err) = err_slot {
                return Err(err);
            }
            de.end()
                .map_err(|err| DsiError::InvalidJson(err.to_string()))?;
            Ok(list)
        }
        Err(err) => Err(err_slot.unwrap_or_else(|| DsiError::InvalidJson(err.to_string()))),
    }
}
