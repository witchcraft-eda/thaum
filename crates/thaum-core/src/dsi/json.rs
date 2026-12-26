use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use serde_json::{Map, Number, Value};

use super::types::{
    DsiCoverageInterval, DsiDistribution, DsiError, DsiExpandedUncertainty, RawDsiReal,
};

// --- JSON encoding & decoding ---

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

fn get_json_field<'a>(
    map: &'a Map<String, Value>,
    prefixed: &str,
    unprefixed: &str,
) -> Result<Option<&'a Value>, DsiError> {
    match (map.get(prefixed), map.get(unprefixed)) {
        (Some(_), Some(_)) => Err(DsiError::InvalidJson(format!(
            "duplicate JSON keys '{prefixed}' and '{unprefixed}'"
        ))),
        (Some(v), None) | (None, Some(v)) => Ok(Some(v)),
        (None, None) => Ok(None),
    }
}

fn get_required_json_f64(
    map: &Map<String, Value>,
    prefixed: &str,
    unprefixed: &str,
) -> Result<f64, DsiError> {
    let val = get_json_field(map, prefixed, unprefixed)?.ok_or_else(|| {
        DsiError::InvalidJson(format!("missing required JSON field '{prefixed}'"))
    })?;

    let num = val.as_number().ok_or_else(|| {
        DsiError::InvalidJson(format!("JSON field '{prefixed}' must be a finite number"))
    })?;

    let f = num.as_f64().ok_or(DsiError::NonFinite)?;

    if !f.is_finite() {
        return Err(DsiError::NonFinite);
    }

    Ok(f)
}

fn get_optional_json_string(
    map: &Map<String, Value>,
    prefixed: &str,
    unprefixed: &str,
) -> Result<Option<String>, DsiError> {
    let Some(val) = get_json_field(map, prefixed, unprefixed)? else {
        return Ok(None);
    };

    if val.is_null() {
        return Ok(None);
    }

    val.as_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| DsiError::InvalidJson(format!("JSON field '{prefixed}' must be a string")))
        .map(Some)
}

fn parse_expanded_unc_json(
    obj: &Map<String, Value>,
    v2_names: bool,
) -> Result<DsiExpandedUncertainty, DsiError> {
    let uncertainty = if v2_names {
        get_required_json_f64(obj, "si:valueExpandedMU", "valueExpandedMU")?
    } else {
        get_required_json_f64(obj, "si:uncertainty", "uncertainty")?
    };

    let coverage_factor = get_required_json_f64(obj, "si:coverageFactor", "coverageFactor")?;
    let coverage_probability =
        get_required_json_f64(obj, "si:coverageProbability", "coverageProbability")?;
    let distribution = get_optional_json_string(obj, "si:distribution", "distribution")?
        .map(|s| DsiDistribution::parse(&s));

    DsiExpandedUncertainty::new(
        uncertainty,
        coverage_factor,
        coverage_probability,
        distribution,
    )
}

fn parse_coverage_interval_json(
    obj: &Map<String, Value>,
    v2_names: bool,
) -> Result<DsiCoverageInterval, DsiError> {
    let standard_uncertainty = if v2_names {
        get_required_json_f64(obj, "si:valueStandardMU", "valueStandardMU")?
    } else {
        get_required_json_f64(obj, "si:standardUnc", "standardUnc")?
    };

    let interval_min = get_required_json_f64(obj, "si:intervalMin", "intervalMin")?;
    let interval_max = get_required_json_f64(obj, "si:intervalMax", "intervalMax")?;
    let coverage_probability =
        get_required_json_f64(obj, "si:coverageProbability", "coverageProbability")?;
    let distribution = get_optional_json_string(obj, "si:distribution", "distribution")?
        .map(|s| DsiDistribution::parse(&s));

    DsiCoverageInterval::new(
        standard_uncertainty,
        interval_min,
        interval_max,
        coverage_probability,
        distribution,
    )
}

fn parse_raw_real_from_json_map(root_map: &Map<String, Value>) -> Result<RawDsiReal, DsiError> {
    let obj = if let Some(wrapped) = get_json_field(root_map, "si:real", "real")? {
        wrapped
            .as_object()
            .ok_or_else(|| DsiError::InvalidJson("'si:real' must be a JSON object".to_owned()))?
    } else {
        root_map
    };

    let label = get_optional_json_string(obj, "si:label", "label")?;
    let value = get_required_json_f64(obj, "si:value", "value")?;
    let unit = get_optional_json_string(obj, "si:unit", "unit")?
        .ok_or_else(|| DsiError::InvalidJson("missing required JSON field 'si:unit'".to_owned()))?;
    let date_time = get_optional_json_string(obj, "si:dateTime", "dateTime")?;

    let mut expanded_uncertainty = if let Some(val) =
        get_json_field(obj, "si:expandedUnc", "expandedUnc")?
        && !val.is_null()
    {
        let eu_obj = val.as_object().ok_or_else(|| {
            DsiError::InvalidJson("'si:expandedUnc' must be a JSON object".to_owned())
        })?;
        Some(parse_expanded_unc_json(eu_obj, false)?)
    } else {
        None
    };

    let mut coverage_interval = if let Some(val) =
        get_json_field(obj, "si:coverageInterval", "coverageInterval")?
        && !val.is_null()
    {
        let ci_obj = val.as_object().ok_or_else(|| {
            DsiError::InvalidJson("'si:coverageInterval' must be a JSON object".to_owned())
        })?;
        Some(parse_coverage_interval_json(ci_obj, false)?)
    } else {
        None
    };

    // Accept D-SI v2.2 univariate measurement uncertainty wrapper if present.
    if let Some(mu_val) = get_json_field(
        obj,
        "si:measurementUncertaintyUnivariate",
        "measurementUncertaintyUnivariate",
    )? && !mu_val.is_null()
    {
        let mu_obj = mu_val.as_object().ok_or_else(|| {
            DsiError::InvalidJson(
                "'si:measurementUncertaintyUnivariate' must be a JSON object".to_owned(),
            )
        })?;

        if let Some(exp_mu) = get_json_field(mu_obj, "si:expandedMU", "expandedMU")?
            && !exp_mu.is_null()
        {
            if expanded_uncertainty.is_some() {
                return Err(DsiError::InvalidJson(
                    "duplicate expanded uncertainty specification".to_owned(),
                ));
            }

            let exp_obj = exp_mu.as_object().ok_or_else(|| {
                DsiError::InvalidJson("'si:expandedMU' must be a JSON object".to_owned())
            })?;
            expanded_uncertainty = Some(parse_expanded_unc_json(exp_obj, true)?);
        }

        if let Some(ci_mu) = get_json_field(mu_obj, "si:coverageIntervalMU", "coverageIntervalMU")?
            && !ci_mu.is_null()
        {
            if coverage_interval.is_some() {
                return Err(DsiError::InvalidJson(
                    "duplicate coverage interval specification".to_owned(),
                ));
            }

            let ci_obj = ci_mu.as_object().ok_or_else(|| {
                DsiError::InvalidJson("'si:coverageIntervalMU' must be a JSON object".to_owned())
            })?;
            coverage_interval = Some(parse_coverage_interval_json(ci_obj, true)?);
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

pub(super) fn parse_raw_real_from_json(json: &str) -> Result<RawDsiReal, DsiError> {
    let parsed: Value =
        serde_json::from_str(json).map_err(|err| DsiError::InvalidJson(err.to_string()))?;

    let root_obj = parsed
        .as_object()
        .ok_or_else(|| DsiError::InvalidJson("expected a JSON object".to_owned()))?;

    parse_raw_real_from_json_map(root_obj)
}

pub(super) fn parse_real_list_from_json<T>(
    json: &str,
    mut build: impl FnMut(RawDsiReal) -> Result<T, DsiError>,
) -> Result<(Option<String>, Vec<T>), DsiError> {
    let parsed: Value =
        serde_json::from_str(json).map_err(|err| DsiError::InvalidJson(err.to_string()))?;

    let root_obj = parsed
        .as_object()
        .ok_or_else(|| DsiError::InvalidJson("expected a JSON object".to_owned()))?;

    let list_obj = if let Some(wrapped) = get_json_field(root_obj, "si:realList", "realList")? {
        wrapped.as_object().ok_or_else(|| {
            DsiError::InvalidJson("'si:realList' must be a JSON object".to_owned())
        })?
    } else {
        root_obj
    };

    let label = get_optional_json_string(list_obj, "si:label", "label")?;

    let items_val = get_json_field(list_obj, "si:real", "real")?.ok_or_else(|| {
        DsiError::InvalidJson("missing required 'si:real' array in 'si:realList'".to_owned())
    })?;

    let items_arr = items_val.as_array().ok_or_else(|| {
        DsiError::InvalidJson("'si:real' inside 'si:realList' must be a JSON array".to_owned())
    })?;

    let mut items = Vec::with_capacity(items_arr.len());

    for entry in items_arr {
        let entry_obj = entry.as_object().ok_or_else(|| {
            DsiError::InvalidJson("each entry in 'si:real' must be a JSON object".to_owned())
        })?;

        let raw = parse_raw_real_from_json_map(entry_obj)?;
        items.push(build(raw)?);
    }

    Ok((label, items))
}
