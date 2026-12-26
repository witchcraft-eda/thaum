use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use super::types::{
    DSI_XML_NAMESPACE, DsiCoverageInterval, DsiDistribution, DsiError, DsiExpandedUncertainty,
    RawDsiReal,
};

/// Maximum XML element nesting depth permitted by the safe recursive parser.
const MAX_XML_DEPTH: usize = 64;

// --- XML encoding & pure-Rust safe XML parser ---

fn xml_escape(text: &str, out: &mut String) {
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
}

fn xml_unescape(raw: &str) -> Result<String, DsiError> {
    if !raw.contains('&') {
        return Ok(raw.to_owned());
    }

    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;

    while let Some(amp_idx) = rest.find('&') {
        out.push_str(&rest[..amp_idx]);
        let after_amp = &rest[amp_idx + 1..];

        let Some(semi_idx) = after_amp.find(';') else {
            return Err(DsiError::InvalidXml(
                "unterminated XML entity reference".to_owned(),
            ));
        };

        let entity = &after_amp[..semi_idx];

        match entity {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            num if num.starts_with("#x") || num.starts_with("#X") => {
                let hex = &num[2..];
                let code = u32::from_str_radix(hex, 16).map_err(|_| {
                    DsiError::InvalidXml(format!("invalid hex XML character reference '&{num};'"))
                })?;

                if code == 0 {
                    return Err(DsiError::InvalidXml(
                        "XML character reference cannot be NUL".to_owned(),
                    ));
                }

                let ch = char::from_u32(code).ok_or_else(|| {
                    DsiError::InvalidXml(format!(
                        "invalid Unicode scalar in XML character reference '&{num};'"
                    ))
                })?;

                out.push(ch);
            }
            num if num.starts_with('#') => {
                let dec = &num[1..];
                let code = dec.parse::<u32>().map_err(|_| {
                    DsiError::InvalidXml(format!(
                        "invalid decimal XML character reference '&{num};'"
                    ))
                })?;

                if code == 0 {
                    return Err(DsiError::InvalidXml(
                        "XML character reference cannot be NUL".to_owned(),
                    ));
                }

                let ch = char::from_u32(code).ok_or_else(|| {
                    DsiError::InvalidXml(format!(
                        "invalid Unicode scalar in XML character reference '&{num};'"
                    ))
                })?;

                out.push(ch);
            }
            unknown => {
                return Err(DsiError::InvalidXml(format!(
                    "unknown XML entity reference '&{unknown};'"
                )));
            }
        }

        rest = &after_amp[semi_idx + 1..];
    }

    out.push_str(rest);

    Ok(out)
}

fn write_xml_f64(value: f64, out: &mut String) -> Result<(), DsiError> {
    if !value.is_finite() {
        return Err(DsiError::NonFinite);
    }

    let clean = crate::format::normalize_zero(value);
    let _ = write!(out, "{clean}");

    Ok(())
}

pub(super) fn write_raw_real_xml(
    raw: &RawDsiReal,
    include_xmlns: bool,
    out: &mut String,
) -> Result<(), DsiError> {
    if !raw.value.is_finite() {
        return Err(DsiError::NonFinite);
    }

    if include_xmlns {
        out.push_str("<si:real xmlns:si=\"");
        out.push_str(DSI_XML_NAMESPACE);
        out.push_str("\">");
    } else {
        out.push_str("<si:real>");
    }

    if let Some(ref label) = raw.label {
        out.push_str("<si:label>");
        xml_escape(label, out);
        out.push_str("</si:label>");
    }

    out.push_str("<si:value>");
    write_xml_f64(raw.value, out)?;
    out.push_str("</si:value>");

    out.push_str("<si:unit>");
    xml_escape(&raw.unit, out);
    out.push_str("</si:unit>");

    if let Some(ref dt) = raw.date_time {
        out.push_str("<si:dateTime>");
        xml_escape(dt, out);
        out.push_str("</si:dateTime>");
    }

    if let Some(ref eu) = raw.expanded_uncertainty {
        eu.validate()?;

        out.push_str("<si:expandedUnc><si:uncertainty>");
        write_xml_f64(eu.uncertainty, out)?;
        out.push_str("</si:uncertainty><si:coverageFactor>");
        write_xml_f64(eu.coverage_factor, out)?;
        out.push_str("</si:coverageFactor><si:coverageProbability>");
        write_xml_f64(eu.coverage_probability, out)?;
        out.push_str("</si:coverageProbability>");

        if let Some(ref dist) = eu.distribution {
            out.push_str("<si:distribution>");
            xml_escape(dist.as_str(), out);
            out.push_str("</si:distribution>");
        }

        out.push_str("</si:expandedUnc>");
    }

    if let Some(ref ci) = raw.coverage_interval {
        ci.validate()?;

        out.push_str("<si:coverageInterval><si:standardUnc>");
        write_xml_f64(ci.standard_uncertainty, out)?;
        out.push_str("</si:standardUnc><si:intervalMin>");
        write_xml_f64(ci.interval_min, out)?;
        out.push_str("</si:intervalMin><si:intervalMax>");
        write_xml_f64(ci.interval_max, out)?;
        out.push_str("</si:intervalMax><si:coverageProbability>");
        write_xml_f64(ci.coverage_probability, out)?;
        out.push_str("</si:coverageProbability>");

        if let Some(ref dist) = ci.distribution {
            out.push_str("<si:distribution>");
            xml_escape(dist.as_str(), out);
            out.push_str("</si:distribution>");
        }

        out.push_str("</si:coverageInterval>");
    }

    out.push_str("</si:real>");

    Ok(())
}

pub(super) fn write_real_list_xml<T>(
    label: Option<&str>,
    items: &[T],
    mut to_raw: impl FnMut(&T) -> Result<RawDsiReal, DsiError>,
) -> Result<String, DsiError> {
    let mut out = String::new();
    out.push_str("<si:realList xmlns:si=\"");
    out.push_str(DSI_XML_NAMESPACE);
    out.push_str("\">");

    if let Some(label) = label {
        out.push_str("<si:label>");
        xml_escape(label, &mut out);
        out.push_str("</si:label>");
    }

    for item in items {
        let raw = to_raw(item)?;
        write_raw_real_xml(&raw, false, &mut out)?;
    }

    out.push_str("</si:realList>");

    Ok(out)
}

#[derive(Debug)]
struct XmlNode {
    raw_name: String,
    attributes: Vec<(String, String)>,
    children: Vec<XmlNode>,
    text: String,
}

struct XmlParser<'a> {
    input: &'a str,
    pos: usize,
}

impl<'a> XmlParser<'a> {
    fn new(input: &'a str) -> Self {
        Self { input, pos: 0 }
    }

    fn rest(&self) -> &'a str {
        &self.input[self.pos..]
    }

    fn peek_byte(&self) -> Option<u8> {
        self.input.as_bytes().get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek_byte(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn skip_comment(&mut self) -> Result<(), DsiError> {
        let after_open = &self.rest()[4..];

        let Some(end_idx) = after_open.find("-->") else {
            return Err(DsiError::InvalidXml("unterminated XML comment".to_owned()));
        };

        if after_open[..end_idx].contains("--") {
            return Err(DsiError::InvalidXml(
                "XML comment must not contain '--'".to_owned(),
            ));
        }

        self.pos += 4 + end_idx + 3;

        Ok(())
    }

    fn skip_processing_instruction(&mut self) -> Result<(), DsiError> {
        let after_open = &self.rest()[2..];

        let Some(end_idx) = after_open.find("?>") else {
            return Err(DsiError::InvalidXml(
                "unterminated XML processing instruction".to_owned(),
            ));
        };

        self.pos += 2 + end_idx + 2;

        Ok(())
    }

    fn skip_prolog_misc(&mut self) -> Result<(), DsiError> {
        loop {
            self.skip_ws();

            if self.rest().starts_with("<?") {
                self.skip_processing_instruction()?;
            } else if self.rest().starts_with("<!--") {
                self.skip_comment()?;
            } else {
                break;
            }
        }

        Ok(())
    }

    fn parse_name(&mut self) -> Result<&'a str, DsiError> {
        let bytes = self.input.as_bytes();
        let start = self.pos;

        let Some(&first) = bytes.get(self.pos) else {
            return Err(DsiError::InvalidXml(
                "unexpected end of input while expecting XML name".to_owned(),
            ));
        };

        if !(first.is_ascii_alphabetic() || first == b'_') {
            return Err(DsiError::InvalidXml(format!(
                "invalid start of XML name at byte {}",
                self.pos
            )));
        }

        self.pos += 1;
        let mut colon_count = 0_usize;

        while let Some(&b) = bytes.get(self.pos) {
            if b == b':' {
                colon_count += 1;
                self.pos += 1;
            } else if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.') {
                self.pos += 1;
            } else {
                break;
            }
        }

        let name = &self.input[start..self.pos];

        if colon_count > 1 || name.ends_with(':') {
            return Err(DsiError::InvalidXml(format!("invalid XML QName '{name}'")));
        }

        Ok(name)
    }

    fn parse_attribute(&mut self) -> Result<(String, String), DsiError> {
        let name = self.parse_name()?.to_owned();
        self.skip_ws();

        if self.peek_byte() != Some(b'=') {
            return Err(DsiError::InvalidXml(format!(
                "expected '=' after XML attribute '{name}'"
            )));
        }

        self.pos += 1;
        self.skip_ws();

        let quote = match self.peek_byte() {
            Some(b'"') => b'"',
            Some(b'\'') => b'\'',
            _ => {
                return Err(DsiError::InvalidXml(format!(
                    "expected quoted value for XML attribute '{name}'"
                )));
            }
        };

        self.pos += 1;
        let val_start = self.pos;

        while let Some(b) = self.peek_byte() {
            if b == quote {
                let raw_val = &self.input[val_start..self.pos];
                self.pos += 1;
                let value = xml_unescape(raw_val)?;
                return Ok((name, value));
            }

            if b == b'<' {
                return Err(DsiError::InvalidXml(format!(
                    "unescaped '<' inside XML attribute '{name}'"
                )));
            }

            self.pos += 1;
        }

        Err(DsiError::InvalidXml(format!(
            "unterminated quote in XML attribute '{name}'"
        )))
    }

    fn parse_element(&mut self, depth: usize) -> Result<XmlNode, DsiError> {
        if depth >= MAX_XML_DEPTH {
            return Err(DsiError::InvalidXml(
                "XML element nesting depth limit exceeded".to_owned(),
            ));
        }

        if self.peek_byte() != Some(b'<') {
            return Err(DsiError::InvalidXml(format!(
                "expected '<' at byte {}",
                self.pos
            )));
        }

        self.pos += 1;

        if matches!(self.peek_byte(), Some(b'/' | b'!' | b'?')) {
            return Err(DsiError::InvalidXml(format!(
                "unexpected markup token at byte {}",
                self.pos
            )));
        }

        let raw_name = self.parse_name()?.to_owned();
        let mut attributes: Vec<(String, String)> = Vec::new();

        loop {
            let before_ws = self.pos;
            self.skip_ws();
            let had_ws = self.pos > before_ws;

            if self.rest().starts_with("/>") {
                self.pos += 2;
                return Ok(XmlNode {
                    raw_name,
                    attributes,
                    children: Vec::new(),
                    text: String::new(),
                });
            }

            if self.peek_byte() == Some(b'>') {
                self.pos += 1;
                break;
            }

            if !had_ws {
                return Err(DsiError::InvalidXml(format!(
                    "expected whitespace or '>' inside opening tag '<{raw_name}>'"
                )));
            }

            let (attr_name, attr_val) = self.parse_attribute()?;

            if attributes
                .iter()
                .any(|(existing, _)| existing == &attr_name)
            {
                return Err(DsiError::InvalidXml(format!(
                    "duplicate XML attribute '{attr_name}' on '<{raw_name}>'"
                )));
            }

            attributes.push((attr_name, attr_val));
        }

        let mut children = Vec::new();
        let mut text = String::new();

        loop {
            if self.pos >= self.input.len() {
                return Err(DsiError::InvalidXml(format!(
                    "unclosed XML element '<{raw_name}>'"
                )));
            }

            if self.rest().starts_with("</") {
                self.pos += 2;
                let close_name = self.parse_name()?;
                self.skip_ws();

                if self.peek_byte() != Some(b'>') {
                    return Err(DsiError::InvalidXml(format!(
                        "expected '>' after closing tag name '</{close_name}'"
                    )));
                }

                self.pos += 1;

                if close_name != raw_name {
                    return Err(DsiError::InvalidXml(format!(
                        "mismatched XML closing tag: expected '</{raw_name}>', found '</{close_name}>'"
                    )));
                }

                break;
            }

            if self.rest().starts_with("<!--") {
                self.skip_comment()?;
                continue;
            }

            if self.rest().starts_with("<![CDATA[") {
                let after_open = &self.rest()[9..];
                let Some(end_idx) = after_open.find("]]>") else {
                    return Err(DsiError::InvalidXml(
                        "unterminated XML CDATA section".to_owned(),
                    ));
                };

                text.push_str(&after_open[..end_idx]);
                self.pos += 9 + end_idx + 3;
                continue;
            }

            if self.rest().starts_with("<?") {
                self.skip_processing_instruction()?;
                continue;
            }

            if self.peek_byte() == Some(b'<') {
                let child = self.parse_element(depth + 1)?;
                children.push(child);
                continue;
            }

            let chunk_start = self.pos;

            while let Some(b) = self.peek_byte() {
                if b == b'<' {
                    break;
                }

                self.pos += 1;
            }

            let raw_chunk = &self.input[chunk_start..self.pos];

            if raw_chunk.contains("]]>") {
                return Err(DsiError::InvalidXml(
                    "illegal ']]>' sequence in XML character data".to_owned(),
                ));
            }

            let unescaped = xml_unescape(raw_chunk)?;
            text.push_str(&unescaped);
        }

        if !children.is_empty() && !text.trim().is_empty() {
            return Err(DsiError::InvalidXml(format!(
                "unexpected mixed character data inside '<{raw_name}>'"
            )));
        }

        Ok(XmlNode {
            raw_name,
            attributes,
            children,
            text,
        })
    }
}

fn parse_xml_document(xml: &str) -> Result<XmlNode, DsiError> {
    let stripped = xml.strip_prefix('\u{feff}').unwrap_or(xml);
    let mut parser = XmlParser::new(stripped);

    parser.skip_prolog_misc()?;

    if parser.pos >= parser.input.len() {
        return Err(DsiError::InvalidXml("empty XML document".to_owned()));
    }

    let root = parser.parse_element(0)?;
    parser.skip_prolog_misc()?;

    if parser.pos != parser.input.len() {
        return Err(DsiError::InvalidXml(
            "unexpected trailing content after root XML element".to_owned(),
        ));
    }

    Ok(root)
}

fn collect_si_prefixes<'a>(node: &'a XmlNode, inherited: &[&'a str]) -> Vec<&'a str> {
    let mut prefixes: Vec<&'a str> = inherited.to_vec();

    for (attr_name, attr_val) in &node.attributes {
        if let Some(prefix) = attr_name.strip_prefix("xmlns:")
            && (attr_val == DSI_XML_NAMESPACE || attr_val.contains("ptb.de/si"))
            && !prefixes.contains(&prefix)
        {
            prefixes.push(prefix);
        }
    }

    prefixes
}

fn si_local_name<'a>(raw_name: &'a str, si_prefixes: &[&str]) -> Option<&'a str> {
    match raw_name.split_once(':') {
        None => Some(raw_name),
        Some(("si", local)) => Some(local),
        Some((prefix, local)) if si_prefixes.contains(&prefix) => Some(local),
        Some(_) => None,
    }
}

fn ensure_leaf_xml(node: &XmlNode) -> Result<(), DsiError> {
    if !node.children.is_empty() {
        return Err(DsiError::InvalidXml(format!(
            "expected text leaf element '{}', found nested child elements",
            node.raw_name
        )));
    }

    Ok(())
}

fn parse_xml_f64(node: &XmlNode) -> Result<f64, DsiError> {
    ensure_leaf_xml(node)?;

    let trimmed = node.text.trim();

    if trimmed.is_empty() {
        return Err(DsiError::InvalidXml(format!(
            "empty numeric value in XML element '{}'",
            node.raw_name
        )));
    }

    let val = trimmed.parse::<f64>().map_err(|_| {
        DsiError::InvalidXml(format!(
            "invalid numeric value '{trimmed}' in XML element '{}'",
            node.raw_name
        ))
    })?;

    if !val.is_finite() {
        return Err(DsiError::NonFinite);
    }

    Ok(val)
}

fn parse_expanded_unc_xml(
    node: &XmlNode,
    parent_prefixes: &[&str],
    v2_names: bool,
) -> Result<DsiExpandedUncertainty, DsiError> {
    let prefixes = collect_si_prefixes(node, parent_prefixes);
    let mut uncertainty: Option<f64> = None;
    let mut coverage_factor: Option<f64> = None;
    let mut coverage_probability: Option<f64> = None;
    let mut distribution: Option<DsiDistribution> = None;

    for child in &node.children {
        let child_prefixes = collect_si_prefixes(child, &prefixes);

        match si_local_name(&child.raw_name, &child_prefixes) {
            Some("uncertainty") if !v2_names => {
                if uncertainty.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:uncertainty' element".to_owned(),
                    ));
                }

                uncertainty = Some(parse_xml_f64(child)?);
            }
            Some("valueExpandedMU") if v2_names => {
                if uncertainty.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:valueExpandedMU' element".to_owned(),
                    ));
                }

                uncertainty = Some(parse_xml_f64(child)?);
            }
            Some("coverageFactor") => {
                if coverage_factor.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:coverageFactor' element".to_owned(),
                    ));
                }

                coverage_factor = Some(parse_xml_f64(child)?);
            }
            Some("coverageProbability") => {
                if coverage_probability.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:coverageProbability' element".to_owned(),
                    ));
                }

                coverage_probability = Some(parse_xml_f64(child)?);
            }
            Some("distribution") => {
                if distribution.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:distribution' element".to_owned(),
                    ));
                }

                ensure_leaf_xml(child)?;
                distribution = Some(DsiDistribution::parse(&child.text));
            }
            _ => {}
        }
    }

    let unc_field = if v2_names {
        "si:valueExpandedMU"
    } else {
        "si:uncertainty"
    };

    let uncertainty = uncertainty
        .ok_or_else(|| DsiError::InvalidXml(format!("missing required element '{unc_field}'")))?;
    let coverage_factor = coverage_factor.ok_or_else(|| {
        DsiError::InvalidXml("missing required element 'si:coverageFactor'".to_owned())
    })?;
    let coverage_probability = coverage_probability.ok_or_else(|| {
        DsiError::InvalidXml("missing required element 'si:coverageProbability'".to_owned())
    })?;

    DsiExpandedUncertainty::new(
        uncertainty,
        coverage_factor,
        coverage_probability,
        distribution,
    )
}

fn parse_coverage_interval_xml(
    node: &XmlNode,
    parent_prefixes: &[&str],
    v2_names: bool,
) -> Result<DsiCoverageInterval, DsiError> {
    let prefixes = collect_si_prefixes(node, parent_prefixes);
    let mut standard_uncertainty: Option<f64> = None;
    let mut interval_min: Option<f64> = None;
    let mut interval_max: Option<f64> = None;
    let mut coverage_probability: Option<f64> = None;
    let mut distribution: Option<DsiDistribution> = None;

    for child in &node.children {
        let child_prefixes = collect_si_prefixes(child, &prefixes);

        match si_local_name(&child.raw_name, &child_prefixes) {
            Some("standardUnc") if !v2_names => {
                if standard_uncertainty.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:standardUnc' element".to_owned(),
                    ));
                }

                standard_uncertainty = Some(parse_xml_f64(child)?);
            }
            Some("valueStandardMU") if v2_names => {
                if standard_uncertainty.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:valueStandardMU' element".to_owned(),
                    ));
                }

                standard_uncertainty = Some(parse_xml_f64(child)?);
            }
            Some("intervalMin") => {
                if interval_min.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:intervalMin' element".to_owned(),
                    ));
                }

                interval_min = Some(parse_xml_f64(child)?);
            }
            Some("intervalMax") => {
                if interval_max.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:intervalMax' element".to_owned(),
                    ));
                }

                interval_max = Some(parse_xml_f64(child)?);
            }
            Some("coverageProbability") => {
                if coverage_probability.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:coverageProbability' element".to_owned(),
                    ));
                }

                coverage_probability = Some(parse_xml_f64(child)?);
            }
            Some("distribution") => {
                if distribution.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:distribution' element".to_owned(),
                    ));
                }

                ensure_leaf_xml(child)?;
                distribution = Some(DsiDistribution::parse(&child.text));
            }
            _ => {}
        }
    }

    let std_field = if v2_names {
        "si:valueStandardMU"
    } else {
        "si:standardUnc"
    };

    let standard_uncertainty = standard_uncertainty
        .ok_or_else(|| DsiError::InvalidXml(format!("missing required element '{std_field}'")))?;
    let interval_min = interval_min.ok_or_else(|| {
        DsiError::InvalidXml("missing required element 'si:intervalMin'".to_owned())
    })?;
    let interval_max = interval_max.ok_or_else(|| {
        DsiError::InvalidXml("missing required element 'si:intervalMax'".to_owned())
    })?;
    let coverage_probability = coverage_probability.ok_or_else(|| {
        DsiError::InvalidXml("missing required element 'si:coverageProbability'".to_owned())
    })?;

    DsiCoverageInterval::new(
        standard_uncertainty,
        interval_min,
        interval_max,
        coverage_probability,
        distribution,
    )
}

fn parse_raw_real_from_xml_node(
    node: &XmlNode,
    parent_prefixes: &[&str],
) -> Result<RawDsiReal, DsiError> {
    let prefixes = collect_si_prefixes(node, parent_prefixes);
    let mut label: Option<String> = None;
    let mut value: Option<f64> = None;
    let mut unit: Option<String> = None;
    let mut date_time: Option<String> = None;
    let mut expanded_uncertainty: Option<DsiExpandedUncertainty> = None;
    let mut coverage_interval: Option<DsiCoverageInterval> = None;

    for child in &node.children {
        let child_prefixes = collect_si_prefixes(child, &prefixes);

        match si_local_name(&child.raw_name, &child_prefixes) {
            Some("label") => {
                if label.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:label' element".to_owned(),
                    ));
                }

                ensure_leaf_xml(child)?;
                label = Some(child.text.clone());
            }
            Some("value") => {
                if value.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:value' element".to_owned(),
                    ));
                }

                value = Some(parse_xml_f64(child)?);
            }
            Some("unit") => {
                if unit.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:unit' element".to_owned(),
                    ));
                }

                ensure_leaf_xml(child)?;
                unit = Some(child.text.trim().to_owned());
            }
            Some("dateTime") => {
                if date_time.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:dateTime' element".to_owned(),
                    ));
                }

                ensure_leaf_xml(child)?;
                date_time = Some(child.text.trim().to_owned());
            }
            Some("expandedUnc") => {
                if expanded_uncertainty.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:expandedUnc' element".to_owned(),
                    ));
                }

                expanded_uncertainty = Some(parse_expanded_unc_xml(child, &child_prefixes, false)?);
            }
            Some("coverageInterval") => {
                if coverage_interval.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:coverageInterval' element".to_owned(),
                    ));
                }

                coverage_interval =
                    Some(parse_coverage_interval_xml(child, &child_prefixes, false)?);
            }
            Some("measurementUncertaintyUnivariate") => {
                for grand in &child.children {
                    let grand_prefixes = collect_si_prefixes(grand, &child_prefixes);

                    match si_local_name(&grand.raw_name, &grand_prefixes) {
                        Some("expandedMU") => {
                            if expanded_uncertainty.is_some() {
                                return Err(DsiError::InvalidXml(
                                    "duplicate expanded uncertainty element".to_owned(),
                                ));
                            }

                            expanded_uncertainty =
                                Some(parse_expanded_unc_xml(grand, &grand_prefixes, true)?);
                        }
                        Some("coverageIntervalMU") => {
                            if coverage_interval.is_some() {
                                return Err(DsiError::InvalidXml(
                                    "duplicate coverage interval element".to_owned(),
                                ));
                            }

                            coverage_interval =
                                Some(parse_coverage_interval_xml(grand, &grand_prefixes, true)?);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    let value = value
        .ok_or_else(|| DsiError::InvalidXml("missing required element 'si:value'".to_owned()))?;
    let unit =
        unit.ok_or_else(|| DsiError::InvalidXml("missing required element 'si:unit'".to_owned()))?;

    Ok(RawDsiReal {
        label,
        value,
        unit,
        date_time,
        expanded_uncertainty,
        coverage_interval,
    })
}

pub(super) fn parse_raw_real_from_xml(xml: &str) -> Result<RawDsiReal, DsiError> {
    let root = parse_xml_document(xml)?;
    let prefixes = collect_si_prefixes(&root, &[]);

    if si_local_name(&root.raw_name, &prefixes) != Some("real") {
        return Err(DsiError::InvalidXml(format!(
            "expected root element 'si:real', found '{}'",
            root.raw_name
        )));
    }

    parse_raw_real_from_xml_node(&root, &prefixes)
}

pub(super) fn parse_real_list_from_xml<T>(
    xml: &str,
    mut build: impl FnMut(RawDsiReal) -> Result<T, DsiError>,
) -> Result<(Option<String>, Vec<T>), DsiError> {
    let root = parse_xml_document(xml)?;
    let prefixes = collect_si_prefixes(&root, &[]);

    if si_local_name(&root.raw_name, &prefixes) != Some("realList") {
        return Err(DsiError::InvalidXml(format!(
            "expected root element 'si:realList', found '{}'",
            root.raw_name
        )));
    }

    let mut label: Option<String> = None;
    let mut items = Vec::new();

    for child in &root.children {
        let child_prefixes = collect_si_prefixes(child, &prefixes);

        match si_local_name(&child.raw_name, &child_prefixes) {
            Some("label") => {
                if label.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:label' element in 'si:realList'".to_owned(),
                    ));
                }

                ensure_leaf_xml(child)?;
                label = Some(child.text.clone());
            }
            Some("real") => {
                let raw = parse_raw_real_from_xml_node(child, &child_prefixes)?;
                items.push(build(raw)?);
            }
            _ => {}
        }
    }

    Ok((label, items))
}
