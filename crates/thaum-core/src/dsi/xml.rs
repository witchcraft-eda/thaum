use alloc::borrow::{Cow, ToOwned};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::parsing::{fast_parse_f64, swar_find_byte, swar_find_byte2};

use super::types::{
    DSI_XML_NAMESPACE, DsiCoverageInterval, DsiDistribution, DsiError, DsiExpandedUncertainty,
    RawDsiReal,
};

/// Maximum XML element nesting depth permitted by the safe recursive parser.
const MAX_XML_DEPTH: usize = 64;

/// 256-byte ASCII classification table for XML QName bytes:
/// - `0`: invalid name byte
/// - `1`: valid continuation byte (`0-9`, `-`, `.`)
/// - `2`: valid start and continuation byte (`A-Z`, `a-z`, `_`)
/// - `3`: QName namespace separator (`:`)
const XML_NAME_BYTE_LUT: [u8; 256] = {
    let mut lut = [0_u8; 256];
    let mut b = b'A';
    while b <= b'Z' {
        lut[b as usize] = 2;
        b += 1;
    }
    let mut b = b'a';
    while b <= b'z' {
        lut[b as usize] = 2;
        b += 1;
    }
    lut[b'_' as usize] = 2;
    let mut b = b'0';
    while b <= b'9' {
        lut[b as usize] = 1;
        b += 1;
    }
    lut[b'-' as usize] = 1;
    lut[b'.' as usize] = 1;
    lut[b':' as usize] = 3;
    lut
};

// --- XML encoding & zero-DOM safe streaming XML parser ---

fn xml_escape(text: &str, out: &mut String) {
    let bytes = text.as_bytes();
    let mut span_start = 0;

    for (i, &b) in bytes.iter().enumerate() {
        let escaped = match b {
            b'&' => "&amp;",
            b'<' => "&lt;",
            b'>' => "&gt;",
            b'"' => "&quot;",
            b'\'' => "&apos;",
            _ => continue,
        };

        if span_start < i {
            out.push_str(&text[span_start..i]);
        }
        out.push_str(escaped);
        span_start = i + 1;
    }

    if span_start < bytes.len() {
        out.push_str(&text[span_start..]);
    }
}

#[inline]
fn check_no_cdata_end(raw: &str) -> Result<(), DsiError> {
    let bytes = raw.as_bytes();
    let mut pos = 0;

    while pos + 2 < bytes.len() {
        let idx = swar_find_byte(bytes, pos, b']');
        if idx + 2 >= bytes.len() {
            break;
        }
        if bytes[idx + 1] == b']' && bytes[idx + 2] == b'>' {
            return Err(DsiError::InvalidXml(
                "illegal ']]>' sequence in XML character data".to_owned(),
            ));
        }
        pos = idx + 1;
    }

    Ok(())
}

fn xml_unescape_into(raw: &str, first_amp: usize, out: &mut String) -> Result<(), DsiError> {
    let bytes = raw.as_bytes();
    out.push_str(&raw[..first_amp]);
    let mut pos = first_amp;

    while pos < bytes.len() {
        let after_amp = pos + 1;
        let semi_idx = swar_find_byte(bytes, after_amp, b';');

        if semi_idx >= bytes.len() {
            return Err(DsiError::InvalidXml(
                "unterminated XML entity reference".to_owned(),
            ));
        }

        let entity = &raw[after_amp..semi_idx];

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

        let next_start = semi_idx + 1;
        let next_amp = swar_find_byte(bytes, next_start, b'&');
        out.push_str(&raw[next_start..next_amp]);
        pos = next_amp;
    }

    Ok(())
}

#[inline]
fn xml_unescape_cow<'a>(raw: &'a str) -> Result<Cow<'a, str>, DsiError> {
    let bytes = raw.as_bytes();
    let first_amp = swar_find_byte(bytes, 0, b'&');
    if first_amp == bytes.len() {
        return Ok(Cow::Borrowed(raw));
    }

    let mut out = String::with_capacity(raw.len());
    xml_unescape_into(raw, first_amp, &mut out)?;
    Ok(Cow::Owned(out))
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
    let mut out = String::with_capacity(128 + items.len().saturating_mul(160));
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

/// Stack-backed scoped namespace prefix list avoiding heap allocations for <= 4 custom prefixes.
struct SiPrefixes<'a> {
    inline: [&'a str; 4],
    len: usize,
    overflow: Option<Vec<&'a str>>,
}

impl<'a> SiPrefixes<'a> {
    #[inline]
    const fn new() -> Self {
        Self {
            inline: [""; 4],
            len: 0,
            overflow: None,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        if let Some(ref v) = self.overflow {
            v.len()
        } else {
            self.len
        }
    }

    #[inline]
    fn contains(&self, prefix: &str) -> bool {
        if let Some(ref v) = self.overflow {
            v.contains(&prefix)
        } else {
            self.inline[..self.len].contains(&prefix)
        }
    }

    #[inline]
    fn push_unique(&mut self, prefix: &'a str) {
        if self.contains(prefix) {
            return;
        }
        if let Some(ref mut v) = self.overflow {
            v.push(prefix);
        } else if self.len < self.inline.len() {
            self.inline[self.len] = prefix;
            self.len += 1;
        } else {
            let mut v = Vec::with_capacity(8);
            v.extend_from_slice(&self.inline);
            v.push(prefix);
            self.overflow = Some(v);
        }
    }

    #[inline]
    fn truncate(&mut self, saved_len: usize) {
        if let Some(ref mut v) = self.overflow {
            v.truncate(saved_len);
        } else {
            self.len = saved_len.min(self.len);
        }
    }
}

/// Stack-backed duplicate attribute detector avoiding heap allocations for <= 8 attributes per tag.
struct AttrSet<'a> {
    inline: [&'a str; 8],
    len: usize,
    overflow: Option<Vec<&'a str>>,
}

impl<'a> AttrSet<'a> {
    #[inline]
    const fn new() -> Self {
        Self {
            inline: [""; 8],
            len: 0,
            overflow: None,
        }
    }

    #[inline]
    fn insert_unique(&mut self, name: &'a str) -> bool {
        if let Some(ref mut v) = self.overflow {
            if v.contains(&name) {
                return false;
            }
            v.push(name);
            true
        } else {
            if self.inline[..self.len].contains(&name) {
                return false;
            }
            if self.len < self.inline.len() {
                self.inline[self.len] = name;
                self.len += 1;
            } else {
                let mut v = Vec::with_capacity(16);
                v.extend_from_slice(&self.inline);
                v.push(name);
                self.overflow = Some(v);
            }
            true
        }
    }
}

#[derive(Clone, Copy)]
struct OpenTag<'a> {
    raw_name: &'a str,
    self_closing: bool,
    saved_prefix_len: usize,
}

#[inline]
fn si_local_name<'a>(raw_name: &'a str, si_prefixes: &SiPrefixes<'_>) -> Option<&'a str> {
    let bytes = raw_name.as_bytes();
    if bytes.len() >= 3 && bytes[0] == b's' && bytes[1] == b'i' && bytes[2] == b':' {
        return Some(&raw_name[3..]);
    }
    let colon = swar_find_byte(bytes, 0, b':');
    if colon == bytes.len() {
        Some(raw_name)
    } else {
        let prefix = &raw_name[..colon];
        if si_prefixes.contains(prefix) {
            Some(&raw_name[colon + 1..])
        } else {
            None
        }
    }
}

#[inline]
fn is_all_ascii_xml_ws(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
}

struct XmlParser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> XmlParser<'a> {
    #[inline]
    fn new(input: &'a str) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn rest(&self) -> &'a str {
        &self.input[self.pos..]
    }

    #[inline]
    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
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

            let rest = self.bytes.get(self.pos..).unwrap_or(&[]);
            if rest.starts_with(b"<?") {
                self.skip_processing_instruction()?;
            } else if rest.starts_with(b"<!--") {
                self.skip_comment()?;
            } else {
                break;
            }
        }

        Ok(())
    }

    #[inline]
    fn parse_name(&mut self) -> Result<&'a str, DsiError> {
        let start = self.pos;

        let Some(&first) = self.bytes.get(self.pos) else {
            return Err(DsiError::InvalidXml(
                "unexpected end of input while expecting XML name".to_owned(),
            ));
        };

        if XML_NAME_BYTE_LUT[first as usize] != 2 {
            return Err(DsiError::InvalidXml(format!(
                "invalid start of XML name at byte {}",
                self.pos
            )));
        }

        self.pos += 1;
        let mut colon_count = 0_usize;

        while self.pos < self.bytes.len() {
            let cls = XML_NAME_BYTE_LUT[self.bytes[self.pos] as usize];
            if cls == 0 {
                break;
            }
            if cls == 3 {
                colon_count += 1;
            }
            self.pos += 1;
        }

        let name = &self.input[start..self.pos];

        if colon_count > 1 || self.bytes[self.pos - 1] == b':' {
            return Err(DsiError::InvalidXml(format!("invalid XML QName '{name}'")));
        }

        Ok(name)
    }

    #[inline]
    fn parse_attribute(&mut self) -> Result<(&'a str, Cow<'a, str>), DsiError> {
        let name = self.parse_name()?;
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
        let stop = swar_find_byte2(self.bytes, val_start, quote, b'<');

        if stop >= self.bytes.len() {
            return Err(DsiError::InvalidXml(format!(
                "unterminated quote in XML attribute '{name}'"
            )));
        }

        if self.bytes[stop] == b'<' {
            return Err(DsiError::InvalidXml(format!(
                "unescaped '<' inside XML attribute '{name}'"
            )));
        }

        let raw_val = &self.input[val_start..stop];
        self.pos = stop + 1;
        let value = xml_unescape_cow(raw_val)?;
        Ok((name, value))
    }

    #[inline]
    fn parse_open_tag(
        &mut self,
        depth: usize,
        prefixes: &mut SiPrefixes<'a>,
    ) -> Result<OpenTag<'a>, DsiError> {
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

        let raw_name = self.parse_name()?;
        let saved_prefix_len = prefixes.len();

        // Fast path: tag closes immediately with '>' (most D-SI child elements).
        if self.peek_byte() == Some(b'>') {
            self.pos += 1;
            return Ok(OpenTag {
                raw_name,
                self_closing: false,
                saved_prefix_len,
            });
        }

        let mut attrs = AttrSet::new();

        loop {
            let before_ws = self.pos;
            self.skip_ws();
            let had_ws = self.pos > before_ws;

            if self.pos + 1 < self.bytes.len()
                && self.bytes[self.pos] == b'/'
                && self.bytes[self.pos + 1] == b'>'
            {
                self.pos += 2;
                return Ok(OpenTag {
                    raw_name,
                    self_closing: true,
                    saved_prefix_len,
                });
            }

            if self.peek_byte() == Some(b'>') {
                self.pos += 1;
                return Ok(OpenTag {
                    raw_name,
                    self_closing: false,
                    saved_prefix_len,
                });
            }

            if !had_ws {
                return Err(DsiError::InvalidXml(format!(
                    "expected whitespace or '>' inside opening tag '<{raw_name}>'"
                )));
            }

            let (attr_name, attr_val) = self.parse_attribute()?;

            if !attrs.insert_unique(attr_name) {
                return Err(DsiError::InvalidXml(format!(
                    "duplicate XML attribute '{attr_name}' on '<{raw_name}>'"
                )));
            }

            if let Some(prefix) = attr_name.strip_prefix("xmlns:")
                && (attr_val == DSI_XML_NAMESPACE || attr_val.contains("ptb.de/si"))
            {
                prefixes.push_unique(prefix);
            }
        }
    }

    #[inline]
    fn parse_close_tag(&mut self, expected_name: &str) -> Result<(), DsiError> {
        // Fast path: closing tag matches `expected_name` immediately followed by `>`.
        let exp = expected_name.as_bytes();
        let after = self.pos + exp.len();
        if after < self.bytes.len()
            && self.bytes[after] == b'>'
            && &self.bytes[self.pos..after] == exp
        {
            self.pos = after + 1;
            return Ok(());
        }

        let close_name = self.parse_name()?;
        self.skip_ws();

        if self.peek_byte() != Some(b'>') {
            return Err(DsiError::InvalidXml(format!(
                "expected '>' after closing tag name '</{close_name}'"
            )));
        }

        self.pos += 1;

        if close_name != expected_name {
            return Err(DsiError::InvalidXml(format!(
                "mismatched XML closing tag: expected '</{expected_name}>', found '</{close_name}>'"
            )));
        }

        Ok(())
    }

    /// Read the character content of a leaf XML element and verify its closing tag.
    /// Returns `Cow::Borrowed` with zero heap allocations on the common single-chunk unescaped path.
    fn read_leaf_text(
        &mut self,
        tag: OpenTag<'a>,
        prefixes: &mut SiPrefixes<'a>,
    ) -> Result<Cow<'a, str>, DsiError> {
        if tag.self_closing {
            prefixes.truncate(tag.saved_prefix_len);
            return Ok(Cow::Borrowed(""));
        }

        // Fast path: text directly followed by `</tag>` with no comments/CDATA/PIs.
        let start = self.pos;
        let lt = swar_find_byte(self.bytes, start, b'<');

        if lt >= self.bytes.len() {
            return Err(DsiError::InvalidXml(format!(
                "unclosed XML element '<{}>'",
                tag.raw_name
            )));
        }

        if self.bytes.get(lt + 1) == Some(&b'/') {
            let raw_chunk = &self.input[start..lt];
            let raw_bytes = raw_chunk.as_bytes();
            let special = swar_find_byte2(raw_bytes, 0, b'&', b']');
            self.pos = lt + 2;
            self.parse_close_tag(tag.raw_name)?;
            prefixes.truncate(tag.saved_prefix_len);
            if special == raw_bytes.len() {
                return Ok(Cow::Borrowed(raw_chunk));
            }
            check_no_cdata_end(raw_chunk)?;
            return xml_unescape_cow(raw_chunk);
        }

        // Slow path: leaf contains comments, CDATA sections, PIs, or an illegal nested child.
        let mut text = String::new();
        if lt > start {
            let raw_chunk = &self.input[start..lt];
            check_no_cdata_end(raw_chunk)?;
            let first_amp = swar_find_byte(raw_chunk.as_bytes(), 0, b'&');
            if first_amp == raw_chunk.len() {
                text.push_str(raw_chunk);
            } else {
                xml_unescape_into(raw_chunk, first_amp, &mut text)?;
            }
        }
        self.pos = lt;

        loop {
            if self.pos >= self.bytes.len() {
                return Err(DsiError::InvalidXml(format!(
                    "unclosed XML element '<{}>'",
                    tag.raw_name
                )));
            }

            let rest = &self.bytes[self.pos..];

            if rest.starts_with(b"</") {
                self.pos += 2;
                self.parse_close_tag(tag.raw_name)?;
                prefixes.truncate(tag.saved_prefix_len);
                return Ok(Cow::Owned(text));
            }

            if rest.starts_with(b"<!--") {
                self.skip_comment()?;
                continue;
            }

            if rest.starts_with(b"<![CDATA[") {
                let after_open = &self.input[self.pos + 9..];
                let Some(end_idx) = after_open.find("]]>") else {
                    return Err(DsiError::InvalidXml(
                        "unterminated XML CDATA section".to_owned(),
                    ));
                };
                text.push_str(&after_open[..end_idx]);
                self.pos += 9 + end_idx + 3;
                continue;
            }

            if rest.starts_with(b"<?") {
                self.skip_processing_instruction()?;
                continue;
            }

            if rest[0] == b'<' {
                return Err(DsiError::InvalidXml(format!(
                    "expected text leaf element '{}', found nested child elements",
                    tag.raw_name
                )));
            }

            let chunk_start = self.pos;
            let next_lt = swar_find_byte(self.bytes, chunk_start, b'<');
            let raw_chunk = &self.input[chunk_start..next_lt];
            self.pos = next_lt;

            check_no_cdata_end(raw_chunk)?;
            let first_amp = swar_find_byte(raw_chunk.as_bytes(), 0, b'&');
            if first_amp == raw_chunk.len() {
                text.push_str(raw_chunk);
            } else {
                xml_unescape_into(raw_chunk, first_amp, &mut text)?;
            }
        }
    }

    #[inline]
    fn parse_leaf_f64(
        &mut self,
        tag: OpenTag<'a>,
        prefixes: &mut SiPrefixes<'a>,
    ) -> Result<f64, DsiError> {
        let text = self.read_leaf_text(tag, prefixes)?;
        let trimmed = text.trim();

        if trimmed.is_empty() {
            return Err(DsiError::InvalidXml(format!(
                "empty numeric value in XML element '{}'",
                tag.raw_name
            )));
        }

        let val = fast_parse_f64(trimmed).map_err(|_| {
            DsiError::InvalidXml(format!(
                "invalid numeric value '{trimmed}' in XML element '{}'",
                tag.raw_name
            ))
        })?;

        if !val.is_finite() {
            return Err(DsiError::NonFinite);
        }

        Ok(val)
    }

    /// Stream child elements of a container tag, enforcing all XML well-formedness, depth,
    /// entity, CDATA, comment, closing-tag, and mixed-content rules.
    fn parse_children(
        &mut self,
        tag: OpenTag<'a>,
        depth: usize,
        prefixes: &mut SiPrefixes<'a>,
        mut on_child: impl FnMut(
            &mut Self,
            OpenTag<'a>,
            usize,
            &mut SiPrefixes<'a>,
        ) -> Result<(), DsiError>,
    ) -> Result<(), DsiError> {
        if tag.self_closing {
            prefixes.truncate(tag.saved_prefix_len);
            return Ok(());
        }

        let mut has_children = false;
        let mut has_non_ws_text = false;

        loop {
            if self.pos >= self.bytes.len() {
                return Err(DsiError::InvalidXml(format!(
                    "unclosed XML element '<{}>'",
                    tag.raw_name
                )));
            }

            let b = self.bytes[self.pos];

            if b == b'<' {
                let rest = &self.bytes[self.pos..];

                if rest.starts_with(b"</") {
                    self.pos += 2;
                    self.parse_close_tag(tag.raw_name)?;
                    break;
                }

                if rest.starts_with(b"<!--") {
                    self.skip_comment()?;
                    continue;
                }

                if rest.starts_with(b"<![CDATA[") {
                    let after_open = &self.input[self.pos + 9..];
                    let Some(end_idx) = after_open.find("]]>") else {
                        return Err(DsiError::InvalidXml(
                            "unterminated XML CDATA section".to_owned(),
                        ));
                    };
                    if !after_open[..end_idx].trim().is_empty() {
                        has_non_ws_text = true;
                    }
                    self.pos += 9 + end_idx + 3;
                    continue;
                }

                if rest.starts_with(b"<?") {
                    self.skip_processing_instruction()?;
                    continue;
                }

                let child_tag = self.parse_open_tag(depth + 1, prefixes)?;
                has_children = true;
                on_child(self, child_tag, depth + 1, prefixes)?;
                continue;
            }

            let chunk_start = self.pos;
            let next_lt = swar_find_byte(self.bytes, chunk_start, b'<');
            self.pos = next_lt;

            let raw_bytes = &self.bytes[chunk_start..next_lt];
            if is_all_ascii_xml_ws(raw_bytes) {
                continue;
            }

            let raw_chunk = &self.input[chunk_start..next_lt];
            check_no_cdata_end(raw_chunk)?;
            let unescaped = xml_unescape_cow(raw_chunk)?;
            if !unescaped.trim().is_empty() {
                has_non_ws_text = true;
            }
        }

        prefixes.truncate(tag.saved_prefix_len);

        if has_children && has_non_ws_text {
            return Err(DsiError::InvalidXml(format!(
                "unexpected mixed character data inside '<{}>'",
                tag.raw_name
            )));
        }

        Ok(())
    }

    fn skip_element_body(
        &mut self,
        tag: OpenTag<'a>,
        depth: usize,
        prefixes: &mut SiPrefixes<'a>,
    ) -> Result<(), DsiError> {
        self.parse_children(tag, depth, prefixes, |p, child_tag, child_depth, pfx| {
            p.skip_element_body(child_tag, child_depth, pfx)
        })
    }

    fn parse_expanded_unc_body(
        &mut self,
        tag: OpenTag<'a>,
        depth: usize,
        prefixes: &mut SiPrefixes<'a>,
        v2_names: bool,
    ) -> Result<DsiExpandedUncertainty, DsiError> {
        let mut uncertainty: Option<f64> = None;
        let mut coverage_factor: Option<f64> = None;
        let mut coverage_probability: Option<f64> = None;
        let mut distribution: Option<DsiDistribution> = None;

        self.parse_children(tag, depth, prefixes, |p, child_tag, child_depth, pfx| {
            match si_local_name(child_tag.raw_name, pfx) {
                Some("uncertainty") if !v2_names => {
                    if uncertainty.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:uncertainty' element".to_owned(),
                        ));
                    }
                    uncertainty = Some(p.parse_leaf_f64(child_tag, pfx)?);
                }
                Some("valueExpandedMU") if v2_names => {
                    if uncertainty.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:valueExpandedMU' element".to_owned(),
                        ));
                    }
                    uncertainty = Some(p.parse_leaf_f64(child_tag, pfx)?);
                }
                Some("coverageFactor") => {
                    if coverage_factor.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:coverageFactor' element".to_owned(),
                        ));
                    }
                    coverage_factor = Some(p.parse_leaf_f64(child_tag, pfx)?);
                }
                Some("coverageProbability") => {
                    if coverage_probability.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:coverageProbability' element".to_owned(),
                        ));
                    }
                    coverage_probability = Some(p.parse_leaf_f64(child_tag, pfx)?);
                }
                Some("distribution") => {
                    if distribution.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:distribution' element".to_owned(),
                        ));
                    }
                    let text = p.read_leaf_text(child_tag, pfx)?;
                    distribution = Some(DsiDistribution::parse(&text));
                }
                _ => p.skip_element_body(child_tag, child_depth, pfx)?,
            }
            Ok(())
        })?;

        let unc_field = if v2_names {
            "si:valueExpandedMU"
        } else {
            "si:uncertainty"
        };

        let uncertainty = uncertainty.ok_or_else(|| {
            DsiError::InvalidXml(format!("missing required element '{unc_field}'"))
        })?;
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

    fn parse_coverage_interval_body(
        &mut self,
        tag: OpenTag<'a>,
        depth: usize,
        prefixes: &mut SiPrefixes<'a>,
        v2_names: bool,
    ) -> Result<DsiCoverageInterval, DsiError> {
        let mut standard_uncertainty: Option<f64> = None;
        let mut interval_min: Option<f64> = None;
        let mut interval_max: Option<f64> = None;
        let mut coverage_probability: Option<f64> = None;
        let mut distribution: Option<DsiDistribution> = None;

        self.parse_children(tag, depth, prefixes, |p, child_tag, child_depth, pfx| {
            match si_local_name(child_tag.raw_name, pfx) {
                Some("standardUnc") if !v2_names => {
                    if standard_uncertainty.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:standardUnc' element".to_owned(),
                        ));
                    }
                    standard_uncertainty = Some(p.parse_leaf_f64(child_tag, pfx)?);
                }
                Some("valueStandardMU") if v2_names => {
                    if standard_uncertainty.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:valueStandardMU' element".to_owned(),
                        ));
                    }
                    standard_uncertainty = Some(p.parse_leaf_f64(child_tag, pfx)?);
                }
                Some("intervalMin") => {
                    if interval_min.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:intervalMin' element".to_owned(),
                        ));
                    }
                    interval_min = Some(p.parse_leaf_f64(child_tag, pfx)?);
                }
                Some("intervalMax") => {
                    if interval_max.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:intervalMax' element".to_owned(),
                        ));
                    }
                    interval_max = Some(p.parse_leaf_f64(child_tag, pfx)?);
                }
                Some("coverageProbability") => {
                    if coverage_probability.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:coverageProbability' element".to_owned(),
                        ));
                    }
                    coverage_probability = Some(p.parse_leaf_f64(child_tag, pfx)?);
                }
                Some("distribution") => {
                    if distribution.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:distribution' element".to_owned(),
                        ));
                    }
                    let text = p.read_leaf_text(child_tag, pfx)?;
                    distribution = Some(DsiDistribution::parse(&text));
                }
                _ => p.skip_element_body(child_tag, child_depth, pfx)?,
            }
            Ok(())
        })?;

        let std_field = if v2_names {
            "si:valueStandardMU"
        } else {
            "si:standardUnc"
        };

        let standard_uncertainty = standard_uncertainty.ok_or_else(|| {
            DsiError::InvalidXml(format!("missing required element '{std_field}'"))
        })?;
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

    fn parse_raw_real_body(
        &mut self,
        tag: OpenTag<'a>,
        depth: usize,
        prefixes: &mut SiPrefixes<'a>,
    ) -> Result<RawDsiReal, DsiError> {
        let mut label: Option<String> = None;
        let mut value: Option<f64> = None;
        let mut unit: Option<String> = None;
        let mut date_time: Option<String> = None;
        let mut expanded_uncertainty: Option<DsiExpandedUncertainty> = None;
        let mut coverage_interval: Option<DsiCoverageInterval> = None;

        self.parse_children(tag, depth, prefixes, |p, child_tag, child_depth, pfx| {
            match si_local_name(child_tag.raw_name, pfx) {
                Some("label") => {
                    if label.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:label' element".to_owned(),
                        ));
                    }
                    label = Some(p.read_leaf_text(child_tag, pfx)?.into_owned());
                }
                Some("value") => {
                    if value.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:value' element".to_owned(),
                        ));
                    }
                    value = Some(p.parse_leaf_f64(child_tag, pfx)?);
                }
                Some("unit") => {
                    if unit.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:unit' element".to_owned(),
                        ));
                    }
                    let text = p.read_leaf_text(child_tag, pfx)?;
                    unit = Some(text.trim().to_owned());
                }
                Some("dateTime") => {
                    if date_time.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:dateTime' element".to_owned(),
                        ));
                    }
                    let text = p.read_leaf_text(child_tag, pfx)?;
                    date_time = Some(text.trim().to_owned());
                }
                Some("expandedUnc") => {
                    if expanded_uncertainty.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:expandedUnc' element".to_owned(),
                        ));
                    }
                    expanded_uncertainty =
                        Some(p.parse_expanded_unc_body(child_tag, child_depth, pfx, false)?);
                }
                Some("coverageInterval") => {
                    if coverage_interval.is_some() {
                        return Err(DsiError::InvalidXml(
                            "duplicate 'si:coverageInterval' element".to_owned(),
                        ));
                    }
                    coverage_interval =
                        Some(p.parse_coverage_interval_body(child_tag, child_depth, pfx, false)?);
                }
                Some("measurementUncertaintyUnivariate") => {
                    p.parse_children(
                        child_tag,
                        child_depth,
                        pfx,
                        |p2, grand_tag, grand_depth, pfx2| {
                            match si_local_name(grand_tag.raw_name, pfx2) {
                                Some("expandedMU") => {
                                    if expanded_uncertainty.is_some() {
                                        return Err(DsiError::InvalidXml(
                                            "duplicate expanded uncertainty element".to_owned(),
                                        ));
                                    }
                                    expanded_uncertainty = Some(p2.parse_expanded_unc_body(
                                        grand_tag,
                                        grand_depth,
                                        pfx2,
                                        true,
                                    )?);
                                }
                                Some("coverageIntervalMU") => {
                                    if coverage_interval.is_some() {
                                        return Err(DsiError::InvalidXml(
                                            "duplicate coverage interval element".to_owned(),
                                        ));
                                    }
                                    coverage_interval = Some(p2.parse_coverage_interval_body(
                                        grand_tag,
                                        grand_depth,
                                        pfx2,
                                        true,
                                    )?);
                                }
                                _ => p2.skip_element_body(grand_tag, grand_depth, pfx2)?,
                            }
                            Ok(())
                        },
                    )?;
                }
                _ => p.skip_element_body(child_tag, child_depth, pfx)?,
            }
            Ok(())
        })?;

        let value = value.ok_or_else(|| {
            DsiError::InvalidXml("missing required element 'si:value'".to_owned())
        })?;
        let unit = unit
            .ok_or_else(|| DsiError::InvalidXml("missing required element 'si:unit'".to_owned()))?;

        Ok(RawDsiReal {
            label,
            value,
            unit,
            date_time,
            expanded_uncertainty,
            coverage_interval,
        })
    }
}

pub(super) fn parse_raw_real_from_xml(xml: &str) -> Result<RawDsiReal, DsiError> {
    let stripped = xml.strip_prefix('\u{feff}').unwrap_or(xml);
    let mut parser = XmlParser::new(stripped);
    let mut prefixes = SiPrefixes::new();

    parser.skip_prolog_misc()?;

    if parser.pos >= parser.bytes.len() {
        return Err(DsiError::InvalidXml("empty XML document".to_owned()));
    }

    let root = parser.parse_open_tag(0, &mut prefixes)?;

    if si_local_name(root.raw_name, &prefixes) != Some("real") {
        return Err(DsiError::InvalidXml(format!(
            "expected root element 'si:real', found '{}'",
            root.raw_name
        )));
    }

    let raw = parser.parse_raw_real_body(root, 0, &mut prefixes)?;
    parser.skip_prolog_misc()?;

    if parser.pos != parser.bytes.len() {
        return Err(DsiError::InvalidXml(
            "unexpected trailing content after root XML element".to_owned(),
        ));
    }

    Ok(raw)
}

pub(super) fn parse_real_list_from_xml<T>(
    xml: &str,
    mut build: impl FnMut(RawDsiReal) -> Result<T, DsiError>,
) -> Result<(Option<String>, Vec<T>), DsiError> {
    let stripped = xml.strip_prefix('\u{feff}').unwrap_or(xml);
    let mut parser = XmlParser::new(stripped);
    let mut prefixes = SiPrefixes::new();

    parser.skip_prolog_misc()?;

    if parser.pos >= parser.bytes.len() {
        return Err(DsiError::InvalidXml("empty XML document".to_owned()));
    }

    let root = parser.parse_open_tag(0, &mut prefixes)?;

    if si_local_name(root.raw_name, &prefixes) != Some("realList") {
        return Err(DsiError::InvalidXml(format!(
            "expected root element 'si:realList', found '{}'",
            root.raw_name
        )));
    }

    let mut label: Option<String> = None;
    let mut items = Vec::new();

    parser.parse_children(root, 0, &mut prefixes, |p, child_tag, child_depth, pfx| {
        match si_local_name(child_tag.raw_name, pfx) {
            Some("label") => {
                if label.is_some() {
                    return Err(DsiError::InvalidXml(
                        "duplicate 'si:label' element in 'si:realList'".to_owned(),
                    ));
                }
                label = Some(p.read_leaf_text(child_tag, pfx)?.into_owned());
            }
            Some("real") => {
                let raw = p.parse_raw_real_body(child_tag, child_depth, pfx)?;
                items.push(build(raw)?);
            }
            _ => p.skip_element_body(child_tag, child_depth, pfx)?,
        }
        Ok(())
    })?;

    parser.skip_prolog_misc()?;

    if parser.pos != parser.bytes.len() {
        return Err(DsiError::InvalidXml(
            "unexpected trailing content after root XML element".to_owned(),
        ));
    }

    Ok((label, items))
}
