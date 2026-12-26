#![forbid(unsafe_code)]
#![cfg(feature = "alloc")]

//! Deterministic adversarial fuzz-corpus regression suite covering the same zero-panic
//! and round-trip invariants as the standalone `cargo-fuzz` targets under normal `cargo test`.

use core::f64::consts::PI;

use thaum::axis::{
    AxisFormatError, AxisFormatterOptions, AxisScaleFormatter, AxisUnitStyle, DbScaleKind,
    DimensionGroupKey, FormattedAxis, PhaseAxisMode, PhaseUnit, TickPlacementMode,
    aligned_spine_chars, split_wrapped_phase_segments, unwrap_phase_deg, unwrap_phase_rad,
};
use thaum::f64::{Capacitance, Length, Resistance, Voltage};
use thaum::parsing::spice::{parse_spice, parse_spice_leading_quantity};
use thaum::ucum::{
    format_ucum_quantity, format_ucum_temperature, parse_ucum_quantity, parse_ucum_temperature,
    parse_ucum_unit,
};
use thaum::{Coordinate, DynQuantity, SpiceCaseMode, SpiceDialect};

/// Deterministic SplitMix64 PRNG for reproducible adversarial corpus generation.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);

        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);

        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        if upper == 0 {
            return 0;
        }

        (self.next_u64() as usize) % upper
    }

    fn next_unit_f64(&mut self) -> f64 {
        let mantissa = self.next_u64() >> 11;

        (mantissa as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn random_string(&mut self, alphabet: &[&str], max_tokens: usize) -> String {
        let len = self.next_usize(max_tokens + 1);
        let mut out = String::new();

        for _ in 0..len {
            let idx = self.next_usize(alphabet.len());
            out.push_str(alphabet[idx]);
        }

        out
    }
}

/// Shared adversarial edge-case strings exercising empty/whitespace, extreme exponents,
/// non-finite tokens, deep nesting, backslash escapes, multi-byte UTF-8, and integer bounds.
fn common_adversarial_seeds() -> Vec<String> {
    let deep_braces = format!("{}{}", "{".repeat(96), "}".repeat(96));
    let deep_parens = format!("{}m{}", "(".repeat(64), ")".repeat(64));
    let deep_brackets = format!("{}{}", "[".repeat(64), "]".repeat(64));
    let deep_backslashes = "\\".repeat(96);
    let long_digits = "9".repeat(256);

    vec![
        String::new(),
        " ".to_owned(),
        "\t\r\n  ".to_owned(),
        "\u{feff}".to_owned(),
        "0".to_owned(),
        "-0".to_owned(),
        "-0.0".to_owned(),
        "+0.0".to_owned(),
        "NaN".to_owned(),
        "-NaN".to_owned(),
        "inf".to_owned(),
        "-inf".to_owned(),
        "Infinity".to_owned(),
        "-Infinity".to_owned(),
        "1e99999".to_owned(),
        "-1e99999".to_owned(),
        "1e-99999".to_owned(),
        "1e308".to_owned(),
        "1.7976931348623157e308".to_owned(),
        "5e-324".to_owned(),
        "2.2250738585072014e-308".to_owned(),
        format!("{}", i64::MIN),
        format!("{}", i64::MAX),
        format!("{}", -(1_i64 << 52)),
        format!("{}", 1_i64 << 52),
        format!("{}", -(1_i64 << 53)),
        format!("{}", 1_i64 << 53),
        format!("{}", i16::MIN),
        format!("{}", i16::MAX),
        format!("{}", u64::MAX),
        deep_braces,
        deep_parens,
        deep_brackets,
        deep_backslashes,
        long_digits,
        "µΩ°Å".to_owned(),
        "−12.5 µV".to_owned(),
        "24.0 MΩ".to_owned(),
        "100 Ω".to_owned(),
        "25 °C".to_owned(),
        "25 ℃".to_owned(),
        "⚡10kΩ🔥".to_owned(),
        "1.5 🚀/s".to_owned(),
        "1e+e-1".to_owned(),
        ".".to_owned(),
        "+.".to_owned(),
        "-.".to_owned(),
        "''".to_owned(),
        "\"\"".to_owned(),
        "'10k'".to_owned(),
        "\"4.7pF\"".to_owned(),
        "\\volt\\tothe{99999}".to_owned(),
        "\\metre\\per\\per\\second".to_owned(),
        "\\kilo\\kilogram".to_owned(),
        "\\milli\\micro\\volt".to_owned(),
        "{{{nested}}}".to_owned(),
        "{{{unclosed".to_owned(),
        "}}}".to_owned(),
        "{}".to_owned(),
        "[]".to_owned(),
        "()".to_owned(),
        "/".to_owned(),
        ".".to_owned(),
        "///".to_owned(),
    ]
}

#[test]
fn spice_dialect_fuzz_corpus_zero_panics_and_roundtrip() {
    let strict = SpiceDialect::new(SpiceCaseMode::StrictSpice);
    let hybrid = SpiceDialect::new(SpiceCaseMode::SiRoundTrip);

    let mut corpus = common_adversarial_seeds();

    let spice_seeds = [
        "10k",
        "10kohm",
        "10 kΩ",
        "1meg",
        "1megohm",
        "1M",
        "1Mohm",
        "1MΩ",
        "15.50 MHz",
        "500MV",
        "10MA",
        "10MS",
        "10MHZ",
        "4.7pF",
        "100fF",
        "2.2aF",
        "1.8V",
        "3.3 V",
        "250mV",
        "10uA",
        "10µA",
        "10μA",
        "10mil",
        "0ohm",
        "-0V",
        "1e-18V",
        "1e-15F",
        "1e12ohm",
        "1e20ohm",
        "1e-300V",
        "5e-324V",
        "1.7976931348623157e308V",
        "dc 2.5 ac 1",
        "dc 10 mV ac 1",
        "ac 100uV phase 45",
        "dc",
        "ac",
        "dc   ",
        "25 degC",
        "-40°C",
        "125℃",
        "10s",
        "10S",
        "10sec",
        "100a",
        "100A",
        "100aV",
        "100aohm",
        "1e99999k",
        "1e-99999m",
        "1e308t",
        "1e-320f",
    ];

    corpus.extend(spice_seeds.into_iter().map(str::to_owned));

    let tokens = [
        "", " ", "\t", "+", "-", "−", ".", "0", "1", "2", "5", "9", "e", "E", "k", "K", "m", "M",
        "meg", "MEG", "u", "µ", "μ", "n", "p", "f", "a", "g", "t", "mil", "V", "v", "A", "F",
        "ohm", "Ω", "Ω", "Hz", "H", "W", "s", "S", "sec", "degC", "°C", "℃", "dc ", "ac ", "'",
        "\"", "{", "}", "\\", "⚡",
    ];

    let mut rng = SplitMix64::new(0x5A1C_E001_2026_0001);

    for _ in 0..1_200 {
        corpus.push(rng.random_string(&tokens, 10));
    }

    for input in &corpus {
        if let Ok(r) = parse_spice::<Resistance>(input) {
            assert!(r.into_si().is_finite());

            let formatted = hybrid.format_quantity(r);
            let rt_hybrid: Resistance = hybrid
                .parse_quantity(&formatted)
                .expect("formatted resistance must round-trip in hybrid dialect");
            let rt_strict: Resistance = strict
                .parse_quantity(&formatted)
                .expect("formatted resistance must round-trip in strict dialect");

            assert_eq!(rt_hybrid.into_si(), r.into_si());
            assert_eq!(rt_strict.into_si(), r.into_si());
        }

        if let Ok(c) = parse_spice::<Capacitance>(input) {
            assert!(c.into_si().is_finite());

            let formatted = hybrid.format_quantity(c);
            let rt_hybrid: Capacitance = hybrid
                .parse_quantity(&formatted)
                .expect("formatted capacitance must round-trip in hybrid dialect");
            let rt_strict: Capacitance = strict
                .parse_quantity(&formatted)
                .expect("formatted capacitance must round-trip in strict dialect");

            assert_eq!(rt_hybrid.into_si(), c.into_si());
            assert_eq!(rt_strict.into_si(), c.into_si());
        }

        for dialect in [strict, hybrid] {
            if let Ok(v) = dialect.parse_quantity::<Voltage>(input) {
                assert!(v.into_si().is_finite());

                let formatted = dialect.format_quantity(v);
                let rt_strict: Voltage = strict
                    .parse_quantity(&formatted)
                    .expect("formatted voltage must round-trip in strict dialect");
                let rt_hybrid: Voltage = hybrid
                    .parse_quantity(&formatted)
                    .expect("formatted voltage must round-trip in hybrid dialect");

                assert_eq!(rt_strict.into_si(), v.into_si());
                assert_eq!(rt_hybrid.into_si(), v.into_si());

                let scalar_str = dialect.format_scalar(v.into_si());
                let rt_scalar = strict
                    .parse_scalar(&scalar_str)
                    .expect("formatted scalar must round-trip");

                assert_eq!(rt_scalar, v.into_si());
            }

            if let Ok(dq) = DynQuantity::parse_spice_with(dialect, input) {
                assert!(dq.is_finite());

                let _ = dq.to_wire_string();
                let _ = dq.to_ucum_string();
            }
        }

        let _ = parse_spice_leading_quantity::<Voltage>(input);
    }
}

#[test]
fn ucum_parser_fuzz_corpus_zero_panics_and_roundtrip() {
    let mut corpus = common_adversarial_seeds();

    let ucum_seeds = [
        "m",
        "mm",
        "um",
        "nm",
        "km",
        "V",
        "mV",
        "uV",
        "kOhm",
        "MHz",
        "kg.m/s2",
        "m/s2",
        "J/(kg.K)",
        "10*3",
        "10^-6",
        "(10*3)2",
        "(m.s)-1",
        "/s",
        "1/s",
        "{count}/s",
        "Ohm/{square}",
        "100 m",
        "-0.0 V",
        "3.3 V",
        "250 mV",
        "1e-18 V",
        "1e15 m",
        "1e308 m",
        "5e-324 m",
        "25 Cel",
        "68 [degF]",
        "300 K",
        "-273.15 Cel",
        "1 [in_i]",
        "1 KiBy",
        "1 m-32768",
        "1 s.m-32768",
        "1 m32767",
        "1 m32768",
        "1 m99999999999",
        "100 {{{bad}}}",
        "100 [unclosed",
        "100 (m.s",
        "100 m.s)",
        "100 Cel/m",
        "100 Cel2",
        "100 k[in_i]",
        "100 daHz",
        "100 qV",
        "100 QV",
        "1e99999 m",
        "1e-99999 m",
    ];

    corpus.extend(ucum_seeds.into_iter().map(str::to_owned));

    let tokens = [
        "", " ", "0", "1", "2", "3", "9", "-", "+", ".", "/", "*", "^", "(", ")", "{", "}", "[",
        "]", "10*", "10^", "m", "s", "kg", "g", "V", "A", "Ohm", "Hz", "F", "K", "Cel", "[degF]",
        "[in_i]", "k", "m", "u", "n", "p", "M", "G", "da", "Ki", "By", "{ann}", "e308", "e-324",
        "µ", "Ω", "°", "Å",
    ];

    let mut rng = SplitMix64::new(0x0C00_F00D_2026_0002);

    for _ in 0..1_200 {
        corpus.push(rng.random_string(&tokens, 10));
    }

    for input in &corpus {
        if let Ok(unit) = parse_ucum_unit(input) {
            assert!(unit.scale().is_finite() && unit.scale() > 0.0);

            let _ = parse_ucum_unit(unit.canonical_code());
        }

        if let Ok(len) = parse_ucum_quantity::<Length>(input) {
            assert!(len.into_si().is_finite());

            let formatted = format_ucum_quantity(len).expect("finite length must format as UCUM");
            let rt: Length = parse_ucum_quantity(&formatted)
                .expect("formatted UCUM length must round-trip cleanly");

            assert_eq!(rt.into_si(), len.into_si());
        }

        if let Ok(v) = parse_ucum_quantity::<Voltage>(input) {
            assert!(v.into_si().is_finite());

            let formatted = format_ucum_quantity(v).expect("finite voltage must format as UCUM");
            let rt: Voltage = parse_ucum_quantity(&formatted)
                .expect("formatted UCUM voltage must round-trip cleanly");

            assert_eq!(rt.into_si(), v.into_si());
        }

        if let Ok(temp) = parse_ucum_temperature::<f64>(input) {
            assert!(temp.as_kelvin().is_finite());

            let _ = format_ucum_temperature(temp, false);
            let _ = format_ucum_temperature(temp, true);
        }

        if let Ok(dq) = DynQuantity::parse_ucum(input) {
            assert!(dq.is_finite());

            let formatted = dq
                .to_ucum_string()
                .expect("finite DynQuantity must format as UCUM");

            if !dq.dimension().to_exponents().contains(&i16::MIN) {
                let rt = DynQuantity::parse_ucum(&formatted)
                    .expect("formatted UCUM DynQuantity must round-trip cleanly");

                assert_eq!(rt.dimension(), dq.dimension());
                assert_eq!(rt.si(), dq.si());
            } else {
                let _ = DynQuantity::parse_ucum(&formatted);
            }
        }
    }
}

#[cfg(feature = "d-si")]
#[test]
fn dsi_xml_and_json_fuzz_corpus_zero_panics_and_roundtrip() {
    use thaum::dsi::{DsiReal, DsiRealDyn, DsiRealList, dsi_unit_to_ucum, parse_dsi_unit};

    let deep_xml = format!(
        "{}<si:value>1</si:value>{}",
        "<si:real>".repeat(80),
        "</si:real>".repeat(80)
    );
    let deep_json = format!("{}1{}", "{\"a\":".repeat(128), "}".repeat(128));

    let mut corpus = common_adversarial_seeds();

    let dsi_seeds = [
        deep_xml,
        deep_json,
        r"\volt".to_owned(),
        r"\milli\volt".to_owned(),
        r"\kilo\ohm".to_owned(),
        r"\metre\second\tothe{-1}".to_owned(),
        r"\metre\per\second".to_owned(),
        r"\square\metre".to_owned(),
        r"\cubic\centi\metre".to_owned(),
        r"\raiseto{2}\metre".to_owned(),
        r"\degreeCelsius".to_owned(),
        r"\one".to_owned(),
        r"\volt\tothe{".to_owned(),
        r"\volt\tothe{}".to_owned(),
        r"\volt\tothe{abc}".to_owned(),
        r"\volt\tothe{99999}".to_owned(),
        r"\".to_owned(),
        r"\\".to_owned(),
        "<si:real xmlns:si=\"https://ptb.de/si\"><si:value>3.3</si:value><si:unit>\\volt</si:unit></si:real>".to_owned(),
        "<si:real xmlns:si=\"https://ptb.de/si\"><si:label>Vdd &amp; &lt;rail&gt;</si:label><si:value>-0.0</si:value><si:unit>\\milli\\volt</si:unit><si:expandedUnc><si:uncertainty>0.05</si:uncertainty><si:coverageFactor>2</si:coverageFactor><si:coverageProbability>0.95</si:coverageProbability><si:distribution>normal</si:distribution></si:expandedUnc></si:real>".to_owned(),
        "<si:real xmlns:si=\"https://ptb.de/si\"><si:value>25.0</si:value><si:unit>\\degreeCelsius</si:unit></si:real>".to_owned(),
        "<si:real xmlns:si=\"https://ptb.de/si\"><si:value>1e99999</si:value><si:unit>\\volt</si:unit></si:real>".to_owned(),
        "<si:real xmlns:si=\"https://ptb.de/si\"><si:value>NaN</si:value><si:unit>\\volt</si:unit></si:real>".to_owned(),
        "<si:real><!-- bad -- comment --><si:value>1</si:value><si:unit>V</si:unit></si:real>".to_owned(),
        "<si:real><![CDATA[unterminated".to_owned(),
        "<si:real><si:label>&#x0;</si:label><si:value>1</si:value><si:unit>V</si:unit></si:real>".to_owned(),
        "<si:real><si:label>&#999999999;</si:label><si:value>1</si:value><si:unit>V</si:unit></si:real>".to_owned(),
        "<si:real><si:label>&unknown;</si:label><si:value>1</si:value><si:unit>V</si:unit></si:real>".to_owned(),
        "<si:real><si:value>1</si:value><si:unit>V</si:mismatch></si:real>".to_owned(),
        "{\"si:real\":{\"si:value\":3.3,\"si:unit\":\"\\\\volt\"}}".to_owned(),
        "{\"si:value\":125.0,\"si:unit\":\"mV\",\"si:coverageInterval\":{\"si:standardUnc\":0.5,\"si:intervalMin\":124.0,\"si:intervalMax\":126.0,\"si:coverageProbability\":0.95}}".to_owned(),
        "{\"si:value\":1.7976931348623157e308,\"si:unit\":\"nV\"}".to_owned(),
        "{\"si:value\":5e-324,\"si:unit\":\"V\"}".to_owned(),
        "{\"si:realList\":{\"si:label\":\"sweep\",\"si:real\":[{\"si:value\":1.0,\"si:unit\":\"V\"},{\"si:value\":2.5,\"si:unit\":\"V\"}]}}".to_owned(),
        "{\"si:value\":null,\"si:unit\":123}".to_owned(),
        "[[[[[[[".to_owned(),
        "{{{{{{{".to_owned(),
    ];

    corpus.extend(dsi_seeds);

    let tokens = [
        "",
        " ",
        "<",
        ">",
        "</",
        "/>",
        "<?",
        "?>",
        "<!--",
        "-->",
        "<![CDATA[",
        "]]>",
        "&amp;",
        "&lt;",
        "&#x41;",
        "&#0;",
        "si:real",
        "si:value",
        "si:unit",
        "si:label",
        "si:realList",
        "xmlns:si=\"https://ptb.de/si\"",
        "{",
        "}",
        "[",
        "]",
        ":",
        ",",
        "\"",
        "\\",
        "\\volt",
        "\\milli",
        "\\tothe{-1}",
        "\\per",
        "V",
        "mV",
        "Cel",
        "0",
        "-0",
        "1.5",
        "1e99999",
        "NaN",
        "null",
        "true",
        "µ",
        "Ω",
        "⚡",
    ];

    let mut rng = SplitMix64::new(0xD510_F022_2026_0003);

    for _ in 0..1_000 {
        corpus.push(rng.random_string(&tokens, 12));
    }

    for input in &corpus {
        if let Ok(ucum) = dsi_unit_to_ucum(input) {
            let parsed = parse_ucum_unit(&ucum).expect("translated D-SI unit must be valid UCUM");

            assert!(parsed.scale().is_finite() && parsed.scale() > 0.0);
        }

        let _ = parse_dsi_unit(input);

        if let Ok(rec) = DsiReal::<Voltage>::from_dsi_xml(input) {
            assert!(rec.value().into_si().is_finite());

            if let Ok(xml) = rec.to_dsi_xml() {
                let rt = DsiReal::<Voltage>::from_dsi_xml(&xml)
                    .expect("re-serialized DsiReal XML must re-parse cleanly");

                assert_eq!(rt.value().into_si(), rec.value().into_si());
            }

            if let Ok(json) = rec.to_dsi_json() {
                let rt = DsiReal::<Voltage>::from_dsi_json(&json)
                    .expect("re-serialized DsiReal JSON must re-parse cleanly");

                assert_eq!(rt.value().into_si(), rec.value().into_si());
            }
        }

        if let Ok(rec) = DsiReal::<Voltage>::from_dsi_json(input) {
            assert!(rec.value().into_si().is_finite());

            if let Ok(xml) = rec.to_dsi_xml() {
                let rt = DsiReal::<Voltage>::from_dsi_xml(&xml)
                    .expect("re-serialized DsiReal XML must re-parse cleanly");

                assert_eq!(rt.value().into_si(), rec.value().into_si());
            }

            if let Ok(json) = rec.to_dsi_json() {
                let rt = DsiReal::<Voltage>::from_dsi_json(&json)
                    .expect("re-serialized DsiReal JSON must re-parse cleanly");

                assert_eq!(rt.value().into_si(), rec.value().into_si());
            }
        }

        if let Ok(rec) = DsiRealDyn::from_dsi_xml(input) {
            assert!(rec.value().is_finite());

            if let Ok(xml) = rec.to_dsi_xml() {
                let _ = DsiRealDyn::from_dsi_xml(&xml);
            }

            if let Ok(json) = rec.to_dsi_json() {
                let _ = DsiRealDyn::from_dsi_json(&json);
            }
        }

        if let Ok(rec) = DsiRealDyn::from_dsi_json(input) {
            assert!(rec.value().is_finite());

            if let Ok(xml) = rec.to_dsi_xml() {
                let _ = DsiRealDyn::from_dsi_xml(&xml);
            }

            if let Ok(json) = rec.to_dsi_json() {
                let _ = DsiRealDyn::from_dsi_json(&json);
            }
        }

        if let Ok(list) = DsiRealList::<Voltage>::from_dsi_xml(input) {
            let _ = list.to_dsi_xml();
            let _ = list.to_dsi_json();
        }

        if let Ok(list) = DsiRealList::<Voltage>::from_dsi_json(input) {
            let _ = list.to_dsi_xml();
            let _ = list.to_dsi_json();
        }
    }
}

fn is_negative_zero_label(label: &str) -> bool {
    let trimmed = label.trim();
    let Some(after_minus) = trimmed.strip_prefix('-') else {
        return false;
    };

    let num_part = after_minus
        .split(|c: char| c.is_whitespace() || matches!(c, '°' | '%' | 'e' | 'E'))
        .next()
        .unwrap_or("");

    !num_part.is_empty() && num_part.bytes().all(|b| b == b'0' || b == b'.')
}

fn verify_formatted_axis(axis: &FormattedAxis, min: f64, max: f64) {
    let computed_max_chars = axis
        .major_ticks()
        .map(|tick| tick.label.chars().count())
        .max()
        .unwrap_or(0);

    assert_eq!(axis.max_label_chars, computed_max_chars);

    for tick in &axis.ticks {
        assert!(tick.value_si.is_finite());
        assert!(tick.display_value.is_finite());

        if tick.is_major {
            assert!(!tick.label.is_empty());
            assert!(
                !is_negative_zero_label(&tick.label),
                "unexpected negative-zero major tick label '{}' on [{min}, {max}]",
                tick.label
            );
        } else {
            assert!(tick.label.is_empty());
        }
    }

    for pair in axis.ticks.windows(2) {
        assert!(
            pair[0].value_si <= pair[1].value_si,
            "ticks out of order: {} > {}",
            pair[0].value_si,
            pair[1].value_si
        );
    }

    for probe in [
        min,
        max,
        f64::midpoint(min, max),
        0.0,
        -0.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let readout = axis.format_cursor_value(probe);

        assert!(!readout.is_empty());
    }
}

#[test]
fn axis_formatter_fuzz_corpus_zero_panics() {
    let default_fmt = AxisScaleFormatter::default();

    // Error-path boundary verification (NaN, infinity, inverted/empty, non-positive log, target < 2).
    assert_eq!(
        default_fmt.format_linear_si("V", "V", true, f64::NAN, 1.0),
        Err(AxisFormatError::NonFiniteBounds)
    );
    assert_eq!(
        default_fmt.format_linear_si("V", "V", true, f64::NEG_INFINITY, f64::INFINITY),
        Err(AxisFormatError::NonFiniteBounds)
    );
    assert_eq!(
        default_fmt.format_linear_si("V", "V", true, 5.0, 5.0),
        Err(AxisFormatError::InvalidDomain)
    );
    assert_eq!(
        default_fmt.format_linear_si("V", "V", true, 5.0, -5.0),
        Err(AxisFormatError::InvalidDomain)
    );
    assert_eq!(
        default_fmt.format_log10("Freq", "Hz", true, 0.0, 1e6),
        Err(AxisFormatError::InvalidDomain)
    );
    assert_eq!(
        default_fmt.format_log10("Freq", "Hz", true, -10.0, 1e6),
        Err(AxisFormatError::InvalidDomain)
    );
    assert_eq!(
        AxisScaleFormatter::new(AxisFormatterOptions::new().with_target_major_ticks(1))
            .format_linear_si("V", "V", true, 0.0, 1.0),
        Err(AxisFormatError::InvalidTargetTicks)
    );

    let placements = [
        TickPlacementMode::SharedHeader,
        TickPlacementMode::InlineUnit,
    ];
    let styles = [AxisUnitStyle::Unicode, AxisUnitStyle::Ascii];
    let db_kinds = [
        DbScaleKind::Db20,
        DbScaleKind::Db10,
        DbScaleKind::Dbm,
        DbScaleKind::DbcPerHz,
        DbScaleKind::Dbv,
        DbScaleKind::Dbuv,
    ];
    let phase_units = [PhaseUnit::Degrees, PhaseUnit::Radians];
    let phase_modes = [PhaseAxisMode::Unwrapped, PhaseAxisMode::Wrapped180];
    let units = [
        ("V", true),
        ("s", true),
        ("ohm", true),
        ("m/s", false),
        ("", false),
    ];

    let boundary_linear_ranges = [
        (-1e-30, 1e-30),
        (0.0, 1e-18),
        (-1e-15, 1e-15),
        (-0.0, 1e-6),
        (-1e-6, 0.0),
        (-1.0, 1.0),
        (1.0, 1.0 + 1e-9),
        (0.0, 1e12),
        (-1e30, 1e30),
        (-1e100, 1e100),
        (1e-100, 2e-100),
        ((-(1_i64 << 52)) as f64, (1_i64 << 52) as f64),
        ((-(1_i64 << 53)) as f64, (1_i64 << 53) as f64),
        ((i64::MIN / 1_000_000) as f64, (i64::MAX / 1_000_000) as f64),
    ];

    let mut spine_sample = Vec::new();

    for &(min, max) in &boundary_linear_ranges {
        let axis = default_fmt
            .format_linear_si("Signal", "V", true, min, max)
            .expect("valid boundary linear domain must format");

        verify_formatted_axis(&axis, min, max);
        spine_sample.push(axis);
    }

    assert!(aligned_spine_chars(&spine_sample) > 0);

    let mut rng = SplitMix64::new(0xA715_F022_2026_0004);

    for i in 0..160 {
        let target = 2 + rng.next_usize(11);
        let placement = placements[rng.next_usize(placements.len())];
        let style = styles[rng.next_usize(styles.len())];
        let include_minor = (rng.next_u64() & 1) == 0;
        let tabular = (rng.next_u64() & 1) == 0;
        let max_decimals = match rng.next_usize(4) {
            0 => None,
            1 => Some(0),
            2 => Some(2),
            _ => Some(6),
        };

        let opts = AxisFormatterOptions::new()
            .with_target_major_ticks(target)
            .with_minor_ticks(include_minor)
            .with_placement(placement)
            .with_unit_style(style)
            .with_tabular_align(tabular)
            .with_max_decimals(max_decimals);
        let fmt = AxisScaleFormatter::new(opts);

        // 1. Linear SI scale across 400 orders of magnitude.
        let exp = (rng.next_usize(361) as i32) - 180;
        let base_mag = 10.0_f64.powi(exp);
        let a = (rng.next_unit_f64() * 20.0 - 10.0) * base_mag;
        let delta = (0.01 + rng.next_unit_f64() * 50.0) * base_mag;
        let (lin_min, lin_max) = (a, a + delta);
        let (unit, prefixable) = units[i % units.len()];

        let lin_axis = fmt
            .format_linear_si("Linear", unit, prefixable, lin_min, lin_max)
            .expect("finite linear range must format");

        verify_formatted_axis(&lin_axis, lin_min, lin_max);

        // 2. Log10 scale across multi-decade, sub-decade, and ultra-narrow spans.
        let log_exp_lo = (rng.next_usize(321) as i32) - 160;
        let log_span_decades = match i % 4 {
            0 => 0.02 + rng.next_unit_f64() * 0.15,
            1 => 0.2 + rng.next_unit_f64() * 0.7,
            2 => 1.0 + rng.next_unit_f64() * 8.0,
            _ => 8.0 + rng.next_unit_f64() * 30.0,
        };
        let log_min = 10.0_f64.powf(f64::from(log_exp_lo) + rng.next_unit_f64());
        let log_max = log_min * 10.0_f64.powf(log_span_decades);

        if log_min.is_finite() && log_max.is_finite() && log_min > 0.0 && log_min < log_max {
            let log_axis = fmt
                .format_log10("Freq", unit, prefixable, log_min, log_max)
                .expect("positive log10 range must format");

            verify_formatted_axis(&log_axis, log_min, log_max);
        }

        // 3. Decibel scale across all six engineering conventions.
        let db_kind = db_kinds[i % db_kinds.len()];
        let db_min = rng.next_unit_f64() * 400.0 - 300.0;
        let db_span = match i % 3 {
            0 => 0.05 + rng.next_unit_f64() * 2.0,
            1 => 5.0 + rng.next_unit_f64() * 180.0,
            _ => 200.0 + rng.next_unit_f64() * 1_000.0,
        };
        let db_max = db_min + db_span;

        let db_axis = fmt
            .format_decibel("Gain", db_kind, db_min, db_max)
            .expect("finite dB range must format");

        verify_formatted_axis(&db_axis, db_min, db_max);

        // 4. Phase scale in degrees and radians, unwrapped and ±180° / ±π wrapped.
        let p_unit = phase_units[i % phase_units.len()];
        let p_mode = phase_modes[(i / 2) % phase_modes.len()];
        let p_scale = match (p_unit, i % 3) {
            (PhaseUnit::Degrees, 0) => 10.0,
            (PhaseUnit::Degrees, 1) => 360.0,
            (PhaseUnit::Degrees, _) => 10_000.0,
            (PhaseUnit::Radians, 0) => 0.5,
            (PhaseUnit::Radians, 1) => 2.0 * PI,
            (PhaseUnit::Radians, _) => 40.0 * PI,
        };
        let p_min = (rng.next_unit_f64() * 2.0 - 1.0) * p_scale;
        let p_max = p_min + (0.05 + rng.next_unit_f64()) * p_scale;

        let phase_axis = fmt
            .format_phase("Phase", p_unit, p_mode, p_min, p_max)
            .expect("finite phase range must format");

        verify_formatted_axis(&phase_axis, p_min, p_max);
    }

    // Wrapped phase branch-cut splitting and unwrapping fuzz invariants.
    for trial in 0..100 {
        let len = rng.next_usize(48);
        let period = if (trial & 1) == 0 { 360.0 } else { 2.0 * PI };
        let half = 0.5 * period;

        let mut samples = Vec::with_capacity(len);

        for _ in 0..len {
            let pick = rng.next_usize(20);
            let val = match pick {
                0 => f64::NAN,
                1 => f64::INFINITY,
                2 => f64::NEG_INFINITY,
                _ => (rng.next_unit_f64() * 2.0 - 1.0) * half,
            };
            samples.push(val);
        }

        let segments = split_wrapped_phase_segments(&samples, period);

        for seg in &segments {
            assert!(seg.start < seg.end && seg.end <= samples.len());

            for &v in &samples[seg.clone()] {
                assert!(v.is_finite());
            }

            for pair in samples[seg.clone()].windows(2) {
                assert!((pair[1] - pair[0]).abs() <= half);
            }
        }

        let unwrapped = if (trial & 1) == 0 {
            unwrap_phase_deg(&samples)
        } else {
            unwrap_phase_rad(&samples)
        };

        assert_eq!(unwrapped.len(), samples.len());
    }

    // DimensionGroupKey::from_unit_label adversarial string fuzzing.
    let mut label_corpus = common_adversarial_seeds();
    let label_tokens = [
        "dB", "dBm", "dBc/Hz", "dBV", "dBµV", "dBuV", "V", "mV", "A", "nV/√Hz", "pA/rtHz",
        "V^2/Hz", "A^2/Hz", "N·m", "N*m", "J", "Hz", "Bq", "Gy", "Sv", "°", "deg", "rad", "/", " ",
        "µ", "Ω", "{", "}", "[", "]", "(", ")", "⚡",
    ];

    for _ in 0..400 {
        label_corpus.push(rng.random_string(&label_tokens, 6));
    }

    for label in &label_corpus {
        let _ = DimensionGroupKey::from_unit_label(label);
    }
}
