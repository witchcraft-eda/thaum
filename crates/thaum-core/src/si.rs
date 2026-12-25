use crate::dimension::Dimension;

#[cfg_attr(not(feature = "alloc"), allow(dead_code))]
struct Definition {
    kind: core::any::TypeId,
    names: &'static [&'static str],
    symbols: &'static [&'static str],
    dimension: Dimension,
    scale: f64,
    exact_pow10: Option<i16>,
    prefixable: bool,
    offset: Option<f64>,
    #[cfg(feature = "exact")]
    exact: crate::exact::Scale,
    #[cfg(feature = "exact")]
    exact_offset: Option<crate::exact::Scale>,
}

include!(concat!(env!("OUT_DIR"), "/si_runtime.rs"));

impl SiPrefix {
    /// Convert a reading in this prefix to its unprefixed SI scale.
    pub fn to_base(self, value: f64) -> f64 {
        crate::unit::scale_from_prefix_exact(value, self.exponent())
    }

    /// Convert a reading in the base unit to this prefix.
    pub fn from_base(self, value: f64) -> f64 {
        crate::unit::scale_to_prefix_exact(value, self.exponent())
    }

    /// Canonical ASCII symbol (`"u"` for micro; identical to `symbol()` for all other prefixes).
    pub const fn ascii_symbol(self) -> &'static str {
        match self {
            Self::Micro => "u",
            _ => self.symbol(),
        }
    }

    /// Parse a single SI prefix symbol (accepting ASCII `"u"` and Unicode `"µ"` / `"μ"` for micro).
    pub fn from_symbol(symbol: &str) -> Option<Self> {
        match symbol {
            "u" | "µ" | "μ" => Some(Self::Micro),
            other => Self::ALL.into_iter().find(|p| p.symbol() == other),
        }
    }

    // Input spelling policy is shared with custom catalogs. Rust identifiers
    // continue to come from the catalog's separate ASCII symbol column.
    #[cfg(feature = "alloc")]
    pub(crate) fn input_symbols(self) -> impl Iterator<Item = &'static str> {
        let aliases: &[&str] = if self == Self::Micro {
            &["μ", "u"]
        } else {
            &[]
        };
        core::iter::once(self.symbol()).chain(aliases.iter().copied())
    }

    #[cfg(feature = "alloc")]
    pub(crate) fn input_names(self) -> impl Iterator<Item = &'static str> {
        core::iter::once(self.name()).chain((self == Self::Deca).then_some("deka"))
    }
}

#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "alloc"), allow(dead_code))]
pub(crate) struct ResolvedUnit {
    pub kind: core::any::TypeId,
    pub scale: f64,
    pub inv_scale: Option<f64>,
    pub dimension: Dimension,
    pub offset: Option<f64>,
    #[cfg(feature = "exact")]
    pub exact: Option<crate::exact::Scale>,
    #[cfg(feature = "exact")]
    pub exact_offset: Option<crate::exact::Scale>,
}

// Const-compatible lookup for define_unit!. Use the same generated vocabulary
// as runtime parsing, including aliases, plurals and prefixable symbols.
const fn starts_with(text: &[u8], start: usize, token: &[u8]) -> bool {
    if text.len() - start < token.len() {
        return false;
    }
    let mut i = 0;
    while i < token.len() {
        if text[start + i] != token[i] {
            return false;
        }
        i += 1;
    }
    true
}

pub(crate) const fn valid_symbol(symbol: &str) -> bool {
    let bytes = symbol.as_bytes();
    if bytes.is_empty()
        || !bytes[0].is_ascii_alphabetic()
        || starts_with(bytes, 0, b"delta_")
        || matches!(bytes[bytes.len() - 1], b'2' | b'3')
    {
        return false;
    }

    let mut i = 1;
    while i < bytes.len() {
        if !bytes[i].is_ascii_alphanumeric() && bytes[i] != b'_' {
            return false;
        }
        i += 1;
    }
    true
}

const fn has_base(text: &[u8], start: usize, symbols: bool) -> bool {
    let mut i = 0;
    while i < DEFINITIONS.len() {
        let def = &DEFINITIONS[i];
        i += 1;
        if start != 0 && !def.prefixable {
            continue;
        }
        let options = if symbols { def.symbols } else { def.names };
        let mut j = 0;
        while j < options.len() {
            let option = options[j].as_bytes();
            j += 1;
            let end = start + option.len();
            if (end == text.len() || (!symbols && end + 1 == text.len() && text[end] == b's'))
                && starts_with(text, start, option)
            {
                return true;
            }
        }
    }
    false
}

pub(crate) const fn reserved_symbol(symbol: &str) -> bool {
    let text = symbol.as_bytes();
    if matches!(text, b"bara" | b"barg" | b"psia" | b"psig")
        || has_base(text, 0, true)
        || has_base(text, 0, false)
    {
        return true;
    }
    let mut i = 0;
    while i < SiPrefix::ALL.len() {
        let prefix = SiPrefix::ALL[i];
        let short = prefix.ascii_symbol().as_bytes();
        let long = prefix.name().as_bytes();
        if (starts_with(text, 0, short) && has_base(text, short.len(), true))
            || (starts_with(text, 0, long) && has_base(text, long.len(), false))
        {
            return true;
        }
        i += 1;
    }
    starts_with(text, 0, b"deka") && has_base(text, 4, false)
}

fn matches(def: &Definition, text: &str, symbol: bool) -> bool {
    let options = if symbol { def.symbols } else { def.names };
    options.contains(&text)
        || (!symbol
            && text
                .strip_suffix('s')
                .is_some_and(|name| options.contains(&name)))
}

fn base(text: &str, symbol: bool, prefixable: bool) -> Option<&'static Definition> {
    DEFINITIONS
        .iter()
        .find(|def| (!prefixable || def.prefixable) && matches(def, text, symbol))
}

/// Check a separate wire symbol before combining it with a prefix. A combined
/// spelling can itself be a different named unit (e.g. "m" and "in" form "min").
pub fn is_prefixable_symbol(symbol: &str) -> bool {
    base(symbol, true, true).is_some()
}

/// Prefer complete symbols such as `min` before splitting an SI prefix.
#[cfg(feature = "alloc")]
pub(crate) fn split_symbol(text: &str) -> (Option<SiPrefix>, &str) {
    if base(text, true, false).is_none() && base(text, false, false).is_none() {
        for prefix in core::iter::once(SiPrefix::Deca)
            .chain(SiPrefix::ALL.into_iter().filter(|p| *p != SiPrefix::Deca))
        {
            for symbol in prefix.input_symbols() {
                if let Some(rest) = text.strip_prefix(symbol)
                    && is_prefixable_symbol(rest)
                {
                    return (Some(prefix), rest);
                }
            }
        }
    }

    (None, text)
}

#[cfg(feature = "alloc")]
pub(crate) fn resolve(text: &str) -> Option<ResolvedUnit> {
    let explicit_delta = text
        .strip_prefix("delta_")
        .or_else(|| text.strip_prefix('Δ'))
        .or_else(|| text.strip_prefix('∆'));

    if let Some(inner) = explicit_delta {
        let mut unit = resolve_base(inner)?;
        unit.offset?;
        unit.offset = None;
        unit.kind = core::any::TypeId::of::<crate::f64::TemperatureDifference>();
        #[cfg(feature = "exact")]
        {
            unit.exact_offset = None;
        }
        return Some(unit);
    }

    resolve_base(text)
}

// Deliberately nonrecursive: only one delta prefix is meaningful.
#[cfg(feature = "alloc")]
fn resolve_base(text: &str) -> Option<ResolvedUnit> {
    let make = |def: &Definition, factor, exponent: i16| {
        let inv_scale = def
            .exact_pow10
            .and_then(|p| p.checked_add(exponent))
            .and_then(crate::unit::inv_scale_for_exact_pow10);
        let scale = match inv_scale {
            Some(inv) => 1.0 / inv,
            None => def.scale * factor,
        };
        ResolvedUnit {
            kind: def.kind,
            scale,
            inv_scale,
            dimension: def.dimension,
            offset: def.offset,
            #[cfg(feature = "exact")]
            exact: def.exact.shifted(exponent),
            #[cfg(feature = "exact")]
            exact_offset: def.exact_offset,
        }
    };

    if let Some(def) = base(text, true, false).or_else(|| base(text, false, false)) {
        return Some(make(def, 1.0, 0));
    }

    // Longest symbols/names first: da must be considered before d.
    for prefix in core::iter::once(SiPrefix::Deca)
        .chain(SiPrefix::ALL.into_iter().filter(|p| *p != SiPrefix::Deca))
    {
        for symbol in prefix.input_symbols() {
            if let Some(def) = text
                .strip_prefix(symbol)
                .and_then(|tail| base(tail, true, true))
            {
                return Some(make(def, prefix.factor(), i16::from(prefix.exponent())));
            }
        }

        for name in prefix.input_names() {
            if let Some(def) = text
                .strip_prefix(name)
                .and_then(|tail| base(tail, false, true))
            {
                return Some(make(def, prefix.factor(), i16::from(prefix.exponent())));
            }
        }
    }
    None
}
