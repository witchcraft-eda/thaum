use alloc::format;

use broomstick_core::Elementary;

use crate::dimension::Dimension;
use crate::{ParseQuantityError, QuantityKind};

use super::term::{SmallCanonicalBuf, UcumTerm};

/// Case-sensitive UCUM SI decimal prefix entry (`da` precedes `d` for longest-match splitting).
struct DecimalPrefix {
    code: &'static str,
    exponent: i16,
    factor: f64,
}

const DECIMAL_PREFIXES: &[DecimalPrefix] = &[
    DecimalPrefix {
        code: "da",
        exponent: 1,
        factor: 1e1,
    },
    DecimalPrefix {
        code: "Q",
        exponent: 30,
        factor: 1e30,
    },
    DecimalPrefix {
        code: "R",
        exponent: 27,
        factor: 1e27,
    },
    DecimalPrefix {
        code: "Y",
        exponent: 24,
        factor: 1e24,
    },
    DecimalPrefix {
        code: "Z",
        exponent: 21,
        factor: 1e21,
    },
    DecimalPrefix {
        code: "E",
        exponent: 18,
        factor: 1e18,
    },
    DecimalPrefix {
        code: "P",
        exponent: 15,
        factor: 1e15,
    },
    DecimalPrefix {
        code: "T",
        exponent: 12,
        factor: 1e12,
    },
    DecimalPrefix {
        code: "G",
        exponent: 9,
        factor: 1e9,
    },
    DecimalPrefix {
        code: "M",
        exponent: 6,
        factor: 1e6,
    },
    DecimalPrefix {
        code: "k",
        exponent: 3,
        factor: 1e3,
    },
    DecimalPrefix {
        code: "h",
        exponent: 2,
        factor: 1e2,
    },
    DecimalPrefix {
        code: "d",
        exponent: -1,
        factor: 1e-1,
    },
    DecimalPrefix {
        code: "c",
        exponent: -2,
        factor: 1e-2,
    },
    DecimalPrefix {
        code: "m",
        exponent: -3,
        factor: 1e-3,
    },
    DecimalPrefix {
        code: "u",
        exponent: -6,
        factor: 1e-6,
    },
    DecimalPrefix {
        code: "n",
        exponent: -9,
        factor: 1e-9,
    },
    DecimalPrefix {
        code: "p",
        exponent: -12,
        factor: 1e-12,
    },
    DecimalPrefix {
        code: "f",
        exponent: -15,
        factor: 1e-15,
    },
    DecimalPrefix {
        code: "a",
        exponent: -18,
        factor: 1e-18,
    },
    DecimalPrefix {
        code: "z",
        exponent: -21,
        factor: 1e-21,
    },
    DecimalPrefix {
        code: "y",
        exponent: -24,
        factor: 1e-24,
    },
    DecimalPrefix {
        code: "r",
        exponent: -27,
        factor: 1e-27,
    },
    DecimalPrefix {
        code: "q",
        exponent: -30,
        factor: 1e-30,
    },
];

/// Binary IEC/UCUM prefix entry restricted to information atoms (`bit`, `By`).
struct BinaryPrefix {
    code: &'static str,
    factor: f64,
}

const BINARY_PREFIXES: &[BinaryPrefix] = &[
    BinaryPrefix {
        code: "Ki",
        factor: 1_024.0,
    },
    BinaryPrefix {
        code: "Mi",
        factor: 1_048_576.0,
    },
    BinaryPrefix {
        code: "Gi",
        factor: 1_073_741_824.0,
    },
    BinaryPrefix {
        code: "Ti",
        factor: 1_099_511_627_776.0,
    },
];

pub(super) struct UcumAtom {
    pub(super) code: &'static str,
    pub(super) dimension: Dimension,
    pub(super) scale: f64,
    exact_pow10: Option<i16>,
    offset: Option<f64>,
    metric: bool,
    binary_prefixable: bool,
    kind: Option<QuantityKind>,
}

const fn metric_si(code: &'static str, dimension: Dimension, kind: QuantityKind) -> UcumAtom {
    UcumAtom {
        code,
        dimension,
        scale: 1.0,
        exact_pow10: Some(0),
        offset: None,
        metric: true,
        binary_prefixable: false,
        kind: Some(kind),
    }
}

const fn metric_pow10(
    code: &'static str,
    dimension: Dimension,
    scale: f64,
    pow10: i16,
    kind: QuantityKind,
) -> UcumAtom {
    UcumAtom {
        code,
        dimension,
        scale,
        exact_pow10: Some(pow10),
        offset: None,
        metric: true,
        binary_prefixable: false,
        kind: Some(kind),
    }
}

const fn non_metric(
    code: &'static str,
    dimension: Dimension,
    scale: f64,
    exact_pow10: Option<i16>,
    kind: Option<QuantityKind>,
) -> UcumAtom {
    UcumAtom {
        code,
        dimension,
        scale,
        exact_pow10,
        offset: None,
        metric: false,
        binary_prefixable: false,
        kind,
    }
}

/// Comprehensive UCUM case-sensitive (`c/s`) atom table.
pub(super) const ATOMS: &[UcumAtom] = &[
    // Base & SI coherent derived units (metric)
    metric_si("m", Dimension::LENGTH, QuantityKind::Length),
    metric_si("s", Dimension::TIME, QuantityKind::Time),
    metric_pow10("g", Dimension::MASS, 1e-3, -3, QuantityKind::Mass),
    metric_si("rad", Dimension::ANGLE, QuantityKind::Angle),
    metric_si("sr", Dimension::SOLID_ANGLE, QuantityKind::SolidAngle),
    UcumAtom {
        code: "K",
        dimension: Dimension::TEMPERATURE,
        scale: 1.0,
        exact_pow10: Some(0),
        offset: Some(0.0),
        metric: true,
        binary_prefixable: false,
        kind: Some(QuantityKind::Temperature),
    },
    metric_si("C", Dimension::CHARGE, QuantityKind::Charge),
    metric_si(
        "cd",
        Dimension::LUMINOUS_INTENSITY,
        QuantityKind::LuminousIntensity,
    ),
    metric_si("mol", Dimension::AMOUNT, QuantityKind::AmountOfSubstance),
    metric_si("Hz", Dimension::INVERSE_TIME, QuantityKind::InverseTime),
    metric_si("N", Dimension::FORCE, QuantityKind::Force),
    metric_si("Pa", Dimension::PRESSURE, QuantityKind::Pressure),
    metric_si("J", Dimension::ENERGY, QuantityKind::Energy),
    metric_si("W", Dimension::POWER, QuantityKind::Power),
    metric_si("A", Dimension::CURRENT, QuantityKind::Current),
    metric_si("V", Dimension::VOLTAGE, QuantityKind::Voltage),
    metric_si("F", Dimension::CAPACITANCE, QuantityKind::Capacitance),
    metric_si("Ohm", Dimension::RESISTANCE, QuantityKind::Resistance),
    metric_si(
        "S",
        Dimension::ELECTRICAL_CONDUCTANCE,
        QuantityKind::ElectricalConductance,
    ),
    metric_si("Wb", Dimension::MAGNETIC_FLUX, QuantityKind::MagneticFlux),
    metric_si(
        "T",
        Dimension::MAGNETIC_FLUX_DENSITY,
        QuantityKind::MagneticFluxDensity,
    ),
    metric_si("H", Dimension::INDUCTANCE, QuantityKind::Inductance),
    metric_si("lm", Dimension::LUMINOUS_FLUX, QuantityKind::LuminousFlux),
    metric_si("lx", Dimension::ILLUMINANCE, QuantityKind::Illuminance),
    metric_si("Bq", Dimension::INVERSE_TIME, QuantityKind::Activity),
    metric_si(
        "Gy",
        Dimension::VELOCITY_SQUARED,
        QuantityKind::AbsorbedDose,
    ),
    metric_si(
        "Sv",
        Dimension::VELOCITY_SQUARED,
        QuantityKind::EquivalentDose,
    ),
    metric_si(
        "kat",
        Dimension::CATALYTIC_ACTIVITY,
        QuantityKind::CatalyticActivity,
    ),
    // Metric non-coherent SI-accepted & CGS units
    metric_pow10("L", Dimension::VOLUME, 1e-3, -3, QuantityKind::Volume),
    metric_pow10("l", Dimension::VOLUME, 1e-3, -3, QuantityKind::Volume),
    metric_pow10("bar", Dimension::PRESSURE, 1e5, 5, QuantityKind::Pressure),
    UcumAtom {
        code: "eV",
        dimension: Dimension::ENERGY,
        scale: 1.602_176_634e-19,
        exact_pow10: None,
        offset: None,
        metric: true,
        binary_prefixable: false,
        kind: Some(QuantityKind::Energy),
    },
    metric_pow10("t", Dimension::MASS, 1e3, 3, QuantityKind::Mass),
    UcumAtom {
        code: "u",
        dimension: Dimension::MASS,
        scale: 1.660_539_068_92e-27,
        exact_pow10: None,
        offset: None,
        metric: true,
        binary_prefixable: false,
        kind: Some(QuantityKind::Mass),
    },
    metric_pow10("dyn", Dimension::FORCE, 1e-5, -5, QuantityKind::Force),
    metric_pow10("erg", Dimension::ENERGY, 1e-7, -7, QuantityKind::Energy),
    metric_pow10(
        "P",
        Dimension::DYNAMIC_VISCOSITY,
        0.1,
        -1,
        QuantityKind::DynamicViscosity,
    ),
    metric_pow10(
        "St",
        Dimension::THERMAL_DIFFUSIVITY,
        1e-4,
        -4,
        QuantityKind::KinematicViscosity,
    ),
    metric_pow10(
        "G",
        Dimension::MAGNETIC_FLUX_DENSITY,
        1e-4,
        -4,
        QuantityKind::MagneticFluxDensity,
    ),
    metric_pow10(
        "Mx",
        Dimension::MAGNETIC_FLUX,
        1e-8,
        -8,
        QuantityKind::MagneticFlux,
    ),
    UcumAtom {
        code: "Oe",
        dimension: Dimension::MAGNETIC_FIELD_STRENGTH,
        scale: 1_000.0 / (4.0 * core::f64::consts::PI),
        exact_pow10: None,
        offset: None,
        metric: true,
        binary_prefixable: false,
        kind: Some(QuantityKind::MagneticFieldStrength),
    },
    non_metric(
        "Ao",
        Dimension::LENGTH,
        1e-10,
        Some(-10),
        Some(QuantityKind::Length),
    ),
    // Information units accepting both decimal SI and binary (Ki, Mi, Gi, Ti) prefixes
    UcumAtom {
        code: "bit",
        dimension: Dimension::DIMENSIONLESS,
        scale: 1.0,
        exact_pow10: Some(0),
        offset: None,
        metric: true,
        binary_prefixable: true,
        kind: None,
    },
    UcumAtom {
        code: "By",
        dimension: Dimension::DIMENSIONLESS,
        scale: 8.0,
        exact_pow10: None,
        offset: None,
        metric: true,
        binary_prefixable: true,
        kind: None,
    },
    // Offset temperature units (non-compoundable)
    UcumAtom {
        code: "Cel",
        dimension: Dimension::TEMPERATURE,
        scale: 1.0,
        exact_pow10: Some(0),
        offset: Some(273.15),
        metric: false,
        binary_prefixable: false,
        kind: Some(QuantityKind::Temperature),
    },
    UcumAtom {
        code: "[degF]",
        dimension: Dimension::TEMPERATURE,
        scale: 5.0 / 9.0,
        exact_pow10: None,
        offset: Some(45_967.0 / 180.0),
        metric: false,
        binary_prefixable: false,
        kind: Some(QuantityKind::Temperature),
    },
    // Non-metric & bracketed UCUM codes
    non_metric("1", Dimension::DIMENSIONLESS, 1.0, Some(0), None),
    non_metric(
        "%",
        Dimension::DIMENSIONLESS,
        1e-2,
        Some(-2),
        Some(QuantityKind::Ratio),
    ),
    non_metric(
        "[ppth]",
        Dimension::DIMENSIONLESS,
        1e-3,
        Some(-3),
        Some(QuantityKind::Ratio),
    ),
    non_metric(
        "[ppm]",
        Dimension::DIMENSIONLESS,
        1e-6,
        Some(-6),
        Some(QuantityKind::Ratio),
    ),
    non_metric(
        "[ppb]",
        Dimension::DIMENSIONLESS,
        1e-9,
        Some(-9),
        Some(QuantityKind::Ratio),
    ),
    non_metric(
        "[pptr]",
        Dimension::DIMENSIONLESS,
        1e-12,
        Some(-12),
        Some(QuantityKind::Ratio),
    ),
    non_metric("min", Dimension::TIME, 60.0, None, Some(QuantityKind::Time)),
    non_metric(
        "h",
        Dimension::TIME,
        3_600.0,
        None,
        Some(QuantityKind::Time),
    ),
    non_metric(
        "d",
        Dimension::TIME,
        86_400.0,
        None,
        Some(QuantityKind::Time),
    ),
    non_metric(
        "a",
        Dimension::TIME,
        31_557_600.0,
        None,
        Some(QuantityKind::Time),
    ),
    non_metric(
        "deg",
        Dimension::ANGLE,
        core::f64::consts::PI / 180.0,
        None,
        Some(QuantityKind::Angle),
    ),
    non_metric(
        "'",
        Dimension::ANGLE,
        core::f64::consts::PI / 10_800.0,
        None,
        Some(QuantityKind::Angle),
    ),
    non_metric(
        "''",
        Dimension::ANGLE,
        core::f64::consts::PI / 648_000.0,
        None,
        Some(QuantityKind::Angle),
    ),
    non_metric(
        "gon",
        Dimension::ANGLE,
        core::f64::consts::PI / 200.0,
        None,
        Some(QuantityKind::Angle),
    ),
    non_metric(
        "[pi]",
        Dimension::DIMENSIONLESS,
        core::f64::consts::PI,
        None,
        None,
    ),
    non_metric(
        "atm",
        Dimension::PRESSURE,
        101_325.0,
        None,
        Some(QuantityKind::Pressure),
    ),
    non_metric(
        "[in_i]",
        Dimension::LENGTH,
        0.0254,
        None,
        Some(QuantityKind::Length),
    ),
    non_metric(
        "[ft_i]",
        Dimension::LENGTH,
        0.3048,
        None,
        Some(QuantityKind::Length),
    ),
    non_metric(
        "[yd_i]",
        Dimension::LENGTH,
        0.9144,
        None,
        Some(QuantityKind::Length),
    ),
    non_metric(
        "[mi_i]",
        Dimension::LENGTH,
        1_609.344,
        None,
        Some(QuantityKind::Length),
    ),
    non_metric(
        "[nmi_i]",
        Dimension::LENGTH,
        1_852.0,
        None,
        Some(QuantityKind::Length),
    ),
    non_metric(
        "[kn_i]",
        Dimension::VELOCITY,
        1_852.0 / 3_600.0,
        None,
        Some(QuantityKind::Velocity),
    ),
    non_metric(
        "[mil_i]",
        Dimension::LENGTH,
        25.4e-6,
        None,
        Some(QuantityKind::Length),
    ),
    non_metric(
        "[lb_av]",
        Dimension::MASS,
        0.453_592_37,
        None,
        Some(QuantityKind::Mass),
    ),
    non_metric(
        "[lbf_av]",
        Dimension::FORCE,
        4.448_221_615_260_5,
        None,
        Some(QuantityKind::Force),
    ),
    non_metric(
        "[psi]",
        Dimension::PRESSURE,
        8_896_443_230_521.0 / 1_290_320_000.0,
        None,
        Some(QuantityKind::Pressure),
    ),
    non_metric(
        "[Btu_IT]",
        Dimension::ENERGY,
        1_055.055_852_62,
        None,
        Some(QuantityKind::Energy),
    ),
    non_metric(
        "[HP]",
        Dimension::POWER,
        37_284_993_579_113_511.0 / 50_000_000_000_000.0,
        None,
        Some(QuantityKind::Power),
    ),
    non_metric(
        "[gal_us]",
        Dimension::VOLUME,
        0.003_785_411_784,
        None,
        Some(QuantityKind::Volume),
    ),
    non_metric(
        "[gal_br]",
        Dimension::VOLUME,
        0.004_546_09,
        None,
        Some(QuantityKind::Volume),
    ),
    non_metric(
        "[g]",
        Dimension::ACCELERATION,
        9.806_65,
        None,
        Some(QuantityKind::Acceleration),
    ),
    non_metric(
        "[c]",
        Dimension::VELOCITY,
        299_792_458.0,
        None,
        Some(QuantityKind::Velocity),
    ),
];

pub(super) fn pow10_scale(exp: i16) -> (f64, Option<f64>) {
    if exp == 0 {
        return (1.0, None);
    }

    if let Some(inv) = crate::unit::inv_scale_for_exact_pow10(exp) {
        return (1.0 / inv, Some(inv));
    }

    if exp > 0
        && exp <= 22
        && let Some(mul) = crate::unit::pow10_exact(exp as u8)
    {
        return (mul, None);
    }

    let value = match exp {
        33 => 1e33,
        32 => 1e32,
        31 => 1e31,
        30 => 1e30,
        29 => 1e29,
        28 => 1e28,
        27 => 1e27,
        26 => 1e26,
        25 => 1e25,
        24 => 1e24,
        23 => 1e23,
        -23 => 1e-23,
        -24 => 1e-24,
        -25 => 1e-25,
        -26 => 1e-26,
        -27 => 1e-27,
        -28 => 1e-28,
        -29 => 1e-29,
        -30 => 1e-30,
        -31 => 1e-31,
        -32 => 1e-32,
        -33 => 1e-33,
        other => Elementary::powi(10.0_f64, i32::from(other)),
    };

    (value, None)
}

/// Compile-time lookup index of an atom code inside `ATOMS`.
const fn atom_index(code: &str) -> usize {
    let target = code.as_bytes();
    let mut i = 0;

    while i < ATOMS.len() {
        let cand = ATOMS[i].code.as_bytes();

        if cand.len() == target.len() {
            let mut j = 0;
            let mut eq = true;

            while j < cand.len() {
                if cand[j] != target[j] {
                    eq = false;
                    break;
                }
                j += 1;
            }

            if eq {
                return i;
            }
        }

        i += 1;
    }

    panic!("unknown UCUM atom code in compile-time table")
}

/// O(1) 1-byte ASCII atom index table (`0xFF` = not a single-byte atom).
const SINGLE_BYTE_ATOM_LUT: [u8; 128] = {
    let mut lut = [0xFFu8; 128];
    let mut i = 0;

    while i < ATOMS.len() {
        let bytes = ATOMS[i].code.as_bytes();

        if bytes.len() == 1 && bytes[0] < 128 {
            lut[bytes[0] as usize] = i as u8;
        }

        i += 1;
    }

    lut
};

/// O(1) 1-byte SI decimal prefix index table into `DECIMAL_PREFIXES` (`0xFF` = none).
const DECIMAL_PREFIX_LUT: [u8; 128] = {
    let mut lut = [0xFFu8; 128];
    let mut i = 0;

    while i < DECIMAL_PREFIXES.len() {
        let bytes = DECIMAL_PREFIXES[i].code.as_bytes();

        if bytes.len() == 1 && bytes[0] < 128 {
            lut[bytes[0] as usize] = i as u8;
        }

        i += 1;
    }

    lut
};

/// O(1) 256-byte LUT for unbracketed UCUM atom symbol bytes.
pub(super) const UCUM_ATOM_BYTE_LUT: [bool; 256] = {
    let mut lut = [false; 256];
    let mut b = 0usize;

    while b < 256 {
        let c = b as u8;
        lut[b] = c.is_ascii_alphabetic() || matches!(c, b'%' | b'\'' | b'_');
        b += 1;
    }

    lut
};

#[inline]
pub(super) fn find_atom(code: &str) -> Option<&'static UcumAtom> {
    let b = code.as_bytes();

    let idx = match b.len() {
        1 => {
            let ch = b[0];

            if ch < 128 {
                let slot = SINGLE_BYTE_ATOM_LUT[ch as usize];

                if slot != 0xFF {
                    return Some(&ATOMS[slot as usize]);
                }
            }

            return None;
        }
        2 => match b {
            b"sr" => const { atom_index("sr") },
            b"cd" => const { atom_index("cd") },
            b"Hz" => const { atom_index("Hz") },
            b"Pa" => const { atom_index("Pa") },
            b"Wb" => const { atom_index("Wb") },
            b"lm" => const { atom_index("lm") },
            b"lx" => const { atom_index("lx") },
            b"Bq" => const { atom_index("Bq") },
            b"Gy" => const { atom_index("Gy") },
            b"Sv" => const { atom_index("Sv") },
            b"eV" => const { atom_index("eV") },
            b"St" => const { atom_index("St") },
            b"Mx" => const { atom_index("Mx") },
            b"Oe" => const { atom_index("Oe") },
            b"Ao" => const { atom_index("Ao") },
            b"By" => const { atom_index("By") },
            b"''" => const { atom_index("''") },
            _ => return None,
        },
        3 => match b {
            b"rad" => const { atom_index("rad") },
            b"mol" => const { atom_index("mol") },
            b"Ohm" => const { atom_index("Ohm") },
            b"kat" => const { atom_index("kat") },
            b"bar" => const { atom_index("bar") },
            b"dyn" => const { atom_index("dyn") },
            b"erg" => const { atom_index("erg") },
            b"bit" => const { atom_index("bit") },
            b"Cel" => const { atom_index("Cel") },
            b"min" => const { atom_index("min") },
            b"deg" => const { atom_index("deg") },
            b"gon" => const { atom_index("gon") },
            b"atm" => const { atom_index("atm") },
            b"[g]" => const { atom_index("[g]") },
            b"[c]" => const { atom_index("[c]") },
            _ => return None,
        },
        4..=8 if b[0] == b'[' && b[b.len() - 1] == b']' => match b {
            b"[pi]" => const { atom_index("[pi]") },
            b"[HP]" => const { atom_index("[HP]") },
            b"[ppm]" => const { atom_index("[ppm]") },
            b"[ppb]" => const { atom_index("[ppb]") },
            b"[psi]" => const { atom_index("[psi]") },
            b"[degF]" => const { atom_index("[degF]") },
            b"[ppth]" => const { atom_index("[ppth]") },
            b"[pptr]" => const { atom_index("[pptr]") },
            b"[in_i]" => const { atom_index("[in_i]") },
            b"[ft_i]" => const { atom_index("[ft_i]") },
            b"[yd_i]" => const { atom_index("[yd_i]") },
            b"[mi_i]" => const { atom_index("[mi_i]") },
            b"[mil_i]" => const { atom_index("[mil_i]") },
            b"[nmi_i]" => const { atom_index("[nmi_i]") },
            b"[kn_i]" => const { atom_index("[kn_i]") },
            b"[lb_av]" => const { atom_index("[lb_av]") },
            b"[lbf_av]" => const { atom_index("[lbf_av]") },
            b"[Btu_IT]" => const { atom_index("[Btu_IT]") },
            b"[gal_us]" => const { atom_index("[gal_us]") },
            b"[gal_br]" => const { atom_index("[gal_br]") },
            _ => return None,
        },
        _ => return None,
    };

    Some(&ATOMS[idx])
}

#[inline]
pub(super) fn resolve_atom_token<const BUILD_CANONICAL: bool>(
    token: &str,
) -> Result<UcumTerm, ParseQuantityError> {
    // 1. Exact atom match always takes precedence (e.g. `cd` != `c`+`d`, `min` != `m`+`in`, `u` = Dalton).
    if let Some(atom) = find_atom(token) {
        let (scale, inv_scale) = match atom.exact_pow10 {
            Some(pow) => pow10_scale(pow),
            None => (atom.scale, None),
        };

        return Ok(UcumTerm {
            dimension: atom.dimension,
            scale,
            inv_scale,
            offset: atom.offset,
            kind: atom.kind,
            canonical_code: if BUILD_CANONICAL {
                SmallCanonicalBuf::from_str_inline(token)
            } else {
                SmallCanonicalBuf::empty()
            },
            is_annotation: false,
            is_compound: false,
        });
    }

    let bytes = token.as_bytes();

    // 2. Binary prefixes (`Ki`, `Mi`, `Gi`, `Ti`) apply strictly to binary-prefixable information atoms.
    if bytes.len() >= 3 && bytes[1] == b'i' {
        let bin_idx = match bytes[0] {
            b'K' => Some(0usize),
            b'M' => Some(1usize),
            b'G' => Some(2usize),
            b'T' => Some(3usize),
            _ => None,
        };

        if let Some(idx) = bin_idx {
            let prefix = &BINARY_PREFIXES[idx];
            let tail = &token[2..];

            if let Some(atom) = find_atom(tail) {
                if !atom.binary_prefixable {
                    return Err(ParseQuantityError::new(format!(
                        "binary prefix '{}' cannot be applied to UCUM unit '{tail}'",
                        prefix.code
                    )));
                }

                return Ok(UcumTerm {
                    dimension: atom.dimension,
                    scale: atom.scale * prefix.factor,
                    inv_scale: None,
                    offset: atom.offset,
                    kind: atom.kind,
                    canonical_code: if BUILD_CANONICAL {
                        SmallCanonicalBuf::from_str_inline(token)
                    } else {
                        SmallCanonicalBuf::empty()
                    },
                    is_annotation: false,
                    is_compound: false,
                });
            }
        }
    }

    // 3. SI decimal prefixes apply strictly to metric atoms (`da` checked before 1-byte `d`).
    if bytes.len() >= 3 && bytes[0] == b'd' && bytes[1] == b'a' {
        let tail = &token[2..];

        if let Some(atom) = find_atom(tail) {
            return apply_decimal_prefix::<BUILD_CANONICAL>(
                token,
                tail,
                &DECIMAL_PREFIXES[0],
                atom,
            );
        }
    }

    if bytes.len() >= 2 && bytes[0] < 128 {
        let p_slot = DECIMAL_PREFIX_LUT[bytes[0] as usize];

        if p_slot != 0xFF {
            let tail = &token[1..];

            if let Some(atom) = find_atom(tail) {
                return apply_decimal_prefix::<BUILD_CANONICAL>(
                    token,
                    tail,
                    &DECIMAL_PREFIXES[p_slot as usize],
                    atom,
                );
            }
        }
    }

    Err(ParseQuantityError::new(format!(
        "unknown UCUM c/s unit '{token}'"
    )))
}

#[inline]
fn apply_decimal_prefix<const BUILD_CANONICAL: bool>(
    token: &str,
    tail: &str,
    prefix: &DecimalPrefix,
    atom: &UcumAtom,
) -> Result<UcumTerm, ParseQuantityError> {
    if !atom.metric {
        return Err(ParseQuantityError::new(format!(
            "SI prefix '{}' cannot be applied to non-metric UCUM unit '{tail}'",
            prefix.code
        )));
    }

    let (scale, inv_scale) = match atom
        .exact_pow10
        .and_then(|p| p.checked_add(prefix.exponent))
    {
        Some(total_exp) => pow10_scale(total_exp),
        None => {
            if let Some(inv) = crate::unit::inv_scale_for_exact_pow10(prefix.exponent) {
                (atom.scale / inv, None)
            } else {
                (atom.scale * prefix.factor, None)
            }
        }
    };

    Ok(UcumTerm {
        dimension: atom.dimension,
        scale,
        inv_scale,
        offset: atom.offset,
        kind: atom.kind,
        canonical_code: if BUILD_CANONICAL {
            SmallCanonicalBuf::from_str_inline(token)
        } else {
            SmallCanonicalBuf::empty()
        },
        is_annotation: false,
        is_compound: false,
    })
}
