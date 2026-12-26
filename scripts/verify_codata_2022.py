#!/usr/bin/env python3
"""Authoritative NIST CODATA 2022, BIPM SI 2019, WGS 84, and IAU 2015 audit.

Parses `crates/thaum-core/src/constants.rs` directly using only the Python
standard library and verifies:
  1. Shared SI 2019 `pub(crate) const` scalars match BIPM SI Brochure (9th ed.).
  2. Every expected collection (`si2019`, `codata2022`, `conventional`,
     `wgs84`, `iau2015`) exists with matching `source` URL, `edition`, and exact
     set of constants (no missing or unexpected entries).
  3. Every constant's quantity type, `ConstantKind`, and `standard_uncertainty_si`
     match the embedded authoritative tables.
  4. Every literal or derived Rust expression evaluates accurately in IEEE-754
     `f64`:
       - bit-exact for `ExactDefinition`, `Conventional`, `Nominal`, and
         `Measured` published literals (and bit-exact for standard uncertainty);
       - within ULP bounds of 80-digit `Decimal` evaluation (and matching NIST's
         published truncated digits) for `DerivedExact` expressions.
  5. High-precision `Decimal` (80-digit) and Rust-`f64` verification of all
     physical and geodetic identities within CODATA 2022 relative uncertainties
     (or `< 1e-14` for exact algebraic relations).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal, getcontext
import math
from pathlib import Path
import re
import struct
import sys


getcontext().prec = 80


# ── High-Precision Mathematical Constants & Helpers ──────────────────────────


def compute_pi_decimal() -> Decimal:
    """Compute pi to current Decimal precision via Machin's formula."""
    def atan_inv(n: int) -> Decimal:
        x2 = Decimal(n * n)
        term = Decimal(1) / Decimal(n)
        total = term
        k = 1

        while True:
            term = -term / x2
            delta = term / (2 * k + 1)
            if delta == 0:
                break
            total += delta
            k += 1

        return total

    return Decimal(4) * (Decimal(4) * atan_inv(5) - atan_inv(239))


def solve_wien_root(n: int) -> Decimal:
    """Solve x = n * (1 - exp(-x)) for x > 0 to full Decimal precision."""
    x = Decimal(n)

    for _ in range(120):
        exp_neg_x = (-x).exp()
        f = x - Decimal(n) * (Decimal(1) - exp_neg_x)
        df = Decimal(1) - Decimal(n) * exp_neg_x
        next_x = x - f / df

        if next_x == x:
            break
        x = next_x

    return x


PI_DEC = compute_pi_decimal()
TAU_DEC = Decimal(2) * PI_DEC
WIEN_WAVELENGTH_ROOT_DEC = solve_wien_root(5)
WIEN_FREQUENCY_ROOT_DEC = solve_wien_root(3)


def f64_to_bits(value: float) -> int:
    """Return the IEEE-754 binary64 bit pattern as an unsigned 64-bit integer."""
    return struct.unpack(">Q", struct.pack(">d", value))[0]


def f64_ulp_distance(a: float, b: float) -> int:
    """Return exact IEEE-754 binary64 ULP distance between two finite floats."""
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError(f"ULP distance requires finite floats, got {a!r}, {b!r}")

    def to_ordered(x: float) -> int:
        bits = f64_to_bits(x)
        if bits >> 63:
            return -(bits & 0x7FFF_FFFF_FFFF_FFFF)
        return bits

    return abs(to_ordered(a) - to_ordered(b))


def decimal_significant_prefix(value: Decimal, sig_digits: int) -> str:
    """Return the truncated significant-digit string and exponent for checking NIST prefixes."""
    normalized = value.normalize()
    sign, digits, exp = normalized.as_tuple()
    if sign:
        raise ValueError("expected positive constant")

    padded = list(digits) + [0] * max(0, sig_digits - len(digits))
    lead = padded[:sig_digits]
    sci_exp = exp + len(digits) - 1
    mantissa = f"{lead[0]}.{''.join(str(d) for d in lead[1:])}"
    return f"{mantissa}e{sci_exp}"


# ── Authoritative Reference Tables ───────────────────────────────────────────


@dataclass(frozen=True)
class CollectionSpec:
    name: str
    source: str
    edition: str


@dataclass(frozen=True)
class ConstantSpec:
    collection: str
    name: str
    quantity: str
    kind: str
    value_dec: Decimal
    uncertainty_si: Decimal
    reference_label: str
    nist_truncated_prefix: str | None = None
    max_ulp: int = 0


# Exact BIPM SI 2019 defining constants (SI Brochure, 9th edition, 2019)
SI_DV_CS = Decimal("9192631770")
SI_C = Decimal("299792458")
SI_H = Decimal("6.62607015e-34")
SI_E = Decimal("1.602176634e-19")
SI_K = Decimal("1.380649e-23")
SI_NA = Decimal("6.02214076e23")
SI_KCD = Decimal("683")

# Exact WGS 84 defining parameters (NGA.STND.0036_1.0.0, July 2014)
WGS84_A = Decimal("6378137")
WGS84_INV_F = Decimal("298.257223563")
WGS84_F = Decimal(1) / WGS84_INV_F
WGS84_B = WGS84_A * (Decimal(1) - WGS84_F)
WGS84_OMEGA = Decimal("7.292115e-5")
WGS84_GM = Decimal("3.986004418e14")

SHARED_SI_SCALARS: dict[str, Decimal] = {
    "PLANCK_CONSTANT": SI_H,
    "BOLTZMANN_CONSTANT": SI_K,
    "SPEED_OF_LIGHT": SI_C,
    "ELEMENTARY_CHARGE": SI_E,
}

EXPECTED_COLLECTIONS: dict[str, CollectionSpec] = {
    "si2019": CollectionSpec(
        name="si2019",
        source="https://www.bipm.org/en/measurement-units",
        edition="SI 2019",
    ),
    "codata2022": CollectionSpec(
        name="codata2022",
        source="https://physics.nist.gov/cuu/Constants/Table/allascii.txt",
        edition="CODATA 2022",
    ),
    "conventional": CollectionSpec(
        name="conventional",
        source="https://physics.nist.gov/cuu/Constants/Table/allascii.txt",
        edition="Conventional values (CODATA 2022 listing)",
    ),
    "wgs84": CollectionSpec(
        name="wgs84",
        source="https://earth-info.nga.mil/index.php?action=wgs84&dir=wgs84",
        edition="WGS 84 (NGA.STND.0036_1.0.0, 2014)",
    ),
    "iau2015": CollectionSpec(
        name="iau2015",
        source=(
            "https://www.iau.org/common/Uploaded%20files/"
            "IAUGA2015-Resolution-B3-recommended-nominal-conversion.pdf"
        ),
        edition="IAU 2015 Resolution B3",
    ),
}

EXPECTED_CONSTANTS: list[ConstantSpec] = [
    # ── SI 2019 (BIPM SI Brochure, 9th edition) ──────────────────────────────
    ConstantSpec(
        "si2019",
        "cesium_frequency",
        "InverseTime",
        "ExactDefinition",
        SI_DV_CS,
        Decimal(0),
        "hyperfine transition frequency of Cs-133",
    ),
    ConstantSpec(
        "si2019",
        "speed_of_light",
        "Velocity",
        "ExactDefinition",
        SI_C,
        Decimal(0),
        "speed of light in vacuum",
    ),
    ConstantSpec(
        "si2019",
        "planck_constant",
        "Action",
        "ExactDefinition",
        SI_H,
        Decimal(0),
        "Planck constant",
    ),
    ConstantSpec(
        "si2019",
        "elementary_charge",
        "Charge",
        "ExactDefinition",
        SI_E,
        Decimal(0),
        "elementary charge",
    ),
    ConstantSpec(
        "si2019",
        "boltzmann_constant",
        "HeatCapacity",
        "ExactDefinition",
        SI_K,
        Decimal(0),
        "Boltzmann constant",
    ),
    ConstantSpec(
        "si2019",
        "avogadro_constant",
        "InverseAmountOfSubstance",
        "ExactDefinition",
        SI_NA,
        Decimal(0),
        "Avogadro constant",
    ),
    ConstantSpec(
        "si2019",
        "luminous_efficacy_540_thz",
        "LuminousEfficacy",
        "ExactDefinition",
        SI_KCD,
        Decimal(0),
        "luminous efficacy (540 THz)",
    ),
    # ── NIST CODATA 2022 (allascii.txt, May 2024) ────────────────────────────
    ConstantSpec(
        "codata2022",
        "reduced_planck_constant",
        "Action",
        "DerivedExact",
        SI_H / TAU_DEC,
        Decimal(0),
        "reduced Planck constant",
        nist_truncated_prefix="1.054571817e-34",
        max_ulp=1,
    ),
    ConstantSpec(
        "codata2022",
        "molar_gas_constant",
        "MolarHeatCapacity",
        "DerivedExact",
        SI_NA * SI_K,
        Decimal(0),
        "molar gas constant",
        nist_truncated_prefix="8.314462618e0",
        max_ulp=1,
    ),
    ConstantSpec(
        "codata2022",
        "faraday_constant",
        "ChargePerAmount",
        "DerivedExact",
        SI_NA * SI_E,
        Decimal(0),
        "Faraday constant",
        nist_truncated_prefix="9.648533212e4",
        max_ulp=1,
    ),
    ConstantSpec(
        "codata2022",
        "gravitational_constant",
        "GravitationalConstant",
        "Measured",
        Decimal("6.67430e-11"),
        Decimal("1.5e-15"),
        "Newtonian constant of gravitation",
    ),
    ConstantSpec(
        "codata2022",
        "electron_mass",
        "Mass",
        "Measured",
        Decimal("9.1093837139e-31"),
        Decimal("2.8e-40"),
        "electron mass",
    ),
    ConstantSpec(
        "codata2022",
        "proton_mass",
        "Mass",
        "Measured",
        Decimal("1.67262192595e-27"),
        Decimal("5.2e-37"),
        "proton mass",
    ),
    ConstantSpec(
        "codata2022",
        "neutron_mass",
        "Mass",
        "Measured",
        Decimal("1.67492750056e-27"),
        Decimal("8.5e-37"),
        "neutron mass",
    ),
    ConstantSpec(
        "codata2022",
        "atomic_mass_constant",
        "Mass",
        "Measured",
        Decimal("1.66053906892e-27"),
        Decimal("5.2e-37"),
        "atomic mass constant",
    ),
    ConstantSpec(
        "codata2022",
        "bohr_radius",
        "Length",
        "Measured",
        Decimal("5.29177210544e-11"),
        Decimal("8.2e-21"),
        "Bohr radius",
    ),
    ConstantSpec(
        "codata2022",
        "rydberg_constant",
        "WaveNumber",
        "Measured",
        Decimal("10973731.568157"),
        Decimal("1.2e-5"),
        "Rydberg constant",
    ),
    ConstantSpec(
        "codata2022",
        "hartree_energy",
        "Energy",
        "Measured",
        Decimal("4.3597447222060e-18"),
        Decimal("4.8e-30"),
        "Hartree energy",
    ),
    ConstantSpec(
        "codata2022",
        "vacuum_impedance",
        "Resistance",
        "Measured",
        Decimal("376.730313412"),
        Decimal("5.9e-8"),
        "characteristic impedance of vacuum",
    ),
    ConstantSpec(
        "codata2022",
        "conductance_quantum",
        "ElectricalConductance",
        "DerivedExact",
        Decimal(2) * SI_E * SI_E / SI_H,
        Decimal(0),
        "conductance quantum",
        nist_truncated_prefix="7.748091729e-5",
        max_ulp=1,
    ),
    ConstantSpec(
        "codata2022",
        "magnetic_flux_quantum",
        "MagneticFlux",
        "DerivedExact",
        SI_H / (Decimal(2) * SI_E),
        Decimal(0),
        "magnetic flux quantum",
        nist_truncated_prefix="2.067833848e-15",
        max_ulp=1,
    ),
    ConstantSpec(
        "codata2022",
        "bohr_magneton",
        "MagneticMoment",
        "Measured",
        Decimal("9.2740100657e-24"),
        Decimal("2.9e-33"),
        "Bohr magneton",
    ),
    ConstantSpec(
        "codata2022",
        "nuclear_magneton",
        "MagneticMoment",
        "Measured",
        Decimal("5.0507837393e-27"),
        Decimal("1.6e-36"),
        "nuclear magneton",
    ),
    ConstantSpec(
        "codata2022",
        "stefan_boltzmann_constant",
        "ThermalRadiationCoefficient",
        "DerivedExact",
        Decimal(2) * (PI_DEC**5) * (SI_K**4) / (Decimal(15) * (SI_H**3) * (SI_C**2)),
        Decimal(0),
        "Stefan-Boltzmann constant",
        nist_truncated_prefix="5.670374419e-8",
        # 12-operation f64 chain in constants.rs accumulates 2 ULPs (2.33e-16 rel).
        max_ulp=2,
    ),
    ConstantSpec(
        "codata2022",
        "wien_wavelength_displacement",
        "WavelengthTemperature",
        "DerivedExact",
        SI_H * SI_C / (SI_K * WIEN_WAVELENGTH_ROOT_DEC),
        Decimal(0),
        "Wien wavelength displacement law constant",
        nist_truncated_prefix="2.897771955e-3",
        max_ulp=1,
    ),
    ConstantSpec(
        "codata2022",
        "wien_frequency_displacement",
        "FrequencyPerTemperature",
        "DerivedExact",
        WIEN_FREQUENCY_ROOT_DEC * SI_K / SI_H,
        Decimal(0),
        "Wien frequency displacement law constant",
        nist_truncated_prefix="5.878925757e10",
        max_ulp=1,
    ),
    ConstantSpec(
        "codata2022",
        "fine_structure_constant",
        "Ratio",
        "Measured",
        Decimal("7.2973525643e-3"),
        Decimal("1.1e-12"),
        "fine-structure constant",
    ),
    ConstantSpec(
        "codata2022",
        "vacuum_permittivity",
        "Permittivity",
        "Measured",
        Decimal("8.8541878188e-12"),
        Decimal("1.4e-21"),
        "vacuum electric permittivity",
    ),
    ConstantSpec(
        "codata2022",
        "vacuum_permeability",
        "Permeability",
        "Measured",
        Decimal("1.25663706127e-6"),
        Decimal("2.0e-16"),
        "vacuum magnetic permeability",
    ),
    # ── Conventional Reference Values (CODATA 2022 listing) ──────────────────
    ConstantSpec(
        "conventional",
        "standard_gravity",
        "Acceleration",
        "Conventional",
        Decimal("9.80665"),
        Decimal(0),
        "standard acceleration of gravity",
    ),
    ConstantSpec(
        "conventional",
        "standard_atmosphere",
        "Pressure",
        "Conventional",
        Decimal("101325"),
        Decimal(0),
        "standard atmosphere",
    ),
    # ── WGS 84 (NGA.STND.0036_1.0.0, 2014) ───────────────────────────────────
    ConstantSpec(
        "wgs84",
        "equatorial_radius",
        "Length",
        "ExactDefinition",
        WGS84_A,
        Decimal(0),
        "WGS 84 semi-major axis a",
    ),
    ConstantSpec(
        "wgs84",
        "inverse_flattening",
        "Ratio",
        "ExactDefinition",
        WGS84_INV_F,
        Decimal(0),
        "WGS 84 reciprocal flattening 1/f",
    ),
    ConstantSpec(
        "wgs84",
        "flattening",
        "Ratio",
        "DerivedExact",
        WGS84_F,
        Decimal(0),
        "WGS 84 flattening f",
        max_ulp=1,
    ),
    ConstantSpec(
        "wgs84",
        "polar_radius",
        "Length",
        "DerivedExact",
        WGS84_B,
        Decimal(0),
        "WGS 84 semi-minor axis b = a(1 - f)",
        max_ulp=1,
    ),
    ConstantSpec(
        "wgs84",
        "angular_velocity",
        "AngularVelocity",
        "ExactDefinition",
        WGS84_OMEGA,
        Decimal(0),
        "WGS 84 nominal mean angular velocity",
    ),
    ConstantSpec(
        "wgs84",
        "gravitational_parameter",
        "GravitationalParameter",
        "ExactDefinition",
        WGS84_GM,
        Decimal(0),
        "WGS 84 geocentric gravitational constant GM",
    ),
    # ── IAU 2015 Resolution B3 Nominal Conversion Constants ──────────────────
    ConstantSpec(
        "iau2015",
        "solar_radius",
        "Length",
        "Nominal",
        Decimal("6.957e8"),
        Decimal(0),
        "nominal solar radius",
    ),
    ConstantSpec(
        "iau2015",
        "solar_irradiance",
        "Irradiance",
        "Nominal",
        Decimal("1361"),
        Decimal(0),
        "nominal total solar irradiance",
    ),
    ConstantSpec(
        "iau2015",
        "solar_luminosity",
        "Power",
        "Nominal",
        Decimal("3.828e26"),
        Decimal(0),
        "nominal solar luminosity",
    ),
    ConstantSpec(
        "iau2015",
        "solar_effective_temperature",
        "Temperature",
        "Nominal",
        Decimal("5772"),
        Decimal(0),
        "nominal solar effective temperature",
    ),
    ConstantSpec(
        "iau2015",
        "solar_gravitational_parameter",
        "GravitationalParameter",
        "Nominal",
        Decimal("1.3271244e20"),
        Decimal(0),
        "nominal solar mass parameter",
    ),
    ConstantSpec(
        "iau2015",
        "earth_equatorial_radius",
        "Length",
        "Nominal",
        Decimal("6.3781e6"),
        Decimal(0),
        "nominal terrestrial equatorial radius",
    ),
    ConstantSpec(
        "iau2015",
        "earth_polar_radius",
        "Length",
        "Nominal",
        Decimal("6.3568e6"),
        Decimal(0),
        "nominal terrestrial polar radius",
    ),
    ConstantSpec(
        "iau2015",
        "earth_gravitational_parameter",
        "GravitationalParameter",
        "Nominal",
        Decimal("3.986004e14"),
        Decimal(0),
        "nominal terrestrial mass parameter",
    ),
    ConstantSpec(
        "iau2015",
        "jupiter_equatorial_radius",
        "Length",
        "Nominal",
        Decimal("7.1492e7"),
        Decimal(0),
        "nominal Jovian equatorial radius",
    ),
    ConstantSpec(
        "iau2015",
        "jupiter_polar_radius",
        "Length",
        "Nominal",
        Decimal("6.6854e7"),
        Decimal(0),
        "nominal Jovian polar radius",
    ),
    ConstantSpec(
        "iau2015",
        "jupiter_gravitational_parameter",
        "GravitationalParameter",
        "Nominal",
        Decimal("1.2668653e17"),
        Decimal(0),
        "nominal Jovian mass parameter",
    ),
]


# ── Rust Source Parser & Safe IEEE-754 Expression Evaluator ──────────────────


@dataclass(frozen=True)
class ParsedEntry:
    collection: str
    name: str
    quantity: str
    value_expr: str
    kind: str
    uncertainty_expr: str


@dataclass(frozen=True)
class ParsedCollection:
    name: str
    source: str
    edition: str
    entries: list[ParsedEntry]


def strip_rust_comments(source: str) -> str:
    """Remove `//` and `/* ... */` comments without touching string literals."""
    out: list[str] = []
    i = 0
    n = len(source)

    while i < n:
        ch = source[i]

        if ch == '"':
            start = i
            i += 1
            while i < n:
                if source[i] == "\\":
                    i += 2
                    continue
                if source[i] == '"':
                    i += 1
                    break
                i += 1
            out.append(source[start:i])
            continue

        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue

        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            out.append(" ")
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def split_top_level(text: str, delimiter: str) -> list[str]:
    """Split text on a single-char delimiter outside strings, braces, and parens."""
    parts: list[str] = []
    start = 0
    depth = 0
    in_string = False
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]

        if in_string:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
        elif ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        elif ch == delimiter and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1

        i += 1

    tail = text[start:].strip()
    if tail:
        parts.append(tail)

    return parts


def parse_rust_string_literal(raw: str) -> str:
    """Decode a double-quoted Rust string literal."""
    raw = raw.strip()
    if not (raw.startswith('"') and raw.endswith('"')):
        raise ValueError(f"expected Rust string literal, got {raw!r}")

    inner = raw[1:-1]
    return inner.replace('\\"', '"').replace("\\\\", "\\")


def parse_shared_scalars(clean_source: str) -> dict[str, str]:
    """Extract `pub(crate) const NAME: f64 = EXPR;` definitions."""
    pattern = re.compile(
        r"pub\(crate\)\s+const\s+([A-Z][A-Z0-9_]*)\s*:\s*f64\s*=\s*([^;]+);"
    )
    return {m.group(1): m.group(2).strip() for m in pattern.finditer(clean_source)}


def parse_collections(clean_source: str) -> dict[str, ParsedCollection]:
    """Extract all `constant_collection! { ... }` invocations from constants.rs."""
    collections: dict[str, ParsedCollection] = {}
    invoke_re = re.compile(r"constant_collection!\s*\{")

    for match in invoke_re.finditer(clean_source):
        body_start = match.end()
        depth = 1
        in_string = False
        i = body_start
        n = len(clean_source)

        while i < n and depth > 0:
            ch = clean_source[i]
            if in_string:
                if ch == "\\":
                    i += 2
                    continue
                if ch == '"':
                    in_string = False
                i += 1
                continue

            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1

        if depth != 0:
            raise ValueError("unbalanced braces in constant_collection! invocation")

        body = clean_source[body_start : i - 1]
        statements = split_top_level(body, ";")
        if not statements:
            raise ValueError("empty constant_collection! invocation")

        header_parts = split_top_level(statements[0], ",")
        if len(header_parts) != 4:
            raise ValueError(
                f"expected 4 header items in constant_collection!, got {header_parts!r}"
            )

        _scalar, col_name, raw_source, raw_edition = header_parts
        source_url = parse_rust_string_literal(raw_source)
        edition = parse_rust_string_literal(raw_edition)

        entries: list[ParsedEntry] = []
        for stmt in statements[1:]:
            fields = split_top_level(stmt, ",")
            if len(fields) != 3:
                raise ValueError(
                    f"expected 3 comma-separated fields in {col_name} entry, got {stmt!r}"
                )

            binding, kind_raw, uncertainty_raw = fields
            binding_match = re.match(
                r"^([a-z][a-z0-9_]*)\s*:\s*([A-Z][A-Za-z0-9_]*)\s*=\s*(.+)$",
                binding,
                re.DOTALL,
            )
            if not binding_match:
                raise ValueError(f"cannot parse constant binding: {binding!r}")

            name, quantity, value_expr = (
                binding_match.group(1),
                binding_match.group(2),
                binding_match.group(3).strip(),
            )
            entries.append(
                ParsedEntry(
                    collection=col_name,
                    name=name,
                    quantity=quantity,
                    value_expr=value_expr,
                    kind=kind_raw.strip(),
                    uncertainty_expr=uncertainty_raw.strip(),
                )
            )

        if col_name in collections:
            raise ValueError(f"duplicate collection {col_name!r}")

        collections[col_name] = ParsedCollection(
            name=col_name,
            source=source_url,
            edition=edition,
            entries=entries,
        )

    return collections


_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<NUMBER>[0-9][0-9_]*(?:\.[0-9_]+)?(?:[eE][+-]?[0-9_]+)?(?:_?f64)?)
      | (?P<PATH>[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)
      | (?P<OP>[+\-*/();={}])
    )
    """,
    re.VERBOSE,
)


def tokenize_rust_expr(expr: str) -> list[tuple[str, str]]:
    """Tokenize a Rust numeric/block expression used in constants.rs."""
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(expr)

    while pos < n:
        if expr[pos].isspace():
            pos += 1
            continue

        match = _TOKEN_RE.match(expr, pos)
        if not match:
            raise ValueError(f"unexpected character in Rust expression at {expr[pos:]!r}")

        kind = match.lastgroup
        assert kind is not None
        tokens.append((kind, match.group(kind)))
        pos = match.end()

    return tokens


def parse_rust_f64_literal(token: str) -> float:
    """Parse a Rust `f64` numeric literal into an IEEE-754 Python float."""
    cleaned = token.replace("_", "")
    if cleaned.endswith("f64"):
        cleaned = cleaned[:-3]
    return float(cleaned)


class RustFloatEvaluator:
    """Recursive-descent evaluator for Rust `f64` expressions with exact left-associativity."""

    def __init__(self, tokens: list[tuple[str, str]], env: dict[str, float]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.env = dict(env)

    def peek(self) -> tuple[str, str] | None:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def consume(self, expected: str | None = None) -> tuple[str, str]:
        tok = self.peek()
        if tok is None:
            raise ValueError(f"unexpected end of expression (expected {expected!r})")
        if expected is not None and tok[1] != expected:
            raise ValueError(f"expected {expected!r}, got {tok!r}")
        self.pos += 1
        return tok

    def eval_root(self) -> float:
        tok = self.peek()
        if tok is not None and tok[1] == "{":
            val = self.eval_block()
        else:
            val = self.eval_additive()

        if self.peek() is not None:
            raise ValueError(f"trailing tokens in expression: {self.tokens[self.pos:]!r}")

        return val

    def eval_block(self) -> float:
        self.consume("{")

        while True:
            tok = self.peek()
            if tok is None:
                raise ValueError("unterminated block expression")

            if tok == ("PATH", "let"):
                self.consume("let")
                name_tok = self.consume()
                if name_tok[0] != "PATH" or "::" in name_tok[1]:
                    raise ValueError(f"invalid let binding name: {name_tok!r}")
                self.consume("=")
                value = self.eval_additive()
                self.consume(";")
                self.env[name_tok[1]] = value
                continue

            result = self.eval_additive()
            self.consume("}")
            return result

    def eval_additive(self) -> float:
        value = self.eval_multiplicative()

        while True:
            tok = self.peek()
            if tok is not None and tok[1] in ("+", "-"):
                op = self.consume()[1]
                rhs = self.eval_multiplicative()
                value = value + rhs if op == "+" else value - rhs
            else:
                break

        return value

    def eval_multiplicative(self) -> float:
        value = self.eval_unary()

        while True:
            tok = self.peek()
            if tok is not None and tok[1] in ("*", "/"):
                op = self.consume()[1]
                rhs = self.eval_unary()
                value = value * rhs if op == "*" else value / rhs
            else:
                break

        return value

    def eval_unary(self) -> float:
        tok = self.peek()
        if tok is not None and tok[1] in ("+", "-"):
            op = self.consume()[1]
            inner = self.eval_unary()
            return inner if op == "+" else -inner
        return self.eval_primary()

    def eval_primary(self) -> float:
        tok = self.peek()
        if tok is None:
            raise ValueError("unexpected end of primary expression")

        if tok[0] == "NUMBER":
            self.consume()
            return parse_rust_f64_literal(tok[1])

        if tok[0] == "PATH":
            self.consume()
            path = tok[1]
            if path in self.env:
                return self.env[path]
            raise ValueError(f"unknown constant path in expression: {path!r}")

        if tok[1] == "(":
            self.consume("(")
            value = self.eval_additive()
            self.consume(")")
            return value

        raise ValueError(f"unexpected token in primary expression: {tok!r}")


def evaluate_rust_f64(expr: str, env: dict[str, float]) -> float:
    """Evaluate a Rust float or block expression in IEEE-754 binary64."""
    tokens = tokenize_rust_expr(expr)
    return RustFloatEvaluator(tokens, env).eval_root()


# ── Audit Routines ───────────────────────────────────────────────────────────


def verify_physical_identities(
    evaluated_f64: dict[tuple[str, str], float],
) -> tuple[list[str], list[str]]:
    """Verify physical and geodetic identities in 80-digit Decimal and Rust f64."""
    errors: list[str] = []
    notes: list[str] = []

    spec_by_key = {(s.collection, s.name): s for s in EXPECTED_CONSTANTS}

    def dec(col: str, name: str) -> Decimal:
        return spec_by_key[(col, name)].value_dec

    def unc(col: str, name: str) -> Decimal:
        return spec_by_key[(col, name)].uncertainty_si

    def rel_unc(col: str, name: str) -> float:
        return float(unc(col, name) / dec(col, name))

    def f64(col: str, name: str) -> float:
        return evaluated_f64[(col, name)]

    h_d, k_d, c_d, e_d, na_d = (
        dec("si2019", "planck_constant"),
        dec("si2019", "boltzmann_constant"),
        dec("si2019", "speed_of_light"),
        dec("si2019", "elementary_charge"),
        dec("si2019", "avogadro_constant"),
    )
    hbar_d = dec("codata2022", "reduced_planck_constant")
    r_d = dec("codata2022", "molar_gas_constant")
    f_d = dec("codata2022", "faraday_constant")
    g0_d = dec("codata2022", "conductance_quantum")
    phi0_d = dec("codata2022", "magnetic_flux_quantum")
    sigma_d = dec("codata2022", "stefan_boltzmann_constant")
    b_wien_d = dec("codata2022", "wien_wavelength_displacement")
    bp_wien_d = dec("codata2022", "wien_frequency_displacement")
    eps0_d = dec("codata2022", "vacuum_permittivity")
    mu0_d = dec("codata2022", "vacuum_permeability")
    z0_d = dec("codata2022", "vacuum_impedance")
    alpha_d = dec("codata2022", "fine_structure_constant")
    a0_d = dec("codata2022", "bohr_radius")
    r_inf_d = dec("codata2022", "rydberg_constant")
    e_h_d = dec("codata2022", "hartree_energy")
    m_e_d = dec("codata2022", "electron_mass")
    m_p_d = dec("codata2022", "proton_mass")
    mu_b_d = dec("codata2022", "bohr_magneton")
    mu_n_d = dec("codata2022", "nuclear_magneton")
    wgs_a_d = dec("wgs84", "equatorial_radius")
    wgs_f_d = dec("wgs84", "flattening")
    wgs_inv_f_d = dec("wgs84", "inverse_flattening")
    wgs_b_d = dec("wgs84", "polar_radius")

    h_f, k_f, c_f, e_f, na_f = (
        f64("si2019", "planck_constant"),
        f64("si2019", "boltzmann_constant"),
        f64("si2019", "speed_of_light"),
        f64("si2019", "elementary_charge"),
        f64("si2019", "avogadro_constant"),
    )
    hbar_f = f64("codata2022", "reduced_planck_constant")
    r_f = f64("codata2022", "molar_gas_constant")
    f_f = f64("codata2022", "faraday_constant")
    g0_f = f64("codata2022", "conductance_quantum")
    phi0_f = f64("codata2022", "magnetic_flux_quantum")
    sigma_f = f64("codata2022", "stefan_boltzmann_constant")
    b_wien_f = f64("codata2022", "wien_wavelength_displacement")
    bp_wien_f = f64("codata2022", "wien_frequency_displacement")
    eps0_f = f64("codata2022", "vacuum_permittivity")
    mu0_f = f64("codata2022", "vacuum_permeability")
    z0_f = f64("codata2022", "vacuum_impedance")
    alpha_f = f64("codata2022", "fine_structure_constant")
    a0_f = f64("codata2022", "bohr_radius")
    r_inf_f = f64("codata2022", "rydberg_constant")
    e_h_f = f64("codata2022", "hartree_energy")
    m_e_f = f64("codata2022", "electron_mass")
    m_p_f = f64("codata2022", "proton_mass")
    mu_b_f = f64("codata2022", "bohr_magneton")
    mu_n_f = f64("codata2022", "nuclear_magneton")
    wgs_a_f = f64("wgs84", "equatorial_radius")
    wgs_f_f = f64("wgs84", "flattening")
    wgs_inv_f_f = f64("wgs84", "inverse_flattening")
    wgs_b_f = f64("wgs84", "polar_radius")

    x_wien_d = h_d * c_d / (k_d * b_wien_d)
    xp_wien_d = h_d * bp_wien_d / k_d
    x_wien_f = h_f * c_f / (k_f * b_wien_f)
    xp_wien_f = h_f * bp_wien_f / k_f

    # (label, dec_lhs, dec_rhs, dec_tol, f64_lhs, f64_rhs, f64_tol)
    checks: list[tuple[str, Decimal, Decimal, float, float, float, float]] = [
        (
            "eps0 * mu0 * c^2 == 1",
            eps0_d * mu0_d * c_d * c_d,
            Decimal(1),
            rel_unc("codata2022", "vacuum_permittivity")
            + rel_unc("codata2022", "vacuum_permeability"),
            eps0_f * mu0_f * c_f * c_f,
            1.0,
            rel_unc("codata2022", "vacuum_permittivity")
            + rel_unc("codata2022", "vacuum_permeability"),
        ),
        (
            "Z0 == mu0 * c",
            z0_d,
            mu0_d * c_d,
            rel_unc("codata2022", "vacuum_impedance")
            + rel_unc("codata2022", "vacuum_permeability"),
            z0_f,
            mu0_f * c_f,
            rel_unc("codata2022", "vacuum_impedance")
            + rel_unc("codata2022", "vacuum_permeability"),
        ),
        (
            "Z0 == 1 / (eps0 * c)",
            z0_d,
            Decimal(1) / (eps0_d * c_d),
            rel_unc("codata2022", "vacuum_impedance")
            + rel_unc("codata2022", "vacuum_permittivity"),
            z0_f,
            1.0 / (eps0_f * c_f),
            rel_unc("codata2022", "vacuum_impedance")
            + rel_unc("codata2022", "vacuum_permittivity"),
        ),
        (
            "R == N_A * k_B",
            r_d,
            na_d * k_d,
            1e-70,
            r_f,
            na_f * k_f,
            1e-14,
        ),
        (
            "F == N_A * e",
            f_d,
            na_d * e_d,
            1e-70,
            f_f,
            na_f * e_f,
            1e-14,
        ),
        (
            "G_0 == 2 e^2 / h",
            g0_d,
            Decimal(2) * e_d * e_d / h_d,
            1e-70,
            g0_f,
            2.0 * e_f * e_f / h_f,
            1e-14,
        ),
        (
            "Phi_0 == h / (2 e)",
            phi0_d,
            h_d / (Decimal(2) * e_d),
            1e-70,
            phi0_f,
            h_f / (2.0 * e_f),
            1e-14,
        ),
        (
            "G_0 * Phi_0 == e",
            g0_d * phi0_d,
            e_d,
            1e-70,
            g0_f * phi0_f,
            e_f,
            1e-14,
        ),
        (
            "hbar == h / (2 pi)",
            hbar_d,
            h_d / TAU_DEC,
            1e-70,
            hbar_f,
            h_f / math.tau,
            1e-14,
        ),
        (
            "alpha == e^2 / (4 pi eps0 hbar c)",
            alpha_d,
            e_d * e_d / (Decimal(4) * PI_DEC * eps0_d * hbar_d * c_d),
            rel_unc("codata2022", "fine_structure_constant")
            + rel_unc("codata2022", "vacuum_permittivity"),
            alpha_f,
            e_f * e_f / (4.0 * math.pi * eps0_f * hbar_f * c_f),
            rel_unc("codata2022", "fine_structure_constant")
            + rel_unc("codata2022", "vacuum_permittivity"),
        ),
        (
            "a_0 == hbar / (alpha m_e c)",
            a0_d,
            hbar_d / (alpha_d * m_e_d * c_d),
            rel_unc("codata2022", "bohr_radius")
            + rel_unc("codata2022", "fine_structure_constant")
            + rel_unc("codata2022", "electron_mass"),
            a0_f,
            hbar_f / (alpha_f * m_e_f * c_f),
            rel_unc("codata2022", "bohr_radius")
            + rel_unc("codata2022", "fine_structure_constant")
            + rel_unc("codata2022", "electron_mass"),
        ),
        (
            "R_inf == alpha^2 m_e c / (2 h)",
            r_inf_d,
            alpha_d * alpha_d * m_e_d * c_d / (Decimal(2) * h_d),
            rel_unc("codata2022", "rydberg_constant")
            + 2.0 * rel_unc("codata2022", "fine_structure_constant")
            + rel_unc("codata2022", "electron_mass"),
            r_inf_f,
            alpha_f * alpha_f * m_e_f * c_f / (2.0 * h_f),
            rel_unc("codata2022", "rydberg_constant")
            + 2.0 * rel_unc("codata2022", "fine_structure_constant")
            + rel_unc("codata2022", "electron_mass"),
        ),
        (
            "E_h == 2 R_inf h c",
            e_h_d,
            Decimal(2) * r_inf_d * h_d * c_d,
            rel_unc("codata2022", "hartree_energy")
            + rel_unc("codata2022", "rydberg_constant"),
            e_h_f,
            2.0 * r_inf_f * h_f * c_f,
            rel_unc("codata2022", "hartree_energy")
            + rel_unc("codata2022", "rydberg_constant"),
        ),
        (
            "mu_B == e hbar / (2 m_e)",
            mu_b_d,
            e_d * hbar_d / (Decimal(2) * m_e_d),
            rel_unc("codata2022", "bohr_magneton")
            + rel_unc("codata2022", "electron_mass"),
            mu_b_f,
            e_f * hbar_f / (2.0 * m_e_f),
            rel_unc("codata2022", "bohr_magneton")
            + rel_unc("codata2022", "electron_mass"),
        ),
        (
            "mu_N == e hbar / (2 m_p)",
            mu_n_d,
            e_d * hbar_d / (Decimal(2) * m_p_d),
            rel_unc("codata2022", "nuclear_magneton")
            + rel_unc("codata2022", "proton_mass"),
            mu_n_f,
            e_f * hbar_f / (2.0 * m_p_f),
            rel_unc("codata2022", "nuclear_magneton")
            + rel_unc("codata2022", "proton_mass"),
        ),
        (
            "sigma == 2 pi^5 k_B^4 / (15 h^3 c^2)",
            sigma_d,
            Decimal(2) * (PI_DEC**5) * (k_d**4) / (Decimal(15) * (h_d**3) * (c_d**2)),
            1e-70,
            sigma_f,
            2.0 * (math.pi**5) * (k_f**4) / (15.0 * (h_f**3) * (c_f**2)),
            1e-14,
        ),
        (
            "Wien wavelength root: x == 5(1 - exp(-x))",
            x_wien_d,
            Decimal(5) * (Decimal(1) - (-x_wien_d).exp()),
            1e-70,
            x_wien_f,
            5.0 * (1.0 - math.exp(-x_wien_f)),
            1e-14,
        ),
        (
            "Wien frequency root: x' == 3(1 - exp(-x'))",
            xp_wien_d,
            Decimal(3) * (Decimal(1) - (-xp_wien_d).exp()),
            1e-70,
            xp_wien_f,
            3.0 * (1.0 - math.exp(-xp_wien_f)),
            1e-14,
        ),
        (
            "WGS 84: f * (1/f) == 1",
            wgs_f_d * wgs_inv_f_d,
            Decimal(1),
            1e-70,
            wgs_f_f * wgs_inv_f_f,
            1.0,
            1e-14,
        ),
        (
            "WGS 84: b == a(1 - f)",
            wgs_b_d,
            wgs_a_d * (Decimal(1) - wgs_f_d),
            1e-70,
            wgs_b_f,
            wgs_a_f * (1.0 - wgs_f_f),
            1e-14,
        ),
    ]

    for label, dec_lhs, dec_rhs, dec_tol, f64_lhs, f64_rhs, f64_tol in checks:
        dec_rel = float(abs(dec_lhs - dec_rhs) / abs(dec_rhs))
        f64_rel = abs(f64_lhs - f64_rhs) / abs(f64_rhs)

        if dec_rel > dec_tol:
            errors.append(
                f"Decimal identity failed [{label}]: rel_err={dec_rel:.3e} > tol={dec_tol:.3e}"
            )
        if f64_rel > f64_tol:
            errors.append(
                f"f64 identity failed [{label}]: rel_err={f64_rel:.3e} > tol={f64_tol:.3e}"
            )

        notes.append(
            f"  OK  {label:<42s} dec_rel={dec_rel:.2e} (tol {dec_tol:.2e}) "
            f"f64_rel={f64_rel:.2e}"
        )

    return errors, notes


def audit_constants_file(
    constants_path: Path,
    *,
    strict_1ulp: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    """Parse and audit `constants.rs`. Returns (errors, warnings, summary_lines)."""
    errors: list[str] = []
    warnings: list[str] = []
    summary: list[str] = []

    raw_source = constants_path.read_text(encoding="utf-8")
    clean_source = strip_rust_comments(raw_source)

    # 1. Verify shared SI 2019 `pub(crate) const` scalars.
    parsed_shared = parse_shared_scalars(clean_source)
    eval_env: dict[str, float] = {
        "core::f64::consts::PI": math.pi,
        "core::f64::consts::TAU": math.tau,
    }

    for scalar_name, expected_dec in SHARED_SI_SCALARS.items():
        if scalar_name not in parsed_shared:
            errors.append(f"missing shared constant `pub(crate) const {scalar_name}`")
            continue

        actual_f64 = evaluate_rust_f64(parsed_shared[scalar_name], eval_env)
        expected_f64 = float(expected_dec)
        if f64_to_bits(actual_f64) != f64_to_bits(expected_f64):
            errors.append(
                f"shared constant {scalar_name} mismatch: "
                f"got {actual_f64!r}, expected {expected_f64!r}"
            )

        eval_env[f"crate::constants::{scalar_name}"] = actual_f64

    # 2. Parse all collections and verify completeness and metadata.
    parsed_collections = parse_collections(clean_source)

    expected_col_names = set(EXPECTED_COLLECTIONS.keys())
    actual_col_names = set(parsed_collections.keys())

    missing_cols = sorted(expected_col_names - actual_col_names)
    extra_cols = sorted(actual_col_names - expected_col_names)
    if missing_cols:
        errors.append(f"missing collections in constants.rs: {missing_cols}")
    if extra_cols:
        errors.append(f"unexpected collections in constants.rs: {extra_cols}")

    parsed_by_key: dict[tuple[str, str], ParsedEntry] = {}
    for col_name, col_spec in EXPECTED_COLLECTIONS.items():
        parsed_col = parsed_collections.get(col_name)
        if parsed_col is None:
            continue

        if parsed_col.source != col_spec.source:
            errors.append(
                f"collection {col_name} source mismatch: "
                f"got {parsed_col.source!r}, expected {col_spec.source!r}"
            )
        if parsed_col.edition != col_spec.edition:
            errors.append(
                f"collection {col_name} edition mismatch: "
                f"got {parsed_col.edition!r}, expected {col_spec.edition!r}"
            )

        for entry in parsed_col.entries:
            key = (col_name, entry.name)
            if key in parsed_by_key:
                errors.append(f"duplicate constant {col_name}::{entry.name}")
            parsed_by_key[key] = entry

    expected_by_key = {(spec.collection, spec.name): spec for spec in EXPECTED_CONSTANTS}

    missing_keys = sorted(set(expected_by_key.keys()) - set(parsed_by_key.keys()))
    extra_keys = sorted(set(parsed_by_key.keys()) - set(expected_by_key.keys()))
    if missing_keys:
        errors.append(f"missing constants: {missing_keys}")
    if extra_keys:
        errors.append(f"unexpected constants: {extra_keys}")

    # 3. Verify every constant's quantity type, kind, uncertainty, and numerical value.
    evaluated_f64: dict[tuple[str, str], float] = {}

    for spec in EXPECTED_CONSTANTS:
        key = (spec.collection, spec.name)
        entry = parsed_by_key.get(key)
        if entry is None:
            continue

        fq_name = f"{spec.collection}::{spec.name}"

        if entry.quantity != spec.quantity:
            errors.append(
                f"{fq_name}: quantity type mismatch: "
                f"got {entry.quantity!r}, expected {spec.quantity!r}"
            )
        if entry.kind != spec.kind:
            errors.append(
                f"{fq_name}: ConstantKind mismatch: "
                f"got {entry.kind!r}, expected {spec.kind!r}"
            )

        actual_unc = evaluate_rust_f64(entry.uncertainty_expr, eval_env)
        expected_unc = float(spec.uncertainty_si)
        if f64_to_bits(actual_unc) != f64_to_bits(expected_unc):
            errors.append(
                f"{fq_name}: standard_uncertainty_si mismatch: "
                f"got {actual_unc!r}, expected {expected_unc!r}"
            )

        actual_val = evaluate_rust_f64(entry.value_expr, eval_env)
        expected_val = float(spec.value_dec)
        evaluated_f64[key] = actual_val

        if spec.kind in ("ExactDefinition", "Conventional", "Nominal", "Measured"):
            if f64_to_bits(actual_val) != f64_to_bits(expected_val):
                errors.append(
                    f"{fq_name} ({spec.kind}): value is not bit-exact: "
                    f"got {actual_val:.17e} (0x{f64_to_bits(actual_val):016x}), "
                    f"expected {expected_val:.17e} (0x{f64_to_bits(expected_val):016x})"
                )
        elif spec.kind == "DerivedExact":
            ulps = f64_ulp_distance(actual_val, expected_val)
            allowed_ulps = 1 if strict_1ulp else spec.max_ulp

            if spec.nist_truncated_prefix is not None:
                sig_count = len(
                    spec.nist_truncated_prefix.split("e")[0].replace(".", "")
                )
                dec_prefix = decimal_significant_prefix(spec.value_dec, sig_count)
                if dec_prefix != spec.nist_truncated_prefix:
                    errors.append(
                        f"{fq_name}: internal Decimal reference prefix {dec_prefix!r} "
                        f"disagrees with NIST truncated prefix {spec.nist_truncated_prefix!r}"
                    )

            if ulps > allowed_ulps:
                errors.append(
                    f"{fq_name} (DerivedExact): {ulps} ULPs from exact Decimal "
                    f"(allowed <= {allowed_ulps}): "
                    f"got {actual_val:.17e} (0x{f64_to_bits(actual_val):016x}), "
                    f"exact f64 {expected_val:.17e} (0x{f64_to_bits(expected_val):016x})"
                )
            elif ulps > 1:
                rel_diff = abs(actual_val - expected_val) / abs(expected_val)
                warnings.append(
                    f"{fq_name}: {ulps} ULPs from correctly-rounded f64 "
                    f"(rel_diff={rel_diff:.2e}, rust=0x{f64_to_bits(actual_val):016x}, "
                    f"exact=0x{f64_to_bits(expected_val):016x}) due to multi-op f64 expression"
                )
        else:
            errors.append(f"{fq_name}: unhandled ConstantKind {spec.kind!r}")

    summary.append(
        f"Verified {len(evaluated_f64)}/{len(EXPECTED_CONSTANTS)} constants across "
        f"{len(EXPECTED_COLLECTIONS)} collections in {constants_path}"
    )

    # 4. High-precision physical & geodetic identity verification.
    if len(evaluated_f64) == len(EXPECTED_CONSTANTS):
        id_errors, id_notes = verify_physical_identities(evaluated_f64)
        errors.extend(id_errors)
        summary.append("Physical and geodetic identity checks:")
        summary.extend(id_notes)

    return errors, warnings, summary


def main(argv: list[str] | None = None) -> int:
    default_path = (
        Path(__file__).resolve().parent.parent
        / "crates"
        / "thaum-core"
        / "src"
        / "constants.rs"
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "constants_rs",
        nargs="?",
        type=Path,
        default=default_path,
        help="Path to thaum-core/src/constants.rs",
    )
    parser.add_argument(
        "--strict-1ulp",
        action="store_true",
        help="Require <= 1 ULP for every DerivedExact constant including multi-op chains",
    )
    args = parser.parse_args(argv)

    errors, warnings, summary = audit_constants_file(
        args.constants_rs,
        strict_1ulp=args.strict_1ulp,
    )

    for line in summary:
        print(line)

    if warnings:
        print("\nNotes:")
        for warning in warnings:
            print(f"  NOTE: {warning}")

    if errors:
        print("\nFAILURES:", file=sys.stderr)
        for error in errors:
            print(f"  ERROR: {error}", file=sys.stderr)
        return 1

    print("\nPASS: NIST CODATA 2022, BIPM SI 2019, WGS 84, and IAU 2015 audit succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
