//! Compressed transition-list digital bus waveforms (`wreg 1` / VCD) time-locked to typed axes.
//!
//! [`DigitalTrack`] stores fixed-width 4-state (`0`, `1`, `X`, `Z`) bus transitions in strictly
//! ascending axis order with automatic run-length deduplication, supporting $O(\log N)$ point
//! queries ([`DigitalTrack::value_at`]), zero-allocation clipped lozenge extraction
//! ([`DigitalTrack::query_segments_into`]), radix/symbolic formatting ([`DigitalFormat`]), and
//! Schmitt-trigger analog-to-digital slicing ([`DigitalTrack::from_threshold`]).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};
use core::ops::Range;

use broomstick_core::Arithmetic;
use thaum::SampleValue;

use crate::{Trace, TraceError};

const HEX_DIGITS: [u8; 16] = *b"0123456789ABCDEF";

/// Four-state IEEE 1364 / VCD logic bit value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LogicBit {
    /// Driven logic low (`'0'`).
    Zero,
    /// Driven logic high (`'1'`).
    One,
    /// Unknown or uninitialized logic state (`'X'`).
    Unknown,
    /// High-impedance / tri-state (`'Z'`).
    HighZ,
}

impl LogicBit {
    /// Convert this logic bit into its canonical uppercase VCD character (`'0'`, `'1'`, `'X'`, `'Z'`).
    #[inline]
    pub const fn to_char(self) -> char {
        match self {
            Self::Zero => '0',
            Self::One => '1',
            Self::Unknown => 'X',
            Self::HighZ => 'Z',
        }
    }

    /// Parse a single ASCII VCD logic character (`'0'`, `'1'`, `'x'`, `'X'`, `'z'`, `'Z'`).
    #[inline]
    pub const fn from_char(ch: char) -> Option<Self> {
        match ch {
            '0' => Some(Self::Zero),
            '1' => Some(Self::One),
            'x' | 'X' => Some(Self::Unknown),
            'z' | 'Z' => Some(Self::HighZ),
            _ => None,
        }
    }

    /// Returns `true` when this bit is a resolved 2-state value (`Zero` or `One`).
    #[inline]
    pub const fn is_known(self) -> bool {
        matches!(self, Self::Zero | Self::One)
    }
}

impl fmt::Display for LogicBit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_char(self.to_char())
    }
}

/// Display radix or symbolic decoder used to render [`LogicValue`] bus lozenges.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DigitalFormat {
    /// Binary representation prefixed with `"0b"` (for example `"0b1011"`, `"0b10X1"`).
    Binary,
    /// Zero-padded uppercase hexadecimal prefixed with `"0x"` (for example `"0x1A"`, `"0x1X"`).
    Hex,
    /// Unsigned decimal integer when all bits are known (`0`/`1`), falling back to [`Self::Hex`]
    /// when `X`/`Z` is present or the value exceeds `u128`.
    Unsigned,
    /// Two's-complement signed decimal integer when all bits are known (`0`/`1`), falling back to
    /// [`Self::Hex`] when `X`/`Z` is present or the value exceeds `i128`.
    Signed,
    /// Symbolic state decoder mapping unsigned codes to names (for example `[(0, "IDLE")]`),
    /// falling back to [`Self::Hex`] for unmapped or non-2-state values.
    Enum(Vec<(u64, String)>),
}

/// Fixed-width 4-state digital bus value stored in MSB-first bit order (`bits[0]` = MSB).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LogicValue {
    bits: Vec<LogicBit>,
}

impl LogicValue {
    /// Construct a bus value from MSB-first logic bits (`bits[0]` is the MSB).
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `bits` is empty.
    pub fn from_bits(bits: Vec<LogicBit>) -> Result<Self, TraceError> {
        if bits.is_empty() {
            return Err(TraceError::Shape);
        }

        Ok(Self { bits })
    }

    /// Construct a 1-bit logic value.
    #[inline]
    pub fn from_bit(bit: LogicBit) -> Self {
        Self { bits: vec![bit] }
    }

    /// Construct a `width`-bit bus value with every bit set to [`LogicBit::Unknown`].
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `width == 0`.
    pub fn all_unknown(width: usize) -> Result<Self, TraceError> {
        if width == 0 {
            return Err(TraceError::Shape);
        }

        Ok(Self {
            bits: vec![LogicBit::Unknown; width],
        })
    }

    /// Construct a `width`-bit bus value with every bit set to [`LogicBit::HighZ`].
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `width == 0`.
    pub fn all_high_z(width: usize) -> Result<Self, TraceError> {
        if width == 0 {
            return Err(TraceError::Shape);
        }

        Ok(Self {
            bits: vec![LogicBit::HighZ; width],
        })
    }

    /// Construct a `width`-bit unsigned bus value from `value` (truncating to the lowest
    /// `width` bits if `width < 64`, or zero-extending MSBs if `width > 64`).
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `width == 0`.
    pub fn from_u64(value: u64, width: usize) -> Result<Self, TraceError> {
        Self::from_u128(u128::from(value), width)
    }

    /// Construct a `width`-bit unsigned bus value from `value` (truncating to the lowest
    /// `width` bits if `width < 128`, or zero-extending MSBs if `width > 128`).
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `width == 0`.
    pub fn from_u128(value: u128, width: usize) -> Result<Self, TraceError> {
        if width == 0 {
            return Err(TraceError::Shape);
        }

        let mut bits = Vec::with_capacity(width);

        for bit_idx in (0..width).rev() {
            let bit = if bit_idx < 128 && ((value >> bit_idx) & 1) != 0 {
                LogicBit::One
            } else {
                LogicBit::Zero
            };

            bits.push(bit);
        }

        Ok(Self { bits })
    }

    /// Construct a `width`-bit two's-complement signed bus value from `value` (truncating to
    /// the lowest `width` bits if `width < 64`, or sign-extending MSBs if `width > 64`).
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `width == 0`.
    pub fn from_i64(value: i64, width: usize) -> Result<Self, TraceError> {
        if width == 0 {
            return Err(TraceError::Shape);
        }

        let raw = value as u64;
        let sign_bit = if value < 0 {
            LogicBit::One
        } else {
            LogicBit::Zero
        };

        let mut bits = Vec::with_capacity(width);

        for bit_idx in (0..width).rev() {
            let bit = if bit_idx >= 64 {
                sign_bit
            } else if ((raw >> bit_idx) & 1) != 0 {
                LogicBit::One
            } else {
                LogicBit::Zero
            };

            bits.push(bit);
        }

        Ok(Self { bits })
    }

    /// Parse a 4-state digital literal in binary (`"0b101x"`), hexadecimal (`"0x1A"`,
    /// `"0x1X"`, `"0xZ3"`), or raw bit-string (`"10XZ"`) notation. Underscores (`'_'`) are
    /// ignored as visual separators.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `input` is empty after stripping prefixes and
    /// underscores, or contains any unrecognized digit character.
    pub fn parse_str(input: &str) -> Result<Self, TraceError> {
        let trimmed = input.trim();

        if trimmed.is_empty() {
            return Err(TraceError::Shape);
        }

        if let Some(hex_body) = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
        {
            let mut bits = Vec::with_capacity(hex_body.len().saturating_mul(4));

            for ch in hex_body.chars() {
                if ch == '_' {
                    continue;
                }

                match ch {
                    '0'..='9' => {
                        let nibble = (ch as u8) - b'0';
                        push_nibble(&mut bits, nibble);
                    }
                    'a'..='f' => {
                        let nibble = (ch as u8) - b'a' + 10;
                        push_nibble(&mut bits, nibble);
                    }
                    'A'..='F' => {
                        let nibble = (ch as u8) - b'A' + 10;
                        push_nibble(&mut bits, nibble);
                    }
                    'x' | 'X' => {
                        bits.extend_from_slice(&[LogicBit::Unknown; 4]);
                    }
                    'z' | 'Z' => {
                        bits.extend_from_slice(&[LogicBit::HighZ; 4]);
                    }
                    _ => return Err(TraceError::Shape),
                }
            }

            return Self::from_bits(bits);
        }

        let bin_body = trimmed
            .strip_prefix("0b")
            .or_else(|| trimmed.strip_prefix("0B"))
            .unwrap_or(trimmed);

        let mut bits = Vec::with_capacity(bin_body.len());

        for ch in bin_body.chars() {
            if ch == '_' {
                continue;
            }

            let bit = LogicBit::from_char(ch).ok_or(TraceError::Shape)?;
            bits.push(bit);
        }

        Self::from_bits(bits)
    }

    /// Bus width in bits (always `>= 1`).
    #[inline]
    pub fn width(&self) -> usize {
        self.bits.len()
    }

    /// Borrow the underlying bits in MSB-first order (`bits()[0]` is the MSB).
    #[inline]
    pub fn bits(&self) -> &[LogicBit] {
        &self.bits
    }

    /// Return the bit at `msb_index` (`0` = MSB), or `None` if out of bounds.
    #[inline]
    pub fn bit(&self, msb_index: usize) -> Option<LogicBit> {
        self.bits.get(msb_index).copied()
    }

    /// Returns `true` if any bit in the bus value is [`LogicBit::Unknown`].
    #[inline]
    pub fn has_unknown(&self) -> bool {
        self.bits.contains(&LogicBit::Unknown)
    }

    /// Returns `true` if any bit in the bus value is [`LogicBit::HighZ`].
    #[inline]
    pub fn has_high_z(&self) -> bool {
        self.bits.contains(&LogicBit::HighZ)
    }

    /// Returns `true` if every bit is a known 2-state value (`Zero` or `One`).
    #[inline]
    pub fn is_fully_known(&self) -> bool {
        self.bits.iter().all(|b| b.is_known())
    }

    /// Decode this bus value as an unsigned `u128` when all bits are known (`0`/`1`) and fit
    /// within 128 bits, or `None` otherwise.
    pub fn as_u128(&self) -> Option<u128> {
        if !self.is_fully_known() {
            return None;
        }

        let width = self.bits.len();

        if width > 128 && self.bits[..(width - 128)].contains(&LogicBit::One) {
            return None;
        }

        let low_start = width.saturating_sub(128);
        let mut acc = 0u128;

        for &bit in &self.bits[low_start..] {
            acc = (acc << 1) | u128::from(bit == LogicBit::One);
        }

        Some(acc)
    }

    /// Decode this bus value as a sign-extended two's-complement `i128` when all bits are
    /// known (`0`/`1`) and representable in `i128`, or `None` otherwise.
    pub fn as_i128_signed(&self) -> Option<i128> {
        if !self.is_fully_known() {
            return None;
        }

        let width = self.bits.len();

        if width == 0 {
            return None;
        }

        if width > 128 {
            let sign_bit = self.bits[0];

            if self.bits[..(width - 127)].iter().any(|&b| b != sign_bit) {
                return None;
            }

            let mut raw = 0u128;

            for &bit in &self.bits[(width - 128)..] {
                raw = (raw << 1) | u128::from(bit == LogicBit::One);
            }

            return Some(raw as i128);
        }

        let mut raw = 0u128;

        for &bit in &self.bits {
            raw = (raw << 1) | u128::from(bit == LogicBit::One);
        }

        let shift = 128 - width;

        Some(((raw << shift) as i128) >> shift)
    }

    /// Format this bus value using the requested [`DigitalFormat`].
    pub fn format_with(&self, fmt: &DigitalFormat) -> String {
        match fmt {
            DigitalFormat::Binary => self.format_binary(),
            DigitalFormat::Hex => self.format_hex(),
            DigitalFormat::Unsigned => match self.as_u128() {
                Some(val) => format!("{val}"),
                None => self.format_hex(),
            },
            DigitalFormat::Signed => match self.as_i128_signed() {
                Some(val) => format!("{val}"),
                None => self.format_hex(),
            },
            DigitalFormat::Enum(entries) => {
                if let Some(val) = self.as_u128()
                    && let Ok(code) = u64::try_from(val)
                    && let Some((_, label)) = entries.iter().find(|(k, _)| *k == code)
                {
                    return label.clone();
                }

                self.format_hex()
            }
        }
    }

    fn format_binary(&self) -> String {
        let mut out = String::with_capacity(2 + self.bits.len());
        out.push_str("0b");

        for &bit in &self.bits {
            out.push(bit.to_char());
        }

        out
    }

    fn format_hex(&self) -> String {
        let width = self.bits.len();
        let nibble_count = width.div_ceil(4);
        let mut out = String::with_capacity(2 + nibble_count);
        out.push_str("0x");

        let first_len = match width % 4 {
            0 => 4,
            rem => rem,
        };

        let mut pos = 0usize;

        for nibble_idx in 0..nibble_count {
            let len = if nibble_idx == 0 { first_len } else { 4 };
            let chunk = &self.bits[pos..(pos + len)];
            pos += len;

            let mut has_x = false;
            let mut has_z = false;
            let mut val = 0u8;

            for &bit in chunk {
                match bit {
                    LogicBit::Zero => val <<= 1,
                    LogicBit::One => val = (val << 1) | 1,
                    LogicBit::Unknown => has_x = true,
                    LogicBit::HighZ => has_z = true,
                }
            }

            let ch = if has_x {
                'X'
            } else if has_z {
                'Z'
            } else {
                HEX_DIGITS[usize::from(val)] as char
            };

            out.push(ch);
        }

        out
    }
}

impl fmt::Display for LogicValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("0b")?;

        for &bit in &self.bits {
            f.write_char(bit.to_char())?;
        }

        Ok(())
    }
}

fn push_nibble(bits: &mut Vec<LogicBit>, nibble: u8) {
    for shift in (0..4).rev() {
        let bit = if ((nibble >> shift) & 1) != 0 {
            LogicBit::One
        } else {
            LogicBit::Zero
        };

        bits.push(bit);
    }
}

/// A single timestamped bus state change inside a [`DigitalTrack`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DigitalTransition<X> {
    /// Axis coordinate at which `value` becomes active.
    pub time: X,
    /// Logic value held from `time` until the following transition (or `domain_end`).
    pub value: LogicValue,
}

impl<X> DigitalTransition<X> {
    /// Construct a [`DigitalTransition`] pairing `time` with `value`.
    #[inline]
    pub const fn new(time: X, value: LogicValue) -> Self {
        Self { time, value }
    }
}

/// Owned digital bus lozenge spanning `[start, end)` with constant logic state `value`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DigitalSegment<X> {
    /// Inclusive start axis coordinate of this lozenge.
    pub start: X,
    /// End axis coordinate of this lozenge.
    pub end: X,
    /// Constant logic value held across `[start, end)`.
    pub value: LogicValue,
}

impl<X> DigitalSegment<X> {
    /// Construct a [`DigitalSegment`] spanning `[start, end)` with constant `value`.
    #[inline]
    pub const fn new(start: X, end: X, value: LogicValue) -> Self {
        Self { start, end, value }
    }
}

/// Compressed transition-list digital bus waveform time-locked to a typed independent axis `X`.
///
/// Consecutive identical [`LogicValue`] entries are run-length compressed during construction,
/// enabling $O(\log N)$ point queries via [`Self::value_at`] and zero-allocation viewport
/// lozenge clipping via [`Self::query_segments_into`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DigitalTrack<X> {
    name: String,
    width: usize,
    domain_end: X,
    transitions: Vec<DigitalTransition<X>>,
}

fn interpolate_crossing_x(x0: f64, x1: f64, y0: f64, y1: f64, target: f64) -> f64 {
    let h = x1 - x0;
    let dy = y1 - y0;
    let alpha = (target - y0) / dy;

    let x = if alpha <= 0.5 {
        Arithmetic::mul_add(alpha, h, x0)
    } else {
        let beta = (y1 - target) / dy;
        Arithmetic::mul_add(-beta, h, x1)
    };

    x.clamp(x0, x1)
}

impl<X: SampleValue> DigitalTrack<X> {
    /// Construct and validate a compressed digital bus track over `[transitions[0].time, domain_end]`.
    ///
    /// Transition times must be finite, strictly increasing, and `<= domain_end`, and every
    /// transition must have bit width equal to `width`. Consecutive transitions carrying an
    /// identical [`LogicValue`] are automatically run-length deduplicated.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::Shape`] if `width == 0` or any transition's bit width differs
    /// from `width`; [`TraceError::TooFewKnots`] if `transitions` is empty;
    /// [`TraceError::NonFinite`] if `domain_end` is non-finite; [`TraceError::NonFiniteKnot`]
    /// if any transition time is non-finite; [`TraceError::NonIncreasing`] if transition times
    /// are not strictly ascending; [`TraceError::Outside`] if `domain_end` precedes the final
    /// transition; or [`TraceError::AxisTooWide`] if `domain_end - transitions[0].time` overflows.
    pub fn new(
        name: impl Into<String>,
        width: usize,
        transitions: Vec<DigitalTransition<X>>,
        domain_end: X,
    ) -> Result<Self, TraceError> {
        if width == 0 {
            return Err(TraceError::Shape);
        }

        if transitions.is_empty() {
            return Err(TraceError::TooFewKnots { axis: 0, count: 0 });
        }

        let end_v = domain_end.sample_value();

        if !end_v.is_finite() {
            return Err(TraceError::NonFinite);
        }

        let first_t = transitions[0].time.sample_value();

        if !first_t.is_finite() {
            return Err(TraceError::NonFiniteKnot { axis: 0, index: 0 });
        }

        if transitions[0].value.width() != width {
            return Err(TraceError::Shape);
        }

        let mut prev_t = first_t;

        for (index, tr) in transitions.iter().enumerate().skip(1) {
            let tv = tr.time.sample_value();

            if !tv.is_finite() {
                return Err(TraceError::NonFiniteKnot { axis: 0, index });
            }

            if tr.value.width() != width {
                return Err(TraceError::Shape);
            }

            if tv <= prev_t {
                return Err(TraceError::NonIncreasing { axis: 0, index });
            }

            prev_t = tv;
        }

        if end_v < prev_t {
            return Err(TraceError::Outside);
        }

        if !(end_v - first_t).is_finite() {
            return Err(TraceError::AxisTooWide { axis: 0 });
        }

        let mut compressed = Vec::with_capacity(transitions.len());

        for tr in transitions {
            if compressed
                .last()
                .is_some_and(|prev: &DigitalTransition<X>| prev.value == tr.value)
            {
                continue;
            }

            compressed.push(tr);
        }

        Ok(Self {
            name: name.into(),
            width,
            domain_end,
            transitions: compressed,
        })
    }

    /// Slice an analog [`Trace`] into a 1-bit [`DigitalTrack`] using a dual-threshold
    /// Schmitt-trigger comparator (`low_threshold <= high_threshold`).
    ///
    /// Samples starting strictly inside `(low_threshold, high_threshold)` begin in
    /// [`LogicBit::Unknown`] until crossing either threshold. Subsequent rising crossings of
    /// `high_threshold` switch to [`LogicBit::One`] and falling crossings of `low_threshold`
    /// switch to [`LogicBit::Zero`] at the linearly interpolated crossing time, suppressing
    /// bounce inside the hysteresis band.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::NonFinite`] if either threshold is non-finite, or
    /// [`TraceError::Outside`] if `low_threshold > high_threshold`.
    pub fn from_threshold<Y, A, B>(
        name: impl Into<String>,
        analog: &Trace<X, Y, A, B>,
        low_threshold: Y,
        high_threshold: Y,
    ) -> Result<Self, TraceError>
    where
        Y: SampleValue,
        A: AsRef<[X]>,
        B: AsRef<[Y]>,
    {
        let lo_v = low_threshold.sample_value();
        let hi_v = high_threshold.sample_value();

        if !lo_v.is_finite() || !hi_v.is_finite() {
            return Err(TraceError::NonFinite);
        }

        if lo_v > hi_v {
            return Err(TraceError::Outside);
        }

        let xs = analog.axis();
        let ys = analog.values();
        let n = xs.len();

        let y0 = ys[0].sample_value();
        let mut cur_bit = if y0 >= hi_v {
            LogicBit::One
        } else if y0 <= lo_v {
            LogicBit::Zero
        } else {
            LogicBit::Unknown
        };

        let mut transitions = vec![DigitalTransition {
            time: xs[0],
            value: LogicValue::from_bit(cur_bit),
        }];

        let mut prev_t = xs[0].sample_value();

        for i in 0..(n - 1) {
            let a = ys[i].sample_value();
            let b = ys[i + 1].sample_value();

            let next_bit = if b >= hi_v {
                if cur_bit != LogicBit::One {
                    Some((LogicBit::One, hi_v))
                } else {
                    None
                }
            } else if (lo_v < hi_v && b <= lo_v) || (lo_v == hi_v && b < lo_v) {
                if cur_bit != LogicBit::Zero {
                    Some((LogicBit::Zero, lo_v))
                } else {
                    None
                }
            } else {
                None
            };

            if let Some((target_bit, thresh)) = next_bit {
                let x0 = xs[i].sample_value();
                let x1 = xs[i + 1].sample_value();

                let t_cross = if b != a {
                    let raw = interpolate_crossing_x(x0, x1, a, b, thresh);
                    let candidate = X::try_from_sample(raw).unwrap_or(xs[i + 1]);

                    if candidate.sample_value() > prev_t {
                        candidate
                    } else {
                        xs[i + 1]
                    }
                } else {
                    xs[i + 1]
                };

                prev_t = t_cross.sample_value();
                cur_bit = target_bit;
                transitions.push(DigitalTransition {
                    time: t_cross,
                    value: LogicValue::from_bit(cur_bit),
                });
            }
        }

        let domain_end = xs[n - 1];

        Ok(Self {
            name: name.into(),
            width: 1,
            domain_end,
            transitions,
        })
    }

    /// Signal or bus name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Bus width in bits (always `>= 1`).
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Number of compressed transitions stored in this track (always `>= 1`).
    #[inline]
    pub fn len(&self) -> usize {
        self.transitions.len()
    }

    /// Always `false` for a valid track.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.transitions.is_empty()
    }

    /// Inclusive `(start, end)` axis domain covered by this track.
    #[inline]
    pub fn domain(&self) -> (X, X) {
        (self.transitions[0].time, self.domain_end)
    }

    /// Borrow the run-length compressed transition slice.
    #[inline]
    pub fn transitions(&self) -> &[DigitalTransition<X>] {
        &self.transitions
    }

    /// Look up the active [`LogicValue`] at `time` in $O(\log N)$ time with zero heap
    /// allocations, returning `None` if `time` is non-finite or outside [`Self::domain`].
    pub fn value_at(&self, time: X) -> Option<&LogicValue> {
        let t = time.sample_value();

        if !t.is_finite() {
            return None;
        }

        let t_start = self.transitions[0].time.sample_value();
        let t_end = self.domain_end.sample_value();

        if t < t_start || t > t_end {
            return None;
        }

        let next_idx = self
            .transitions
            .partition_point(|tr| tr.time.sample_value() <= t);

        Some(&self.transitions[next_idx - 1].value)
    }

    /// Compute the exact index range of transitions visible inside `[x_min, x_max]` in
    /// $O(\log N)$ time with zero heap allocations, including the active state entering `x_min`.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::NonFinite`] if `x_min` or `x_max` is non-finite, or
    /// [`TraceError::Outside`] if `x_min > x_max`.
    pub fn query_window_indices(&self, x_min: X, x_max: X) -> Result<Range<usize>, TraceError> {
        let lo = x_min.sample_value();
        let hi = x_max.sample_value();

        if !lo.is_finite() || !hi.is_finite() {
            return Err(TraceError::NonFinite);
        }

        if lo > hi {
            return Err(TraceError::Outside);
        }

        let t_start = self.transitions[0].time.sample_value();
        let t_end = self.domain_end.sample_value();

        if hi < t_start || lo > t_end {
            return Ok(0..0);
        }

        if lo == hi {
            let next_idx = self
                .transitions
                .partition_point(|tr| tr.time.sample_value() <= lo);
            let idx = next_idx - 1;

            return Ok(idx..(idx + 1));
        }

        let eff_hi = hi.min(t_end);

        if lo >= eff_hi || eff_hi <= t_start {
            return Ok(0..0);
        }

        let start = if lo <= t_start {
            0
        } else {
            self.transitions
                .partition_point(|tr| tr.time.sample_value() <= lo)
                .saturating_sub(1)
        };

        let end = self
            .transitions
            .partition_point(|tr| tr.time.sample_value() < eff_hi);

        if start >= end {
            return Ok(0..0);
        }

        Ok(start..end)
    }

    /// Write viewport-clipped bus lozenge tuples `(seg_start, seg_end, &value)` covering
    /// `[x_min, x_max]` directly into caller scratch storage with zero heap allocations.
    ///
    /// The first emitted segment's start is clamped to `x_min` (when the active state began
    /// before `x_min`) and the last emitted segment's end is clamped to `x_max` (when it
    /// extends past `x_max`). Validation runs before any writes, leaving `out` untouched on error.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::NonFinite`] if `x_min` or `x_max` is non-finite,
    /// [`TraceError::Outside`] if `x_min > x_max`, or [`TraceError::SampleCount`] if
    /// `out.len()` is smaller than the number of visible segments.
    pub fn query_segments_into<'a>(
        &'a self,
        x_min: X,
        x_max: X,
        out: &mut [(X, X, &'a LogicValue)],
    ) -> Result<usize, TraceError> {
        let range = self.query_window_indices(x_min, x_max)?;
        let count = range.len();

        if out.len() < count {
            return Err(TraceError::SampleCount {
                expected: count,
                actual: out.len(),
            });
        }

        if count == 0 {
            return Ok(0);
        }

        let lo = x_min.sample_value();
        let hi = x_max.sample_value();
        let len = self.transitions.len();

        for (slot, idx) in out[..count].iter_mut().zip(range) {
            let raw_start = self.transitions[idx].time;
            let raw_end = if idx + 1 < len {
                self.transitions[idx + 1].time
            } else {
                self.domain_end
            };

            let seg_start = if raw_start.sample_value() < lo {
                x_min
            } else {
                raw_start
            };
            let seg_end = if raw_end.sample_value() > hi {
                x_max
            } else {
                raw_end
            };

            *slot = (seg_start, seg_end, &self.transitions[idx].value);
        }

        Ok(count)
    }

    /// Convenience wrapper that collects viewport-clipped owned [`DigitalSegment`] lozenges
    /// across `[x_min, x_max]`.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::NonFinite`] if `x_min` or `x_max` is non-finite, or
    /// [`TraceError::Outside`] if `x_min > x_max`.
    pub fn query_segments(&self, x_min: X, x_max: X) -> Result<Vec<DigitalSegment<X>>, TraceError> {
        let range = self.query_window_indices(x_min, x_max)?;
        let count = range.len();

        if count == 0 {
            return Ok(Vec::new());
        }

        let lo = x_min.sample_value();
        let hi = x_max.sample_value();
        let len = self.transitions.len();
        let mut out = Vec::with_capacity(count);

        for idx in range {
            let raw_start = self.transitions[idx].time;
            let raw_end = if idx + 1 < len {
                self.transitions[idx + 1].time
            } else {
                self.domain_end
            };

            let start = if raw_start.sample_value() < lo {
                x_min
            } else {
                raw_start
            };
            let end = if raw_end.sample_value() > hi {
                x_max
            } else {
                raw_end
            };

            out.push(DigitalSegment {
                start,
                end,
                value: self.transitions[idx].value.clone(),
            });
        }

        Ok(out)
    }

    /// Iterate over every `(start, end, &value)` bus lozenge across the full track domain
    /// without allocating.
    pub fn segments(&self) -> impl ExactSizeIterator<Item = (X, X, &LogicValue)> + '_ {
        let len = self.transitions.len();

        (0..len).map(move |idx| {
            let start = self.transitions[idx].time;
            let end = if idx + 1 < len {
                self.transitions[idx + 1].time
            } else {
                self.domain_end
            };

            (start, end, &self.transitions[idx].value)
        })
    }
}
