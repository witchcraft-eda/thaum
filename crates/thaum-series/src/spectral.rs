//! Strongly typed spectral analysis backed by `furrier`.
//!
//! Operates directly on uniform time-domain [`Trace`] waveforms, deriving the sample rate
//! from the time axis and returning physically typed spectra ([`Spectrum`]), one-sided
//! power spectral densities ([`VoltagePsd`] / [`CurrentPsd`]), amplitude spectral densities
//! ([`VoltageNoiseDensity`] / [`CurrentNoiseDensity`]), spectrograms ([`TypedStft`]), and
//! IEEE-1241 tone metrics ([`TypedToneMetrics`]).
//!
//! # Example
//!
//! ```
//! use thaum::f64::*;
//! use thaum_series::Trace;
//! use thaum_series::spectral::{WelchOptions, welch_asd, welch_psd};
//! use thaum_signals::{VoltageNoiseDensity, VoltagePsd};
//!
//! let times: Vec<Time> = (0..64).map(|i| (i as f64 / 1000.0) * second).collect();
//! let volts: Vec<Voltage> = vec![1.0 * volt; 64];
//! let trace = Trace::new(times, volts).unwrap();
//! let psd: Trace<Frequency, VoltagePsd> = welch_psd(&trace, WelchOptions::new(32)).unwrap();
//! let asd: Trace<Frequency, VoltageNoiseDensity> =
//!     welch_asd(&trace, WelchOptions::new(32)).unwrap();
//! assert_eq!(psd.len(), asd.len());
//! ```
//!
//! # Compile-time safety
//!
//! Power spectral density (`V²/Hz`, `A²/Hz`) and amplitude spectral density (`V/√Hz`, `A/√Hz`)
//! are distinct types and cannot be silently confused:
//!
//! ```compile_fail
//! use thaum::f64::*;
//! use thaum_series::Trace;
//! use thaum_series::spectral::{WelchOptions, welch_psd};
//! use thaum_signals::VoltageNoiseDensity;
//!
//! let times: Vec<Time> = (0..64).map(|i| (i as f64 / 1000.0) * second).collect();
//! let volts: Vec<Voltage> = vec![1.0 * volt; 64];
//! let trace = Trace::new(times, volts).unwrap();
//! let _wrong: Trace<Frequency, VoltageNoiseDensity> =
//!     welch_psd(&trace, WelchOptions::new(32)).unwrap();
//! ```

use alloc::vec::Vec;

use furrier::spectral::{SpectrumScaling, SpectrumSides, StftPlan};
use thaum::f64::{Current, Frequency, Time, Voltage};
use thaum::{Complex, Coordinate, SampleValue};
use thaum_signals::{
    CurrentNoiseDensity, CurrentPsd, Dbc, Decibel, LogError, NoiseError, VoltageNoiseDensity,
    VoltagePsd,
};

use crate::{Trace, TraceError};

pub use furrier::spectral::{Detrend, StftOptions, ToneMetricsOptions, WelchOptions, Window};

const UNIFORM_AXIS_REL_TOL: f64 = 1e-6;

/// Errors returned by typed spectral analysis routines.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SpectralError {
    /// The time axis does not have uniform sample spacing within tolerance (`1e-6` relative).
    #[error("spectral transform requires a uniformly spaced time axis")]
    NonUniformAxis,
    /// The sample spacing or sample rate is not finite and strictly positive.
    #[error("sample spacing and sample rate must be finite and strictly positive")]
    InvalidSpacing,
    /// The input contains too few samples for the requested transform.
    #[error("input contains too few samples for spectral analysis")]
    TooShort,
    /// An input sample, coordinate, or computed spectral value is not finite.
    #[error("non-finite value encountered during spectral analysis")]
    NonFinite,
    /// Underlying FFT plan or execution error from `furrier`.
    #[error(transparent)]
    Fft(#[from] furrier::FftError),
    /// Underlying spectral estimation error from `furrier`.
    #[error(transparent)]
    Spectral(#[from] furrier::spectral::SpectralError),
    /// Failed to construct a validated output [`Trace`].
    #[error(transparent)]
    Trace(#[from] TraceError),
    /// Failed to construct a typed noise spectral density or PSD value.
    #[error(transparent)]
    Noise(#[from] NoiseError),
    /// Failed to construct a typed logarithmic level.
    #[error(transparent)]
    Log(#[from] LogError),
}

/// Complex frequency spectrum paired with typed [`Frequency`] bin coordinates and sample rate.
#[derive(Clone, Debug, PartialEq)]
pub struct Spectrum<Y> {
    frequencies: Vec<Frequency>,
    bins: Vec<Complex<Y>>,
    sample_rate: Frequency,
    fft_len: usize,
}

impl<Y> Spectrum<Y> {
    /// Borrow the bin frequencies corresponding to [`Self::bins`].
    #[must_use]
    #[inline]
    pub fn frequencies(&self) -> &[Frequency] {
        &self.frequencies
    }

    /// Borrow the complex spectral bin values.
    #[must_use]
    #[inline]
    pub fn bins(&self) -> &[Complex<Y>] {
        &self.bins
    }

    /// Number of frequency bins stored in this spectrum.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.bins.len()
    }

    /// Returns `true` if this spectrum contains no bins.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bins.is_empty()
    }

    /// Sampling frequency `fs = 1 / dt` of the source waveform.
    #[must_use]
    #[inline]
    pub fn sample_rate(&self) -> Frequency {
        self.sample_rate
    }

    /// Nominal frequency bin spacing `df = fs / N`.
    #[must_use]
    #[inline]
    pub fn frequency_resolution(&self) -> Frequency {
        if self.fft_len == 0 {
            return Frequency::from_si(0.0);
        }

        Frequency::from_si(self.sample_rate.into_si() / (self.fft_len as f64))
    }
}

impl<Y: Coordinate<Scalar = f64>> Spectrum<Y> {
    /// Return the Euclidean magnitude `|X[k]|` of each complex bin in the same physical unit `Y`.
    #[must_use]
    pub fn magnitudes(&self) -> Vec<Y> {
        self.bins
            .iter()
            .map(|bin| Y::from_si(bin.re.into_si().hypot(bin.im.into_si())))
            .collect()
    }

    /// Return the [`Frequency`] of the bin with the largest magnitude, or `None` if empty.
    #[must_use]
    pub fn peak_frequency(&self) -> Option<Frequency> {
        let mut best_idx = None;
        let mut best_mag = f64::NEG_INFINITY;

        for (i, bin) in self.bins.iter().enumerate() {
            let mag = bin.re.into_si().hypot(bin.im.into_si());

            if mag > best_mag {
                best_mag = mag;
                best_idx = Some(i);
            }
        }

        best_idx.map(|i| self.frequencies[i])
    }
}

mod sealed {
    use thaum::f64::{Current, Voltage};

    pub trait Sealed {}

    impl Sealed for Voltage {}
    impl Sealed for Current {}
}

/// Sealed trait mapping electrical signal quantities to their strongly typed power spectral
/// density (`Psd`) and amplitude spectral density (`Asd`) companions.
///
/// Implemented for [`Voltage`] (`VoltagePsd` / `VoltageNoiseDensity`) and [`Current`]
/// (`CurrentPsd` / `CurrentNoiseDensity`).
pub trait SpectralQuantity: sealed::Sealed + Coordinate<Scalar = f64> {
    /// Strongly typed power spectral density (`V²/Hz` or `A²/Hz`).
    type Psd: SampleValue;

    /// Strongly typed amplitude spectral density (`V/√Hz` or `A/√Hz`).
    type Asd: SampleValue;

    /// Construct a validated power spectral density sample from a canonical SI value.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError`] if `value` is negative or non-finite.
    fn try_psd_from_si(value: f64) -> Result<Self::Psd, NoiseError>;

    /// Construct a validated amplitude spectral density sample as the square root of a
    /// canonical SI power spectral density value.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError`] if `psd_value` is negative or non-finite.
    fn try_asd_from_psd_si(psd_value: f64) -> Result<Self::Asd, NoiseError>;
}

impl SpectralQuantity for Voltage {
    type Psd = VoltagePsd;
    type Asd = VoltageNoiseDensity;

    fn try_psd_from_si(value: f64) -> Result<Self::Psd, NoiseError> {
        VoltagePsd::try_from_v2_per_hz(value)
    }

    fn try_asd_from_psd_si(psd_value: f64) -> Result<Self::Asd, NoiseError> {
        VoltageNoiseDensity::try_from_psd_v2_per_hz(psd_value)
    }
}

impl SpectralQuantity for Current {
    type Psd = CurrentPsd;
    type Asd = CurrentNoiseDensity;

    fn try_psd_from_si(value: f64) -> Result<Self::Psd, NoiseError> {
        CurrentPsd::try_from_a2_per_hz(value)
    }

    fn try_asd_from_psd_si(psd_value: f64) -> Result<Self::Asd, NoiseError> {
        CurrentNoiseDensity::try_from_psd_a2_per_hz(psd_value)
    }
}

/// Strongly typed Short-Time Fourier Transform (STFT) spectrogram produced by [`stft`].
#[derive(Clone, Debug, PartialEq)]
pub struct TypedStft<Y> {
    frequencies: Vec<Frequency>,
    times: Vec<Time>,
    frames: Vec<Complex<Y>>,
    num_frames: usize,
    freq_bins: usize,
    signal_len: usize,
}

impl<Y> TypedStft<Y> {
    /// Non-negative bin frequencies (length [`Self::freq_bins`]).
    #[must_use]
    #[inline]
    pub fn frequencies(&self) -> &[Frequency] {
        &self.frequencies
    }

    /// Center timestamp of each STFT frame, shifted by the source trace's starting time.
    #[must_use]
    #[inline]
    pub fn times(&self) -> &[Time] {
        &self.times
    }

    /// Borrow the complex spectrum of frame `idx` (`0 <= idx < self.num_frames()`).
    #[must_use]
    #[inline]
    pub fn frame(&self, idx: usize) -> &[Complex<Y>] {
        let start = idx * self.freq_bins;
        &self.frames[start..start + self.freq_bins]
    }

    /// Number of time frames in the spectrogram.
    #[must_use]
    #[inline]
    pub fn num_frames(&self) -> usize {
        self.num_frames
    }

    /// Number of one-sided frequency bins per frame (`nfft / 2 + 1`).
    #[must_use]
    #[inline]
    pub fn freq_bins(&self) -> usize {
        self.freq_bins
    }

    /// Original time-domain signal length in samples.
    #[must_use]
    #[inline]
    pub fn signal_len(&self) -> usize {
        self.signal_len
    }
}

/// Strongly typed IEEE-1241 RF / ADC single-tone spectral performance metrics produced by
/// [`analyze_tone_spectrum`].
#[derive(Clone, Debug, PartialEq)]
pub struct TypedToneMetrics {
    /// Sub-bin refined fundamental tone frequency.
    pub fundamental_frequency: Frequency,
    /// Signal-to-noise ratio in decibels (`dB`), excluding DC, fundamental, and tracked harmonics.
    pub snr: Decibel,
    /// Total harmonic distortion relative to the fundamental (`dBc`).
    pub thd: Dbc,
    /// Signal-to-noise-and-distortion ratio in decibels (`dB`).
    pub sinad: Decibel,
    /// Spurious-free dynamic range relative to the fundamental peak (`dBc`).
    pub sfdr: Dbc,
    /// Effective number of bits: `(SINAD_dB - 1.7609) / 6.0206`.
    pub enob: f64,
    /// Frequency of the largest non-DC, non-fundamental spur inside the analysis band.
    pub worst_spur_frequency: Frequency,
    /// Carrier-relative level of the largest spur (`dBc`, equal to `-sfdr`).
    pub worst_spur_level: Dbc,
    /// Alias-folded frequencies of tracked harmonics (`2..=num_harmonics`).
    pub harmonic_frequencies: Vec<Frequency>,
    /// Individual tracked harmonic levels in `dBc` (`harmonic_levels[0]` is the 2nd harmonic).
    pub harmonic_levels: Vec<Dbc>,
}

fn uniform_sample_rate(axis: &[Time]) -> Result<Frequency, SpectralError> {
    if axis.len() < 2 {
        return Err(SpectralError::TooShort);
    }

    let t0 = axis[0].into_si();
    let t1 = axis[1].into_si();

    if !t0.is_finite() || !t1.is_finite() {
        return Err(SpectralError::NonFinite);
    }

    let dt = t1 - t0;

    if !dt.is_finite() || dt <= 0.0 {
        return Err(SpectralError::InvalidSpacing);
    }

    let fs = 1.0 / dt;

    if !fs.is_finite() || fs <= 0.0 {
        return Err(SpectralError::InvalidSpacing);
    }

    let tol = UNIFORM_AXIS_REL_TOL * dt;

    for pair in axis.windows(2).skip(1) {
        let a = pair[0].into_si();
        let b = pair[1].into_si();

        if !a.is_finite() || !b.is_finite() {
            return Err(SpectralError::NonFinite);
        }

        let step = b - a;

        if !step.is_finite() || step <= 0.0 {
            return Err(SpectralError::InvalidSpacing);
        }

        if (step - dt).abs() > tol {
            return Err(SpectralError::NonUniformAxis);
        }
    }

    Ok(Frequency::from_si(fs))
}

fn extract_finite_si<Y: Coordinate<Scalar = f64>>(values: &[Y]) -> Result<Vec<f64>, SpectralError> {
    let mut out = Vec::with_capacity(values.len());

    for &y in values {
        let v = y.into_si();

        if !v.is_finite() {
            return Err(SpectralError::NonFinite);
        }

        out.push(v);
    }

    Ok(out)
}

fn map_complex_bins<Y: Coordinate<Scalar = f64>>(
    raw_bins: Vec<Complex<f64>>,
) -> Result<Vec<Complex<Y>>, SpectralError> {
    let mut bins = Vec::with_capacity(raw_bins.len());

    for z in raw_bins {
        if !z.re.is_finite() || !z.im.is_finite() {
            return Err(SpectralError::NonFinite);
        }

        bins.push(z.map(Y::from_si));
    }

    Ok(bins)
}

/// Compute the one-sided real-to-complex FFT of a uniformly sampled real time-domain [`Trace`].
///
/// # Errors
///
/// Returns [`SpectralError::TooShort`], [`SpectralError::InvalidSpacing`],
/// [`SpectralError::NonUniformAxis`], or [`SpectralError::NonFinite`] if the time axis or
/// samples fail validation, or [`SpectralError::Fft`] if the underlying transform fails.
pub fn rfft<Y, A, B>(trace: &Trace<Time, Y, A, B>) -> Result<Spectrum<Y>, SpectralError>
where
    Y: Coordinate<Scalar = f64>,
    A: AsRef<[Time]>,
    B: AsRef<[Y]>,
{
    let sample_rate = uniform_sample_rate(trace.axis())?;
    let samples = extract_finite_si(trace.values())?;

    let raw_bins = furrier::rfft(&samples)?;
    let raw_freqs = furrier::rfftfreq_hz(samples.len(), sample_rate.into_si())?;

    let frequencies = raw_freqs.into_iter().map(Frequency::from_si).collect();
    let bins = map_complex_bins(raw_bins)?;

    Ok(Spectrum {
        frequencies,
        bins,
        sample_rate,
        fft_len: samples.len(),
    })
}

/// Compute the two-sided complex DFT of a uniformly sampled real time-domain [`Trace`].
///
/// # Errors
///
/// Returns [`SpectralError::TooShort`], [`SpectralError::InvalidSpacing`],
/// [`SpectralError::NonUniformAxis`], or [`SpectralError::NonFinite`] if the time axis or
/// samples fail validation, or [`SpectralError::Fft`] if the underlying transform fails.
pub fn fft<Y, A, B>(trace: &Trace<Time, Y, A, B>) -> Result<Spectrum<Y>, SpectralError>
where
    Y: Coordinate<Scalar = f64>,
    A: AsRef<[Time]>,
    B: AsRef<[Y]>,
{
    let sample_rate = uniform_sample_rate(trace.axis())?;
    let mut input = Vec::with_capacity(trace.len());

    for &y in trace.values() {
        let v = y.into_si();

        if !v.is_finite() {
            return Err(SpectralError::NonFinite);
        }

        input.push(Complex::new(v, 0.0));
    }

    let raw_bins = furrier::fft(&input)?;
    let raw_freqs = furrier::fftfreq_hz(input.len(), sample_rate.into_si())?;

    let frequencies = raw_freqs.into_iter().map(Frequency::from_si).collect();
    let bins = map_complex_bins(raw_bins)?;

    Ok(Spectrum {
        frequencies,
        bins,
        sample_rate,
        fft_len: input.len(),
    })
}

/// Compute the two-sided complex DFT of uniformly sampled complex quantities at `sample_rate`.
///
/// # Errors
///
/// Returns [`SpectralError::TooShort`] if `samples` is empty, [`SpectralError::InvalidSpacing`]
/// if `sample_rate` is not finite and strictly positive, [`SpectralError::NonFinite`] if any
/// sample component or output bin is non-finite, or [`SpectralError::Fft`] if the transform fails.
pub fn fft_complex<Y: Coordinate<Scalar = f64>>(
    samples: &[Complex<Y>],
    sample_rate: Frequency,
) -> Result<Spectrum<Y>, SpectralError> {
    if samples.is_empty() {
        return Err(SpectralError::TooShort);
    }

    let fs = sample_rate.into_si();

    if !fs.is_finite() || fs <= 0.0 {
        return Err(SpectralError::InvalidSpacing);
    }

    let mut input = Vec::with_capacity(samples.len());

    for z in samples {
        let re = z.re.into_si();
        let im = z.im.into_si();

        if !re.is_finite() || !im.is_finite() {
            return Err(SpectralError::NonFinite);
        }

        input.push(Complex::new(re, im));
    }

    let raw_bins = furrier::fft(&input)?;
    let raw_freqs = furrier::fftfreq_hz(input.len(), fs)?;

    let frequencies = raw_freqs.into_iter().map(Frequency::from_si).collect();
    let bins = map_complex_bins(raw_bins)?;

    Ok(Spectrum {
        frequencies,
        bins,
        sample_rate,
        fft_len: input.len(),
    })
}

/// Estimate the one-sided power spectral density (`V²/Hz` or `A²/Hz`) of a uniformly sampled
/// waveform using Welch's averaged modified periodogram.
///
/// Always enforces `SpectrumScaling::Density` and `SpectrumSides::OneSided` regardless of
/// the scaling or sides fields in `options` so the physical PSD units remain exact.
///
/// # Errors
///
/// Returns [`SpectralError`] if the time axis is non-uniform or invalid, any sample is
/// non-finite, Welch estimation rejects `options`, any output density is invalid, or constructing
/// the resulting [`Trace`] fails.
pub fn welch_psd<Y: SpectralQuantity, A, B>(
    trace: &Trace<Time, Y, A, B>,
    options: WelchOptions,
) -> Result<Trace<Frequency, Y::Psd>, SpectralError>
where
    A: AsRef<[Time]>,
    B: AsRef<[Y]>,
{
    let sample_rate = uniform_sample_rate(trace.axis())?;
    let samples = extract_finite_si(trace.values())?;

    let enforced = options
        .with_scaling(SpectrumScaling::Density)
        .with_sides(SpectrumSides::OneSided);

    let report = furrier::spectral::welch(&samples, sample_rate.into_si(), enforced)?;
    let freqs: Vec<Frequency> = report.freqs.into_iter().map(Frequency::from_si).collect();
    let values: Vec<Y::Psd> = report
        .values
        .into_iter()
        .map(Y::try_psd_from_si)
        .collect::<Result<_, _>>()?;

    Ok(Trace::new(freqs, values)?)
}

/// Estimate the one-sided amplitude spectral density (`V/√Hz` or `A/√Hz`) of a uniformly sampled
/// waveform using Welch's averaged modified periodogram (`√PSD`).
///
/// Always enforces `SpectrumScaling::Density` and `SpectrumSides::OneSided` before taking
/// the square root into amplitude spectral density.
///
/// # Errors
///
/// Returns [`SpectralError`] if the time axis is non-uniform or invalid, any sample is
/// non-finite, Welch estimation rejects `options`, any output density is invalid, or constructing
/// the resulting [`Trace`] fails.
pub fn welch_asd<Y: SpectralQuantity, A, B>(
    trace: &Trace<Time, Y, A, B>,
    options: WelchOptions,
) -> Result<Trace<Frequency, Y::Asd>, SpectralError>
where
    A: AsRef<[Time]>,
    B: AsRef<[Y]>,
{
    let sample_rate = uniform_sample_rate(trace.axis())?;
    let samples = extract_finite_si(trace.values())?;

    let enforced = options
        .with_scaling(SpectrumScaling::Density)
        .with_sides(SpectrumSides::OneSided);

    let report = furrier::spectral::welch(&samples, sample_rate.into_si(), enforced)?;
    let freqs: Vec<Frequency> = report.freqs.into_iter().map(Frequency::from_si).collect();
    let values: Vec<Y::Asd> = report
        .values
        .into_iter()
        .map(Y::try_asd_from_psd_si)
        .collect::<Result<_, _>>()?;

    Ok(Trace::new(freqs, values)?)
}

/// Estimate the one-sided power spectral density (`V²/Hz` or `A²/Hz`) of a uniformly sampled
/// waveform using a single-segment periodogram.
///
/// # Errors
///
/// Returns [`SpectralError`] if the time axis is non-uniform or invalid, any sample is
/// non-finite, periodogram estimation fails, any output density is invalid, or constructing
/// the resulting [`Trace`] fails.
pub fn periodogram_psd<Y: SpectralQuantity, A, B>(
    trace: &Trace<Time, Y, A, B>,
    window: Window,
    detrend: Detrend,
) -> Result<Trace<Frequency, Y::Psd>, SpectralError>
where
    A: AsRef<[Time]>,
    B: AsRef<[Y]>,
{
    let sample_rate = uniform_sample_rate(trace.axis())?;
    let samples = extract_finite_si(trace.values())?;

    let report = furrier::spectral::periodogram(
        &samples,
        sample_rate.into_si(),
        window,
        detrend,
        SpectrumScaling::Density,
        SpectrumSides::OneSided,
    )?;

    let freqs: Vec<Frequency> = report.freqs.into_iter().map(Frequency::from_si).collect();
    let values: Vec<Y::Psd> = report
        .values
        .into_iter()
        .map(Y::try_psd_from_si)
        .collect::<Result<_, _>>()?;

    Ok(Trace::new(freqs, values)?)
}

/// Estimate the one-sided amplitude spectral density (`V/√Hz` or `A/√Hz`) of a uniformly sampled
/// waveform using a single-segment periodogram (`√PSD`).
///
/// # Errors
///
/// Returns [`SpectralError`] if the time axis is non-uniform or invalid, any sample is
/// non-finite, periodogram estimation fails, any output density is invalid, or constructing
/// the resulting [`Trace`] fails.
pub fn periodogram_asd<Y: SpectralQuantity, A, B>(
    trace: &Trace<Time, Y, A, B>,
    window: Window,
    detrend: Detrend,
) -> Result<Trace<Frequency, Y::Asd>, SpectralError>
where
    A: AsRef<[Time]>,
    B: AsRef<[Y]>,
{
    let sample_rate = uniform_sample_rate(trace.axis())?;
    let samples = extract_finite_si(trace.values())?;

    let report = furrier::spectral::periodogram(
        &samples,
        sample_rate.into_si(),
        window,
        detrend,
        SpectrumScaling::Density,
        SpectrumSides::OneSided,
    )?;

    let freqs: Vec<Frequency> = report.freqs.into_iter().map(Frequency::from_si).collect();
    let values: Vec<Y::Asd> = report
        .values
        .into_iter()
        .map(Y::try_asd_from_psd_si)
        .collect::<Result<_, _>>()?;

    Ok(Trace::new(freqs, values)?)
}

/// Compute the Short-Time Fourier Transform (STFT) spectrogram of a uniformly sampled [`Trace`].
///
/// Frame center timestamps are shifted by `trace.axis()[0]` so they stay aligned with the
/// source waveform's time coordinate system.
///
/// # Errors
///
/// Returns [`SpectralError`] if the time axis is non-uniform or invalid, any sample or output
/// bin is non-finite, or STFT planning/execution rejects `options`.
pub fn stft<Y, A, B>(
    trace: &Trace<Time, Y, A, B>,
    options: StftOptions,
) -> Result<TypedStft<Y>, SpectralError>
where
    Y: Coordinate<Scalar = f64>,
    A: AsRef<[Time]>,
    B: AsRef<[Y]>,
{
    let sample_rate = uniform_sample_rate(trace.axis())?;
    let samples = extract_finite_si(trace.values())?;

    let plan = StftPlan::<f64>::new(options)?;
    let report = plan.stft(&samples, sample_rate.into_si())?;

    let t0 = trace.axis()[0].into_si();
    let frequencies: Vec<Frequency> = report.freqs.into_iter().map(Frequency::from_si).collect();

    let mut times = Vec::with_capacity(report.times.len());

    for t in report.times {
        let shifted = t0 + t;

        if !shifted.is_finite() {
            return Err(SpectralError::NonFinite);
        }

        times.push(Time::from_si(shifted));
    }

    let frames = map_complex_bins(report.frames)?;

    Ok(TypedStft {
        frequencies,
        times,
        frames,
        num_frames: report.num_frames,
        freq_bins: report.freq_bins,
        signal_len: report.signal_len,
    })
}

/// Analyze a uniformly sampled single-tone waveform for IEEE-1241 RF / ADC spectral metrics
/// (`SNR`, `THD`, `SINAD`, `SFDR`, `ENOB`, worst spur, and tracked harmonics).
///
/// # Errors
///
/// Returns [`SpectralError`] if the time axis is non-uniform or invalid, any sample or
/// reported frequency is non-finite, or `furrier::spectral::analyze_tone_spectrum` rejects
/// the input or options.
pub fn analyze_tone_spectrum<Y, A, B>(
    trace: &Trace<Time, Y, A, B>,
    options: ToneMetricsOptions,
) -> Result<TypedToneMetrics, SpectralError>
where
    Y: Coordinate<Scalar = f64>,
    A: AsRef<[Time]>,
    B: AsRef<[Y]>,
{
    let sample_rate = uniform_sample_rate(trace.axis())?;
    let samples = extract_finite_si(trace.values())?;

    let metrics =
        furrier::spectral::analyze_tone_spectrum(&samples, sample_rate.into_si(), options)?;

    if !metrics.fundamental_hz.is_finite() || !metrics.worst_spur_hz.is_finite() {
        return Err(SpectralError::NonFinite);
    }

    let harmonic_frequencies: Vec<Frequency> = metrics
        .harmonic_bins
        .iter()
        .map(|&bin| {
            let hz = metrics.freqs.get(bin).copied().unwrap_or(0.0);
            Frequency::from_si(hz)
        })
        .collect();

    let harmonic_levels: Vec<Dbc> = metrics.harmonics_dbc.into_iter().map(Dbc::new).collect();

    Ok(TypedToneMetrics {
        fundamental_frequency: Frequency::from_si(metrics.fundamental_hz),
        snr: Decibel::new(metrics.snr_db),
        thd: Dbc::new(metrics.thd_db),
        sinad: Decibel::new(metrics.sinad_db),
        sfdr: Dbc::new(metrics.sfdr_db),
        enob: metrics.enob,
        worst_spur_frequency: Frequency::from_si(metrics.worst_spur_hz),
        worst_spur_level: Dbc::new(-metrics.sfdr_db),
        harmonic_frequencies,
        harmonic_levels,
    })
}
