//! Typed spectral analysis through the `thaum` facade (`spectral` feature).
//!
//! Synthesizes a uniformly sampled time-domain voltage trace (`Trace<Time, Voltage>`)
//! with a coherent 1 kHz primary tone, a small 2 kHz second harmonic, and a tiny
//! 4.5 kHz non-harmonic spur, then exercises `rfft`, `periodogram_psd` (Parseval's
//! theorem), `welch_psd`, `welch_asd`, and `analyze_tone_spectrum`.

use std::error::Error;
use std::f64::consts::TAU;

use thaum::f64::*;
use thaum::series::spectral::{
    Detrend, Spectrum, ToneMetricsOptions, TypedToneMetrics, WelchOptions, Window,
    analyze_tone_spectrum, periodogram_psd, rfft, welch_asd, welch_psd,
};
use thaum::series::{PrefixedSeries, Trace};
use thaum::signals::{Dbc, Decibel, VoltageNoiseDensity, VoltagePsd};

const SAMPLE_COUNT: usize = 1024;
const SAMPLE_RATE_HZ: f64 = 16_000.0;
const FUNDAMENTAL_HZ: f64 = 1_000.0;
const HARMONIC2_HZ: f64 = 2_000.0;
const SPUR_HZ: f64 = 4_500.0;
const FUNDAMENTAL_AMP_V: f64 = 2.0;
const HARMONIC2_AMP_V: f64 = 0.02;
const SPUR_AMP_V: f64 = 0.002;

struct SpectralReport {
    rfft_bins: usize,
    rfft_peak_freq: Frequency,
    rfft_peak_amp: Voltage,
    rfft_hd2_amp: Voltage,
    time_rms: Voltage,
    parseval_rel_err_bins: f64,
    parseval_rel_err_trap: f64,
    welch_peak_freq: Frequency,
    welch_peak_psd: VoltagePsd,
    welch_peak_asd: VoltageNoiseDensity,
    max_asd_sq_rel_err: f64,
    tone: TypedToneMetrics,
}

fn synthesize_voltage_trace() -> Result<Trace<Time, Voltage>, Box<dyn Error>> {
    let times: Vec<Time> = (0..SAMPLE_COUNT)
        .map(|k| ((k as f64) / SAMPLE_RATE_HZ) * second)
        .collect();

    let volts: Vec<Voltage> = times
        .iter()
        .map(|&t| {
            let ts = t.in_unit(second);
            let sample = FUNDAMENTAL_AMP_V * (TAU * FUNDAMENTAL_HZ * ts).sin()
                + HARMONIC2_AMP_V * (TAU * HARMONIC2_HZ * ts).sin()
                + SPUR_AMP_V * (TAU * SPUR_HZ * ts).sin();

            sample * volt
        })
        .collect();

    Ok(Trace::new(times, volts)?)
}

fn verify_typed_spectrum() -> Result<SpectralReport, Box<dyn Error>> {
    let trace = synthesize_voltage_trace()?;

    // 1. One-sided real-to-complex FFT -> Spectrum<Voltage>.
    let spectrum: Spectrum<Voltage> = rfft(&trace)?;
    let rfft_peak_freq = spectrum.peak_frequency().ok_or("empty rfft spectrum")?;
    let mags = spectrum.magnitudes();
    let df = spectrum.frequency_resolution();
    let peak_bin = (FUNDAMENTAL_HZ / df.in_unit(hertz)).round() as usize;
    let hd2_bin = (HARMONIC2_HZ / df.in_unit(hertz)).round() as usize;
    let rfft_peak_amp = 2.0 * mags[peak_bin] / (SAMPLE_COUNT as f64);
    let rfft_hd2_amp = 2.0 * mags[hd2_bin] / (SAMPLE_COUNT as f64);

    assert_eq!(spectrum.len(), SAMPLE_COUNT / 2 + 1);
    assert!(
        (rfft_peak_freq - FUNDAMENTAL_HZ * hertz)
            .in_unit(hertz)
            .abs()
            < 1e-9
    );
    assert!(
        (rfft_peak_amp - FUNDAMENTAL_AMP_V * volt)
            .in_unit(volt)
            .abs()
            < 1e-12
    );
    assert!((rfft_hd2_amp - HARMONIC2_AMP_V * volt).in_unit(volt).abs() < 1e-12);

    // 2. Periodogram PSD + Parseval's theorem in typed units: RMS(time)^2 == integral PSD(f) df.
    let time_rms = PrefixedSeries::from_quantities(trace.values())
        .rms()
        .ok_or("empty voltage trace")?;
    let ms_time_v2 = time_rms.in_unit(volt).powi(2);

    let periodogram: Trace<Frequency, VoltagePsd> =
        periodogram_psd(&trace, Window::Rectangular, Detrend::None)?;
    let ms_freq_bins_v2: f64 = periodogram
        .values()
        .iter()
        .map(|psd| psd.integrated_variance_v2(df))
        .sum();
    let ms_freq_trap_v2: f64 = periodogram
        .axis()
        .windows(2)
        .zip(periodogram.values().windows(2))
        .map(|(f, p)| p[0].v2_per_hz().midpoint(p[1].v2_per_hz()) * (f[1] - f[0]).in_unit(hertz))
        .sum();

    let parseval_rel_err_bins = (ms_freq_bins_v2 - ms_time_v2).abs() / ms_time_v2;
    let parseval_rel_err_trap = (ms_freq_trap_v2 - ms_time_v2).abs() / ms_time_v2;

    assert!(
        parseval_rel_err_bins < 1e-11,
        "Parseval (bin sum) rel err = {parseval_rel_err_bins:.3e}",
    );
    assert!(
        parseval_rel_err_trap < 1e-11,
        "Parseval (trapezoid) rel err = {parseval_rel_err_trap:.3e}",
    );

    // 3. Welch PSD (V^2/Hz) and ASD (V/rtHz), verifying ASD^2 == PSD across all bins.
    let welch_opts = WelchOptions::new(256)
        .with_overlap(128)
        .with_window(Window::Hann)
        .with_detrend(Detrend::None);
    let psd: Trace<Frequency, VoltagePsd> = welch_psd(&trace, welch_opts)?;
    let asd: Trace<Frequency, VoltageNoiseDensity> = welch_asd(&trace, welch_opts)?;

    assert_eq!(psd.axis(), asd.axis());

    let mut max_asd_sq_rel_err = 0.0_f64;

    for (p, a) in psd.values().iter().zip(asd.values()) {
        let p_si = p.v2_per_hz();
        let a_sq_si = a.psd().v2_per_hz();
        let rel_err = (a_sq_si - p_si).abs() / p_si.max(1.0);

        max_asd_sq_rel_err = max_asd_sq_rel_err.max(rel_err);
        assert!(
            rel_err <= 1e-14,
            "Welch ASD^2 != PSD: rel_err={rel_err:.3e}"
        );
    }

    let (welch_peak_idx, welch_peak_freq, welch_peak_psd) = psd.argmax();
    let welch_peak_asd = asd.values()[welch_peak_idx];

    assert!(
        (welch_peak_freq - FUNDAMENTAL_HZ * hertz)
            .in_unit(hertz)
            .abs()
            < 1e-9
    );

    // 4. IEEE-1241 coherent single-tone spectral metrics.
    let tone: TypedToneMetrics = analyze_tone_spectrum(&trace, ToneMetricsOptions::coherent())?;
    let snr: Decibel = tone.snr;
    let sinad: Decibel = tone.sinad;
    let thd: Dbc = tone.thd;
    let sfdr: Dbc = tone.sfdr;

    let hd2_power_ratio = (HARMONIC2_AMP_V / FUNDAMENTAL_AMP_V).powi(2);
    let spur_power_ratio = (SPUR_AMP_V / FUNDAMENTAL_AMP_V).powi(2);
    let expected_thd_dbc = 10.0 * hd2_power_ratio.log10();
    let expected_snr_db = 10.0 * (1.0 / spur_power_ratio).log10();
    let expected_sinad_db = 10.0 * (1.0 / (hd2_power_ratio + spur_power_ratio)).log10();
    let expected_enob = (expected_sinad_db - 1.760_912_590_556_812_4) / 6.020_599_913_279_624;

    let freq_err = (tone.fundamental_frequency - FUNDAMENTAL_HZ * hertz).abs();

    assert!(
        freq_err < 0.02 * df,
        "fundamental_frequency = {:.6} Hz (expected {FUNDAMENTAL_HZ} Hz, err = {:.3e} Hz)",
        tone.fundamental_frequency.in_unit(hertz),
        freq_err.in_unit(hertz),
    );
    assert!((snr.value() - expected_snr_db).abs() < 1e-4);
    assert!((thd.value() - expected_thd_dbc).abs() < 1e-4);
    assert!((sinad.value() - expected_sinad_db).abs() < 1e-4);
    assert!((sfdr.value() - (-expected_thd_dbc)).abs() < 1e-4);
    assert!((tone.enob - expected_enob).abs() < 1e-4);
    assert!(
        (tone.worst_spur_frequency - HARMONIC2_HZ * hertz)
            .in_unit(hertz)
            .abs()
            < 1e-9
    );
    assert!((tone.worst_spur_level.value() - expected_thd_dbc).abs() < 1e-4);

    Ok(SpectralReport {
        rfft_bins: spectrum.len(),
        rfft_peak_freq,
        rfft_peak_amp,
        rfft_hd2_amp,
        time_rms,
        parseval_rel_err_bins,
        parseval_rel_err_trap,
        welch_peak_freq,
        welch_peak_psd,
        welch_peak_asd,
        max_asd_sq_rel_err,
        tone,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let report = verify_typed_spectrum()?;

    println!(
        "rfft ({} bins): peak = {:.3} kHz @ {:.3} V, HD2 = {:.2} mV",
        report.rfft_bins,
        report.rfft_peak_freq.in_unit(kilohertz),
        report.rfft_peak_amp.in_unit(volt),
        report.rfft_hd2_amp.in_unit(millivolt),
    );
    println!(
        "Parseval check: time RMS = {:.6} V, rel err (bins = {:.3e}, trap = {:.3e})",
        report.time_rms.in_unit(volt),
        report.parseval_rel_err_bins,
        report.parseval_rel_err_trap,
    );
    println!(
        "Welch peak @ {:.3} kHz: PSD = {:.4e} V^2/Hz, ASD = {:.4e} V/rtHz (max |ASD^2 - PSD| rel = {:.3e})",
        report.welch_peak_freq.in_unit(kilohertz),
        report.welch_peak_psd.v2_per_hz(),
        report.welch_peak_asd.v_per_rthz(),
        report.max_asd_sq_rel_err,
    );
    println!(
        "Tone metrics @ {:.3} kHz: SNR = {:.2} dB, SINAD = {:.2} dB, ENOB = {:.2} bits, THD = {:.2} dBc, SFDR = {:.2} dBc",
        report.tone.fundamental_frequency.in_unit(kilohertz),
        report.tone.snr.value(),
        report.tone.sinad.value(),
        report.tone.enob,
        report.tone.thd.value(),
        report.tone.sfdr.value(),
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_spectrum_satisfies_parseval_welch_and_tone_metrics() {
        let report = verify_typed_spectrum().expect("spectral analysis verification failed");

        assert_eq!(report.rfft_bins, SAMPLE_COUNT / 2 + 1);
        assert!(report.parseval_rel_err_bins < 1e-11);
        assert!(report.parseval_rel_err_trap < 1e-11);
        assert!(report.max_asd_sq_rel_err <= 1e-14);
        assert!((report.tone.snr.value() - 60.0).abs() < 1e-4);
        assert!((report.tone.thd.value() - (-40.0)).abs() < 1e-4);
        assert!((report.tone.sfdr.value() - 40.0).abs() < 1e-4);
    }
}
