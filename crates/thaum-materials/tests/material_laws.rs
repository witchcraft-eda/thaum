//! Integration tests for foundry conductor, causal dielectric, and semiconductor material laws.

use core::f64::consts::TAU;

use thaum::f64::{
    celsius, constants::codata2022, constants::si2019, electronvolt, farad_per_meter, gigahertz,
    hertz, kelvin, kilohertz, megahertz, meter, meter_per_second, micrometer, nanometer, ohm,
    ohm_meter, siemens_per_meter, square_micrometer, terahertz, watt_per_meter_kelvin,
};
use thaum_materials::{
    ComplexRelativePermittivity, ConductorModel, DjordjevicSarkarDielectric, HurayTier,
    MAX_HURAY_TIERS, MaterialError, SemiconductorMaterial, SemiconductorThermalModel,
    SurfaceImpedance, SurfaceRoughnessModel, VarshniBandgapModel,
};

#[test]
fn conductor_resistivity_temperature_and_rrr_floor() {
    let cu = ConductorModel::copper();
    let al = ConductorModel::aluminum();
    let w = ConductorModel::tungsten();
    let au = ConductorModel::gold();
    let ag = ConductorModel::silver();

    assert_eq!(cu.resistivity(cu.t_ref()).unwrap(), cu.rho_ref());
    assert_eq!(al.resistivity(al.t_ref()).unwrap(), al.rho_ref());
    assert_eq!(w.resistivity(w.t_ref()).unwrap(), w.rho_ref());
    assert_eq!(au.resistivity(au.t_ref()).unwrap(), au.rho_ref());
    assert_eq!(ag.resistivity(ag.t_ref()).unwrap(), ag.rho_ref());

    let t_300k = kelvin.at(300.0);
    let cu_300 = cu.resistivity(t_300k).unwrap().in_unit(ohm_meter);
    let al_300 = al.resistivity(t_300k).unwrap().in_unit(ohm_meter);
    let w_300 = w.resistivity(t_300k).unwrap().in_unit(ohm_meter);

    assert!((cu_300 - 1.723e-8).abs() < 5.0e-11);
    assert!((al_300 - 2.728e-8).abs() < 1.0e-10);
    assert!((w_300 - 5.443e-8).abs() < 2.0e-10);

    // Exact TCR slope at t_ref checked by central finite differences.
    let h = 1.0e-3;
    for metal in [cu, al, w, au, ag] {
        let t0 = metal.t_ref().as_kelvin();
        let rho_plus = metal
            .resistivity(kelvin.at(t0 + h))
            .unwrap()
            .in_unit(ohm_meter);
        let rho_minus = metal
            .resistivity(kelvin.at(t0 - h))
            .unwrap()
            .in_unit(ohm_meter);
        let numerical_tcr = (rho_plus - rho_minus) / (2.0 * h * metal.rho_ref().in_unit(ohm_meter));

        assert!((numerical_tcr - metal.tcr_alpha()).abs() < 1.0e-9);
    }

    // Strict monotonicity from 0 K through elevated operating temperatures.
    let temps = [
        0.0, 4.0, 20.0, 77.0, 200.0, 293.15, 300.0, 373.15, 500.0, 800.0,
    ];
    for metal in [cu, al, w] {
        let mut prev = 0.0;
        for &t in &temps {
            let rho = metal.resistivity(kelvin.at(t)).unwrap().in_unit(ohm_meter);
            assert!(rho > prev);
            prev = rho;
        }

        // Cryogenic RRR floor at 0 K and 4 K.
        let rho_0 = metal
            .resistivity(kelvin.at(0.0))
            .unwrap()
            .in_unit(ohm_meter);
        let rho_4 = metal
            .resistivity(kelvin.at(4.0))
            .unwrap()
            .in_unit(ohm_meter);
        let expected_floor = metal.rho_ref().in_unit(ohm_meter) / metal.rrr();

        assert!((rho_0 - expected_floor).abs() < 1.0e-22);
        assert!((rho_4 - expected_floor).abs() / expected_floor < 1.0e-4);
    }

    // Custom RRR copper variant changes cryogenic floor while preserving reference resistivity.
    let cu_high_rrr = ConductorModel::copper_with_rrr(500.0).unwrap();
    let rho_4k_std = cu.resistivity(kelvin.at(4.0)).unwrap().in_unit(ohm_meter);
    let rho_4k_pure = cu_high_rrr
        .resistivity(kelvin.at(4.0))
        .unwrap()
        .in_unit(ohm_meter);

    assert_eq!(
        cu_high_rrr.resistivity(cu_high_rrr.t_ref()).unwrap(),
        cu.rho_ref()
    );
    assert!((rho_4k_std / rho_4k_pure - 5.0).abs() < 1.0e-3);

    // Conductivity is exact reciprocal of resistivity.
    let sigma_300 = cu.conductivity(t_300k).unwrap().in_unit(siemens_per_meter);
    assert!((sigma_300 * cu_300 - 1.0).abs() < 1.0e-14);
}

#[test]
fn conductor_skin_depth_and_smooth_surface_impedance() {
    let cu = ConductorModel::copper();
    let t_20c = celsius.at(20.0);

    let d_1g = cu.skin_depth(1.0 * gigahertz, t_20c).unwrap();
    let d_10g = cu.skin_depth(10.0 * gigahertz, t_20c).unwrap();
    let d_100g = cu.skin_depth(100.0 * gigahertz, t_20c).unwrap();

    // Copper skin depth at 1 GHz is ~2.062 µm and scales strictly as 1/sqrt(f).
    assert!((d_1g.in_unit(micrometer) - 2.0617).abs() < 1.0e-3);
    assert!((d_1g.in_unit(meter) / d_10g.in_unit(meter) - 10.0_f64.sqrt()).abs() < 1.0e-12);
    assert!((d_1g.in_unit(meter) / d_100g.in_unit(meter) - 10.0).abs() < 1.0e-12);

    // Smooth surface impedance: R_s = X_s = rho / delta.
    let zs = cu
        .smooth_surface_impedance(10.0 * gigahertz, t_20c)
        .unwrap();
    let expected_rs = cu.resistivity(t_20c).unwrap().in_unit(ohm_meter) / d_10g.in_unit(meter);

    assert_eq!(zs, SurfaceImpedance::new(zs.resistance, zs.reactance));
    assert!((zs.resistance.in_unit(ohm) - expected_rs).abs() < 1.0e-15);
    assert_eq!(zs.resistance, zs.reactance);
    assert!((zs.magnitude().in_unit(ohm) - 2.0_f64.sqrt() * expected_rs).abs() < 1.0e-15);

    let z_complex = zs.complex_ohms();
    assert_eq!(z_complex.re, zs.resistance.in_unit(ohm));
    assert_eq!(z_complex.im, zs.reactance.in_unit(ohm));
}

#[test]
fn surface_roughness_hammerstad_and_huray_models() {
    let cu = ConductorModel::copper();
    let t = kelvin.at(300.0);

    // Smooth model is the identity.
    let smooth_delta = cu.skin_depth(10.0 * gigahertz, t).unwrap();
    assert_eq!(
        SurfaceRoughnessModel::Smooth
            .roughness_factor(smooth_delta)
            .unwrap(),
        1.0
    );
    assert_eq!(
        SurfaceRoughnessModel::Smooth
            .surface_impedance(&cu, 10.0 * gigahertz, t)
            .unwrap(),
        cu.smooth_surface_impedance(10.0 * gigahertz, t).unwrap()
    );

    // Hammerstad-Jensen bounds: 1 <= K_SR < 2 for all finite skin depths.
    let hj = SurfaceRoughnessModel::hammerstad_jensen(0.5 * micrometer).unwrap();
    let mut prev_k = 1.0;

    for freq_ghz in [0.1, 1.0, 5.0, 10.0, 40.0, 100.0, 1000.0] {
        let f = freq_ghz * gigahertz;
        let delta = cu.skin_depth(f, t).unwrap();
        let k_sr = hj.roughness_factor(delta).unwrap();
        let z_smooth = cu.smooth_surface_impedance(f, t).unwrap();
        let z_rough = hj.surface_impedance(&cu, f, t).unwrap();

        assert!(k_sr > prev_k);
        assert!(k_sr < 2.0);
        assert!(
            (z_rough.resistance.in_unit(ohm) - k_sr * z_smooth.resistance.in_unit(ohm)).abs()
                < 1.0e-15
        );
        assert!(z_rough.reactance > z_rough.resistance);
        prev_k = k_sr;
    }

    let hj_zero = SurfaceRoughnessModel::hammerstad_jensen(0.0 * meter).unwrap();
    assert_eq!(hj_zero.roughness_factor(smooth_delta).unwrap(), 1.0);

    // Huray snowball monotonicity, high-frequency asymptote (> 2 for rough matte foil), and causal reactance.
    let area_ratio = 2.4;
    let snowball_r = 0.5 * micrometer;
    let huray = SurfaceRoughnessModel::huray_snowball(snowball_r, area_ratio).unwrap();
    let expected_asymptote = 1.0 + 1.5 * area_ratio;

    let mut prev_huray = 1.0;
    for freq_ghz in [0.1, 1.0, 10.0, 40.0, 100.0, 1000.0] {
        let f = freq_ghz * gigahertz;
        let delta = cu.skin_depth(f, t).unwrap();
        let k_sr = huray.roughness_factor(delta).unwrap();
        let z_rough = huray.surface_impedance(&cu, f, t).unwrap();

        assert!(k_sr > prev_huray);
        assert!(k_sr < expected_asymptote);
        assert!(z_rough.reactance > z_rough.resistance);
        prev_huray = k_sr;
    }

    let k_ultra_hf = huray.roughness_factor(1.0 * nanometer).unwrap();
    assert!((k_ultra_hf - expected_asymptote).abs() < 0.01);
    assert!(k_ultra_hf > 2.0);

    // Low-frequency causal Huray excess reactance reduces to constant excess inductance:
    // Delta X_s ≈ omega * (3/2 * mu0 * area_ratio * a).
    let f_low = 1.0 * megahertz;
    let z_smooth_low = cu.smooth_surface_impedance(f_low, t).unwrap();
    let z_huray_low = huray.surface_impedance(&cu, f_low, t).unwrap();
    let delta_x = z_huray_low.reactance.in_unit(ohm) - z_smooth_low.reactance.in_unit(ohm);
    let mu0 = codata2022::vacuum_permeability.in_unit(thaum::f64::henry_per_meter);
    let expected_delta_x =
        TAU * f_low.in_unit(hertz) * 1.5 * mu0 * area_ratio * snowball_r.in_unit(meter);

    assert!((delta_x - expected_delta_x).abs() / expected_delta_x < 0.02);

    // Multi-tier Huray distribution equals sum of individual tier increments.
    let t1 = HurayTier::from_count_and_flat_area(14.0, 0.3 * micrometer, 10.0 * square_micrometer)
        .unwrap();
    let t2 = HurayTier::new(0.8 * micrometer, 0.6).unwrap();
    let dist = SurfaceRoughnessModel::huray_distribution(&[t1, t2]).unwrap();

    let delta = cu.skin_depth(25.0 * gigahertz, t).unwrap();
    let k_dist = dist.roughness_factor(delta).unwrap();
    let k1 = SurfaceRoughnessModel::huray_snowball(t1.snowball_radius, t1.area_ratio)
        .unwrap()
        .roughness_factor(delta)
        .unwrap();
    let k2 = SurfaceRoughnessModel::huray_snowball(t2.snowball_radius, t2.area_ratio)
        .unwrap()
        .roughness_factor(delta)
        .unwrap();

    assert!((k_dist - (1.0 + (k1 - 1.0) + (k2 - 1.0))).abs() < 1.0e-14);

    // Exceeding MAX_HURAY_TIERS returns TooManyHurayTiers.
    let too_many = [t2; MAX_HURAY_TIERS + 1];
    assert_eq!(
        SurfaceRoughnessModel::huray_distribution(&too_many),
        Err(MaterialError::TooManyHurayTiers {
            count: MAX_HURAY_TIERS + 1,
            max: MAX_HURAY_TIERS,
        })
    );
}

#[test]
fn dielectric_reference_recovery_passivity_and_causality_checks() {
    let presets = [
        (
            "SiO2",
            DjordjevicSarkarDielectric::sio2(),
            3.9,
            0.0005,
            10.0 * gigahertz,
        ),
        (
            "low-k",
            DjordjevicSarkarDielectric::low_k_ild(),
            2.7,
            0.002,
            10.0 * gigahertz,
        ),
        (
            "Si3N4",
            DjordjevicSarkarDielectric::silicon_nitride(),
            7.0,
            0.001,
            10.0 * gigahertz,
        ),
        (
            "FR-4",
            DjordjevicSarkarDielectric::fr4(),
            4.3,
            0.02,
            1.0 * gigahertz,
        ),
        (
            "RO4350B",
            DjordjevicSarkarDielectric::rogers_ro4350b(),
            3.48,
            0.0037,
            10.0 * gigahertz,
        ),
        (
            "Megtron6",
            DjordjevicSarkarDielectric::megtron6(),
            3.4,
            0.004,
            10.0 * gigahertz,
        ),
    ];

    for (name, model, ref_eps, ref_tand, f_ref) in presets {
        let eps = model.relative_permittivity(f_ref).unwrap();

        assert!(
            (eps.real - ref_eps).abs() < 1.0e-12,
            "{name}: expected eps_r'={ref_eps}, got {}",
            eps.real
        );
        assert!(
            (eps.loss_tangent() - ref_tand).abs() < 1.0e-12,
            "{name}: expected tan_delta={ref_tand}, got {}",
            eps.loss_tangent()
        );
        assert_eq!(eps.complex().re, eps.real);
        assert_eq!(eps.complex().im, -eps.imag);
        assert!(eps.is_passive());
        assert!(model.eps_inf() >= 1.0);

        // Verify passivity, normal dispersion, and subluminal phase velocity over 10 decades.
        let mut prev_real = f64::INFINITY;
        let c0 = si2019::speed_of_light.in_unit(meter_per_second);
        let eps0 = codata2022::vacuum_permittivity.in_unit(farad_per_meter);

        for exp in 3..=13 {
            let f = 10.0_f64.powi(exp) * hertz;
            let sample = model.relative_permittivity(f).unwrap();
            let perm = model.permittivity_real(f).unwrap();
            let sigma = model.effective_conductivity(f).unwrap();
            let vp = model.phase_velocity(f).unwrap();

            assert!(sample.is_passive());
            assert!(sample.real >= model.eps_inf());
            assert!(sample.real < prev_real);
            assert!((perm.in_unit(farad_per_meter) - eps0 * sample.real).abs() < 1.0e-25);
            assert!(
                (sigma.in_unit(siemens_per_meter) - TAU * f.in_unit(hertz) * eps0 * sample.imag)
                    .abs()
                    < 1.0e-12 * (1.0 + sigma.in_unit(siemens_per_meter))
            );
            assert!(vp.in_unit(meter_per_second) < c0);
            prev_real = sample.real;
        }
    }

    // Non-causal / invalid dielectric configurations are rejected.
    assert_eq!(
        DjordjevicSarkarDielectric::from_reference(
            0.9,
            0.01,
            1.0 * gigahertz,
            10.0 * kilohertz,
            1.0 * terahertz,
        ),
        Err(MaterialError::NonCausalModel)
    );
    assert_eq!(
        DjordjevicSarkarDielectric::from_reference(
            4.0,
            -0.01,
            1.0 * gigahertz,
            10.0 * kilohertz,
            1.0 * terahertz,
        ),
        Err(MaterialError::NonCausalModel)
    );
    // Excessive loss tangent forces eps_inf < 1.0 -> rejected as NonCausalModel.
    assert_eq!(
        DjordjevicSarkarDielectric::from_reference(
            1.2,
            0.5,
            1.0 * gigahertz,
            10.0 * kilohertz,
            1.0 * terahertz,
        ),
        Err(MaterialError::NonCausalModel)
    );
    assert_eq!(
        DjordjevicSarkarDielectric::from_reference(
            4.3,
            0.02,
            1.0 * gigahertz,
            1.0 * terahertz,
            10.0 * kilohertz,
        ),
        Err(MaterialError::InvalidFrequencyRange)
    );
    assert_eq!(
        DjordjevicSarkarDielectric::from_raw(0.95, 0.5, 10.0 * kilohertz, 1.0 * terahertz),
        Err(MaterialError::NonCausalModel)
    );
    assert_eq!(
        DjordjevicSarkarDielectric::from_raw(2.0, -0.1, 10.0 * kilohertz, 1.0 * terahertz),
        Err(MaterialError::NonCausalModel)
    );

    let non_passive = ComplexRelativePermittivity::new(4.0, -0.01);
    assert!(!non_passive.is_passive());
}

#[test]
fn dielectric_kramers_kronig_hilbert_verification_across_four_decades() {
    let models = [
        ("FR-4", DjordjevicSarkarDielectric::fr4()),
        ("RO4350B", DjordjevicSarkarDielectric::rogers_ro4350b()),
        ("low-k", DjordjevicSarkarDielectric::low_k_ild()),
        ("SiO2", DjordjevicSarkarDielectric::sio2()),
    ];

    let frequencies = [
        100.0 * megahertz,
        300.0 * megahertz,
        1.0 * gigahertz,
        3.0 * gigahertz,
        10.0 * gigahertz,
        30.0 * gigahertz,
        100.0 * gigahertz,
    ];

    for (name, model) in models {
        for &freq in &frequencies {
            let exact = model.relative_permittivity(freq).unwrap().real;
            let kk = model.kramers_kronig_real(freq, 400).unwrap();
            let rel_err = (kk - exact).abs() / exact;

            assert!(
                rel_err < 1.0e-6,
                "{name} at {} Hz: KK={kk:.12}, exact={exact:.12}, rel_err={rel_err:.3e}",
                freq.in_unit(hertz)
            );
        }
    }

    assert_eq!(
        DjordjevicSarkarDielectric::fr4().kramers_kronig_real(1.0 * gigahertz, 4),
        Err(MaterialError::InvalidParameter {
            name: "quadrature_steps",
        })
    );
}

#[test]
fn semiconductor_thermal_conductivity_sige_bowing_and_gan_monotonicity() {
    let t_300 = kelvin.at(300.0);

    let si = SemiconductorThermalModel::silicon();
    let ge = SemiconductorThermalModel::germanium();
    let sige_0 = SemiconductorThermalModel::sige(0.0).unwrap();
    let sige_50 = SemiconductorThermalModel::sige(0.5).unwrap();
    let sige_1 = SemiconductorThermalModel::sige(1.0).unwrap();

    let k_si = si
        .thermal_conductivity(t_300)
        .unwrap()
        .in_unit(watt_per_meter_kelvin);
    let k_ge = ge
        .thermal_conductivity(t_300)
        .unwrap()
        .in_unit(watt_per_meter_kelvin);
    let k_sige_50 = sige_50
        .thermal_conductivity(t_300)
        .unwrap()
        .in_unit(watt_per_meter_kelvin);

    assert!((k_si - 148.0).abs() < 1.0e-12);
    assert!((k_ge - 60.0).abs() < 1.0e-12);
    assert!(
        (sige_0
            .thermal_conductivity(t_300)
            .unwrap()
            .in_unit(watt_per_meter_kelvin)
            - k_si)
            .abs()
            < 1.0e-12
    );
    assert!(
        (sige_1
            .thermal_conductivity(t_300)
            .unwrap()
            .in_unit(watt_per_meter_kelvin)
            - k_ge)
            .abs()
            < 1.0e-12
    );

    // Strong SiGe alloy thermal conductivity bowing dip: kappa(Si0.5Ge0.5) < 15 W/(m*K).
    assert!(k_sige_50 < 15.0);
    assert!(k_sige_50 > 5.0);

    // GaN, 4H-SiC, and GaAs thermal conductivity decrease monotonically with temperature.
    let gan = SemiconductorThermalModel::gan();
    let sic = SemiconductorThermalModel::sic_4h();
    let gaas = SemiconductorThermalModel::gaas();

    for model in [si, ge, gan, sic, gaas] {
        let mut prev = f64::INFINITY;
        for temp_k in [200.0, 250.0, 300.0, 400.0, 500.0, 700.0] {
            let k = model
                .thermal_conductivity(kelvin.at(temp_k))
                .unwrap()
                .in_unit(watt_per_meter_kelvin);
            assert!(k > 0.0 && k < prev);
            prev = k;
        }
    }

    assert_eq!(
        SemiconductorThermalModel::sige(-0.1),
        Err(MaterialError::InvalidAlloyFraction { fraction: -0.1 })
    );
    assert_eq!(
        SemiconductorThermalModel::sige(1.05),
        Err(MaterialError::InvalidAlloyFraction { fraction: 1.05 })
    );
    assert_eq!(
        si.thermal_conductivity(kelvin.at(0.0)),
        Err(MaterialError::InvalidTemperature)
    );
}

#[test]
fn semiconductor_varshni_bandgap_and_analytical_derivative() {
    let si = VarshniBandgapModel::silicon();
    let ge = VarshniBandgapModel::germanium();
    let gan = VarshniBandgapModel::gan();
    let sic = VarshniBandgapModel::sic_4h();
    let gaas = VarshniBandgapModel::gaas();

    // Exact 0 K values and calibrated 300 K bandgaps.
    assert_eq!(si.bandgap_ev(kelvin.at(0.0)).unwrap(), si.eg0_ev());
    assert_eq!(gan.bandgap_ev(kelvin.at(0.0)).unwrap(), gan.eg0_ev());

    let eg_si_300 = si.bandgap_ev(kelvin.at(300.0)).unwrap();
    let eg_ge_300 = ge.bandgap_ev(kelvin.at(300.0)).unwrap();
    let eg_gan_300 = gan.bandgap_ev(kelvin.at(300.0)).unwrap();
    let eg_sic_300 = sic.bandgap_ev(kelvin.at(300.0)).unwrap();
    let eg_gaas_300 = gaas.bandgap_ev(kelvin.at(300.0)).unwrap();

    assert!((eg_si_300 - 1.1205).abs() < 0.005);
    assert!((eg_ge_300 - 0.6634).abs() < 0.005);
    assert!((eg_gan_300 - 3.438).abs() < 0.005);
    assert!((eg_sic_300 - 3.228).abs() < 0.005);
    assert!((eg_gaas_300 - 1.4225).abs() < 0.005);

    // Typed SI Energy matches eV conversion.
    let eg_energy = si.bandgap(kelvin.at(300.0)).unwrap();
    assert!((eg_energy.in_unit(electronvolt) - eg_si_300).abs() < 1.0e-14);

    // Derivative matches central finite differences and vanishes at 0 K.
    let h = 1.0e-3;
    for model in [si, ge, gan, sic, gaas] {
        assert_eq!(
            model
                .temperature_derivative_ev_per_kelvin(kelvin.at(0.0))
                .unwrap(),
            0.0
        );

        for temp_k in [77.0, 300.0, 600.0] {
            let analytical = model
                .temperature_derivative_ev_per_kelvin(kelvin.at(temp_k))
                .unwrap();
            let numerical = (model.bandgap_ev(kelvin.at(temp_k + h)).unwrap()
                - model.bandgap_ev(kelvin.at(temp_k - h)).unwrap())
                / (2.0 * h);

            assert!(analytical < 0.0);
            assert!((analytical - numerical).abs() < 1.0e-10);
        }
    }

    // SiGe alloy bandgap smoothly spans Si (x=0) to Ge (x=1).
    let sige_0 = SemiconductorMaterial::sige(0.0).unwrap();
    let sige_50 = SemiconductorMaterial::sige(0.5).unwrap();
    let sige_1 = SemiconductorMaterial::sige(1.0).unwrap();

    assert!((sige_0.bandgap_ev(kelvin.at(300.0)).unwrap() - eg_si_300).abs() < 1.0e-12);
    assert!((sige_1.bandgap_ev(kelvin.at(300.0)).unwrap() - eg_ge_300).abs() < 1.0e-12);
    let eg_sige_50 = sige_50.bandgap_ev(kelvin.at(300.0)).unwrap();
    assert!(eg_sige_50 < eg_si_300 && eg_sige_50 > eg_ge_300);

    // Negative thermodynamic temperature is rejected.
    assert_eq!(
        si.bandgap(kelvin.at(-1.0)),
        Err(MaterialError::InvalidTemperature)
    );

    // Bundled presets forward both thermal and bandgap models cleanly.
    let mat_gan = SemiconductorMaterial::gan();
    let mat_sic = SemiconductorMaterial::sic_4h();
    assert!(
        mat_sic.thermal_conductivity(kelvin.at(300.0)).unwrap()
            > mat_gan.thermal_conductivity(kelvin.at(300.0)).unwrap()
    );
    assert!(
        mat_gan.bandgap(kelvin.at(300.0)).unwrap() > mat_sic.bandgap(kelvin.at(300.0)).unwrap()
    );
}

#[test]
fn invalid_inputs_and_edge_cases_are_rejected() {
    let cu = ConductorModel::copper();

    assert_eq!(
        ConductorModel::new(0.0 * ohm_meter, kelvin.at(300.0), 0.004, 100.0, 1.0),
        Err(MaterialError::InvalidParameter { name: "rho_ref" })
    );
    assert_eq!(
        ConductorModel::new(1.7e-8 * ohm_meter, kelvin.at(0.0), 0.004, 100.0, 1.0),
        Err(MaterialError::InvalidTemperature)
    );
    assert_eq!(
        ConductorModel::copper_with_rrr(1.0),
        Err(MaterialError::InvalidParameter { name: "rrr" })
    );
    assert_eq!(
        ConductorModel::new(f64::NAN * ohm_meter, kelvin.at(300.0), 0.004, 100.0, 1.0),
        Err(MaterialError::NonFiniteParameter { name: "rho_ref" })
    );
    assert_eq!(
        cu.resistivity(kelvin.at(-5.0)),
        Err(MaterialError::InvalidTemperature)
    );
    assert_eq!(
        cu.skin_depth(0.0 * hertz, kelvin.at(300.0)),
        Err(MaterialError::InvalidFrequency)
    );

    // Zero-TCR ideal resistor with RRR = 1 is valid and temperature-invariant.
    let ideal = ConductorModel::new(1.0e-6 * ohm_meter, kelvin.at(300.0), 0.0, 1.0, 1.0).unwrap();
    assert_eq!(ideal.resistivity(kelvin.at(4.0)).unwrap(), ideal.rho_ref());
    assert_eq!(
        ideal.resistivity(kelvin.at(600.0)).unwrap(),
        ideal.rho_ref()
    );

    // Low-TCR alloy (slope < 1) remains strictly increasing and matches exact TCR slope.
    let alloy =
        ConductorModel::new(1.0e-6 * ohm_meter, kelvin.at(300.0), 0.0005, 5.0, 1.0).unwrap();
    let h = 1.0e-3;
    let r_plus = alloy
        .resistivity(kelvin.at(300.0 + h))
        .unwrap()
        .in_unit(ohm_meter);
    let r_minus = alloy
        .resistivity(kelvin.at(300.0 - h))
        .unwrap()
        .in_unit(ohm_meter);
    let slope = (r_plus - r_minus) / (2.0 * h * alloy.rho_ref().in_unit(ohm_meter));
    assert!((slope - 0.0005).abs() < 1.0e-9);
    assert!(
        alloy.resistivity(kelvin.at(4.0)).unwrap() < alloy.resistivity(kelvin.at(300.0)).unwrap()
    );
    assert!(
        alloy.resistivity(kelvin.at(300.0)).unwrap() < alloy.resistivity(kelvin.at(600.0)).unwrap()
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trips_and_validation() {
    let cu = ConductorModel::copper();
    let cu_json = serde_json::to_string(&cu).unwrap();
    let cu_back: ConductorModel = serde_json::from_str(&cu_json).unwrap();
    assert_eq!(cu, cu_back);

    let zs = cu
        .smooth_surface_impedance(10.0 * gigahertz, kelvin.at(300.0))
        .unwrap();
    let zs_json = serde_json::to_string(&zs).unwrap();
    let zs_back: SurfaceImpedance = serde_json::from_str(&zs_json).unwrap();
    assert!((zs.resistance.in_unit(ohm) - zs_back.resistance.in_unit(ohm)).abs() < 1.0e-15);

    let tier = HurayTier::new(0.4 * micrometer, 1.5).unwrap();
    let roughness_variants = [
        SurfaceRoughnessModel::Smooth,
        SurfaceRoughnessModel::hammerstad_jensen(0.6 * micrometer).unwrap(),
        SurfaceRoughnessModel::huray_snowball(0.5 * micrometer, 2.0).unwrap(),
        SurfaceRoughnessModel::huray_distribution(&[tier]).unwrap(),
    ];

    for variant in roughness_variants {
        let json = serde_json::to_string(&variant).unwrap();
        let back: SurfaceRoughnessModel = serde_json::from_str(&json).unwrap();
        assert_eq!(variant, back);
    }

    let fr4 = DjordjevicSarkarDielectric::fr4();
    let fr4_json = serde_json::to_string(&fr4).unwrap();
    let fr4_back: DjordjevicSarkarDielectric = serde_json::from_str(&fr4_json).unwrap();
    assert_eq!(fr4, fr4_back);

    let eps = fr4.relative_permittivity(1.0 * gigahertz).unwrap();
    let eps_json = serde_json::to_string(&eps).unwrap();
    let eps_back: ComplexRelativePermittivity = serde_json::from_str(&eps_json).unwrap();
    assert_eq!(eps, eps_back);

    let sige = SemiconductorMaterial::sige(0.3).unwrap();
    let sige_json = serde_json::to_string(&sige).unwrap();
    let sige_back: SemiconductorMaterial = serde_json::from_str(&sige_json).unwrap();
    assert!((sige.thermal.exponent() - sige_back.thermal.exponent()).abs() < 1.0e-15);
    assert!((sige.bandgap.eg0_ev() - sige_back.bandgap.eg0_ev()).abs() < 1.0e-15);

    // Deserializing non-causal dielectric JSON is rejected by TryFrom validation.
    let bad_dielectric = r#"{"eps_inf":0.5,"delta_eps":1.0,"f_low":"10000 Hz","f_high":"1e12 Hz"}"#;
    assert!(serde_json::from_str::<DjordjevicSarkarDielectric>(bad_dielectric).is_err());
}
