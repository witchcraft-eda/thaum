//! Integration tests for electrical and thermal.

use thaum::f64::*;

#[test]
fn reciprocal_exact_subunit_scaling_matches_parse_bit_for_bit() {
    for k in 1..=100 {
        let x = k as f64 / 10.0;
        let q_um = x * micrometer;
        let p_um: Length = format!("{x} um").parse().unwrap();
        assert_eq!(q_um.in_unit(meter).to_bits(), p_um.in_unit(meter).to_bits());
        assert_eq!(q_um.in_unit(meter).to_bits(), (x / 1e6).to_bits());

        let q_nm = x * nanometer;
        let p_nm: Length = format!("{x} nm").parse().unwrap();
        assert_eq!(q_nm.in_unit(meter).to_bits(), p_nm.in_unit(meter).to_bits());
        assert_eq!(q_nm.in_unit(meter).to_bits(), (x / 1e9).to_bits());

        let q_ff = x * femtofarad;
        let p_ff: Capacitance = format!("{x} fF").parse().unwrap();
        assert_eq!(q_ff.in_unit(farad).to_bits(), p_ff.in_unit(farad).to_bits());
        assert_eq!(q_ff.in_unit(farad).to_bits(), (x / 1e15).to_bits());
    }
    assert_eq!((0.1 * micrometer).in_unit(micrometer), 0.1);
    assert_eq!((0.2 * micrometer).in_unit(micrometer), 0.2);
    assert_eq!((0.7 * femtofarad).in_unit(femtofarad), 0.7);
}

#[test]
fn electrical_and_thermal_nominal_quantities_work() {
    // VoltageRate (slew rate) and I = C * dV/dt
    let sr: VoltageRate = 12.0 * (volt / microsecond);
    let dv: Voltage = sr * (250.0 * nanosecond);
    assert!((dv.in_unit(volt) - 3.0).abs() < 1e-12);
    let i_cap: Current = sr * (5.0 * picofarad);
    assert!((i_cap.in_unit(microampere) - 60.0).abs() < 1e-12);

    // Interconnect resistance per length, resistivity, conductivity
    let r_per_l: ResistancePerLength = 250.0 * (ohm / millimeter);
    let r_wire: Resistance = r_per_l * (2.0 * millimeter);
    assert!((r_wire.in_unit(ohm) - 500.0).abs() < 1e-12);

    let rho: Resistivity = 1.68e-8 * ohm_meter;
    let sigma: Conductivity = 1.0 / rho;
    assert!(((rho * sigma).into_inner() - 1.0).abs() < 1e-12);
    let r_per_m: ResistancePerLength = rho / (2.0 * square_micrometer);
    assert!((r_per_m.in_unit(ohm_per_meter) - 8400.0).abs() < 1e-6);

    // Thermal resistance & inverse temperature (TCR)
    let rth: ThermalResistance = 40.0 * kelvin_per_watt;
    let dt: TemperatureDifference = rth * (25.0 * milliwatt);
    assert!((dt.in_unit(delta_celsius) - 1.0).abs() < 1e-12);
    let gth: ThermalConductance = 1.0 / rth;
    assert!((gth.in_unit(watt / delta_kelvin) - 0.025).abs() < 1e-12);

    let tcr: InverseTemperature = 3800e-6 * reciprocal_kelvin;
    let factor = (tcr * (100.0 * delta_celsius)).into_inner();
    assert!((factor - 0.38).abs() < 1e-12);

    // Linear current density & parasitic capacitance/inductance per length
    let jmax: CurrentPerLength = 1.25 * milliampere_per_micrometer;
    let imax: Current = jmax * (4.0 * micrometer);
    assert!((imax.in_unit(milliampere) - 5.0).abs() < 1e-12);
    let j_parsed: CurrentPerLength = "1.25 mA/um".parse().unwrap();
    assert!((j_parsed.in_unit(milliampere_per_micrometer) - 1.25).abs() < 1e-12);

    let c_fringe: CapacitancePerLength = 29e-3 * femtofarad_per_micrometer;
    let c_tot: Capacitance = c_fringe * (100.0 * micrometer);
    assert!((c_tot.in_unit(femtofarad) - 2.9).abs() < 1e-12);

    let l_line: InductancePerLength = "0.5 nH/mm".parse().unwrap();
    let l_tot: Inductance = l_line * (10.0 * millimeter);
    assert!((l_tot.in_unit(nanohenry) - 5.0).abs() < 1e-12);
    assert!((l_line.in_unit(henry_per_length) - 5e-7).abs() < 1e-18);

    // Imperial mil (1/1000 inch = 25.4 um)
    let trace_w = 10.0 * imperial::mil;
    assert!((trace_w.in_unit(micrometer) - 254.0).abs() < 1e-12);
    let parsed_mil: Length = "10 mil".parse().unwrap();
    assert!((parsed_mil.in_unit(micrometer) - 254.0).abs() < 1e-12);
}
