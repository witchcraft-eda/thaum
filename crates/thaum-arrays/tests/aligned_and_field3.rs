//! Integration tests for TH19 SIMD-aligned buffers (`AlignedQuantityBuffer<Q, 64/128>`),
//! 3D SoA/AoSoA typed field containers (`Field3SoA`, `Field3AoSoA`), and `thaum-simd`
//! vector/view arithmetic integration.

use thaum::assert_close;
use thaum_arrays::f64::*;
use thaum_arrays::{AlignedQuantityBuffer, Field3AoSoA, Field3SoA};

#[test]
fn aligned_quantity_buffer_64_and_128_byte_alignment_and_simd_ops() {
    for &len in &[1usize, 2, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 257] {
        let mut a64: AlignedQuantityBuffer<Voltage, 64> =
            AlignedQuantityBuffer::try_from_fn(len, |i| (i as f64 + 1.0) * volt).unwrap();
        let b64: AlignedQuantityBuffer<Voltage, 64> =
            AlignedQuantityBuffer::try_from_fn(len, |i| ((i % 7) as f64 - 2.0) * volt).unwrap();

        assert_eq!(AlignedQuantityBuffer::<Voltage, 64>::alignment(), 64);
        assert!(a64.is_aligned());
        assert_eq!(a64.as_ptr() as usize % 64, 0);
        assert_eq!(b64.as_ptr() as usize % 64, 0);

        // Clone preserves strict 64-byte alignment.
        let cloned = a64.clone();
        assert_eq!(cloned.as_ptr() as usize % 64, 0);
        assert_eq!(cloned, a64);

        // 128-byte Apple Silicon cache-line alignment.
        let disp64: AlignedQuantityBuffer<Length, 64> =
            AlignedQuantityBuffer::try_from_fn(len, |i| (i as f64 + 1.0) * meter).unwrap();
        let force128: AlignedQuantityBuffer<Force, 128> =
            AlignedQuantityBuffer::try_from_fn(len, |i| (i as f64 * 0.25 + 0.5) * newton).unwrap();
        assert_eq!(AlignedQuantityBuffer::<Force, 128>::alignment(), 128);
        assert!(force128.is_aligned());
        assert_eq!(force128.as_ptr() as usize % 128, 0);
        assert_eq!(force128.clone().as_ptr() as usize % 128, 0);

        // Typed SIMD dot product: Length · Force -> Energy!
        let work: Energy = disp64.dot(&force128).unwrap();
        let expected_w: f64 = (0..len)
            .map(|i| (i as f64 + 1.0) * (i as f64 * 0.25 + 0.5))
            .sum();
        assert_close!(
            work,
            expected_w * joule,
            Tolerance::from_relative(1e-12).unwrap()
        );

        // In-place SIMD arithmetic.
        let orig = a64.clone();
        a64.try_add_assign(&b64).unwrap();
        a64.try_sub_assign(&b64).unwrap();
        assert_eq!(a64, orig);

        a64.axpy(2.0, &b64).unwrap();
        a64.scale(0.5);
        for i in 0..len {
            let expected = f64::midpoint(orig[i].in_unit(volt), 2.0 * b64[i].in_unit(volt));
            assert!((a64[i].in_unit(volt) - expected).abs() < 1e-12);
        }

        // Works directly as backing storage for DynamicVector<Q, AlignedQuantityBuffer<Q, 64>>!
        let dv = DynamicVector::from(a64.as_slice().to_vec());
        assert_close!(
            a64.norm_l2(),
            dv.view().norm(),
            Tolerance::from_relative(1e-13).unwrap()
        );
    }

    // Empty aligned buffers allocate nothing and report aligned.
    let empty64 = AlignedQuantityBuffer::<Length, 64>::new();
    assert!(empty64.is_empty());
    assert!(empty64.is_aligned());
    assert_eq!(empty64.norm_l2(), Length::ZERO);
}

#[test]
fn field3_soa_and_aosoa_round_trips_and_typed_3d_physics() {
    for &n in &[0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 65] {
        let positions: Vec<[Length; 3]> = (0..n)
            .map(|i| {
                let k = i as f64 + 1.0;
                [k * meter, (2.0 * k) * meter, (-0.5 * k) * meter]
            })
            .collect();
        let forces: Vec<[Force; 3]> = (0..n)
            .map(|i| {
                let k = (i % 5) as f64 + 0.5;
                [-k * newton, (3.0 * k) * newton, (2.0 * k) * newton]
            })
            .collect();

        let mut r_soa: Field3SoA<Length, 64> = Field3SoA::from_aos(&positions).unwrap();
        let f_soa: Field3SoA<Force, 64> = Field3SoA::from_aos(&forces).unwrap();
        assert!(r_soa.is_aligned());
        assert_eq!(r_soa.len(), n);
        assert_eq!(r_soa.to_aos(), positions);

        let mut r_aosoa4: Field3AoSoA<Length, 4> = r_soa.to_aosoa::<4>().unwrap();
        let r_aosoa8: Field3AoSoA<Length, 8> = Field3AoSoA::from_aos(&positions).unwrap();
        let f_aosoa8: Field3AoSoA<Force, 8> = f_soa.to_aosoa::<8>().unwrap();

        assert_eq!(r_aosoa4.to_soa::<64>().unwrap(), r_soa);
        assert_eq!(r_aosoa8.to_aos(), positions);
        assert_eq!(r_aosoa8.block_count(), n.div_ceil(8));

        // Pointwise 3D dot product: Length · Force -> Energy!
        let mut work_soa = vec![Energy::ZERO; n];
        let mut work_aosoa = vec![Energy::ZERO; n];
        r_soa.dot_field_into(&f_soa, &mut work_soa).unwrap();
        r_aosoa8.dot_field_into(&f_aosoa8, &mut work_aosoa).unwrap();

        for i in 0..n {
            let exp: Energy =
                thaum::Vector::from_array(positions[i]).dot(thaum::Vector::from_array(forces[i]));
            assert_close!(work_soa[i], exp, Tolerance::from_relative(1e-13).unwrap());
            assert_eq!(work_soa[i], work_aosoa[i]);
        }

        // Pointwise 3D cross product: Length × Force -> Torque!
        let mut torque_soa: Field3SoA<Torque, 64> = Field3SoA::try_zeros(n).unwrap();
        let mut torque_aosoa: Field3AoSoA<Torque, 8> = Field3AoSoA::try_zeros(n).unwrap();
        r_soa.cross_into(&f_soa, &mut torque_soa).unwrap();
        r_aosoa8.cross_into(&f_aosoa8, &mut torque_aosoa).unwrap();
        assert_eq!(torque_aosoa.to_soa::<64>().unwrap(), torque_soa);

        for i in 0..n {
            let expected = thaum::Vector::from_array(positions[i])
                .cross(thaum::Vector::from_array(forces[i]))
                .into_array();
            let actual = torque_soa.get(i).unwrap();

            for c in 0..3 {
                assert_close!(
                    actual[c],
                    expected[c],
                    Tolerance::from_relative(1e-13).unwrap()
                );
            }
        }

        // Magnitudes and Frobenius norms match across SoA and AoSoA.
        let mut mag_soa = vec![Length::ZERO; n];
        let mut mag_aosoa = vec![Length::ZERO; n];
        r_soa.magnitudes_into(&mut mag_soa).unwrap();
        r_aosoa8.magnitudes_into(&mut mag_aosoa).unwrap();
        assert_eq!(mag_soa, mag_aosoa);

        assert_close!(
            r_soa.frobenius_norm(),
            r_aosoa8.frobenius_norm(),
            Tolerance::from_relative(1e-13).unwrap()
        );

        // SIMD in-place arithmetic on SoA and AoSoA agree identically (including partial tails).
        let delta_soa = r_soa.clone();
        let delta_aosoa4 = r_aosoa4.clone();
        r_soa.axpy(1.5, &delta_soa).unwrap();
        r_aosoa4.axpy(1.5, &delta_aosoa4).unwrap();
        r_soa.scale(0.4);
        r_aosoa4.scale(0.4);
        assert_eq!(r_aosoa4.to_soa::<64>().unwrap(), r_soa);
    }
}

#[test]
fn dynamic_vector_and_view_simd_methods_match_scalar_reference() {
    let mut disp = DynamicVector::from_vec((1..=37).map(|i| (i as f64) * meter).collect());
    let delta = DynamicVector::from_vec((1..=37).map(|i| (i as f64 * 0.5) * meter).collect());
    let force =
        DynamicVector::from_vec((1..=37).map(|i| ((i % 7) as f64 - 2.0) * newton).collect());

    let mut scalar_disp = disp.clone();
    scalar_disp.try_add_assign(&delta).unwrap();
    disp.try_add_assign_simd(&delta).unwrap();
    assert_eq!(disp, scalar_disp);

    scalar_disp.axpy(2.25, &delta).unwrap();
    disp.axpy_simd(2.25, &delta).unwrap();
    assert_eq!(disp, scalar_disp);

    scalar_disp.scale(0.75);
    disp.scale_simd(0.75);
    assert_eq!(disp, scalar_disp);

    let w_simd: Energy = disp.dot_simd(&force).unwrap();
    let w_view_simd: Energy = disp.view().dot_simd(force.view()).unwrap();
    let w_acc: Energy = disp.view().dot_accurate(force.view()).unwrap();
    assert_close!(w_simd, w_acc, Tolerance::from_relative(1e-13).unwrap());
    assert_eq!(w_simd, w_view_simd);

    assert_close!(
        disp.norm_l2_simd(),
        disp.view().norm(),
        Tolerance::from_relative(1e-14).unwrap()
    );
}
