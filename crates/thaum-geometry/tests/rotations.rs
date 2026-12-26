//! Integration tests for rotations.

macro_rules! suite {
    ($module:ident, $scalar:ty, $tolerance:expr) => {
        mod $module {
            use thaum::RotationError;
            use thaum_geometry::$module::*;

            #[cfg(feature = "autodiff")]
            #[test]
            fn exact_rotations_preserve_each_component_and_its_derivative() {
                use thaum::family;
                use thaum_autodiff::Dual;
                struct World;
                impl Frame for World {}

                let small = <$scalar>::MIN_POSITIVE;
                let large = <$scalar>::MAX * 0.75;
                for components in [[large, small, 0.0], [small; 3], [large; 3]] {
                    for (q, signs) in [
                        ([1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
                        ([0.0, 1.0, 0.0, 0.0], [1.0, -1.0, -1.0]),
                    ] {
                        let expected = std::array::from_fn::<_, 3, _>(|i| components[i] * signs[i]);
                        let ordinary = Rotation3::from_quaternion(q).unwrap();
                        assert_eq!(ordinary * (components * meter), expected * meter);
                        let framed = FrameRotation::<World, World>::new(ordinary);
                        assert_eq!(
                            framed
                                .try_transform_vector(World::vector(components * meter))
                                .unwrap(),
                            World::vector(expected * meter),
                        );

                        // Primal and tangent scales are independent, including
                        // tiny nonzero primals with very large finite tangents.
                        let tangents = [large, -small, large];
                        let vector = World::vector(Vector::from_array(std::array::from_fn(|i| {
                            Dual::new(components[i] * meter, tangents[i] * meter)
                        })));
                        let rotation =
                            <family::$module::Perturbations as thaum::QuantityFamily>::constant(
                                framed,
                            );
                        let result = rotation.try_transform_vector(vector).unwrap();
                        for i in 0..3 {
                            assert_eq!(result[i].value, expected[i] * meter);
                            assert_eq!(result[i].tangent, (tangents[i] * signs[i]) * meter);
                        }
                    }
                }

                let moving =
                    FrameRotation::<World, World, family::$module::Perturbations>::from_rotation_z(
                        Dual::new(0.0 * radian, 1.0 * radian),
                    )
                    .unwrap();
                let input = World::vector(Vector::from_array([
                    Dual::new(small * meter, large * meter),
                    Dual::new(0.0 * meter, 0.0 * meter),
                    Dual::new(0.0 * meter, 0.0 * meter),
                ]));
                let output = moving.try_transform_vector(input).unwrap();
                assert_eq!(
                    output.map(|v| v.value),
                    World::vector([small, 0.0, 0.0] * meter)
                );
                assert_eq!(
                    output.map(|v| v.tangent),
                    World::vector([large, small, 0.0] * meter)
                );
            }

            #[test]
            fn framed_and_unframed_rotations_share_extreme_scale_behavior() {
                struct World;
                impl Frame for World {}

                let tiny = <$scalar>::MIN_POSITIVE / 8.0;
                let large = <$scalar>::MAX / 4.0;
                for scale in [tiny, 1.0, large] {
                    let axis = [scale, -scale, scale];
                    let ordinary =
                        Rotation3::from_axis_angle(Vector::from_array(axis), 0.7 * radian).unwrap();
                    let framed = FrameRotation::<World, World>::from_axis_angle(
                        World::vector(axis),
                        0.7 * radian,
                    )
                    .unwrap();
                    let vector = [large, -large, 0.0] * meter;
                    let expected = ordinary * vector;
                    let actual = framed.try_transform_vector(World::vector(vector)).unwrap();
                    for i in 0..3 {
                        let a = actual[i].in_unit(meter) / large;
                        let b = expected[i].in_unit(meter) / large;
                        assert!((a - b).abs() < $tolerance);
                    }
                    let lengths = actual.map(|v| v.in_unit(meter) / large);
                    assert!((lengths.norm() - (2.0 as $scalar).sqrt()).abs() < $tolerance);
                }

                for angle in [tiny, 1e-7, 0.7, large] {
                    let axis = [angle, 0.0, 0.0] * radian;
                    let ordinary = Rotation3::from_scaled_axis(axis).unwrap();
                    let framed =
                        FrameRotation::<World, World>::from_scaled_axis(World::vector(axis))
                            .unwrap();
                    assert!(ordinary.angle_to(framed.into_unframed()).in_unit(radian) < $tolerance);
                }
            }

            #[test]
            fn coordinate_axis_constructors_are_right_handed_and_checked() {
                let constructors: [fn(Angle) -> Result<Rotation3, RotationError>; 3] = [
                    Rotation3::from_rotation_x,
                    Rotation3::from_rotation_y,
                    Rotation3::from_rotation_z,
                ];
                let inputs = [[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]];
                let expected = [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]];
                for ((construct, input), expected) in
                    constructors.into_iter().zip(inputs).zip(expected)
                {
                    let rotated = construct(90. * degree).unwrap() * (input * meter);
                    assert!((rotated - expected * meter).norm().in_unit(meter) < $tolerance);
                    for invalid in [<$scalar>::NAN, <$scalar>::INFINITY] {
                        assert!(matches!(
                            construct(invalid * radian),
                            Err(RotationError::NonFinite)
                        ));
                    }
                }
            }

            #[test]
            fn axes_composition_inverse_and_typed_vectors() {
                let x =
                    Rotation3::from_axis_angle(Vector3::new(1.0, 0.0, 0.0), 90.0 * degree).unwrap();
                let z = Rotation3::from_axis_angle(Vector3::new(0.0, 0.0, 10.0), 90.0 * degree)
                    .unwrap();
                let v = [1.0, 0.0, 0.0] * meter / second;
                let result: Vector3<Velocity> = z * v;
                assert!(
                    (result - [0.0, 1.0, 0.0] * meter / second)
                        .norm()
                        .in_unit(meter / second)
                        < $tolerance
                );
                assert!(((x * z) * v - x * (z * v)).norm().in_unit(meter / second) < $tolerance);
                assert!((z.inverse() * result - v).norm().in_unit(meter / second) < $tolerance);
                assert!((result.norm() / v.norm() - 1.0).abs() < $tolerance);
                assert!(x.angle_to(z) > Angle::ZERO);
                assert!((z.to_matrix() * v - z * v).norm().in_unit(meter / second) < $tolerance);
                assert!(
                    Rotation3::from_scaled_axis(z.scaled_axis())
                        .unwrap()
                        .angle_to(z)
                        .in_unit(radian)
                        < $tolerance
                );
            }

            #[test]
            fn checked_construction_and_slerp_cover_singular_cases() {
                assert!(matches!(
                    Rotation3::from_quaternion([0.0; 4]),
                    Err(RotationError::ZeroQuaternion)
                ));
                assert!(Rotation3::from_quaternion([<$scalar>::NAN, 0.0, 0.0, 0.0]).is_err());
                assert!(
                    Rotation3::from_axis_angle(Vector3::new(0.0, 0.0, 0.0), Angle::ZERO).is_err()
                );
                assert!(
                    Rotation3::from_axis_angle(
                        Vector3::new(0.0, 0.0, 1.0),
                        <$scalar>::INFINITY * radian
                    )
                    .is_err()
                );
                let identity = Rotation3::from_scaled_axis([0.0, 0.0, 0.0] * radian).unwrap();
                let minus_identity = Rotation3::from_quaternion([-1.0, 0.0, 0.0, 0.0]).unwrap();
                assert_eq!(identity.angle_to(minus_identity), Angle::ZERO);
                assert_eq!(
                    identity
                        .slerp(minus_identity, 0.5)
                        .unwrap()
                        .angle_to(identity),
                    Angle::ZERO
                );
                let half_turn =
                    Rotation3::from_scaled_axis([0.0, 0.0, 1.0] * (180.0 * degree)).unwrap();
                let half = identity.slerp(half_turn, 0.5).unwrap();
                assert!(
                    (identity.angle_to(half).in_unit(degree) - 90.0).abs() < $tolerance * 100.0
                );

                for t in [-0.1, 1.1, <$scalar>::NAN] {
                    assert!(identity.slerp(half_turn, t).is_err());
                }

                let tiny = Rotation3::from_scaled_axis([1e-10, 0.0, 0.0] * radian).unwrap();
                assert!((identity.angle_to(tiny).in_unit(radian) / 1e-10 - 1.0).abs() < $tolerance);
                let large = Rotation3::from_quaternion([<$scalar>::MAX; 4]).unwrap();
                let norm = large
                    .quaternion()
                    .into_iter()
                    .map(|x| x * x)
                    .sum::<$scalar>();
                assert!((norm - 1.0).abs() < $tolerance);
            }

            #[test]
            fn axis_normalization_accepts_extreme_finite_magnitudes() {
                let expected =
                    Rotation3::from_axis_angle(Vector3::new(1.0, -1.0, 1.0), 70.0 * degree)
                        .unwrap();

                for scale in [
                    <$scalar>::MAX,
                    <$scalar>::MIN_POSITIVE,
                    <$scalar>::from_bits(1),
                ] {
                    let actual = Rotation3::from_axis_angle(
                        Vector3::new(scale, -scale, scale),
                        70.0 * degree,
                    )
                    .unwrap();
                    assert!(actual.angle_to(expected).in_unit(radian) < $tolerance);
                }
                assert!(matches!(
                    Rotation3::from_axis_angle(Vector3::new(0.0, 0.0, 0.0), 1.0 * radian),
                    Err(RotationError::ZeroAxis)
                ));
                assert!(matches!(
                    Rotation3::from_axis_angle(
                        Vector3::new(0.0, <$scalar>::NAN, 0.0),
                        1.0 * radian
                    ),
                    Err(RotationError::NonFinite)
                ));
            }

            #[test]
            fn repeated_integration_preserves_rotation_and_frame_order() {
                let omega = [0.0, 0.0, 1.0] * radian / second;
                let dt = 0.001 * second;
                let mut orientation = Rotation3::identity();

                for _ in 0..1000 {
                    orientation = orientation.integrate_body(omega, dt).unwrap();
                }

                let expected = Rotation3::from_scaled_axis([0.0, 0.0, 1.0] * radian).unwrap();
                assert!(orientation.angle_to(expected).in_unit(radian) < $tolerance * 100.0);
                let initial = Rotation3::from_scaled_axis([1.0, 0.0, 0.0] * radian).unwrap();
                let increment = Rotation3::from_scaled_axis(omega * dt).unwrap();
                assert!(
                    initial
                        .integrate_body(omega, dt)
                        .unwrap()
                        .angle_to(initial * increment)
                        .in_unit(radian)
                        < $tolerance
                );
                assert!(
                    initial
                        .integrate_world(omega, dt)
                        .unwrap()
                        .angle_to(increment * initial)
                        .in_unit(radian)
                        < $tolerance
                );
            }

            #[cfg(feature = "serde")]
            #[test]
            fn serde_checks_and_normalizes_quaternions() {
                let rotation: Rotation3 = serde_json::from_str("[2,0,0,0]").unwrap();
                assert_eq!(rotation.angle_to(Rotation3::identity()), Angle::ZERO);
                assert!(serde_json::from_str::<Rotation3>("[0,0,0,0]").is_err());
                let encoded = serde_json::to_string(&rotation).unwrap();
                assert!(
                    serde_json::from_str::<Rotation3>(&encoded)
                        .unwrap()
                        .angle_to(rotation)
                        .in_unit(radian)
                        < $tolerance
                );
            }
        }
    };
}
suite!(f32, f32, 2e-6);
suite!(f64, f64, 2e-14);
