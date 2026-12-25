use thaum::{
    ScalarStorage,
    f64::{Length, Temperature, kelvin, meter},
};

#[test]
fn scalar_storage_round_trips_bits_and_preserves_exclusive_access() {
    let payload = f64::from_bits(0x7ff8_1234_5678_90ab);
    let mut data = [-0.0, payload];
    let ptr = data.as_ptr();
    let typed = Length::from_scalars_mut(&mut data);
    assert_eq!(ptr, Length::scalars(typed).as_ptr());
    assert_eq!(typed[0].in_unit(meter).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(Length::scalars(typed)[1].to_bits(), payload.to_bits());
    typed[1] = 3.0 * meter;
    assert_eq!(data[1], 3.);
    let temps = Temperature::from_scalars(&[273.15, 300.0]);
    assert_eq!(temps[0].in_unit(kelvin), 273.15);
}

#[cfg(feature = "linear")]
#[test]
fn casting_preserves_logical_strides_and_padding() {
    use broomstick_views::MatrixViewMut;
    let mut values = [
        1.0 * meter,
        2.0 * meter,
        3.0 * meter,
        4.0 * meter,
        5.0 * meter,
        6.0 * meter,
    ];
    let mut matrix = MatrixViewMut::from_row_major(&mut values, 2, 3).unwrap();
    Length::scalar_view_mut(matrix.transpose_mut())[(2, 0)] = 9.;
    assert_eq!(values[2], 9. * meter);
    assert_eq!(values[4], 5. * meter);
}
