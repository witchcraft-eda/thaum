//! Integration tests for scalar storage.

use thaum::{
    Number, ScalarStorage, f32 as q32,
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
    assert_eq!(data[1], 3.0);

    let mut raw_temps = [273.15_f64, 300.0];
    let temps_mut = Temperature::from_scalars_mut(&mut raw_temps);
    temps_mut[0] = Temperature::from_kelvin(293.15);

    assert_eq!(Temperature::scalars(temps_mut), &[293.15, 300.0]);
    assert_eq!(raw_temps[0], 293.15);

    let temps = Temperature::from_scalars(&[273.15, 300.0]);
    assert_eq!(temps[0].in_unit(kelvin), 273.15);
}

#[test]
fn scalar_storage_f32_numbers_and_empty_slices() {
    let payload = f32::from_bits(0x7fc1_2345);
    let mut raw = [-0.0_f32, payload, 4.5_f32];

    let lengths = q32::Length::from_scalars_mut(&mut raw);
    lengths[2] = 9.0 * q32::meter;

    assert_eq!(
        q32::Length::scalars(lengths)[0].to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(
        q32::Length::scalars(lengths)[1].to_bits(),
        payload.to_bits()
    );
    assert_eq!(raw[2], 9.0_f32);

    let mut nums = [Number::from_inner(1.0_f64), Number::from_inner(2.0_f64)];
    let raw_nums = Number::<f64>::scalars_mut(&mut nums);
    raw_nums[0] = -3.5;

    assert_eq!(nums[0].into_inner(), -3.5);
    assert!(Length::scalars(&[]).is_empty());
    assert!(Length::from_scalars(&[]).is_empty());
    assert!(q32::Temperature::scalars(&[]).is_empty());

    let mut empty_f64: [f64; 0] = [];
    assert!(Length::from_scalars_mut(&mut empty_f64).is_empty());
}

#[test]
fn scalar_storage_box_transfers_preserve_allocation_and_empty_boxes() {
    let boxed: Box<[Length]> = vec![1.0 * meter, 2.5 * meter, -4.0 * meter].into_boxed_slice();
    let ptr = boxed.as_ptr() as usize;

    let raw_box: Box<[f64]> = Length::into_scalar_box(boxed);
    assert_eq!(raw_box.as_ptr() as usize, ptr);
    assert_eq!(&*raw_box, &[1.0, 2.5, -4.0]);

    let typed_box: Box<[Length]> = Length::from_scalar_box(raw_box);
    assert_eq!(typed_box.as_ptr() as usize, ptr);
    assert_eq!(&*typed_box, &[1.0 * meter, 2.5 * meter, -4.0 * meter]);

    let temp_box: Box<[Temperature]> =
        Temperature::from_scalar_box(vec![273.15, 373.15].into_boxed_slice());
    let temp_raw = Temperature::into_scalar_box(temp_box);
    assert_eq!(&*temp_raw, &[273.15, 373.15]);

    let empty: Box<[Length]> = Vec::new().into_boxed_slice();
    let empty_raw = Length::into_scalar_box(empty);
    assert!(empty_raw.is_empty());

    let empty_back: Box<[Length]> = Length::from_scalar_box(empty_raw);
    assert!(empty_back.is_empty());
}

#[cfg(feature = "linear")]
#[test]
fn casting_preserves_logical_strides_padding_and_complex_layouts() {
    use broomstick_views::{MatrixView, MatrixViewMut, VectorView, VectorViewMut};
    use thaum::Complex;
    use thaum::f64::{Voltage, volt};

    let mut values = [
        1.0 * meter,
        2.0 * meter,
        3.0 * meter,
        4.0 * meter,
        5.0 * meter,
        6.0 * meter,
    ];

    let mut matrix = MatrixViewMut::from_row_major(&mut values, 2, 3).unwrap();
    Length::scalar_view_mut(matrix.transpose_mut())[(2, 0)] = 9.0;

    let ro = MatrixView::from_row_major(&values, 2, 3).unwrap();
    assert_eq!(Length::scalar_view(ro)[(0, 2)], 9.0);
    assert_eq!(values[2], 9.0 * meter);
    assert_eq!(values[4], 5.0 * meter);

    let mut vec_vals = [1.0 * meter, 2.0 * meter, 3.0 * meter, 4.0 * meter];
    let vec_mut = VectorViewMut::from_slice(&mut vec_vals);
    Length::scalar_vector_view_mut(vec_mut)[2] = 7.5;

    let vec_ro = VectorView::from_slice(&vec_vals);
    assert_eq!(Length::scalar_vector_view(vec_ro)[2], 7.5);

    let mut phasors = [
        Complex::new(1.0 * volt, 2.0 * volt),
        Complex::new(3.0 * volt, -4.0 * volt),
    ];

    let raw_phasors = Complex::<Voltage>::scalars_mut(&mut phasors);
    raw_phasors[1] = Complex::from_cartesian(5.0, 6.0);

    assert_eq!(phasors[1], Complex::new(5.0 * volt, 6.0 * volt));

    let boxed_phasors: Box<[Complex<Voltage>]> = phasors.into();
    let raw_boxed = Complex::<Voltage>::into_scalar_box(boxed_phasors);
    let back_boxed = Complex::<Voltage>::from_scalar_box(raw_boxed);
    assert_eq!(back_boxed[0], Complex::new(1.0 * volt, 2.0 * volt));
    assert_eq!(back_boxed[1], Complex::new(5.0 * volt, 6.0 * volt));
}
