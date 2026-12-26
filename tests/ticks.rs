//! Integration tests for ticks.

use thaum::{Grid, GridError, Rounding, f64::*};

#[test]
fn negative_coordinates_and_half_steps_respect_rounding_policy() {
    let grid = Grid::new(2.0 * meter).unwrap();
    for (x, nearest, even, floor, ceil, trunc) in [
        (-5., -3, -2, -3, -2, -2),
        (-3., -2, -2, -2, -1, -1),
        (0., 0, 0, 0, 0, 0),
        (1., 1, 0, 0, 1, 0),
        (3.5, 2, 2, 1, 2, 1),
    ] {
        let value = x * meter;
        assert_eq!(grid.to_ticks(value), Ok(nearest));
        assert_eq!(grid.to_ticks_with(value, Rounding::NearestEven), Ok(even));
        assert_eq!(grid.to_ticks_with(value, Rounding::Floor), Ok(floor));
        assert_eq!(grid.to_ticks_with(value, Rounding::Ceil), Ok(ceil));
        assert_eq!(grid.to_ticks_with(value, Rounding::TowardZero), Ok(trunc));
        assert_eq!(grid.round(value), grid.from_ticks(nearest));
    }
}

#[test]
fn shifted_temperature_ticks_use_differences() {
    let start = celsius.at(20.0);
    let step = (celsius.at(21.0)) - start;
    let grid = Grid::with_origin(start, step).unwrap();
    assert_eq!(grid.origin(), start);
    assert_eq!(grid.step(), step);
    assert_eq!(grid.round(celsius.at(18.9)), Ok(celsius.at(19.0)));
    assert_eq!(grid.to_ticks(celsius.at(19.0)), Ok(-1));
}

#[test]
fn directed_rounding_is_stable_across_precision_changes() {
    use thaum::f32::*;
    let grid = Grid::with_origin(0.15 * second, 0.01 * second).unwrap();
    for tick in -500..=500 {
        let point = grid.from_ticks(tick).unwrap();
        for policy in [Rounding::Floor, Rounding::Ceil, Rounding::TowardZero] {
            assert_eq!(grid.to_ticks_with(point, policy), Ok(tick));
        }
    }

    let tiny = f64::from_bits(1);
    let huge = Grid::new(f64::MAX).unwrap();
    assert_eq!(huge.to_ticks_with(tiny, Rounding::Ceil), Ok(1));
    assert_eq!(huge.to_ticks_with(-tiny, Rounding::Floor), Ok(-1));
    let offset = Grid::with_origin(-f64::MAX, f64::MAX).unwrap();
    assert_eq!(offset.to_ticks(f64::MAX), Ok(2));
}

#[test]
fn invalid_or_ambiguous_ticks_return_errors() {
    for step in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            Grid::new(step * meter),
            Err(GridError::InvalidStep)
        ));
    }
    assert!(matches!(
        Grid::with_origin(f64::NAN, 1.0),
        Err(GridError::InvalidBounds)
    ));
    assert!(matches!(
        Grid::with_origin(1e20, 1.0),
        Err(GridError::UnresolvedTick { .. })
    ));

    let grid = Grid::new(1.0_f32).unwrap();
    assert_eq!(grid.to_ticks(f32::NAN), Err(GridError::InvalidCoordinate));
    assert_eq!(grid.to_ticks(f32::MAX), Err(GridError::TickOutOfRange));
    assert_eq!(grid.from_ticks(i64::MIN), Err(GridError::TickOutOfRange));
    assert!(matches!(
        grid.from_ticks(1 << 24),
        Err(GridError::UnresolvedTick { .. })
    ));
    assert!(matches!(
        Grid::new(f64::MAX).unwrap().from_ticks(2),
        Err(GridError::OutsideDomain { .. })
    ));
}

#[test]
fn raw_readings_keep_midpoints_in_the_instrument_scale() {
    let grid = Grid::new(micrometer.reading(100.0)).unwrap();
    for (x, tick) in [(150.0, 2), (-150.0, -2), (650.0, 7), (-650.0, -7)] {
        assert_eq!(grid.to_ticks(micrometer.reading(x)), Ok(tick));
    }
    assert_eq!(
        grid.to_ticks(micrometer.reading(150.0_f64.next_down())),
        Ok(1)
    );
    let grid = Grid::with_origin(celsius.reading(20.0), delta_celsius.reading(2.0)).unwrap();
    assert_eq!(grid.round(celsius.reading(17.0)), Ok(celsius.reading(16.0)));
}

#[test]
fn integer_grids_use_the_full_signed_range() {
    use thaum::IntegerGrid;

    let grid = IntegerGrid::new(1).unwrap();
    for x in [i64::MIN, i64::MAX, (1 << 54) + 1] {
        assert_eq!(grid.round(x), Ok(x));
    }
    assert_eq!(IntegerGrid::new(0), Err(GridError::InvalidStep));
    let shifted = IntegerGrid::with_origin(i64::MIN, i64::MAX).unwrap();
    assert_eq!(shifted.to_ticks(i64::MAX - 1), Ok(2));
    assert_eq!(shifted.from_ticks(2), Ok(i64::MAX - 1));
    assert_eq!(shifted.from_ticks(3), Err(GridError::IntegerOverflow));
    assert_eq!(
        IntegerGrid::with_origin(1, 1).unwrap().to_ticks(i64::MIN),
        Err(GridError::IntegerOverflow)
    );
    let grid = IntegerGrid::new(10).unwrap();
    for (input, even, floor, ceil, trunc) in [
        (25, 2, 2, 3, 2),
        (-25, -2, -3, -2, -2),
        (-15, -2, -2, -1, -1),
    ] {
        assert_eq!(grid.to_ticks_with(input, Rounding::NearestEven), Ok(even));
        assert_eq!(grid.to_ticks_with(input, Rounding::Floor), Ok(floor));
        assert_eq!(grid.to_ticks_with(input, Rounding::Ceil), Ok(ceil));
        assert_eq!(grid.to_ticks_with(input, Rounding::TowardZero), Ok(trunc));
    }
}
