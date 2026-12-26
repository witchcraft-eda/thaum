//! Integration tests for grids.

use thaum::f64::*;

#[test]
fn interval_count_and_endpoints_avoid_accumulated_roundoff() {
    let mut intervals = (0.0 * second..=100.0 * second).intervals(0.1 * second);
    assert_eq!(intervals.len(), 1_000);
    let mut previous = Time::ZERO;
    let mut total = Time::ZERO;

    for interval in intervals.by_ref() {
        assert_eq!(interval.start, previous);
        assert!(interval.end > interval.start);
        assert!((interval.width.in_unit(second) - 0.1).abs() < 1e-13);
        total += interval.width;
        previous = interval.end;
    }
    assert_eq!(previous, 100.0 * second);
    assert_eq!(total, 100.0 * second);
    assert_eq!(intervals.len(), 0);
    assert!(intervals.next().is_none());
    assert_eq!(
        (Time::ZERO..=100.0 * second)
            .steps(100.0 * millisecond)
            .count(),
        1_000
    );
}

#[test]
fn f32_endpoint_noise_does_not_drop_a_step() {
    use thaum::f32::*;
    let intervals = (Time::ZERO..=100.0 * second).intervals(0.1 * second);
    assert_eq!(intervals.len(), 1_000);
    assert_eq!(intervals.last().unwrap().end, 100.0 * second);
}

#[test]
fn incomplete_steps_are_omitted_and_reverse_ranges_are_empty() {
    let intervals: Vec<_> = (2.0 * second..=3.0 * second)
        .intervals(0.3 * second)
        .collect();
    assert_eq!(intervals.len(), 3);
    assert!((intervals.last().unwrap().end.in_unit(second) - 2.9).abs() < 1e-14);
    assert_eq!((Time::ZERO..=0.9 * second).steps(1.0 * second).count(), 0);
    assert_eq!((Time::ZERO..=Time::ZERO).steps(1.0 * second).count(), 0);
    assert_eq!((1.0 * second..=Time::ZERO).steps(1.0 * second).count(), 0);
}

#[test]
fn grids_work_for_quantities_other_than_time() {
    let widths: Vec<_> = (0.0 * mole / liter..=1.0 * mole / liter)
        .steps(0.25 * mole / liter)
        .collect();
    assert_eq!(widths, vec![0.25 * mole / liter; 4]);
}

#[test]
fn invalid_grid_parameters_are_rejected() {
    for width in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            std::panic::catch_unwind(|| (Time::ZERO..=second * 1.0).steps(width * second)).is_err()
        );
    }
    assert!(
        std::panic::catch_unwind(|| (Time::ZERO..=f64::INFINITY * second).steps(second * 1.0))
            .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| (Time::ZERO..=second * 1.0).steps(1e-20 * second)).is_err()
    );
    assert!(
        std::panic::catch_unwind(|| (1e20 * second..=(1e20 + 1e6) * second)
            .steps(second * 1.0)
            .next())
        .is_err()
    );
}

#[test]
fn long_single_precision_grids_do_not_snap_real_remainders() {
    use thaum::f32::*;

    for end in [999999.25, 999999.75] {
        let intervals = (Time::ZERO..=end * second).intervals(1.0 * second);
        assert_eq!(intervals.len(), 999999);
        let last = intervals.last().unwrap();
        assert_eq!(last.width, 1.0 * second);
        assert_eq!(last.end, 999999.0 * second);
    }
}

#[test]
fn endpoint_rounding_still_includes_decimal_grids() {
    let intervals = (Time::ZERO..=0.3 * second).intervals(0.1 * second);
    assert_eq!(intervals.len(), 3);
    assert_eq!(intervals.last().unwrap().end, 0.3 * second);
    let intervals = (1.0 * second..=1.3 * second).intervals(0.1 * second);
    assert_eq!(intervals.len(), 3);
    assert_eq!(intervals.last().unwrap().end, 1.3 * second);
}

#[test]
fn nearby_endpoints_at_large_offsets_do_not_turn_short_spans_into_full_steps() {
    let start = 1e16 * second;
    let end = (1e16 + 2.0) * second;
    assert_eq!((start..=end).steps(4.0 * second).len(), 0);
    assert_eq!((start..=end).steps(2.5 * second).len(), 0);
}

#[test]
fn checked_grids_report_invalid_parameters_and_stop_on_precision_loss() {
    use thaum::GridError;
    assert!(matches!(
        (Time::ZERO..=1.0 * second).try_steps(Time::ZERO),
        Err(GridError::InvalidStep)
    ));
    let mut steps = (1e16 * second..=(1e16 + 10.0) * second)
        .try_steps(1.0 * second)
        .unwrap();
    assert_eq!(
        steps.next(),
        Some(Err(GridError::UnresolvedStep { index: 0 }))
    );
    assert!(steps.next().is_none());
}
