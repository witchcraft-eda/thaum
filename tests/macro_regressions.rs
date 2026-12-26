//! Integration tests for macro regressions.

#![cfg(feature = "model")]

use thaum::f64::*;
use thaum::{QuantitySpace, linear_map, quantity_space};

#[derive(Clone, Copy, QuantitySpace)]
struct Position {
    x: Length,
}

#[test]
fn raw_and_plain_identifiers_refer_to_the_same_state_and_field() {
    let start = Position { x: 1.0 * meter };
    let sum = linear_map!(|s: Position| Position { x: s.x + s.r#x });
    assert_eq!((sum * start).x, 2.0 * meter);

    let difference = linear_map!(|r#s: Position| Position { r#x: s.x - r#s.r#x });
    assert_eq!((difference * start).x, 0.0 * meter);
}

quantity_space! {
    struct Slot => SlotRate {
        /// Width of the slot.
        r#type: Length,
    }
}

#[test]
fn generated_records_and_selectors_preserve_keyword_fields() {
    type State = Slot;
    let input = State {
        r#type: 2.0 * meter,
    };
    let gain = linear_map!(|s: State| State {
        r#type: s.r#type * 3.0
    });
    assert_eq!((gain * input).r#type, 6.0 * meter);
}
