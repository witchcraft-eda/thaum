//! Exact decimal inputs and certified output conversion in both precisions.
use thaum_interval::{BoundsCheck, Enclosure, EnclosureError};

fn main() -> Result<(), EnclosureError> {
    {
        use thaum::f64::*;
        let distance = Enclosure::<Length>::parse_bounds("1.99 cm", "2.01 cm")?;
        let time = Enclosure::<Time>::parse_bounds("0.9 s", "1.1 s")?;
        let speed = distance.checked_div(time)?;
        assert_eq!(
            speed.check_bounds("0 m/s", "0.03 m/s")?,
            BoundsCheck::Within
        );
        let (lo, hi) = speed
            .in_unit(meter / second)?
            .decimal_bounds(8)
            .ok_or(EnclosureError::Empty)?;
        println!("f64 speed in [{lo}, {hi}] m/s");
    }
    {
        use thaum::f32::*;
        let distance = Enclosure::<Length>::parse_bounds("1.99 cm", "2.01 cm")?;
        let time = Enclosure::<Time>::parse_bounds("0.9 s", "1.1 s")?;
        let speed = distance.checked_div(time)?;
        assert_eq!(
            speed.check_bounds("0 m/s", "0.03 m/s")?,
            BoundsCheck::Within
        );
        let (lo, hi) = speed
            .in_unit(meter / second)?
            .decimal_bounds(8)
            .ok_or(EnclosureError::Empty)?;
        println!("f32 speed in [{lo}, {hi}] m/s");
    }
    Ok(())
}
