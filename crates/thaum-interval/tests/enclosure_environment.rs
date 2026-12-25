//! Floating control registers are thread-local. This isolated test temporarily
//! changes only its worker threads' modes and restores each original register.
#![cfg(target_arch = "aarch64")]
use thaum_arrays::QuantityMatrixViewExt;
use thaum_interval::Enclosure;

fn read_control() -> u64 {
    let value;
    // Read the thread's architectural FP control register.
    unsafe {
        std::arch::asm!("mrs {value}, fpcr",value=out(reg)value,options(nostack,preserves_flags));
    }
    value
}

fn write_control(value: u64) {
    // Changes affect this thread only; Restore restores the original on unwind.
    unsafe {
        std::arch::asm!("msr fpcr, {value}",value=in(reg)value,options(nostack,preserves_flags));
    }
}
struct Restore(u64);
impl Drop for Restore {
    fn drop(&mut self) {
        write_control(self.0);
    }
}

#[test]
fn directed_bits_survive_rounding_modes_flush_to_zero_and_concurrent_threads() {
    let workers: Vec<_> = (0..4u64)
        .map(|mode| {
            std::thread::spawn(move || {
                let original = read_control();
                let _restore = Restore(original);
                let parsed64 = Enclosure::<f64>::parse_bounds(
                    "1.23456789012345e-200",
                    "1.23456789012346e-200",
                )
                .unwrap();
                let parsed32 = Enclosure::<f32>::parse_bounds("1.234567e-20", "1.234568e-20")
                    .unwrap();
                let mixed64 = Enclosure::<thaum::f64::Temperature>::parse_bounds(
                    "0 degC",
                    "273.15 K",
                )
                .unwrap();
                let mixed32 = Enclosure::<thaum::f32::Length>::parse_bounds("1 in", "2.54 cm")
                    .unwrap();

                let altered = (original & !(3 << 22)) | (mode << 22) | (1 << 24);

                write_control(altered);
                for _ in 0..20 {
                    assert_eq!(
                        Enclosure::<f64>::parse_bounds(
                            "1.23456789012345e-200",
                            "1.23456789012346e-200",
                        )
                        .unwrap(),
                        parsed64,
                    );
                    assert_eq!(
                        Enclosure::<f32>::parse_bounds("1.234567e-20", "1.234568e-20").unwrap(),
                        parsed32,
                    );
                    assert_eq!(
                        Enclosure::<thaum::f64::Temperature>::parse_bounds("0 degC", "273.15 K")
                            .unwrap(),
                        mixed64,
                    );
                    assert_eq!(
                        Enclosure::<thaum::f32::Length>::parse_bounds("1 in", "2.54 cm").unwrap(),
                        mixed32,
                    );
                    assert!(Enclosure::<f64>::parse_bounds("2 m","1 m").is_err());
                    assert_eq!(read_control(),altered);
                    macro_rules! batch {
                        ($f:ident,$u:ty) => {{
                            use thaum_interval as enclosure;
                            use thaum::{Matrix, Vector, Zero};
                            use thaum_arrays::{MatrixView, MatrixViewMut};
                            let tiny = Enclosure::point(std::hint::black_box($f::from_bits(1))).unwrap();
                            assert_eq!(tiny.midpoint().unwrap().to_bits(), 1);
                            let zero_tiny = Enclosure::<$f>::from_bounds(0.0, $f::from_bits(1)).unwrap();
                            assert_eq!(zero_tiny.midpoint().unwrap().to_bits(), 1 as $u << (<$u>::BITS - 1));
                            let negative_tiny = $f::from_bits((1 as $u << (<$u>::BITS - 1)) | 1);
                            let near_max = Enclosure::<$f>::from_bounds(negative_tiny, $f::MAX).unwrap();
                            let half_max_bits = $f::MAX.to_bits() - (1 as $u << ($f::MANTISSA_DIGITS - 1));
                            assert_eq!(near_max.midpoint().unwrap().to_bits(), half_max_bits - 1);
                            let absolute_zero = Enclosure::<thaum::$f::Temperature>::parse_bounds("-273.15 degC", "-273.15 degC").unwrap();
                            let (lo, hi) = absolute_zero.bounds().unwrap();
                            use thaum_interval::EnclosureValue;
                            assert_eq!((lo.into_endpoint().to_bits(), hi.into_endpoint().to_bits()), (1 as $u << (<$u>::BITS - 1), 0));
                            let half = Enclosure::point(0.5 as $f).unwrap();
                            let fixed = Matrix::from_array([[tiny; 2]; 2]);
                            let factors = Matrix::from_array([[half; 2]; 2]);
                            let fixed_product = fixed * factors;
                            for row in fixed_product.into_array() {
                                for value in row {
                                    let (lo, hi) = value.bounds().unwrap();
                                    assert_eq!((lo.to_bits(), hi.to_bits()), (1 as $u << (<$u>::BITS - 1), 2));
                                }
                            }
                            let tiny_vector = Vector::from_array([tiny; 2]);
                            let half_vector = Vector::from_array([half; 2]);
                            let (lo, hi) = tiny_vector.dot(half_vector).bounds().unwrap();
                            assert_eq!((lo.to_bits(), hi.to_bits()), (1 as $u << (<$u>::BITS - 1), 2));
                            for value in (fixed * half_vector).into_array() {
                                let (lo, hi) = value.bounds().unwrap();
                                assert_eq!((lo.to_bits(), hi.to_bits()), (1 as $u << (<$u>::BITS - 1), 2));
                            }
                            assert_eq!(read_control(), altered);
                            let values = [tiny; 4];
                            let halves = [half; 4];
                            let mut out = [Enclosure::empty(); 4];
                            enclosure::add_into(&values, &values, &mut out).unwrap();
                            for x in out { let (a,b)=x.bounds().unwrap();assert_eq!((a.to_bits(),b.to_bits()),(2,2)); }
                            enclosure::mul_into(&values, &halves, &mut out).unwrap();
                            for x in out { let (a,b)=x.bounds().unwrap();assert_eq!((a.to_bits(),b.to_bits()),(1 as $u << (<$u>::BITS-1),1)); }
                            enclosure::checked_div_into(&values, &halves, &mut out).unwrap();
                            for x in out { let (a,b)=x.bounds().unwrap();assert_eq!((a.to_bits(),b.to_bits()),(2,2)); }
                            let (a,b)=enclosure::sum(&values).bounds().unwrap();assert_eq!((a.to_bits(),b.to_bits()),(4,4));
                            let (a,b)=enclosure::dot(&values,&halves).unwrap().bounds().unwrap();assert_eq!((a.to_bits(),b.to_bits()),(1 as $u << (<$u>::BITS-1),4));
                            MatrixView::from_row_major(&values,2,2).unwrap().matmul_into(
                                MatrixView::from_row_major(&halves,2,2).unwrap(),
                                MatrixViewMut::from_row_major(&mut out,2,2).unwrap()).unwrap();
                            for x in out {let (a,b)=x.bounds().unwrap();assert_eq!((a.to_bits(),b.to_bits()),(1 as $u << (<$u>::BITS-1),2));}
                            let zeros = [Enclosure::<$f>::zero();4];
                            assert!(enclosure::checked_div_into(&values,&zeros,&mut out).is_err());
                            let after=read_control();

                            assert_eq!(after,altered);

                        }};
                    }
                    batch!(f32,u32);
                    batch!(f64,u64);
                    let tiny = Enclosure::point(std::hint::black_box(f64::from_bits(1))).unwrap();
                    let (a, b) = (tiny + tiny).bounds().unwrap();
                    assert_eq!((a.to_bits(), b.to_bits()), (2, 2));
                    let half = Enclosure::point(0.5f64).unwrap();
                    let (a, b) = (tiny * half).bounds().unwrap();
                    assert_eq!((a.to_bits(), b.to_bits()), (1 << 63, 1));
                    let tiny = Enclosure::point(std::hint::black_box(f32::from_bits(1))).unwrap();
                    let (a, b) = (tiny + tiny).bounds().unwrap();
                    assert_eq!((a.to_bits(), b.to_bits()), (2, 2));
                    let half = Enclosure::point(0.5f32).unwrap();
                    let (a, b) = (tiny * half).bounds().unwrap();
                    assert_eq!((a.to_bits(), b.to_bits()), (1 << 31, 1));
                    assert_eq!(
                        Enclosure::point(4.0f64)
                            .unwrap()
                            .sqrt()
                            .unwrap()
                            .bounds()
                            .unwrap(),
                        (2.0, 2.0)
                    );
                    let tiny = Enclosure::<thaum::f32::Length>::parse_bounds("1e-50 m", "1e-50 m")
                        .unwrap();
                    let (a, b) = tiny
                        .in_unit(thaum::f32::centimeter)
                        .unwrap()
                        .bounds()
                        .unwrap();
                    // Directed division by an enclosing centimeter scale adds
                    // one subnormal step versus exact rational conversion.
                    assert_eq!((a.to_bits(), b.to_bits()), (1 << 31, 101));
                }
                let after = read_control();

                assert_eq!(after, altered);

            })
        })
        .collect();
    for worker in workers {
        worker.join().unwrap();
    }
}
