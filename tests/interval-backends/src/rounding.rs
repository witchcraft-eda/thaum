//! Direct ARM64 rounding-mode experiment, isolated from the production library.
//! Inputs are positive finite intervals. Two lanes store [-lower, upper], so
//! upward rounding computes both directed bounds with one mode switch.
//! All arithmetic evaluated under a changed mode is inline assembly. The
//! experiment includes both matched four-corner and positive-specialized paths.
use super::basic::measure_independent;
use std::{
    arch::{aarch64::*, asm},
    hint::black_box,
};
use thaum_interval::Enclosure;

const UPWARD: u64 = 0x400000; // RMode=+infinity, gradual underflow, masked traps
fn control() -> u64 {
    let value;
    // Read this thread's FPCR, without changing it.
    unsafe {
        asm!("mrs {value}, fpcr",value=out(reg)value,options(nostack,preserves_flags));
    }
    value
}
fn set_control(value: u64) {
    // This is a compiler barrier for the batch boundary as well as a volatile
    // change to this thread's FPCR. Guard restores the original on every exit.
    unsafe {
        asm!("msr fpcr, {value}",value=in(reg)value,options(nostack,preserves_flags));
    }
}
struct Guard(u64);
impl Guard {
    fn upward() -> Self {
        let saved = control();
        set_control(UPWARD);
        Self(saved)
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        set_control(self.0);
    }
}

macro_rules! operation {
    ($scoped:ident,$upward:ident,$instruction:literal,$prepare:ident)=>{
        #[inline(always)]
        fn $scoped(self,rhs:Self)->Self {
            let mut x=self.0;
            let y=rhs.$prepare();
            // The whole change/arithmetic/restore sequence is one opaque asm
            // block. Early-clobber saved register cannot alias the mode input.
            unsafe{asm!(
                "mrs {saved}, fpcr",
                "msr fpcr, {mode}",
                $instruction,
                "msr fpcr, {saved}",
                x=inout(vreg)x,y=in(vreg)y,
                mode=in(reg)UPWARD,saved=out(reg)_,
                options(nomem,nostack,preserves_flags)
            );}
            Self(x)
        }
        /// Caller holds Guard::upward and supplies positive finite operands.
        #[inline(always)]
        unsafe fn $upward(self,rhs:Self)->Self {
            let mut x=self.0;
            let y=rhs.$prepare();
            // Volatile arithmetic cannot be folded, hoisted, or replaced with
            // Rust FP operations that assume round-to-nearest.
            unsafe{asm!($instruction,x=inout(vreg)x,y=in(vreg)y,options(nomem,nostack,preserves_flags));}
            Self(x)
        }
    };
}

macro_rules! pair {
    ($name:ident,$f:ty,$v:ty,$u:ty,$load:ident,$store:ident,$uload:ident,$from:ident,$to:ident,$xor:ident,$swap:ident,$sign:expr,
     $add:literal,$sub:literal,$mul:literal,$div:literal,$max:literal) => {
        #[derive(Clone, Copy)]
        struct $name($v);
        impl $name {
            fn new(lo: $f, hi: $f) -> Self {
                assert!(lo > 0. && lo <= hi && hi.is_finite());
                Self::finite(lo,hi)
            }
            fn finite(lo:$f,hi:$f)->Self {
                assert!(lo<=hi && lo.is_finite() && hi.is_finite());
                // A two-element local array supplies every loaded lane.
                Self(unsafe { $load([-lo, hi].as_ptr()) })
            }
            fn bounds(self) -> ($f, $f) {
                let mut pair = [0.; 2];
                // The output array has exactly two valid component slots.
                unsafe {
                    $store(pair.as_mut_ptr(), self.0);
                }
                (-pair[0], pair[1])
            }
            #[inline(always)]
            fn same(self) -> $v {
                self.0
            }
            #[inline(always)]
            fn swapped(self) -> $v {
                // Lane rotation swaps the two initialized components.
                unsafe { $swap::<1>(self.0, self.0) }
            }
            #[inline(always)]
            fn positive(self) -> $v {
                // Flip only lane zero's sign bit; no rounded FP arithmetic.
                unsafe {
                    let signs = $uload([$sign as $u, 0].as_ptr());
                    $to($xor($from(self.0), signs))
                }
            }
            #[inline(always)]
            fn positive_swapped(self) -> $v {
                let value = self.positive();
                // Positive divisor lanes [c,d] become [d,c].
                unsafe { $swap::<1>(value, value) }
            }
            operation!(add, add_upward, $add, same);
            operation!(sub, sub_upward, $sub, swapped);
            operation!(mul, mul_upward, $mul, positive);
            operation!(div, div_upward, $div, positive_swapped);
            fn points(self)->[Self;2]{
                let(lo,hi)=self.bounds();
                // Each point replicates one finite endpoint into both bounds.
                [Self(unsafe{$load([-lo,lo].as_ptr())}),Self(unsafe{$load([-hi,hi].as_ptr())})]
            }
            unsafe fn hull_upward(self,rhs:Self)->Self{
                let mut x=self.0;let y=rhs.0;
                // Max of both [-lower,upper] lanes is the enclosing hull.
                unsafe{asm!($max,x=inout(vreg)x,y=in(vreg)y,options(nomem,nostack,preserves_flags));}
                Self(x)
            }
            unsafe fn mul_corners_upward(self,rhs:Self)->Self{
                let a=self.points();let b=rhs.points();
                // Same four endpoint combinations/eight directed scalar
                // products as the integer kernel, packed two bounds per vector.
                unsafe{
                    let x=a[0].mul_upward(b[0]).hull_upward(a[0].mul_upward(b[1]));
                    let y=a[1].mul_upward(b[0]).hull_upward(a[1].mul_upward(b[1]));
                    x.hull_upward(y)
                }
            }
            unsafe fn div_corners_upward(self,rhs:Self)->Self{
                let a=self.points();let b=rhs.points();
                // Positive finite inputs keep all four divisions defined.
                unsafe{
                    let x=a[0].div_upward(b[0]).hull_upward(a[0].div_upward(b[1]));
                    let y=a[1].div_upward(b[0]).hull_upward(a[1].div_upward(b[1]));
                    x.hull_upward(y)
                }
            }
            fn mul_corners(self,rhs:Self)->Self{let _guard=Guard::upward();unsafe{self.mul_corners_upward(rhs)}}
            fn div_corners(self,rhs:Self)->Self{let _guard=Guard::upward();unsafe{self.div_corners_upward(rhs)}}
        }
    };
}
pair!(
    Pair64,
    f64,
    float64x2_t,
    u64,
    vld1q_f64,
    vst1q_f64,
    vld1q_u64,
    vreinterpretq_u64_f64,
    vreinterpretq_f64_u64,
    veorq_u64,
    vextq_f64,
    1u64 << 63,
    "fadd.2d {x:v}, {x:v}, {y:v}",
    "fadd.2d {x:v}, {x:v}, {y:v}",
    "fmul.2d {x:v}, {x:v}, {y:v}",
    "fdiv.2d {x:v}, {x:v}, {y:v}",
    "fmax.2d {x:v}, {x:v}, {y:v}"
);
pair!(
    Pair32,
    f32,
    float32x2_t,
    u32,
    vld1_f32,
    vst1_f32,
    vld1_u32,
    vreinterpret_u32_f32,
    vreinterpret_f32_u32,
    veor_u32,
    vext_f32,
    1u32 << 31,
    "fadd.2s {x:v}, {x:v}, {y:v}",
    "fadd.2s {x:v}, {x:v}, {y:v}",
    "fmul.2s {x:v}, {x:v}, {y:v}",
    "fdiv.2s {x:v}, {x:v}, {y:v}",
    "fmax.2s {x:v}, {x:v}, {y:v}"
);

fn report<A, B>(
    precision: &str,
    scope: &str,
    op: &str,
    count: usize,
    mut a: impl FnMut() -> A,
    mut b: impl FnMut() -> B,
) {
    let saved = control();
    let (a, b, integer_iterations, rounding_iterations) = measure_independent(&mut a, &mut b);
    assert_eq!(
        control(),
        saved,
        "FPCR restoration: {precision}/{scope}/{op}"
    );
    assert_eq!((a.allocations, b.allocations), (0., 0.));
    println!(
        "{precision},{scope},{op},{count},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{integer_iterations},{rounding_iterations}",
        a.median / count as f64,
        a.min / count as f64,
        a.max / count as f64,
        b.median / count as f64,
        b.min / count as f64,
        b.max / count as f64,
        a.median / b.median
    );
}

macro_rules! per_call {
    ($f:ident,$a:ident,$b:ident,$x:ident,$y:ident,$op:ident,$expression:expr) => {
        assert_eq!($expression.bounds().unwrap(), $x.$op($y).bounds());
        report(
            stringify!($f),
            "per-call",
            stringify!($op),
            1,
            || {
                let $a = black_box($a);
                let $b = black_box($b);
                $expression
            },
            || black_box($x).$op(black_box($y)),
        );
    };
}
macro_rules! batch {
    ($f:ident,$count:ident,$a:ident,$b:ident,$out:ident,$x:ident,$y:ident,$dst:ident,$op:ident,$raw:ident,$expression:expr) => {{
        let mut integer = || {
            let left = black_box($a.as_slice());
            let right = black_box($b.as_slice());
            for ((&$a, &$b), out) in left.iter().zip(right).zip(&mut $out) {
                *out = $expression;
            }
            black_box($out.as_slice());
        };
        let mut directed = || {
            {
                let _guard = Guard::upward();
                let x = black_box($x.as_slice());
                let y = black_box($y.as_slice());
                for ((&x, &y), dst) in x.iter().zip(y).zip(&mut $dst) {
                    // Guard holds upward rounding throughout this loop.
                    *dst = unsafe { x.$raw(y) };
                }
            }
            black_box($dst.as_slice());
        };
        integer();
        directed();
        report(
            stringify!($f),
            "batch",
            stringify!($op),
            $count,
            integer,
            directed,
        );
        for (i, (a, b)) in $out.iter().zip(&$dst).enumerate() {
            assert_eq!(
                a.bounds().unwrap(),
                b.bounds(),
                "{}/{}/{}",
                stringify!($f),
                stringify!($op),
                i
            );
        }
    }};
}

macro_rules! suite {
    ($run:ident,$f:ident,$u:ty,$pair:ident,$base_a:expr,$base_b:expr,$fraction:expr) => {
        fn $run() {
            let a = Enclosure::<$f>::from_bounds(1.1, 1.9).unwrap();
            let b = Enclosure::<$f>::from_bounds(2.2, 2.8).unwrap();
            let x = $pair::new(1.1, 1.9);
            let y = $pair::new(2.2, 2.8);
            let one: $f = 1.0;
            // The matched-corner formulas also support mixed-sign finite
            // inputs; only the optional one-product shortcut assumes positivity.
            for ((lo, hi), (blo, bhi)) in [
                ((-1.9, 1.1), (2.2, 2.8)),
                ((-3.0, -1.0), (-4.0, -2.0)),
                ((-1.0, 0.0), (1.0, 3.0)),
                ((-0.0, 0.0), (-2.0, -1.0)),
            ] {
                let a = Enclosure::<$f>::from_bounds(lo, hi).unwrap();
                let b = Enclosure::<$f>::from_bounds(blo, bhi).unwrap();
                let p = $pair::finite(lo, hi);
                let q = $pair::finite(blo, bhi);
                let expected = [a * b, a.checked_div(b).unwrap()];
                let scoped = [p.mul_corners(q), p.div_corners(q)];
                let saved = control();
                let held = {
                    let _guard = Guard::upward();
                    unsafe { [p.mul_corners_upward(q), p.div_corners_upward(q)] }
                };
                assert_eq!(control(), saved);
                for ((a, b), c) in expected.into_iter().zip(scoped).zip(held) {
                    assert_eq!(a.bounds().unwrap(), b.bounds());
                    assert_eq!(a.bounds().unwrap(), c.bounds());
                }
            }
            // Validate both scoped and held-mode arithmetic on difficult
            // positive finite inputs before collecting any timing results.
            for ((lo, hi), (blo, bhi)) in [
                ((one, one.next_up()), (one.next_down(), one)),
                (
                    ($f::from_bits(1), $f::from_bits(2)),
                    ($f::from_bits(1), $f::from_bits(3)),
                ),
                (($f::MIN_POSITIVE, 2.0 * $f::MIN_POSITIVE), (0.5, 2.0)),
                (($f::MAX / 2.0, $f::MAX), (0.5, 2.0)),
            ] {
                let a = Enclosure::<$f>::from_bounds(lo, hi).unwrap();
                let b = Enclosure::<$f>::from_bounds(blo, bhi).unwrap();
                let p = $pair::new(lo, hi);
                let q = $pair::new(blo, bhi);
                let expected = [
                    a + b,
                    a - b,
                    a * b,
                    a.checked_div(b).unwrap(),
                    a * b,
                    a.checked_div(b).unwrap(),
                ];
                let scoped = [
                    p.add(q),
                    p.sub(q),
                    p.mul(q),
                    p.div(q),
                    p.mul_corners(q),
                    p.div_corners(q),
                ];
                let saved = control();
                let held = {
                    let _guard = Guard::upward();
                    // All inputs are positive finite and the guard sets RP.
                    unsafe {
                        [
                            p.add_upward(q),
                            p.sub_upward(q),
                            p.mul_upward(q),
                            p.div_upward(q),
                            p.mul_corners_upward(q),
                            p.div_corners_upward(q),
                        ]
                    }
                };
                assert_eq!(control(), saved);
                for ((a, b), c) in expected.into_iter().zip(scoped).zip(held) {
                    assert_eq!(a.bounds().unwrap(), b.bounds());
                    assert_eq!(a.bounds().unwrap(), c.bounds());
                }
            }
            per_call!($f, a, b, x, y, add, a + b);
            per_call!($f, a, b, x, y, sub, a - b);
            per_call!($f, a, b, x, y, mul, a * b);
            per_call!($f, a, b, x, y, div, a.checked_div(b).unwrap());
            per_call!($f, a, b, x, y, mul_corners, a * b);
            per_call!($f, a, b, x, y, div_corners, a.checked_div(b).unwrap());
            for count in [256, 4096] {
                let mut a = Vec::with_capacity(count);
                let mut b = Vec::with_capacity(count);
                let mut x = Vec::with_capacity(count);
                let mut y = Vec::with_capacity(count);
                let mut seed = 0x1305_9876_1234_abcd_u64;
                for _ in 0..count {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let lo = $f::from_bits($base_a | ((seed as $u) & $fraction));
                    let hi = lo + 0.125;
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let blo = $f::from_bits($base_b | ((seed as $u) & $fraction));
                    let bhi = blo + 0.25;
                    a.push(Enclosure::from_bounds(lo, hi).unwrap());
                    b.push(Enclosure::from_bounds(blo, bhi).unwrap());
                    x.push($pair::new(lo, hi));
                    y.push($pair::new(blo, bhi));
                }
                let mut out = vec![Enclosure::empty(); count];
                let mut dst = vec![$pair::new(1., 1.); count];
                batch!($f, count, a, b, out, x, y, dst, add, add_upward, a + b);
                batch!($f, count, a, b, out, x, y, dst, sub, sub_upward, a - b);
                batch!($f, count, a, b, out, x, y, dst, mul, mul_upward, a * b);
                batch!(
                    $f,
                    count,
                    a,
                    b,
                    out,
                    x,
                    y,
                    dst,
                    mul_corners,
                    mul_corners_upward,
                    a * b
                );
                batch!(
                    $f,
                    count,
                    a,
                    b,
                    out,
                    x,
                    y,
                    dst,
                    div_corners,
                    div_corners_upward,
                    a.checked_div(b).unwrap()
                );
                batch!(
                    $f,
                    count,
                    a,
                    b,
                    out,
                    x,
                    y,
                    dst,
                    div,
                    div_upward,
                    a.checked_div(b).unwrap()
                );
            }
        }
    };
}
suite!(
    double,
    f64,
    u64,
    Pair64,
    0x3ff0_0000_0000_0000,
    0x4000_0000_0000_0000,
    0x000f_ffff_ffff_ffff
);
suite!(
    single,
    f32,
    u32,
    Pair32,
    0x3f80_0000,
    0x4000_0000,
    0x007f_ffff
);

pub(super) fn run() {
    // Stabilize the initial clock state before the first short paired sample.
    let a = Enclosure::from_bounds(1.1f64, 1.9).unwrap();
    let b = Enclosure::from_bounds(2.2f64, 2.8).unwrap();
    let x = Pair64::new(1.1, 1.9);
    let y = Pair64::new(2.2, 2.8);
    let start = std::time::Instant::now();
    while start.elapsed() < std::time::Duration::from_millis(250) {
        for _ in 0..1024 {
            black_box(black_box(a) * black_box(b));
            black_box(black_box(x).mul(black_box(y)));
        }
    }
    println!(
        "precision,scope,operation,batch_size,integer_ns,integer_min_ns,integer_max_ns,rounding_ns,rounding_min_ns,rounding_max_ns,ratio,integer_iterations,rounding_iterations"
    );
    double();
    single();
}
