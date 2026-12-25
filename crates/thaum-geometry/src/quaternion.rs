//! Shared proper-rotation kernels. Wrappers select working precision and convert
//! complete representations at the boundary; no kernel detaches derivatives.
use core::ops::{Add, Mul, Neg, Sub};
use thaum::{Magnitude, RotationError, family::RealArithmetic};

pub fn product<N>([a, b, c, d]: [N; 4], [w, x, y, z]: [N; 4]) -> [N; 4]
where
    N: Copy + Add<Output = N> + Sub<Output = N> + Mul<Output = N>,
{
    [
        a * w - b * x - c * y - d * z,
        a * x + b * w + c * z - d * y,
        a * y - b * z + c * w + d * x,
        a * z + b * y - c * x + d * w,
    ]
}
pub fn conjugate<N: Neg<Output = N>>([w, x, y, z]: [N; 4]) -> [N; 4] {
    [w, -x, -y, -z]
}

/// Axis is already normalized; sine/cosine are for the half angle.
pub fn axis_angle<N: Copy + Mul<Output = N>>([x, y, z]: [N; 3], sin: N, cos: N) -> [N; 4] {
    [cos, x * sin, y * sin, z * sin]
}

pub fn normalize<N: RealArithmetic, const L: usize>(
    values: [N; L],
    zero: RotationError,
) -> Result<[N; L], RotationError> {
    let mut scale = 0.0_f64;
    for value in values {
        if !value.finite() {
            return Err(RotationError::NonFinite);
        }
        scale = scale.max(Magnitude::abs(value.primal_si()));
    }
    if scale == 0.0 {
        return Err(zero);
    }
    let scaled = values.map(|v| v / N::constant_from_si(scale));
    let norm = N::norm(scaled);
    let normalized = scaled.map(|v| v / norm);
    if normalized.iter().any(|v| !v.finite()) {
        return Err(RotationError::NonFinite);
    }
    Ok(normalized)
}

pub fn from_axis_angle<N: RealArithmetic>(axis: [N; 3], angle: N) -> Result<[N; 4], RotationError> {
    if !angle.finite() {
        return Err(RotationError::NonFinite);
    }
    let axis = normalize(axis, RotationError::ZeroAxis)?;
    let (sin, cos) = (angle / N::constant_from_si(2.0)).sin_cos();
    normalize(axis_angle(axis, sin, cos), RotationError::ZeroQuaternion)
}

pub fn from_scaled_axis<N: RealArithmetic>(axis: [N; 3]) -> Result<[N; 4], RotationError> {
    if axis.iter().any(|v| !v.finite()) {
        return Err(RotationError::NonFinite);
    }
    let scale = axis
        .iter()
        .fold(0.0_f64, |s, v| s.max(Magnitude::abs(v.primal_si())));
    let c = N::constant_from_si;
    let q = if scale < 1e-4 {
        // Analytic continuation retains identity derivatives without sqrt(0).
        let squared = axis.iter().fold(c(0.0), |s, v| s + *v * *v);
        let cos = c(1.0) - squared / c(8.0) + squared * squared / c(384.0);
        let sinc = c(0.5) - squared / c(48.0) + squared * squared / c(3840.0);
        axis_angle(axis, sinc, cos)
    } else {
        let scaled = axis.map(|v| v / c(scale));
        let norm = N::norm(scaled);
        // Halve before restoring the scale so a representable half-angle is
        // retained even when the full angle would overflow.
        let half = (norm / c(2.0)) * c(scale);
        if !half.finite() {
            return Err(RotationError::NonFinite);
        }
        let (sin, cos) = half.sin_cos();
        axis_angle(scaled.map(|v| v / norm), sin, cos)
    };
    normalize(q, RotationError::ZeroQuaternion)
}

pub fn scaled_axis<N: RealArithmetic>(mut q: [N; 4]) -> [N; 3] {
    if q[0].primal_si() < 0.0 {
        q = q.map(|v| -v);
    }
    let [w, x, y, z] = q;
    let c = N::constant_from_si;
    let s = x * x + y * y + z * z;
    let factor = if s.primal_si() < 1e-8 {
        c(2.0) + s / c(3.0) + s * s * c(3.0 / 20.0)
    } else {
        let norm = N::norm([x, y, z]);
        (c(2.0) * norm.atan2(w)).div_by_norm(norm)
    };
    [x, y, z].map(|v| v * factor)
}

pub fn compose<N: RealArithmetic>(left: [N; 4], right: [N; 4]) -> Result<[N; 4], RotationError> {
    normalize(product(left, right), RotationError::ZeroQuaternion)
}

pub fn rotate<N: RealArithmetic>(quaternion: [N; 4], vector: [N; 3]) -> [N; 3] {
    let one = N::constant_from_si(1.0);
    let two = N::constant_from_si(2.0);
    let w = quaternion[0];
    core::array::from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let [a, b, c] = [vector[i], vector[j], vector[k]];
        let [x, y, z] = [quaternion[i + 1], quaternion[j + 1], quaternion[k + 1]];
        // Expand v + 2w(q × v) + 2q × (q × v). Keep every factor
        // until summation so neither a small component nor a small rotation
        // coefficient underflows before multiplication by a large operand.
        N::sum_products([
            [a, one, one, one],
            [two, c, y, w],
            [-two, b, z, w],
            [two, b, x, y],
            [-two, a, y, y],
            [-two, a, z, z],
            [two, c, x, z],
        ])
    })
}
