//! Internal SI-space Euclidean geometry and cell measure validation helpers.

use thaum::f64::Length;
use thaum::{Coordinate, Float, Magnitude, Vector};
use thaum_geometry::Point3;

/// Scale-invariant relative singularity threshold for cell area and volume validation.
pub(crate) const DEGENERACY_REL_TOL: f64 = 1e-15;

#[inline]
pub(crate) fn point_si<F>(point: Point3<F>) -> [f64; 3] {
    point.coordinates().into_array().map(Coordinate::into_si)
}

#[inline]
pub(crate) fn point_from_si<F>(coords: [f64; 3]) -> Point3<F> {
    let displacement = Vector::from_array(coords.map(Length::from_si)).assert_frame();
    Point3::from_origin_displacement(displacement)
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn norm3(v: [f64; 3]) -> f64 {
    Float::hypot(Float::hypot(v[0], v[1]), v[2])
}

/// Conforming Kuhn / Freudenthal 6-tetrahedron decomposition of a right-handed hexahedron.
///
/// Every sub-tetrahedron has positive Jacobian orientation when the parent hexahedron is
/// right-handed, and every opposite pair of cube faces shares the same face diagonal so
/// adjacent grid cubes match conformally across all interior faces.
#[inline]
pub(crate) const fn hex_kuhn_tets(v: [usize; 8]) -> [[usize; 4]; 6] {
    [
        [v[0], v[1], v[2], v[6]],
        [v[0], v[1], v[6], v[5]],
        [v[0], v[3], v[6], v[2]],
        [v[0], v[3], v[7], v[6]],
        [v[0], v[4], v[5], v[6]],
        [v[0], v[4], v[6], v[7]],
    ]
}

pub(super) fn has_duplicate_indices(indices: &[usize]) -> bool {
    for (i, &first) in indices.iter().enumerate() {
        if indices[i + 1..].contains(&first) {
            return true;
        }
    }

    false
}

pub(super) fn segment_length_si(p0: [f64; 3], p1: [f64; 3]) -> Option<f64> {
    let length = norm3(sub3(p1, p0));

    if length.is_finite() && length > 0.0 {
        Some(length)
    } else {
        None
    }
}

pub(crate) fn triangle_area_si(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> Option<f64> {
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let double_area = norm3(cross3(e1, e2));
    let scale = norm3(e1) * norm3(e2);

    if double_area.is_finite() && scale > 0.0 && double_area > DEGENERACY_REL_TOL * scale {
        Some(0.5 * double_area)
    } else {
        None
    }
}

pub(super) fn quad_area_si(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) -> Option<f64> {
    let e01 = sub3(p1, p0);
    let e02 = sub3(p2, p0);
    let e03 = sub3(p3, p0);
    let c1 = cross3(e01, e02);
    let c2 = cross3(e02, e03);
    let n1 = norm3(c1);
    let n2 = norm3(c2);
    let s1 = norm3(e01) * norm3(e02);
    let s2 = norm3(e02) * norm3(e03);

    if dot3(c1, c2) > 0.0
        && n1.is_finite()
        && n2.is_finite()
        && s1 > 0.0
        && s2 > 0.0
        && n1 > DEGENERACY_REL_TOL * s1
        && n2 > DEGENERACY_REL_TOL * s2
    {
        return Some(f64::midpoint(n1, n2));
    }

    let e12 = sub3(p2, p1);
    let e13 = sub3(p3, p1);
    let e10 = sub3(p0, p1);
    let d1 = cross3(e12, e13);
    let d2 = cross3(e13, e10);
    let m1 = norm3(d1);
    let m2 = norm3(d2);
    let t1 = norm3(e12) * norm3(e13);
    let t2 = norm3(e13) * norm3(e10);

    if dot3(d1, d2) > 0.0
        && m1.is_finite()
        && m2.is_finite()
        && t1 > 0.0
        && t2 > 0.0
        && m1 > DEGENERACY_REL_TOL * t1
        && m2 > DEGENERACY_REL_TOL * t2
    {
        return Some(f64::midpoint(m1, m2));
    }

    None
}

pub(crate) fn tet_signed_volume_si(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    p3: [f64; 3],
) -> Option<f64> {
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let e3 = sub3(p3, p0);
    let det6 = dot3(e1, cross3(e2, e3));
    let scale = norm3(e1) * norm3(e2) * norm3(e3);

    if det6.is_finite() && scale > 0.0 && Magnitude::abs(det6) > DEGENERACY_REL_TOL * scale {
        Some(det6 / 6.0)
    } else {
        None
    }
}

pub(super) fn hex_volume_si<F>(vertices: &[Point3<F>], indices: [usize; 8]) -> Option<f64> {
    let mut signed_sum = 0.0_f64;
    let mut expected_positive: Option<bool> = None;

    for [a, b, c, d] in hex_kuhn_tets(indices) {
        let vol = tet_signed_volume_si(
            point_si(vertices[a]),
            point_si(vertices[b]),
            point_si(vertices[c]),
            point_si(vertices[d]),
        )?;

        let positive = vol > 0.0;

        match expected_positive {
            Some(expected) if positive != expected => return None,
            None => expected_positive = Some(positive),
            Some(_) => {}
        }

        signed_sum += vol;
    }

    let volume = Magnitude::abs(signed_sum);

    if volume.is_finite() && volume > 0.0 {
        Some(volume)
    } else {
        None
    }
}
