//! Fuzz target exercising `thaum::mesh::generate` 2D CDT (`triangulate_cdt_2d`) and 3D
//! Bowyer–Watson tetrahedralization (`tetrahedralize_point_cloud_3d`) on arbitrary structured
//! coordinate inputs.

#![no_main]

use libfuzzer_sys::fuzz_target;
use thaum::Vector;
use thaum::f64::*;
use thaum::geometry::f64::*;
use thaum::mesh::generate::{
    Cdt2dDomain, Cdt2dOptions, tetrahedralize_point_cloud_3d, triangulate_cdt_2d,
};
use thaum::mesh::{BoundaryTag, Polygon2D, RegionId};

struct FuzzFrame;
impl Frame for FuzzFrame {}

fn read_coord(byte: u8) -> f64 {
    (f64::from(byte) - 128.0) * 0.1
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 12 || data.len() > 256 {
        return;
    }

    // 1. Structured 2D CDT polygon + optional internal constrained segment.
    let n_poly = 3 + ((data[0] as usize) % 6);

    if data.len() >= 1 + 2 * n_poly {
        let mut verts = Vec::with_capacity(n_poly);

        for i in 0..n_poly {
            let x = read_coord(data[1 + 2 * i]) * millimeter;
            let y = read_coord(data[2 + 2 * i]) * millimeter;
            verts.push([x, y]);
        }

        if let Ok(poly) = Polygon2D::new(verts) {
            let mut domain = Cdt2dDomain::new(poly);

            if data.len() >= 1 + 2 * n_poly + 4 {
                let off = 1 + 2 * n_poly;
                domain = domain.with_constrained_segment(
                    [
                        read_coord(data[off]) * millimeter,
                        read_coord(data[off + 1]) * millimeter,
                    ],
                    [
                        read_coord(data[off + 2]) * millimeter,
                        read_coord(data[off + 3]) * millimeter,
                    ],
                );
            }

            let opts = Cdt2dOptions::new().with_max_steiner_points(32);

            if let Ok(res) = triangulate_cdt_2d::<FuzzFrame>(&domain, &opts) {
                assert_eq!(res.quality.inverted_count, 0);
            }
        }
    }

    // 2. Structured 3D Bowyer-Watson tetrahedralization over bounded 3D points.
    let n_pts = (data.len() / 3).clamp(4, 16);
    let mut pts = Vec::with_capacity(n_pts);

    for i in 0..n_pts {
        let x = read_coord(data[3 * i]) * millimeter;
        let y = read_coord(data[3 * i + 1]) * millimeter;
        let z = read_coord(data[3 * i + 2]) * millimeter;
        pts.push(Point3::<FuzzFrame>::from_coordinates(Vector::from_array([
            x, y, z,
        ])));
    }

    if let Ok(res) = tetrahedralize_point_cloud_3d(&pts, RegionId(0), BoundaryTag(1)) {
        assert_eq!(res.quality.inverted_count, 0);
        assert!(res.boundary_report.is_watertight_manifold);
    }
});
