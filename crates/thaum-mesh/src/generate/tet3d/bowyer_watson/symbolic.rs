//! Symbolic `M -> +infinity` orientation and in-sphere predicates for the enclosing
//! regular super-tetrahedron.

use crate::generate::predicates::{
    dot_diff_exact, insphere3d_exact, orient3d_exact, orient3d_vec_exact,
};
use crate::mesh::{cross3, sub3};

use super::engine::BowyerWatson3D;

/// Symmetric regular super-tetrahedron vertex directions (all equal squared norm `||u_k||^2 = 3`,
/// positively oriented `det([u1-u0, u2-u0, u3-u0]) = +16 > 0`) for exact `M -> +infinity` symbolic
/// orientation and in-sphere predicates.
pub(super) const SUPER_DIRS: [[f64; 3]; 4] = [
    [1.0, 1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [-1.0, 1.0, -1.0],
];

impl BowyerWatson3D {
    #[inline]
    pub(super) fn is_super_vertex(&self, v: usize) -> bool {
        v >= self.super_start && v < self.super_start + 4
    }

    /// Exact `M -> +infinity` limit sign of `orient3d(f[0], f[1], f[2], p)` for finite point `p`.
    #[inline]
    pub(super) fn orient3d_face_point(&self, f: [usize; 3], p: [f64; 3]) -> f64 {
        if f[0] >= 4 && f[1] >= 4 && f[2] >= 4 {
            return orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], p);
        }

        self.orient3d_face_point_symbolic(f, p)
    }

    fn orient3d_face_point_symbolic(&self, f: [usize; 3], p: [f64; 3]) -> f64 {
        let mut v = f;
        let mut swaps = 0_usize;

        for i in 0..3 {
            for j in (i + 1)..3 {
                if self.is_super_vertex(v[i]) && !self.is_super_vertex(v[j]) {
                    v.swap(i, j);
                    swaps += 1;
                }
            }
        }

        let sign = if swaps.is_multiple_of(2) { 1.0 } else { -1.0 };
        let n_super = v.iter().filter(|&&x| self.is_super_vertex(x)).count();

        match n_super {
            0 => sign * orient3d_exact(self.pts[v[0]], self.pts[v[1]], self.pts[v[2]], p),
            1 => {
                // [a, b, s_k]: orient3d(a, b, c + M*u_k, p)
                //   = -M * det(b - a, p - a, u_k) + orient3d(a, b, c, p)
                let uk = SUPER_DIRS[v[2] - self.super_start];
                let m1 = -orient3d_vec_exact(self.pts[v[0]], self.pts[v[1]], p, uk);

                if m1 != 0.0 {
                    sign * m1
                } else {
                    sign * orient3d_exact(self.pts[v[0]], self.pts[v[1]], self.super_center, p)
                }
            }
            2 => {
                // [a, s_i, s_j]: orient3d(a, c + M*u_i, c + M*u_j, p)
                //   = M^2 * (p - a) . (u_i x u_j) + M * det(c - a, p - a, u_i - u_j)
                let ui = SUPER_DIRS[v[1] - self.super_start];
                let uj = SUPER_DIRS[v[2] - self.super_start];
                let m2 = dot_diff_exact(p, self.pts[v[0]], cross3(ui, uj));

                if m2 != 0.0 {
                    sign * m2
                } else {
                    sign * orient3d_vec_exact(self.pts[v[0]], self.super_center, p, sub3(ui, uj))
                }
            }
            _ => {
                // [s_i, s_j, s_k]: leading M^3 term is orient3d(u_i, u_j, u_k, 0).
                let ui = SUPER_DIRS[v[0] - self.super_start];
                let uj = SUPER_DIRS[v[1] - self.super_start];
                let uk = SUPER_DIRS[v[2] - self.super_start];

                sign * orient3d_exact(ui, uj, uk, [0.0; 3])
            }
        }
    }

    /// Exact `M -> +infinity` limit sign of `orient3d(v[0], v[1], v[2], v[3])`.
    #[inline]
    pub(super) fn orient3d_tet(&self, v: [usize; 4]) -> f64 {
        if v[0] >= 4 && v[1] >= 4 && v[2] >= 4 && v[3] >= 4 {
            return orient3d_exact(
                self.pts[v[0]],
                self.pts[v[1]],
                self.pts[v[2]],
                self.pts[v[3]],
            );
        }

        if !self.is_super_vertex(v[3]) {
            return self.orient3d_face_point_symbolic([v[0], v[1], v[2]], self.pts[v[3]]);
        }

        self.orient3d_tet_symbolic(v)
    }

    fn orient3d_tet_symbolic(&self, tv: [usize; 4]) -> f64 {
        let mut v = tv;
        let mut swaps = 0_usize;

        for i in 0..4 {
            for j in (i + 1)..4 {
                if self.is_super_vertex(v[i]) && !self.is_super_vertex(v[j]) {
                    v.swap(i, j);
                    swaps += 1;
                }
            }
        }

        let sign = if swaps.is_multiple_of(2) { 1.0 } else { -1.0 };
        let n_super = v.iter().filter(|&&x| self.is_super_vertex(x)).count();

        match n_super {
            0 => {
                sign * orient3d_exact(
                    self.pts[v[0]],
                    self.pts[v[1]],
                    self.pts[v[2]],
                    self.pts[v[3]],
                )
            }
            1 => {
                // [a, b, c, s_k]: M * det(b-a, c-a, u_k) + orient3d(a, b, c, c_box)
                let uk = SUPER_DIRS[v[3] - self.super_start];
                let m1 = orient3d_vec_exact(self.pts[v[0]], self.pts[v[1]], self.pts[v[2]], uk);

                if m1 != 0.0 {
                    sign * m1
                } else {
                    sign * orient3d_exact(
                        self.pts[v[0]],
                        self.pts[v[1]],
                        self.pts[v[2]],
                        self.super_center,
                    )
                }
            }
            2 => {
                // [a, b, s_i, s_j]: M^2 * (b-a).(u_i x u_j) + M * det(c_box-a, b-a, u_i - u_j)
                let ui = SUPER_DIRS[v[2] - self.super_start];
                let uj = SUPER_DIRS[v[3] - self.super_start];
                let m2 = dot_diff_exact(self.pts[v[1]], self.pts[v[0]], cross3(ui, uj));

                if m2 != 0.0 {
                    sign * m2
                } else {
                    sign * orient3d_vec_exact(
                        self.pts[v[0]],
                        self.super_center,
                        self.pts[v[1]],
                        sub3(ui, uj),
                    )
                }
            }
            3 => {
                // [a, s_i, s_j, s_k]: M^3 * det(u_i, u_j, u_k) (non-zero +-4 for regular tet).
                let ui = SUPER_DIRS[v[1] - self.super_start];
                let uj = SUPER_DIRS[v[2] - self.super_start];
                let uk = SUPER_DIRS[v[3] - self.super_start];

                sign * orient3d_exact([0.0; 3], ui, uj, uk)
            }
            _ => {
                let ui = SUPER_DIRS[v[0] - self.super_start];
                let uj = SUPER_DIRS[v[1] - self.super_start];
                let uk = SUPER_DIRS[v[2] - self.super_start];
                let ul = SUPER_DIRS[v[3] - self.super_start];

                sign * orient3d_exact(ui, uj, uk, ul)
            }
        }
    }

    /// Exact `M -> +infinity` limit test for whether finite point `p` lies strictly inside the
    /// circumsphere of positively oriented tetrahedron `tv`.
    #[inline]
    pub(super) fn insphere_tet_point(&self, tv: [usize; 4], p: [f64; 3]) -> bool {
        if tv[0] >= 4 && tv[1] >= 4 && tv[2] >= 4 && tv[3] >= 4 {
            return insphere3d_exact(
                self.pts[tv[0]],
                self.pts[tv[1]],
                self.pts[tv[2]],
                self.pts[tv[3]],
                p,
            ) > 0.0;
        }

        self.insphere_tet_point_symbolic(tv, p)
    }

    fn insphere_tet_point_symbolic(&self, tv: [usize; 4], p: [f64; 3]) -> bool {
        let mut v = tv;
        let mut swaps = 0_usize;

        for i in 0..4 {
            for j in (i + 1)..4 {
                if self.is_super_vertex(v[i]) && !self.is_super_vertex(v[j]) {
                    v.swap(i, j);
                    swaps += 1;
                }
            }
        }

        let n_super = v.iter().filter(|&&x| self.is_super_vertex(x)).count();

        match n_super {
            0 => {
                insphere3d_exact(
                    self.pts[tv[0]],
                    self.pts[tv[1]],
                    self.pts[tv[2]],
                    self.pts[tv[3]],
                    p,
                ) > 0.0
            }
            1 => {
                if swaps % 2 == 1 {
                    v.swap(0, 1);
                }

                // [a, b, c, s_k] positively oriented:
                //   leading M^2 term = +3 * orient3d(a, b, c, p).
                let c2 = orient3d_exact(self.pts[v[0]], self.pts[v[1]], self.pts[v[2]], p);

                if c2 != 0.0 {
                    c2 > 0.0
                } else {
                    // Coplanar hull face tie-break: finite super-vertex slices the plane in the
                    // exact 2D circumcircle of `(a, b, c)`, independent of M.
                    insphere3d_exact(
                        self.pts[tv[0]],
                        self.pts[tv[1]],
                        self.pts[tv[2]],
                        self.pts[tv[3]],
                        p,
                    ) > 0.0
                }
            }
            2 => {
                if swaps % 2 == 1 {
                    v.swap(0, 1);
                }

                // [a, b, s_i, s_j] positively oriented (equal norm ||u_i||^2 = ||u_j||^2 = 3):
                //   leading M^3 term = +3 * det(b - a, p - a, u_j - u_i).
                let ui = SUPER_DIRS[v[2] - self.super_start];
                let uj = SUPER_DIRS[v[3] - self.super_start];
                let c3 = orient3d_vec_exact(self.pts[v[0]], self.pts[v[1]], p, sub3(uj, ui));

                if c3 != 0.0 {
                    c3 > 0.0
                } else {
                    insphere3d_exact(
                        self.pts[tv[0]],
                        self.pts[tv[1]],
                        self.pts[tv[2]],
                        self.pts[tv[3]],
                        p,
                    ) > 0.0
                }
            }
            3 => {
                if swaps % 2 == 1 {
                    v.swap(2, 3);
                }

                // [a, s_i, s_j, s_k] positively oriented:
                //   leading M^4 term = +3 * (p - a) . ((u_j - u_i) x (u_k - u_i)).
                let ui = SUPER_DIRS[v[1] - self.super_start];
                let uj = SUPER_DIRS[v[2] - self.super_start];
                let uk = SUPER_DIRS[v[3] - self.super_start];
                let normal = cross3(sub3(uj, ui), sub3(uk, ui));
                let c4 = dot_diff_exact(p, self.pts[v[0]], normal);

                if c4 != 0.0 {
                    c4 > 0.0
                } else {
                    insphere3d_exact(
                        self.pts[tv[0]],
                        self.pts[tv[1]],
                        self.pts[tv[2]],
                        self.pts[tv[3]],
                        p,
                    ) > 0.0
                }
            }
            _ => true,
        }
    }
}
