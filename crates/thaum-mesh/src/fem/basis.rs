//! Tetrahedral quadrature rules, simplex geometry, and conforming finite-element basis spaces.
//!
//! This module implements pure-Rust, `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` reference
//! and physical basis evaluators and exact local element matrix assemblers for the 3D simplicial
//! finite-element de Rham complex:
//!
//! - **Scalar `H¹` Lagrange spaces** ([`H1Order::First`] `P₁` and [`H1Order::Second`] `P₂`):
//!   nodal/edge-midpoint basis values, physical gradients, and exact local stiffness and mass
//!   matrices.
//! - **Vector `H(curl)` Nédélec spaces** ([`NedelecOrder::First`] 6-DOF Whitney 1-forms and
//!   [`NedelecOrder::Second`] 20-DOF hierarchical first-kind Nédélec): edge/face basis values,
//!   analytical physical curls, and exact local curl-curl and mass matrices.
//! - **Vector `H(div)` Raviart–Thomas space** (`RT₀`, 4 face DOFs): face-flux basis values,
//!   constant physical divergences, and exact local div-div and mass matrices.
//!
//! All symmetric tetrahedral quadrature rules ([`tet_quadrature_rule`]) use strictly interior
//! barycentric coordinates and strictly positive weights summing to `1.0`, so integrals over a
//! tetrahedron `K` of volume `V_K` evaluate as `V_K * Σ w_q f(x_q)`.

use alloc::vec::Vec;

use thaum::Magnitude;

use crate::mesh::{DEGENERACY_REL_TOL, MeshError, cross3, dot3, norm3, sub3};

/// Local vertex pairs `[i, j]` (`i < j`) for the 6 edges of a reference tetrahedron.
pub const TET_LOCAL_EDGES: [[usize; 2]; 6] = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];

/// Local vertex triples for the 4 faces of a reference tetrahedron.
///
/// Face `f` is strictly opposite local vertex `f` and lists the remaining three vertices in
/// ascending local index order.
pub const TET_LOCAL_FACES: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];

// Hammer–Stroud 4-point degree-2 tetrahedral quadrature constants:
// a = (5 + 3 * sqrt(5)) / 20, b = (5 - sqrt(5)) / 20.
const QUAD2_A: f64 = 0.5854101966249684;
const QUAD2_B: f64 = 0.1381966011250105;

// Keast (1986) / Shunn–Ham (2012) 14-point strictly-positive-weight symmetric degree-5 rule
// (two 4-point orbits + one 6-point orbit, all strictly interior with positive weights).
const QUAD5_A1: f64 = 0.06734224221009817;
const QUAD5_B1: f64 = 0.3108859192633006;
const QUAD5_W1: f64 = 0.11268792571801585;

const QUAD5_A2: f64 = 0.7217942490673264;
const QUAD5_B2: f64 = 0.09273525031089122;
const QUAD5_W2: f64 = 0.07349304311636196;

const QUAD5_A3: f64 = 0.45449629587435036;
const QUAD5_B3: f64 = 0.04550370412564965;
const QUAD5_W3: f64 = 0.042546020777081466;

static QUAD_ORDER_1: [TetQuadPoint; 1] = [TetQuadPoint {
    bary: [0.25, 0.25, 0.25, 0.25],
    weight: 1.0,
}];

static QUAD_ORDER_2: [TetQuadPoint; 4] = [
    TetQuadPoint {
        bary: [QUAD2_A, QUAD2_B, QUAD2_B, QUAD2_B],
        weight: 0.25,
    },
    TetQuadPoint {
        bary: [QUAD2_B, QUAD2_A, QUAD2_B, QUAD2_B],
        weight: 0.25,
    },
    TetQuadPoint {
        bary: [QUAD2_B, QUAD2_B, QUAD2_A, QUAD2_B],
        weight: 0.25,
    },
    TetQuadPoint {
        bary: [QUAD2_B, QUAD2_B, QUAD2_B, QUAD2_A],
        weight: 0.25,
    },
];

static QUAD_ORDER_5: [TetQuadPoint; 14] = [
    TetQuadPoint {
        bary: [QUAD5_A1, QUAD5_B1, QUAD5_B1, QUAD5_B1],
        weight: QUAD5_W1,
    },
    TetQuadPoint {
        bary: [QUAD5_B1, QUAD5_A1, QUAD5_B1, QUAD5_B1],
        weight: QUAD5_W1,
    },
    TetQuadPoint {
        bary: [QUAD5_B1, QUAD5_B1, QUAD5_A1, QUAD5_B1],
        weight: QUAD5_W1,
    },
    TetQuadPoint {
        bary: [QUAD5_B1, QUAD5_B1, QUAD5_B1, QUAD5_A1],
        weight: QUAD5_W1,
    },
    TetQuadPoint {
        bary: [QUAD5_A2, QUAD5_B2, QUAD5_B2, QUAD5_B2],
        weight: QUAD5_W2,
    },
    TetQuadPoint {
        bary: [QUAD5_B2, QUAD5_A2, QUAD5_B2, QUAD5_B2],
        weight: QUAD5_W2,
    },
    TetQuadPoint {
        bary: [QUAD5_B2, QUAD5_B2, QUAD5_A2, QUAD5_B2],
        weight: QUAD5_W2,
    },
    TetQuadPoint {
        bary: [QUAD5_B2, QUAD5_B2, QUAD5_B2, QUAD5_A2],
        weight: QUAD5_W2,
    },
    TetQuadPoint {
        bary: [QUAD5_A3, QUAD5_A3, QUAD5_B3, QUAD5_B3],
        weight: QUAD5_W3,
    },
    TetQuadPoint {
        bary: [QUAD5_A3, QUAD5_B3, QUAD5_A3, QUAD5_B3],
        weight: QUAD5_W3,
    },
    TetQuadPoint {
        bary: [QUAD5_A3, QUAD5_B3, QUAD5_B3, QUAD5_A3],
        weight: QUAD5_W3,
    },
    TetQuadPoint {
        bary: [QUAD5_B3, QUAD5_A3, QUAD5_A3, QUAD5_B3],
        weight: QUAD5_W3,
    },
    TetQuadPoint {
        bary: [QUAD5_B3, QUAD5_A3, QUAD5_B3, QUAD5_A3],
        weight: QUAD5_W3,
    },
    TetQuadPoint {
        bary: [QUAD5_B3, QUAD5_B3, QUAD5_A3, QUAD5_A3],
        weight: QUAD5_W3,
    },
];

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(s: f64, v: [f64; 3]) -> [f64; 3] {
    [s * v[0], s * v[1], s * v[2]]
}

#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }

    a
}

#[inline]
fn factorial_u128(n: usize) -> u128 {
    let mut acc = 1_u128;

    for k in 2..=n {
        acc *= k as u128;
    }

    acc
}

/// Polynomial exactness order for symmetric tetrahedral quadrature rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TetQuadratureOrder {
    /// 1-point centroid rule, exact for polynomials up to degree 1.
    Order1,
    /// 4-point Hammer–Stroud rule, exact for polynomials up to degree 2.
    Order2,
    /// 14-point strictly-positive-weight symmetric rule, exact for polynomials up to degree 4
    /// (and degree 5).
    Order4,
    /// 14-point strictly-positive-weight Keast / Shunn–Ham rule, exact for polynomials up to
    /// degree 5.
    Order5,
}

/// Single barycentric quadrature point on a tetrahedron.
///
/// Weights across a rule are normalized to sum to `1.0`, so the integral of a function `f` over a
/// tetrahedron `K` is `geom.volume * Σ qp.weight * f(geom.map_barycentric(qp.bary))`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TetQuadPoint {
    /// Barycentric coordinates `[λ₀, λ₁, λ₂, λ₃]` summing to `1.0`.
    pub bary: [f64; 4],
    /// Normalized quadrature weight summing to `1.0` over the rule.
    pub weight: f64,
}

/// Returns the static symmetric tetrahedral quadrature rule for the requested polynomial order.
///
/// Every returned rule uses strictly interior points (`0 < λᵢ < 1`) and strictly positive weights
/// summing to `1.0`.
#[inline]
pub fn tet_quadrature_rule(order: TetQuadratureOrder) -> &'static [TetQuadPoint] {
    match order {
        TetQuadratureOrder::Order1 => &QUAD_ORDER_1,
        TetQuadratureOrder::Order2 => &QUAD_ORDER_2,
        TetQuadratureOrder::Order4 | TetQuadratureOrder::Order5 => &QUAD_ORDER_5,
    }
}

/// Exact analytical integral of a barycentric monomial `λ₀ᵃ λ₁ᵇ λ₂ᶜ λ₃ᵈ` over a tetrahedron.
///
/// Evaluates `∫_K λ₀ᵃ λ₁ᵇ λ₂ᶜ λ₃ᵈ dV = 6 * volume * (a! b! c! d!) / (a + b + c + d + 3)!`
/// without intermediate factorial overflow.
pub fn simplex_monomial_integral(volume: f64, powers: [usize; 4]) -> f64 {
    let mut sorted = powers;

    if sorted[0] > sorted[1] {
        sorted.swap(0, 1);
    }

    if sorted[2] > sorted[3] {
        sorted.swap(2, 3);
    }

    if sorted[0] > sorted[2] {
        sorted.swap(0, 2);
    }

    if sorted[1] > sorted[3] {
        sorted.swap(1, 3);
    }

    if sorted[1] > sorted[2] {
        sorted.swap(1, 2);
    }

    let [p0, p1, p2, p3] = sorted;
    let total = p0
        .checked_add(p1)
        .and_then(|s| s.checked_add(p2))
        .and_then(|s| s.checked_add(p3));

    if let Some(deg) = total
        && deg <= 31
    {
        let num = 6_u128 * factorial_u128(p0) * factorial_u128(p1) * factorial_u128(p2);
        let mut den = 1_u128;

        for k in (p3 + 1)..=(deg + 3) {
            den *= k as u128;
        }

        let g = gcd_u128(num, den);

        return volume * ((num / g) as f64 / (den / g) as f64);
    }

    let mut ratio = 6.0_f64;
    let mut den = (p3 as f64) + 1.0;

    for &p in &[p0, p1, p2] {
        for k in 1..=p {
            ratio *= (k as f64) / den;
            den += 1.0;
        }
    }

    for _ in 0..3 {
        ratio /= den;
        den += 1.0;
    }

    volume * ratio
}

/// Precomputed physical geometry and constant barycentric gradients of a single tetrahedron.
///
/// The barycentric gradients satisfy `Σᵢ ∇λᵢ = 0` and `∇λⱼ · (pᵢ - pₖ) = δᵢⱼ - δₖⱼ` regardless
/// of the vertex orientation of `coords`, while `volume` is always strictly positive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TetGeometry {
    /// Physical coordinates `[p₀, p₁, p₂, p₃]` of the four tetrahedron vertices in SI meters.
    pub coords: [[f64; 3]; 4],
    /// Strictly positive tetrahedron volume `|det(p₁ - p₀, p₂ - p₀, p₃ - p₀)| / 6` in `m³`.
    pub volume: f64,
    /// Constant barycentric gradients `[∇λ₀, ∇λ₁, ∇λ₂, ∇λ₃]` in `1/m`.
    pub grad_lambda: [[f64; 3]; 4],
}

impl TetGeometry {
    /// Constructs validated element geometry and exact barycentric gradients from four vertices.
    ///
    /// Handles both positively and negatively oriented tetrahedra: `volume` is always positive and
    /// orientation signs cancel automatically in `grad_lambda`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if any vertex coordinate is `NaN` or infinite,
    /// or [`MeshError::DegenerateCell`] with `cell_index` if the tetrahedron has zero, near-zero,
    /// or numerically singular volume.
    pub fn from_vertices(coords: [[f64; 3]; 4], cell_index: usize) -> Result<Self, MeshError> {
        for vertex in &coords {
            if vertex.iter().any(|c| !c.is_finite()) {
                return Err(MeshError::NonFiniteCoordinate);
            }
        }

        let e1 = sub3(coords[1], coords[0]);
        let e2 = sub3(coords[2], coords[0]);
        let e3 = sub3(coords[3], coords[0]);

        let c23 = cross3(e2, e3);
        let c31 = cross3(e3, e1);
        let c12 = cross3(e1, e2);

        let det6 = dot3(e1, c23);
        let scale = norm3(e1) * norm3(e2) * norm3(e3);

        if !det6.is_finite()
            || !scale.is_finite()
            || scale <= 0.0
            || Magnitude::abs(det6) <= DEGENERACY_REL_TOL * scale
        {
            return Err(MeshError::DegenerateCell { cell_index });
        }

        let volume = Magnitude::abs(det6) / 6.0;
        let inv_det = 1.0 / det6;

        let g1 = scale3(inv_det, c23);
        let g2 = scale3(inv_det, c31);
        let g3 = scale3(inv_det, c12);
        let g0 = [
            -(g1[0] + g2[0] + g3[0]),
            -(g1[1] + g2[1] + g3[1]),
            -(g1[2] + g2[2] + g3[2]),
        ];

        let grad_lambda = [g0, g1, g2, g3];

        if !volume.is_finite()
            || volume <= 0.0
            || grad_lambda.iter().any(|g| g.iter().any(|c| !c.is_finite()))
        {
            return Err(MeshError::DegenerateCell { cell_index });
        }

        Ok(Self {
            coords,
            volume,
            grad_lambda,
        })
    }

    /// Maps barycentric coordinates `[λ₀, λ₁, λ₂, λ₃]` to physical Cartesian coordinates `Σ λᵢ pᵢ`.
    #[inline]
    pub fn map_barycentric(&self, bary: [f64; 4]) -> [f64; 3] {
        [
            bary[0] * self.coords[0][0]
                + bary[1] * self.coords[1][0]
                + bary[2] * self.coords[2][0]
                + bary[3] * self.coords[3][0],
            bary[0] * self.coords[0][1]
                + bary[1] * self.coords[1][1]
                + bary[2] * self.coords[2][1]
                + bary[3] * self.coords[3][1],
            bary[0] * self.coords[0][2]
                + bary[1] * self.coords[1][2]
                + bary[2] * self.coords[2][2]
                + bary[3] * self.coords[3][2],
        ]
    }
}

/// Polynomial order for conforming scalar `H¹` Lagrange tetrahedral finite elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum H1Order {
    /// Linear Lagrange `P₁` basis (4 vertex DOFs per tetrahedron).
    First,
    /// Quadratic Lagrange `P₂` basis (4 vertex + 6 edge-midpoint = 10 DOFs per tetrahedron).
    Second,
}

/// Polynomial order for conforming vector `H(curl)` first-kind Nédélec tetrahedral elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NedelecOrder {
    /// Lowest-order Nédélec edge element (6 edge DOFs per tetrahedron).
    First,
    /// Second-order hierarchical first-kind Nédélec element (12 edge + 8 face = 20 DOFs per
    /// tetrahedron).
    Second,
}

const fn build_p2_mass_ref() -> [f64; 100] {
    let mut m = [0.0_f64; 100];
    let inv_420 = 1.0 / 420.0;

    let mut i = 0;

    while i < 4 {
        let mut j = 0;

        while j < 4 {
            m[i * 10 + j] = (if i == j { 6.0 } else { 1.0 }) * inv_420;
            j += 1;
        }

        i += 1;
    }

    let mut v = 0;

    while v < 4 {
        let mut e = 0;

        while e < 6 {
            let [a, b] = TET_LOCAL_EDGES[e];
            let coeff = (if v == a || v == b { -4.0 } else { -6.0 }) * inv_420;
            m[v * 10 + (4 + e)] = coeff;
            m[(4 + e) * 10 + v] = coeff;
            e += 1;
        }

        v += 1;
    }

    let mut e1 = 0;

    while e1 < 6 {
        let [a1, b1] = TET_LOCAL_EDGES[e1];
        let mut e2 = 0;

        while e2 < 6 {
            let [a2, b2] = TET_LOCAL_EDGES[e2];
            let coeff = if e1 == e2 {
                32.0
            } else if a1 == a2 || a1 == b2 || b1 == a2 || b1 == b2 {
                16.0
            } else {
                8.0
            } * inv_420;

            m[(4 + e1) * 10 + (4 + e2)] = coeff;
            e2 += 1;
        }

        e1 += 1;
    }

    m
}

const P2_MASS_REF: [f64; 100] = build_p2_mass_ref();

#[inline]
pub(crate) fn h1_p2_basis_values(bary: [f64; 4]) -> [f64; 10] {
    let mut values = [0.0_f64; 10];

    for i in 0..4 {
        let l = bary[i];
        values[i] = l * (2.0 * l - 1.0);
    }

    for (e, &[a, b]) in TET_LOCAL_EDGES.iter().enumerate() {
        values[4 + e] = 4.0 * bary[a] * bary[b];
    }

    values
}

#[inline]
pub(crate) fn h1_p2_basis_gradients(geom: &TetGeometry, bary: [f64; 4]) -> [[f64; 3]; 10] {
    let mut grads = [[0.0_f64; 3]; 10];

    for i in 0..4 {
        grads[i] = scale3(4.0 * bary[i] - 1.0, geom.grad_lambda[i]);
    }

    for (e, &[a, b]) in TET_LOCAL_EDGES.iter().enumerate() {
        let term_a = scale3(bary[a], geom.grad_lambda[b]);
        let term_b = scale3(bary[b], geom.grad_lambda[a]);
        grads[4 + e] = scale3(4.0, add3(term_a, term_b));
    }

    grads
}

#[inline]
pub(crate) fn h1_p1_element_mass(geom: &TetGeometry) -> [f64; 16] {
    let diag = 0.1 * geom.volume;
    let off = 0.05 * geom.volume;

    [
        diag, off, off, off, off, diag, off, off, off, off, diag, off, off, off, off, diag,
    ]
}

#[inline]
pub(crate) fn h1_p1_element_stiffness_and_mass(geom: &TetGeometry) -> ([f64; 16], [f64; 16]) {
    let mut stiffness = [0.0_f64; 16];
    let vol = geom.volume;

    for i in 0..4 {
        let gi = geom.grad_lambda[i];
        stiffness[i * 4 + i] = vol * dot3(gi, gi);

        for j in (i + 1)..4 {
            let val = vol * dot3(gi, geom.grad_lambda[j]);
            stiffness[i * 4 + j] = val;
            stiffness[j * 4 + i] = val;
        }
    }

    (stiffness, h1_p1_element_mass(geom))
}

#[inline]
pub(crate) fn h1_p2_element_stiffness_and_mass(geom: &TetGeometry) -> ([f64; 100], [f64; 100]) {
    let mut stiffness = [0.0_f64; 100];
    let mut mass = [0.0_f64; 100];

    // P2 gradients are linear in barycentric coordinates, so grad(phi_i) . grad(phi_j) is degree 2
    // and integrated exactly by the 4-point Hammer-Stroud rule.
    for qp in tet_quadrature_rule(TetQuadratureOrder::Order2) {
        let vw = geom.volume * qp.weight;
        let grads = h1_p2_basis_gradients(geom, qp.bary);

        for i in 0..10 {
            let gi = grads[i];

            for j in i..10 {
                stiffness[i * 10 + j] += vw * dot3(gi, grads[j]);
            }
        }
    }

    for i in 0..10 {
        for j in (i + 1)..10 {
            stiffness[j * 10 + i] = stiffness[i * 10 + j];
        }
    }

    let vol = geom.volume;

    for (dst, &ref_val) in mass.iter_mut().zip(P2_MASS_REF.iter()) {
        *dst = vol * ref_val;
    }

    (stiffness, mass)
}

/// Evaluates all `H¹` Lagrange scalar basis functions at barycentric point `bary`.
///
/// - [`H1Order::First`]: returns 4 values `[λ₀, λ₁, λ₂, λ₃]`.
/// - [`H1Order::Second`]: returns 10 values consisting of the 4 vertex functions `λᵢ (2λᵢ - 1)`
///   followed by the 6 edge-midpoint functions `4 λₐ λ_b` ordered by [`TET_LOCAL_EDGES`].
pub fn h1_basis_values(order: H1Order, bary: [f64; 4]) -> Vec<f64> {
    match order {
        H1Order::First => bary.to_vec(),
        H1Order::Second => h1_p2_basis_values(bary).to_vec(),
    }
}

/// Evaluates the physical gradients `∇φᵢ` of all `H¹` Lagrange basis functions at `bary`.
///
/// - [`H1Order::First`]: returns 4 constant gradients `∇λᵢ`.
/// - [`H1Order::Second`]: returns 10 gradients `(4λᵢ - 1) ∇λᵢ` for vertices `0..4`, followed by
///   `4 (λₐ ∇λ_b + λ_b ∇λₐ)` for each `[a, b]` in [`TET_LOCAL_EDGES`].
pub fn h1_basis_gradients(geom: &TetGeometry, order: H1Order, bary: [f64; 4]) -> Vec<[f64; 3]> {
    match order {
        H1Order::First => geom.grad_lambda.to_vec(),
        H1Order::Second => h1_p2_basis_gradients(geom, bary).to_vec(),
    }
}

/// Assembles exact symmetric local `H¹` stiffness and mass matrices `(S^K, M^K)` in row-major order.
///
/// Computes `S^K_{ij} = ∫_K ∇φᵢ · ∇φⱼ dV` and `M^K_{ij} = ∫_K φᵢ φⱼ dV` as flat `n × n` vectors
/// (`n = 4` for [`H1Order::First`], `n = 10` for [`H1Order::Second`]), using closed-form
/// analytical integrals for `P₁` and exact low-order / analytical formulas for `P₂`.
pub fn h1_element_stiffness_and_mass(geom: &TetGeometry, order: H1Order) -> (Vec<f64>, Vec<f64>) {
    match order {
        H1Order::First => {
            let (s, m) = h1_p1_element_stiffness_and_mass(geom);
            (s.to_vec(), m.to_vec())
        }
        H1Order::Second => {
            let (s, m) = h1_p2_element_stiffness_and_mass(geom);
            (s.to_vec(), m.to_vec())
        }
    }
}

#[inline]
pub(crate) fn nedelec_first_basis_values(
    geom: &TetGeometry,
    edge_signs: [f64; 6],
    bary: [f64; 4],
) -> [[f64; 3]; 6] {
    let mut values = [[0.0_f64; 3]; 6];

    for (e, &[i, j]) in TET_LOCAL_EDGES.iter().enumerate() {
        let s = edge_signs[e];
        let g_i = geom.grad_lambda[i];
        let g_j = geom.grad_lambda[j];

        values[e] = scale3(s, sub3(scale3(bary[i], g_j), scale3(bary[j], g_i)));
    }

    values
}

#[inline]
pub(crate) fn nedelec_first_basis_curls(geom: &TetGeometry, edge_signs: [f64; 6]) -> [[f64; 3]; 6] {
    let mut curls = [[0.0_f64; 3]; 6];

    for (e, &[i, j]) in TET_LOCAL_EDGES.iter().enumerate() {
        let s = edge_signs[e];
        curls[e] = scale3(2.0 * s, cross3(geom.grad_lambda[i], geom.grad_lambda[j]));
    }

    curls
}

#[inline]
pub(crate) fn nedelec_second_basis_values(
    geom: &TetGeometry,
    edge_signs: [f64; 6],
    face_perms: [[usize; 3]; 4],
    bary: [f64; 4],
) -> [[f64; 3]; 20] {
    let mut values = [[0.0_f64; 3]; 20];

    for (e, &[i, j]) in TET_LOCAL_EDGES.iter().enumerate() {
        let s = edge_signs[e];
        let g_i = geom.grad_lambda[i];
        let g_j = geom.grad_lambda[j];
        let ti = scale3(bary[i], g_j);
        let tj = scale3(bary[j], g_i);

        values[e] = scale3(s, sub3(ti, tj));
        values[6 + e] = add3(ti, tj);
    }

    for (f, &[a, b, c]) in face_perms.iter().enumerate() {
        let g_a = geom.grad_lambda[a];
        let g_b = geom.grad_lambda[b];
        let g_c = geom.grad_lambda[c];

        let w_bc = sub3(scale3(bary[b], g_c), scale3(bary[c], g_b));
        let w_ca = sub3(scale3(bary[c], g_a), scale3(bary[a], g_c));

        values[12 + 2 * f] = scale3(bary[a], w_bc);
        values[12 + 2 * f + 1] = scale3(bary[b], w_ca);
    }

    values
}

#[inline]
pub(crate) fn nedelec_second_basis_values_and_curls(
    geom: &TetGeometry,
    edge_signs: [f64; 6],
    face_perms: [[usize; 3]; 4],
    bary: [f64; 4],
) -> ([[f64; 3]; 20], [[f64; 3]; 20]) {
    let mut values = [[0.0_f64; 3]; 20];
    let mut curls = [[0.0_f64; 3]; 20];

    for (e, &[i, j]) in TET_LOCAL_EDGES.iter().enumerate() {
        let s = edge_signs[e];
        let g_i = geom.grad_lambda[i];
        let g_j = geom.grad_lambda[j];
        let ti = scale3(bary[i], g_j);
        let tj = scale3(bary[j], g_i);

        values[e] = scale3(s, sub3(ti, tj));
        curls[e] = scale3(2.0 * s, cross3(g_i, g_j));
        values[6 + e] = add3(ti, tj);
    }

    for (f, &[a, b, c]) in face_perms.iter().enumerate() {
        let g_a = geom.grad_lambda[a];
        let g_b = geom.grad_lambda[b];
        let g_c = geom.grad_lambda[c];

        let w_bc = sub3(scale3(bary[b], g_c), scale3(bary[c], g_b));
        let val_1 = scale3(bary[a], w_bc);
        let curl_1 = add3(cross3(g_a, w_bc), scale3(2.0 * bary[a], cross3(g_b, g_c)));

        values[12 + 2 * f] = val_1;
        curls[12 + 2 * f] = curl_1;

        let w_ca = sub3(scale3(bary[c], g_a), scale3(bary[a], g_c));
        let val_2 = scale3(bary[b], w_ca);
        let curl_2 = add3(cross3(g_b, w_ca), scale3(2.0 * bary[b], cross3(g_c, g_a)));

        values[12 + 2 * f + 1] = val_2;
        curls[12 + 2 * f + 1] = curl_2;
    }

    (values, curls)
}

#[inline]
pub(crate) fn nedelec_first_element_mass(geom: &TetGeometry, edge_signs: [f64; 6]) -> [f64; 36] {
    // Precompute the 4x4 symmetric Gram matrix G_{pq} = grad(lambda_p) . grad(lambda_q).
    let mut g_dot = [[0.0_f64; 4]; 4];

    for p in 0..4 {
        let gp = geom.grad_lambda[p];
        g_dot[p][p] = dot3(gp, gp);

        for q in (p + 1)..4 {
            let d = dot3(gp, geom.grad_lambda[q]);
            g_dot[p][q] = d;
            g_dot[q][p] = d;
        }
    }

    let vol_over_20 = 0.05 * geom.volume;
    let mut m_edge = [0.0_f64; 36];

    // Exact integral:
    //   \int_K (l_i g_j - l_j g_i) . (l_k g_l - l_l g_k) dV
    //     = (V / 20) * [ (1 + d_ik) G_jl - (1 + d_il) G_jk - (1 + d_jk) G_il + (1 + d_jl) G_ik ]
    for e in 0..6 {
        let [i, j] = TET_LOCAL_EDGES[e];
        let se = edge_signs[e];

        for f in e..6 {
            let [k, l] = TET_LOCAL_EDGES[f];
            let m_ik = if i == k { 2.0 } else { 1.0 };
            let m_il = if i == l { 2.0 } else { 1.0 };
            let m_jk = if j == k { 2.0 } else { 1.0 };
            let m_jl = if j == l { 2.0 } else { 1.0 };

            let val = (vol_over_20 * se * edge_signs[f])
                * (m_ik * g_dot[j][l] - m_il * g_dot[j][k] - m_jk * g_dot[i][l]
                    + m_jl * g_dot[i][k]);

            m_edge[e * 6 + f] = val;
            m_edge[f * 6 + e] = val;
        }
    }

    m_edge
}

#[inline]
pub(crate) fn nedelec_first_element_curl_curl_and_mass(
    geom: &TetGeometry,
    edge_signs: [f64; 6],
) -> ([f64; 36], [f64; 36]) {
    let curls = nedelec_first_basis_curls(geom, edge_signs);
    let vol = geom.volume;
    let mut k_curl = [0.0_f64; 36];

    for i in 0..6 {
        let ci = curls[i];
        k_curl[i * 6 + i] = vol * dot3(ci, ci);

        for j in (i + 1)..6 {
            let val = vol * dot3(ci, curls[j]);
            k_curl[i * 6 + j] = val;
            k_curl[j * 6 + i] = val;
        }
    }

    (k_curl, nedelec_first_element_mass(geom, edge_signs))
}

#[inline]
pub(crate) fn nedelec_second_element_curl_curl_and_mass(
    geom: &TetGeometry,
    edge_signs: [f64; 6],
    face_perms: [[usize; 3]; 4],
) -> ([f64; 400], [f64; 400]) {
    let mut k_curl = [0.0_f64; 400];
    let mut m_edge = [0.0_f64; 400];

    // 1. Constant 0..6 x 0..6 curl-curl block (analytical).
    let edge_curls = nedelec_first_basis_curls(geom, edge_signs);
    let vol = geom.volume;

    for i in 0..6 {
        let ci = edge_curls[i];
        k_curl[i * 20 + i] = vol * dot3(ci, ci);

        for j in (i + 1)..6 {
            let val = vol * dot3(ci, edge_curls[j]);
            k_curl[i * 20 + j] = val;
            k_curl[j * 20 + i] = val;
        }
    }

    // 2. Face-bubble curls (DOFs 12..20) are linear in barycentric coordinates, while DOFs 6..12
    //    have identically zero curl; 4-point Order2 quadrature integrates 0..6 x 12..20 and
    //    12..20 x 12..20 exactly.
    let mut face_cross_bc = [[0.0_f64; 3]; 4];
    let mut face_cross_ca = [[0.0_f64; 3]; 4];

    for (f, &[a, b, c]) in face_perms.iter().enumerate() {
        face_cross_bc[f] = scale3(2.0, cross3(geom.grad_lambda[b], geom.grad_lambda[c]));
        face_cross_ca[f] = scale3(2.0, cross3(geom.grad_lambda[c], geom.grad_lambda[a]));
    }

    for qp in tet_quadrature_rule(TetQuadratureOrder::Order2) {
        let vw = vol * qp.weight;
        let bary = qp.bary;
        let mut face_curls = [[0.0_f64; 3]; 8];

        for (f, &[a, b, c]) in face_perms.iter().enumerate() {
            let g_a = geom.grad_lambda[a];
            let g_b = geom.grad_lambda[b];
            let g_c = geom.grad_lambda[c];

            let w_bc = sub3(scale3(bary[b], g_c), scale3(bary[c], g_b));
            face_curls[2 * f] = add3(cross3(g_a, w_bc), scale3(bary[a], face_cross_bc[f]));

            let w_ca = sub3(scale3(bary[c], g_a), scale3(bary[a], g_c));
            face_curls[2 * f + 1] = add3(cross3(g_b, w_ca), scale3(bary[b], face_cross_ca[f]));
        }

        for i in 0..6 {
            let ci = edge_curls[i];

            for fi in 0..8 {
                k_curl[i * 20 + (12 + fi)] += vw * dot3(ci, face_curls[fi]);
            }
        }

        for fi in 0..8 {
            let cfi = face_curls[fi];
            let row = (12 + fi) * 20;

            for fj in fi..8 {
                k_curl[row + (12 + fj)] += vw * dot3(cfi, face_curls[fj]);
            }
        }
    }

    for i in 0..6 {
        for fi in 0..8 {
            let j = 12 + fi;
            k_curl[j * 20 + i] = k_curl[i * 20 + j];
        }
    }

    for fi in 0..8 {
        for fj in (fi + 1)..8 {
            let i = 12 + fi;
            let j = 12 + fj;
            k_curl[j * 20 + i] = k_curl[i * 20 + j];
        }
    }

    // 3. Degree-4 mass matrix via 14-point Order5 quadrature (values only, zero heap allocs).
    for qp in tet_quadrature_rule(TetQuadratureOrder::Order5) {
        let vw = vol * qp.weight;
        let vals = nedelec_second_basis_values(geom, edge_signs, face_perms, qp.bary);

        for i in 0..20 {
            let vi = vals[i];
            let row = i * 20;

            for j in i..20 {
                m_edge[row + j] += vw * dot3(vi, vals[j]);
            }
        }
    }

    for i in 0..20 {
        for j in (i + 1)..20 {
            m_edge[j * 20 + i] = m_edge[i * 20 + j];
        }
    }

    (k_curl, m_edge)
}

/// Evaluates `H(curl)` Nédélec vector basis functions and their physical curls at `bary`.
///
/// - [`NedelecOrder::First`] (6 DOFs): lowest-order Whitney edge 1-forms
///   `Nₑ = sₑ (λᵢ ∇λⱼ - λⱼ ∇λᵢ)` with `∇×Nₑ = 2 sₑ (∇λᵢ × ∇λⱼ)` for `[i, j] = TET_LOCAL_EDGES[e]`.
/// - [`NedelecOrder::Second`] (20 DOFs): hierarchical first-kind order-2 basis combining:
///   - DOFs `0..6`: the 6 lowest-order edge functions and curls;
///   - DOFs `6..12`: orientation-free curl-free edge gradients `λᵢ ∇λⱼ + λⱼ ∇λᵢ` with zero curl;
///   - DOFs `12..20`: 2 tangential face-bubble functions per face `f = 0..4` defined from the
///     globally sorted local vertex triple `[a, b, c] = face_perms[f]`.
pub fn nedelec_basis_values_and_curls(
    geom: &TetGeometry,
    order: NedelecOrder,
    edge_signs: [f64; 6],
    face_perms: [[usize; 3]; 4],
    bary: [f64; 4],
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    match order {
        NedelecOrder::First => {
            let vals = nedelec_first_basis_values(geom, edge_signs, bary);
            let curls = nedelec_first_basis_curls(geom, edge_signs);
            (vals.to_vec(), curls.to_vec())
        }
        NedelecOrder::Second => {
            let (vals, curls) =
                nedelec_second_basis_values_and_curls(geom, edge_signs, face_perms, bary);
            (vals.to_vec(), curls.to_vec())
        }
    }
}

/// Assembles exact symmetric local `H(curl)` curl-curl and mass matrices `(K_curl^K, M_edge^K)` in
/// row-major order.
///
/// Computes `K_curl_{ij} = ∫_K (∇×Nᵢ) · (∇×Nⱼ) dV` and `M_edge_{ij} = ∫_K Nᵢ · Nⱼ dV` as flat
/// `n × n` vectors (`n = 6` for [`NedelecOrder::First`], `n = 20` for [`NedelecOrder::Second`]),
/// using exact analytical integrals for 1st-order Nédélec and zero-allocation exact quadrature
/// for 2nd-order Nédélec.
pub fn nedelec_element_curl_curl_and_mass(
    geom: &TetGeometry,
    order: NedelecOrder,
    edge_signs: [f64; 6],
    face_perms: [[usize; 3]; 4],
) -> (Vec<f64>, Vec<f64>) {
    match order {
        NedelecOrder::First => {
            let (k, m) = nedelec_first_element_curl_curl_and_mass(geom, edge_signs);
            (k.to_vec(), m.to_vec())
        }
        NedelecOrder::Second => {
            let (k, m) = nedelec_second_element_curl_curl_and_mass(geom, edge_signs, face_perms);
            (k.to_vec(), m.to_vec())
        }
    }
}

/// Evaluates lowest-order `H(div)` Raviart–Thomas (`RT₀`) basis vectors and divergences at `bary`.
///
/// For each face `f = 0..4` (opposite local vertex `f`) with orientation sign `s = face_signs[f]`,
/// computes `Φ_f(x) = (s / (3 V_K)) (x - p_f)` and `∇·Φ_f = s / V_K`, where `x` is the physical
/// point mapped from `bary`.
pub fn raviart_thomas_basis_values_and_divs(
    geom: &TetGeometry,
    face_signs: [f64; 4],
    bary: [f64; 4],
) -> ([[f64; 3]; 4], [f64; 4]) {
    let x = geom.map_barycentric(bary);
    let inv_vol = 1.0 / geom.volume;
    let inv_3vol = inv_vol / 3.0;

    let mut values = [[0.0_f64; 3]; 4];
    let mut divs = [0.0_f64; 4];

    for f in 0..4 {
        let s = face_signs[f];
        values[f] = scale3(s * inv_3vol, sub3(x, geom.coords[f]));
        divs[f] = s * inv_vol;
    }

    (values, divs)
}

#[inline]
pub(crate) fn raviart_thomas_element_mass(geom: &TetGeometry, face_signs: [f64; 4]) -> [f64; 16] {
    let centroid = [
        0.25 * (geom.coords[0][0] + geom.coords[1][0] + geom.coords[2][0] + geom.coords[3][0]),
        0.25 * (geom.coords[0][1] + geom.coords[1][1] + geom.coords[2][1] + geom.coords[3][1]),
        0.25 * (geom.coords[0][2] + geom.coords[1][2] + geom.coords[2][2] + geom.coords[3][2]),
    ];

    let mut u = [[0.0_f64; 3]; 4];
    let mut sum_u_sq = 0.0_f64;

    for i in 0..4 {
        u[i] = sub3(geom.coords[i], centroid);
        sum_u_sq += dot3(u[i], u[i]);
    }

    let inv_9vol = 1.0 / (9.0 * geom.volume);
    let isotropic = 0.05 * sum_u_sq;
    let mut m_face = [0.0_f64; 16];

    for i in 0..4 {
        let si = face_signs[i];
        let ui = u[i];

        for j in i..4 {
            let val = (si * face_signs[j] * inv_9vol) * (isotropic + dot3(ui, u[j]));
            m_face[i * 4 + j] = val;
            m_face[j * 4 + i] = val;
        }
    }

    m_face
}

/// Assembles exact symmetric local `H(div)` div-div and mass matrices `(K_div^K, M_face^K)` for
/// lowest-order Raviart–Thomas (`RT₀`) in `4 × 4` row-major order.
///
/// Computes both `K_div_{ij} = face_signs[i] * face_signs[j] / geom.volume` and
/// `M_face_{ij} = ∫_K Φᵢ · Φⱼ dV` analytically in closed form.
pub fn raviart_thomas_element_div_and_mass(
    geom: &TetGeometry,
    face_signs: [f64; 4],
) -> ([f64; 16], [f64; 16]) {
    let inv_vol = 1.0 / geom.volume;
    let mut k_div = [0.0_f64; 16];

    for i in 0..4 {
        for j in i..4 {
            let val = face_signs[i] * face_signs[j] * inv_vol;
            k_div[i * 4 + j] = val;
            k_div[j * 4 + i] = val;
        }
    }

    (k_div, raviart_thomas_element_mass(geom, face_signs))
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    fn skewed_tet_coords() -> [[f64; 3]; 4] {
        [
            [0.2, -0.3, 0.1],
            [1.5, 0.4, 0.2],
            [0.1, 1.7, -0.5],
            [0.6, 0.3, 1.9],
        ]
    }

    fn bary_of_point(geom: &TetGeometry, x: [f64; 3]) -> [f64; 4] {
        let dx = sub3(x, geom.coords[0]);
        let l1 = dot3(geom.grad_lambda[1], dx);
        let l2 = dot3(geom.grad_lambda[2], dx);
        let l3 = dot3(geom.grad_lambda[3], dx);

        [1.0 - l1 - l2 - l3, l1, l2, l3]
    }

    fn pow_usize(base: f64, exp: usize) -> f64 {
        let mut acc = 1.0_f64;

        for _ in 0..exp {
            acc *= base;
        }

        acc
    }

    fn cholesky_spd(a: &[f64], n: usize) -> Option<Vec<f64>> {
        let mut l = vec![0.0_f64; n * n];

        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i * n + j];

                for k in 0..j {
                    sum -= l[i * n + k] * l[j * n + k];
                }

                if i == j {
                    if sum <= 0.0 || !sum.is_finite() {
                        return None;
                    }

                    // Newton square root for #![no_std] compatibility.
                    let mut root = if sum > 1.0 { sum } else { 1.0 };

                    for _ in 0..64 {
                        root = f64::midpoint(root, sum / root);
                    }

                    l[i * n + j] = root;
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
        }

        Some(l)
    }

    #[test]
    fn quadrature_rules_exact_for_all_monomials_and_positive() {
        let cases = [
            (TetQuadratureOrder::Order1, 1_usize),
            (TetQuadratureOrder::Order2, 2_usize),
            (TetQuadratureOrder::Order4, 4_usize),
            (TetQuadratureOrder::Order5, 5_usize),
        ];
        let volume = 2.37;

        for (order, max_deg) in cases {
            let rule = tet_quadrature_rule(order);
            let mut weight_sum = 0.0_f64;

            for qp in rule {
                assert!(qp.weight > 0.0, "expected strictly positive weight");
                weight_sum += qp.weight;

                let bary_sum = qp.bary[0] + qp.bary[1] + qp.bary[2] + qp.bary[3];
                assert!(Magnitude::abs(bary_sum - 1.0) < 1e-14);
                assert!(qp.bary.iter().all(|&l| l > 0.0 && l < 1.0));
            }

            assert!(Magnitude::abs(weight_sum - 1.0) < 1e-14);

            for deg in 0..=max_deg {
                for a in 0..=deg {
                    for b in 0..=(deg - a) {
                        for c in 0..=(deg - a - b) {
                            let d = deg - a - b - c;
                            let exact = simplex_monomial_integral(volume, [a, b, c, d]);
                            let mut approx = 0.0_f64;

                            for qp in rule {
                                approx += volume
                                    * qp.weight
                                    * pow_usize(qp.bary[0], a)
                                    * pow_usize(qp.bary[1], b)
                                    * pow_usize(qp.bary[2], c)
                                    * pow_usize(qp.bary[3], d);
                            }

                            let rel_err = Magnitude::abs(approx - exact) / exact;
                            assert!(
                                rel_err < 1e-13,
                                "order={order:?} powers=[{a}, {b}, {c}, {d}] rel_err={rel_err}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tet_geometry_handles_orientation_and_errors() {
        let coords = skewed_tet_coords();
        let inverted = [coords[0], coords[2], coords[1], coords[3]];

        let pos = TetGeometry::from_vertices(coords, 0).expect("valid positive tet");
        let neg = TetGeometry::from_vertices(inverted, 1).expect("valid inverted tet");

        assert!(Magnitude::abs(pos.volume - neg.volume) < 1e-14);

        for geom in [pos, neg] {
            let mut grad_sum = [0.0_f64; 3];

            for g in &geom.grad_lambda {
                grad_sum = add3(grad_sum, *g);
            }

            assert!(norm3(grad_sum) < 1e-14);

            for i in 0..4 {
                for j in 0..4 {
                    for k in 0..4 {
                        let dot = dot3(geom.grad_lambda[j], sub3(geom.coords[i], geom.coords[k]));
                        let expected =
                            if i == j { 1.0 } else { 0.0 } - if k == j { 1.0 } else { 0.0 };
                        assert!(Magnitude::abs(dot - expected) < 1e-14);
                    }
                }
            }

            let centroid = geom.map_barycentric([0.25, 0.25, 0.25, 0.25]);
            for axis in 0..3 {
                let avg = 0.25
                    * (geom.coords[0][axis]
                        + geom.coords[1][axis]
                        + geom.coords[2][axis]
                        + geom.coords[3][axis]);
                assert!(Magnitude::abs(centroid[axis] - avg) < 1e-15);
            }
        }

        let mut bad_nan = coords;
        bad_nan[2][1] = f64::NAN;
        assert_eq!(
            TetGeometry::from_vertices(bad_nan, 7),
            Err(MeshError::NonFiniteCoordinate)
        );

        let coplanar = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        assert_eq!(
            TetGeometry::from_vertices(coplanar, 42),
            Err(MeshError::DegenerateCell { cell_index: 42 })
        );
    }

    #[test]
    fn h1_p1_and_p2_basis_and_element_matrices() {
        let geom = TetGeometry::from_vertices(skewed_tet_coords(), 0).expect("valid tet");
        let test_bary = [0.17, 0.29, 0.31, 0.23];

        for order in [H1Order::First, H1Order::Second] {
            let n = match order {
                H1Order::First => 4,
                H1Order::Second => 10,
            };

            let vals = h1_basis_values(order, test_bary);
            let grads = h1_basis_gradients(&geom, order, test_bary);

            assert_eq!(vals.len(), n);
            assert_eq!(grads.len(), n);

            let val_sum: f64 = vals.iter().copied().sum();
            assert!(Magnitude::abs(val_sum - 1.0) < 1e-14);

            let mut grad_sum = [0.0_f64; 3];
            for g in &grads {
                grad_sum = add3(grad_sum, *g);
            }
            assert!(norm3(grad_sum) < 1e-14);

            // Finite-difference verification of physical gradients.
            let x0 = geom.map_barycentric(test_bary);
            let h = 1e-6;

            for axis in 0..3 {
                let mut xp = x0;
                let mut xm = x0;
                xp[axis] += h;
                xm[axis] -= h;

                let vp = h1_basis_values(order, bary_of_point(&geom, xp));
                let vm = h1_basis_values(order, bary_of_point(&geom, xm));

                for i in 0..n {
                    let fd = (vp[i] - vm[i]) / (2.0 * h);
                    assert!(Magnitude::abs(grads[i][axis] - fd) < 1e-8);
                }
            }

            let (stiff, mass) = h1_element_stiffness_and_mass(&geom, order);

            assert_eq!(stiff.len(), n * n);
            assert_eq!(mass.len(), n * n);
            assert!(cholesky_spd(&mass, n).is_some(), "mass matrix must be SPD");

            let mut mass_total = 0.0_f64;

            for i in 0..n {
                let mut row_sum = 0.0_f64;

                for j in 0..n {
                    assert_eq!(stiff[i * n + j], stiff[j * n + i]);
                    assert_eq!(mass[i * n + j], mass[j * n + i]);
                    row_sum += stiff[i * n + j];
                    mass_total += mass[i * n + j];
                }

                assert!(Magnitude::abs(row_sum) < 1e-13);
            }

            assert!(Magnitude::abs(mass_total - geom.volume) < 1e-13);
        }

        // Exact closed-form P1 mass check: M_{ij} = V * (1 + delta_{ij}) / 20.
        let (_, m1) = h1_element_stiffness_and_mass(&geom, H1Order::First);

        for i in 0..4 {
            for j in 0..4 {
                let expected = geom.volume * if i == j { 0.1 } else { 0.05 };
                assert!(Magnitude::abs(m1[i * 4 + j] - expected) < 1e-15);
            }
        }
    }

    #[test]
    fn nedelec_first_and_second_order_curls_and_matrices() {
        let geom = TetGeometry::from_vertices(skewed_tet_coords(), 0).expect("valid tet");
        let edge_signs = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
        let face_perms = [[1, 3, 2], [2, 0, 3], [0, 3, 1], [2, 1, 0]];
        let test_bary = [0.19, 0.27, 0.31, 0.23];

        // Finite-difference curl check for all 20 2nd-order Nédélec basis functions.
        let x0 = geom.map_barycentric(test_bary);
        let (_, curls) = nedelec_basis_values_and_curls(
            &geom,
            NedelecOrder::Second,
            edge_signs,
            face_perms,
            test_bary,
        );
        let h = 1e-6;
        let mut curls_fd = vec![[0.0_f64; 3]; 20];

        for axis in 0..3 {
            let mut xp = x0;
            let mut xm = x0;
            xp[axis] += h;
            xm[axis] -= h;

            let (vp, _) = nedelec_basis_values_and_curls(
                &geom,
                NedelecOrder::Second,
                edge_signs,
                face_perms,
                bary_of_point(&geom, xp),
            );
            let (vm, _) = nedelec_basis_values_and_curls(
                &geom,
                NedelecOrder::Second,
                edge_signs,
                face_perms,
                bary_of_point(&geom, xm),
            );

            for k in 0..20 {
                let deriv = scale3(0.5 / h, sub3(vp[k], vm[k]));

                match axis {
                    0 => {
                        curls_fd[k][1] -= deriv[2];
                        curls_fd[k][2] += deriv[1];
                    }
                    1 => {
                        curls_fd[k][2] -= deriv[0];
                        curls_fd[k][0] += deriv[2];
                    }
                    _ => {
                        curls_fd[k][0] -= deriv[1];
                        curls_fd[k][1] += deriv[0];
                    }
                }
            }
        }

        for k in 0..20 {
            assert!(norm3(sub3(curls[k], curls_fd[k])) < 1e-8);
        }

        // Verify symmetry, SPD mass, and curl-free gradient DOFs for both orders.
        for order in [NedelecOrder::First, NedelecOrder::Second] {
            let n = match order {
                NedelecOrder::First => 6,
                NedelecOrder::Second => 20,
            };

            let (k_curl, m_edge) =
                nedelec_element_curl_curl_and_mass(&geom, order, edge_signs, face_perms);

            assert_eq!(k_curl.len(), n * n);
            assert_eq!(m_edge.len(), n * n);
            assert!(
                cholesky_spd(&m_edge, n).is_some(),
                "Nédélec mass must be SPD"
            );

            for i in 0..n {
                for j in 0..n {
                    assert_eq!(k_curl[i * n + j], k_curl[j * n + i]);
                    assert_eq!(m_edge[i * n + j], m_edge[j * n + i]);
                }
            }

            // grad(lambda_0) lies in ker(K_curl): sum_{j=1..3} (-1/s_{0j}) N_{0j} = grad(lambda_0).
            let mut grad_l0 = vec![0.0_f64; n];

            for (e, &[i, _j]) in TET_LOCAL_EDGES.iter().enumerate() {
                if i == 0 {
                    grad_l0[e] = -1.0 / edge_signs[e];
                }
            }

            for r in 0..n {
                let mut kv = 0.0_f64;

                for c in 0..n {
                    kv += k_curl[r * n + c] * grad_l0[c];
                }

                assert!(Magnitude::abs(kv) < 1e-13);
            }

            if order == NedelecOrder::Second {
                for e in 6..12 {
                    for r in 0..20 {
                        assert_eq!(k_curl[r * 20 + e], 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn raviart_thomas_basis_fluxes_divs_and_matrices() {
        let geom = TetGeometry::from_vertices(skewed_tet_coords(), 0).expect("valid tet");
        let face_signs = [1.0, -1.0, 1.0, -1.0];

        // Check normal flux = face_signs[f] on face f and 0 on all other faces.
        for f in 0..4 {
            let [a, b, c] = TET_LOCAL_FACES[f];
            let mut bary = [0.0_f64; 4];
            bary[a] = 1.0 / 3.0;
            bary[b] = 1.0 / 3.0;
            bary[c] = 1.0 / 3.0;

            let (vals, divs) = raviart_thomas_basis_values_and_divs(&geom, face_signs, bary);
            let e1 = sub3(geom.coords[b], geom.coords[a]);
            let e2 = sub3(geom.coords[c], geom.coords[a]);
            let mut area_normal = scale3(0.5, cross3(e1, e2));

            // Orient area_normal outward from vertex f.
            if dot3(area_normal, sub3(geom.coords[a], geom.coords[f])) < 0.0 {
                area_normal = scale3(-1.0, area_normal);
            }

            for g in 0..4 {
                assert!(Magnitude::abs(divs[g] - face_signs[g] / geom.volume) < 1e-15);

                let flux = dot3(vals[g], area_normal);
                let expected = if g == f { face_signs[f] } else { 0.0 };
                assert!(Magnitude::abs(flux - expected) < 1e-14);
            }
        }

        let (k_div, m_face) = raviart_thomas_element_div_and_mass(&geom, face_signs);

        assert!(cholesky_spd(&m_face, 4).is_some(), "RT0 mass must be SPD");

        // Cross-check Order2 mass against Order5 quadrature.
        let mut m_face_q5 = [0.0_f64; 16];

        for qp in tet_quadrature_rule(TetQuadratureOrder::Order5) {
            let vw = geom.volume * qp.weight;
            let (vals, _) = raviart_thomas_basis_values_and_divs(&geom, face_signs, qp.bary);

            for i in 0..4 {
                for j in 0..4 {
                    m_face_q5[i * 4 + j] += vw * dot3(vals[i], vals[j]);
                }
            }
        }

        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(k_div[i * 4 + j], k_div[j * 4 + i]);
                assert_eq!(m_face[i * 4 + j], m_face[j * 4 + i]);

                let expected_k = face_signs[i] * face_signs[j] / geom.volume;
                assert!(Magnitude::abs(k_div[i * 4 + j] - expected_k) < 1e-15);
                assert!(Magnitude::abs(m_face[i * 4 + j] - m_face_q5[i * 4 + j]) < 1e-15);
            }
        }
    }

    #[test]
    fn analytical_and_fast_element_matrices_match_order5_quadrature() {
        let geom = TetGeometry::from_vertices(skewed_tet_coords(), 0).expect("valid tet");
        let edge_signs = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
        let face_perms = [[1, 3, 2], [2, 0, 3], [0, 3, 1], [2, 1, 0]];
        let q5 = tet_quadrature_rule(TetQuadratureOrder::Order5);

        // H1 P1 and P2 parity against direct Order5 quadrature.
        for order in [H1Order::First, H1Order::Second] {
            let n = match order {
                H1Order::First => 4,
                H1Order::Second => 10,
            };
            let (s_fast, m_fast) = h1_element_stiffness_and_mass(&geom, order);
            let mut s_ref = vec![0.0_f64; n * n];
            let mut m_ref = vec![0.0_f64; n * n];

            for qp in q5 {
                let vw = geom.volume * qp.weight;
                let vals = h1_basis_values(order, qp.bary);
                let grads = h1_basis_gradients(&geom, order, qp.bary);

                for i in 0..n {
                    for j in 0..n {
                        s_ref[i * n + j] += vw * dot3(grads[i], grads[j]);
                        m_ref[i * n + j] += vw * vals[i] * vals[j];
                    }
                }
            }

            for idx in 0..(n * n) {
                assert!(
                    Magnitude::abs(s_fast[idx] - s_ref[idx]) < 1e-14,
                    "H1 {order:?} stiffness mismatch at {idx}: {} vs {}",
                    s_fast[idx],
                    s_ref[idx]
                );
                assert!(
                    Magnitude::abs(m_fast[idx] - m_ref[idx]) < 1e-14,
                    "H1 {order:?} mass mismatch at {idx}: {} vs {}",
                    m_fast[idx],
                    m_ref[idx]
                );
            }
        }

        // Nedelec First and Second parity against direct Order5 quadrature.
        for order in [NedelecOrder::First, NedelecOrder::Second] {
            let n = match order {
                NedelecOrder::First => 6,
                NedelecOrder::Second => 20,
            };
            let (k_fast, m_fast) =
                nedelec_element_curl_curl_and_mass(&geom, order, edge_signs, face_perms);
            let mut k_ref = vec![0.0_f64; n * n];
            let mut m_ref = vec![0.0_f64; n * n];

            for qp in q5 {
                let vw = geom.volume * qp.weight;
                let (vals, curls) =
                    nedelec_basis_values_and_curls(&geom, order, edge_signs, face_perms, qp.bary);

                for i in 0..n {
                    for j in 0..n {
                        k_ref[i * n + j] += vw * dot3(curls[i], curls[j]);
                        m_ref[i * n + j] += vw * dot3(vals[i], vals[j]);
                    }
                }
            }

            for idx in 0..(n * n) {
                assert!(
                    Magnitude::abs(k_fast[idx] - k_ref[idx]) < 1e-14,
                    "Nedelec {order:?} curl-curl mismatch at {idx}: {} vs {}",
                    k_fast[idx],
                    k_ref[idx]
                );
                assert!(
                    Magnitude::abs(m_fast[idx] - m_ref[idx]) < 1e-14,
                    "Nedelec {order:?} mass mismatch at {idx}: {} vs {}",
                    m_fast[idx],
                    m_ref[idx]
                );
            }
        }
    }
}
