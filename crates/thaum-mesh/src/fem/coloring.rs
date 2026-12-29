//! Distance-1 / Distance-2 element graph coloring and SIMD-wide (`W = 4` / `W = 8`)
//! Array-of-Structures-of-Arrays (`AoSoA`) element geometric packing for lock-free parallel
//! finite-element assembly and batched matrix-free operators.
//!
//! All algorithms are `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use crate::fem::spectral_elem::{SpectralElementOperator2D, SpectralElementOperator3D};
use crate::mesh::MeshError;

/// Conflict distance in the element–DOF adjacency graph for [`color_elements_by_shared_dofs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ColoringDistance {
    /// Two elements receive distinct colors if they share at least one global DOF (`d <= 1`).
    ///
    /// Guarantees zero DOF scatter-add write conflicts across all elements in any color class.
    Distance1,
    /// Two elements receive distinct colors if they share a DOF or are both adjacent to a common
    /// third element (`d <= 2`).
    ///
    /// Guarantees conflict-free parallel updates even for two-element face-stencil or overlapping
    /// patch operators.
    Distance2,
}

/// Partition of mesh elements into conflict-free color classes.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ElementColoring {
    distance: ColoringDistance,
    color_of: Vec<usize>,
    classes: Vec<Vec<usize>>,
}

impl ElementColoring {
    /// Conflict distance enforced by this coloring.
    #[inline]
    pub const fn distance(&self) -> ColoringDistance {
        self.distance
    }

    /// Total number of elements colored.
    #[inline]
    pub fn num_elements(&self) -> usize {
        self.color_of.len()
    }

    /// Total number of distinct color classes.
    #[inline]
    pub fn num_colors(&self) -> usize {
        self.classes.len()
    }

    /// Color index assigned to each element (`color_of[elem]`).
    #[inline]
    pub fn color_of(&self) -> &[usize] {
        &self.color_of
    }

    /// Element index lists grouped by color class (sorted ascending within each class).
    #[inline]
    pub fn classes(&self) -> &[Vec<usize>] {
        &self.classes
    }

    /// Element indices belonging to color class `color`.
    #[inline]
    pub fn class(&self, color: usize) -> Option<&[usize]> {
        self.classes.get(color).map(Vec::as_slice)
    }

    /// Verify that no two elements in any color class share a global DOF (distance-1 invariant).
    pub fn verify_no_shared_dof_conflicts(&self, num_dofs: usize, elem_dofs: &[&[usize]]) -> bool {
        if elem_dofs.len() != self.color_of.len() {
            return false;
        }

        let mut seen_stamp = vec![usize::MAX; num_dofs];

        for (color_idx, class) in self.classes.iter().enumerate() {
            for &e in class {
                if self.color_of[e] != color_idx {
                    return false;
                }

                for &d in elem_dofs[e] {
                    if d >= num_dofs {
                        return false;
                    }

                    if seen_stamp[d] == color_idx {
                        return false;
                    }
                }

                for &d in elem_dofs[e] {
                    seen_stamp[d] = color_idx;
                }
            }
        }

        true
    }
}

/// Partition elements into conflict-free color classes at [`ColoringDistance::Distance1`] or
/// [`ColoringDistance::Distance2`] based on shared global DOF indices.
///
/// Uses largest-first degree ordering with deterministic tie-breaking by element index, sorting
/// elements ascending within each resulting color class for cache locality.
///
/// # Errors
///
/// Returns [`MeshError::InvalidVertexIndex`] if any element references a DOF `>= num_dofs`.
pub fn color_elements_by_shared_dofs(
    num_dofs: usize,
    elem_dofs: &[&[usize]],
    distance: ColoringDistance,
) -> Result<ElementColoring, MeshError> {
    let n_elem = elem_dofs.len();

    if n_elem == 0 {
        return Ok(ElementColoring {
            distance,
            color_of: Vec::new(),
            classes: Vec::new(),
        });
    }

    // Build CSR dof -> incident elements map.
    let mut dof_counts = vec![0_usize; num_dofs];

    for dofs in elem_dofs {
        for &d in *dofs {
            if d >= num_dofs {
                return Err(MeshError::InvalidVertexIndex {
                    index: d,
                    vertex_count: num_dofs,
                });
            }

            dof_counts[d] += 1;
        }
    }

    let mut dof_ptr = vec![0_usize; num_dofs + 1];

    for d in 0..num_dofs {
        dof_ptr[d + 1] = dof_ptr[d] + dof_counts[d];
    }

    let mut dof_elems = vec![0_usize; dof_ptr[num_dofs]];
    let mut cursor = dof_ptr[..num_dofs].to_vec();

    for (e, dofs) in elem_dofs.iter().enumerate() {
        for &d in *dofs {
            let pos = cursor[d];
            dof_elems[pos] = e;
            cursor[d] = pos + 1;
        }
    }

    // Build deduplicated distance-1 element adjacency.
    let mut adj1: Vec<Vec<usize>> = vec![Vec::new(); n_elem];
    let mut mark = vec![usize::MAX; n_elem];

    for (e, dofs) in elem_dofs.iter().enumerate() {
        mark[e] = e;

        for &d in *dofs {
            for &nb in &dof_elems[dof_ptr[d]..dof_ptr[d + 1]] {
                if mark[nb] != e {
                    mark[nb] = e;
                    adj1[e].push(nb);
                }
            }
        }
    }

    // Optionally expand to distance-2 adjacency.
    let adj: Vec<Vec<usize>> = match distance {
        ColoringDistance::Distance1 => adj1,
        ColoringDistance::Distance2 => {
            let mut adj2: Vec<Vec<usize>> = vec![Vec::new(); n_elem];
            mark.fill(usize::MAX);

            for e in 0..n_elem {
                mark[e] = e;

                for &nb1 in &adj1[e] {
                    if mark[nb1] != e {
                        mark[nb1] = e;
                        adj2[e].push(nb1);
                    }

                    for &nb2 in &adj1[nb1] {
                        if mark[nb2] != e {
                            mark[nb2] = e;
                            adj2[e].push(nb2);
                        }
                    }
                }
            }

            adj2
        }
    };

    // Largest-first greedy coloring with O(deg) forbidden-color timestamping.
    let mut visit_order: Vec<usize> = (0..n_elem).collect();
    visit_order.sort_unstable_by(|&a, &b| adj[b].len().cmp(&adj[a].len()).then_with(|| a.cmp(&b)));

    let mut color_of = vec![usize::MAX; n_elem];
    let mut forbidden_stamp: Vec<usize> = Vec::new();
    let mut num_colors = 0_usize;

    for (step, &e) in visit_order.iter().enumerate() {
        for &nb in &adj[e] {
            let c = color_of[nb];

            if c != usize::MAX {
                forbidden_stamp[c] = step;
            }
        }

        let mut chosen = num_colors;

        for (c, &stamp) in forbidden_stamp.iter().enumerate() {
            if stamp != step {
                chosen = c;
                break;
            }
        }

        if chosen == num_colors {
            forbidden_stamp.push(usize::MAX);
            num_colors += 1;
        }

        color_of[e] = chosen;
    }

    let mut classes = vec![Vec::new(); num_colors];

    for (e, &c) in color_of.iter().enumerate() {
        classes[c].push(e);
    }

    Ok(ElementColoring {
        distance,
        color_of,
        classes,
    })
}

/// Convenience wrapper around [`color_elements_by_shared_dofs`] for flat fixed-width element DOF
/// arrays (`elem_dofs_flat.len() == num_elements * dofs_per_elem`).
///
/// # Errors
///
/// Returns [`MeshError::InvalidGridDimensions`] if `dofs_per_elem == 0`,
/// [`MeshError::FieldLengthMismatch`] if `elem_dofs_flat.len()` is not a multiple of
/// `dofs_per_elem`, or [`MeshError::InvalidVertexIndex`] if any DOF is `>= num_dofs`.
pub fn color_elements_by_shared_dofs_flat(
    num_dofs: usize,
    elem_dofs_flat: &[usize],
    dofs_per_elem: usize,
    distance: ColoringDistance,
) -> Result<ElementColoring, MeshError> {
    if dofs_per_elem == 0 {
        return Err(MeshError::InvalidGridDimensions);
    }

    if !elem_dofs_flat.len().is_multiple_of(dofs_per_elem) {
        return Err(MeshError::FieldLengthMismatch {
            expected: (elem_dofs_flat.len() / dofs_per_elem + 1) * dofs_per_elem,
            actual: elem_dofs_flat.len(),
        });
    }

    let n_elem = elem_dofs_flat.len() / dofs_per_elem;
    let mut slices = Vec::with_capacity(n_elem);

    for e in 0..n_elem {
        let start = e * dofs_per_elem;
        slices.push(&elem_dofs_flat[start..start + dofs_per_elem]);
    }

    color_elements_by_shared_dofs(num_dofs, &slices, distance)
}

/// SIMD-wide (`W = 4` or `W = 8`) Array-of-Structures-of-Arrays (`AoSoA`) element geometric
/// factor pack organized by conflict-free [`ElementColoring`] classes.
///
/// Within every color class, elements are grouped into batches of `W` elements with trailing
/// inactive lanes padded with zero geometric weights so SIMD kernels execute 100% branch-free
/// without DOF write conflicts across lanes or across batches in the same color class.
#[derive(Clone, Debug, PartialEq)]
pub struct ElementGeoAoSoA<const W: usize> {
    num_dofs: usize,
    num_elements: usize,
    dofs_per_elem: usize,
    metric_components: usize,
    num_batches: usize,
    /// Per-color contiguous batch index range `color_batch_ranges[color]`.
    color_batch_ranges: Vec<Range<usize>>,
    /// Number of active (non-padded) lanes in each batch (`1..=W`).
    batch_active_lanes: Vec<usize>,
    /// Original element indices packed into each batch (padded lanes repeat lane 0).
    batch_elem_ids: Vec<[usize; W]>,
    /// Global DOF indices per `(batch, local_q)`: `[batch * dofs_per_elem + local_q][lane]`.
    batch_dofs: Vec<[usize; W]>,
    /// Symmetric metric tensor factors `[batch][qpt][comp][lane]` in AoSoA layout.
    q_metric: Vec<[f64; W]>,
    /// Quadrature mass weights `[batch][qpt][lane]` in AoSoA layout.
    q_mass: Vec<[f64; W]>,
}

/// Reusable SIMD-wide scratch buffers for zero-allocation (`alloc_count == 0`) AoSoA spectral
/// operator application via [`ElementGeoAoSoA::apply_spectral_2d_into`] and
/// [`ElementGeoAoSoA::apply_spectral_3d_into`].
#[derive(Clone, Debug)]
pub struct AoSoAWorkspace<const W: usize> {
    u_loc: Vec<[f64; W]>,
    du0: Vec<[f64; W]>,
    du1: Vec<[f64; W]>,
    du2: Vec<[f64; W]>,
    f0: Vec<[f64; W]>,
    f1: Vec<[f64; W]>,
    f2: Vec<[f64; W]>,
    y_loc: Vec<[f64; W]>,
}

impl<const W: usize> AoSoAWorkspace<W> {
    /// Pre-allocate AoSoA scratch buffers for a 2D element pack of polynomial order `p`.
    pub fn for_2d(order: usize) -> Self {
        let n_loc = (order + 1) * (order + 1);

        Self {
            u_loc: vec![[0.0; W]; n_loc],
            du0: vec![[0.0; W]; n_loc],
            du1: vec![[0.0; W]; n_loc],
            du2: Vec::new(),
            f0: vec![[0.0; W]; n_loc],
            f1: vec![[0.0; W]; n_loc],
            f2: Vec::new(),
            y_loc: vec![[0.0; W]; n_loc],
        }
    }

    /// Pre-allocate AoSoA scratch buffers for a 3D element pack of polynomial order `p`.
    pub fn for_3d(order: usize) -> Self {
        let n1d = order + 1;
        let n_loc = n1d * n1d * n1d;

        Self {
            u_loc: vec![[0.0; W]; n_loc],
            du0: vec![[0.0; W]; n_loc],
            du1: vec![[0.0; W]; n_loc],
            du2: vec![[0.0; W]; n_loc],
            f0: vec![[0.0; W]; n_loc],
            f1: vec![[0.0; W]; n_loc],
            f2: vec![[0.0; W]; n_loc],
            y_loc: vec![[0.0; W]; n_loc],
        }
    }

    fn ensure_2d(&mut self, n_loc: usize) {
        if self.u_loc.len() < n_loc {
            self.u_loc.resize(n_loc, [0.0; W]);
            self.du0.resize(n_loc, [0.0; W]);
            self.du1.resize(n_loc, [0.0; W]);
            self.f0.resize(n_loc, [0.0; W]);
            self.f1.resize(n_loc, [0.0; W]);
            self.y_loc.resize(n_loc, [0.0; W]);
        }
    }

    fn ensure_3d(&mut self, n_loc: usize) {
        if self.u_loc.len() < n_loc || self.du2.len() < n_loc {
            self.u_loc.resize(n_loc, [0.0; W]);
            self.du0.resize(n_loc, [0.0; W]);
            self.du1.resize(n_loc, [0.0; W]);
            self.du2.resize(n_loc, [0.0; W]);
            self.f0.resize(n_loc, [0.0; W]);
            self.f1.resize(n_loc, [0.0; W]);
            self.f2.resize(n_loc, [0.0; W]);
            self.y_loc.resize(n_loc, [0.0; W]);
        }
    }
}

impl<const W: usize> ElementGeoAoSoA<W> {
    /// Pack a 2D [`SpectralElementOperator2D`]'s quadrature-point geometric factors into SIMD-wide
    /// `AoSoA` batches ordered by `coloring`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `W == 0`, or
    /// [`MeshError::FieldLengthMismatch`] if `coloring.num_elements() != op.num_elements()`.
    pub fn from_spectral_2d(
        op: &SpectralElementOperator2D,
        elem_dofs_flat: &[usize],
        coloring: &ElementColoring,
    ) -> Result<Self, MeshError> {
        let n_loc = op.n1d() * op.n1d();
        let mut flat_metric = Vec::with_capacity(op.q_metric().len() * 3);

        for g in op.q_metric() {
            flat_metric.extend_from_slice(g);
        }

        Self::from_element_factors(
            op.num_dofs(),
            n_loc,
            3,
            elem_dofs_flat,
            &flat_metric,
            op.q_mass(),
            coloring,
        )
    }

    /// Pack a 3D [`SpectralElementOperator3D`]'s quadrature-point geometric factors into SIMD-wide
    /// `AoSoA` batches ordered by `coloring`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `W == 0`, or
    /// [`MeshError::FieldLengthMismatch`] if `coloring.num_elements() != op.num_elements()`.
    pub fn from_spectral_3d(
        op: &SpectralElementOperator3D,
        elem_dofs_flat: &[usize],
        coloring: &ElementColoring,
    ) -> Result<Self, MeshError> {
        let n1d = op.n1d();
        let n_loc = n1d * n1d * n1d;
        let mut flat_metric = Vec::with_capacity(op.q_metric().len() * 6);

        for g in op.q_metric() {
            flat_metric.extend_from_slice(g);
        }

        Self::from_element_factors(
            op.num_dofs(),
            n_loc,
            6,
            elem_dofs_flat,
            &flat_metric,
            op.q_mass(),
            coloring,
        )
    }

    /// Generic constructor packing raw per-element DOFs, quadrature metric tensors
    /// (`num_elements * dofs_per_elem * metric_components`), and mass weights
    /// (`num_elements * dofs_per_elem`) into color-grouped SIMD `AoSoA` batches of width `W`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `W == 0`, `dofs_per_elem == 0`, or
    /// `metric_components == 0`; [`MeshError::FieldLengthMismatch`] if any input buffer length
    /// disagrees with `coloring.num_elements()`; or [`MeshError::InvalidVertexIndex`] if any DOF
    /// is `>= num_dofs`.
    pub fn from_element_factors(
        num_dofs: usize,
        dofs_per_elem: usize,
        metric_components: usize,
        elem_dofs_flat: &[usize],
        q_metric_flat: &[f64],
        q_mass_flat: &[f64],
        coloring: &ElementColoring,
    ) -> Result<Self, MeshError> {
        if W == 0 || dofs_per_elem == 0 || metric_components == 0 {
            return Err(MeshError::InvalidGridDimensions);
        }

        let num_elements = coloring.num_elements();
        let expected_dofs = num_elements * dofs_per_elem;
        let expected_metric = expected_dofs * metric_components;

        if elem_dofs_flat.len() != expected_dofs {
            return Err(MeshError::FieldLengthMismatch {
                expected: expected_dofs,
                actual: elem_dofs_flat.len(),
            });
        }

        if q_metric_flat.len() != expected_metric {
            return Err(MeshError::FieldLengthMismatch {
                expected: expected_metric,
                actual: q_metric_flat.len(),
            });
        }

        if q_mass_flat.len() != expected_dofs {
            return Err(MeshError::FieldLengthMismatch {
                expected: expected_dofs,
                actual: q_mass_flat.len(),
            });
        }

        for &d in elem_dofs_flat {
            if d >= num_dofs {
                return Err(MeshError::InvalidVertexIndex {
                    index: d,
                    vertex_count: num_dofs,
                });
            }
        }

        let mut color_batch_ranges = Vec::with_capacity(coloring.num_colors());
        let mut batch_active_lanes = Vec::new();
        let mut batch_elem_ids = Vec::new();
        let mut batch_dofs = Vec::new();
        let mut q_metric = Vec::new();
        let mut q_mass = Vec::new();

        for class in coloring.classes() {
            let start_batch = batch_active_lanes.len();

            for chunk in class.chunks(W) {
                let active = chunk.len();
                let mut e_ids = [chunk[0]; W];

                for (lane, &e) in chunk.iter().enumerate() {
                    e_ids[lane] = e;
                }

                batch_active_lanes.push(active);
                batch_elem_ids.push(e_ids);

                for q in 0..dofs_per_elem {
                    let mut dofs_q = [elem_dofs_flat[chunk[0] * dofs_per_elem + q]; W];
                    let mut mass_q = [0.0_f64; W];

                    for (lane, &e) in chunk.iter().enumerate() {
                        let flat_q = e * dofs_per_elem + q;
                        dofs_q[lane] = elem_dofs_flat[flat_q];
                        mass_q[lane] = q_mass_flat[flat_q];
                    }

                    batch_dofs.push(dofs_q);
                    q_mass.push(mass_q);

                    for c in 0..metric_components {
                        let mut comp_q = [0.0_f64; W];

                        for (lane, &e) in chunk.iter().enumerate() {
                            let flat_q = e * dofs_per_elem + q;
                            comp_q[lane] = q_metric_flat[flat_q * metric_components + c];
                        }

                        q_metric.push(comp_q);
                    }
                }
            }

            let end_batch = batch_active_lanes.len();
            color_batch_ranges.push(start_batch..end_batch);
        }

        let num_batches = batch_active_lanes.len();

        Ok(Self {
            num_dofs,
            num_elements,
            dofs_per_elem,
            metric_components,
            num_batches,
            color_batch_ranges,
            batch_active_lanes,
            batch_elem_ids,
            batch_dofs,
            q_metric,
            q_mass,
        })
    }

    /// SIMD lane width `W`.
    #[inline]
    pub const fn lane_width(&self) -> usize {
        W
    }

    /// Total number of global DOFs.
    #[inline]
    pub const fn num_dofs(&self) -> usize {
        self.num_dofs
    }

    /// Total number of packed elements.
    #[inline]
    pub const fn num_elements(&self) -> usize {
        self.num_elements
    }

    /// Local DOFs (and quadrature points) per element.
    #[inline]
    pub const fn dofs_per_elem(&self) -> usize {
        self.dofs_per_elem
    }

    /// Number of symmetric metric components per quadrature point (`3` in 2D, `6` in 3D).
    #[inline]
    pub const fn metric_components(&self) -> usize {
        self.metric_components
    }

    /// Total number of SIMD batches across all color classes.
    #[inline]
    pub const fn num_batches(&self) -> usize {
        self.num_batches
    }

    /// Contiguous batch index ranges grouped by conflict-free color class.
    #[inline]
    pub fn color_batch_ranges(&self) -> &[Range<usize>] {
        &self.color_batch_ranges
    }

    /// Number of active (non-padded) lanes (`1..=W`) in `batch`.
    #[inline]
    pub fn batch_active_lanes(&self, batch: usize) -> usize {
        self.batch_active_lanes[batch]
    }

    /// Element indices stored in `batch` (padded lanes repeat lane `0`).
    #[inline]
    pub fn batch_elem_ids(&self, batch: usize) -> &[usize; W] {
        &self.batch_elem_ids[batch]
    }

    /// Global DOF indices at local quadrature point `q` across all `W` lanes of `batch`.
    #[inline]
    pub fn batch_dofs(&self, batch: usize, q: usize) -> &[usize; W] {
        &self.batch_dofs[batch * self.dofs_per_elem + q]
    }

    /// Metric component `comp` at local quadrature point `q` across all `W` lanes of `batch`.
    #[inline]
    pub fn batch_metric(&self, batch: usize, q: usize, comp: usize) -> &[f64; W] {
        let idx = (batch * self.dofs_per_elem + q) * self.metric_components + comp;
        &self.q_metric[idx]
    }

    /// Mass weight at local quadrature point `q` across all `W` lanes of `batch`.
    #[inline]
    pub fn batch_mass(&self, batch: usize, q: usize) -> &[f64; W] {
        &self.q_mass[batch * self.dofs_per_elem + q]
    }

    /// Evaluate the 2D spectral-element operator `y = A x` over SIMD-wide `AoSoA` batches with
    /// **zero heap allocations** (`alloc_count == 0`) when `ws` was pre-sized via
    /// [`AoSoAWorkspace::for_2d`].
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `op`, `self`, `x`, or `y` dimensions do not
    /// match, or [`MeshError::InvalidGridDimensions`] if `self.metric_components() != 3`.
    pub fn apply_spectral_2d_into(
        &self,
        op: &SpectralElementOperator2D,
        diff: &[f64],
        diff_t: &[f64],
        x: &[f64],
        y: &mut [f64],
        ws: &mut AoSoAWorkspace<W>,
    ) -> Result<(), MeshError> {
        let n = op.n1d();
        let n_loc = n * n;

        if self.metric_components != 3 {
            return Err(MeshError::InvalidGridDimensions);
        }

        if self.dofs_per_elem != n_loc
            || self.num_dofs != op.num_dofs()
            || x.len() != self.num_dofs
            || y.len() != self.num_dofs
            || diff.len() != n_loc
            || diff_t.len() != n_loc
        {
            return Err(MeshError::FieldLengthMismatch {
                expected: self.num_dofs,
                actual: x.len(),
            });
        }

        ws.ensure_2d(n_loc);
        y.fill(0.0);

        let dirichlet = op.dirichlet_dofs();
        let u_loc = &mut ws.u_loc[..n_loc];
        let du0 = &mut ws.du0[..n_loc];
        let du1 = &mut ws.du1[..n_loc];
        let f0 = &mut ws.f0[..n_loc];
        let f1 = &mut ws.f1[..n_loc];
        let y_loc = &mut ws.y_loc[..n_loc];

        for batch in 0..self.num_batches {
            let active = self.batch_active_lanes[batch];
            let dofs_base = batch * n_loc;

            // 1. Gather W lanes simultaneously (masking Dirichlet entries via binary search if any).
            for q in 0..n_loc {
                let d_lanes = &self.batch_dofs[dofs_base + q];
                let mut vals = [0.0_f64; W];

                for lane in 0..active {
                    let g = d_lanes[lane];
                    vals[lane] = if !dirichlet.is_empty() && dirichlet.binary_search(&g).is_ok() {
                        0.0
                    } else {
                        x[g]
                    };
                }

                u_loc[q] = vals;
            }

            // 2. Batched W-wide 1D contractions along ξ and η.
            for j in 0..n {
                let row = j * n;

                for i in 0..n {
                    let d_row = &diff[i * n..(i + 1) * n];
                    let mut sum = [0.0_f64; W];

                    for m in 0..n {
                        let dm = d_row[m];
                        let um = u_loc[row + m];

                        for lane in 0..W {
                            sum[lane] += dm * um[lane];
                        }
                    }

                    du0[row + i] = sum;
                }
            }

            for j in 0..n {
                let d_row = &diff[j * n..(j + 1) * n];

                for i in 0..n {
                    let mut sum = [0.0_f64; W];

                    for m in 0..n {
                        let dm = d_row[m];
                        let um = u_loc[m * n + i];

                        for lane in 0..W {
                            sum[lane] += dm * um[lane];
                        }
                    }

                    du1[j * n + i] = sum;
                }
            }

            // 3. Pointwise W-wide metric tensor + mass scaling.
            for q in 0..n_loc {
                let m_base = (dofs_base + q) * 3;
                let g00 = self.q_metric[m_base];
                let g01 = self.q_metric[m_base + 1];
                let g11 = self.q_metric[m_base + 2];
                let mq = self.q_mass[dofs_base + q];
                let r0 = du0[q];
                let r1 = du1[q];
                let uq = u_loc[q];

                let mut s0 = [0.0_f64; W];
                let mut s1 = [0.0_f64; W];
                let mut yq = [0.0_f64; W];

                for lane in 0..W {
                    s0[lane] = g00[lane] * r0[lane] + g01[lane] * r1[lane];
                    s1[lane] = g01[lane] * r0[lane] + g11[lane] * r1[lane];
                    yq[lane] = mq[lane] * uq[lane];
                }

                f0[q] = s0;
                f1[q] = s1;
                y_loc[q] = yq;
            }

            // 4. Batched W-wide adjoint contractions.
            for j in 0..n {
                let row = j * n;

                for i in 0..n {
                    let dt_row = &diff_t[i * n..(i + 1) * n];
                    let mut acc = y_loc[row + i];

                    for m in 0..n {
                        let dm = dt_row[m];
                        let fm = f0[row + m];

                        for lane in 0..W {
                            acc[lane] += dm * fm[lane];
                        }
                    }

                    y_loc[row + i] = acc;
                }
            }

            for j in 0..n {
                let dt_row = &diff_t[j * n..(j + 1) * n];

                for i in 0..n {
                    let mut acc = y_loc[j * n + i];

                    for m in 0..n {
                        let dm = dt_row[m];
                        let fm = f1[m * n + i];

                        for lane in 0..W {
                            acc[lane] += dm * fm[lane];
                        }
                    }

                    y_loc[j * n + i] = acc;
                }
            }

            // 5. Conflict-free scatter-add across all `active` lanes (guaranteed disjoint DOFs!).
            for q in 0..n_loc {
                let d_lanes = &self.batch_dofs[dofs_base + q];
                let yq = y_loc[q];

                for lane in 0..active {
                    y[d_lanes[lane]] += yq[lane];
                }
            }
        }

        for &d in dirichlet {
            y[d] = x[d];
        }

        Ok(())
    }

    /// Evaluate the 3D spectral-element operator `y = A x` over SIMD-wide `AoSoA` batches with
    /// **zero heap allocations** (`alloc_count == 0`) when `ws` was pre-sized via
    /// [`AoSoAWorkspace::for_3d`].
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `op`, `self`, `x`, or `y` dimensions do not
    /// match, or [`MeshError::InvalidGridDimensions`] if `self.metric_components() != 6`.
    pub fn apply_spectral_3d_into(
        &self,
        op: &SpectralElementOperator3D,
        diff: &[f64],
        diff_t: &[f64],
        x: &[f64],
        y: &mut [f64],
        ws: &mut AoSoAWorkspace<W>,
    ) -> Result<(), MeshError> {
        let n = op.n1d();
        let n2 = n * n;
        let n_loc = n * n2;

        if self.metric_components != 6 {
            return Err(MeshError::InvalidGridDimensions);
        }

        if self.dofs_per_elem != n_loc
            || self.num_dofs != op.num_dofs()
            || x.len() != self.num_dofs
            || y.len() != self.num_dofs
            || diff.len() != n2
            || diff_t.len() != n2
        {
            return Err(MeshError::FieldLengthMismatch {
                expected: self.num_dofs,
                actual: x.len(),
            });
        }

        ws.ensure_3d(n_loc);
        y.fill(0.0);

        let dirichlet = op.dirichlet_dofs();
        let u_loc = &mut ws.u_loc[..n_loc];
        let du0 = &mut ws.du0[..n_loc];
        let du1 = &mut ws.du1[..n_loc];
        let du2 = &mut ws.du2[..n_loc];
        let f0 = &mut ws.f0[..n_loc];
        let f1 = &mut ws.f1[..n_loc];
        let f2 = &mut ws.f2[..n_loc];
        let y_loc = &mut ws.y_loc[..n_loc];

        for batch in 0..self.num_batches {
            let active = self.batch_active_lanes[batch];
            let dofs_base = batch * n_loc;

            for q in 0..n_loc {
                let d_lanes = &self.batch_dofs[dofs_base + q];
                let mut vals = [0.0_f64; W];

                for lane in 0..active {
                    let g = d_lanes[lane];
                    vals[lane] = if !dirichlet.is_empty() && dirichlet.binary_search(&g).is_ok() {
                        0.0
                    } else {
                        x[g]
                    };
                }

                u_loc[q] = vals;
            }

            // Forward contractions along ξ, η, ζ across W lanes.
            for kj in 0..n2 {
                let row = kj * n;

                for i in 0..n {
                    let d_row = &diff[i * n..(i + 1) * n];
                    let mut sum = [0.0_f64; W];

                    for m in 0..n {
                        let dm = d_row[m];
                        let um = u_loc[row + m];

                        for lane in 0..W {
                            sum[lane] += dm * um[lane];
                        }
                    }

                    du0[row + i] = sum;
                }
            }

            for k in 0..n {
                let slab = k * n2;

                for j in 0..n {
                    let d_row = &diff[j * n..(j + 1) * n];

                    for i in 0..n {
                        let mut sum = [0.0_f64; W];

                        for m in 0..n {
                            let dm = d_row[m];
                            let um = u_loc[slab + m * n + i];

                            for lane in 0..W {
                                sum[lane] += dm * um[lane];
                            }
                        }

                        du1[slab + j * n + i] = sum;
                    }
                }
            }

            for k in 0..n {
                let d_row = &diff[k * n..(k + 1) * n];

                for ji in 0..n2 {
                    let mut sum = [0.0_f64; W];

                    for m in 0..n {
                        let dm = d_row[m];
                        let um = u_loc[m * n2 + ji];

                        for lane in 0..W {
                            sum[lane] += dm * um[lane];
                        }
                    }

                    du2[k * n2 + ji] = sum;
                }
            }

            // Pointwise 3x3 symmetric metric + mass across W lanes.
            for q in 0..n_loc {
                let m_base = (dofs_base + q) * 6;
                let g00 = self.q_metric[m_base];
                let g01 = self.q_metric[m_base + 1];
                let g02 = self.q_metric[m_base + 2];
                let g11 = self.q_metric[m_base + 3];
                let g12 = self.q_metric[m_base + 4];
                let g22 = self.q_metric[m_base + 5];
                let mq = self.q_mass[dofs_base + q];
                let r0 = du0[q];
                let r1 = du1[q];
                let r2 = du2[q];
                let uq = u_loc[q];

                let mut s0 = [0.0_f64; W];
                let mut s1 = [0.0_f64; W];
                let mut s2 = [0.0_f64; W];
                let mut yq = [0.0_f64; W];

                for lane in 0..W {
                    s0[lane] = g00[lane] * r0[lane] + g01[lane] * r1[lane] + g02[lane] * r2[lane];
                    s1[lane] = g01[lane] * r0[lane] + g11[lane] * r1[lane] + g12[lane] * r2[lane];
                    s2[lane] = g02[lane] * r0[lane] + g12[lane] * r1[lane] + g22[lane] * r2[lane];
                    yq[lane] = mq[lane] * uq[lane];
                }

                f0[q] = s0;
                f1[q] = s1;
                f2[q] = s2;
                y_loc[q] = yq;
            }

            // Adjoint contractions along ξ, η, ζ across W lanes.
            for kj in 0..n2 {
                let row = kj * n;

                for i in 0..n {
                    let dt_row = &diff_t[i * n..(i + 1) * n];
                    let mut acc = y_loc[row + i];

                    for m in 0..n {
                        let dm = dt_row[m];
                        let fm = f0[row + m];

                        for lane in 0..W {
                            acc[lane] += dm * fm[lane];
                        }
                    }

                    y_loc[row + i] = acc;
                }
            }

            for k in 0..n {
                let slab = k * n2;

                for j in 0..n {
                    let dt_row = &diff_t[j * n..(j + 1) * n];

                    for i in 0..n {
                        let mut acc = y_loc[slab + j * n + i];

                        for m in 0..n {
                            let dm = dt_row[m];
                            let fm = f1[slab + m * n + i];

                            for lane in 0..W {
                                acc[lane] += dm * fm[lane];
                            }
                        }

                        y_loc[slab + j * n + i] = acc;
                    }
                }
            }

            for k in 0..n {
                let dt_row = &diff_t[k * n..(k + 1) * n];

                for ji in 0..n2 {
                    let mut acc = y_loc[k * n2 + ji];

                    for m in 0..n {
                        let dm = dt_row[m];
                        let fm = f2[m * n2 + ji];

                        for lane in 0..W {
                            acc[lane] += dm * fm[lane];
                        }
                    }

                    y_loc[k * n2 + ji] = acc;
                }
            }

            for q in 0..n_loc {
                let d_lanes = &self.batch_dofs[dofs_base + q];
                let yq = y_loc[q];

                for lane in 0..active {
                    y[d_lanes[lane]] += yq[lane];
                }
            }
        }

        for &d in dirichlet {
            y[d] = x[d];
        }

        Ok(())
    }
}
