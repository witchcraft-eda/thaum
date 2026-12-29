//! Non-conforming 2D forest-of-quadtrees $hp$-AMR mesh (`AmrQuadMesh`) supporting 2:1 balance,
//! isotropic 1-to-4 refinement, 4-to-1 coarsening, per-element polynomial orders `p ∈ 1..=6`, and
//! exact face neighbor adjacency queries.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use thaum::{Float, Magnitude};

use crate::fem::spectral_elem::{MAX_SPECTRAL_ORDER, MIN_SPECTRAL_ORDER};
use crate::mesh::{MeshError, RegionId};

/// Cardinal side of an axis-aligned 2D quadtree cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum QuadSide {
    /// Bottom edge `y = y0` (`x` from `x0` to `x1`).
    South = 0,
    /// Right edge `x = x1` (`y` from `y0` to `y1`).
    East = 1,
    /// Top edge `y = y1` (`x` from `x0` to `x1`).
    North = 2,
    /// Left edge `x = x0` (`y` from `y0` to `y1`).
    West = 3,
}

impl QuadSide {
    /// All four sides in counter-clockwise order `[South, East, North, West]`.
    pub const ALL: [Self; 4] = [Self::South, Self::East, Self::North, Self::West];

    /// Opposite side on a face-adjacent neighbor cell.
    #[inline]
    pub const fn opposite(self) -> Self {
        match self {
            Self::South => Self::North,
            Self::East => Self::West,
            Self::North => Self::South,
            Self::West => Self::East,
        }
    }

    /// Outward unit normal `[nx, ny]` for this side.
    #[inline]
    pub const fn outward_normal(self) -> [f64; 2] {
        match self {
            Self::South => [0.0, -1.0],
            Self::East => [1.0, 0.0],
            Self::North => [0.0, 1.0],
            Self::West => [-1.0, 0.0],
        }
    }
}

/// Face-adjacency relation across one side of an active cell in a 2:1 balanced [`AmrQuadMesh`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaceNeighbor {
    /// Exterior domain boundary (no neighboring cell).
    Boundary,
    /// Single conforming neighbor at the same refinement level.
    Conforming(usize),
    /// Single coarser neighbor at `level - 1`, where `half == 0` is the lower-coordinate half
    /// (`[-1, 0]`) and `half == 1` is the upper-coordinate half (`[0, 1]`) of the coarse face.
    Coarse {
        /// Cell ID of the coarser neighbor.
        neighbor: usize,
        /// Sub-segment index (`0` = lower half, `1` = upper half).
        half: u8,
    },
    /// Two finer children at `level + 1`, ordered `[lower_half, upper_half]` along the face axis.
    Fine([usize; 2]),
}

/// Face neighbors across all four sides `[South, East, North, West]` for every cell in an
/// [`AmrQuadMesh`].
#[derive(Clone, Debug)]
pub struct FaceAdjacency {
    neighbors: Vec<[FaceNeighbor; 4]>,
}

impl FaceAdjacency {
    /// Borrow the 4 side neighbors `[South, East, North, West]` of cell `cell_id`.
    #[inline]
    pub fn cell_neighbors(&self, cell_id: usize) -> &[FaceNeighbor; 4] {
        &self.neighbors[cell_id]
    }

    /// Neighbor relation on a specific `side` of `cell_id`.
    #[inline]
    pub fn side(&self, cell_id: usize, side: QuadSide) -> FaceNeighbor {
        self.neighbors[cell_id][side as usize]
    }
}

/// A single node (active leaf or refined parent) in an [`AmrQuadMesh`] quadtree forest.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AmrQuadCell {
    /// Unique stable cell identifier (index in `AmrQuadMesh::cells()`).
    pub id: usize,
    /// Parent cell ID (`None` for root forest cells).
    pub parent: Option<usize>,
    /// Child cell IDs `[SW, SE, NE, NW]` when refined, or `None` when active leaf.
    pub children: Option<[usize; 4]>,
    /// Quadtree refinement depth (`0` for root cells).
    pub level: u8,
    /// Local spectral polynomial order `p ∈ 1..=6` on this cell.
    pub order: usize,
    /// Axis-aligned bounding box `[x0, y0, x1, y1]`.
    pub bounds: [f64; 4],
    /// Material or subdomain region tag.
    pub region: RegionId,
    /// Whether this cell is currently an active leaf in the mesh.
    pub active: bool,
}

impl AmrQuadCell {
    /// Width along `x` (`x1 - x0`).
    #[inline]
    pub fn hx(&self) -> f64 {
        self.bounds[2] - self.bounds[0]
    }

    /// Height along `y` (`y1 - y0`).
    #[inline]
    pub fn hy(&self) -> f64 {
        self.bounds[3] - self.bounds[1]
    }

    /// Cell area `hx * hy`.
    #[inline]
    pub fn area(&self) -> f64 {
        self.hx() * self.hy()
    }

    /// Cell diameter `sqrt(hx² + hy²)`.
    #[inline]
    pub fn diameter(&self) -> f64 {
        let hx = self.hx();
        let hy = self.hy();
        thaum::Elementary::sqrt(hx * hx + hy * hy)
    }

    /// Cell centroid `[cx, cy]`.
    #[inline]
    pub fn center(&self) -> [f64; 2] {
        [
            f64::midpoint(self.bounds[0], self.bounds[2]),
            f64::midpoint(self.bounds[1], self.bounds[3]),
        ]
    }

    /// Four CCW corners `[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]`.
    #[inline]
    pub const fn corners(&self) -> [[f64; 2]; 4] {
        let [x0, y0, x1, y1] = self.bounds;
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }
}

/// Non-conforming 2D quadtree forest supporting 2:1 balanced isotropic $h$-refinement, 4-to-1
/// coarsening, and elementwise $p$-enrichment (`p ∈ 1..=6`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AmrQuadMesh {
    cells: Vec<AmrQuadCell>,
    origin: [f64; 2],
    domain_scale: f64,
}

impl AmrQuadMesh {
    /// Construct a uniform `nx × ny` quadtree forest covering `[0, 1]²` with initial polynomial
    /// order `initial_order ∈ 1..=6`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `nx == 0`, `ny == 0`, or `initial_order`
    /// is outside `1..=6`.
    pub fn unit_square(nx: usize, ny: usize, initial_order: usize) -> Result<Self, MeshError> {
        if nx == 0 || ny == 0 {
            return Err(MeshError::InvalidGridDimensions);
        }

        Self::rect_grid(
            0.0,
            0.0,
            1.0 / (nx as f64),
            1.0 / (ny as f64),
            nx,
            ny,
            initial_order,
        )
    }

    /// Construct a rectilinear `nx × ny` quadtree forest starting at `(x0, y0)` with root cell
    /// sizes `(dx, dy)` and initial polynomial order `initial_order ∈ 1..=6`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `nx == 0`, `ny == 0`, or `initial_order`
    /// is outside `1..=6`, [`MeshError::NonFiniteCoordinate`] if any coordinate is non-finite, or
    /// [`MeshError::NonPositiveSpacing`] if `dx <= 0` or `dy <= 0`.
    pub fn rect_grid(
        x0: f64,
        y0: f64,
        dx: f64,
        dy: f64,
        nx: usize,
        ny: usize,
        initial_order: usize,
    ) -> Result<Self, MeshError> {
        if nx == 0 || ny == 0 {
            return Err(MeshError::InvalidGridDimensions);
        }

        if !x0.is_finite() || !y0.is_finite() || !dx.is_finite() || !dy.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if dx <= 0.0 || dy <= 0.0 {
            return Err(MeshError::NonPositiveSpacing);
        }

        let mut boxes = Vec::with_capacity(nx * ny);

        for j in 0..ny {
            let ya = y0 + (j as f64) * dy;
            let yb = y0 + ((j + 1) as f64) * dy;

            for i in 0..nx {
                let xa = x0 + (i as f64) * dx;
                let xb = x0 + ((i + 1) as f64) * dx;
                boxes.push(([xa, ya], [xb, yb]));
            }
        }

        Self::from_root_quads(boxes, initial_order)
    }

    /// Construct the classic L-shaped domain `[-1, 1]² \ ((0, 1] × [-1, 0))` from 3 conforming
    /// unit-square root cells meeting at the re-entrant corner `(0, 0)` (interior angle `3π / 2`).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `initial_order` is outside `1..=6`.
    pub fn l_shaped_domain(initial_order: usize) -> Result<Self, MeshError> {
        let boxes = alloc::vec![
            ([-1.0, 0.0], [0.0, 1.0]),  // Quadrant II (top-left)
            ([0.0, 0.0], [1.0, 1.0]),   // Quadrant I (top-right)
            ([-1.0, -1.0], [0.0, 0.0]), // Quadrant III (bottom-left)
        ];

        Self::from_root_quads(boxes, initial_order)
    }

    /// Construct an `AmrQuadMesh` forest from arbitrary non-overlapping axis-aligned root boxes
    /// `([x0, y0], [x1, y1])`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::EmptyMesh`] if `boxes` is empty, [`MeshError::InvalidGridDimensions`]
    /// if `initial_order` is outside `1..=6`, [`MeshError::NonFiniteCoordinate`] if any bound is
    /// non-finite, or [`MeshError::DegenerateCell`] if any box has `x1 <= x0` or `y1 <= y0`.
    pub fn from_root_quads(
        boxes: Vec<([f64; 2], [f64; 2])>,
        initial_order: usize,
    ) -> Result<Self, MeshError> {
        if !(MIN_SPECTRAL_ORDER..=MAX_SPECTRAL_ORDER).contains(&initial_order) {
            return Err(MeshError::InvalidGridDimensions);
        }

        if boxes.is_empty() {
            return Err(MeshError::EmptyMesh);
        }

        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut cells = Vec::with_capacity(boxes.len());

        for (id, ([x0, y0], [x1, y1])) in boxes.into_iter().enumerate() {
            if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            if x1 <= x0 || y1 <= y0 {
                return Err(MeshError::DegenerateCell { cell_index: id });
            }

            min_x = Float::min(min_x, x0);
            min_y = Float::min(min_y, y0);
            max_x = Float::max(max_x, x1);
            max_y = Float::max(max_y, y1);

            cells.push(AmrQuadCell {
                id,
                parent: None,
                children: None,
                level: 0,
                order: initial_order,
                bounds: [x0, y0, x1, y1],
                region: RegionId(0),
                active: true,
            });
        }

        let domain_scale = Float::max(max_x - min_x, max_y - min_y);

        Ok(Self {
            cells,
            origin: [min_x, min_y],
            domain_scale,
        })
    }

    /// Borrow all cells (active leaves and inactive ancestors) in the quadtree forest.
    #[inline]
    pub fn cells(&self) -> &[AmrQuadCell] {
        &self.cells
    }

    /// Borrow a specific cell by ID.
    #[inline]
    pub fn cell(&self, id: usize) -> Option<&AmrQuadCell> {
        self.cells.get(id)
    }

    /// Sorted IDs of all active leaf cells.
    pub fn active_cell_ids(&self) -> Vec<usize> {
        self.cells
            .iter()
            .filter_map(|c| c.active.then_some(c.id))
            .collect()
    }

    /// Number of currently active leaf cells.
    pub fn active_cell_count(&self) -> usize {
        self.cells.iter().filter(|c| c.active).count()
    }

    /// Minimum and maximum refinement level `(min_level, max_level)` among active leaves.
    pub fn level_range(&self) -> (u8, u8) {
        let mut lo = u8::MAX;
        let mut hi = 0_u8;

        for c in &self.cells {
            if c.active {
                lo = lo.min(c.level);
                hi = hi.max(c.level);
            }
        }

        if lo == u8::MAX { (0, 0) } else { (lo, hi) }
    }

    /// Minimum and maximum polynomial order `(min_order, max_order)` among active leaves.
    pub fn order_range(&self) -> (usize, usize) {
        let mut lo = usize::MAX;
        let mut hi = 0_usize;

        for c in &self.cells {
            if c.active {
                lo = lo.min(c.order);
                hi = hi.max(c.order);
            }
        }

        if lo == usize::MAX { (0, 0) } else { (lo, hi) }
    }

    /// Characteristic domain length scale used for coordinate quantization.
    #[inline]
    pub const fn domain_scale(&self) -> f64 {
        self.domain_scale
    }

    /// Quantize a physical coordinate into a canonical integer grid key for exact vertex/edge
    /// matching across sibling and neighboring quadtree leaves.
    #[inline]
    pub(crate) fn quantize_coord(&self, x: f64, y: f64) -> (i64, i64) {
        const SCALE: f64 = 1.0e11;
        let inv = SCALE / self.domain_scale;
        let qx = round_to_i64((x - self.origin[0]) * inv);
        let qy = round_to_i64((y - self.origin[1]) * inv);

        (qx, qy)
    }

    /// Quantize a single coordinate along `axis` (`0 = x`, `1 = y`).
    #[inline]
    pub(crate) fn quantize_axis(&self, val: f64, axis: usize) -> i64 {
        const SCALE: f64 = 1.0e11;
        let inv = SCALE / self.domain_scale;
        round_to_i64((val - self.origin[axis]) * inv)
    }

    /// Refine all specified active leaf cells (1-to-4 isotropic split), automatically restoring
    /// strict 2:1 level balance across all face-adjacent neighbors.
    ///
    /// Returns the total number of cells refined (including any extra ripple cells split to
    /// maintain 2:1 balance).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidCellIndex`] if any ID in `cell_ids` is out of range.
    pub fn refine_cells(&mut self, cell_ids: &[usize]) -> Result<usize, MeshError> {
        for &id in cell_ids {
            if id >= self.cells.len() {
                return Err(MeshError::InvalidCellIndex {
                    index: id,
                    cell_count: self.cells.len(),
                });
            }
        }

        let mut refined = 0_usize;

        for &id in cell_ids {
            if self.cells[id].active {
                self.split_leaf_unchecked(id);
                refined += 1;
            }
        }

        refined += self.enforce_2_to_1_balance();
        Ok(refined)
    }

    /// Uniformly refine every active leaf cell once (1-to-4 isotropic split).
    pub fn refine_uniform(&mut self) -> usize {
        let active = self.active_cell_ids();
        let count = active.len();

        for id in active {
            self.split_leaf_unchecked(id);
        }

        count
    }

    /// Increment polynomial order `p -> min(p + 1, max_order)` on every specified active leaf.
    ///
    /// Returns the number of cells whose order actually increased.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `max_order` is outside `1..=6`, or
    /// [`MeshError::InvalidCellIndex`] if any ID in `cell_ids` is out of range.
    pub fn enrich_order(
        &mut self,
        cell_ids: &[usize],
        max_order: usize,
    ) -> Result<usize, MeshError> {
        if !(MIN_SPECTRAL_ORDER..=MAX_SPECTRAL_ORDER).contains(&max_order) {
            return Err(MeshError::InvalidGridDimensions);
        }

        for &id in cell_ids {
            if id >= self.cells.len() {
                return Err(MeshError::InvalidCellIndex {
                    index: id,
                    cell_count: self.cells.len(),
                });
            }
        }

        let mut enriched = 0_usize;

        for &id in cell_ids {
            let cell = &mut self.cells[id];

            if cell.active && cell.order < max_order {
                cell.order += 1;
                enriched += 1;
            }
        }

        Ok(enriched)
    }

    /// Coarsen sibling quartets `[SW, SE, NE, NW]` back into their parent cell whenever all 4
    /// siblings are active leaves present in `cell_ids` AND coarsening preserves strict 2:1
    /// balance across all face neighbors.
    ///
    /// Returns the number of parent cells restored (each replacing 4 children).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidCellIndex`] if any ID in `cell_ids` is out of range.
    pub fn coarsen_cells(&mut self, cell_ids: &[usize]) -> Result<usize, MeshError> {
        let n_cells = self.cells.len();

        for &id in cell_ids {
            if id >= n_cells {
                return Err(MeshError::InvalidCellIndex {
                    index: id,
                    cell_count: n_cells,
                });
            }
        }

        let mut marked = vec![false; n_cells];

        for &id in cell_ids {
            if self.cells[id].active {
                marked[id] = true;
            }
        }

        let adj = self.face_adjacency();

        // Collect unique candidate parents sorted deepest-first so coarsening never cascades
        // into an unbalanced state.
        let mut candidate_parents = Vec::new();

        for &id in cell_ids {
            if let Some(pid) = self.cells[id].parent {
                candidate_parents.push(pid);
            }
        }

        candidate_parents.sort_unstable();
        candidate_parents.dedup();
        candidate_parents.sort_unstable_by(|&a, &b| self.cells[b].level.cmp(&self.cells[a].level));

        let mut coarsened = 0_usize;

        for pid in candidate_parents {
            let Some(children) = self.cells[pid].children else {
                continue;
            };

            // Require all 4 children to be active leaves and marked for coarsening.
            if !children.iter().all(|&c| self.cells[c].active && marked[c]) {
                continue;
            }

            // Preserve 2:1 balance: no child may border a finer neighbor (`FaceNeighbor::Fine`).
            let safe_2_to_1 = children.iter().all(|&c| {
                adj.cell_neighbors(c)
                    .iter()
                    .all(|nb| !matches!(nb, FaceNeighbor::Fine(_)))
            });

            if !safe_2_to_1 {
                continue;
            }

            let mut max_child_order = MIN_SPECTRAL_ORDER;

            for &c in &children {
                max_child_order = max_child_order.max(self.cells[c].order);
                self.cells[c].active = false;
            }

            let parent = &mut self.cells[pid];
            parent.active = true;
            parent.children = None;
            parent.order = max_child_order;
            coarsened += 1;
        }

        // Enforce 2:1 balance defensively if adjacent sibling quartets coarsened simultaneously.
        if coarsened > 0 {
            let _ = self.enforce_2_to_1_balance();
        }

        Ok(coarsened)
    }

    /// Enforce strict 2:1 face-neighbor level balance (`|level(K) - level(K')| <= 1`) across all
    /// active leaves, returning the number of additional cells refined.
    pub fn enforce_2_to_1_balance(&mut self) -> usize {
        let mut total_refined = 0_usize;

        loop {
            let violations = self.find_unbalanced_coarse_cells();

            if violations.is_empty() {
                break;
            }

            for id in violations {
                if self.cells[id].active {
                    self.split_leaf_unchecked(id);
                    total_refined += 1;
                }
            }
        }

        total_refined
    }

    /// Check whether every pair of face-adjacent active leaves satisfies `|level(K) - level(K')|
    /// <= 1`.
    pub fn is_2_to_1_balanced(&self) -> bool {
        self.find_unbalanced_coarse_cells().is_empty()
    }

    /// Compute exact [`FaceAdjacency`] across all active leaf cells in `O(N log N)` time.
    pub fn face_adjacency(&self) -> FaceAdjacency {
        let mut neighbors = vec![[FaceNeighbor::Boundary; 4]; self.cells.len()];
        let tol = 1e-9 * self.domain_scale;

        // Horizontal lines (constant y): South vs North faces.
        let mut horiz: BTreeMap<i64, Vec<(usize, QuadSide, f64, f64)>> = BTreeMap::new();
        // Vertical lines (constant x): West vs East faces.
        let mut vert: BTreeMap<i64, Vec<(usize, QuadSide, f64, f64)>> = BTreeMap::new();

        for c in &self.cells {
            if !c.active {
                continue;
            }

            let [x0, y0, x1, y1] = c.bounds;

            horiz.entry(self.quantize_axis(y0, 1)).or_default().push((
                c.id,
                QuadSide::South,
                x0,
                x1,
            ));
            horiz.entry(self.quantize_axis(y1, 1)).or_default().push((
                c.id,
                QuadSide::North,
                x0,
                x1,
            ));

            vert.entry(self.quantize_axis(x0, 0))
                .or_default()
                .push((c.id, QuadSide::West, y0, y1));
            vert.entry(self.quantize_axis(x1, 0))
                .or_default()
                .push((c.id, QuadSide::East, y0, y1));
        }

        for line in horiz.values() {
            match_line_segments(line, QuadSide::North, QuadSide::South, tol, &mut neighbors);
        }

        for line in vert.values() {
            match_line_segments(line, QuadSide::East, QuadSide::West, tol, &mut neighbors);
        }

        FaceAdjacency { neighbors }
    }

    fn split_leaf_unchecked(&mut self, id: usize) {
        let parent = self.cells[id];
        let [x0, y0, x1, y1] = parent.bounds;
        let xm = f64::midpoint(x0, x1);
        let ym = f64::midpoint(y0, y1);
        let child_level = parent.level.saturating_add(1);
        let base_id = self.cells.len();

        let child_bounds = [
            [x0, y0, xm, ym], // SW
            [xm, y0, x1, ym], // SE
            [xm, ym, x1, y1], // NE
            [x0, ym, xm, y1], // NW
        ];

        for (offset, bounds) in child_bounds.into_iter().enumerate() {
            self.cells.push(AmrQuadCell {
                id: base_id + offset,
                parent: Some(id),
                children: None,
                level: child_level,
                order: parent.order,
                bounds,
                region: parent.region,
                active: true,
            });
        }

        let p_mut = &mut self.cells[id];
        p_mut.active = false;
        p_mut.children = Some([base_id, base_id + 1, base_id + 2, base_id + 3]);
    }

    fn find_unbalanced_coarse_cells(&self) -> Vec<usize> {
        let tol = 1e-9 * self.domain_scale;
        let mut horiz: BTreeMap<i64, Vec<(usize, QuadSide, f64, f64)>> = BTreeMap::new();
        let mut vert: BTreeMap<i64, Vec<(usize, QuadSide, f64, f64)>> = BTreeMap::new();

        for c in &self.cells {
            if !c.active {
                continue;
            }

            let [x0, y0, x1, y1] = c.bounds;
            horiz.entry(self.quantize_axis(y0, 1)).or_default().push((
                c.id,
                QuadSide::South,
                x0,
                x1,
            ));
            horiz.entry(self.quantize_axis(y1, 1)).or_default().push((
                c.id,
                QuadSide::North,
                x0,
                x1,
            ));
            vert.entry(self.quantize_axis(x0, 0))
                .or_default()
                .push((c.id, QuadSide::West, y0, y1));
            vert.entry(self.quantize_axis(x1, 0))
                .or_default()
                .push((c.id, QuadSide::East, y0, y1));
        }

        let mut to_refine = Vec::new();

        for line in horiz.values() {
            collect_unbalanced_on_line(
                line,
                QuadSide::North,
                QuadSide::South,
                tol,
                &self.cells,
                &mut to_refine,
            );
        }

        for line in vert.values() {
            collect_unbalanced_on_line(
                line,
                QuadSide::East,
                QuadSide::West,
                tol,
                &self.cells,
                &mut to_refine,
            );
        }

        to_refine.sort_unstable();
        to_refine.dedup();
        to_refine
    }
}

fn match_line_segments(
    entries: &[(usize, QuadSide, f64, f64)],
    side_pos: QuadSide,
    side_neg: QuadSide,
    tol: f64,
    neighbors: &mut [[FaceNeighbor; 4]],
) {
    let mut pos_segs: Vec<(usize, f64, f64)> = Vec::new();
    let mut neg_segs: Vec<(usize, f64, f64)> = Vec::new();

    for &(id, side, a, b) in entries {
        if side == side_pos {
            pos_segs.push((id, a, b));
        } else if side == side_neg {
            neg_segs.push((id, a, b));
        }
    }

    if pos_segs.is_empty() || neg_segs.is_empty() {
        return;
    }

    pos_segs.sort_unstable_by(|x, y| x.1.total_cmp(&y.1));
    neg_segs.sort_unstable_by(|x, y| x.1.total_cmp(&y.1));

    let mut i = 0_usize;
    let mut j = 0_usize;

    while i < pos_segs.len() && j < neg_segs.len() {
        let (id_p, ap, bp) = pos_segs[i];
        let (id_n, an, bn) = neg_segs[j];

        if bp <= an + tol {
            i += 1;
            continue;
        }

        if bn <= ap + tol {
            j += 1;
            continue;
        }

        let len_p = bp - ap;
        let len_n = bn - an;

        if Magnitude::abs(len_p - len_n) <= tol {
            neighbors[id_p][side_pos as usize] = FaceNeighbor::Conforming(id_n);
            neighbors[id_n][side_neg as usize] = FaceNeighbor::Conforming(id_p);
            i += 1;
            j += 1;
        } else if len_p > len_n {
            // `id_p` is coarse; look for its two fine children on `neg_segs[j..]`
            let mut fine_children = Vec::with_capacity(2);
            let mut k = j;

            while k < neg_segs.len() && neg_segs[k].1 < bp - tol {
                let (cid, ca, cb) = neg_segs[k];
                let mid = f64::midpoint(ap, bp);
                let half = u8::from(f64::midpoint(ca, cb) > mid);

                neighbors[cid][side_neg as usize] = FaceNeighbor::Coarse {
                    neighbor: id_p,
                    half,
                };
                fine_children.push(cid);
                k += 1;
            }

            if fine_children.len() == 2 {
                neighbors[id_p][side_pos as usize] =
                    FaceNeighbor::Fine([fine_children[0], fine_children[1]]);
            }

            i += 1;
            j = k;
        } else {
            // `id_n` is coarse; look for its two fine children on `pos_segs[i..]`
            let mut fine_children = Vec::with_capacity(2);
            let mut k = i;

            while k < pos_segs.len() && pos_segs[k].1 < bn - tol {
                let (cid, ca, cb) = pos_segs[k];
                let mid = f64::midpoint(an, bn);
                let half = u8::from(f64::midpoint(ca, cb) > mid);

                neighbors[cid][side_pos as usize] = FaceNeighbor::Coarse {
                    neighbor: id_n,
                    half,
                };
                fine_children.push(cid);
                k += 1;
            }

            if fine_children.len() == 2 {
                neighbors[id_n][side_neg as usize] =
                    FaceNeighbor::Fine([fine_children[0], fine_children[1]]);
            }

            j += 1;
            i = k;
        }
    }
}

fn collect_unbalanced_on_line(
    entries: &[(usize, QuadSide, f64, f64)],
    side_pos: QuadSide,
    side_neg: QuadSide,
    tol: f64,
    cells: &[AmrQuadCell],
    to_refine: &mut Vec<usize>,
) {
    let mut pos_segs: Vec<(usize, f64, f64)> = Vec::new();
    let mut neg_segs: Vec<(usize, f64, f64)> = Vec::new();

    for &(id, side, a, b) in entries {
        if side == side_pos {
            pos_segs.push((id, a, b));
        } else if side == side_neg {
            neg_segs.push((id, a, b));
        }
    }

    if pos_segs.is_empty() || neg_segs.is_empty() {
        return;
    }

    pos_segs.sort_unstable_by(|x, y| x.1.total_cmp(&y.1));
    neg_segs.sort_unstable_by(|x, y| x.1.total_cmp(&y.1));

    let mut i = 0_usize;
    let mut j = 0_usize;

    while i < pos_segs.len() && j < neg_segs.len() {
        let (id_p, ap, bp) = pos_segs[i];
        let (id_n, an, bn) = neg_segs[j];

        if bp <= an + tol {
            i += 1;
            continue;
        }

        if bn <= ap + tol {
            j += 1;
            continue;
        }

        let lvl_p = cells[id_p].level;
        let lvl_n = cells[id_n].level;

        if lvl_n > lvl_p + 1 {
            to_refine.push(id_p);
        } else if lvl_p > lvl_n + 1 {
            to_refine.push(id_n);
        }

        if bp <= bn + tol {
            i += 1;
        } else {
            j += 1;
        }
    }
}

#[inline]
fn round_to_i64(val: f64) -> i64 {
    if val >= 0.0 {
        (val + 0.5) as i64
    } else {
        (val - 0.5) as i64
    }
}
