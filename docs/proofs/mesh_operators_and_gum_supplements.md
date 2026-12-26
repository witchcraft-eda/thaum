# Discrete Exterior Calculus, Full $\mathrm{SE}(3)$ Kinematics, Reverse-Mode AD, Certified Taylor Models, and GUM Supplement 1/2 Monte Carlo Soundness

This note formalizes the mathematical theorems, algebraic invariants, and statistical guarantees implemented across `thaum-mesh`, `thaum-geometry`, `thaum-autodiff`, `thaum-interval`, and `thaum-uncertainty`:

1. **Discrete Exterior Calculus, $P_1$ FEM, and Staggered Yee Operators (`thaum-mesh`)**: $P_1$ barycentric partition-of-unity and affine-field exactness (`grad_tetrahedral`, `grad_triangular`, `div_tetrahedral`, `curl_tetrahedral`), exact discrete de Rham cochain complexes ($d_1 d_0 = 0$, $d_2 d_1 = 0$) on `SimplicialComplex` and 3D staggered Yee grids (`StructuredGrid3D`), and compile-time dimensional and coordinate-frame soundness.
2. **Full $\mathrm{SE}(3)$ Kinematics, Spatial Power Invariance, Dual Quaternions, and `FrameTree` (`thaum-geometry`)**: exact closed-form $\exp : \mathfrak{se}(3) \to \mathrm{SE}(3)$ and $\log : \mathrm{SE}(3) \to \mathfrak{se}(3)$ with small-angle Taylor continuations and 4th-order BCH expansions (`so3_bch`, `se3_bch`), adjoint/coadjoint spatial power invariance (`SpatialForce::power`), unit dual-quaternion rigid-motion homomorphism and ScLERP geodesic equivalence (`DualQuaternion`), Kim–Kim–Shin cumulative cubic B-spline $C^2$ continuity (`So3CubicSpline`, `Se3CubicSpline`), and `FrameTree` acyclicity and $O(\text{depth})$ LCA path exactness.
3. **Typed Reverse-Mode AD Adjoint Invariance (`thaum-autodiff`)**: Wengert DAG backward-accumulation induction theorem proving equivalence of `TypedReverseTape` / `ReverseWorkspace` adjoints to forward-mode directional derivatives, dimensional homogeneity of adjoints, and zero-warm-allocation reuse invariants.
4. **Certified Univariate and Multivariate Taylor Model Containment (`thaum-interval`)**: inclusion theorems for `TypedTaylorModel<X, Y, N>` and 2nd-order `MultiTaylorModel<Y, V>`, coefficient midpoint/residual splitting, monomial-grouped truncation bounds, exact 1D diagonal quadratic extremum bounding, Lagrange remainder containment for `recip`, `sqrt`, `exp`, `ln`, `sin`, `cos`, and exact dependency cancellation ($x - x = [0, 0]$).
5. **JCGM 101:2008 & JCGM 102:2011 GUM Supplement 1/2 Monte Carlo Soundness (`thaum-uncertainty`)**: deterministic inverse-CDF pushforward and PSD Cholesky factorization (`McInputSet`), bit-exact parallel-vs-sequential invariance under `cauldrun::WorkScheduler`, optimality of the $O(M)$ sliding-window shortest coverage interval (JCGM 101 §7.7.4), adaptive tolerance stopping rule (JCGM 101 §7.9), and exact empirical simultaneous coverage guarantees for Mahalanobis ellipsoidal (JCGM 102 §7.7.2) and $L_\infty$ hyper-rectangular (JCGM 102 §7.7.3) regions.

All symbol names, formulas, thresholds, and file paths match the codebase verbatim.

---

## 1. Discrete Exterior Calculus, $P_1$ FEM, and Staggered Yee Operators

**Implementation:** `crates/thaum-mesh/src/mesh.rs`, `crates/thaum-mesh/src/operators.rs`, `crates/thaum-mesh/src/lib.rs`.

Every `Mesh<F>` and `StructuredGrid3D<F>` validates at construction that all vertices have finite canonical-SI coordinates in frame `F` and that every cell is strictly non-degenerate with respect to the scale-invariant relative threshold `DEGENERACY_REL_TOL = 1e-15` (`mesh.rs`). Uniform 3D hexahedra materialize into conforming tetrahedral meshes (`StructuredGrid3D::into_tetrahedral_mesh`) via `hex_kuhn_tets`, the Kuhn / Freudenthal 6-tetrahedron decomposition whose opposite cube faces share identical face diagonals so adjacent cubes match conformally across every interior triangular face.

### 1.1 $P_1$ Barycentric Gradient Partition-of-Unity and Affine Field Exactness

Consider a non-degenerate tetrahedron $K = [p_0, p_1, p_2, p_3] \subset \mathbb{R}^3$ with edge vectors $e_a := p_a - p_0$ ($a \in \{1, 2, 3\}$) and signed sixfold volume $\det_6 := e_1 \cdot (e_2 \times e_3) = 6 V_K^{\text{signed}}$ satisfying $|\det_6| > \texttt{DEGENERACY\_REL\_TOL} \cdot \|e_1\| \|e_2\| \|e_3\|$. In `crates/thaum-mesh/src/operators.rs`, `tet_barycentric_gradients` computes

$$\nabla \lambda_1 := \frac{e_2 \times e_3}{\det_6}, \qquad \nabla \lambda_2 := \frac{e_3 \times e_1}{\det_6}, \qquad \nabla \lambda_3 := \frac{e_1 \times e_2}{\det_6},$$

and leaves $\nabla \lambda_0 := -(\nabla \lambda_1 + \nabla \lambda_2 + \nabla \lambda_3)$ implicit.

**Theorem 1.1 ($P_1$ Barycentric Partition of Unity and Affine Exactness).** *On every non-degenerate tetrahedron $K = [p_0, p_1, p_2, p_3]$ and every non-degenerate 3D surface triangle $T = [p_0, p_1, p_2]$:*
1. *(Kronecker duality & partition of unity)* *The vectors $\{\nabla \lambda_1, \nabla \lambda_2, \nabla \lambda_3\}$ form the exact dual basis of $\{e_1, e_2, e_3\}$ in $\mathbb{R}^3$, $\nabla \lambda_a \cdot e_b = \delta_{ab}$ for $a, b \in \{1, 2, 3\}$, and satisfy $\sum_{a=0}^3 \nabla \lambda_a = \mathbf{0}$ independently of cell orientation sign.*
2. *(Tetrahedral affine exactness)* *For any affine scalar field $u(x) = c + g \cdot x$ and any affine vector field $\mathbf{F}(x) = \mathbf{c} + A x$ ($g \in \mathbb{R}^3$, $A \in \mathbb{R}^{3 \times 3}$), the element operators in `operators.rs` recover the exact continuous derivatives on every tetrahedron $K$:*
   - *`grad_tetrahedral`: $\sum_{a=1}^3 (u_a - u_0)\,\nabla \lambda_a = g = \nabla u$,*
   - *`div_tetrahedral`: $\sum_{a=1}^3 (\mathbf{F}_a - \mathbf{F}_0) \cdot \nabla \lambda_a = \operatorname{tr}(A) = \nabla \cdot \mathbf{F}$,*
   - *`curl_tetrahedral`: $\sum_{a=1}^3 \nabla \lambda_a \times (\mathbf{F}_a - \mathbf{F}_0) = \nabla \times \mathbf{F}$.*
3. *(Triangular surface gradient exactness)* *In `tri_barycentric_gradients` and `grad_triangular`, with $e_1 = p_1 - p_0$, $e_2 = p_2 - p_0$, $n = e_1 \times e_2$, $2 A_T = \|n\| > \texttt{DEGENERACY\_REL\_TOL} \cdot \|e_1\|\|e_2\|$, and $\hat{n} = n / (2 A_T)$, the in-plane gradients*
   $$\nabla_T \lambda_1 := \frac{e_2 \times \hat{n}}{2 A_T}, \qquad \nabla_T \lambda_2 := \frac{\hat{n} \times e_1}{2 A_T}, \qquad \nabla_T \lambda_0 := -(\nabla_T \lambda_1 + \nabla_T \lambda_2)$$
   *satisfy $\nabla_T \lambda_a \cdot \hat{n} = 0$, $\sum_{a=0}^2 \nabla_T \lambda_a = \mathbf{0}$, $\nabla_T \lambda_a \cdot e_b = \delta_{ab}$ ($a, b \in \{1, 2\}$), and recover the exact tangential surface gradient $(I_3 - \hat{n}\hat{n}^T)\,g$ for any affine field $u(x) = c + g \cdot x$ (with identically zero $z$-component for XY-plane triangles).*

*Proof.*
**Part 1:** By cyclic invariance and alternating orthogonality of the scalar triple product in $\mathbb{R}^3$:

$$e_1 \cdot (e_2 \times e_3) = e_2 \cdot (e_3 \times e_1) = e_3 \cdot (e_1 \times e_2) = \det_6,$$

while $e_b \cdot (e_c \times e_d) = 0$ whenever $b \in \{c, d\}$. Dividing by $\det_6 \neq 0$ gives $\nabla \lambda_a \cdot e_b = \delta_{ab}$ for all $a, b \in \{1, 2, 3\}$. Defining affine barycentric functions $\lambda_a(x) := \nabla \lambda_a \cdot (x - p_0)$ for $a \in \{1, 2, 3\}$ and $\lambda_0(x) := 1 - \lambda_1(x) - \lambda_2(x) - \lambda_3(x)$ gives $\lambda_a(p_b) = \delta_{ab}$ for all $a, b \in \{0, 1, 2, 3\}$ and $\sum_{a=0}^3 \lambda_a(x) \equiv 1$, whose gradient is $\sum_{a=0}^3 \nabla \lambda_a = \mathbf{0}$. Reversing orientation (e.g., swapping $p_2 \leftrightarrow p_3$) negates both the numerator cross products and $\det_6$, leaving $\nabla \lambda_a$ invariant.

**Part 2:** Because $\sum_{a=0}^3 \nabla \lambda_a = \mathbf{0}$, the $P_1$ interpolant $u_h(x) = \sum_{a=0}^3 u_a \lambda_a(x)$ has constant element gradient

$$\nabla u_h|_K = \sum_{a=0}^3 u_a \nabla \lambda_a = \sum_{a=1}^3 (u_a - u_0)\,\nabla \lambda_a,$$

eliminating constant-offset cancellation in `grad_tetrahedral`. Because $\{e_1, e_2, e_3\}$ and $\{\nabla \lambda_1, \nabla \lambda_2, \nabla \lambda_3\}$ are dual bases of $\mathbb{R}^3$, the completeness identity $\sum_{a=1}^3 (\nabla \lambda_a)_j (e_a)_\ell = \delta_{j\ell}$ holds in Cartesian coordinates. Hence:
- For $u(x) = c + g \cdot x$, $u_a - u_0 = g \cdot e_a$, so $(\nabla u_h|_K)_j = \sum_{a=1}^3 \sum_{\ell=1}^3 g_\ell (e_a)_\ell (\nabla \lambda_a)_j = \sum_{\ell=1}^3 g_\ell \delta_{j\ell} = g_j$.
- For $\mathbf{F}(x) = \mathbf{c} + A x$, $\mathbf{F}_a - \mathbf{F}_0 = A e_a$, so `div_tetrahedral` evaluates
  $$\sum_{a=1}^3 (A e_a) \cdot \nabla \lambda_a = \sum_{a=1}^3 \sum_{j,\ell=1}^3 A_{j\ell} (e_a)_\ell (\nabla \lambda_a)_j = \sum_{j=1}^3 A_{jj} = \operatorname{tr}(A) = \nabla \cdot \mathbf{F}.$$
- Similarly, in Levi-Civita index notation ($\varepsilon_{ijk}$), `curl_tetrahedral` evaluates
  $$\left(\sum_{a=1}^3 \nabla \lambda_a \times (A e_a)\right)_i = \sum_{j,k,\ell=1}^3 \varepsilon_{ijk} A_{k\ell} \sum_{a=1}^3 (\nabla \lambda_a)_j (e_a)_\ell = \sum_{j,k=1}^3 \varepsilon_{ijk} A_{kj} = (\nabla \times \mathbf{F})_i.$$

**Part 3:** For triangle $T$, both $e_2 \times \hat{n}$ and $\hat{n} \times e_1$ are perpendicular to $\hat{n}$, so $\nabla_T \lambda_a \cdot \hat{n} = 0$ and $\nabla_T \lambda_a \in \operatorname{span}\{e_1, e_2\}$. Checking inner products with $e_1, e_2$:

$$\nabla_T \lambda_1 \cdot e_1 = \frac{(e_2 \times \hat{n}) \cdot e_1}{2 A_T} = \frac{\hat{n} \cdot (e_1 \times e_2)}{2 A_T} = \frac{\hat{n} \cdot (2 A_T \hat{n})}{2 A_T} = 1, \qquad \nabla_T \lambda_1 \cdot e_2 = 0,$$

$$\nabla_T \lambda_2 \cdot e_2 = \frac{(\hat{n} \times e_1) \cdot e_2}{2 A_T} = \frac{\hat{n} \cdot (e_1 \times e_2)}{2 A_T} = 1, \qquad \nabla_T \lambda_2 \cdot e_1 = 0.$$

Therefore $\{\nabla_T \lambda_1, \nabla_T \lambda_2\}$ is the dual basis to $\{e_1, e_2\}$ inside the tangent plane $\hat{n}^\perp$, giving the tangential completeness identity $\sum_{a=1}^2 (\nabla_T \lambda_a) e_a^T = I_3 - \hat{n}\hat{n}^T$. For $u(x) = c + g \cdot x$, `grad_triangular` computes $(u_1 - u_0)\nabla_T \lambda_1 + (u_2 - u_0)\nabla_T \lambda_2 = (I_3 - \hat{n}\hat{n}^T)\,g$. $\blacksquare$

### 1.2 Exact Discrete de Rham Cochain Complex on `SimplicialComplex`

`SimplicialComplex::from_tetrahedral_mesh` (`crates/thaum-mesh/src/operators.rs`) extracts canonically oriented simplices from any conforming tetrahedral `Mesh<F>`:
- **0-simplices (vertices):** indexed $0, \dots, |V| - 1$.
- **1-simplices (unique edges):** sorted pairs $e = [u, v]$ ($u < v$) with length $L_e > 0$ and coboundary row `d0[e] = [(u, -1), (v, +1)]`.
- **2-simplices (unique faces):** sorted triples $f = [a, b, c]$ ($a < b < c$) with area $A_f > 0$, boundary edges $[e_{bc}, e_{ac}, e_{ab}]$, and coboundary row `d1[f] = [(e_bc, +1), (e_ac, -1), (e_ab, +1)]`.
- **3-simplices (tetrahedra):** sorted vertex sets $[a, b, c, d]$ ($a < b < c < d$) with volume $V_K = |V_K^{\text{signed}}| > 0$, orientation sign $s_K = \operatorname{sgn}(V_K^{\text{signed}}) \in \{+1, -1\}$, boundary faces $[f_{bcd}, f_{acd}, f_{abd}, f_{abc}]$, and coboundary row `d2[K] = [(f_bcd, s_K), (f_acd, -s_K), (f_abd, s_K), (f_abc, -s_K)]`.

**Theorem 1.2 (Exact Discrete de Rham Complex on `SimplicialComplex`).** *On any valid `SimplicialComplex<F>`, the topological coboundary operators `d0_cochain`, `d1_cochain`, `d2_cochain` and the metric-normalized density operators `grad_edges`, `curl_faces`, `div_cells` form exact cochain complexes:*

$$C^0 \xrightarrow{\; d_0 \;} C^1 \xrightarrow{\; d_1 \;} C^2 \xrightarrow{\; d_2 \;} C^3, \qquad d_1 d_0 = 0, \qquad d_2 d_1 = 0,$$

$$\operatorname{curl\_faces} \circ \operatorname{grad\_edges} = 0, \qquad \operatorname{div\_cells} \circ \operatorname{curl\_faces} = 0.$$

*Proof.*
**1. Proof of $d_1 d_0 = 0$:** Fix any face $f = [a, b, c]$ ($a < b < c$) and any 0-cochain $\phi \in \mathbb{R}^{|V|}$. Expanding `d1_cochain(&d0_cochain(&phi)?)`:

$$(d_1 d_0 \phi)_f = (+1)(\phi_c - \phi_b) + (-1)(\phi_c - \phi_a) + (+1)(\phi_b - \phi_a) = (\phi_c - \phi_c) + (\phi_b - \phi_b) + (\phi_a - \phi_a) = 0.$$

**2. Proof of $d_2 d_1 = 0$:** Fix any tetrahedron $K$ with sorted vertices $[a, b, c, d]$ ($a < b < c < d$), sign $s_K \in \{+1, -1\}$, and any 1-cochain $\alpha \in \mathbb{R}^{|E|}$. Expanding `d2_cochain(&d1_cochain(&alpha)?)` over its four boundary faces:

$$\begin{aligned}
(d_2 d_1 \alpha)_K
&= s_K\bigl(\alpha_{cd} - \alpha_{bd} + \alpha_{bc}\bigr)
 - s_K\bigl(\alpha_{cd} - \alpha_{ad} + \alpha_{ac}\bigr) \\
&\quad + s_K\bigl(\alpha_{bd} - \alpha_{ad} + \alpha_{ab}\bigr)
 - s_K\bigl(\alpha_{bc} - \alpha_{ac} + \alpha_{ab}\bigr) \\
&= s_K\bigl[(1-1)\alpha_{cd} + (-1+1)\alpha_{bd} + (1-1)\alpha_{bc} + (1-1)\alpha_{ad} + (-1+1)\alpha_{ac} + (1-1)\alpha_{ab}\bigr] = 0.
\end{aligned}$$

Every edge appears in exactly two faces of $\partial K$ with opposite induced orientation signs, so $(d_2 d_1 \alpha)_K = 0$ identically.

**3. Exactness of metric-normalized density operators:** Let $L = \operatorname{diag}(L_e)$, $A = \operatorname{diag}(A_f)$, and $V = \operatorname{diag}(V_K)$ be the strictly positive diagonal measure matrices (`edge_lengths`, `face_areas`, `cell_volumes`). By direct inspection of `grad_edges`, `curl_faces`, and `div_cells` in `crates/thaum-mesh/src/operators.rs`:

$$\operatorname{grad\_edges} = L^{-1} d_0, \qquad \operatorname{curl\_faces} = A^{-1} d_1 L, \qquad \operatorname{div\_cells} = V^{-1} d_2 A.$$

(Similarly `integrate_edges` $= L$ and `integrate_faces` $= A$.) Composing consecutive operators cancels the interior diagonal metric matrices identically:

$$\operatorname{curl\_faces} \circ \operatorname{grad\_edges} = (A^{-1} d_1 L)(L^{-1} d_0) = A^{-1}(d_1 d_0) = 0,$$

$$\operatorname{div\_cells} \circ \operatorname{curl\_faces} = (V^{-1} d_2 A)(A^{-1} d_1 L) = V^{-1}(d_2 d_1) L = 0.$$

Hence both continuous vector-calculus annihilations $\nabla \times (\nabla \phi) = 0$ and $\nabla \cdot (\nabla \times \mathbf{H}) = 0$ hold algebraically (up to IEEE-754 floating-point roundoff) on arbitrary conforming tetrahedral meshes. $\blacksquare$

### 1.3 Exact Discrete de Rham Complex on 3D Staggered Yee Grids

On `StructuredGrid3D<F>` with `(nx, ny, nz)` cells and strictly positive spacings $(\Delta x, \Delta y, \Delta z)$ (`mesh.rs`, `operators.rs`), fields inhabit the four staggered Yee lattices:
- `NodalScalarField<Q, F>`: nodes of shape $(n_x + 1, n_y + 1, n_z + 1)$,
- `StaggeredEdgeField<Q, F>`: $x$-edges $(n_x, n_y + 1, n_z + 1)$, $y$-edges $(n_x + 1, n_y, n_z + 1)$, $z$-edges $(n_x + 1, n_y + 1, n_z)$,
- `StaggeredFaceField<Q, F>`: $x$-faces $(n_x + 1, n_y, n_z)$, $y$-faces $(n_x, n_y + 1, n_z)$, $z$-faces $(n_x, n_y, n_z + 1)$,
- `CellScalarField<Q, F>`: cells of shape $(n_x, n_y, n_z)$.

Define the forward finite-difference operators $(\delta_x f)_{i,j,k} := (f_{i+1,j,k} - f_{i,j,k}) / \Delta x$, $(\delta_y f)_{i,j,k} := (f_{i,j+1,k} - f_{i,j,k}) / \Delta y$, and $(\delta_z f)_{i,j,k} := (f_{i,j,k+1} - f_{i,j,k}) / \Delta z$.

**Theorem 1.3 (Exact Yee-Grid Staggered Cochain Identities).** *The operators `grad_staggered`, `curl_staggered`, and `div_staggered` on `StructuredGrid3D<F>` satisfy*

$$\operatorname{curl\_staggered}\bigl(\operatorname{grad\_staggered}(\phi)\bigr) = \mathbf{0}, \qquad \operatorname{div\_staggered}\bigl(\operatorname{curl\_staggered}(\mathbf{H})\bigr) = 0$$

*at every face and every cell of the grid.*

*Proof.* Because finite differences along distinct Cartesian axes commute ($\delta_\alpha \delta_\beta = \delta_\beta \delta_\alpha$ for all $\alpha, \beta \in \{x, y, z\}$), direct substitution into the component formulas of `grad_staggered` ($G = (\delta_x \phi, \delta_y \phi, \delta_z \phi)$), `curl_staggered` ($C = (\delta_y H_z - \delta_z H_y,\, \delta_z H_x - \delta_x H_z,\, \delta_x H_y - \delta_y H_x)$), and `div_staggered` ($D = \delta_x F_x + \delta_y F_y + \delta_z F_z$) yields:

$$\operatorname{curl\_staggered}(G) = \bigl(\delta_y \delta_z \phi - \delta_z \delta_y \phi,\; \delta_z \delta_x \phi - \delta_x \delta_z \phi,\; \delta_x \delta_y \phi - \delta_y \delta_x \phi\bigr) = (0, 0, 0),$$

$$\operatorname{div\_staggered}(C) = (\delta_x \delta_y - \delta_y \delta_x) H_z + (\delta_y \delta_z - \delta_z \delta_y) H_x + (\delta_z \delta_x - \delta_x \delta_z) H_y = 0. \qquad \blacksquare$$

### 1.4 Compile-Time Dimensional and Frame Soundness

**Proposition 1.4 (Static Unit and Frame Preservation).** *Every differential operator in `thaum-mesh` (`grad_tetrahedral`, `div_tetrahedral`, `curl_tetrahedral`, `grad_triangular`, `grad_edges`, `curl_faces`, `div_cells`, `grad_staggered`, `curl_staggered`, `div_staggered`) carries the static trait bound*

```rust
Q: Coordinate<Scalar = f64> + Div<Length>,
Q::Output: Coordinate<Scalar = f64>,
```

*and preserves the invariant frame marker `F` (`PhantomData<fn() -> F>`). Cochain integrations (`integrate_edges`, `integrate_faces`) analogously enforce `Q: Mul<Length>` and `Q: Mul<Area>`.*

Consequently, every physical spatial derivative resolves exclusively through `crates/thaum-core/data/relationships.csv`:

| Operator Family | Input Kind `Q` | Output Kind `Q / Length` | Physical Law |
| :--- | :--- | :--- | :--- |
| `grad_tetrahedral`, `grad_edges`, `grad_staggered` | `Voltage` ($\mathrm{V}$) | `ElectricFieldStrength` ($\mathrm{V/m}$) | $\mathbf{E} = -\nabla V$ |
| `grad_tetrahedral`, `grad_edges`, `grad_staggered` | `Current` ($\mathrm{A}$) | `MagneticFieldStrength` ($\mathrm{A/m}$) | $\mathbf{H} = -\nabla \psi_m$ |
| `grad_tetrahedral`, `grad_triangular`, `grad_edges`, `grad_staggered` | `TemperatureDifference` ($\Delta\mathrm{K}$) | `TemperatureGradient` ($\mathrm{K/m}$) | $\nabla T$ (Fourier heat conduction) |
| `curl_tetrahedral`, `curl_faces`, `curl_staggered` | `MagneticFieldStrength` ($\mathrm{A/m}$) | `CurrentDensity` ($\mathrm{A/m^2}$) | $\mathbf{J} = \nabla \times \mathbf{H}$ (Ampère's law) |
| `div_tetrahedral`, `div_cells`, `div_staggered` | `CurrentDensity` ($\mathrm{A/m^2}$) | `ChargeDensityRate` ($\mathrm{A/m^3}$) | $\nabla \cdot \mathbf{J} = -\partial \rho / \partial t$ |
| `div_tetrahedral`, `div_cells`, `div_staggered` | `Irradiance` ($\mathrm{W/m^2}$) | `VolumetricPowerDensity` ($\mathrm{W/m^3}$) | $\nabla \cdot \mathbf{q} = \dot{q}'''$ |

Assigning `grad_tetrahedral(&mesh, &currents)` (`MagneticFieldStrength`) to `ElectricFieldStrength`, assigning `curl_tetrahedral(&mesh, &h_field)` (`CurrentDensity`) to `ElectricFieldStrength`, or mixing `FrameA` and `FrameB` across a `Mesh`, `StructuredGrid3D`, or staggered field fails to compile with `E0308`. $\blacksquare$

---

## 2. Full $\mathrm{SE}(3)$ Kinematics, Spatial Power Invariance, Dual Quaternions, and `FrameTree`

**Implementation:** `crates/thaum-geometry/src/se3.rs`, `crates/thaum-geometry/src/spatial.rs`, `crates/thaum-geometry/src/frame_tree.rs`, `crates/thaum-geometry/src/quaternion.rs`.

### 2.1 Closed-Form $\exp : \mathfrak{se}(3) \to \mathrm{SE}(3)$, $\log : \mathrm{SE}(3) \to \mathfrak{se}(3)$, and 4th-Order BCH

An exponential-coordinate tangent element `Se3Twist<F>` stores $\xi = (\rho, \phi) \in \mathbb{R}^3 \times \mathbb{R}^3 \cong \mathfrak{se}(3)$ (`linear: Vector<Length, 3, F>`, `angular: Vector<Angle, 3, F>`), represented in $4 \times 4$ homogeneous matrix form by

$$\widehat{\xi} = \begin{pmatrix} [\phi]_\times & \rho \\ \mathbf{0}^T & 0 \end{pmatrix}.$$

**Theorem 2.1 (Exact $\mathrm{SE}(3)$ Exponential, Principal Logarithm, and Small-Angle Accuracy).** *Let $\theta = \|\phi\|_2$. Then:*
1. *The matrix exponential $\exp(\widehat{\xi}) = \sum_{k=0}^\infty \frac{1}{k!}\widehat{\xi}^k$ equals*
   $$\exp(\widehat{\xi}) = \begin{pmatrix} \exp([\phi]_\times) & V(\phi)\,\rho \\ \mathbf{0}^T & 1 \end{pmatrix}, \qquad V(\phi) = \sum_{k=0}^\infty \frac{[\phi]_\times^k}{(k + 1)!} = I_3 + c_1(\theta)[\phi]_\times + c_2(\theta)[\phi]_\times^2,$$
   *where $c_1(\theta) = \frac{1 - \cos\theta}{\theta^2} = \frac{2\sin^2(\theta/2)}{\theta^2}$ and $c_2(\theta) = \frac{\theta - \sin\theta}{\theta^3}$ (`left_jacobian_mul` in `RigidTransform3::exp`).*
2. *For any $T = (R, t_B) \in \mathrm{SE}(3)$, choosing the principal rotation vector $\phi = \log(R)$ with $\theta = \|\phi\|_2 \in [0, \pi]$ (`quaternion::scaled_axis`), the inverse left Jacobian*
   $$V^{-1}(\phi) = I_3 - \frac{1}{2}[\phi]_\times + b(\theta)[\phi]_\times^2, \qquad b(\theta) = \frac{1 - \frac{(\theta/2)\cos(\theta/2)}{\sin(\theta/2)}}{\theta^2}$$
   *is pole-free on $[0, 2\pi)$ (including $b(\pi) = 1/\pi^2$) and satisfies $V(\phi) V^{-1}(\phi) = I_3$ (`left_jacobian_inverse_mul` in `RigidTransform3::log`), yielding $\exp(\log(T)) = T$ for all $T \in \mathrm{SE}(3)$ and $\log(\exp(\xi)) = \xi$ whenever $\|\phi\|_2 < \pi$.*
3. *Below the branch threshold $\theta < 0.05\,\mathrm{rad}$, the 8th-order-accurate Taylor polynomials in `se3.rs` achieve relative truncation error strictly below $\varepsilon_{\text{f64}} \approx 2.22 \times 10^{-16}$.*

*Proof.*
**Part 1:** By induction on $k \ge 1$, $\widehat{\xi}^k = \begin{pmatrix} [\phi]_\times^k & [\phi]_\times^{k-1}\rho \\ \mathbf{0}^T & 0 \end{pmatrix}$. Summing $\sum_{k=0}^\infty \frac{1}{k!}\widehat{\xi}^k$ gives the rotation block $\exp([\phi]_\times)$ and translation block $\left(\sum_{k=0}^\infty \frac{[\phi]_\times^k}{(k+1)!}\right)\rho = V(\phi)\,\rho$. Using $[\phi]_\times^3 = -\theta^2[\phi]_\times$, odd and even powers sum to $c_1(\theta) = \sum_{m=0}^\infty \frac{(-1)^m \theta^{2m}}{(2m+2)!} = \frac{1 - \cos\theta}{\theta^2} = \frac{2\sin^2(\theta/2)}{\theta^2}$ and $c_2(\theta) = \sum_{m=0}^\infty \frac{(-1)^m \theta^{2m}}{(2m+3)!} = \frac{\theta - \sin\theta}{\theta^3}$.

**Part 2:** Since $V(\phi)$ equals the left $\mathrm{SO}(3)$ Jacobian $J_l(\phi)$ (Theorem 2.2 of `docs/proofs/lie_group_geometry_and_ad.md`), $V(\phi) V^{-1}(\phi) = I_3$ identically on $[0, 2\pi)$. Expressing $\cot(\theta/2)$ as $\cos(\theta/2) / \sin(\theta/2)$ avoids the $\tan(\pi/2)$ pole at half-turns $\theta = \pi$, where $\sin(\pi/2) = 1$ and $\cos(\pi/2) = 0$.

**Part 3:** For $\theta < 0.05\,\mathrm{rad}$ (`t2 = theta * theta`), the truncated series in `se3.rs` and their exact remainder bounds are:

| Function | Taylor Polynomial for $\theta < 0.05$ | Next Omitted Term at $\theta = 0.05$ |
| :--- | :--- | :--- |
| $c_1(\theta)$ (`left_jacobian_mul`) | $\frac{1}{2} - \frac{\theta^2}{24} + \frac{\theta^4}{720} - \frac{\theta^6}{40\,320}$ | $\frac{\theta^8}{10!} \approx 1.08 \times 10^{-17} < \frac{1}{2}\varepsilon_{\text{f64}}$ |
| $c_2(\theta)$ (`left_jacobian_mul`) | $\frac{1}{6} - \frac{\theta^2}{120} + \frac{\theta^4}{5\,040} - \frac{\theta^6}{362\,880}$ | $\frac{\theta^8}{11!} \approx 9.79 \times 10^{-19} \ll \varepsilon_{\text{f64}}$ |
| $b(\theta)$ (`left_jacobian_inverse_mul`) | $\frac{1}{12} + \frac{\theta^2}{720} + \frac{\theta^4}{30\,240} + \frac{\theta^6}{1\,209\,600}$ | $\frac{|B_{10}|\,\theta^8}{10!} \approx 8.15 \times 10^{-19} \ll \varepsilon_{\text{f64}}$ |

Thus both `RigidTransform3::exp` and `RigidTransform3::log` achieve full `f64` accuracy seamlessly across all angles $\theta \in [0, \pi]$. $\blacksquare$

**4th-Order Dynkin / Baker–Campbell–Hausdorff Expansions (`so3_bch`, `se3_bch`):**
With Lie brackets $[u, v]_{\mathfrak{so}(3)} = u \times v$ and $[(\rho_1, \phi_1), (\rho_2, \phi_2)]_{\mathfrak{se}(3)} = (\phi_1 \times \rho_2 - \phi_2 \times \rho_1,\, \phi_1 \times \phi_2)$ (`se3_bracket_raw`, matching the matrix commutator $[\widehat{\xi}_1, \widehat{\xi}_2] = \widehat{\xi}_1\widehat{\xi}_2 - \widehat{\xi}_2\widehat{\xi}_1$), `so3_bch` and `se3_bch` evaluate the exact 4th-order Dynkin expansion

$$\operatorname{BCH}_4(a, b) = a + b + \frac{1}{2}[a, b] + \frac{1}{12}\bigl([a, [a, b]] + [b, [b, a]]\bigr) - \frac{1}{24}[b, [a, [a, b]]].$$

Because every degree-$\le 4$ commutator in the Baker–Campbell–Hausdorff series is included with its exact rational Dynkin coefficient, $\operatorname{BCH}_4(a, b) - \log(\exp(a)\exp(b)) = O(\|a\|^5 + \|b\|^5)$ within the convergence radius of the series.

### 2.2 Adjoint / Coadjoint Duality and Spatial Power Invariance

In `crates/thaum-geometry/src/spatial.rs`, `SpatialVelocity<F>` stores a 6D twist $V_F = (v_F, \omega_F)$ (`linear: Vector<Velocity, 3, F>`, `angular: Vector<AngularVelocity, 3, F>`) and `SpatialForce<F>` stores a 6D wrench $w_F = (f_F, \tau_F)$ (`force: Vector<Force, 3, F>`, `torque: Vector<Torque, 3, F>`). Mechanical power is the canonical dual pairing (`SpatialForce::power` / `SpatialVelocity::power`):

$$P(w_F, V_F) := \langle w_F,\, V_F \rangle = f_F \cdot v_F + \tau_F \cdot \omega_F \in \texttt{Power}.$$

For an active rigid transform $T = (R, t_B) : A \to B$ (`RigidTransform3<A, B>`), `se3.rs` and `spatial.rs` define:
- **Adjoint representation (`adjoint_matrix`, `adjoint_twist`, `transform_spatial_velocity`):**
  $$\operatorname{Ad}_T = \begin{pmatrix} R & [t_B]_\times R \\ 0 & R \end{pmatrix}, \qquad V_B = \operatorname{Ad}_T V_A = \begin{pmatrix} R v_A + t_B \times (R \omega_A) \\ R \omega_A \end{pmatrix}.$$
- **Coadjoint representation (`transform_spatial_force`):**
  $$\operatorname{Ad}_{T^{-1}}^T = \begin{pmatrix} R & 0 \\ [t_B]_\times R & R \end{pmatrix}, \qquad w_B = \operatorname{Ad}_{T^{-1}}^T w_A = \begin{pmatrix} R f_A \\ R \tau_A + t_B \times (R f_A) \end{pmatrix}.$$

**Theorem 2.2 (Adjoint Homomorphism and Exact Spatial Power Invariance).** *For all $T, T_1, T_2 \in \mathrm{SE}(3)$, $\xi \in \mathfrak{se}(3)$, $V_A \in \texttt{SpatialVelocity<A>}$, and $w_A \in \texttt{SpatialForce<A>}$:*
1. *$\operatorname{Ad}_{T_2 T_1} = \operatorname{Ad}_{T_2} \operatorname{Ad}_{T_1}$, $\operatorname{Ad}_{T^{-1}} = \operatorname{Ad}_T^{-1}$, and $T \exp(\widehat{\xi}) T^{-1} = \exp(\widehat{\operatorname{Ad}_T \xi})$ (`adjoint_twist`).*
2. *Mechanical power is strictly invariant under active rigid-body frame transport:*
   $$\texttt{T.transform\_spatial\_force(w).power(T.transform\_spatial\_velocity(v))} = \texttt{w.power(v)}.$$

*Proof.*
**Part 1:** Direct block conjugation of $\widehat{\xi}$ by $T = \begin{pmatrix} R & t_B \\ 0 & 1 \end{pmatrix}$ (with $T^{-1} = \begin{pmatrix} R^T & -R^T t_B \\ 0 & 1 \end{pmatrix}$ and $[R\phi]_\times = R [\phi]_\times R^T$) gives

$$T \widehat{\xi} T^{-1} = \begin{pmatrix} R[\phi]_\times R^T & R\rho - R[\phi]_\times R^T t_B \\ 0 & 0 \end{pmatrix} = \begin{pmatrix} [R\phi]_\times & R\rho + t_B \times (R\phi) \\ 0 & 0 \end{pmatrix} = \widehat{\operatorname{Ad}_T \xi},$$

since $-(R\phi) \times t_B = t_B \times (R\phi)$. Homomorphism $\operatorname{Ad}_{T_2 T_1} = \operatorname{Ad}_{T_2}\operatorname{Ad}_{T_1}$, inversion $\operatorname{Ad}_{T^{-1}} = \operatorname{Ad}_T^{-1}$, and $T \exp(\widehat{\xi}) T^{-1} = \exp(T \widehat{\xi} T^{-1}) = \exp(\widehat{\operatorname{Ad}_T \xi})$ follow immediately from associativity of conjugation.

**Part 2 (Direct and Matrix-Duality Proofs):** Evaluating the transported power pairing directly using $R^T R = I_3$ and the skew-symmetry of the scalar triple product $(R f_A) \cdot (t_B \times R\omega_A) = -(t_B \times R f_A) \cdot (R\omega_A)$:

$$\begin{aligned}
\langle w_B,\, V_B \rangle
&= (R f_A) \cdot \bigl(R v_A + t_B \times (R \omega_A)\bigr) + \bigl(R \tau_A + t_B \times (R f_A)\bigr) \cdot (R \omega_A) \\
&= (R f_A) \cdot (R v_A) + (R \tau_A) \cdot (R \omega_A)
 + \underbrace{(R f_A) \cdot \bigl(t_B \times (R \omega_A)\bigr) + \bigl(t_B \times (R f_A)\bigr) \cdot (R \omega_A)}_{=\; 0} \\
&= f_A \cdot v_A + \tau_A \cdot \omega_A = \langle w_A,\, V_A \rangle.
\end{aligned}$$

Equivalently, since $T^{-1} = (R^T, -R^T t_B)$ and $[t_B]_\times^T = -[t_B]_\times$, we have $\operatorname{Ad}_{T^{-1}} = \begin{pmatrix} R^T & -R^T [t_B]_\times \\ 0 & R^T \end{pmatrix}$, whose transpose is $\operatorname{Ad}_{T^{-1}}^T = \begin{pmatrix} R & 0 \\ [t_B]_\times R & R \end{pmatrix}$. Thus $(\operatorname{Ad}_{T^{-1}}^T)^T \operatorname{Ad}_T = \operatorname{Ad}_{T^{-1}} \operatorname{Ad}_T = I_6$, confirming $\langle \operatorname{Ad}_{T^{-1}}^T w_A,\, \operatorname{Ad}_T V_A \rangle = w_A^T V_A$. $\blacksquare$

### 2.3 Unit Dual-Quaternion Homomorphism, ScLERP, and Cumulative Cubic B-Splines

`DualQuaternion<A, B>` (`crates/thaum-geometry/src/se3.rs`) stores a dual quaternion $\hat{q} = q_r + \varepsilon q_d$ ($\varepsilon^2 = 0$) satisfying the unit dual-norm conditions

$$\|q_r\|_2 = 1, \qquad q_r \cdot q_d = 0,$$

enforced on construction and composition by `normalize_dual_quaternion` (scaling $q_r$ by $\max_i |q_{r,i}|$ before `hypot` normalization to prevent overflow/underflow, then projecting $q_d \leftarrow q_d - (q_r \cdot q_d)\, q_r$).

**Theorem 2.3 (Unit Dual-Quaternion Rigid-Motion Homomorphism and ScLERP Geodesic Equivalence).** *Define $\Psi : \mathrm{SE}(3) \to \mathrm{Spin}(3) \ltimes \mathbb{R}^3$ (`DualQuaternion::from_rigid_transform`) by $(q_r, t_B) \mapsto q_r + \varepsilon\,\frac{1}{2}(0, t_B) \otimes q_r$. Then:*
1. *(Well-defined unit dual quaternion & exact inverse)* *$q_r \cdot q_d = 0$ identically, and `to_rigid_transform` recovers $t_B = \operatorname{vec}(2\, q_d \otimes q_r^*)$.*
2. *(Group double-cover homomorphism)* *Dual-quaternion multiplication $\hat{q}_2 \hat{q}_1 = (q_{r2} \otimes q_{r1}) + \varepsilon(q_{r2} \otimes q_{d1} + q_{d2} \otimes q_{r1})$ (`Mul`) and conjugation $\hat{q}^* = (q_r^*, q_d^*)$ (`inverse`) satisfy $\Psi(T_2 T_1) = \pm \Psi(T_2)\Psi(T_1)$ and $\Psi(T^{-1}) = \Psi(T)^*$, with $\hat{q}$ and $-\hat{q}$ representing identical rigid transforms (`transform_point`).*
3. *(ScLERP shortest-path invariance)* *`DualQuaternion::sclerp(other, u)` aligns hemisphere signs so $a_r \cdot b_r \ge 0$ (with deterministic lexicographic tie-breaking when $a_r \cdot b_r = 0$) and computes $\hat{q}(u) = \hat{q}_0 \otimes \Psi(\exp(u \log(T_0^{-1} T_1)))$, matching the `SE(3)` screw geodesic `Se3Geodesic` ($T(u) = \exp(u \log(T_1 T_0^{-1})) T_0$) identically across all $u \in [0, 1]$ and remaining invariant under antipodal sign flips $\hat{q}_i \mapsto -\hat{q}_i$.*

*Proof.*
1. Using $a \cdot b = \operatorname{Re}(a \otimes b^*)$ and $q_r \otimes q_r^* = 1$:
   $$q_r \cdot q_d = \operatorname{Re}\bigl(q_d \otimes q_r^*\bigr) = \frac{1}{2}\operatorname{Re}\bigl((0, t_B) \otimes q_r \otimes q_r^*\bigr) = \frac{1}{2}\operatorname{Re}(0, t_B) = 0,$$
   and $2\, q_d \otimes q_r^* = (0, t_B) \otimes (q_r \otimes q_r^*) = (0, t_B)$.
2. For $\hat{q}_1 = (q_{r1}, \frac{1}{2}(0, t_1) q_{r1})$ and $\hat{q}_2 = (q_{r2}, \frac{1}{2}(0, t_2) q_{r2})$, the recovered translation of $\hat{q}_2 \hat{q}_1$ is
   $$2(q_{r2} q_{d1} + q_{d2} q_{r1})(q_{r2} q_{r1})^* = q_{r2}(0, t_1)q_{r1} q_{r1}^* q_{r2}^* + (0, t_2) q_{r2} q_{r1} q_{r1}^* q_{r2}^* = q_{r2}(0, t_1)q_{r2}^* + (0, t_2) = (0, R_2 t_1 + t_2),$$
   matching `RigidTransform3` composition verbatim. For the conjugate $\hat{q}^* = (q_r^*, q_d^*)$, note $q_d^* = \frac{1}{2} q_r^* \otimes (0, -t_B)$, so $2\, q_d^* \otimes (q_r^*)^* = q_r^* \otimes (0, -t_B) \otimes q_r = (0, -R^T t_B)$, matching `RigidTransform3::inverse`.
3. Aligning $a_r \cdot b_r \ge 0$ guarantees the relative quaternion $q_{\text{rel}} = a_r^* \otimes b_r$ has scalar part $w_{\text{rel}} = a_r \cdot b_r \ge 0$, so its principal rotation angle lies in $[0, \pi]$ (shortest rotational arc). By Theorem 2.2(1), $T_0 \exp(u \log(T_0^{-1} T_1)) = T_0 \exp(u \log(T_0^{-1} T_1)) T_0^{-1} T_0 = \exp(u \operatorname{Ad}_{T_0}\log(T_0^{-1} T_1)) T_0 = \exp(u \log(T_1 T_0^{-1})) T_0$, establishing exact equivalence between `DualQuaternion::sclerp` and `Se3Geodesic::sample`. $\blacksquare$

**Theorem 2.4 (Kim–Kim–Shin Cumulative Uniform Cubic B-Spline $C^2$ Continuity).** *On `So3CubicSpline<A, B>` and `Se3CubicSpline<A, B>` over $N \ge 4$ control poses $\{T_0, \dots, T_{N-1}\}$ with uniform segment duration $\Delta t > 0$ and relative twists $\xi_k = \log(T_k^{-1} T_{k+1})$, segment $s \in \{0, \dots, N - 4\}$ with local parameter $u \in [0, 1]$ evaluates*

$$T^{(s)}(u) = T_s \exp\!\bigl(\tilde{B}_1(u)\,\xi_s\bigr)\exp\!\bigl(\tilde{B}_2(u)\,\xi_{s+1}\bigr)\exp\!\bigl(\tilde{B}_3(u)\,\xi_{s+2}\bigr),$$

*with cumulative cubic basis functions (`cumulative_cubic_basis` / `cumulative_cubic_basis_deriv`)*

$$\tilde{B}_1(u) = \frac{5 + 3u - 3u^2 + u^3}{6}, \qquad \tilde{B}_2(u) = \frac{1 + 3u + 3u^2 - 2u^3}{6}, \qquad \tilde{B}_3(u) = \frac{u^3}{6},$$

$$\tilde{B}_1'(u) = \frac{(1 - u)^2}{2}, \qquad \tilde{B}_2'(u) = \frac{1 + 2u - 2u^2}{2}, \qquad \tilde{B}_3'(u) = \frac{u^2}{2},$$

*and second derivatives $\tilde{B}_1''(u) = u - 1$, $\tilde{B}_2''(u) = 1 - 2u$, $\tilde{B}_3''(u) = u$. Then $T(t)$ is globally $C^2$-continuous across every interior knot boundary, and `Se3CubicSpline::spatial_velocity` (resp. `So3CubicSpline::angular_velocity`) evaluates its exact analytic spatial velocity $V_B(t)$ satisfying $\dot{T}(t) T(t)^{-1} = \widehat{V}_B(t)$.*

*Proof.*
**Exact spatial velocity:** Writing $T_0 := T_s$, $T_1(u) := T_0 \exp(\tilde{B}_1(u)\xi_s)$, $T_2(u) := T_1(u)\exp(\tilde{B}_2(u)\xi_{s+1})$, and $T(u) = T_2(u)\exp(\tilde{B}_3(u)\xi_{s+2})$, applying the product rule and $\frac{d}{du}\exp(\alpha(u)\widehat{\xi}) = \alpha'(u)\widehat{\xi}\exp(\alpha(u)\widehat{\xi})$ gives

$$\frac{d T}{du}\, T^{-1} = \tilde{B}_1'(u)\, T_0 \widehat{\xi}_s T_0^{-1} + \tilde{B}_2'(u)\, T_1(u) \widehat{\xi}_{s+1} T_1(u)^{-1} + \tilde{B}_3'(u)\, T_2(u) \widehat{\xi}_{s+2} T_2(u)^{-1}.$$

Dividing by $\Delta t$ and applying Theorem 2.2(1) ($T_k \widehat{\xi} T_k^{-1} = \widehat{\operatorname{Ad}_{T_k}\xi}$) recovers `Se3CubicSpline::spatial_velocity` verbatim (and its rotational projection `So3CubicSpline::angular_velocity`).

**Knot boundary matching ($C^0$, $C^1$, $C^2$):** Compare $u = 1$ on segment $s$ with $u = 0$ on segment $s + 1$:

| Order | $(\tilde{B}_1, \tilde{B}_2, \tilde{B}_3)$ at $u = 1$ (seg. $s$) | $(\tilde{B}_1, \tilde{B}_2, \tilde{B}_3)$ at $u = 0$ (seg. $s+1$) |
| :--- | :--- | :--- |
| Value ($\tilde{B}_k$) | $(1,\; \frac{5}{6},\; \frac{1}{6})$ | $(\frac{5}{6},\; \frac{1}{6},\; 0)$ |
| First deriv. ($\tilde{B}_k'$) | $(0,\; \frac{1}{2},\; \frac{1}{2})$ | $(\frac{1}{2},\; \frac{1}{2},\; 0)$ |
| Second deriv. ($\tilde{B}_k''$) | $(0,\; -1,\; +1)$ | $(-1,\; +1,\; 0)$ |

- **$C^0$:** Since $T_s \exp(1 \cdot \xi_s) = T_s (T_s^{-1} T_{s+1}) = T_{s+1}$ and $\exp(0 \cdot \xi_{s+3}) = I$,
  $$T^{(s)}(1) = T_{s+1}\exp(\tfrac{5}{6}\xi_{s+1})\exp(\tfrac{1}{6}\xi_{s+2}) = T^{(s+1)}(0),$$
  and identically $T_1^{(s)}(1) = T_{s+1} = T_0^{(s+1)}(0)$ and $T_2^{(s)}(1) = T_{s+1}\exp(\tfrac{5}{6}\xi_{s+1}) = T_1^{(s+1)}(0)$.
- **$C^1$:** Because $\tilde{B}_1'(1) = 0$ and $\tilde{B}_3'(0) = 0$, the spatial velocities match identically:
  $$V_B^{(s)}(1) = \frac{1}{\Delta t}\Bigl(\tfrac{1}{2}\operatorname{Ad}_{T_{s+1}}\xi_{s+1} + \tfrac{1}{2}\operatorname{Ad}_{T_{s+1}\exp(\frac{5}{6}\xi_{s+1})}\xi_{s+2}\Bigr) = V_B^{(s+1)}(0).$$
- **$C^2$:** Differentiating $\operatorname{Ad}_{T_k(u)}\xi = T_k(u)\widehat{\xi} T_k(u)^{-1}$ yields $\frac{d}{du}(\operatorname{Ad}_{T_k}\xi) = [(\dot{T}_k T_k^{-1}),\, \operatorname{Ad}_{T_k}\xi]$. On segment $s$ at $u = 1$, $\tilde{B}_1'(1) = \tilde{B}_1''(1) = 0$, so $\dot{T}_1^{(s)}(1) = 0$ and all $\xi_s$-terms vanish; on segment $s+1$ at $u = 0$, $\tilde{B}_3'(0) = \tilde{B}_3''(0) = 0$, so all $\xi_{s+3}$-terms vanish. Both sides reduce to the identical expression
  $$\frac{1}{\Delta t^2}\Bigl(-\operatorname{Ad}_{T_{s+1}}\xi_{s+1} + \operatorname{Ad}_{T_2^{(s)}(1)}\xi_{s+2} + \tfrac{1}{4}\bigl[\operatorname{Ad}_{T_{s+1}}\xi_{s+1},\; \operatorname{Ad}_{T_2^{(s)}(1)}\xi_{s+2}\bigr]\Bigr),$$
  proving $C^2$ continuity of both `Se3CubicSpline` and `So3CubicSpline`. $\blacksquare$

### 2.4 `FrameTree` Acyclicity Invariant and $O(\text{depth})$ LCA Exactness

**Implementation:** `crates/thaum-geometry/src/frame_tree.rs`.

`FrameTree` stores a vector of `FrameNode { name, parent: Option<FrameId>, child_to_parent: RigidTransform3<Unframed, Unframed> }` rooted at `FrameId(0)`.

**Theorem 2.5 (`FrameTree` Acyclicity and LCA Path Composition Exactness).** *Every reachable `FrameTree` state satisfies the rooted-tree invariant (connected, acyclic, unique root `FrameId(0)` with `parent == None`), and `lookup(from, to)` resolves the exact rigid transform $T_{\text{from} \to \text{to}}$ in $O(\text{depth}(\text{from}) + \text{depth}(\text{to}))$ time with zero heap allocations.*

*Proof.*
**1. Acyclicity by induction on mutations:**
- *Base case (`FrameTree::new`):* Creates a single node `FrameId(0)` with `parent = None` — a valid 1-node rooted tree.
- *`add_child(parent, child_name, child_to_parent)`:* Verifies `parent` exists (`check_exists`), checks unique non-empty name and finite valid transform (`erase_frames`), and appends a fresh `FrameId(len)` pointing to `parent`. Because the new node has zero incoming edges, it cannot belong to any cycle and preserves connectivity to `FrameId(0)`.
- *`reparent(child, new_parent, child_to_parent)`:* Calls `is_ancestor_or_self(child, new_parent)`, which walks upward from `new_parent` to `FrameId(0)` (terminating because the pre-state is acyclic). Setting `child.parent = Some(new_parent)` creates a cycle **if and only if** `child` already lies on the unique path from `new_parent` to `FrameId(0)` (which includes `child == new_parent`, reparenting `child` beneath any descendant, and reparenting the root `FrameId(0)` itself since the root is an ancestor of every node). Rejecting precisely those cases with `Err(FrameTreeError::CycleDetected)` preserves acyclicity and single-root connectivity identically.

**2. Exactness and complexity of `lookup(from, to)`:**
- If `from == to`, returns `RigidTransform3::identity()`.
- Otherwise, `depth(from)` and `depth(to)` each traverse at most `depth` parent pointers. Three loops first lift the deeper pointer to equal depth and then ascend both in lockstep until `a == b = lca`, accumulating:
  $$\texttt{from\_to\_lca} = T_{v_k \to \text{lca}} \cdots T_{v_1 \to v_2}\, T_{\text{from} \to v_1} = T_{\text{from} \to \text{lca}}, \qquad \texttt{to\_to\_lca} = T_{\text{to} \to \text{lca}},$$
  since each step prepends `node.child_to_parent.try_compose(acc)`.
- Returning `to_to_lca.try_inverse()?.try_compose(from_to_lca)?` computes
  $$T_{\text{to} \to \text{lca}}^{-1}\, T_{\text{from} \to \text{lca}} = T_{\text{lca} \to \text{to}}\, T_{\text{from} \to \text{lca}} = T_{\text{from} \to \text{to}},$$
  satisfying the groupoid laws `lookup(a, b).inverse() == lookup(b, a)` and `lookup(b, c) * lookup(a, b) == lookup(a, c)` in at most $2(\text{depth}(\text{from}) + \text{depth}(\text{to}))$ parent hops and $d(\text{from}, \text{to})$ compositions with zero heap allocations. $\blacksquare$

---

## 3. Typed Reverse-Mode AD Adjoint Invariance

**Implementation:** `crates/thaum-autodiff/src/reverse.rs` (wrapping `broomstick_differentiation::reverse`).

A forward pass over `TypedReverseTape<'a, F>` records an append-only Wengert list of `TapeNode<F>` entries $v_0, v_1, \dots, v_{L-1}$ where every operation node $i$ stores `arity` $\in \{0, 1, 2\}$, parent indices `parents[r]` strictly less than $i$, and exact local partial derivatives `partials[r]` $= \partial \varphi_i / \partial v_{p_{i,r}}$.

**Theorem 3.1 (Wengert DAG Reverse-Accumulation Induction and Forward/Reverse Equivalence).** *Let $f : U \subseteq \mathbb{R}^n \to \mathbb{R}$ be a smooth composition of elementary operations recorded on `TypedReverseTape` with input leaf indices $x_1, \dots, x_n$ and scalar output node $v_m$ ($0 \le m < L$). Executing `backward_into(output, adjoints)` — which initializes $\bar{v}_k := \delta_{km}$ ($0 \le k < L$) and sweeps $i = m, m - 1, \dots, 0$ updating $\bar{v}_{p_{i,r}} \mathrel{+}= \bar{v}_i \cdot \frac{\partial \varphi_i}{\partial v_{p_{i,r}}}$ for $r < \text{arity}_i$ — yields exact total partial derivatives at every node:*

$$\forall k \in \{0, \dots, m\}, \qquad \bar{v}_k = \frac{\partial v_m}{\partial v_k},$$

*and in particular every input adjoint agrees identically with the forward-mode directional derivative along basis vector $e_j$:*

$$\bar{x}_j = \nabla f(x) \cdot e_j = \frac{\partial f}{\partial x_j}(x) \qquad \forall j \in \{1, \dots, n\}.$$

*Proof.* We proceed by backward induction on $k = m, m - 1, \dots, 0$ for the invariant: *immediately before index $k$ is processed in the reverse loop, $\bar{v}_k = \partial v_m / \partial v_k$*.
- **Base case ($k = m$):** The loop starts at `i = output.id` ($= m$). Prior to visiting $m$, no updates have executed, so $\bar{v}_m = 1 = \partial v_m / \partial v_m$.
- **Inductive step:** Fix $k < m$ and assume $\bar{v}_i = \partial v_m / \partial v_i$ held when every node $i \in \{k + 1, \dots, m\}$ was visited. Because every tape push creates a node whose parent indices are strictly smaller than its own index ($p_{i,r} < i$), the computational graph is a topologically sorted DAG: every directed edge $(k \to i)$ lying on a path from $v_k$ to $v_m$ satisfies $k < i \le m$, and no node $j \le k$ can list $k$ as a parent. Therefore, by the time the downward sweep reaches $k$, every successor $i \in \operatorname{succ}(k)$ with $i \le m$ has already added $\bar{v}_i \cdot (\partial \varphi_i / \partial v_k)$ to $\bar{v}_k$ (and any successor $i > m$ cannot reach $v_m$ and has zero derivative contribution). By the multivariable chain rule on the DAG,

$$\bar{v}_k = \sum_{\substack{i \in \operatorname{succ}(k) \\ i \le m}} \bar{v}_i \frac{\partial \varphi_i}{\partial v_k} = \sum_{i \in \operatorname{succ}(k)} \frac{\partial v_m}{\partial v_i} \frac{\partial \varphi_i}{\partial v_k} = \frac{\partial v_m}{\partial v_k}.$$

Evaluating at input leaf indices $k = x_j.\texttt{id()}$ yields $\bar{x}_j = \partial f / \partial x_j$, matching forward-mode AD along $e_j$ (Theorem 4.1 of `docs/proofs/lie_group_geometry_and_ad.md`) in $O(|E|)$ operations independent of input dimension $n$. $\blacksquare$

**Proposition 3.2 (Dimensional Homogeneity of Adjoints and Zero-Warm-Allocation Reuse).**
1. *(Dimensional homogeneity)* *`RevQuantity<'t, 'a, Q>` wraps canonical-SI `RevVar<'t, 'a, Q::Scalar>` with invariant phantom kind `PhantomData<fn() -> Q>`, gating every binary and unary operation by registered physical kind traits (`Add`, `Sub`, `Mul`, `Div`, `recip`, `SquareRoot`, dimensionless transcendentals, and `Angle -> Number` trigonometry). If every node $v_k$ carries physical dimension $[v_k]$ and output $v_m$ carries dimension $[Y]$, then every local edge partial satisfies $[\partial \varphi_i / \partial v_k] = [v_i] / [v_k]$. By backward induction along the DAG,*
   $$[\bar{v}_k] = [\bar{v}_i]\cdot\frac{[v_i]}{[v_k]} = \frac{[Y]}{[v_i]}\cdot\frac{[v_i]}{[v_k]} = \frac{[Y]}{[v_k]}.$$
   *Consequently, `TypedGradient<S, Y>::directional_derivative(dx: S) -> Y` and `DynamicGradient<X, Y>::directional_derivative(dx: &[X]) -> Result<Y, Error>` form $\sum_j \bar{x}_j\,\Delta x_j$ with dimension $\frac{[Y]}{[x_j]}[x_j] = [Y]$, and `DynamicGradient::partial<D>(index)` statically requires `Y: Div<X, Output = D>`.*
2. *(Zero-warm-allocation reuse invariant)*
   - *Pure `#![no_std]` scratch path:* `TypedReverseTape::from_scratch(&mut nodes)`, `var_scratch`, `vars_into`, `backward_into`, and `gradient_with_scratch` perform zero heap allocations; exceeding the fixed scratch slice sets `overflowed = true` and fails safely with `Err(ReverseError::CapacityExceeded { capacity })`.
   - *Heap-backed workspace path (`ReverseWorkspace<F>`):* `gradient_space` and `gradient_dynamic_into` call `self.tape.reset()` (truncating the node `Vec` to length `0` while keeping its backing capacity intact) and reuse `self.adjoints` (growing only when `tape.len() > adjoints.len()`). Thus, on every warm evaluation whose graph size does not exceed prior capacity, `tape_capacity()` and `adjoint_capacity()` remain invariant with zero tape or adjoint reallocations. $\blacksquare$

---

## 4. Certified Univariate and Multivariate Taylor Model Containment

**Implementation:** `crates/thaum-interval/src/taylor_model.rs` (wrapping `broomstick_interval::TaylorModel` for `TypedTaylorModel<X, Y, N>` and implementing `MultiCore` / `MultiTaylorModel<Y, V>` / `MultiTaylorDomain<F, V>`).

A univariate `TypedTaylorModel<X, Y, N>` over bounded domain $D = [a, b]$ with midpoint $m = \operatorname{mid}(D)$ and outward-rounded radius $r = \operatorname{mag}(D - [m, m])$ represents a real function $f : D \to \mathbb{R}$ as a floating-point polynomial $P(t) = \sum_{k=0}^{N-1} c_k t^k$ plus an outward-rounded remainder interval $I_{\mathrm{rem}}$ satisfying

$$\forall t \in [-1, 1], \qquad f(m + r t) \in P(t) + I_{\mathrm{rem}}.$$

A 2nd-order multivariate `MultiTaylorModel<Y, V>` over bounded parameter box $\prod_{i=0}^{V-1} D_i$ ($x_i = m_i + r_i t_i$, $t \in [-1, 1]^V$) represents $f : \prod_i D_i \to \mathbb{R}$ as

$$P(t) = c_0 + \sum_{i=0}^{V-1} l_i t_i + \sum_{0 \le i \le j < V} q_{ij} t_i t_j, \qquad \forall t \in [-1, 1]^V,\quad f(t) \in P(t) + I_{\mathrm{rem}}.$$

### 4.1 Certified Inclusion Theorem

**Theorem 4.1 (Taylor Model Containment Theorem).** *Every constructor, arithmetic operation (`+`, `-`, `*`, `neg`, `scale`, `square`, `powi`, `recip`, `checked_div`), range bounder (`enclosure`, `eval_at`, `eval_enclosure`, `eval_normalized`, `enclosure_subdivided`), antiderivative (`TypedTaylorModel::integrate`), and elementary composition (`sqrt`, `exp`, `ln`, `sin`, `cos`) on `TypedTaylorModel<X, Y, N>` and `MultiTaylorModel<Y, V>` preserves the Taylor Model Containment Property under IEEE-754 directed rounding.*

*Proof.* We verify each mechanism in turn:

1. **Variable initialization (`variable`):** `domain_center_and_radius` computes $m = \operatorname{mid}(D)$ and $r = \operatorname{mag}(D - [m, m])$ using outward-rounded interval subtraction. Hence $\max(|a - m|, |b - m|) \le r$, so $D \subseteq [m - r, m + r]$. For every $x \in D$, $t = (x - m)/r \in [-1, 1]$ satisfies $x = m + r t$ **exactly** in $\mathbb{R}$, with zero remainder $I_{\mathrm{rem}} = [0, 0]$.
2. **Coefficient midpoint/residual splitting (`split_coeff`):** Given any outward-rounded interval coefficient $I_\alpha \ni \alpha$, `split_coeff(I_\alpha)` sets $c_\alpha = \operatorname{mid}(I_\alpha)$ and $\Delta_\alpha = I_\alpha - [c_\alpha, c_\alpha]$. Because outward subtraction encloses the true difference, $\alpha - c_\alpha \in \Delta_\alpha$, i.e., $\alpha \in c_\alpha + \Delta_\alpha$. Multiplying $\Delta_\alpha$ by the exact monomial range $T_\alpha \supseteq \{m_\alpha(t) : t \in [-1, 1]^V\}$ — specifically $[1, 1]$ for degree $0$, $[0, 1]$ (`unit_square_interval`) for even monomials $t^{2k}$, $t_i^2$, $t_i^4$, $t_i^2 t_j^2$, and $[-1, 1]$ (`unit_interval`) for all odd/mixed monomials — guarantees $\alpha m_\alpha(t) \in c_\alpha m_\alpha(t) + \Delta_\alpha T_\alpha$ for all $t$.
3. **Monomial-grouped multiplication (`mul_model` and `MultiCore::mul`):** Suppose $f(t) = P_A(t) + r_A(t)$ with $r_A(t) \in I_A$ and $g(t) = P_B(t) + r_B(t)$ with $r_B(t) \in I_B$. Then
   $$f(t) g(t) = P_A(t) P_B(t) + P_A(t) r_B(t) + P_B(t) r_A(t) + r_A(t) r_B(t).$$
   - Retained low-order monomials (degrees $0 \le k < N$ univariate; degrees $0, 1, 2$ multivariate) are summed in interval arithmetic and split via `split_coeff`, sweeping all rounding residuals into $I_{\mathrm{rem}}$.
   - Truncated high-order monomials (degrees $N \le k \le 2N - 2$ univariate; degree-3 triples $a \le b \le c$ and degree-4 quadruples $a \le b \le c \le d$ in `MultiCore::mul`) are **grouped by identical monomial** before multiplying by $[0, 1]$ (for even monomials $t^{2k}$, $t_a^4$, $t_a^2 t_b^2$) or $[-1, 1]$ (all others) and sweeping into $I_{\mathrm{rem}}$. Grouping allows cancelling cross-terms to cancel prior to interval bounding while strictly containing every truncated product term.
   - Remainder cross-terms are enclosed by $P_A([-1, 1]^V) I_B + P_B([-1, 1]^V) I_A + I_A I_B$.
4. **Exact 1D diagonal quadratic extremum bounding (`eval_diag_quadratic` and `poly_enclosure`):** For any 1D quadratic $g_i(t_i) = l_i t_i + q_{ii} t_i^2$ on a compact interval $t_i = [\underline{t}, \overline{t}]$, calculus guarantees its global extrema lie in $\{\underline{t}, \overline{t}\} \cup (\{t_i^*\} \cap t_i)$, where $t_i^* = -l_i / (2 q_{ii})$ when $0 \notin q_{ii}$ with value $g_i(t_i^*) = -l_i^2 / (4 q_{ii})$. `eval_diag_quadratic` forms the interval hull of $g_i(\underline{t})$, $g_i(\overline{t})$, and (whenever $0 \notin q_{ii}$ and $t_i^*$ overlaps $t_i$) $-l_i^2 / (4 q_{ii})$, and intersects it with direct interval evaluation $l_i t_i + q_{ii} t_i^2$. In `MultiCore::eval_poly_on_box` (and `TaylorModel::poly_enclosure`), intersecting this bound with bilinearly factored / Horner evaluation and (in `enclosure_subdivided`) the hull over a partition of $[-1, 1]^V$ (up to `MAX_CELLS = 4096`) is strictly sound because the intersection of any two certified enclosures of the same image set is a certified enclosure.
5. **Certified elementary composition (`recip`, `sqrt`, `exp`, `ln`, `sin`, `cos`):** Given $M(t) \in X = M([-1, 1]^V)$, `split_centered` re-centers $M = c_0 + \delta$ around $c_0 = \operatorname{mid}(X)$ strictly in $\mathbb{R}$, with $\delta(t) \in \Delta \subseteq X - c_0$. Let $d = N$ for univariate `TypedTaylorModel<X, Y, N>` and $d = 3$ for 2nd-order `MultiTaylorModel<Y, V>`. Evaluating $\sum_{k=0}^{d-1} A_k \delta^k$ in certified Taylor Model arithmetic (`compose_series` / `compose_quadratic`) preserves inclusion of the polynomial part, while the exact remainder $R_d(\delta)$ is enclosed as follows:
   - **`recip` ($0 \notin X$, bounded):** Exact algebraic geometric identity
     $$\frac{1}{c_0 + \delta} = \sum_{k=0}^{d-1} \frac{(-1)^k \delta^k}{c_0^{k+1}} + \frac{(-1)^d \delta^d}{c_0^d (c_0 + \delta)} \implies R_d \in (-1)^d c_0^{-d} X^{-1} \Delta^d.$$
   - **`sqrt` ($X \subset (0, \infty)$, bounded):** Generalized binomial Taylor theorem around $c_0 > 0$: there exists $\xi$ between $c_0$ and $c_0 + \delta$ (hence $\xi \in X$) with
     $$R_d = \binom{1/2}{d} \xi^{1/2 - d} \delta^d \in \binom{1/2}{d} \sqrt{X}\, X^{-d} \Delta^d \qquad \Bigl(\text{for } d = 3:\; \tfrac{1}{16}\sqrt{X}\, X^{-3} \Delta^3\Bigr).$$
   - **`exp`:** Taylor's theorem gives $R_d = \frac{e^\xi}{d!}\delta^d \in \frac{e^X}{d!}\Delta^d$ ($\xi \in X$).
   - **`ln` ($X \subset (0, \infty)$, bounded):** Integrating the exact geometric identity $\frac{1}{c_0 + s} = \sum_{k=0}^{d-2} \frac{(-1)^k s^k}{c_0^{k+1}} + \frac{(-1)^{d-1} s^{d-1}}{c_0^{d-1}(c_0 + s)}$ from $s = 0$ to $s = \delta$ gives
     $$\ln(c_0 + \delta) = \ln(c_0) + \sum_{k=1}^{d-1} \frac{(-1)^{k-1}\delta^k}{k\, c_0^k} + \frac{(-1)^{d-1}}{c_0^{d-1}} \int_0^\delta \frac{s^{d-1}}{c_0 + s}\,ds.$$
     Since $s^{d-1}$ does not change sign between $0$ and $\delta$, the weighted Mean Value Theorem for integrals guarantees some $\xi$ between $c_0$ and $c_0 + \delta$ ($\xi \in X$) such that
     $$R_d = \frac{(-1)^{d-1}\delta^d}{d\, c_0^{d-1} \xi} \in \frac{(-1)^{d-1}}{d\, c_0^{d-1} X}\,\Delta^d \qquad \Bigl(\text{for } d = 3:\; \tfrac{1}{3} c_0^{-2} X^{-1} \Delta^3\Bigr),$$
     strictly tighter than the naive Lagrange bound $\Delta^d / (d X^d)$.
   - **`sin` / `cos`:** Taylor's theorem with cyclic derivatives $g^{(k)}(c_0)$ yields $R_d = \frac{g^{(d)}(\xi)}{d!}\delta^d \in \frac{g^{(d)}(X)}{d!}\Delta^d$ (for $d = 3$: $-\frac{\cos(X)}{6}\Delta^3$ for `sin` and $+\frac{\sin(X)}{6}\Delta^3$ for `cos`). $\blacksquare$

### 4.2 Exact Dependency Cancellation

**Corollary 4.2 (Exact Self-Subtraction Cancellation).** *For any bounded domain $D$, let $x$ be constructed by `TypedTaylorModel::variable(D)` or `MultiTaylorModel::variable(i, D)`. Then $(x - x).\texttt{enclosure()} = [0, 0]$ identically.*

*Proof.* `variable` sets $c_0 = m$, linear coefficient $r$, all higher coefficients $0$, and $I_{\mathrm{rem}} = [0, 0]$. In `x - x`, every interval difference of identical point intervals satisfies $[m, m] - [m, m] = [0, 0]$ and $[r, r] - [r, r] = [0, 0]$ with zero rounding error in IEEE-754 floating point, so `split_coeff` returns `(0.0, [0, 0])` for every coefficient and $I_{\mathrm{rem}} = [0, 0] - [0, 0] = [0, 0]$. Hence $(x - x).\texttt{enclosure()} = [0, 0]$, completely eliminating the $2r[-1, 1]$ dependency overestimation of naive interval arithmetic. (In `TypedTaylorModel`, combining two models over mismatched active domains falls back conservatively to interval enclosures in `+`/`-`/`*` and returns `Err(EnclosureError::OutsideDomain)` in `try_add`/`try_sub`/`try_mul`/`checked_div`, preventing false cancellation across distinct variables.) $\blacksquare$

---

## 5. JCGM 101:2008 & JCGM 102:2011 GUM Supplement 1/2 Monte Carlo Soundness

**Implementation:** `crates/thaum-uncertainty/src/monte_carlo.rs`.

### 5.1 Deterministic Inverse-CDF Pushforward, Correlated Normal Factorization, and Parallel Bit-Exactness

`McInputSet` represents an input random vector $X \in \mathbb{R}^d$ in canonical SI units as an ordered sequence of independent univariate distributions (`McDistribution`) and correlated multivariate normal blocks (`add_correlated_normal`).

**Proposition 5.1 (Pushforward Correctness and Parallel/Sequential Bit-Exact Invariance).**
1. *(Univariate inverse-CDF pushforward)* *For any uniform random variable $U \sim \operatorname{Unif}(0, 1)$, clamping to $[\texttt{UNIT\_EPS}, 1 - \texttt{UNIT\_EPS}]$ (`UNIT_EPS = 1e-15`) and applying `McDistribution::inverse_cdf_clamped` maps $U$ to exact quantile $X = F^{-1}(U)$ for all six JCGM 101:2008 §6.4 distributions:*
   - *`Normal`, `Rectangular`, `LogNormal`, and `StudentT` (delegating to `quantiles::student_t_inv_cdf` when $\nu = +\infty$ or $\nu \ge \texttt{LARGE\_DOF\_THRESHOLD} = 10^6$);*
   - *`Triangular(a, c, b)` with mode fraction $F_c = \frac{c - a}{b - a}$: $a + \sqrt{p(b - a)(c - a)}$ for $p < F_c$, $b - \sqrt{(1 - p)(b - a)(b - c)}$ for $p \ge F_c$;*
   - *Symmetric `Trapezoidal(a, b, β)` (JCGM 101 §6.4.3, width $w = b - a$, plateau ratio $\beta \in [0, 1]$, ramp probability $p_1 = \frac{1 - \beta}{2(1 + \beta)}$):*
     $$F^{-1}(p) = \begin{cases} a + w\sqrt{\tfrac{1}{2} p(1 - \beta^2)} & p < p_1, \\ \frac{a + b}{2} + \frac{1 + \beta}{2}\, w\,(p - \tfrac{1}{2}) & p_1 \le p \le 1 - p_1, \\ b - w\sqrt{\tfrac{1}{2}(1 - p)(1 - \beta^2)} & p > 1 - p_1. \end{cases}$$
2. *(Correlated multivariate normal pushforward)* *`add_correlated_normal` validates symmetry and positive semidefiniteness via `ValidatedCovariance::validate` (`psd.rs`), computes the lower-triangular Cholesky factor $L$ ($L L^T = C$, zeroing vanishing pivots for rank-deficient PSD matrices via `cholesky_psd_lower`), transforms $d$ independent coordinates into standard normals $z_k = \Phi^{-1}(p_k)$, and computes $x = \mu + L z$ in-place in reverse row order (`for i in (0..dim).rev()`), yielding exact moments $\mathbb{E}[X] = \mu$ and $\operatorname{Cov}(X) = L \mathbb{E}[z z^T] L^T = L I_d L^T = C$.*
3. *(Bit-exact parallel-vs-sequential invariance)* *Across all four `SamplingStrategy` modes (`Sobol` up to `MAX_SOBOL_DIM = 1024`, skipping index 0, default Owen scramble seed `DEFAULT_SCRAMBLE_SEED = 0x5EED_CAFE`; `Halton` up to `MAX_HALTON_DIM = 256`; `LatinHypercube`; and counter-based `PseudoRandom` keyed by `(seed, trial_idx, dim_idx)`), `ExecutionMode::Parallel` (via `cauldrun::WorkScheduler::global().auto().try_for_each_chunk_mut`) and `ExecutionMode::Sequential` produce **bit-for-bit identical** outputs.*

*Proof.*
1. Differentiating each piecewise formula confirms $F(F^{-1}(p)) = p$ identically on $(0, 1)$ (for `Trapezoidal`, the PDF has height $h = \frac{2}{w(1 + \beta)}$ on the central plateau of width $\beta w$ and linear ramps of width $\frac{1 - \beta}{2}w$ and area $\frac{1}{2} h \cdot \frac{1 - \beta}{2}w = \frac{1 - \beta}{2(1 + \beta)} = p_1$; integrating the left ramp gives $F(a + t) = \frac{2 t^2}{w^2(1 - \beta^2)}$, whose exact inverse is $t = w\sqrt{\frac{1}{2}p(1 - \beta^2)}$).
2. Reverse row-order evaluation reads only $z_j$ for $j \le i$ before overwriting slot $i$, computing $x_i = \mu_i + \sum_{j=0}^i L_{ij} z_j$ with zero heap allocation and exact covariance $L L^T = C$.
3. `evaluate_univariate_batch` and `evaluate_multivariate_batch` partition the pre-sized output buffer into disjoint contiguous chunks of `chunk_trials = (trials / 32).clamp(128, 4096)` trials. Each worker calls `SamplingPlan::chunk_sampler(chunk_start)`, seeking directly to exact global trial index `chunk_start` (`sobol.seek(start_index + chunk_start)`, `halton.skip(offset + chunk_start)`, LHS row slice `chunk_start`, or counter `offset + chunk_start`). Every trial $r \in \{0, \dots, M - 1\}$ therefore evaluates the exact same $(u^{(r)}, x^{(r)}, y^{(r)})$ and writes to the fixed index $r$. Because all downstream reductions (Neumaier-compensated `mean_and_sum_sq_dev`, `multivariate_moments`, and deterministic `sort_unstable_by(f64::total_cmp)`) execute sequentially on the indexed array after parallel evaluation completes, thread scheduling cannot alter a single output bit. $\blacksquare$

### 5.2 Optimality of the $O(M)$ Sliding-Window Shortest $100p\%$ Coverage Interval

**Theorem 5.2 (JCGM 101:2008 §7.7.4 Shortest Coverage Interval Optimality).** *Let $y_{(0)} \le y_{(1)} \le \cdots \le y_{(M-1)}$ be $M \ge 2$ simulated outputs sorted by `f64::total_cmp`, let $p \in (0, 1)$, and set $q := \operatorname{clamp}(\operatorname{round}(p M),\, 1,\, M - 1)$ and $r_{\max} := M - 1 - q$ (`batch_summary_si`). Then the linear-time sliding-window scan*

$$r^* := \arg\min_{0 \le r \le r_{\max}} \bigl(y_{(r + q)} - y_{(r)}\bigr)$$

*computes the exact globally shortest closed interval $[a, b] \subset \mathbb{R}$ spanning $q + 1$ order statistics (empirical probability step $q / M \approx p$), and satisfies $\texttt{shortest\_width()} \le \texttt{symmetric\_width()}$.*

*Proof.* Let $[a, b] \subset \mathbb{R}$ be any closed interval containing at least $q + 1$ sample indices from $\{0, \dots, M - 1\}$. Let $r := \min\{i : y_{(i)} \in [a, b]\}$ and $s := \max\{i : y_{(i)} \in [a, b]\}$. Because the sample is sorted, all indices $\{r, r+1, \dots, s\}$ lie in $[a, b]$ and $s - r \ge q$, so $r \le s - q \le M - 1 - q = r_{\max}$ and

$$a \le y_{(r)} \le y_{(r + q)} \le y_{(s)} \le b \implies b - a \ge y_{(r + q)} - y_{(r)} \ge y_{(r^* + q)} - y_{(r^*)}.$$

Thus the continuous global infimum over all intervals covering $q + 1$ samples is attained within the finite candidate set $\{[y_{(r)}, y_{(r+q)}] : 0 \le r \le r_{\max}\}$ of size $r_{\max} + 1 \le M$, which `batch_summary_si` exhaustively minimizes in $O(M)$ time. Since the probabilistically symmetric interval ($r_{\mathrm{sym}} = \lfloor r_{\max} / 2 \rfloor$, JCGM 101 §7.7.2) is one element of this candidate set, $y_{(r^* + q)} - y_{(r^*)} \le y_{(r_{\mathrm{sym}} + q)} - y_{(r_{\mathrm{sym}})}$ holds unconditionally. $\blacksquare$

### 5.3 JCGM 101:2008 §7.9 Adaptive Tolerance Stopping Rule

In `adaptive_monte_carlo`, disjoint batches $b = 1, \dots, h$ of size $M_{\mathrm{batch}} \ge 100$ (`AdaptiveConfig::batch_size`) are evaluated up to `max_batches >= 2`. Each batch's $(n_b, \bar{y}_b, S_b)$ is merged into the running pooled mean and sum of squared deviations via Chan's exact parallel-variance identity:

$$\Delta = \bar{y}_b - \bar{y}_a, \qquad \bar{y}_{ab} = \bar{y}_a + \Delta \frac{n_b}{n_a + n_b}, \qquad S_{ab} = S_a + S_b + \Delta^2 \frac{n_a n_b}{n_a + n_b},$$

giving the exact pooled standard uncertainty $u_{\mathrm{pooled}} = \sqrt{S_{\mathrm{pooled}} / (h M_{\mathrm{batch}} - 1)}$ without rescanning prior batches.

**Proposition 5.3 (JCGM 101 §7.9 Numerical Tolerance and Stopping Soundness).** *Let $u_{\mathrm{pooled}} > 0$ be represented to $n_{\mathrm{dig}} \in \{1, \dots, 6\}$ significant decimal digits as $c \cdot 10^l$ with $10^{n_{\mathrm{dig}}-1} \le c < 10^{n_{\mathrm{dig}}}$ (where `jcgm_numerical_tolerance` increments $l \leftarrow l + 1$ if rounding carries $c$ to $10^{n_{\mathrm{dig}}}$), defining the JCGM 101 §7.9.2 half-last-digit numerical tolerance*

$$\delta := \frac{1}{2} \cdot 10^l.$$

*For each of the four batch summary sequences $z \in \{\bar{y}, u(y), y_{\mathrm{low}}, y_{\mathrm{high}}\}$ across $h \ge 2$ disjoint batches, `standard_error_of_mean` computes*

$$s_z = \sqrt{\frac{1}{h(h - 1)} \sum_{b=1}^h (z_b - \bar{z})^2}.$$

*Stopping once $\max_z (2 s_z) < \delta$ (or $= 0$ when $\delta = 0$) enforces the JCGM 101 §7.9.4 criterion that the $\approx 95\%$ Monte Carlo estimation half-width of the pooled mean, standard uncertainty, and both symmetric coverage endpoints is strictly smaller than half a unit in the $n_{\mathrm{dig}}$-th significant decimal place of $u(y)$, after which `adaptive_monte_carlo` computes the final `MonteCarloReport<Q>` from all $h \cdot M_{\mathrm{batch}}$ pooled trials.* $\blacksquare$

### 5.4 JCGM 102:2011 §7.7.2 Ellipsoidal & §7.7.3 Hyper-Rectangular Simultaneous Coverage

For an $m$-output model (`multivariate_monte_carlo`, $M > m$), `multivariate_moments` computes the Neumaier-compensated sample mean $\bar{y} \in \mathbb{R}^m$, symmetric sample covariance $C_y = \frac{1}{M - 1}\sum_{r=1}^M (y^{(r)} - \bar{y})(y^{(r)} - \bar{y})^T$, marginal standard uncertainties $u_j = \sqrt{(C_y)_{jj}}$, and Pearson correlation matrix $R_{ij} = (C_y)_{ij} / (u_i u_j)$. To avoid ill-conditioning when output coordinates carry disparate SI scales (e.g., $\mathrm{pF}$ alongside $\mathrm{M}\Omega$), `invert_spd_covariance` factors $C_y = D R D$ with $D = \operatorname{diag}(u_1, \dots, u_m)$ and Cholesky-factors the dimensionless correlation matrix $R = L_R L_R^T$ (rejecting singular covariance whenever a diagonal pivot $\le \texttt{CHOLESKY\_REL\_TOL} = 10^{-14}$), assembling $C_y^{-1} = D^{-1} L_R^{-T} L_R^{-1} D^{-1}$.

**Theorem 5.4 (JCGM 102:2011 Exact Empirical Coverage and Transformation Invariance).** *Set $q_{\mathrm{count}} := \operatorname{clamp}(\operatorname{round}(p M),\, 1,\, M)$.*
1. *(Ellipsoidal region — JCGM 102 §7.7.2)* *Let $d_r^2 := (y^{(r)} - \bar{y})^T C_y^{-1} (y^{(r)} - \bar{y}) \ge 0$ (`EllipsoidalRegion::mahalanobis_squared_si`), sorted as $d_{(0)}^2 \le \cdots \le d_{(M-1)}^2$, and set $k_p^2 := d_{(q_{\mathrm{count}} - 1)}^2$. Then the region*
   $$\mathcal{E}_p := \bigl\{ y \in \mathbb{R}^m : (y - \bar{y})^T C_y^{-1} (y - \bar{y}) \le k_p^2 \bigr\}$$
   *is strictly invariant under arbitrary invertible affine reparameterizations $y \mapsto A y + b$ ($A \in \mathrm{GL}(m, \mathbb{R})$) and achieves exact empirical simultaneous coverage*
   $$\texttt{empirical\_ellipsoidal\_coverage} = \frac{1}{M}\,\#\bigl\{r : y^{(r)} \in \mathcal{E}_p\bigr\} \ge \frac{q_{\mathrm{count}}}{M},$$
   *with exact equality $q_{\mathrm{count}} / M$ (within $\frac{1}{2M}$ of $p$) whenever there are no ties at $d_{(q_{\mathrm{count}} - 1)}^2$.*
2. *($L_\infty$ hyper-rectangular region — JCGM 102 §7.7.3)* *Let $\ell_r := \max_{1 \le j \le m} |y_j^{(r)} - \bar{y}_j| / u_j$, sorted as $\ell_{(0)} \le \cdots \le \ell_{(M-1)}$, and set $k_{\mathrm{rect}} := \ell_{(q_{\mathrm{count}} - 1)}$. Then the region*
   $$\mathcal{R}_p := \prod_{j=1}^m \bigl[\bar{y}_j - k_{\mathrm{rect}}\, u_j,\; \bar{y}_j + k_{\mathrm{rect}}\, u_j\bigr]$$
   *is strictly invariant under arbitrary positive diagonal rescalings and shifts $y_j \mapsto s_j y_j + b_j$ ($s_j > 0$, i.e., arbitrary unit changes per output coordinate) and satisfies (in exact real arithmetic)*
   $$y \in \mathcal{R}_p \iff \max_{1 \le j \le m} \frac{|y_j - \bar{y}_j|}{u_j} \le k_{\mathrm{rect}},$$
   *achieving exact empirical simultaneous coverage $\ge q_{\mathrm{count}} / M$ across all $m$ output coordinates simultaneously.*

*Proof.*
**1. Coverage count:** In any non-decreasing sorted sequence $z_{(0)} \le z_{(1)} \le \cdots \le z_{(M-1)}$, every index $0 \le i \le q_{\mathrm{count}} - 1$ satisfies $z_{(i)} \le z_{(q_{\mathrm{count}} - 1)}$. Therefore at least $q_{\mathrm{count}}$ trials satisfy $d_r^2 \le k_p^2$ (and strictly more only if boundary ties $d_{(i)}^2 = k_p^2$ exist for $i \ge q_{\mathrm{count}}$), yielding `#inside / M >= q_count / M`. Identically, at least $q_{\mathrm{count}}$ trials satisfy $\ell_r \le k_{\mathrm{rect}}$, which is equivalent to $|y_j^{(r)} - \bar{y}_j| \le k_{\mathrm{rect}} u_j$ for all $j \in \{1, \dots, m\}$, i.e. $y^{(r)} \in \mathcal{R}_p$.

**2. Transformation invariances:**
- Under $y' = A y + b$ ($A \in \mathrm{GL}(m, \mathbb{R})$), $\bar{y}' = A\bar{y} + b$ and $C_{y'} = A C_y A^T$, so
  $$(y' - \bar{y}')^T C_{y'}^{-1} (y' - \bar{y}') = (y - \bar{y})^T A^T (A^{-T} C_y^{-1} A^{-1}) A (y - \bar{y}) = (y - \bar{y})^T C_y^{-1} (y - \bar{y}),$$
  leaving every $d_r^2$ and $k_p^2$ unchanged and mapping $\mathcal{E}_p \mapsto A\mathcal{E}_p + b$ identically.
- Under $y'_j = s_j y_j + b_j$ ($s_j > 0$), $\bar{y}'_j = s_j \bar{y}_j + b_j$ and $u'_j = s_j u_j$, so $|y'_j - \bar{y}'_j| / u'_j = |y_j - \bar{y}_j| / u_j$ for every $j$, leaving every $\ell_r$ and $k_{\mathrm{rect}}$ unchanged and scaling every half-width by $s_j$. $\blacksquare$

---

## 6. Verification Cross-References

| Theorem / Invariant | Verification Artifact | Scope Covered |
| :--- | :--- | :--- |
| $P_1$ tetrahedral/triangular gradients, divergence, curl, `SimplicialComplex` exact de Rham complex ($d_1 d_0 = 0$, $d_2 d_1 = 0$), staggered Yee `grad_staggered` / `curl_staggered` / `div_staggered`, unit & frame compile-fail checks | `crates/thaum-mesh/src/lib.rs`, `tests/compile_fail/safety_matrix.md` (§9) | Linear field exactness, machine-precision de Rham annihilation on unstructured conforming tets and 3D Yee grids, static `ElectricFieldStrength` / `CurrentDensity` / frame checks |
| `RigidTransform3::exp` / `log`, `so3_bch` / `se3_bch`, `SpatialForce::power` transport invariance, `DualQuaternion` homomorphism & ScLERP, `So3CubicSpline` / `Se3CubicSpline` $C^2$ continuity, `FrameTree` cycle rejection & LCA exactness | `crates/thaum-geometry/src/lib.rs`, `tests/compile_fail/safety_matrix.md` (§8) | Small-angle & $\theta = \pi$ round-trips, adjoint/coadjoint power conservation, geodesic equivalence, knot continuity, cycle rejection, static frame-mismatch rejection |
| `TypedReverseTape`, `RevQuantity`, `ReverseWorkspace`, `gradient_reverse`, `gradient_reverse_dynamic` | `crates/thaum-autodiff/src/reverse.rs`, `tests/compile_fail/safety_matrix.md` (§10) | Forward-vs-reverse gradient parity, dimensional homogeneity, zero-warm-allocation reuse, `#![no_std]` scratch safety, static kind isolation |
| `TypedTaylorModel<X, Y, N>`, `MultiTaylorModel<Y, V>`, `MultiTaylorDomain<F, V>` | `crates/thaum-interval/src/taylor_model.rs`, `tests/compile_fail/safety_matrix.md` (§10) | Outward inclusion across polynomial/rational/elementary compositions, exact dependency cancellation ($x - x = [0, 0]$), worst-case corner analysis, static kind isolation |
| JCGM 101:2008 & JCGM 102:2011 `monte_carlo`, `adaptive_monte_carlo`, `multivariate_monte_carlo` | `crates/thaum-uncertainty/src/monte_carlo.rs` | Inverse-CDF pushforward across all 6 distributions, correlated-normal Cholesky pushforward, parallel/sequential bit-exactness, shortest-interval optimality, adaptive §7.9 convergence, §7.7.2/§7.7.3 simultaneous coverage |
| Core `Dimension` abelian group laws, `SiPrefix` exact power-of-10 symmetry, `Temperature` affine torsor laws, `AbsolutePressure` non-negativity, `DynQuantity` runtime dimension safety | `crates/thaum-core/src/kani_proofs.rs` | Bounded formal verification harnesses (`#[cfg(kani)]`) |
