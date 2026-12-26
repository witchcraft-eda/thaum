# Pure-Rust 2D CDT & 3D Meshing, `H(curl)`/`H(div)` Finite Elements, Causal Material Laws, and Typed Dimensional Expressions

This note formalizes the mathematical theorems, algebraic invariants, and verification gates implemented across `thaum-mesh::generate`, `thaum-mesh::fem`, `thaum-materials`, and `thaum-expr`:

1. **Pure-Rust 2D CDT, 3D Bowyer–Watson Tetrahedralization & Rivara Refinement (`thaum-mesh::generate`)**: exact Shewchuk expansion predicate sign soundness (`orient2d_exact`, `incircle2d_exact`, `orient3d_exact`, `insphere3d_exact`), star-shaped Bowyer–Watson cavity preservation and Van Oosterom–Strackee solid-angle interior classification (`tetrahedralize_surface_plc_3d`), volume-preserving sliver exudation (`exude_slivers_3d`), and strictly acyclic terminal-edge Rivara–Plaza star bisection (`refine_triangles_rivara`, `refine_tetrahedra_rivara`).
2. **Discrete Exterior Calculus & 3D `H^1` / `H(curl)` / `H(div)` Finite Elements (`thaum-mesh::fem`)**: exact 14-point positive-weight degree-5 symmetric tetrahedral quadrature (`tet_quadrature_rule`), global tangential and normal conformity of 1st- and 2nd-order Nédélec (`NedelecOrder::{First, Second}`) and Raviart–Thomas (`RT_0`) bases, exact commuting discrete de Rham sequence ($C G = 0$, $D C = 0$, $K_{\mathrm{curl}}^{(1)} G_1 = 0$, $K_{\mathrm{curl}}^{(2)} G_2 = 0$, $K_{\mathrm{div}} C = 0$), Hiptmair–Xu `AMS` constant-vector reproduction (`build_ams_operator_data`), optimal $O(h^p)$ convergence, and spurious-mode-free 3D PEC Maxwell cavity eigenmodes.
3. **Causal Foundry & Board Material Laws (`thaum-materials`)**: Matthiessen + RRR cryogenic freeze-out positivity (`ConductorModel`), Huray snowball & Hammerstad–Jensen causal surface impedance (`SurfaceRoughnessModel`), exact closed-form calibration and Kramers–Kronig Hilbert-transform passivity of the wideband **Djordjevic–Sarkar** dielectric law (`DjordjevicSarkarDielectric`), and Si/SiGe/GaN phonon thermal bowing and Varshni bandgap differentiation (`SemiconductorMaterial`).
4. **Compiled Dimensional Expressions, STL Quantitative Robustness & Exact Buckingham $\Pi$ (`thaum-expr`)**: parse-time dimensional type soundness (`TypedExpr::compile`), algebraic simplification and exact symbolic differentiation equivalence with `TypedReverseTape` reverse-mode AD (`TypedExpr::differentiate`), Signal Temporal Logic quantitative robustness soundness and De Morgan / temporal duality (`StlFormula`), and exact `i128` rational Gauss–Jordan nullspace certification for automatic Buckingham $\Pi$ scaling laws (`solve_buckingham_pi`, `solve_buckingham_pi_with_repeating`).

All symbol names, equations, tolerances, and file paths match the codebase verbatim.

---

## 1. Pure-Rust 2D CDT, 3D Tetrahedralization & Rivara Refinement

**Implementation:** `crates/thaum-mesh/src/generate/{predicates.rs, cdt2d.rs, tet3d.rs, refine.rs}`.

### 1.1 Exact Adaptive Shewchuk Expansion Predicates

**Theorem 1.1 (Exact-Sign Geometric Predicate Soundness).** *For all finite IEEE-754 binary64 coordinates `a, b, c, d, e`, `orient2d_exact`, `incircle2d_exact`, `orient3d_exact`, and `insphere3d_exact` return a finite floating-point number whose sign (`< 0`, `== 0`, or `> 0`) matches the exact real-arithmetic determinant identically:*
1. *$\operatorname{orient2d}(a, b, c) = \det([b - a, c - a]) > 0$ iff $(a, b, c)$ is strictly counter-clockwise.*
2. *$\operatorname{orient3d}(a, b, c, d) = \det([b - a, c - a, d - a]) = 6 V^{\text{signed}}(a, b, c, d) > 0$ iff $[a, b, c, d]$ has strictly positive right-handed Jacobian volume.*
3. *For positively oriented $[a, b, c, d]$ ($\operatorname{orient3d} > 0$), writing $D = \det[a - e, b - e, c - e, d - e; \|p_i - e\|^2]$, we have*
   $$\operatorname{insphere3d}(a, b, c, d, e) = -D = (R^2 - \|e - c_{\text{circ}}\|^2)\,\operatorname{orient3d}(a, b, c, d),$$
   *which is strictly positive iff $e$ lies strictly inside the circumsphere of $[a, b, c, d]$.*

*Proof.* Each predicate first evaluates a fast IEEE-754 determinant `det` alongside a conservative error filter `C * permanent` (where `C` strictly dominates Shewchuk's exact forward-error constant for `u = 2^-53`). Whenever `|det| > C * permanent`, the rounding error is strictly smaller than `|det|`, so the floating-point sign is provably exact. Otherwise the routine evaluates every difference, product, and sum using Knuth's error-free `two_sum`/`two_diff` and FMA-backed `two_prod(a, b) = (a * b, mul_add(a, b, -(a * b)))` inside Shewchuk non-overlapping expansions (`grow_expansion`, `scale_expansion`, `expansion_sum`, `expansion_diff`). Because the non-overlapping invariant forces the magnitude of all lower-order components combined to be strictly less than half the ULP of the most significant non-zero component, `expansion_estimate` (returning the last non-zero term) has the mathematically exact sign of the full polynomial determinant. In `insphere3d_exact`, subtracting the circumcenter $c_{\text{circ}}$ from rows and expanding $\|p_i - e\|^2 = (R^2 - \|e - c_{\text{circ}}\|^2) - 2(p_i - e) \cdot (e - c_{\text{circ}})$ eliminates the linear column combination, leaving $-D = (R^2 - \|e - c_{\text{circ}}\|^2)\,\operatorname{orient3d}(a, b, c, d)$. $\blacksquare$

### 1.2 Conforming 2D CDT, 3D PLC Boundary Recovery, and Sliver Exudation

**Proposition 1.2 (PSLG Planarization, Solid-Angle Filtering & Volume-Preserving Sliver Exudation).**
1. *(2D CDT)* *`triangulate_cdt_2d` preprocesses arbitrary outer polygons, inner holes, and crossing internal constrained segments into a crossing-free PSLG, inserts vertices via exact-predicate Bowyer–Watson, recovers every constrained edge by cavity ear-clipping + Lawson Delaunay flips on unconstrained convex quads, and optionally applies Ruppert refinement bounded by `max_steiner_points` and `min_feature_len`, guaranteeing strictly positive CCW triangles (`inverted_count == 0`) and exact area preservation.*
2. *(3D PLC & Multi-Layer PDK Stacks)* *`tetrahedralize_surface_plc_3d` enforces star-shaped 3D Bowyer–Watson cavities (all cavity boundary faces satisfy $\operatorname{orient3d}(f_0, f_1, f_2, p) > 0$), recovers every missing boundary edge/face via 2-3 / 3-2 bistellar flips and edge-midpoint Steiner splits, and classifies strictly interior tetrahedra via the exact Van Oosterom–Strackee closed-surface solid-angle winding number $\frac{1}{4\pi} \sum_{f \in \partial\Omega} \Omega_f(c_K) > \frac{1}{2}$ (free of ray-edge grazing defects on non-convex domains). For multi-layer PDK stacks (`mesh_pdk_layer_stack_3d`), planar overlay CDT + Dompierre global-index 3-tet extrusion yields a globally conforming watertight multi-material mesh ($\chi = 2$).*
3. *(Sliver Exudation)* *`exude_slivers_3d` freezes all exterior boundary vertices and all inter-region interface faces/vertices, applying only strictly positive-Jacobian 2-3 face flips, 3-2 edge flips, and max-min dihedral interior vertex relocations that strictly increase the worst incident dihedral angle while preserving exact total physical volume and boundary topology.*

### 1.3 Acyclic Rivara–Plaza Terminal Longest-Edge Star Bisection

**Theorem 1.3 (Exact Conformity, Exact Half-Volume, Orientation Preservation, and Finite Termination of 3D Rivara–Plaza Refinement).** *Let $\mathcal{M}$ be a conforming right-handed tetrahedral mesh and order undirected edges by the strict total order `compare_edge_length_tiebreak` on `(canonical_edge_len_sq(pts, u, v), canonical_edge(u, v))`.*
1. *(Finite acyclic LEPP termination)* *Starting from any tetrahedron $K_0$, walking from $K$ to any star neighbor across $K$'s longest edge whose own longest edge is strictly larger strictly increases the total edge key on a finite edge set, hence reaches a **terminal edge** $e^* = (u, v)$ (longest edge of every tet in its star) in finitely many hops.*
2. *(Zero hanging nodes & exact positive half-volume)* *Inserting exact midpoint $m = \frac{1}{2}(p_u + p_v)$ and splitting every tetrahedron $K = [v_0, v_1, v_2, v_3]$ in the edge star of $e^*$ into two children — child 1 replacing slot $v$ with $m$, child 2 replacing slot $u$ with $m$ — produces a **100% conforming** mesh with zero hanging nodes, exact positive orientation, and exact half volume:*
   $$V^{\text{signed}}(K_1) = V^{\text{signed}}(K_2) = \frac{1}{2} V^{\text{signed}}(K) > 0.$$

*Proof.*
**1.** `canonical_edge_len_sq` always evaluates $\|p_{\max(u,v)} - p_{\min(u,v)}\|^2$ in canonical endpoint order, so every adjacent cell computes bit-identical IEEE-754 keys. `total_cmp` combined with lexicographic `[min(u,v), max(u,v)]` defines a strict total order on the finite edge set $E$. Each LEPP transition moves to an edge strictly larger in this order; therefore no edge can repeat and a terminal edge exists in $\le |E|$ steps.

**2.** Every face of a star tetrahedron $K$ that contains $e^*$ is shared by at most two tetrahedra, both of which belong to the star of $e^*$ and split that face identically along $m$ into $(u, m, w)$ and $(m, v, w)$; faces of $K$ not containing $e^*$ remain unmodified; and the newly introduced interior face $(m, w, z)$ is shared solely by $K_1$ and $K_2$. Boundary triangles containing $e^*$ split identically into two outward-oriented boundary triangles preserving `BoundaryTag`. By multilinearity of the $4 \times 4$ homogeneous determinant, replacing row $v$ by $\frac{1}{2}(\text{row}_u + \text{row}_v)$ yields $\frac{1}{2}\det(\dots, \text{row}_u, \dots, \text{row}_u) + \frac{1}{2}\det(\dots, \text{row}_u, \dots, \text{row}_v) = \frac{1}{2}\det = 3 V^{\text{signed}}(K) > 0$, and identically for child 2 replacing row $u$. $\blacksquare$

---

## 2. Discrete Exterior Calculus & 3D `H^1` / `H(curl)` / `H(div)` Finite Elements

**Implementation:** `crates/thaum-mesh/src/fem/{basis.rs, sparse.rs, assemble.rs}`.

### 2.1 Exact Quadrature and Global `H^1` / `H(curl)` / `H(div)` Conformity

`tet_quadrature_rule` provides exact symmetric positive-weight tetrahedral quadrature rules up to degree 5 (1-point `Order1`, 4-point Hammer–Stroud `Order2`, and 14-point strictly-positive-weight Keast / Shunn–Ham `Order4`/`Order5`), verified against the exact analytical simplex monomial integral `simplex_monomial_integral`:

$$\int_K \lambda_0^a \lambda_1^b \lambda_2^c \lambda_3^d\, dV = 6 V_K \frac{a!\,b!\,c!\,d!}{(a + b + c + d + 3)!}.$$

Global conformity across shared interior edges and faces is enforced by canonical global vertex indexing:
- **1st-order Nédélec (`NedelecOrder::First`, 6 DOFs/tet)**: on edge $e = (i, j)$ oriented globally with $v_i < v_j$, $\mathbf{W}_{ij} = \lambda_i \nabla\lambda_j - \lambda_j \nabla\lambda_i$ has unit circulation $\int_e \mathbf{W}_{ij} \cdot d\mathbf{l} = 1$ and constant curl $\nabla \times \mathbf{W}_{ij} = 2 \nabla\lambda_i \times \nabla\lambda_j$.
- **2nd-order Nédélec (`NedelecOrder::Second`, 20 DOFs/tet)**: augments the 6 Whitney edge forms with 6 symmetric curl-free edge gradients $\mathbf{N}^{(1)}_{ij} = \nabla(\lambda_i \lambda_j) = \lambda_i \nabla\lambda_j + \lambda_j \nabla\lambda_i$ and 8 face bubbles $\lambda_a(\lambda_b \nabla\lambda_c - \lambda_c \nabla\lambda_b)$, $\lambda_b(\lambda_c \nabla\lambda_a - \lambda_a \nabla\lambda_c)$ indexed by each face's canonically sorted vertices $v_a < v_b < v_c$. On every other face of $K$, each bubble is either identically zero or purely normal to that face, guaranteeing zero tangential jump across every inter-element face.
- **Raviart–Thomas (`RT_0`, 4 DOFs/tet)**: on face $f$ opposite vertex $p_f$ with outward sign $\sigma_{K, f} = +1$ iff $\operatorname{orient3d}(f_a, f_b, f_c, p_f) < 0$, $\mathbf{\Phi}_{K, f}(\mathbf{x}) = \frac{\sigma_{K, f}}{3 V_K}(\mathbf{x} - p_f)$ has exact unit normal flux $\int_f \mathbf{\Phi}_{K, f} \cdot \mathbf{n}_{\text{canonical}}\, dA = 1$, zero normal flux on the other three faces, and constant divergence $\nabla \cdot \mathbf{\Phi}_{K, f} = \sigma_{K, f} / V_K$.

### 2.2 Exact Commuting Discrete de Rham Complex, Hiptmair–Xu `AMS`, and Spurious-Mode-Free Cavities

**Theorem 2.1 (Exact de Rham Commutativity for 1st- and 2nd-Order Nédélec, Hiptmair–Xu Constant Reproduction, and Spurious-Mode-Free Eigenvalues).** *Let $\mathcal{C}$ be a conforming 3D tetrahedral [`SimplicialComplex`] and let `AmsOperatorData` (`G`, `C`, `D`, `Π_x`, `Π_y`, `Π_z`) be produced by `build_ams_operator_data`:*
1. *(Exact topological sequence)* *$C G_1 = 0$ and $D C = 0$ identically.*
2. *(Exact 1st- and 2nd-order FEM kernel inclusion)* *For `NedelecOrder::First`, $\nabla(H^1(P_1)) = \operatorname{im}(G_1)$ satisfies $K_{\mathrm{curl}}^{(1)} G_1 = 0$. For `NedelecOrder::Second`, the hierarchical gradient matrix $G_2$ defined per canonical edge $e = [u, v]$ by*
   $$(G_2 \phi)_e = \phi_v - \phi_u, \qquad (G_2 \phi)_{|E| + e} = -2\phi_u - 2\phi_v + 4\phi_{e}^{\text{mid}}, \qquad (G_2 \phi)_{\text{face}} = 0$$
   *satisfies $\nabla \phi = \sum_i (G_2 \phi)_i \mathbf{N}_i$ pointwise on every tetrahedron, hence $K_{\mathrm{curl}}^{(2)} G_2 = 0$ to machine precision.*
3. *(Exact discrete `div(curl(E)) = 0`)* *Because $\nabla \times \mathbf{W}_e = \sum_f C_{f, e} \mathbf{\Phi}_f$ pointwise on every tetrahedron, the assembled `RT_0` divergence matrix satisfies $K_{\mathrm{div}} C = 0$ to machine precision.*
4. *(Hiptmair–Xu `AMS` constant-vector reproduction)* *For any constant vector $\mathbf{E}_0 = (E_x, E_y, E_z) \in \mathbb{R}^3$, the prolonged edge vector $c = \Pi_x (E_x \mathbf{1}) + \Pi_y (E_y \mathbf{1}) + \Pi_z (E_z \mathbf{1})$ with $(\Pi_\alpha)_{e, u} = (\Pi_\alpha)_{e, v} = \frac{1}{2}(x_{v, \alpha} - x_{u, \alpha})$ reproduces $\sum_e c_e \mathbf{W}_e(\mathbf{x}) \equiv \mathbf{E}_0$ identically at every point $\mathbf{x}$.*
5. *(Spurious-mode-free PEC Maxwell cavity)* *On a simply connected PEC cavity with $n_{\text{int}}$ interior vertices, the generalized eigenproblem $K_{\mathrm{curl}, \text{int}} \mathbf{x} = k^2 M_{\text{edge}, \text{int}} \mathbf{x}$ has exact zero-eigenvalue kernel dimension $\dim\ker(K_{\mathrm{curl}, \text{int}}) = n_{\text{int}}$ (spanned strictly by $G_{1, \text{int}}$), every non-zero physical eigenmode satisfies weak divergence-free orthogonality $G_{1, \text{int}}^T M_{\text{edge}, \text{int}} \mathbf{x} = 0$ and strong $D C \mathbf{x}_{\text{full}} = 0$, and no spurious eigenvalues pollute the spectrum below the fundamental cavity resonance $k^2 = 2\pi^2$.*

*Proof.*
**Part 2:** On any tetrahedron $K$, each $P_2$ vertex basis satisfies $\phi_v = \lambda_v(2\lambda_v - 1) = \lambda_v - 2\lambda_v(1 - \lambda_v) = \lambda_v - 2\sum_{w \neq v} \lambda_v\lambda_w$, while each $P_2$ edge basis satisfies $\phi_{pq} = 4\lambda_p\lambda_q$. Taking exact gradients yields $\nabla\phi_v = \nabla\lambda_v - 2\sum_{e \ni v} \mathbf{N}^{(1)}_e$ and $\nabla\phi_e = 4 \mathbf{N}^{(1)}_e$. Since $\nabla\lambda_v = \sum_{e=(u,w)} (G_1)_{e, v} \mathbf{N}^{(0)}_e$ pointwise by $\sum_i \lambda_i = 1$ and $\sum_i \nabla\lambda_i = \mathbf{0}$, substituting into $\nabla\bigl(\sum_v \phi_v \phi^{\text{vert}}_v + \sum_e \phi_e^{\text{mid}} \phi^{\text{edge}}_e\bigr)$ produces the exact coefficients of $G_2$. Because $\nabla \times (\nabla \phi) \equiv \mathbf{0}$, every column of $G_2$ represents a curl-free field in $N_1^{(2)}$, so $K_{\mathrm{curl}}^{(2)} G_2 = 0$.

**Part 4:** On each edge $e = [u, v]$, $c_e = \mathbf{E}_0 \cdot (p_v - p_u) = \phi(p_v) - \phi(p_u)$ for the affine scalar potential $\phi(\mathbf{x}) = \mathbf{E}_0 \cdot \mathbf{x}$. By Part 2 for $P_1$, $\sum_e c_e \mathbf{W}_e(\mathbf{x}) = \nabla\phi(\mathbf{x}) = \mathbf{E}_0$ identically.

**Part 5:** Because $M_{\text{edge}, \text{int}}$ is SPD and $K_{\mathrm{curl}, \text{int}} G_{1, \text{int}} = 0$, every generalized eigenvector $\mathbf{x}$ with eigenvalue $k^2 > 0$ satisfies $k^2 G_{1, \text{int}}^T M_{\text{edge}, \text{int}} \mathbf{x} = G_{1, \text{int}}^T K_{\mathrm{curl}, \text{int}} \mathbf{x} = (K_{\mathrm{curl}, \text{int}} G_{1, \text{int}})^T \mathbf{x} = 0$, hence $G_{1, \text{int}}^T M_{\text{edge}, \text{int}} \mathbf{x} = 0$. By exactness of the de Rham complex on a contractible domain ($H^1(\Omega) = 0$), $\ker(\nabla \times) = \operatorname{im}(G_{1, \text{int}})$ has exact dimension $n_{\text{int}}$, eliminating all spurious gradient modes from the physical spectrum. Verified in `crates/thaum-mesh/tests/fem_de_rham_and_maxwell.rs` across `H^1` (`P1` $O(h^2)/O(h^1)$, `P2` $O(h^3)/O(h^2)$), `H(curl)` (`NedelecOrder::First` $O(h^1)$, `NedelecOrder::Second` $O(h^2)$), `H(div)` (`RT_0` $O(h^1)$), and the 3D PEC unit-cube cavity ($n_{\text{int}} = 8$, fundamental triplet near $2\pi^2 \approx 19.7392$). $\blacksquare$

---

## 3. Causal Foundry & Board Material Laws (`thaum-materials`)

**Implementation:** `crates/thaum-materials/src/{conductors.rs, dielectrics.rs, semiconductors.rs}`.

### 3.1 Matthiessen + RRR Conductors and Causal Surface Roughness

`ConductorModel::resistivity(T)` enforces Matthiessen's rule $\rho(T) = \rho_{\text{res}} + (\rho_{\text{ref}} - \rho_{\text{res}}) f_{\text{ph}}(T)$ with positive cryogenic residual floor $\rho_{\text{res}} = \rho_{\text{ref}} / \mathrm{RRR} > 0$, exact reference calibration $\rho(T_{\text{ref}}) = \rho_{\text{ref}}$, exact room-temperature linear TCR slope $\frac{1}{\rho_{\text{ref}}} \frac{d\rho}{dT}\big|_{T_{\text{ref}}} = \alpha_{\text{TCR}}$, and strictly monotone $T^5$ Bloch–Grüneisen-consistent freeze-out as $T \to 0\,\mathrm{K}$. Skin depth $\delta = \sqrt{\rho(T) / (\pi f \mu_0 \mu_r)}$ and smooth surface impedance $Z_{s,0} = (1 + j)\rho(T)/\delta$ feed `SurfaceRoughnessModel`:
- **Hammerstad–Jensen**: $K_{\text{SR}}(\delta) = 1 + \frac{2}{\pi}\arctan\!\bigl(1.4 (R_q / \delta)^2\bigr) \in [1, 2)$, strictly increasing with $R_q / \delta$.
- **Huray Snowball & Multi-Tier Distribution**: for snowball radii $a_i > 0$ and surface area ratios $r_i = \frac{N_i \cdot 4\pi a_i^2}{A_{\text{flat}}} \ge 0$, the exact Huray transfer function produces
  $$K_{\text{SR}}(\delta) = 1 + \frac{3}{2}\sum_i \frac{r_i}{1 + \delta/a_i + \frac{1}{2}(\delta/a_i)^2},$$
  strictly bounded inside $[1,\, 1 + \frac{3}{2}\sum_i r_i)$ with positive-real causal excess inductive reactance.

### 3.2 Causal Djordjevic–Sarkar Dielectric Law & Kramers–Kronig Passivity

For $0 < f_1 < f_2$, $\Delta\varepsilon \ge 0$, and $\varepsilon_\infty \ge 1$, `DjordjevicSarkarDielectric` implements the exact complex analytic permittivity (in $e^{+j\omega t}$ convention):

$$\varepsilon_r(j\omega) = \varepsilon_\infty + \frac{\Delta\varepsilon}{\ln(\omega_2 / \omega_1)} \ln\!\left(\frac{\omega_2 + j\omega}{\omega_1 + j\omega}\right) = \varepsilon_r'(\omega) - j\,\varepsilon_r''(\omega),$$

$$\varepsilon_r'(f) = \varepsilon_\infty + \frac{\Delta\varepsilon}{2\ln(f_2 / f_1)} \ln\!\left(\frac{f_2^2 + f^2}{f_1^2 + f^2}\right), \qquad \varepsilon_r''(f) = \frac{\Delta\varepsilon}{\ln(f_2 / f_1)} \Bigl(\arctan(f / f_1) - \arctan(f / f_2)\Bigr).$$

**Theorem 3.1 (Passivity, Exact Reference Inversion, and Kramers–Kronig Causality of `DjordjevicSarkarDielectric`).** *For any validated `DjordjevicSarkarDielectric` ($\varepsilon_\infty \ge 1$, $\Delta\varepsilon \ge 0$, $0 < f_1 < f_2$):*
1. *(Exact reference calibration)* *`from_reference(eps_r_ref, tan_delta_ref, f_ref, f_low, f_high)` recovers $\varepsilon_r'(f_{\text{ref}}) = \varepsilon_{r,\text{ref}}$ and $\tan\delta(f_{\text{ref}}) = \tan\delta_{\text{ref}}$ to machine precision whenever $\varepsilon_\infty \ge 1$, and rejects non-causal specifications ($\varepsilon_\infty < 1$ or $\tan\delta < 0$) with `MaterialError::NonCausalModel`.*
2. *(Strict passivity & dispersion monotonicity)* *For every $f > 0$, $\varepsilon_r'(f) \ge \varepsilon_\infty \ge 1$, $\varepsilon_r''(f) \ge 0$ (zero active energy gain), $\tan\delta(f) \ge 0$, and $\varepsilon_r'(f)$ is strictly non-increasing with frequency.*
3. *(Exact Kramers–Kronig Hilbert transform identity)* *Because $z \mapsto \ln\bigl((\omega_2 + z)/(\omega_1 + z)\bigr)$ is analytic throughout the open right half-plane $\operatorname{Re}(z) > 0$ (all branch points lie on the negative real axis $z \in [-\omega_2, -\omega_1]$) and decays as $O(|z|^{-1})$ as $|z| \to \infty$, $\varepsilon_r(\omega)$ satisfies the exact Kramers–Kronig dispersion relation at every $\omega > 0$:*
   $$\varepsilon_r'(\omega) - \varepsilon_\infty = \frac{2}{\pi} \mathcal{P}\!\int_0^\infty \frac{\omega'\,\varepsilon_r''(\omega')}{\omega'^2 - \omega^2}\, d\omega' = \frac{2}{\pi} \int_0^\infty \frac{\omega'\,\varepsilon_r''(\omega') - \omega\,\varepsilon_r''(\omega)}{\omega'^2 - \omega^2}\, d\omega'.$$

*Proof.*
**1.** Solving $\varepsilon_r''(f_{\text{ref}}) = \varepsilon_{r,\text{ref}} \tan\delta_{\text{ref}}$ linearly for $\Delta\varepsilon$ and substituting into $\varepsilon_r'(f_{\text{ref}}) = \varepsilon_{r,\text{ref}}$ yields a unique closed-form $(\Delta\varepsilon, \varepsilon_\infty)$ because $\arctan(f_{\text{ref}}/f_1) > \arctan(f_{\text{ref}}/f_2)$ strictly for $0 < f_1 < f_2$ and $f_{\text{ref}} > 0$.

**2.** Since $f_2 > f_1 > 0$, $(f_2^2 + f^2)/(f_1^2 + f^2) > 1$ and $\frac{d}{df}\ln((f_2^2 + f^2)/(f_1^2 + f^2)) = \frac{2f(f_1^2 - f_2^2)}{(f_1^2+f^2)(f_2^2+f^2)} < 0$, while $\arctan(f/f_1) > \arctan(f/f_2)$ for all $f > 0$.

**3.** Analyticity of $g(s) = \varepsilon_r(s) - \varepsilon_\infty$ on $\operatorname{Re}(s) \ge 0$ with $g(s) = O(|s|^{-1})$ along the large right-half semicircle permits Cauchy's integral theorem on an indented imaginary-axis contour $s = j\omega'$, giving $g(j\omega) = \frac{1}{\pi j}\mathcal{P}\int_{-\infty}^\infty \frac{g(j\omega')}{\omega' - \omega}\, d\omega'$. Using Hermitian symmetry $\varepsilon_r'(-\omega') = \varepsilon_r'(\omega')$, $\varepsilon_r''(-\omega') = -\varepsilon_r''(\omega')$ and subtracting $\mathcal{P}\int_0^\infty \frac{\omega}{\omega'^2 - \omega^2}\,d\omega' = 0$ removes the pole at $\omega' = \omega$ cleanly (finite L'Hôpital limit at $u = 0$ under $\omega' = \omega e^u$), which `kramers_kronig_real` verifies numerically to `< 1e-6` relative error across 100 MHz–100 GHz in `crates/thaum-materials/tests/material_laws.rs`. $\blacksquare$

---

## 4. Typed Dimensional Expressions, STL Robustness & Buckingham $\Pi$ (`thaum-expr`)

**Implementation:** `crates/thaum-expr/src/{ast.rs, parser.rs, stl.rs, buckingham.rs}`.

### 4.1 Parse-Time Dimensional Soundness & Exact Symbolic Differentiation

**Theorem 4.1 (Static Dimensional Soundness and Symbolic–Adjoint Derivative Equivalence).**
1. *(Compile-time unit safety)* *`TypedExpr::compile(source, env)` assigns a unique SI exponent vector $d(e) \in \mathbb{Z}^8$ to every AST node in a single bottom-up pass, rejecting mismatched sums/differences (`DimensionMismatch`), non-dimensionless transcendental/logarithmic/dB arguments (`NonDimensionlessArgument`), odd-exponent square roots (`FractionalDimensionExponent`), and `i16` exponent overflows (`DimensionOverflow`) before any numeric evaluation. Consequently, every successful `TypedExpr::evaluate` produces a value of exact proven physical dimension `self.dimension()`.*
2. *(Dimension-preserving simplification and exact symbolic chain rule)* *Every rewrite in `TypedExpr::simplify` preserves both semantic value and exact `Dimension`. For every variable $x \in \operatorname{dom}(\texttt{env})$, `TypedExpr::differentiate(x)` constructs a `TypedExpr` of exact physical dimension $d(f) - d(x)$ whose value matches exact partial derivatives (and `thaum_autodiff::{TypedReverseTape, gradient_reverse}`) to `< 1e-13` relative error at every smooth evaluation point.*

*Proof.* Structural induction over `Expr`: every constructor rule matches the free abelian group laws of `Dimension` (`Add`/`Sub` require equal exponents; `Mul`/`Div` add/subtract exponents; `PowInt(k)` scales exponents by $k$; `Sqrt` divides even exponents by 2; transcendental/dB ops map $\mathbf{0} \mapsto \mathbf{0}$). In `differentiate`, each differentiation rule obeys the exact Leibniz/chain rule and verifies dimensional homogeneity at every sub-term (e.g., $\dim(u' v) = (d_u - d_x) + d_v = (d_u + d_v) - d_x = \dim(u v')$, $\dim(u' / (2\sqrt{u})) = (d_u - d_x) - \frac{1}{2} d_u = \frac{1}{2} d_u - d_x$). Verified against `TypedReverseTape` across voltage-divider power, LC resonant frequency, MOSFET saturation power, and composite transcendental/dB formulas to `< 1e-13` in `crates/thaum-expr/tests/expr_stl_and_pi.rs`. $\blacksquare$

### 4.2 Signal Temporal Logic (`STL`) Quantitative Robustness Soundness & Duality

**Proposition 4.2 (STL Typed Margin Soundness and Exact Duality).** *For every validated `StlPredicate` (requiring `lhs.dimension() == rhs.dimension()` at construction), every valid `TimeInterval` ($0 \le a \le b$), and every strictly monotonic `StlTrace` $x$:*
1. *(Soundness)* *At every sample index $i$, $\rho(\varphi, x, i) > 0 \implies (x, i) \models \varphi$ and $\rho(\varphi, x, i) < 0 \implies (x, i) \not\models \varphi$, with atomic predicates carrying exact signed SI margin (`lhs - rhs` for `>=`/`>`, `rhs - lhs` for `<=`/`<`).*
2. *(Exact De Morgan & temporal duality)* *For all formulas $\varphi, \psi$ and intervals $I = [a, b]$:*
   $$\rho(\neg(\varphi \land \psi), x, i) = \rho(\neg\varphi \lor \neg\psi, x, i), \qquad \rho(G_I \varphi, x, i) = -\rho(F_I \neg\varphi, x, i).$$

*Proof.* Immediate from the exact identities $-\min(u, v) = \max(-u, -v)$ and $-\min_{j \in W_i} r_j = \max_{j \in W_i} (-r_j)$ evaluated over the identical binary-searched window $W_i = \{j : t_i + a \le t_j \le t_i + b\}$. $\blacksquare$

### 4.3 Exact `i128` Rational Buckingham $\Pi$ Nullspace Soundness

Let $v_1, \dots, v_n$ be typed physical variables with SI exponent vectors $d_j \in \mathbb{Z}^8$, forming the dimensional matrix $D = [d_1 \;\cdots\; d_n] \in \mathbb{Z}^{8 \times n}$.

**Theorem 4.3 (Exact Rational Nullspace Certification of `solve_buckingham_pi`).** *Let $r = \operatorname{rank}_{\mathbb{Q}}(D)$ be computed by exact overflow-checked `i128` rational Gauss–Jordan elimination (`solve_buckingham_pi` / `solve_buckingham_pi_with_repeating`). Then:*
1. *(Exact Buckingham $\Pi$ count)* *The solver produces exactly $p = n - r$ linearly independent dimensionless groups $\Pi_1, \dots, \Pi_p$ forming a basis of $\ker_{\mathbb{Q}}(D)$.*
2. *(Exact dimensionless identity)* *For every emitted `PiGroup` with rational exponents $q_j = a_j / b_j$ and primitive integer exponents $m_j \in \mathbb{Z}$ ($\gcd(|m_1|, \dots, |m_n|) = 1$), both exponent vectors satisfy the exact zero-dimension identity*
   $$\sum_{j=1}^n m_j\, d_j = \mathbf{0} \in \mathbb{Z}^8 \qquad \bigl(\text{i.e., } \dim(\Pi_k) = \texttt{Dimension::DIMENSIONLESS}\bigr)$$
   *with zero floating-point roundoff error.*
3. *(Canonical repeating-basis uniqueness)* *In `solve_buckingham_pi_with_repeating(vars, repeating)`, if the $r$ chosen repeating variables have linearly independent dimension columns, each non-repeating variable $v_f$ generates the unique primitive $\Pi$-group pairing $v_f$ (with strictly positive exponent) against the repeating basis.*

*Proof.* Every row operation during Gauss–Jordan elimination is performed in exact reduced `i128` fractions `Rat { num, den }` (normalized by Euclidean `gcd_i128` after every operation), preserving $\ker_{\mathbb{Q}}(D)$ identically without rounding error. Permuting the chosen independent columns to the pivot positions produces RREF $[I_r \mid F]$; the $n - r$ canonical nullspace basis vectors have $1$ in free column $f$ and $-F_{i, f}$ in pivot column $i$, so $D \mathbf{q}^{(f)} = \mathbf{0}$ identically. Multiplying $\mathbf{q}^{(f)}$ by the positive least common multiple of its denominators and dividing by the GCD of all resulting numerators yields the unique primitive integer vector $\mathbf{m}^{(f)} \in \ker_{\mathbb{Z}}(D)$ with $m^{(f)}_f > 0$. Verified in `crates/thaum-expr/tests/expr_stl_and_pi.rs` reproducing Reynolds ($\rho v L / \mu$), Froude ($v^2 / (g L)$), Euler ($\Delta p / (\rho v^2)$), electromagnetic skin-depth ($f \mu \sigma \delta^2$), RC time-constant ($f R C$), and MOSFET scaling groups ($g_m V_{\text{ov}} / I_d$, $W / L$, $I_d / (\mu_n C_{\text{ox}} V_{\text{ov}}^2)$). $\blacksquare$
