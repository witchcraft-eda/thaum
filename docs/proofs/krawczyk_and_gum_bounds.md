# Certified Interval Arithmetic, Krawczyk Linear Containment, Moore 1D Newton, and NIST GUM Uncertainty Bounds

This note formalizes the numerical verification theorems and statistical propagation laws implemented in `thaum-interval` and `thaum-uncertainty`:

1. Directed-rounding interval arithmetic in `Enclosure<Q>` and certified outward-rounded elementary functions (`exp_m1`, `ln_1p`, `cbrt`, `asinh`, `acosh`, `atanh`).
2. The Krawczyk linear-system containment theorem (`krawczyk_solve`), including Brouwer's fixed-point proof, Rump's nonsingularity criterion, and exact power-of-two multiscale equilibration across 18–20 orders of magnitude.
3. Moore's 1D Interval Newton theorem (`interval_newton` and `interval_newton_all`), extended-interval division, and compile-time derivative-unit soundness (`Y / D = X`).
4. NIST / JCGM 100:2008 GUM uncertainty propagation: first-order covariance propagation with power-of-two equilibrated pivoted-Cholesky PSD validation (`psd.rs`), Welch–Satterthwaite effective degrees of freedom and full-precision normal/Student-$t$ quantile inversion (`quantiles.rs`), and exact second-order curvature mean bias and variance via `HyperDual` (`second_order.rs`).

All symbol names, formulas, thresholds, and file paths match the codebase verbatim.

---

## 1. Outward-Rounded Interval Arithmetic and Certified Elementary Functions

**Implementation:** `crates/thaum-interval/src/lib.rs`, `functions.rs`, `scale.rs`.

### 1.1 Directed Rounding Contract and `EnclosureValue` Bit-Preservation

`Enclosure<Q: EnclosureValue>` is a `#[repr(transparent)]` wrapper around `broomstick_interval::Interval<Q::Scalar>` representing a closed subset of $\mathbb{R}$ (empty $\emptyset$, bounded $[a, b]$, ray $(-\infty, b]$ or $[a, +\infty)$, or $\mathbb{R} = (-\infty, +\infty)$).

**Fundamental Inclusion Invariant.** *Every binary arithmetic operation $\star \in \{+, -, \times, /\}$ and elementary function $g$ on `Enclosure<Q>` rounds the lower endpoint toward $-\infty$ (`Rounding::Down`) and the upper endpoint toward $+\infty$ (`Rounding::Up`) so that for all real $x \in [x], y \in [y]$ within the domain of the operation:*

$$x \star y \in [x] \star [y], \qquad g(x) \in g([x]).$$

- **`EnclosureValue` bit-preservation invariant (`crates/thaum-interval/src/lib.rs`):** `EnclosureValue` is intentionally distinct from `Coordinate` so affine `Temperature` points (`IS_POINT = true`) participate in enclosures while keeping `Temperature + Temperature` ill-typed. Every implementor's `into_endpoint` and `from_endpoint` must preserve IEEE-754 endpoint bits verbatim in both directions, ensuring that wrapping/unwrapping canonical SI coordinates never introduces uncertified rounding.
- **Certified unit conversions (`scale.rs`):** Built-in units implement `EnclosureUnit<Q>` by resolving `exact::Scale { n, d, decimal, pi }` into outward-rounded `CertifiedUnit` scale/offset intervals (`Bounds`); approximate user units without an exact definition return `Err(EnclosureError::UnsupportedConversion)` rather than silently using rounded `f64` factors.

### 1.2 Certified Elementary Functions via Outward Bit-Stepping and Certified Primitives

All six functions below (`crates/thaum-interval/src/functions.rs`) are strictly monotonically increasing on their domains, so for a nonempty interval $[a, b]$ within the domain, $g([a, b]) = [g(a), g(b)]$, and certifying lower/upper bounds at endpoints suffices to enclose the entire image.

**Lemma 1.1 (Monotone Inverse Verification Principle).** *Let $g : D \to R$ be strictly increasing with strictly increasing inverse $h = g^{-1}$ for which a certified outward-rounded enclosure $[\underline{h}(y), \overline{h}(y)] \ni h(y)$ is available. Then for any floating-point numbers $x \in D$ and $y \in R$:*
- *If $\underline{h}(y) \ge x$, then $h(y) \ge \underline{h}(y) \ge x \implies y \ge g(x)$ (valid upper bound).*
- *If $\overline{h}(y) \le x$, then $h(y) \le \overline{h}(y) \le x \implies y \le g(x)$ (valid lower bound).*

*Proof.* Immediate from strict monotonicity of $g$ and containment $h(y) \in [\underline{h}(y), \overline{h}(y)]$. $\blacksquare$

Each function in `crates/thaum-interval/src/functions.rs` certifies `f64` endpoints as follows (and `Interval<f32>` delegates to `f64` followed by outward narrowing `round_f64_to_f32_down` / `round_f64_to_f32_up`):

1. **`exp_m1` ($e^x - 1$ on $\mathbb{R}$):**
   - Exact zero $0 \mapsto [0, 0]$; overflow tail $x \ge 710 \mapsto [\texttt{f64::MAX}, +\infty]$; negative tail $x \le -54 \mapsto [-1, \operatorname{next\_up}(-1)]$ (since $0 < e^{-54} < 2^{-77} < 2^{-53} = \operatorname{ulp}(-1)/2$).
   - Direct bound `Interval::point(x).exp() - Interval::ONE` for all finite $x$.
   - For $|x| \le 0.5$, intersected with a degree-22 Horner interval evaluation `horner_exp_m1_f64`:
     $$e^x - 1 = x\, P_1(x), \quad P_k(x) = 1 + \frac{x}{k+1} P_{k+1}(x), \quad |P_{22}(x) - 1| \le \sum_{j=1}^\infty \left(\frac{0.5}{23}\right)^j = \frac{1}{45} < \frac{1}{32} = 0.03125,$$
     initializing the Horner accumulator at $[1 - 1/32, 1 + 1/32]$ using certified `broomstick-interval` primitives (`+`, `*`, `checked_div`). Intersecting two certified enclosures yields a tighter certified enclosure free of cancellation near $x = 0$.
2. **`ln_1p` ($\ln(1 + x)$ on $(-1, +\infty)$):**
   - Domain guard: `lo <= -1.0` returns `Err(EnclosureError::OutsideDomain)`.
   - Large-$x$ guard ($x \ge 10^{300}$, avoiding $1 + x$ overflow): uses the exact analytic bracket $\ln(x) < \ln(1 + x) = \ln(x) + \ln(1 + 1/x) < \ln(x) + 1/x$, evaluated with certified `Interval::ln` and `checked_div`.
   - For $|x| \ge 0.5$, uses certified `(Interval::point(x) + 1).ln()`.
   - For $|x| < 0.5$, seeds $y = \operatorname{ln\_1p}(x)$ and outward bit-steps (`next_up` / `next_down`, up to `MAX_VERIFY_STEPS = 64`) until verified by Lemma 1.1 against certified `exp_m1_point_f64(y, !up)`, then intersects with the direct bound.
3. **`cbrt` ($x^{1/3}$ on $\mathbb{R}$):**
   - Reduces $x < 0$ by odd symmetry $-\operatorname{cbrt}(-x)$ (flipping rounding direction `!up`).
   - Seeds $y = \operatorname{cbrt}(x) \ge 0$ and outward bit-steps until verified by Lemma 1.1 against certified `Interval::point(y).powi(3)` ($\underline{y^3} \ge x$ for upper, $\overline{y^3} \le x$ for lower).
4. **`asinh` ($\operatorname{arsinh}(x)$ on $\mathbb{R}$):**
   - Reduces $x < 0$ by odd symmetry.
   - For $x \ge 2^{60}$ (`LARGE_THRESHOLD = 1_152_921_504_606_846_976.0`), avoids $\sinh$ overflow using the exact inequality $\ln(2x) < \ln(x + \sqrt{x^2 + 1}) = \ln(2x) + \ln\!\left(\frac{1 + \sqrt{1 + x^{-2}}}{2}\right) < \ln(2x) + \frac{1}{4x^2}$.
   - For $0 < x < 2^{60}$, outward bit-steps from `Elementary::asinh(x)` against certified `sinh_nonneg_bounds_f64(y)`, which encloses $\sinh(y) = \frac{1}{2}\operatorname{expm1}(y)(1 + e^{-y})$ (intersected with $\frac{1}{2}(e^y - e^{-y})$ for $y > 0.5$ and clamped below by the exact inequality $\sinh(y) \ge y$).
5. **`acosh` ($\operatorname{arcosh}(x)$ on $[1, +\infty)$):**
   - Domain guard: `lo < 1.0` returns `Err(EnclosureError::OutsideDomain)`.
   - For $x \ge 2^{60}$, uses the exact bracket $\ln(2x) - \frac{1}{x^2} < \ln(x + \sqrt{x^2 - 1}) < \ln(2x)$.
   - For $1 < x < 2^{60}$, outward bit-steps from `Elementary::acosh(x)` against certified `cosh_nonneg_bounds_f64(y)`, which uses $\cosh(y) = 1 + \frac{1}{2}\operatorname{expm1}(y)^2 e^{-y}$ for $y \le 1$ (avoiding cancellation near $y = 0$), $\frac{1}{2}(e^y + e^{-y})$ for $y > 1$, and clamps below by $\cosh(y) \ge 1$.
6. **`atanh` ($\operatorname{artanh}(x)$ on $(-1, 1)$):**
   - Domain guard: `lo <= -1.0 || hi >= 1.0` returns `Err(EnclosureError::OutsideDomain)`.
   - Reduces $x < 0$ by odd symmetry.
   - Outward bit-steps from `Elementary::atanh(x)` against certified `tanh_nonneg_bounds_f64(y)`, which uses $\tanh(y) = \frac{u}{u + 2}$ with $u = \operatorname{expm1}(2y)$ for $y < 0.5$ (monotone in $u$, bounded above by $\min(y, 1)$), $1 - \frac{2}{e^{2y} + 1}$ for $0.5 \le y < 30$, and $[\operatorname{next\_down}(1.0), 1.0]$ for $y \ge 30$ (since $1 - \tanh(30) = \frac{2}{e^{60}+1} < 2 \times 10^{-26} < 2^{-53}$).
   - For $x \ge 0.5$, $1 - x$ is **exact** in binary floating point by Sterbenz's lemma ($\frac{1}{2} \le x \le 1$), so intersecting with the certified logarithmic formula $\frac{1}{2}\ln\!\left(\frac{1 + x}{1 - x}\right)$ preserves tightness as $x \to 1^-$.

---

## 2. Krawczyk Linear-System Containment Theorem

**Implementation:** `crates/thaum-interval/src/linalg_enclosure.rs`.

Consider a square $n \times n$ bounded interval linear system $[A]\, x = [b]$ with $[A] \in \mathbb{I}\mathbb{R}^{n \times n}$ and $[b] \in \mathbb{I}\mathbb{R}^n$. The united solution set is

$$\Sigma([A], [b]) := \bigl\{ x \in \mathbb{R}^n : \exists A \in [A],\, b \in [b]\ \text{such that}\ A x = b \bigr\}.$$

### 2.1 Algorithm Summary (`krawczyk_solve_scalar`)

1. **Exact power-of-two equilibration (`equilibrate_power_of_two`):** Compute positive power-of-two diagonal matrices $D_r, D_c$ and form $[A_{\text{eq}}] = D_r [A] D_c$, $[b_{\text{eq}}] = D_r [b]$ so $A x = b \iff A_{\text{eq}} y = b_{\text{eq}}$ with $x = D_c y$.
2. **Midpoint preconditioning:** Factor $\tilde{A} = \operatorname{mid}([A_{\text{eq}}])$ via `gemmstone_dense::Lu` (with `LuOptions::default()`) to compute an approximate floating-point inverse $R \approx \tilde{A}^{-1}$ and approximate solution $\tilde{y} = R\,\operatorname{mid}([b_{\text{eq}}])$.
3. **Outward-rounded residual and contraction matrix:**
   $$[z] := [R]\bigl([b_{\text{eq}}] - [A_{\text{eq}}][\tilde{y}]\bigr), \qquad [C] := I - [R][A_{\text{eq}}].$$
   The parenthesization $[b_{\text{eq}}] - [A_{\text{eq}}][\tilde{y}]$ *before* multiplying by $[R]$ is mandatory so that the midpoint cancellation occurs before interval wrapping by $R$.
4. **Upward-rounded norm estimate:** Accumulate `max_row_norm` $\ge \| |[C]| \|_\infty = \max_i \sum_j \max(|\underline{C}_{ij}|, |\overline{C}_{ij}|)$ using `Endpoint::add_round(..., Rounding::Up)`.
5. **Krawczyk operator and strict-interior certification:** Define
   $$K([\Delta]) := [z] + [C][\Delta].$$
   Construct an initial inflated box $[\Delta]^{(0)}$ around $[z]$ (`rel_scale = 0.125`, `subnormal_pad = Endpoint::from_bits(4)`, using $\frac{1}{1 - \| |[C]| \|_\infty}$ when `max_row_norm < 1`, or factor `4.0` otherwise), and iterate up to `MAX_KRAWCZYK_ITERATIONS = 20` until `strict_interior_subset(&k_vec, &delta)` holds:
   $$\underline{\Delta}_i < \underline{K([\Delta])}_i \le \overline{K([\Delta])}_i < \overline{\Delta}_i \qquad \forall i \in \{1, \dots, n\}.$$
   If not achieved within 20 iterations, return `Err(EnclosureSolveError::ContractionFailed)`.
6. **Monotone refinement and rescaling:** Perform `POST_VERIFICATION_REFINEMENTS = 2` intersections $[\Delta] \leftarrow K([\Delta]) \cap [\Delta]$ and return $[x] = D_c([\tilde{y}] + [\Delta])$.

### 2.2 Rigorous Proof of Containment and Nonsingularity

**Theorem 2.1 (Krawczyk / Rump Containment Theorem).** *Let $[A] \in \mathbb{I}\mathbb{R}^{n \times n}$, $[b] \in \mathbb{I}\mathbb{R}^n$, $R \in \mathbb{R}^{n \times n}$, and $\tilde{y} \in \mathbb{R}^n$ be finite, and let $[z] \supseteq \{R(b - A\tilde{y}) : A \in [A], b \in [b]\}$ and $[C] \supseteq \{I - R A : A \in [A]\}$ be outward-rounded enclosures.*
1. *(Norm criterion)* *If the upward-rounded infinity norm satisfies $\| |[C]| \|_\infty < 1$, then $R$ and every $A \in [A]$ are nonsingular, and $g_{A,b}(\delta) := R(b - A\tilde{y}) + (I - RA)\delta$ is a strict $\ell_\infty$-contraction for every $A \in [A], b \in [b]$.*
2. *(Strict interior inclusion — Brouwer + Rump)* *If there exists a bounded box $[\Delta] \in \mathbb{I}\mathbb{R}^n$ such that $K([\Delta]) \subset \operatorname{int}([\Delta])$ (whether or not the unweighted $\| |[C]| \|_\infty < 1$), then:*
   - *(a) Both $R$ and every matrix $A \in [A]$ are nonsingular;*
   - *(b) For every $A \in [A]$ and every $b \in [b]$, the unique solution $y^* = A^{-1} b$ satisfies*
     $$y^* \in [\tilde{y}] + \bigl(K([\Delta]) \cap [\Delta]\bigr) \subseteq [\tilde{y}] + [\Delta];$$
   - *(c) Every subsequent intersection $[\Delta]^{(k+1)} := K([\Delta]^{(k)}) \cap [\Delta]^{(k)}$ preserves $y^* - \tilde{y} \in [\Delta]^{(k+1)}$.*

*Proof.*
**Part 1:** For every $A \in [A]$, $|I - RA| \le |[C]|$ entrywise, so $\|I - RA\|_\infty \le \||[C]|\|_\infty < 1$. By the Neumann series theorem, $RA = I - (I - RA)$ is invertible with $(RA)^{-1} = \sum_{k=0}^\infty (I - RA)^k$; hence $\det(R)\det(A) = \det(RA) \neq 0$, so both $R$ and $A$ are nonsingular.

**Part 2(a) (Nonsingularity via weighted-norm contraction):** Fix any $A \in [A]$ and set $C_A := I - R A \in [C]$. Because $\underline{\Delta}_i < \underline{K([\Delta])}_i \le \overline{K([\Delta])}_i < \overline{\Delta}_i$ for every $i$, the radius vector $v_i := \frac{1}{2}(\overline{\Delta}_i - \underline{\Delta}_i)$ is strictly positive ($v > 0$). Fix an arbitrary row index $i \in \{1, \dots, n\}$ and pick opposite corners $u, u' \in [\Delta]$ componentwise by

$$(u_j, u'_j) := \begin{cases} (\overline{\Delta}_j, \underline{\Delta}_j) & \text{if } (C_A)_{ij} \ge 0, \\ (\underline{\Delta}_j, \overline{\Delta}_j) & \text{if } (C_A)_{ij} < 0. \end{cases}$$

Then $u_j - u'_j = \operatorname{sgn}((C_A)_{ij})\, 2 v_j$. Pick any $b \in [b]$. Since $u, u' \in [\Delta]$, the fundamental inclusion property guarantees $g_{A,b}(u),\, g_{A,b}(u') \in K([\Delta]) \subset \operatorname{int}([\Delta])$, so

$$2 \sum_{j=1}^n |(C_A)_{ij}| v_j = \sum_{j=1}^n (C_A)_{ij}(u_j - u'_j) = \bigl(g_{A,b}(u) - g_{A,b}(u')\bigr)_i \le \overline{K([\Delta])}_i - \underline{K([\Delta])}_i < \overline{\Delta}_i - \underline{\Delta}_i = 2 v_i.$$

Dividing by $2 v_i > 0$ and taking the maximum over $i = 1, \dots, n$ with $D_v := \operatorname{diag}(v_1, \dots, v_n)$ yields

$$\rho(C_A) \le \rho(|C_A|) \le \bigl\| D_v^{-1} |C_A| D_v \bigr\|_\infty = \max_{1 \le i \le n} \frac{1}{v_i} \sum_{j=1}^n |(C_A)_{ij}| v_j < 1.$$

Thus $1$ is not an eigenvalue of $C_A = I - RA$, so $RA = I - C_A$ is invertible, proving that **both $R$ and every $A \in [A]$ are nonsingular**.

**Part 2(b) (Existence & containment via Brouwer's Fixed-Point Theorem):** Fix any $A \in [A]$ and $b \in [b]$. The box $[\Delta] \subset \mathbb{R}^n$ is nonempty, compact, and convex, and $g_{A,b} : [\Delta] \to \mathbb{R}^n$ is continuous with $g_{A,b}([\Delta]) \subseteq K([\Delta]) \subset [\Delta]$. By **Brouwer's fixed-point theorem**, there exists $\delta^* \in [\Delta]$ such that $g_{A,b}(\delta^*) = \delta^*$, hence also $\delta^* \in K([\Delta]) \cap [\Delta]$. Expanding the fixed-point equation:

$$R(b - A\tilde{y}) + (I - RA)\delta^* = \delta^* \iff R\bigl(A(\tilde{y} + \delta^*) - b\bigr) = 0.$$

Since $R$ is nonsingular by Part 2(a), $A(\tilde{y} + \delta^*) = b$, i.e., $y^* = A^{-1} b = \tilde{y} + \delta^* \in [\tilde{y}] + (K([\Delta]) \cap [\Delta])$.

**Part 2(c) (Post-verification refinement):** By induction, if $\delta^* \in [\Delta]^{(k)}$, then $\delta^* = g_{A,b}(\delta^*) \in K([\Delta]^{(k)})$, so $\delta^* \in K([\Delta]^{(k)}) \cap [\Delta]^{(k)} = [\Delta]^{(k+1)}$. $\blacksquare$

### 2.3 Physical Row/Column Scaling Invariance Across 18–20 Orders of Magnitude

In multiphysics and Modified Nodal Analysis (MNA) circuits, matrix entries routinely span $18$–$20$ orders of magnitude in canonical SI units (e.g., $C = 1\,\mathrm{pF} = 10^{-12}\,\mathrm{F}$ alongside $R = 1\,\mathrm{M}\Omega = 10^6\,\Omega$, or $G \in [10^{-12}\,\mathrm{S}, 10^6\,\mathrm{S}]$). Without scaling, $\|I - RA\|_\infty$ mixes rows of magnitude $10^6$ and $10^{-12}$, destroying midpoint LU conditioning and blowing up the unweighted Krawczyk norm.

**Proposition 2.2 (Exact Power-of-Two Equilibration Invariance).** *Let $D_r = \operatorname{diag}(2^{r_1}, \dots, 2^{r_n})$ and $D_c = \operatorname{diag}(2^{c_1}, \dots, 2^{c_n})$ be power-of-two diagonal matrices chosen by `equilibrate_power_of_two` (`safe_power_of_two_scale` with exponent safety bounds `exp_limit = 50, max_exp = 110` for `f32` and `exp_limit = 450, max_exp = 950` for `f64`). Then:*
1. *Every multiplication of a normal IEEE-754 interval endpoint by $2^{r_i}$ or $2^{c_j}$ modifies only the binary exponent field with **zero rounding error** and zero interval widening.*
2. *The united solution sets satisfy $\Sigma([A], [b]) = D_c\, \Sigma(D_r [A] D_c,\, D_r [b])$ **identically**, and multiplying the certified box $[y]$ by $D_c$ introduces zero rounding error when endpoints remain normal.*
3. *Because `D_r` scales each row's maximum magnitude into $[1, 2)$ and `D_c` subsequently scales each column's maximum magnitude into $[1, 2)$, followed by `gemmstone_dense::Lu`'s midpoint equilibration, the preconditioned contraction matrix $[C] = I - R_{\text{eq}} [A_{\text{eq}}]$ is invariant under arbitrary power-of-two physical rescalings of rows and columns.*

*Proof.* Multiplying a normal binary floating-point number $(-1)^s \cdot m \cdot 2^e$ ($1 \le m < 2$) by $2^k$ yields $(-1)^s \cdot m \cdot 2^{e+k}$, which is bit-exact whenever $e + k$ lies within the normal exponent range (guaranteed by `endpoint_exponent_safe`). Invertibility of $D_r$ and $D_c$ gives $A x = b \iff (D_r A D_c)(D_c^{-1} x) = D_r b$. Finally, for any typed homogeneous physical system `krawczyk_solve<A, B>`, the Rust trait bounds `A: Mul<X, Output = B>` and `B: Div<A, Output = X>` statically enforce dimensional consistency (e.g., `ElectricalConductance` matrix $\times$ `Voltage` solution $=$ `Current` RHS). $\blacksquare$

---

## 3. Moore 1D Interval Newton Theorem

**Implementation:** `crates/thaum-interval/src/newton.rs`.

Given a $C^1$ scalar function $f : X \to Y$ with interval extensions $F : \mathbb{I}X \to \mathbb{I}Y$ and $F' : \mathbb{I}X \to \mathbb{I}D$ satisfying $f(x) \in F([x])$ and $f'(x) \in F'([x])$ for all $x \in [x]$, the **extended 1D Interval Newton operator** anchored at midpoint $m \in X_k$ is

$$N(X_k, m) := m - F(m) \oslash F'(X_k),$$

where $\oslash$ denotes extended IEEE-1788 interval division (`Enclosure::div_split`, returning `Split::{Empty, One, Two}`).

### 3.1 Existence, Uniqueness, and Exclusion Theorem

**Theorem 3.1 (Moore 1D Interval Newton Theorem).** *Let $X_k = [a, b]$ be a compact interval, $m \in X_k$, and suppose $f \in C^1(X_k)$ with certified interval extensions $F, F'$. Then:*
1. *(Necessary containment)* *Every root $x^* \in X_k$ with $f(x^*) = 0$ satisfies $x^* \in X_k \cap N(X_k, m)$.*
2. *(Exclusion — `RootCertification::Empty`)* *If $0 \notin F(X_k)$ or $X_k \cap N(X_k, m) = \emptyset$, then $f$ has **no** root in $X_k$.*
3. *(Unique simple root — `RootCertification::Unique`)* *If $0 \notin F'(X_k)$ and $N(X_k, m) \subseteq X_k$ (which holds for all three clauses of `certify_unique_step`: strict interior $n_{\text{lo}} > x_{\text{lo}} \wedge n_{\text{hi}} < x_{\text{hi}}$, shrinking subset $N(X_k, m) \subsetneq X_k$ on $a < b$, or exact point zero $a = b \wedge F(m) = [0, 0]$), then $X_k$ (and hence $X_k \cap N(X_k, m)$) contains a **unique** simple root $x^*$ of $f$.*
4. *(Unverified candidate — `RootCertification::Possible`)* *If $0 \in F(X_k)$ and $X_k \cap N(X_k, m) \neq \emptyset$ without satisfying (3) (for example at a multiple root where $f'(x^*) = 0 \in F'(X_k)$, or when both branches of `Split::Two` survive in single-root `interval_newton`), `RootCertification::Possible` conservatively reports that a root may lie in the returned enclosure without false certification.*

*Proof.*
**Part 1 & 2:** Suppose $x^* \in X_k$ satisfies $f(x^*) = 0$. Clearly $0 = f(x^*) \in F(X_k)$. By the Mean Value Theorem, there exists $\xi$ strictly between $m$ and $x^*$ (so $\xi \in X_k$) with $0 = f(x^*) = f(m) + f'(\xi)(x^* - m)$, hence $f'(\xi)(m - x^*) = f(m)$. Since $f(m) \in F(m)$ and $f'(\xi) \in F'(X_k)$, by the definition of extended interval division $m - x^* \in F(m) \oslash F'(X_k)$, so $x^* \in m - F(m) \oslash F'(X_k) = N(X_k, m)$. Contrapositively, $0 \notin F(X_k)$ or $X_k \cap N(X_k, m) = \emptyset$ proves no root exists in $X_k$.

**Part 3:** Suppose $0 \notin F'(X_k)$ and $N(X_k, m) \subseteq X_k = [a, b]$. Without loss of generality (negating $f$ if necessary), $F'(X_k) \subseteq [d_{\min}, d_{\max}]$ with $d_{\min} > 0$, so $f'(x) \ge d_{\min} > 0$ for all $x \in [a, b]$.
- **Uniqueness:** $f$ is strictly increasing on $[a, b]$, so $f$ can have **at most one** root in $[a, b]$ (and any root is simple since $f'(x^*) \ge d_{\min} > 0$).
- **Existence:**
  - If $f(m) = 0$, then $x^* = m \in X_k$ is the root.
  - If $f(m) > 0$, since $f(m) \in F(m)$ and $d_{\min} \in F'(X_k)$ (or rather $f'(\xi) \in F'(X_k)$ for all $\xi \in [a, m]$), $m - f(m)/f'(\xi) \in N(X_k, m) \subseteq [a, b]$, so $a \le m - f(m)/f'(\xi) \implies f(m) \le f'(\xi)(m - a)$. Picking $\xi \in [a, m]$ from the Mean Value Theorem $f(m) - f(a) = f'(\xi)(m - a)$ gives $f(m) - f(a) \ge f(m) \implies f(a) \le 0 < f(m)$. By the Intermediate Value Theorem, there exists $x^* \in [a, m)$ with $f(x^*) = 0$.
  - If $f(m) < 0$, symmetrically pick $\eta \in [m, b]$ with $f(b) - f(m) = f'(\eta)(b - m)$. Then $m - f(m)/f'(\eta) \in N(X_k, m) \subseteq [a, b]$ implies $-f(m) \le f'(\eta)(b - m) = f(b) - f(m) \implies f(b) \ge 0 > f(m)$. By the Intermediate Value Theorem, there exists $x^* \in (m, b]$ with $f(x^*) = 0$.
  - By Part 1, $x^* \in X_k \cap N(X_k, m)$. $\blacksquare$

### 3.2 Extended-Interval Division When $0 \in F'(X_k)$ and Global Isolation

When $0 \in F'(X_k) = [d_{\text{lo}}, d_{\text{hi}}]$ with $d_{\text{lo}} < 0 < d_{\text{hi}}$ and $0 \notin F(m)$, extended IEEE-1788 division `f_m.div_split(d_k)` produces two disjoint semi-infinite rays (`Split::Two(q1, q2)`):

$$F(m) \oslash [d_{\text{lo}}, d_{\text{hi}}] = \begin{cases} (-\infty,\, \overline{F(m)} / d_{\text{lo}}] \;\cup\; [\underline{F(m)} / d_{\text{hi}},\, +\infty) & \text{if } \underline{F(m)} > 0, \\ (-\infty,\, \underline{F(m)} / d_{\text{hi}}] \;\cup\; [\overline{F(m)} / d_{\text{lo}},\, +\infty) & \text{if } \overline{F(m)} < 0, \end{cases}$$

so $m - F(m) \oslash F'(X_k)$ automatically **punches out an open root-free gap around $m$** and splits $X_k$ into at most two disjoint subintervals $X^{(1)}, X^{(2)}$.
- In `interval_newton_all`, surviving branches are pushed onto a worklist (bounded by `options.max_subdivisions`), supplemented by `strict_bisect` when $0 \in F'(X_k)$ causes sluggish convergence (`new_width > 0.5 * old_width`).
- After the worklist drains, overlapping/touching enclosures are merged (preserving `Unique` when $0 \notin F'(\text{hull})$), and narrow `Possible` enclosures (such as a simple root landing on a bisection midpoint) are re-checked via `try_certify_probe` on an isolated neighborhood padded by `max(64 * eps * scale, 64 * eps)`.

### 3.3 Compile-Time Dimensional Soundness

Both `interval_newton` and `interval_newton_all` enforce the Rust trait bound

```rust
Y: EnclosureValue<Scalar = <X as EnclosureValue>::Scalar>
    + Coordinate<Scalar = <X as EnclosureValue>::Scalar>
    + Div<D, Output = X>,
```

guaranteeing at compile time that the derivative enclosure kind $D$ is the exact nominal derivative of $Y$ with respect to $X$ so that $m - F(m) / F'(X_k)$ has type `Enclosure<X>` (e.g., `Current / ElectricalConductance = Voltage` for a Shockley diode, `Force / Stiffness = Length` for mechanical equilibrium, `Energy / Force = Length` for a spring). Mismatched derivative units fail to compile.

---

## 4. NIST / JCGM 100:2008 GUM Uncertainty Propagation

**Implementation:** `crates/thaum-uncertainty/src/lib.rs`, `psd.rs`, `propagation.rs`, `quantiles.rs`, `second_order.rs`.

### 4.1 First-Order Law, PSD Preservation, and Power-of-Two Equilibrated Pivoted Cholesky

For $m$ outputs $y = f(x) \in \mathbb{R}^m$ with canonical-SI Jacobian $J = \frac{\partial y}{\partial x} \in \mathbb{R}^{m \times n}$ and symmetric positive-semidefinite (PSD) input covariance $C_{\text{in}} \in \mathbb{R}^{n \times n}$, the first-order GUM law of propagation of uncertainty (JCGM 100:2008 §5.2) gives

$$C_{\text{out}} = J\, C_{\text{in}}\, J^T.$$

**Proposition 4.1 (PSD Preservation).** *If $C_{\text{in}} = C_{\text{in}}^T \succeq 0$, then $C_{\text{out}} = J C_{\text{in}} J^T$ is symmetric and positive semidefinite: for every $v \in \mathbb{R}^m$,*

$$v^T C_{\text{out}} v = (J^T v)^T C_{\text{in}} (J^T v) \ge 0.$$

*Furthermore, if $C_{\text{in}} = L L^T$ for a factor $L \in \mathbb{R}^{n \times r}$, then $C_{\text{out}} = (J L)(J L)^T$, and each diagonal standard uncertainty is the exact Euclidean norm $u_c(y_a) = \| (J L)_{a,:} \|_2$.* $\blacksquare$

**Power-of-Two Equilibrated Pivoted-Cholesky Validation (`crates/thaum-uncertainty/src/psd.rs`):**
To validate any user-supplied covariance matrix $C \in \mathbb{R}^{d \times d}$ without underflow/overflow when variables span extreme SI scales (e.g., subnormal variances or mixed $\mathrm{pF}$ / $\mathrm{M}\Omega$ groups):
1. **Binary equilibration:** For each diagonal $C_{ii} \ge 0$, set $\sigma_i = \sqrt{C_{ii}}$ and $s_i = \texttt{binary\_scale}(\sigma_i)$ (if $\sigma_i > 0$, else $1.0$), where `binary_scale(x)` extracts the power of two $2^e$ with biased IEEE-754 exponent clamped to $[1, 2045]$ so both $s_i$ and $s_i^{-1}$ are normal powers of two. Form the exact power-of-two scaled matrix $\tilde{C}_{ij} = C_{ij} / (s_i s_j)$ (dividing by $\min(s_i, s_j)$ first, then $\max(s_i, s_j)$, avoiding intermediate overflow/underflow for opposite-scale coordinates). Every positive diagonal now lies in $[1, 4)$.
2. **Symmetry and $2 \times 2$ minor check:** Verifies $|C_{ij} - C_{ji}| \le 32\,\varepsilon_{\text{f64}} \max(\sigma_i \sigma_j, |C_{ij}|, |C_{ji}|)$, symmetrizes via `cij.midpoint(cji)`, and checks every $2 \times 2$ principal minor using the FMA-compensated Kahan formula
   $$\texttt{minor}(a, b, c, d) = \operatorname{fma}(a, b, -cd) - \operatorname{fma}(c, d, -cd),$$
   rejecting any $C_{ij} \neq 0$ with $C_{ii} = 0$ or $C_{jj} = 0$, any $|\tilde{C}_{ij}| > 4$, or any minor $m < -\text{rank1\_tol}$ (where `rank1_tol` is $0$ when $a = b$ and $4\varepsilon_{\text{f64}} a b$ when $a \neq b$).
3. **Exact rank-1 alias elimination:** Before Schur-complement elimination can round proportional rows differently, any pair $(i, j)$ with vanishing $2 \times 2$ minor ($m = 0$ or $a \neq b \wedge m \in [-4\varepsilon a b, 0)$) is checked for full-row proportionality across all $k$ (`row_tol = 16 * f64::EPSILON * sqrt(a * b).max(1.0)`), folding the proportionality ratio $\tilde{C}_{ij} / \tilde{C}_{jj}$ into `scales[i]` and aliasing row $i$ to row $j$.
4. **Diagonally pivoted Cholesky with compensated Schur complements:** Repeatedly selects the largest remaining diagonal pivot $p = \arg\max_{i \in \text{active}} \tilde{C}_{ii}$. If $\tilde{C}_{pp} \le 0$, verifies that every remaining entry satisfies $|\tilde{C}_{ij}| \le 64\,d\,\varepsilon_{\text{f64}}$ (otherwise returns `Err(UncertaintyError::NotPositiveSemidefinite)`). Otherwise, chooses a power-of-two column scale `scale >= sqrt(pivot)` so dividing the pivot column by `scale` preserves exact linear relations, stores the scalar normalization separately in `weights.push(scale / root)`, and updates the trailing Schur complement via `minor(residual[i, j], pivot, residual[i, p], residual[j, p]) / pivot` (rejecting negative diagonals below $-64\,d\,\varepsilon_{\text{f64}}$).
5. **Overflow/underflow-safe propagation (`crates/thaum-uncertainty/src/propagation.rs`):** The resulting validated factorization $C = S F W^2 F^T S$ (with diagonal `scales` $S$, `columns` $F$, and column `weights` $W$) lets `eval_std_si` project sensitivities onto orthogonal columns using `projection_scale` and `scaled_product` (power-of-two scaling) and accumulate the Euclidean norm via `hypot`, so $u_c(y)$ never overflows or underflows when $u_c(y)^2$ would exceed `f64::MAX` or fall below `f64::MIN_POSITIVE`. `eval_cov_si`, `eval_correlation`, and `eval_variance_budget` merge sparse projections via `thaum::sum_products` with `reciprocal_factors(u_c)` to maintain accuracy and sign-exact cancellation (e.g., `(x.clone() - &x).standard_uncertainty(&model) == 0`).

### 4.2 Welch–Satterthwaite Effective Degrees of Freedom and Quantile Inversion

**Implementation:** `crates/thaum-uncertainty/src/lib.rs` (`effective_dof`, `welch_satterthwaite_dof`, `confidence_interval`), `crates/thaum-uncertainty/src/quantiles.rs`.

For a linear combination of independent uncertainty contributions $u_i(y) = |c_i|\, u(x_i)$ with degrees of freedom $\nu_i \in (0, +\infty]$ ($\nu_i = +\infty$ for Type B sources with exact known variance), matching the first two moments of the combined variance estimator $\hat{u}_c^2 = \sum_i \hat{u}_i^2$ to a scaled $\chi^2_{\nu_{\text{eff}}}$ distribution yields the **Welch–Satterthwaite formula** (JCGM 100:2008 Eq. G.2b):

$$\nu_{\text{eff}} = \frac{u_c^4}{\sum_{i:\, \nu_i < \infty} \dfrac{u_i(y)^4}{\nu_i}} = \left(\sum_{i:\, \nu_i < \infty} \frac{\bigl(u_i(y) / u_c\bigr)^4}{\nu_i}\right)^{-1}.$$

- **Overflow/underflow-free evaluation:** Direct evaluation of $u_c^4$ overflows whenever $u_c > 10^{77}$ and underflows whenever $u_c < 10^{-77}$. Both `effective_dof` and `welch_satterthwaite_dof` instead factor $u_c^{-1}$ into two normal numbers `[inv, adjust] = reciprocal_factors(u_c)` (with `inv = binary_scale(u_c).recip()`, `adjust = binary_scale(u_c) / u_c`) and compute each dimensionless ratio $r_i = u_i(y) / u_c$ via `thaum::sum_products([[coeff.abs(), sigma_i, inv, adjust]])` before evaluating $r_i^4 / \nu_i$. Consequently, quantities at $10^{\pm 150}$ compute exact $\nu_{\text{eff}}$ without overflow or underflow.
- **Pure-Rust full-precision quantile inversion (`quantiles.rs`):**
  - **Normal quantile `normal_inv_cdf(p)` ($0 < p < 1$):** Starts from the Abramowitz & Stegun 26.2.23 rational approximation (accurate to $< 4.5 \times 10^{-4}$) and performs cubic-convergence Halley iterations (`solve_erf_positive` on $p \in [0.25, 0.75]$ using the all-positive Kummer series $\operatorname{erf}(x) = \frac{2}{\sqrt{\pi}} x e^{-x^2}\sum_{k \ge 0} \frac{(2x^2)^k}{(2k+1)!!}$; `solve_erfc_positive` in the tails using the even-contracted Laplace continued fraction for $\operatorname{erfcx}(x) = e^{x^2}\operatorname{erfc}(x)$ via the Modified Lentz algorithm for $x \ge 0.8$). Converges to `2 * f64::EPSILON`, achieving $< 10^{-14}$ relative accuracy across $(0, 1)$, including extreme tails down to $p = 10^{-250}$.
  - **Student-$t$ quantile `student_t_inv_cdf(p, dof)` and two-sided GUM coverage factor `coverage_factor(confidence, dof)` ($\nu \in (0, +\infty]$):**
    - Exact closed forms: $\nu = +\infty \mapsto \Phi^{-1}(p)$; $\nu = 1$ (Cauchy) $\mapsto \tan(\frac{\pi}{2}\cdot\text{target})$ (central) or $\cot(\frac{\pi}{2}\cdot\text{target})$ (tail); $\nu = 2 \mapsto \frac{\sqrt{2}\,c}{\sqrt{1 - c^2}}$.
    - General $\nu > 0$ (including fractional Welch–Satterthwaite $\nu_{\text{eff}}$): Expresses the two-sided probabilities via the regularized incomplete beta function with $a = \nu/2$, $x = \frac{\nu}{\nu + t^2}$, $y = \frac{t^2}{\nu + t^2}$:
      $$P(|T_\nu| \le t) = I_y\!\left(\tfrac{1}{2}, a\right), \qquad P(|T_\nu| \ge t) = I_x\!\left(a, \tfrac{1}{2}\right).$$
      Uses an overflow-safe `StudentTCoords` representation (using $s = t/\sqrt{\nu}$ or $s^{-1}$ depending on $s \le 1$, 7-term Bernoulli Stirling remainder `stirling_rem` accurate to $< 2 \times 10^{-18}$ for $a \ge 12$, and `ln1pmx_div_x` to eliminate cancellation), evaluating the all-positive hypergeometric series `student_t_central_series` when $t \le 1.4 \wedge y < 0.6$ and the cancellation-free even-contracted continued fraction `student_t_tail_cf` otherwise.
    - Seeds via Cornish–Fisher expansion for $\nu \ge 2$ (and exact small-$\nu$ power/linear asymptotics for $\nu < 2$), then executes bracketed Halley iterations (`student_t_quantile_positive`, safeguarded by geometric/arithmetic bisection) with exact derivative $2 f_t(t; \nu)$ and curvature ratio $\frac{\nu + 1}{2}\frac{t}{\nu + t^2}$ until step or bracket width $\le 4\,\varepsilon_{\text{f64}} |t|$.

### 4.3 Second-Order GUM Curvature Propagation via `HyperDual`

**Implementation:** `crates/thaum-uncertainty/src/second_order.rs` (`propagate_second_order`, `propagate_second_order_space`, `SecondOrderResult<Q>`).

Let $X \sim \mathcal{N}(\mu, C)$ be a multivariate Gaussian input vector with mean $\mu \in \mathbb{R}^n$ and symmetric PSD covariance $C \in \mathbb{R}^{n \times n}$, and let $Y = f(X)$ be a smooth ($C^2$) scalar output with gradient $g = \nabla f(\mu)$ and symmetric Hessian $H = \nabla^2 f(\mu)$ evaluated exactly via `HyperDual<f64>` (`hessian_dynamic` / `hessian`).

**Theorem 4.2 (Second-Order Gaussian Mean Bias and Curvature Variance — JCGM 100:2008 §5.1.2).** *Under the second-order Taylor model*

$$Y_2 := f(\mu) + g^T \delta + \frac{1}{2}\,\delta^T H \delta, \qquad \delta := X - \mu \sim \mathcal{N}(0, C),$$

*the exact mean and variance of $Y_2$ are:*

$$\mathbb{E}[Y_2] = f(\mu) + \Delta\mu, \qquad \Delta\mu = \frac{1}{2}\operatorname{tr}(H C),$$

$$\operatorname{Var}(Y_2) = v_1 + v_{\text{curv}}, \qquad v_1 = g^T C g, \qquad v_{\text{curv}} = \frac{1}{2}\operatorname{tr}\!\bigl((H C)^2\bigr) \ge 0.$$

*Proof.* Because $\delta \sim \mathcal{N}(0, C)$ is centered Gaussian, all odd moments vanish ($\mathbb{E}[\delta_i] = 0$, $\mathbb{E}[\delta_i \delta_j \delta_k] = 0$), the second moment is $\mathbb{E}[\delta_i \delta_j] = C_{ij}$, and by **Isserlis' (Wick's) theorem**, the fourth moment is

$$\mathbb{E}[\delta_i \delta_j \delta_k \delta_\ell] = C_{ij} C_{k\ell} + C_{ik} C_{j\ell} + C_{i\ell} C_{jk}.$$

**Mean bias:** Using $C_{ij} = C_{ji}$:

$$\mathbb{E}[Y_2] = f(\mu) + g^T \mathbb{E}[\delta] + \frac{1}{2}\sum_{i,j=1}^n H_{ij}\,\mathbb{E}[\delta_i \delta_j] = f(\mu) + \frac{1}{2}\sum_{i,j=1}^n H_{ij} C_{ji} = f(\mu) + \frac{1}{2}\operatorname{tr}(H C).$$

**Variance:** Write the centered deviation $Y_2 - \mathbb{E}[Y_2] = g^T \delta + \frac{1}{2}\bigl(\delta^T H \delta - \operatorname{tr}(H C)\bigr)$. Squaring and taking expectations:
1. Linear term: $\mathbb{E}[(g^T \delta)^2] = g^T \mathbb{E}[\delta \delta^T] g = g^T C g = v_1$.
2. Cross term: $\mathbb{E}\bigl[(g^T \delta)(\delta^T H \delta - \operatorname{tr}(H C))\bigr] = \sum_{i,j,k} g_i H_{jk}\,\mathbb{E}[\delta_i \delta_j \delta_k] - \operatorname{tr}(H C)\, g^T \mathbb{E}[\delta] = 0$.
3. Quadratic term: Expand $\mathbb{E}[(\delta^T H \delta)^2]$ using Isserlis' theorem together with symmetry $H = H^T$ and $C = C^T$:
   $$\begin{aligned}
   \mathbb{E}\bigl[(\delta^T H \delta)^2\bigr]
   &= \sum_{i,j,k,\ell} H_{ij} H_{k\ell}\,\bigl(C_{ij} C_{k\ell} + C_{ik} C_{j\ell} + C_{i\ell} C_{jk}\bigr) \\
   &= \left(\sum_{i,j} H_{ij} C_{ji}\right)\!\left(\sum_{k,\ell} H_{k\ell} C_{\ell k}\right) + \sum_{i,j,k,\ell} H_{ij} C_{j\ell} H_{\ell k} C_{ki} + \sum_{i,j,k,\ell} H_{ij} C_{jk} H_{k\ell} C_{\ell i} \\
   &= \bigl(\operatorname{tr}(H C)\bigr)^2 + 2\operatorname{tr}\!\bigl((H C)^2\bigr).
   \end{aligned}$$
   Therefore,
   $$v_{\text{curv}} = \frac{1}{4}\operatorname{Var}(\delta^T H \delta) = \frac{1}{4}\Bigl(\mathbb{E}\bigl[(\delta^T H \delta)^2\bigr] - \bigl(\operatorname{tr}(H C)\bigr)^2\Bigr) = \frac{1}{2}\operatorname{tr}\!\bigl((H C)^2\bigr).$$

**Non-negativity of $v_{\text{curv}}$:** Because $C \succeq 0$ admits a real factor $C = L L^T$ (from `psd.rs`), cyclicity of trace yields

$$\operatorname{tr}\!\bigl((H C)^2\bigr) = \operatorname{tr}\!\bigl(H L L^T H L L^T\bigr) = \operatorname{tr}\!\bigl((L^T H L)^2\bigr) = \| L^T H L \|_F^2 \ge 0,$$

since $L^T H L$ is real symmetric. (In `assemble_second_order`, `v1_raw.max(0.0)` and `curvature_variance_raw.max(0.0)` guard only against tiny floating-point roundoff below zero.) $\blacksquare$

In `crates/thaum-uncertainty/src/second_order.rs`, `assemble_second_order` forms $M = H C$, computes $\operatorname{tr}(M) = \sum_i M_{ii}$ and $\operatorname{tr}(M^2) = \sum_{i,k} M_{ik} M_{ki}$, and packages the typed output `SecondOrderResult<Q>` with `first_order_nominal` ($f(\mu)$), `mean_bias` ($\Delta\mu$), `corrected_mean` ($f(\mu) + \Delta\mu$), `first_order_std` ($\sqrt{v_1}$), `curvature_variance_si` ($v_{\text{curv}}$), and `second_order_std` ($\sqrt{v_1 + v_{\text{curv}}}$). For independent inputs ($C = \operatorname{diag}(u_1^2, \dots, u_n^2)$), this simplifies directly to the textbook JCGM 100:2008 §5.1.2 Note formula:

$$v_{\text{curv}} = \frac{1}{2}\sum_{i=1}^n H_{ii}^2 u_i^4 + \sum_{1 \le i < j \le n} H_{ij}^2 u_i^2 u_j^2.$$

---

## 5. Verification Cross-References

| Theorem / Algorithm | Verification Artifact | Scope Covered |
| :--- | :--- | :--- |
| Certified `exp_m1`, `ln_1p`, `cbrt`, `asinh`, `acosh`, `atanh` (`f64`/`f32`), `interval_newton` (Shockley diode-resistor circuit), `interval_newton_all` (3-root mechanical equilibrium, cubic, double root, root-free), multiscale Krawczyk over 18–20 orders of magnitude (3×3 RC MNA and typed `ElectricalConductance` / `Current` -> `Voltage` network with exhaustive $2^4$/$2^7$ corner containment) | `crates/thaum-interval/tests/newton_and_multiscale.rs` | Sampled interior containment, near-zero tightness (no cancellation), domain errors, Moore `Unique`/`Possible`/`Empty` certification, exhaustive vertex containment for multiscale Krawczyk |
| `normal_inv_cdf`, `student_t_inv_cdf`, `coverage_factor` (vs. NIST Table G.2, closed forms $\nu \in \{1, 2\}$, independent trigonometric Simpson quadrature, extreme tails $10^{-250}$), Welch–Satterthwaite `effective_dof` (including $10^{\pm 150}$ overflow/underflow immunity and affine `Temperature` CIs), `propagate_second_order` / `propagate_second_order_space` (stationary $x^2$, correlated product $x_1 x_2$, typed `KineticState`), all elementary sensitivities | `crates/thaum-uncertainty/tests/gum_extended.rs` | Independent quadrature oracle verification to $10^{-10}$–$10^{-13}$, extreme-scale stability, exact Isserlis quadratic moments, and full elementary function FD checks |
| Full JCGM 100:2008 Annex H conformance: **H.1** end-gauge calibration + §H.1.7 second-order curvature term ($\approx 11.84\,\mathrm{nm}$ / $33.81\,\mathrm{nm}$), **H.2** simultaneous correlated $(R, X, Z)$ with rank-2 $3\times 3$ PSD validation, **H.3** thermometer OLS calibration with $r = -0.930$ and affine `Temperature`, **H.4** radioactivity counting with Poisson cross-check and `Activity` (`Bq`) vs. `Frequency` (`Hz`) kind isolation | `tests/nist_gum_examples.rs` | End-to-end metrology conformance against all four published NIST / BIPM GUM Annex H worked examples |
