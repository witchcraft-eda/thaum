# Lie-Group Geometry on $\mathrm{SO}(3)$ / $\mathrm{SE}(3)$, Exact Tangent-Space AD, and Second-Order `HyperDual` Calculus

This note provides the mathematical definitions and proofs behind `thaum-geometry` and `thaum-autodiff`:

1. Active right-handed $\mathrm{SO}(3)$ and $\mathrm{SE}(3)$ frame conventions, phantom-type composition laws, and rigid-motion invariants.
2. Unit-quaternion double cover $\mathrm{Spin}(3) \to \mathrm{SO}(3)$, exponential/logarithm charts with small-angle analytic continuations, product-chart pose updates (`PoseIncrement`) vs. $\mathrm{SE}(3)$ twists, and exact right/left $\mathrm{SO}(3)$ Jacobians ($J_r, J_l, J_r^{-1}, J_l^{-1}$).
3. Exact first-order tangent-space automatic differentiation on $\mathrm{SO}(3)$ and $\mathrm{SE}(3)$ via dual unit quaternions (`BodyUpdate` and `WorldUpdate` charts).
4. Exact second-order forward-mode automatic differentiation via `HyperDual<F>` and typed univariate/multivariate derivatives (`SecondDerivative<X, Y>`, `TypedHessian<S, Y>`).

All symbol names, conventions, sign choices, thresholds, and file paths match the implementation verbatim.

---

## 1. Active Right-Handed $\mathrm{SO}(3)$ / $\mathrm{SE}(3)$ and Frame Composition Invariants

**Implementation:** `crates/thaum-geometry/src/lib.rs`, `rotation.rs`, `pose.rs`, `point.rs`, `unframed.rs`.

### 1.1 Column-Vector and Rigid-Point Action

Every rotation in `thaum-geometry` (`FrameRotation<A, B, Q>`, `Rotation3<F>`) is an **active, right-handed proper rotation** ($\det R = +1$, $R^T R = I_3$) acting on column vectors from source frame $A$ to destination frame $B$:

$$v_B = R_{A \to B}\, v_A.$$

Every rigid transform `RigidTransform3<A, B, Q>` stores a pair `(rotation: FrameRotation<A, B, Q>, translation: Vector<Q::Length, 3, B>)` with translation expressed in destination frame $B$. Its actions on affine points (`Point3<A, P>`) and free vectors (`Vector<V, 3, A>`) are:

$$p_B = T_{A \to B}(p_A) = R_{A \to B}\, p_A + t_B, \qquad v_B = R_{A \to B}\, v_A.$$

Free vectors (such as forces, displacements, and instantaneous velocities) rotate without translation (`RigidTransform3::transform_vector` delegates directly to `self.rotation * vector`). Moving-frame Coriolis/transport terms are deliberately excluded so kinematics remain explicit.

### 1.2 Phantom-Type Frame Composition Order

`FrameRotation<A, B, Q>` stores `[Q::Number; 4]` with zero-sized `PhantomData<fn(A) -> B>` (`#[repr(transparent)]`). Both `FrameRotation` and `RigidTransform3` enforce exact frame matching at compile time in **mathematical operator-composition order** (`b * a` applies `a` first, then `b`):

- **`FrameRotation` multiplication (`crates/thaum-geometry/src/rotation.rs`):**
  ```rust
  impl<A, B, C, Q: FamilyTypes + Merge<P>, P: FamilyTypes> Mul<FrameRotation<A, B, P>>
      for FrameRotation<B, C, Q>
  {
      type Output = FrameRotation<A, C, Common<Q, P>>;
      fn mul(self, rhs: FrameRotation<A, B, P>) -> Self::Output {
          self.try_compose(rhs)...
      }
  }
  ```
  Writing `r_bc * r_ab` requires the **left operand's source frame** (`B` in `FrameRotation<B, C>`) to match the **right operand's destination frame** (`B` in `FrameRotation<A, B>`). Thus, for `FrameRotation<C, D> * FrameRotation<A, B>` to type-check, the compiler requires $C = B$, and the output type is `FrameRotation<A, D>`. Applying to $v_A \in \texttt{Vector<V, 3, A>}$ satisfies exact associativity:

  $$(R_{B \to C} \cdot R_{A \to B})\, v_A = R_{B \to C}\bigl(R_{A \to B}\, v_A\bigr) \in \texttt{Vector<..., 3, C>}.$$

- **Reading-order composition (`then` / `try_then`):** `r_ab.then(r_bc)` takes `self: FrameRotation<A, B, Q>` and `next: FrameRotation<B, C, P>` and internally executes `quaternion::compose(left = next, right = self)` $= R_{B \to C} R_{A \to B} : A \to C$.
- **`RigidTransform3` multiplication (`crates/thaum-geometry/src/pose.rs`):**
  ```rust
  impl<A, B, C, Q: FamilyTypes + Merge<P>, P: FamilyTypes> Mul<RigidTransform3<A, B, P>>
      for RigidTransform3<B, C, Q>
  {
      type Output = RigidTransform3<A, C, Common<Q, P>>;
      fn mul(self, rhs: RigidTransform3<A, B, P>) -> Self::Output { ... }
  }
  ```
  Let $T_{A \to B} = (R_1, t_1)$ and $T_{B \to C} = (R_2, t_2)$. Then for any point $p_A$:

  $$T_{B \to C}\bigl(T_{A \to B}(p_A)\bigr) = R_2(R_1 p_A + t_1) + t_2 = (R_2 R_1)\, p_A + (R_2 t_1 + t_2),$$

  matching `RigidTransform3::from_parts(left.rotation * right.rotation, left.rotation * right.translation + left.translation)`.
- **Group inverse:**
  - `FrameRotation<A, B, Q>::inverse(self) -> FrameRotation<B, A, Q>` conjugates the unit quaternion ($R_{B \to A} = R_{A \to B}^T$).
  - `RigidTransform3<A, B, Q>::inverse(self) -> RigidTransform3<B, A, Q>` returns $(R_{A \to B}^{-1},\, -R_{A \to B}^{-1} t_B)$, satisfying
    $$(R^{-1}, -R^{-1} t) \circ (R, t) = (I, -R^{-1} t + R^{-1} t) = (I, 0).$$

---

## 2. Unit-Quaternion Double Cover, Exponential/Logarithm, Product Chart, and $\mathrm{SO}(3)$ Jacobians

**Implementation:** `crates/thaum-geometry/src/quaternion.rs`, `state.rs`, `unframed.rs`.

### 2.1 Double Cover $S^3 \to \mathrm{SO}(3)$ and Sandwich Action

Rotations are stored as unit quaternions $q = [w, x, y, z] = (w, \mathbf{u}) \in S^3 \subset \mathbb{H}$ with $\|q\|^2 = w^2 + x^2 + y^2 + z^2 = 1$. Hamilton multiplication (`quaternion::product`) is

$$(w_1, \mathbf{u}_1) \otimes (w_2, \mathbf{u}_2) = \bigl(w_1 w_2 - \mathbf{u}_1 \cdot \mathbf{u}_2,\; w_1 \mathbf{u}_2 + w_2 \mathbf{u}_1 + \mathbf{u}_1 \times \mathbf{u}_2\bigr),$$

and conjugation (`quaternion::conjugate`) is $q^* = (w, -\mathbf{u}) = q^{-1}$ on $S^3$. The covering homomorphism $\Phi : S^3 \to \mathrm{SO}(3)$ maps $q$ to the linear operator

$$\Phi(q)(v) := \operatorname{vec}\bigl(q \otimes (0, v) \otimes q^*\bigr), \qquad v \in \mathbb{R}^3.$$

**Proposition 2.1 (Rodrigues Sandwich Expansion and Double Cover).** *For $q = (w, \mathbf{u}) \in S^3$ and $v \in \mathbb{R}^3$:*
1. $\Phi(q)(v) = v + 2 w (\mathbf{u} \times v) + 2 \mathbf{u} \times (\mathbf{u} \times v)$.
2. $\Phi(q_1 \otimes q_2) = \Phi(q_1) \circ \Phi(q_2)$ and $\ker\Phi = \{+1, -1\}$, so $q$ and $-q$ represent the identical rotation in $\mathrm{SO}(3)$.

*Proof.* Direct Hamilton expansion using $w^2 = 1 - \|\mathbf{u}\|^2$ and the BAC–CAB identity $\mathbf{u} \times (\mathbf{u} \times v) = (\mathbf{u} \cdot v)\mathbf{u} - \|\mathbf{u}\|^2 v$:

$$\begin{aligned}
\operatorname{vec}\bigl((w, \mathbf{u}) \otimes (0, v) \otimes (w, -\mathbf{u})\bigr)
&= \operatorname{vec}\bigl((-\mathbf{u} \cdot v,\; w v + \mathbf{u} \times v) \otimes (w, -\mathbf{u})\bigr) \\
&= (\mathbf{u} \cdot v)\mathbf{u} + w^2 v + w(\mathbf{u} \times v) - w(v \times \mathbf{u}) - (\mathbf{u} \times v) \times \mathbf{u} \\
&= \bigl(1 - \|\mathbf{u}\|^2\bigr)v + (\mathbf{u} \cdot v)\mathbf{u} + 2w(\mathbf{u} \times v) + \mathbf{u} \times (\mathbf{u} \times v) \\
&= v + 2w(\mathbf{u} \times v) + 2\mathbf{u} \times (\mathbf{u} \times v).
\end{aligned}$$

Associativity of $\mathbb{H}$ and $(q_1 \otimes q_2)^* = q_2^* \otimes q_1^*$ give $\Phi(q_1 \otimes q_2) = \Phi(q_1)\Phi(q_2)$, and $\Phi(-q) = (-1)^2 \Phi(q) = \Phi(q)$. In `quaternion::rotate`, each output coordinate expands this formula into 7 unrounded 4-factor products passed to `N::sum_products`, preventing intermediate underflow or overflow when a small component multiplies a large vector. $\blacksquare$

### 2.2 Exponential Map $\exp([u]_\times)$ and Principal Logarithm $\log(R)$

For a rotation vector $u = \theta \hat{n} \in \mathbb{R}^3$ ($\theta = \|u\|_2 \ge 0$), the skew-symmetric matrix $[u]_\times \in \mathfrak{so}(3)$ satisfies $[u]_\times v = u \times v$ and $[u]_\times^3 = -\theta^2 [u]_\times$. The matrix exponential yields Rodrigues' formula

$$\exp([u]_\times) = I + \frac{\sin\theta}{\theta}[u]_\times + \frac{1 - \cos\theta}{\theta^2}[u]_\times^2,$$

which lifts under $\Phi$ to the unit quaternion (`quaternion::from_scaled_axis`):

$$q(u) = \left(\cos\frac{\theta}{2},\; \frac{\sin(\theta/2)}{\theta}\, u\right).$$

- **Small-angle analytic continuation (`scale < 1e-4` in `quaternion::from_scaled_axis`):** Let $\sigma = \|u\|^2 = \theta^2$ where `scale` $= \|u\|_\infty < 10^{-4}$, so $\theta \le \sqrt{3} \cdot 10^{-4}$ and $\theta^6 \le 2.7 \times 10^{-23}$. Evaluating the exact Maclaurin polynomials

  $$\cos\frac{\theta}{2} = 1 - \frac{\theta^2}{8} + \frac{\theta^4}{384} + O(\theta^6), \qquad \frac{\sin(\theta/2)}{\theta} = \frac{1}{2} - \frac{\theta^2}{48} + \frac{\theta^4}{3840} + O(\theta^6)$$

  has truncation error bounded by $\frac{\theta^6}{46080} < 6 \times 10^{-28} \ll \varepsilon_{\text{f64}}$ and avoids evaluating $\sqrt{0}$ at $u = 0$, thereby preserving exact first-order AD derivatives at the identity!
- **Overflow-safe large-angle path (`scale >= 1e-4`):** Scales $u$ by `scale` $= \|u\|_\infty$ before taking the Euclidean norm, and halves `norm` before multiplying back by `scale` so a representable half-angle $\theta/2$ does not spuriously overflow.
- **Principal logarithm (`quaternion::scaled_axis`):** Enforces the principal branch $\theta \in [0, \pi]$ by flipping the quaternion hemisphere whenever $w < 0$ ($q \leftarrow -q$, so $w \ge 0$ and $\theta/2 \in [0, \pi/2]$). Let $s = x^2 + y^2 + z^2 = \sin^2(\theta/2)$:
  - When $s \ge 10^{-8}$, computes $\text{factor} = \frac{2 \operatorname{atan2}(\sqrt{s}, w)}{\sqrt{s}}$ and returns $\text{factor} \cdot (x, y, z)$.
  - When $s < 10^{-8}$, uses the analytic continuation of $\frac{2\arcsin(\sqrt{s})}{\sqrt{s}}$:
    $$\frac{2\arcsin(\sqrt{s})}{\sqrt{s}} = 2 + \frac{1}{3}s + \frac{3}{20}s^2 + \frac{5}{56}s^3 + \cdots,$$
    truncated after the $s^2$ term with remainder bounded by $\frac{5}{56} s^3 < 9 \times 10^{-26} \ll \varepsilon_{\text{f64}}$, again preserving exact derivatives at identity $s = 0$.
- **Multi-stage path history (`rotation_history` in `state.rs`):** Reversing a two-stage step `StepPath::TwoStages { first, second }` composes the stage quaternions *without* canonicalizing the sign of $w$ to non-negative, recovering the traversed branch angle $2\operatorname{atan2}(\|\mathbf{u}\|, w) \in (0, 2\pi)$ when $w < 0$ (preventing a $200^\circ$ forward turn from collapsing to a $-160^\circ$ backward turn) and returning `Err(StateError::AmbiguousHistory)` if $\|\mathbf{u}\| \le 16\,\varepsilon$ near a full $2\pi$ turn or if only `StepPath::Endpoints` are known.

### 2.3 Product Chart `PoseIncrement<F>` vs. $\mathrm{SE}(3)$ Twist Exponential

In `crates/thaum-geometry/src/state.rs`, `RigidTransform3<A, B>` uses the **direct product manifold chart** $\mathbb{R}^3 \times \mathrm{SO}(3)$ via `PoseIncrement<F> = { translation: Vector<Length, 3, F>, rotation: Vector<Angle, 3, F> }`:

- **Body chart (`StateSpace<BodyUpdate>`, increment in source frame $A$):**
  $$(R, t) \boxplus_B (\delta t_A, \delta\theta_A) = \bigl(R \exp([\delta\theta_A]_\times),\; t + R\,\delta t_A\bigr),$$
  $$(R, t) \boxminus_B (R_{\text{ref}}, t_{\text{ref}}) = \bigl(R_{\text{ref}}^{-1}(t - t_{\text{ref}}),\; \log(R_{\text{ref}}^{-1} R)\bigr).$$
- **World chart (`StateSpace<WorldUpdate>`, increment in destination frame $B$):**
  $$(R, t) \boxplus_W (\delta t_B, \delta\theta_B) = \bigl(\exp([\delta\theta_B]_\times) R,\; t + \delta t_B\bigr),$$
  $$(R, t) \boxminus_W (R_{\text{ref}}, t_{\text{ref}}) = \bigl(t - t_{\text{ref}},\; \log(R R_{\text{ref}}^{-1})\bigr).$$

**Distinction from the $\mathrm{SE}(3)$ twist exponential:** The Lie-group exponential on $\mathrm{SE}(3)$ for a twist $\xi = (v, \omega) \in \mathfrak{se}(3)$ is $\exp(\widehat{\xi}) = \bigl(\exp([\omega]_\times),\, J_l(\omega) v\bigr)$, which couples rotation into translation through the left Jacobian $J_l(\omega)$. By contrast, `PoseIncrement<F>` is a **decoupled product chart**: translational increments are pure Cartesian displacements (rotated by the *reference* orientation $R$ in `BodyUpdate`, or added directly in `WorldUpdate`), independent of $\delta\theta$. Accordingly, in `pose_rates!` (`state.rs`):
- Under `WorldUpdate`, translation rates pass through unchanged while angular rates transform via $J_l^{-1}(u)$ / $J_l(u)$.
- Under `BodyUpdate`, at chart coordinate `at = (u_t, u_r)` with $R_{\text{step}} = \exp([u_r]_\times)$, the instantaneous body velocity $v_{\text{body}}$ expressed in the rotated body frame maps to the reference body frame via $\dot{u}_t = R_{\text{step}} v_{\text{body}}$ (`rate_to_chart`) and inversely $v_{\text{body}} = R_{\text{step}}^{-1} \dot{u}_t$ (`rate_from_chart`), while angular rates transform via $J_r^{-1}(u_r)$ / $J_r(u_r)$.

### 2.4 Derivation of the $\mathrm{SO}(3)$ Chart Jacobians $J_r, J_l$ and Inverses $J_r^{-1}, J_l^{-1}$

Consider a smooth curve $u(t) \in \mathbb{R}^3$ on the principal ball $\|u\| < \pi$.

**Theorem 2.2 ($\mathrm{SO}(3)$ Right and Left Jacobians and Their Exact Inverses).** *Let $\theta = \|u\|_2 \in [0, \pi)$ and let $s = -1$ for the body chart $R(t) = R_0 \exp([u(t)]_\times)$ (right Jacobian $J_r$) and $s = +1$ for the world chart $R(t) = \exp([u(t)]_\times) R_0$ (left Jacobian $J_l$). Then:*
1. *The physical angular velocity $\omega$ (body-frame $[\omega_b]_\times = R^T \dot{R}$ for $s = -1$; world-frame $[\omega_w]_\times = \dot{R} R^T$ for $s = +1$) satisfies $\omega = J_s(u)\,\dot{u}$, where*
   $$J_s(u) = I + s\,\frac{1 - \cos\theta}{\theta^2}\,[u]_\times + \frac{1 - \sin\theta / \theta}{\theta^2}\,[u]_\times^2.$$
2. *Its exact inverse $\dot{u} = J_s^{-1}(u)\,\omega$ exists for all $\theta \in [0, 2\pi)$ and has closed form*
   $$J_s^{-1}(u) = I - \frac{s}{2}\,[u]_\times + \frac{1 - (\theta / 2)\cot(\theta / 2)}{\theta^2}\,[u]_\times^2.$$

*Proof.*
**Part 1 (Forward Jacobians):** By Duhamel's formula for the derivative of the matrix exponential,

$$\exp(-[u]_\times)\,\frac{d}{dt}\exp([u]_\times) = \int_0^1 \exp(-\tau[u]_\times)\,[\dot{u}]_\times\,\exp(\tau[u]_\times)\,d\tau = \left[\int_0^1 \exp(-\tau[u]_\times)\,\dot{u}\,d\tau\right]_\times,$$

since $\operatorname{Ad}_{\exp(-\tau[u]_\times)}([\dot{u}]_\times) = [\exp(-\tau[u]_\times)\dot{u}]_\times$. Similarly, $\left(\frac{d}{dt}\exp([u]_\times)\right)\exp(-[u]_\times) = \left[\int_0^1 \exp(+\tau[u]_\times)\,\dot{u}\,d\tau\right]_\times$. Substituting Rodrigues' formula $\exp(s\tau[u]_\times) = I + s\frac{\sin(\tau\theta)}{\theta}[u]_\times + \frac{1 - \cos(\tau\theta)}{\theta^2}[u]_\times^2$ and integrating term by term over $\tau \in [0, 1]$:

$$\int_0^1 \frac{\sin(\tau\theta)}{\theta}\,d\tau = \frac{1 - \cos\theta}{\theta^2}, \qquad \int_0^1 \frac{1 - \cos(\tau\theta)}{\theta^2}\,d\tau = \frac{1 - \sin\theta/\theta}{\theta^2},$$

which gives $J_s(u) = I + a\,[u]_\times + b\,[u]_\times^2$ with $a = s\frac{1 - \cos\theta}{\theta^2}$ and $b = \frac{1 - \sin\theta/\theta}{\theta^2}$.

**Part 2 (Exact Inverse):** Seek $J_s^{-1}(u) = I + \alpha\,[u]_\times + \beta\,[u]_\times^2$. Using $[u]_\times^3 = -\theta^2 [u]_\times$ and $[u]_\times^4 = -\theta^2 [u]_\times^2$, the product $(I + a[u]_\times + b[u]_\times^2)(I + \alpha[u]_\times + \beta[u]_\times^2) = I$ is equivalent to the two scalar equations:

$$\begin{aligned}
a(1 - \theta^2\beta) + \alpha(1 - \theta^2 b) &= 0, \\
\theta^2 b + \theta^2\beta(1 - \theta^2 b) + \theta^2 a \alpha &= 0.
\end{aligned}$$

Set $\tau = \theta / 2$ (so $\theta = 2\tau$, $\theta^2 = 4\tau^2$), $\alpha = -\frac{s}{2}$, and $\beta = \frac{1 - \tau\cot\tau}{4\tau^2}$. Then:
- $a = s\frac{2\sin^2\tau}{4\tau^2} = s\frac{\sin^2\tau}{2\tau^2}$,
- $1 - \theta^2 b = \frac{\sin(2\tau)}{2\tau} = \frac{\sin\tau\cos\tau}{\tau}$,
- $1 - \theta^2\beta = \tau\cot\tau = \frac{\tau\cos\tau}{\sin\tau}$.

Substituting into the $[u]_\times$ equation:

$$a(1 - \theta^2\beta) + \alpha(1 - \theta^2 b) = s\frac{\sin^2\tau}{2\tau^2}\cdot\frac{\tau\cos\tau}{\sin\tau} - \frac{s}{2}\cdot\frac{\sin\tau\cos\tau}{\tau} = 0.$$

Substituting into the $[u]_\times^2$ equation (using $s^2 = 1$):

$$\theta^2 b + \theta^2\beta(1 - \theta^2 b) + \theta^2 a \alpha = \left(1 - \frac{\sin\tau\cos\tau}{\tau}\right) + \left(1 - \frac{\tau\cos\tau}{\sin\tau}\right)\frac{\sin\tau\cos\tau}{\tau} - \sin^2\tau = 1 - \cos^2\tau - \sin^2\tau = 0.$$

Hence $J_s(u) J_s^{-1}(u) = I$ identically on $[0, 2\pi)$. $\blacksquare$

**Small-Angle Taylor Continuation and Cancellation Elimination (`angular_rate` in `crates/thaum-geometry/src/state.rs`):**
- **Principal-branch guard:** Returns `None` whenever $\theta > \pi (1 + 4\,\varepsilon_F)$, matching the principal branch of `difference()` and preventing ODE steps from crossing the cut.
- **Taylor branch (`theta < 0.01`):** Direct evaluation of $(1 - \cos\theta)/\theta^2$, $(1 - \sin\theta/\theta)/\theta^2$, and $(1 - (\theta/2)\cot(\theta/2))/\theta^2$ suffers $0/0$ catastrophic cancellation as $\theta \to 0$. Using the Maclaurin expansions (with Bernoulli numbers $B_2 = 1/6, B_4 = -1/30, B_6 = 1/42$ for $x\cot x = \sum_{n \ge 0} \frac{(-1)^n 2^{2n} B_{2n}}{(2n)!} x^{2n}$):

| Coefficient | Exact Formula | Polynomial Used for $\theta < 0.01$ | Truncation Error at $\theta = 10^{-2}$ |
| :--- | :--- | :--- | :--- |
| Forward $a$ | $s\,(1 - \cos\theta)/\theta^2$ | $s\left(\frac{1}{2} - \frac{\theta^2}{24} + \frac{\theta^4}{720}\right)$ | $\le \frac{\theta^6}{40320} \approx 2.5 \times 10^{-17} < \frac{1}{2}\varepsilon_{\text{f64}}$ |
| Forward $b$ | $(1 - \sin\theta/\theta)/\theta^2$ | $\frac{1}{6} - \frac{\theta^2}{120} + \frac{\theta^4}{5040}$ | $\le \frac{\theta^6}{362880} \approx 2.8 \times 10^{-18} \ll \varepsilon_{\text{f64}}$ |
| Inverse $\alpha$ | $-s/2$ | $-s/2$ | $0$ (exact) |
| Inverse $\beta$ | $\bigl(1 - (\theta/2)\cot(\theta/2)\bigr)/\theta^2$ | $\frac{1}{12} + \frac{\theta^2}{720} + \frac{\theta^4}{30240}$ | $\le \frac{|B_8|\,\theta^6}{8!} \approx 8.3 \times 10^{-19} \ll \varepsilon_{\text{f64}}$ |

Thus `angular_rate` achieves full `f64` machine accuracy seamlessly across $[0, \pi]$.

---

## 3. Exact First-Order Tangent-Space AD on $\mathrm{SO}(3)$ and $\mathrm{SE}(3)$

**Implementation:** `crates/thaum-geometry/src/differentiation.rs`, `crates/thaum-geometry/src/quaternion.rs`, `crates/thaum-geometry/src/promotion.rs`.

First-order perturbations of rotations are represented in the algebra of **dual quaternions** $\mathbb{H}[\varepsilon] / (\varepsilon^2)$:

$$\hat{q} = q + \varepsilon \dot{q} \in \mathbb{H}[\varepsilon]/(\varepsilon^2), \qquad q, \dot{q} \in \mathbb{H},\quad \varepsilon^2 = 0,$$

stored componentwise as `[Dual<F, F>; 4]` (wrapped in `DualRotation3<F>` or `FrameRotation<A, B, family::$p::Perturbations>`).

### 3.1 Tangent Pushforward (Seeding) and Pullback (Splitting)

For a unit quaternion $q \in S^3$ representing $R_{A \to B} = \Phi(q)$:

- **Body chart (`BodyUpdate`, perturbation $\delta\theta_A \in \mathbb{R}^3$ in source frame $A$):**
  $$\text{seed\_body\_quaternion}(q, \delta\theta_A): \quad \dot{q} = \frac{1}{2}\, q \otimes (0, \delta\theta_A),$$
  $$\text{split\_body\_quaternion}(q + \varepsilon\dot{q}): \quad \delta\theta_A = 2\,\operatorname{vec}\bigl(q^* \otimes \dot{q}\bigr).$$
- **World chart (`WorldUpdate`, perturbation $\delta\theta_B \in \mathbb{R}^3$ in destination frame $B$):**
  $$\text{seed\_world\_quaternion}(q, \delta\theta_B): \quad \dot{q} = \frac{1}{2}\, (0, \delta\theta_B) \otimes q,$$
  $$\text{split\_world\_quaternion}(q + \varepsilon\dot{q}): \quad \delta\theta_B = 2\,\operatorname{vec}\bigl(\dot{q} \otimes q^*\bigr).$$

**Theorem 3.1 (Unit-Norm Orthogonality and Exact Pushforward/Pullback Inversion).** *Let $q \in S^3$ ($\|q\| = 1$) and let $\delta\theta \in \mathbb{R}^3$.*
1. *Both `seed_body_quaternion` and `seed_world_quaternion` produce tangents strictly orthogonal to $q$ in $\mathbb{R}^4$: $q \cdot \dot{q} = 0$. Consequently, $\hat{q} = q + \varepsilon\dot{q}$ is a **unit dual quaternion**:*
   $$\|\hat{q}\|^2 = \hat{q} \otimes \hat{q}^* = \|q\|^2 + 2\varepsilon(q \cdot \dot{q}) = 1 + 0\varepsilon.$$
2. *`split_body_quaternion` is the exact inverse of `seed_body_quaternion`, and `split_world_quaternion` is the exact inverse of `seed_world_quaternion`.*
3. *Under `BodyUpdate` and `WorldUpdate`, `seed_*_quaternion` equals the exact first-order jet of the Lie-group retraction curve:*
   $$q \otimes \exp_{\mathbb{H}}\!\left(\frac{t}{2}(0, \delta\theta_A)\right) = q + \frac{t}{2}\, q \otimes (0, \delta\theta_A) + O(t^2),$$
   $$\exp_{\mathbb{H}}\!\left(\frac{t}{2}(0, \delta\theta_B)\right) \otimes q = q + \frac{t}{2}\, (0, \delta\theta_B) \otimes q + O(t^2).$$

*Proof.*
1. For any $q \in \mathbb{H}$ and pure imaginary quaternion $p = (0, \delta\theta)$ (which satisfies $p^* = -p$), the Euclidean inner product in $\mathbb{R}^4$ is $a \cdot b = \operatorname{Re}(a^* \otimes b) = \operatorname{Re}(a \otimes b^*)$. Therefore:
   - Body chart: $q \cdot \dot{q} = \frac{1}{2}\operatorname{Re}\bigl(q^* \otimes q \otimes p\bigr) = \frac{1}{2}\|q\|^2 \operatorname{Re}(p) = 0$.
   - World chart: $q \cdot \dot{q} = \frac{1}{2}\operatorname{Re}\bigl((p \otimes q) \otimes q^*\bigr) = \frac{1}{2}\|q\|^2 \operatorname{Re}(p) = 0$.
   Hence $\|\hat{q}\|^2 = (q + \varepsilon\dot{q}) \cdot (q + \varepsilon\dot{q}) = \|q\|^2 + 2\varepsilon(q \cdot \dot{q}) = 1$.
2. Because $q^* \otimes q = q \otimes q^* = 1$ on $S^3$:
   - Body pullback: $2\operatorname{vec}\bigl(q^* \otimes \frac{1}{2}(q \otimes (0, \delta\theta_A))\bigr) = \operatorname{vec}(0, \delta\theta_A) = \delta\theta_A$.
   - World pullback: $2\operatorname{vec}\bigl(\frac{1}{2}((0, \delta\theta_B) \otimes q) \otimes q^*\bigr) = \operatorname{vec}(0, \delta\theta_B) = \delta\theta_B$.
3. By definition of the quaternion exponential, $\exp_{\mathbb{H}}\!\bigl(\frac{t}{2}(0, \delta\theta)\bigr) = \bigl(\cos\frac{t\|\delta\theta\|}{2},\, \sin\frac{t\|\delta\theta\|}{2}\frac{\delta\theta}{\|\delta\theta\|}\bigr) = (1, \mathbf{0}) + \frac{t}{2}(0, \delta\theta) + O(t^2)$. Multiplying on the right (body) or left (world) by $q$ yields the claimed jets. $\blacksquare$

### 3.2 Exact Tangent Propagation under Composition, Inversion, and Vector Rotation

**Theorem 3.2 (Exact Dual-Quaternion AD Functoriality).** *Let $\hat{q}_1 = q_1 + \varepsilon\dot{q}_1$, $\hat{q}_2 = q_2 + \varepsilon\dot{q}_2$ be unit dual quaternions ($q_i \in S^3$, $q_i \cdot \dot{q}_i = 0$) and $\hat{v} = v + \varepsilon\dot{v}$ be a dual 3-vector. Then:*
1. **Product closure:** $\hat{q}_1 \otimes \hat{q}_2 = (q_1 \otimes q_2) + \varepsilon(\dot{q}_1 \otimes q_2 + q_1 \otimes \dot{q}_2)$ is again a unit dual quaternion, so `quaternion::normalize` inside `quaternion::compose` leaves both primal and tangent components unchanged (up to floating-point normalization).
2. **Inversion:** $\hat{q}^* = q^* + \varepsilon\dot{q}^*$ satisfies $\hat{q} \otimes \hat{q}^* = 1 + 0\varepsilon$ and induces the exact inverse chart Jacobians:
   - $\mathrm{Body} \to \mathrm{World}$ of $R \mapsto R^{-1}$: $2\operatorname{vec}(\dot{q}^* \otimes q) = 2\operatorname{vec}\bigl(-\frac{1}{2}(0, \delta\theta_A) \otimes q^* \otimes q\bigr) = -\delta\theta_A$ (Jacobian $-I_3$).
   - $\mathrm{Body} \to \mathrm{Body}$ of $R \mapsto R^{-1}$: $2\operatorname{vec}(q \otimes \dot{q}^*) = -q \otimes (0, \delta\theta_A) \otimes q^* = -R\,\delta\theta_A$ (Jacobian $-R$).
3. **Chart conversion of the identity map $R \mapsto R$:**
   - $\mathrm{Body} \to \mathrm{World}$: $2\operatorname{vec}(\dot{q} \otimes q^*) = \operatorname{vec}(q \otimes (0, \delta\theta_A) \otimes q^*) = R\,\delta\theta_A$ (Jacobian $R$).
   - $\mathrm{World} \to \mathrm{Body}$: $2\operatorname{vec}(q^* \otimes \dot{q}) = \operatorname{vec}(q^* \otimes (0, \delta\theta_B) \otimes q) = R^T\,\delta\theta_B$ (Jacobian $R^T$).
4. **Vector sandwich action:** Evaluating `quaternion::rotate` on $(\hat{q}, \hat{v})$ computes $\hat{v}_B = \operatorname{vec}(\hat{q} \otimes (0, \hat{v}_A) \otimes \hat{q}^*)$ with exact tangent:
   - In `BodyUpdate` ($\dot{q} = \frac{1}{2} q \otimes (0, \delta\theta_A)$):
     $$\dot{v}_B = R\,\dot{v}_A + R(\delta\theta_A \times v_A) = \left.\frac{d}{dt}\right|_{t=0} \bigl(R \exp(t[\delta\theta_A]_\times)(v_A + t\dot{v}_A)\bigr).$$
   - In `WorldUpdate` ($\dot{q} = \frac{1}{2} (0, \delta\theta_B) \otimes q$):
     $$\dot{v}_B = R\,\dot{v}_A + \delta\theta_B \times (R v_A) = \left.\frac{d}{dt}\right|_{t=0} \bigl(\exp(t[\delta\theta_B]_\times) R (v_A + t\dot{v}_A)\bigr).$$

*Proof.*
1. Using the multiplicative norm of quaternions in $\mathbb{H}[\varepsilon]/(\varepsilon^2)$: $\|\hat{q}_1 \otimes \hat{q}_2\|^2 = \|\hat{q}_1\|^2 \|\hat{q}_2\|^2 = (1 + 0\varepsilon)(1 + 0\varepsilon) = 1 + 0\varepsilon$, so $(q_1 \otimes q_2) \cdot (\dot{q}_1 \otimes q_2 + q_1 \otimes \dot{q}_2) = 0$.
2. Since $(q \otimes p)^* = p^* \otimes q^* = -p \otimes q^*$ for $p = (0, \delta\theta_A)$, substituting $\dot{q}^* = -\frac{1}{2}(0, \delta\theta_A) \otimes q^*$ directly produces both inverse chart formulas.
3. Follows directly from $\Phi(q)(v) = \operatorname{vec}(q \otimes (0, v) \otimes q^*)$ and $\Phi(q^*) = \Phi(q)^T = R^T$.
4. Expand the $\varepsilon^1$ coefficient of $\hat{q} \otimes (0, \hat{v}_A) \otimes \hat{q}^*$:
   $$\dot{q} \otimes (0, v_A) \otimes q^* + q \otimes (0, \dot{v}_A) \otimes q^* + q \otimes (0, v_A) \otimes \dot{q}^*.$$
   In `BodyUpdate`, set $p = (0, \delta\theta_A)$ so $\dot{q} = \frac{1}{2} q \otimes p$ and $\dot{q}^* = -\frac{1}{2} p \otimes q^*$:
   $$\dot{q} \otimes (0, v_A) \otimes q^* + q \otimes (0, v_A) \otimes \dot{q}^* = \frac{1}{2}\, q \otimes \bigl(p \otimes (0, v_A) - (0, v_A) \otimes p\bigr) \otimes q^*.$$
   For any two pure quaternions $(0, a), (0, b)$, their commutator is $(0, a) \otimes (0, b) - (0, b) \otimes (0, a) = (0, 2 a \times b)$. Canceling the factor of $2$ gives $q \otimes (0, \delta\theta_A \times v_A) \otimes q^* = (0, R(\delta\theta_A \times v_A))$, and adding the $\dot{v}_A$ term yields $\dot{v}_B = R\,\dot{v}_A + R(\delta\theta_A \times v_A)$.
   In `WorldUpdate`, set $p = (0, \delta\theta_B)$, $\dot{q} = \frac{1}{2} p \otimes q$, $\dot{q}^* = -\frac{1}{2} q^* \otimes p$, and $(0, v_B) = q \otimes (0, v_A) \otimes q^*$:
   $$\dot{q} \otimes (0, v_A) \otimes q^* + q \otimes (0, v_A) \otimes \dot{q}^* = \frac{1}{2}\bigl(p \otimes (0, v_B) - (0, v_B) \otimes p\bigr) = (0, \delta\theta_B \times v_B).$$
   By the chain rule on smooth compositions of quaternion products, inversions, exponentials, logarithms, and vector rotations (all evaluated over the ring $\mathbb{R}[\varepsilon]/(\varepsilon^2)$), any smooth composite function $f$ on $\mathrm{SO}(3)$ satisfies exact agreement with the chart directional derivative $\left.\frac{d}{dt}\right|_{t=0} f(R \boxplus t\,\delta\theta)$. $\blacksquare$

### 3.3 `SE(3)` Product-Chart AD for `RigidTransform3<A, B>`

In `crates/thaum-geometry/src/differentiation.rs`:
- **`BodyUpdate` seeding (`DifferentiableState<BodyUpdate>`):** Differentiating the curve $(R \exp(t[\delta\theta_A]_\times),\, t_B + t R\,\delta t_A)$ at $t = 0$ seeds `rotation` via `seed_body_quaternion(q, direction.rotation)` and seeds `translation` with tangent $R\,\delta t_A$ (`self.rotation().try_transform_vector(direction.translation)`).
- **`BodyUpdate` splitting (`SeededState<BodyUpdate>`):** Splits `rotation` via `split_body_quaternion` to obtain $(R, \delta\theta_A)$ and transforms the destination-frame translation tangent $\dot{t}_B$ back to frame $A$ via $\delta t_A = R^{-1} \dot{t}_B$.
- **`WorldUpdate` seeding/splitting:** Differentiating $(\exp(t[\delta\theta_B]_\times) R,\, t_B + t\,\delta t_B)$ seeds/splits `rotation` via `seed_world_quaternion` / `split_world_quaternion` and `translation` directly with $\delta t_B$.

Because both charts correspond to the exact tangent spaces of `RigidTransform3`'s `StateSpace<BodyUpdate>` and `StateSpace<WorldUpdate>` retractions, `linearize_state` computes exact analytical Jacobians for arbitrary multi-link kinematic chains and composite `state_space!` structs (such as `Robot` and nested `FleetMember` with `#[state_space(local)]`).

---

## 4. Second-Order Typed Automatic Differentiation (`HyperDual<F>`)

**Implementation:** `crates/thaum-autodiff/src/hyper_dual.rs`.

### 4.1 The Hyper-Dual Algebra $\mathcal{H} = \mathbb{R}[\varepsilon_1, \varepsilon_2] / (\varepsilon_1^2, \varepsilon_2^2)$

`HyperDual<F>` represents an element of the 4-dimensional commutative, associative unital $\mathbb{R}$-algebra (Fike & Alonso, 2011):

$$\mathcal{H} := \mathbb{R}[\varepsilon_1, \varepsilon_2] / (\varepsilon_1^2, \varepsilon_2^2) = \bigl\{ a_0 + a_1 \varepsilon_1 + a_2 \varepsilon_2 + a_{12} \varepsilon_1 \varepsilon_2 : a_0, a_1, a_2, a_{12} \in \mathbb{R} \bigr\},$$

where $\varepsilon_1^2 = \varepsilon_2^2 = 0$ and $\varepsilon_1 \varepsilon_2 = \varepsilon_2 \varepsilon_1 \neq 0$ (and hence $(\varepsilon_1 \varepsilon_2)^2 = 0$).

- **Multiplication:**
  $$(a_0 + a_1 \varepsilon_1 + a_2 \varepsilon_2 + a_{12} \varepsilon_1 \varepsilon_2)(b_0 + b_1 \varepsilon_1 + b_2 \varepsilon_2 + b_{12} \varepsilon_1 \varepsilon_2) = a_0 b_0 + (a_1 b_0 + a_0 b_1)\varepsilon_1 + (a_2 b_0 + a_0 b_2)\varepsilon_2 + (a_{12} b_0 + a_1 b_2 + a_2 b_1 + a_0 b_{12})\varepsilon_1\varepsilon_2.$$
- **Division (units are elements with $b_0 \neq 0$):** Writing $q = a / b$ and $u_k = b_k / b_0$ ($k \in \{1, 2, 12\}$), equating coefficients in $q \cdot b = a$ yields the exact overflow-resistant recurrence implemented in `Div for HyperDual<F>`:
  $$q_0 = \frac{a_0}{b_0}, \quad q_1 = \frac{a_1}{b_0} - q_0 u_1, \quad q_2 = \frac{a_2}{b_0} - q_0 u_2, \quad q_{12} = \frac{a_{12}}{b_0} - q_1 u_2 - q_2 u_1 - q_0 u_{12}.$$
- **Univariate $C^2$ chain rule (`HyperDual::chain2`):** For any $C^2$ scalar function $g$ and $u = u_0 + u_1 \varepsilon_1 + u_2 \varepsilon_2 + u_{12} \varepsilon_1 \varepsilon_2$, truncating the Taylor series at the nilpotent ideal $(\varepsilon_1^2, \varepsilon_2^2)$ leaves only the terms of degree $\le 1$ in each generator:
  $$g(u) = g(u_0) + g'(u_0)\, u_1\,\varepsilon_1 + g'(u_0)\, u_2\,\varepsilon_2 + \bigl(g'(u_0)\, u_{12} + g''(u_0)\, u_1 u_2\bigr)\,\varepsilon_1 \varepsilon_2.$$
  For binary functions with potential coordinate overflow (`atan2`, `hypot`, `powf`), `hyper_dual.rs` normalizes by $r = \operatorname{hypot}(x, y)$ before propagating derivatives, avoiding spurious $r^2$ overflow.

### 4.2 Exact Extraction Theorem and Hessian Symmetry

**Theorem 4.1 (Exact First- and Second-Order Extraction without Truncation or Cancellation).** *Let $f : U \subseteq \mathbb{R}^n \to \mathbb{R}$ be a $C^2$ composition of elementary operations lifted to $\mathcal{H}$. For any $x \in U$ and directions $v, w \in \mathbb{R}^n$:*

$$f(x + v\,\varepsilon_1 + w\,\varepsilon_2) = f(x) + \bigl(\nabla f(x) \cdot v\bigr)\varepsilon_1 + \bigl(\nabla f(x) \cdot w\bigr)\varepsilon_2 + \bigl(v^T \nabla^2 f(x)\, w\bigr)\varepsilon_1 \varepsilon_2.$$

*In particular:*
1. *Univariate seeding `HyperDual::variable(x)` $= x + 1\varepsilon_1 + 1\varepsilon_2 + 0\varepsilon_1\varepsilon_2$ extracts $(f(x), f'(x), f'(x), f''(x))$ in a **single** pass.*
2. *Coordinate seeding $x + e_i \varepsilon_1 + e_j \varepsilon_2$ (via `HyperDual::partial1` on $x_i$ and `HyperDual::partial2` on $x_j$ for $i < j$, or `HyperDual::variable` on $x_i$ for $i = j$) extracts $(f(x), \partial_i f(x), \partial_j f(x), \partial_{ij}^2 f(x))$ with zero finite-difference truncation error and zero subtractive cancellation.*

*Proof.* Define the algebra homomorphism $\mathcal{J}_{x, v, w} : C^2(U) \to \mathcal{H}$ by
$$\mathcal{J}_{x, v, w}(f) = f(x) + D_v f(x)\,\varepsilon_1 + D_w f(x)\,\varepsilon_2 + D_v D_w f(x)\,\varepsilon_1 \varepsilon_2.$$
By the linearity of $D_v, D_w$, the Leibniz product rule
$$D_v D_w(fg) = (D_v D_w f)g + (D_v f)(D_w g) + (D_w f)(D_v g) + f(D_v D_w g),$$
and the $C^2$ chain rule $D_v D_w(g \circ u) = g'(u)\, D_v D_w u + g''(u)\,(D_v u)(D_w u)$, $\mathcal{J}_{x, v, w}$ commutes with $+, -, \times, /$, and every lifted elementary function. Since $\mathcal{J}_{x, v, w}(\text{proj}_k) = x_k + v_k \varepsilon_1 + w_k \varepsilon_2$, structural induction over the expression DAG proves $f(x + v\varepsilon_1 + w\varepsilon_2) = \mathcal{J}_{x, v, w}(f)$ identically. By Schwarz's theorem for $C^2$ functions, $D_{e_i} D_{e_j} f(x) = D_{e_j} D_{e_i} f(x)$, so the Hessian is exactly symmetric. $\blacksquare$

- **Evaluation count and symmetry (`try_hessian` / `try_hessian_dynamic`):** Evaluating the upper triangle $(i, j)$ with $0 \le i \le j < N$ requires exactly

  $$N_{\text{eval}} = \frac{N(N + 1)}{2}$$

  passes: $N$ diagonal passes using `HyperDual::variable` populate `gradient_si[i] = diag.eps1` and `hessian_si[i][i] = diag.eps12`, and $N(N - 1)/2$ off-diagonal passes using `(partial1, partial2)` set both `H[i][j]` and `H[j][i]` to `mixed.eps12`, guaranteeing exact bitwise symmetry `H[i][j] == H[j][i]`.
- **Consistency and domain guards:** Every pass verifies finiteness of all 4 components (`DifferentiationError::NonFinite`) and checks that the primal output agrees across all passes (`DifferentiationError::InconsistentModel`). `CheckedBranch`, `SquareRoot`, and `RealFunctions` on `HyperDual<f32>` / `HyperDual<f64>` additionally reject domain violations (`OutsideDomain`) and non-differentiable branch points such as `abs(0)`, `sqrt(0)`, `cbrt(0)`, `asin(±1)`, `acosh(1)`, and tied `min`/`max`/`clamp` boundaries (`Nondifferentiable`).

### 4.3 Physical Unit Typing of `SecondDerivative<X, Y>` and `TypedHessian<S, Y>`

Because `HyperDual<F>` operates in canonical SI coordinates while preserving input/output phantom or space types:
- **`SecondDerivative<X: Coordinate, Y: Coordinate<Scalar = X::Scalar>>`:**
  - `value() -> Y` returns the typed primal output $f(x)$.
  - `first<D>() -> D` requires `Y: Div<X, Output = D>` (e.g., `Length / Time = Velocity`, `Energy / Length = Force`).
  - `second<D1, D2>() -> D2` requires `Y: Div<X, Output = D1>` and `D1: Div<X, Output = D2>` (e.g., `Velocity / Time = Acceleration`, `Force / Length = Stiffness`).
  - `directional_first(dx: X) -> Y`, `directional_second(dx: X) -> Y`, and `taylor_second_order(dx: X) -> Y` accept only typed input increments `X` and return typed output `Y`: $f(x) + f'(x)\,\Delta x + \frac{1}{2} f''(x)\,(\Delta x)^2$.
- **`TypedHessian<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>>`:**
  - Accepts any `QuantitySpace` `S` (heterogeneous physical structs such as `PendulumState { mass: Mass, length: Length, angle: Angle }` or `RlcState { resistance, inductance, capacitance, omega }`).
  - `directional_derivative(dx: S) -> Y`, `quadratic_form(u: S, v: S) -> Y`, and `taylor_second_order(dx: S) -> Y` perform dimensionally consistent contractions in SI coordinates and reconstruct typed output `Y`, because every entry satisfies $[g_i] = [Y] / [S_i]$ and $[H_{ij}] = [Y] / ([S_i][S_j])$, so $g_i\,\Delta S_i$ and $u_i H_{ij} v_j$ all carry canonical units of $Y$.

---

## 5. Verification Cross-References

| Theorem / Mechanism | Verification Artifact | Scope Covered |
| :--- | :--- | :--- |
| `FrameRotation`, `RigidTransform3`, `Rotation3` / `DualRotation3` tangent-space AD in `BodyUpdate` and `WorldUpdate`, analytic chart conversions ($R_0, R_0^T, -I_3, -R_0$), 3-link rigid chains across all 4 chart combinations, 12-DOF `Robot` and 13-DOF nested `FleetMember` (`#[state_space(local)]`), non-finite handling | `crates/thaum-geometry/tests/lie_group_ad.rs` | Verified in both `f64` (`tol = 1e-11` vs. Richardson-extrapolated chart FD, `1e-13` vs. analytic) and `f32` (`1e-4` FD, `1e-5` analytic), including identity and small-angle regimes ($0$ and $10^{-6}\,\mathrm{rad}$) |
| `HyperDual<f64>` / `HyperDual<f32>` algebra, all unary & binary elementary functions, composed chain rule, `SecondDerivative<X, Y>` kinematics & Duffing spring, `TypedHessian<S, Y>` (`PendulumState`, `KineticState`, `RlcState`), `DynamicHessian` (Rosenbrock, coupled 4D), checked domain/branch errors | `crates/thaum-autodiff/tests/hyper_dual.rs` | Verified against closed-form analytic 1st/2nd derivatives and 5-point central finite differences in `f64` and `f32`, plus bitwise Hessian symmetry and exact evaluation counts $N(N+1)/2$ |
| End-to-end framed sensor kinematics AD (`Mount -> Point3<World>`, `apply_rate`, `retract`/`difference` consistency) | `crates/thaum-geometry/examples/framed_sensor_jacobian.rs` | Verifies typed `MountRate` pushforward to `Vector3<Velocity, World>` and local chart retraction consistency |
| Static rejection of frame-mismatched compositions, `Point3` cross-frame operations, and invalid transforms | `tests/compile_fail/safety_matrix.md` (§4) | `compile_fail,E0308` tests for `FrameRotation<A, B> * FrameRotation<C, D>`, `RigidTransform3<A, B>::transform_point(Point3<C>)`, and `Point3<A> - Point3<B>` |
