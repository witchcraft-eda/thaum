# Dimensional Axis Formatting, 4-Tuple Waveform Pyramids, Exact `i64` Database-Unit Arithmetic, and Conforming 2.5D-to-3D Extrusion Soundness

This note formalizes the mathematical theorems, algebraic invariants, and verification coverage implemented across `thaum-core`, `thaum-series`, `thaum-mesh`, and `thaum-fuzz`:

1. **Dimensional Axis Formatting & Strip Grouping (`thaum-core::axis`)**: nice-step optimality and bounded tick-count guarantees across `{1, 2, 5} × 10^k` linear SI, Log10 decades (`2, 3, 5` minor ticks), engineering dB steps, and degree/radian phase ticks; sign-normalization (`-0` / `-0.0` elimination), uniform tabular decimal precision, and branch-cut splitting soundness (`split_wrapped_phase_segments`, `unwrap_phase_deg`, `unwrap_phase_rad`); and equivalence-class partition soundness of `DimensionGroupKey` and `group_into_strips`.
2. **4-Tuple Glitch-Exact `WaveformPyramid`, `Pam4EyeGrid` & `DigitalTrack` (`thaum-series`)**: exact min/max containment and continuous inter-column edge bridging (`col[k - 1].y_last` -> `col[k].y_first`) for 4-tuple `(first, min, max, last)` `PyramidBucket` and `EnvelopeColumn` queries in $O(\log N)$ per column with zero heap allocation; IEEE 802.3 PAM-4 RLM exactness (`RLM = 1` iff levels are equally spaced) and bounded 3-eye aperture monotonicity (`Pam4EyeGrid`); and exact RLE transition preservation with $O(\log N)$ zero-allocation viewport lozenge clipping (`DigitalTrack`).
3. **Exact `i64` Database-Unit (`DbuScale` / `DbuLength` / `DbuCoord`) Arithmetic (`thaum-core::dbu`)**: exact integer-femtometer ($10^{-15}\,\mathrm{m}$) grid representation for `pm`, `0.1 nm` ($1\,\text{\AA}$), `nm`, `5 nm`, and `µm` manufacturing grids; zero-drift `i64 ↔ f64` `Length` round-trip bounds; exact `i128` tie-breaking across all five `Rounding` modes; and overflow-checked `i128` `orient2d_exact` and shoelace area soundness contrasted with catastrophic `f64` cancellation at $10^{15}\,\mathrm{DBU}$.
4. **Conforming 2.5D-to-3D Prism-to-Tetrahedron Extrusion & Watertight Manifold Certification (`thaum-mesh::extrude`)**: Dompierre's global-vertex-index diagonal rule (`min(u, v)_0 -> max(u, v)_1`) guaranteeing globally conforming vertical quad triangulation, three positively oriented tetrahedra per prism with exact volume conservation $V_{\text{prism}} = A_{\Delta} \cdot h$, closed orientable 2-manifold watertight boundary certification (`check_watertight_surface`, Euler characteristic $\chi = V - E + F = 2$ for genus-0 solids), and exact discrete de Rham cochain invariants (`curl_faces(grad_edges(φ)) = 0`, `div_cells(curl_faces(H)) = 0`).
5. **Formal Verification Coverage (`#[cfg(kani)]` + `cargo-fuzz`)**: summary of all 7 bounded model-checking harnesses in `crates/thaum-core/src/kani_proofs.rs`, all 4 standalone `libFuzzer` targets in `fuzz/fuzz_targets/`, and the deterministic adversarial regression corpus in `tests/fuzz_corpus_regression.rs`.

All symbol names, formulas, thresholds, and file paths match the codebase verbatim.

---

## 1. Dimensional Axis Formatting & Strip Grouping

**Implementation:** `crates/thaum-core/src/axis.rs`.

Every public entry point of `AxisScaleFormatter` (`format_quantity`, `format_linear_si`, `format_log10`, `format_decibel`, `format_phase`) validates `target_major_ticks >= 2`, finiteness of `[min, max]`, strict domain ordering `min < max`, and strict positivity `min > 0` for `AxisScaleKind::Log10` before constructing any ticks. Shared SI prefixes are selected across the 21 power-of-3 engineering prefixes `ENGINEERING_SI_PREFIXES` ($10^{30}$ quetta down to $10^{-30}$ quecto) via exact decimal scaling (`pow10_exact` for $|e| \le 22$).

### 1.1 Nice-Step Optimality and Bounded Tick-Count Guarantees

For a linear domain $[\min, \max]$ of positive span $S = \max - \min > 0$ and target major tick count $T = \texttt{target\_major\_ticks} \ge 2$, `select_nice_step` defines the raw step $s_0 := S / (T - 1)$ and base exponent $e_0 := \lfloor \log_{10} s_0 \rfloor$, and searches the 12-element candidate set

$$\mathcal{C}(e_0) := \bigl\{ m \cdot 10^e : m \in \{1, 2, 5\},\; e \in \{e_0 - 2,\, e_0 - 1,\, e_0,\, e_0 + 1\} \bigr\}.$$

For each candidate $h = m \cdot 10^e$, `tick_index_bounds` computes the integer tick bounds

$$k_{\min}(h) := \left\lceil \frac{\min}{h} - \varepsilon \right\rceil, \qquad k_{\max}(h) := \left\lfloor \frac{\max}{h} + \varepsilon \right\rfloor \qquad (\varepsilon = 10^{-9}),$$

yielding major tick count $N(h) = \max(0, k_{\max}(h) - k_{\min}(h) + 1)$. `select_nice_step` minimizes the strict lexicographic objective

$$J(h) := \bigl(\,|N(h) - T|,\;\; \mathbf{1}[N(h) > T],\;\; \operatorname{simplicity}(m),\;\; N(h)\,\bigr)$$

over all feasible candidates $h \in \mathcal{C}(e_0)$ with $N(h) \ge 2$, where $\operatorname{simplicity}(1) = 0 < \operatorname{simplicity}(5) = 1 < \operatorname{simplicity}(2) = 2 < \operatorname{simplicity}(4) = 3$.

**Theorem 1.1 (Nice-Step Feasibility, Optimality, and Bounded Tick Counts).** *For every finite domain $[\min, \max]$ with $\min < \max$ whose step index bounds fit within $|k| \le 4.5 \times 10^{15}$ and every $T \ge 2$:*
1. *(Linear SI feasibility & optimality)* *The feasible set $\{h \in \mathcal{C}(e_0) : N(h) \ge 2\}$ is always non-empty, `select_nice_step` returns the unique global minimizer $h^*$ of $J$ over $\mathcal{C}(e_0)$, and its major tick count satisfies*
   $$2 \le N(h^*) \le \begin{cases} 5 & \text{if } T = 2, \\ \lfloor 2.5(T - 1) \rfloor + 1 & \text{if } T \ge 3. \end{cases}$$
2. *(Log10 decade stride & sub-decade coverage)* *In `format_log10`, let $D$ be the number of integer decades $10^k \in [\min, \max]$. When $D \ge 2$, `build_log10_decade_ticks` selects `decade_stride` $d \in \{1, 2, 3\} \cup 3\mathbb{Z}_{\ge 1}$ so the emitted major decade count lies in $[\lfloor D / d \rfloor, \lceil D / d \rceil] \subseteq [1, 2T]$, placing minor ticks at `LOG_MINORS = {2, 3, 5}` (logarithmic offsets $0.301, 0.477, 0.699$) whenever $d = 1$ and at skipped integer decades whenever $d > 1$. When $D < 2$, `build_log10_subdecade_ticks` selects `SUBDECADE_MAJORS = {1, 2, 3, 5} × 10^k`, falling back to `select_nice_step` with inline engineering units whenever fewer than 2 sub-decade ticks fall inside $[\min, \max]$.*
3. *(Decibel and angular phase step optimality)* *`select_db_step` minimizes the exact same lexicographic score $J$ over `DB_STEPS = {1, 2, 5, 10, 20, 40, 50, 100}` whenever $s_0 \in [0.7, 150.0]$ (falling back to `select_nice_step` outside that range). `build_degree_phase_ticks` minimizes $(|N - T|, \mathbf{1}[N > T], N)$ over `DEGREE_STEPS = {15, 30, 45, 90, 180, 360}` augmented by $360 \cdot \{1, 2, 5\} \cdot 10^k$ for multi-turn spans (falling back to `select_nice_step` when $S < 15^\circ$). `build_radian_phase_ticks` minimizes the same score over `RADIAN_PI_STEPS = {π/4, π/2, π, 2π}` augmented by $\{1, 2, 5\} \cdot 10^k \pi$, formatting exact reduced fractions via `gcd_u64` in `format_pi_fraction`.*

*Proof.*
**Part 1:** Let $\mathcal{G} = \{1, 2, 5\} \times 10^{\mathbb{Z}}$. Adjacent elements of $\mathcal{G}$ satisfy $h_{\text{next}} / h \in \{2, 2.5\}$, so the maximum step ratio between consecutive grid points is $2.5$. For any $h > 0$, the exact number of integer multiples of $h$ in $[\min, \max]$ satisfies

$$\left\lfloor \frac{S}{h} \right\rfloor \le N(h) \le \left\lfloor \frac{S}{h} \right\rfloor + 1.$$

Since $10^{e_0} \le s_0 < 10^{e_0 + 1}$, the largest $h_- \in \mathcal{G}$ with $h_- \le s_0$ satisfies $s_0 / 2.5 < h_- \le s_0$, hence $h_- \in \{1, 2, 5\} \times \{10^{e_0 - 1}, 10^{e_0}\} \subset \mathcal{C}(e_0)$ and

$$T - 1 = \frac{S}{s_0} \le \frac{S}{h_-} < 2.5(T - 1).$$

- If $T \ge 3$, then $N(h_-) \ge \lfloor S / h_- \rfloor \ge T - 1 \ge 2$, so $h_-$ is feasible with $T - 1 \le N(h_-) \le \lfloor 2.5(T - 1) \rfloor + 1$.
- If $T = 2$, either $N(h_-) = 2$ directly, or $N(h_-) = 1$ (when $S / h_- < 2$). In the latter case, let $h' \in \mathcal{G}$ be the largest grid point strictly below $h_-$; then $h' \ge h_- / 2.5 > s_0 / 6.25 \ge 10^{e_0 - 1} \cdot 0.16 > 10^{e_0 - 2}$, so $h' \in \mathcal{C}(e_0)$ and $2 \le S / h' < 5$, yielding $N(h') \in \{2, 3, 4, 5\}$.

Thus a feasible candidate $\tilde{h} \in \mathcal{C}(e_0)$ always exists with $N(\tilde{h}) \in [2, B(T)]$ where $B(2) = 5$ and $B(T) = \lfloor 2.5(T - 1) \rfloor + 1$ for $T \ge 3$. Because $J$ is evaluated exhaustively over all 12 elements of $\mathcal{C}(e_0)$ and its first component is $|N(h) - T|$ with tie-breaker favoring $N(h) \le T$, the unique global minimizer $h^*$ satisfies $|N(h^*) - T| \le |N(\tilde{h}) - T| \le B(T) - T$, whence $N(h^*) \le B(T)$.

**Parts 2 & 3:** In `build_log10_decade_ticks`, when $D \le 2T$ we have $d = 1$ (at most $2T$ major decades); when $2T < D \le 3T$ we have $d = 2$ ($\le \lceil 1.5 T \rceil$ major decades); when $3T < D \le 4T + 3$ we have $d = 3$ ($\le \lceil \frac{4}{3} T + 1 \rceil$ major decades); and for $D > 4T + 3$, $d = 3 \lceil \lceil D / T \rceil / 3 \rceil \ge D / T$, bounding the major count to $\le T + 1$ while keeping every major label aligned to exact power-of-3 SI engineering prefixes. For `select_db_step`, `build_degree_phase_ticks`, and `build_radian_phase_ticks`, each finite candidate table is scored exhaustively under the same well-founded lexicographic order with guaranteed fallback to `select_nice_step` whenever no table step yields $\ge 2$ ticks. In `format_pi_fraction(num, den, style)`, dividing both integers by $g = \gcd(|{\text{num}}|, |{\text{den}}|)$ via Euclidean `gcd_u64` yields the unique coprime reduced $\pi$-fraction. $\blacksquare$

### 1.2 Sign-Normalization, Tabular Precision, and Branch-Cut Splitting Soundness

**Theorem 1.2 (Zero `-0` Normalization, Uniform Tabular Precision, and Branch-Cut Splitting).**
1. *(Zero negative-zero invariant)* *No major tick label produced by `AxisScaleFormatter` and no cursor readout produced by `FormattedAxis::format_cursor_value` can ever display `"-0"`, `"-0.0"`, or `"-0.00…"`.*
2. *(Uniform tabular decimal precision)* *When `options.tabular_align == true` on a linear or decibel axis without scientific fallback, every major tick is formatted with the exact same fractional digit count $d = \min(\texttt{step.decimals()}, \texttt{max\_cap})$ and `trim_trailing_zeros = false`, so decimal points align vertically across fixed-width plot spines, and `aligned_spine_chars(axes)` computes the exact minimum uniform character width $\max_{a \in \text{axes}} \max_{t \in \text{major}(a)} |t.\text{label}|_{\text{chars}}$.*
3. *(Branch-cut splitting & unwrapping soundness)* *For any phase trace $p = (p_0, \dots, p_{n-1})$ and strictly positive finite period $P > 0$ (`360.0` for degrees, `2π` for radians), `split_wrapped_phase_segments(p, P)` returns a sequence of pairwise-disjoint, strictly ascending, non-empty index ranges $R_1, \dots, R_m \subseteq [0, n)$ such that:*
   - *$\bigcup_{j=1}^m R_j = \{i \in \{0, \dots, n-1\} : p_i \text{ is finite}\}$ (exact partition of all finite samples);*
   - *for every $j$ and every $i \in R_j$ with $i - 1 \in R_j$, $|p_i - p_{i-1}| \le P / 2$ (zero $360^\circ$ or $2\pi$ flyback edges);*
   - *every cut between consecutive finite indices corresponds to a genuine branch jump $|p_i - p_{i-1}| > P / 2$.*
   *Correspondingly, `unwrap_phase_deg` and `unwrap_phase_rad` (`unwrap_phase_period`) produce a continuous trace $\tilde{p}$ satisfying $\tilde{p}_i - p_i \in P \mathbb{Z}$ and $|\tilde{p}_i - \tilde{p}_{i-1}| \le P / 2$ for every consecutive finite pair.*

*Proof.*
**Part 1:** Both `format_fixed_clean` and `format_scientific_clean` first normalize IEEE-754 `-0.0` to `+0.0`. Even if a tiny strictly negative number (e.g., $-10^{-12}$) rounds to `"-0.00"` at `decimals = 2`, the post-format predicate `is_negative_zero_str` detects any string starting with `'-'` followed solely by `'0'` and `'.'` bytes and strips the leading `'-'` (or maps scientific mantissa to `"0"`). Furthermore, major ticks on linear/dB/phase axes are computed from exact integer multiples `coeff = i128::from(k) * i128::from(mantissa)` where `k = 0` explicitly produces `+0.0`.

**Part 2:** In `build_linear_ticks`, `decimals = step.decimals().min(max_cap)` is fixed once for the entire axis prior to the `for k in first_k..=last_k` loop, and `trim = !options.tabular_align` is `false` when `tabular_align == true`, preventing `format_fixed_clean` from stripping trailing fractional zeros. `max_major_label_chars` computes `max` of `tick.label.chars().count()` over all `tick.is_major` entries, and `aligned_spine_chars` takes the maximum across all stacked axes.

**Part 3:** In `split_wrapped_phase_segments`, any non-finite sample immediately closes an open segment `start..idx` and resets `seg_start = None`, guaranteeing every emitted range contains exclusively finite samples and covers all finite indices. When `seg_start = Some(start)` and index `idx` is finite, a new cut is emitted if and only if `|phases[idx] - phases[idx - 1]| > 0.5 * period`. Therefore no interior edge of any emitted range can exceed `period / 2`, eliminating every wrapped branch-cut flyback stroke. In `unwrap_phase_period`, whenever a consecutive finite difference $\Delta = p_i - p_{i-1}$ satisfies $|\Delta| > P/2$, the running offset is updated by $-\operatorname{round}(\Delta / P) \cdot P \in P\mathbb{Z}$, leaving the adjusted step $\Delta - \operatorname{round}(\Delta / P) \cdot P \in [-P/2, P/2]$ while preserving $\tilde{p}_i \equiv p_i \pmod P$. $\blacksquare$

### 1.3 Equivalence-Class Partition Soundness of `DimensionGroupKey` and `group_into_strips`

**Proposition 1.3 (Equivalence-Class Partition and Nominal Kind Separation).** *`DimensionGroupKey` defines a well-founded total order (`Ord`) consistent with `Eq` and `Hash`, partitioning arbitrary plot signals into disjoint semantic classes via `group_into_strips`:*
1. *Linear SI quantities are keyed by `(dimension, kind)` (`DimensionGroupKey::Si`), strictly separating distinct nominal kinds at identical physical dimensions: `Energy` (`J`) $\neq$ `Torque` (`N·m`), `InverseTime` (`Hz`) $\neq$ `Activity` (`Bq`), and `AbsorbedDose` (`Gy`) $\neq$ `EquivalentDose` (`Sv`).*
2. *Decibel scales (`DbScaleKind`), noise spectral densities (`"V/rtHz"`, `"A/rtHz"`, `"V^2/Hz"`, `"A^2/Hz"`), angular phase (`PhaseUnit`), `DigitalBus`, and `Custom` are disjoint by variant discriminant (`variant_rank`).*
3. *For any finite input sequence $[(k_0, x_0), \dots, (k_{n-1}, x_{n-1})]$, `group_into_strips` outputs a partition into non-empty `StripGroup`s whose union preserves the exact input multiset, orders strips deterministically by first-seen appearance of each equivalence class, and preserves the exact relative order of items within each strip — independent of hash randomization.*

*Proof.* `DimensionGroupKey::cmp` compares `variant_rank()` first and then compares fields lexicographically using the canonical `[i16; 8]` exponent array (`dimension.to_exponents()`) and `kind.map(QuantityKind::as_str)`, establishing irreflexivity, antisymmetry, transitivity, and exact consistency with `PartialEq`/`Eq` and `Hash`. Because `group_into_strips` indexes seen keys in an ordered `BTreeMap<DimensionGroupKey, usize>` mapping each unique key to its first-seen output slot `idx = groups.len()`, every item appends to `groups[idx].items` in a single pass. No item is dropped or duplicated, every strip contains all and only items of one equivalence class, and both strip order and intra-strip order are purely deterministic functions of the input sequence. $\blacksquare$

---

## 2. 4-Tuple Glitch-Exact `WaveformPyramid`, `Pam4EyeGrid` & `DigitalTrack`

**Implementation:** `crates/thaum-series/src/pyramid.rs`, `crates/thaum-series/src/eye.rs`, `crates/thaum-series/src/digital.rs`.

### 2.1 Exact Containment, Inter-Column Bridging, and $O(\log N)$ Zero-Allocation Queries (`WaveformPyramid`)

A `WaveformPyramid<X, Y>` stores validated level-0 samples $\{(x_i, y_i)\}_{i=0}^{N-1}$ with strictly increasing finite $x_0 < x_1 < \cdots < x_{N-1}$ and constructs coarse levels $\ell = 1, \dots, L$ with fanout $k = \texttt{fanout} \ge 2$. Each `PyramidBucket<X, Y>` at level $\ell$ summarizes a contiguous level-0 index interval $I = [\texttt{start\_index}, \texttt{end\_index})$ with the 4-tuple `(y_first, y_min, y_max, y_last)` and associated timestamps `(x_start, x_min, x_max, x_end)`.

**Theorem 2.1 (Glitch-Exact 4-Tuple Containment, Inter-Column Continuity, and $O(\log N)$ Complexity).** *Let $W$ be a `WaveformPyramid<X, Y>` over $N \ge 1$ raw samples with branching factor $k \ge 2$:*
1. *(Inductive bucket exactness)* *Every bucket $B$ covering level-0 index range $[a, b)$ stores the exact entry/exit samples $(x_a, y_a)$, $(x_{b-1}, y_{b-1})$ and exact extrema $y_{\min}(B) = \min_{i \in [a, b)} y_i$, $y_{\max}(B) = \max_{i \in [a, b)} y_i$ (breaking ties deterministically by earliest axis coordinate).*
2. *($O(\log N)$ zero-allocation range extrema)* *For any non-empty index slice $[lo, hi) \subseteq [0, N)$, `range_extrema(lo, hi)` returns the exact minimum and maximum over $[lo, hi)$ in $O(k \log_k(hi - lo))$ scalar comparisons with zero heap allocations.*
3. *(Contiguous 4-tuple column partition & glitch-exact bridging)* *For any finite viewport $[x_{\min}, x_{\max}]$ ($x_{\min} \le x_{\max}$) containing $M = \texttt{raw\_end} - \texttt{raw\_start} > 0$ raw samples and any $\texttt{target\_columns} \ge 1$, `query_columns_into` writes $C = \min(M, \texttt{target\_columns})$ `EnvelopeColumn` entries with zero heap allocations such that:*
   - *$\sum_{j=0}^{C-1} \texttt{col}[j].\texttt{sample\_count} = M$,*
   - *every raw sample $(x_i, y_i)$ in the viewport lies inside its unique column's vertical envelope $[\texttt{col}[j].y_{\min}, \texttt{col}[j].y_{\max}]$, so $\min_j \texttt{col}[j].y_{\min} = \min_{i \in [\texttt{raw\_start}, \texttt{raw\_end})} y_i$ and $\max_j \texttt{col}[j].y_{\max} = \max_{i \in [\texttt{raw\_start}, \texttt{raw\_end})} y_i$ (preserving every single-sample glitch verbatim),*
   - *adjacent columns bridge consecutive level-0 indices with zero gap: for every $1 \le j < C$, $\texttt{col}[j-1].(x_{\text{last}}, y_{\text{last}}) = (x_{c_j - 1}, y_{c_j - 1})$ and $\texttt{col}[j].(x_{\text{first}}, y_{\text{first}}) = (x_{c_j}, y_{c_j})$.*
   *Equivalently, `query_polyline_4tuple_into` emits at most $4 \cdot \texttt{target\_buckets}$ strictly ascending $(x, y)$ vertices preserving exact global and per-bucket extrema and continuous inter-bucket edges.*

*Proof.*
**Part 1:** Base case ($\ell = 1$): `build_levels` scans every raw sample $i \in [a, b)$ sequentially via `Extrema::merge_sample`, setting `x_start = axis[a]`, `y_first = values[a]`, `x_end = axis[b - 1]`, `y_last = values[b - 1]`, and exact min/max with earliest-$x$ tie-breaking. Inductive step ($\ell \to \ell + 1$): each parent bucket merges consecutive level-$\ell$ child buckets covering disjoint contiguous subintervals $I_0 \sqcup \cdots \sqcup I_{r-1} = [a, b)$. Associativity and idempotency of $(\min, \max)$ under the total order `(value, earliest_x)` give $\min_{i \in \bigsqcup I_s} y_i = \min_s \min_{i \in I_s} y_i$ and identically for $\max$, while `first.start_index = a` and `last.end_index = b`.

**Part 2:** Maintain loop invariant: at level $\ell$ (with current sub-range $[l, r)$ over level-$\ell$ entries, each covering $k^\ell$ raw indices except possibly the final partial bucket), the disjoint union of all elements already merged into `acc` and all raw indices covered by level-$\ell$ entries in $[l, r)$ equals $[lo, hi)$. If $r - l \le 2k$ or $\ell$ is the root level, the loop scans all $\le 2k$ remaining entries directly and terminates. Otherwise, setting `next_l = ceil(l / k) * k` and `prev_r = floor(r / k) * k` satisfies $l \le \text{next\_l} \le \text{prev\_r} \le r$ (since $r - l > 2k \implies \text{prev\_r} - \text{next\_l} \ge k$). The algorithm merges the $\le k - 1$ unaligned left entries $[l, \text{next\_l})$ and $\le k - 1$ unaligned right entries $[\text{prev\_r}, r)$ into `acc`, then ascends to level $\ell + 1$ with aligned range $[\text{next\_l}/k, \text{prev\_r}/k)$, preserving the invariant verbatim. Because the span shrinks by factor $\ge k$ at every level, the loop runs for at most $\lceil \log_k(hi - lo) \rceil$ levels, inspecting at most $2k$ elements per level with $O(1)$ stack state and zero heap allocations.

**Part 3:** Two binary searches (`partition_point`) locate $[\texttt{raw\_start}, \texttt{raw\_end})$ in $O(\log N)$. When $M \le \texttt{target\_columns}$, each sample becomes `EnvelopeColumn::single`. When $M > \texttt{target\_columns} = C$, column $j \in \{0, \dots, C-1\}$ spans $[c_j, c_{j+1})$ with $c_j := \texttt{raw\_start} + \lfloor (j \cdot M) / C \rfloor$ evaluated in overflow-free `u128` arithmetic. Since $M > C$, $c_{j+1} - c_j \ge \lfloor M / C \rfloor \ge 1$ for every $j$, $c_0 = \texttt{raw\_start}$, and $c_C = \texttt{raw\_end}$. Hence $\bigsqcup_{j=0}^{C-1} [c_j, c_{j+1}) = [\texttt{raw\_start}, \texttt{raw\_end})$ is a non-empty contiguous partition; column $j - 1$ exits at index $c_j - 1$ and column $j$ enters at index $c_j$; and `range_extrema(c_j, c_{j+1})` guarantees exact containment of every sample and single-sample glitch inside $[c_j, c_{j+1})$. Deduplicating coincident timestamps among `(first, earlier_ext, later_ext, last)` in `query_polyline_4tuple_into` preserves strictly increasing $x$-order and exact min/max containment. $\blacksquare$

### 2.2 IEEE 802.3 PAM-4 RLM Exactness and Bounded 3-Eye Aperture Monotonicity (`Pam4EyeGrid`)

Given strictly ascending PAM-4 rail levels $L_0 < L_1 < L_2 < L_3$, `compute_pam4_rlm` (`crates/thaum-series/src/eye.rs`) implements the IEEE 802.3 Clause 94 / 120d Ratio of Level Mismatch:

$$V_{\text{mid}} := \frac{L_0 + L_3}{2}, \qquad V_{\text{peak}} := \frac{L_3 - L_0}{2} > 0, \qquad ES_1 := \frac{L_1 - V_{\text{mid}}}{V_{\text{peak}}}, \qquad ES_2 := \frac{L_2 - V_{\text{mid}}}{V_{\text{peak}}},$$

$$\mathrm{RLM} := \min\bigl(\, 3\,ES_2,\;\; -3\,ES_1,\;\; 2 - 3\,ES_2,\;\; 2 + 3\,ES_1 \,\bigr).$$

**Theorem 2.2 (IEEE 802.3 PAM-4 RLM Exactness & Bounded 3-Eye Aperture Monotonicity).**
1. *(RLM upper bound, exact equality condition, and affine unit invariance)* *For all strictly ascending rail levels $L_0 < L_1 < L_2 < L_3$:*
   - *$\mathrm{RLM} \le 1$, with $\mathrm{RLM} = 1$ **if and only if** the four levels are equally spaced ($L_1 - L_0 = L_2 - L_1 = L_3 - L_2 = \frac{1}{3}(L_3 - L_0)$);*
   - *$\mathrm{RLM}$ is strictly invariant under all positive affine transformations $L_k \mapsto a L_k + b$ ($a > 0, b \in \mathbb{R}$), i.e., arbitrary unit rescalings and DC common-mode offsets.*
2. *(Bounded 3-eye aperture & monotonicity under hit accumulation)* *With interleaved decision slicer thresholds $L_0 < T_0 < L_1 < T_1 < L_2 < T_2 < L_3$, each sub-eye $m \in \{0, 1, 2\}$ restricts its vertical zero-hit scan to the threshold-delimited band $[\texttt{search\_lo}_m, \texttt{search\_hi}_m]$ around slicer bin $\texttt{thresh\_bin}_m$ and intersects enclosed gaps across the central 10% phase window (`half_window = width_bins / 20`). Consequently, every open sub-eye satisfies $0 < h_m \le y_{\text{span}} \cdot \frac{\texttt{search\_hi}_m - \texttt{search\_lo}_m + 1}{\texttt{value\_bins}}$ and $0 < w_m \le \mathrm{UI}$, and adding non-negative density hits $\Delta c(t, v) \ge 0$ to the histogram (e.g., increasing ISI or jitter) can only shrink or close every sub-eye opening and both worst-case metrics `worst_eye_height` and `worst_eye_width`.*

*Proof.*
**Part 1:** Observe the two exact complementary-sum identities:

$$(3\,ES_2) + (2 - 3\,ES_2) = 2, \qquad (-3\,ES_1) + (2 + 3\,ES_1) = 2.$$

Because the minimum of two real numbers summing to $2$ is at most $1$ (with equality if and only if both equal $1$), we immediately have

$$\min(3\,ES_2,\, 2 - 3\,ES_2) \le 1, \qquad \min(-3\,ES_1,\, 2 + 3\,ES_1) \le 1 \implies \mathrm{RLM} \le 1.$$

Equality $\mathrm{RLM} = 1$ holds if and only if both minima equal $1$, i.e., $3\,ES_2 = 1$ and $-3\,ES_1 = 1$, equivalently $ES_1 = -\frac{1}{3}$ and $ES_2 = +\frac{1}{3}$. Substituting the definitions of $V_{\text{mid}}$ and $V_{\text{peak}}$:

$$L_1 = V_{\text{mid}} - \frac{1}{3}V_{\text{peak}} = \frac{2}{3}L_0 + \frac{1}{3}L_3 = L_0 + \frac{L_3 - L_0}{3},$$

$$L_2 = V_{\text{mid}} + \frac{1}{3}V_{\text{peak}} = \frac{1}{3}L_0 + \frac{2}{3}L_3 = L_0 + \frac{2(L_3 - L_0)}{3},$$

which holds if and only if $L_1 - L_0 = L_2 - L_1 = L_3 - L_2$. Under $L'_k = a L_k + b$ ($a > 0$), $V'_{\text{mid}} = a V_{\text{mid}} + b$ and $V'_{\text{peak}} = a V_{\text{peak}}$, so $a$ and $b$ cancel identically in $ES_1$ and $ES_2$, leaving $\mathrm{RLM}$ unchanged.

**Part 2:** In `Pam4EyeGrid::from_trace`, `detect_sub_eye_opening` enforces `common_lo >= search_lo` and `common_hi <= search_hi + 1` while capping physical horizontal width via `.min(ui_si)`, yielding the stated upper bounds. Let $c \le c'$ pointwise on the bin lattice (`c[t, v] <= c'[t, v]`). Then the zero-hit set $Z' = \{(t, v) : c'[t, v] = 0\}$ is a subset of $Z = \{(t, v) : c[t, v] = 0\}$. Consequently: (a) along row `thresh_bin`, every contiguous zero-hit horizontal interval of $Z'$ is contained in a zero-hit horizontal interval of $Z$, so $w'_m \le w_m$; (b) in every column $t$, the maximal contiguous vertical zero-hit run containing `thresh_bin` in $Z'$ is a subset of the corresponding run in $Z$, so if `thresh_bin` remains open its enclosed gap shrinks ($[v'_{\text{lo}}, v'_{\text{hi}}) \subseteq [v_{\text{lo}}, v_{\text{hi}})$) and its intersection across the central phase aperture shrinks monotonically whenever `center_col` stays aligned, while any newly hit bin on `thresh_bin` closes the sub-eye (`Some -> None`). Taking the coordinate-wise minimum across $m \in \{0, 1, 2\}$ preserves monotonicity for `worst_eye_height` and `worst_eye_width`. $\blacksquare$

### 2.3 Exact RLE Transition Preservation and $O(\log N)$ Zero-Allocation Viewport Clipping (`DigitalTrack`)

**Proposition 2.3 (Exact RLE Semantics and Zero-Allocation Viewport Lozenge Clipping).** *Let $T = \texttt{DigitalTrack::new}(\text{name}, w, [(t_0, v_0), \dots, (t_{m-1}, v_{m-1})], t_{\text{end}})$ be a validated digital bus track with strictly ascending finite timestamps $t_0 < \cdots < t_{m-1} \le t_{\text{end}}$ and constant bus width $w \ge 1$:*
1. *(Exact RLE equivalence)* *Run-length deduplication retains $(t_i, v_i)$ iff $i = 0$ or $v_i \neq v_{\text{prev}}$, yielding a minimal transition list $[(t'_0, v'_0), \dots, (t'_{r-1}, v'_{r-1})]$ ($r \le m$, $v'_j \neq v'_{j-1}$ for all $j \ge 1$) that defines the exact same right-continuous piecewise-constant bus function $f : [t_0, t_{\text{end}}] \to \{0, 1, X, Z\}^w$ at every $t \in [t_0, t_{\text{end}}]$.*
2. *($O(\log r)$ point lookup and zero-allocation clipped lozenge partition)* *`value_at(t)` locates $f(t)$ via a single `partition_point(|tr| tr.time <= t) - 1` binary search in $O(\log r)$ with zero allocations. For any finite query window $[x_{\min}, x_{\max}]$ ($x_{\min} \le x_{\max}$), `query_window_indices` runs two binary searches in $O(\log r)$ and `query_segments_into` writes $K$ clipped lozenges `(seg_start, seg_end, &value)` directly into caller storage in $O(\log r + K)$ time with zero heap allocations, forming an exact contiguous partition of $[x_{\min}, x_{\max}] \cap [t_0, t_{\text{end}}]$ with entering start $\max(t'_{\text{start}}, x_{\min})$ and exiting end $\min(t'_{\text{end}}, x_{\max})$.*
3. *(Schmitt-trigger hysteresis soundness)* *`DigitalTrack::from_threshold` with `low_threshold <= high_threshold` suppresses all chatter strictly inside `(low_threshold, high_threshold)`, only switching to `One` upon reaching `>= high_threshold` and to `Zero` upon reaching `<= low_threshold`, with linearly interpolated crossing times clamped to $[x_i, x_{i+1}]$ via FMA (`Arithmetic::mul_add`).*

*Proof.*
**1.** If consecutive uncompressed transitions $(t_i, v_i)$ and $(t_{i+1}, v_{i+1})$ have $v_{i+1} = v_i$, then $f(t) = v_i$ on $[t_i, t_{i+1}) \cup [t_{i+1}, t_{i+2}) = [t_i, t_{i+2})$; removing $(t_{i+1}, v_{i+1})$ merges the two adjacent identical-value intervals without altering $f(t)$ at any point. Induction over $i = 1, \dots, m - 1$ proves exact pointwise equivalence and strict alternation $v'_j \neq v'_{j-1}$.

**2.** Because $t'_0 < t'_1 < \cdots < t'_{r-1} \le t_{\text{end}}$, for any $t \in [t'_0, t_{\text{end}}]$ the predicate `tr.time <= t` is monotone `true, …, true, false, …, false` with at least index `0` true, so `next_idx = partition_point(...)` satisfies $1 \le \text{next\_idx} \le r$ and $t'_{\text{next\_idx}-1} \le t < t'_{\text{next\_idx}}$ (interpreting $t'_r := +\infty$), identifying the unique active state in $O(\log r)$. In `query_window_indices`, for $x_{\min} < \min(x_{\max}, t_{\text{end}})$ and intersecting domains, `start` is the largest index with $t'_{\text{start}} \le x_{\min}$ (or `0` when $x_{\min} \le t'_0$), capturing the exact active state entering $x_{\min}$, and `end` is the first index with $t'_{\text{end}} \ge \min(x_{\max}, t_{\text{end}})$, including every transition strictly preceding the right boundary. Clamping only `raw_start < x_min -> x_min` and `raw_end > x_max -> x_max` guarantees that consecutive emitted segments share exact interior boundary timestamps $t'_{j+1}$ and span $[\max(t'_0, x_{\min}), \min(t_{\text{end}}, x_{\max})]$ contiguously with zero heap allocation.

**3.** By direct inspection of `from_threshold`, when `cur_bit == One` only `b <= lo_v` triggers a transition (or `b < lo_v` when `lo_v == hi_v`), and when `cur_bit == Zero` only `b >= hi_v` triggers a transition; intermediate samples inside `(lo_v, hi_v)` emit `None` and cannot cause switching. `interpolate_crossing_x` evaluates from the nearer endpoint (`alpha <= 0.5` from `x0`, otherwise `beta` from `x1`) and clamps to `[x0, x1]`, preserving strict timestamp monotonicity. $\blacksquare$

---

## 3. Exact `i64` Database-Unit (`DbuScale` / `DbuLength` / `DbuCoord`) Arithmetic

**Implementation:** `crates/thaum-core/src/dbu.rs`.

EDA physical layout formats (GDSII, OASIS, LEF/DEF, nanophotonics, and MEMS mask databases) store coordinates as signed 64-bit integer database units (`DBU`) on a fixed physical grid. `thaum-core::dbu` represents the physical size of one DBU as a strictly positive integer number of femtometers ($1\,\mathrm{fm} = 10^{-15}\,\mathrm{m}$) inside `DbuScale`, eliminating floating-point scale drift across all standard semiconductor and optical manufacturing grids:

| Constant | Physical Grid | Exact Femtometers (`fm / DBU`) | Max `i64` Span (`±2^63 - 1` DBU) |
| :--- | :--- | ---: | :--- |
| `DbuScale::FEMTOMETER` | $1\,\mathrm{fm}$ ($10^{-15}\,\mathrm{m}$) | `1` | $\pm 9.22 \times 10^3\,\mathrm{m}$ |
| `DbuScale::PICOMETER` | $1\,\mathrm{pm}$ ($10^{-12}\,\mathrm{m}$) | `1_000` | $\pm 9.22 \times 10^6\,\mathrm{m}$ |
| `DbuScale::TENTH_NANOMETER` | $0.1\,\mathrm{nm}$ ($1\,\text{\AA}$) | `100_000` | $\pm 9.22 \times 10^8\,\mathrm{m}$ |
| `DbuScale::NANOMETER` | $1\,\mathrm{nm}$ ($10^{-9}\,\mathrm{m}$) | `1_000_000` | $\pm 9.22 \times 10^9\,\mathrm{m}$ |
| `DbuScale::FIVE_NANOMETER` | $5\,\mathrm{nm}$ ($5 \times 10^{-9}\,\mathrm{m}$) | `5_000_000` | $\pm 4.61 \times 10^{10}\,\mathrm{m}$ |
| `DbuScale::MICROMETER` | $1\,\mu\mathrm{m}$ ($10^{-6}\,\mathrm{m}$) | `1_000_000_000` | $\pm 9.22 \times 10^{12}\,\mathrm{m}$ |

Custom foundry grids are validated via `DbuScale::from_femtometers(u64)` (rejecting `0`).

### 3.1 Exact Femtometer Representation and Zero-Drift `i64 ↔ f64` `Length` Round-Trip

**Theorem 3.1 (Exact Grid Representation and Zero-Drift `i64 ↔ f64` Round-Trip).**
1. *(Zero binary-float grid representation error)* *Every decimal manufacturing grid $s = c \cdot 10^k\,\mathrm{m}$ with $c \in \mathbb{Z}_{>0}$ and $k \ge -15$ (in particular $1\,\mathrm{fm}$, $1\,\mathrm{pm}$, $0.1\,\mathrm{nm} = 1\,\text{\AA}$, $1\,\mathrm{nm}$, $5\,\mathrm{nm}$, and $1\,\mu\mathrm{m}$) is represented **exactly** as the integer $s_{\mathrm{fm}} = c \cdot 10^{k + 15} \in \mathbb{Z}_{>0}$ inside `DbuScale`, avoiding binary64 truncation of $10^{-15}, 10^{-12}, 10^{-10}, 10^{-9}, 10^{-6}$.*
2. *(Exact `i64 → f64` significand preservation for $|t| < 2^{53}$ and zero-drift `to_length ↔ from_length_rounded`)* *Every signed tick count $t \in \mathbb{Z}$ with $|t| < 2^{53}$ is represented **bit-for-bit exactly** in IEEE-754 `f64` (`(t as f64) as i64 == t`). For any power-of-10 femtometer scale $s_{\mathrm{fm}} = 10^k$ ($k \in \{0, 3, 5, 6, 9\}$, so $D := 10^{15 - k} \in \{10^6, 10^9, 10^{10}, 10^{12}, 10^{15}\}$ is exact in `f64` since $15 - k \le 22$):*
   - *the physical conversion `to_length` evaluates $x = \operatorname{fl}(t / D)$ with relative rounding error $|\delta_1| \le 2^{-53}$, and `from_length_rounded(..., Rounding::Nearest)` evaluates $r = \operatorname{fl}(x \cdot D)$ with relative rounding error $|\delta_2| \le 2^{-53}$;*
   - *for every $|t| < 2^{51}$ ($\pm 2.25 \times 10^{15}\,\mathrm{DBU}$, i.e., $\pm 2.25\,\mathrm{km}$ at $1\,\mathrm{pm}$ resolution or $\pm 2{,}250\,\mathrm{km}$ at $1\,\mathrm{nm}$ resolution), the combined double-rounding error satisfies*
     $$|r - t| = |t|\,|(1 + \delta_1)(1 + \delta_2) - 1| \le |t|\bigl(2^{-52} + 2^{-106}\bigr) < \frac{1}{2},$$
     *guaranteeing $\operatorname{round}(r) = t$ identically with zero drift;*
   - *when decimal text coordinates are ingested via `DbuLength::parse_dbu` / `parse_dbu_rounded`, conversion to `i128` femtometers bypasses IEEE-754 `f64` completely, achieving zero-drift exactness across the **entire** `i64` domain $[-2^{63}, 2^{63} - 1]$.*

*Proof.*
**1.** Since $1\,\mathrm{m} = 10^{15}\,\mathrm{fm}$, any rational length $c \cdot 10^k\,\mathrm{m}$ with $k \ge -15$ equals the exact integer $c \cdot 10^{k+15}\,\mathrm{fm}$, fitting in `u64` whenever $c \cdot 10^{k+15} < 2^{64} \approx 1.84 \times 10^{19}$ (up to $18.4\,\mathrm{km}$ per DBU).

**2.** An IEEE-754 binary64 number has $p = 53$ significand bits, so every integer $|t| \le 2^{53}$ is exact in `f64`, and $10^m = 2^m \cdot 5^m$ is exact in `f64` for all $0 \le m \le 22$ because $5^{22} = 2{,}384{,}185{,}791{,}015{,}625 < 2^{53} = 9{,}007{,}199{,}254{,}740{,}992$. Under round-to-nearest-even arithmetic with unit roundoff $u = 2^{-53}$, $\operatorname{fl}(t / D) = (t / D)(1 + \delta_1)$ and $\operatorname{fl}(\operatorname{fl}(t / D) \cdot D) = t(1 + \delta_1)(1 + \delta_2)$ with $|\delta_1|, |\delta_2| \le u$. Thus

$$|r - t| \le |t|\,(2u + u^2) = |t|\,\bigl(2^{-52} + 2^{-106}\bigr).$$

For $|t| \le 2^{51} - 1$, we have $(2^{51} - 1)(2^{-52} + 2^{-106}) = \frac{1}{2} - 2^{-52} + 2^{-55} - 2^{-106} < \frac{1}{2}$, so the nearest integer to $r$ is strictly unique and equals $t$. (Note that in the top two binades $2^{51} \le |t| < 2^{53}$, $\operatorname{ulp}(t) \in \{\frac{1}{2}, 1\}$ so two consecutive half-ULP float roundings can reach $1\,\mathrm{DBU}$ unless exact integer-decimal `parse_dbu` is used, which keeps every intermediate in exact `i128` femtometers.) $\blacksquare$

### 3.2 Exact `i128` Tie-Breaking Across All Five `Rounding` Modes

Let $N \in \mathbb{Z}$ be a signed exact quantity in femtometers (`i128`) and $D = s_{\mathrm{fm}} \in \mathbb{Z}_{>0}$ be the positive grid spacing (`i128`). Rust's integer division and remainder produce the unique pair $(q, r) \in \mathbb{Z}^2$ satisfying

$$N = q D + r, \qquad |r| < D, \qquad r = 0 \;\text{ or }\; \operatorname{sgn}(r) = \operatorname{sgn}(N).$$

**Proposition 3.2 (Exact `i128` Tie-Breaking Soundness).** *Define the rounding advance predicate $\operatorname{adv}(q, r, D; \rho)$ across all five `Rounding` modes $\rho$:*
- *`Rounding::Floor`: $r < 0$,*
- *`Rounding::Ceil`: $r > 0$,*
- *`Rounding::TowardZero`: $\text{false}$,*
- *`Rounding::Nearest`: $2|r| \ge D$,*
- *`Rounding::NearestEven`: $2|r| > D \;\lor\; (2|r| = D \;\land\; q \not\equiv 0 \pmod 2)$,*

*and set $q^* := q + \operatorname{sgn}(r)$ when $\operatorname{adv}$ holds and $q^* := q$ otherwise (checked into `i64`). Then:*
1. *$q^* = \lfloor N / D \rfloor$ for `Floor`, $q^* = \lceil N / D \rceil$ for `Ceil`, $q^* = \operatorname{trunc}(N / D)$ for `TowardZero`, $q^*$ is the nearest integer with exact half-DBU ties ($2|r| = D$) broken away from zero for `Nearest`, and $q^*$ is the nearest integer with exact half-DBU ties broken to the unique even integer for `NearestEven`;*
2. *for every $N \in \mathbb{Z}$ and $D > 0$, $q^*_{\text{Floor}} \le q^*_\rho \le q^*_{\text{Ceil}}$ holds for all $\rho$, and $q^*$ is exact with zero floating-point midpoint perturbation (for example, $1.5\,\mathrm{nm}$ on a $1\,\mathrm{nm}$ grid has $N = 1{,}500{,}000$, $D = 1{,}000{,}000$, $2|r| = D$ identically).*

*Proof.* Because $0 \le |r| < D$, the true quotient satisfies $N / D = q + r / D$ with $|r / D| < 1$. When $r = 0$, $\operatorname{sgn}(r) = 0$ and all five modes return $q^* = q = N / D$. When $r > 0$, $q < N / D < q + 1$: `Floor` and `TowardZero` select $q$; `Ceil` selects $q + 1 = q + \operatorname{sgn}(r)$; and the midpoint condition $r / D \gtreqless \frac{1}{2}$ is algebraically equivalent to $2|r| \gtreqless D$ in exact integer arithmetic (avoiding any division or floating-point rounding). When $r < 0$, $q - 1 < N / D < q$: `Ceil` and `TowardZero` select $q$; `Floor` selects $q - 1 = q + \operatorname{sgn}(r)$; and $2|r| \gtreqless D$ tests distance from $q$ toward $q - 1$ symmetrically. For `NearestEven`, when $2|r| = D$ the two equidistant integers are $q$ and $q + \operatorname{sgn}(r)$, which have opposite parities; advancing iff $q$ is odd therefore selects the unique even integer unconditionally. Because `Floor` selects $\min\{q, q + \operatorname{sgn}(r)\}$ and `Ceil` selects $\max\{q, q + \operatorname{sgn}(r)\}$, every mode satisfies $q^*_{\text{Floor}} \le q^*_\rho \le q^*_{\text{Ceil}}$. $\blacksquare$

### 3.3 Exact Checked `i128` Orientation Predicates & Shoelace Area vs. Catastrophic `f64` Cancellation

For three integer grid points $A = (x_A, y_A)$, $B = (x_B, y_B)$, $C = (x_C, y_C) \in \mathbb{Z}^2$ sharing a `DbuScale`, `DbuCoord::orient2d_exact(A, B, C)` evaluates the exact signed parallelogram area in $\mathrm{DBU}^2$:

$$\operatorname{orient2d}(A, B, C) := (x_B - x_A)(y_C - y_A) - (y_B - y_A)(x_C - x_A) \in \mathbb{Z},$$

widening every coordinate to `i128` before subtracting and using checked multiplication and subtraction (`checked_mul`, `checked_sub`) to reject overflow cleanly instead of wrapping.

**Theorem 3.3 (Exact `i128` Orientation & Shoelace Soundness vs. `f64` Cancellation).**
1. *(Exact algebraic invariants)* *Whenever all checked `i128` intermediates remain within $[-2^{127}, 2^{127} - 1]$ (guaranteed unconditionally whenever all coordinate differences satisfy $|\Delta x|, |\Delta y| \le 2^{62}$), `DbuCoord::orient2d_exact` satisfies:*
   - *exact antisymmetry: $\operatorname{orient2d}(A, B, C) = -\operatorname{orient2d}(A, C, B)$ (when neither equals $-2^{127}$),*
   - *exact cyclic invariance: $\operatorname{orient2d}(A, B, C) = \operatorname{orient2d}(B, C, A) = \operatorname{orient2d}(C, A, B)$,*
   - *exact translation invariance: $\operatorname{orient2d}(A + T, B + T, C + T) = \operatorname{orient2d}(A, B, C)$ for all shifts $T$,*
   - *exact collinearity characterization: $\operatorname{orient2d}(A, B, C) = 0$ if and only if $A, B, C$ are mathematically collinear.*
2. *(Exact polygon shoelace area)* *For any simple lattice polygon $P = (P_0, \dots, P_{n-1})$ at common `DbuScale`, the anchored shoelace sum*
   $$2 A_{\mathrm{DBU}^2}(P) := \sum_{i=1}^{n-2} \operatorname{orient2d}(P_0, P_i, P_{i+1}) = \sum_{i=0}^{n-1} \bigl((x_i - x_0)(y_{i+1} - y_0) - (x_{i+1} - x_0)(y_i - y_0)\bigr)$$
   *(with $P_n := P_0$) equals exactly twice the signed Euclidean area of $P$ in $\mathrm{DBU}^2$ with zero rounding error and full translation invariance.*
3. *(Catastrophic `f64` cancellation at $10^{15}\,\mathrm{DBU}$)* *Consider the wafer-scale triplet*
   $$A = (0, 0), \qquad B = (10^{15}, 10^{15} + 1), \qquad C = (10^{15} + 1, 10^{15} + 2)$$
   *in `DbuScale::PICOMETER` ($10^{15}\,\mathrm{pm} = 1\,\mathrm{km}$ reticle/wafer coordinate). In exact `i128` arithmetic:*
   $$\operatorname{orient2d}(A, B, C) = 10^{15}(10^{15} + 2) - (10^{15} + 1)^2 = (10^{30} + 2 \cdot 10^{15}) - (10^{30} + 2 \cdot 10^{15} + 1) = -1 < 0.$$
   *In IEEE-754 `f64`, both products have magnitude $10^{30}$ where $\operatorname{ulp}(10^{30}) = 2^{99 - 52} = 2^{47} \approx 1.41 \times 10^{14} \gg 1$, so both products round to the identical `f64` value and their difference collapses to `0.0` (100% relative error, misclassifying a strictly clockwise turn as collinear). `DbuCoord::orient2d_exact` resolves the exact value `-1` with zero precision loss.*

*Proof.*
**1.** Expanding $(x_B - x_A)(y_C - y_A) - (y_B - y_A)(x_C - x_A)$ as the $3 \times 3$ determinant

$$\operatorname{orient2d}(A, B, C) = \det \begin{pmatrix} 1 & x_A & y_A \\ 1 & x_B & y_B \\ 1 & x_C & y_C \end{pmatrix}$$

immediately yields antisymmetry under any transposition of two rows, invariance under even cyclic permutations, and invariance under adding $T = (t_x, t_y)$ (which adds $t_x \cdot \text{col}_1$ and $t_y \cdot \text{col}_1$ to $\text{col}_2, \text{col}_3$). If $|\Delta x|, |\Delta y| \le 2^{62}$, each product has magnitude $\le 2^{124}$, so their difference has magnitude $\le 2^{125} < 2^{127} - 1$ and never overflows `i128`.

**2.** Translating all vertices by $-P_0$ leaves signed area unchanged, and Green's theorem for the piecewise-linear boundary $\partial P$ yields $2 A(P) = \oint_{\partial P} (x\,dy - y\,dx) = \sum_{i=0}^{n-1} ((x_i - x_0)(y_{i+1} - y_0) - (x_{i+1} - x_0)(y_i - y_0))$, which telescopes to $\sum_{i=1}^{n-2} \operatorname{orient2d}(P_0, P_i, P_{i+1})$ since the $i = 0$ and $i = n - 1$ terms vanish identically.

**3.** For $A = (0, 0)$, $B = (10^{15}, 10^{15} + 1)$, $C = (10^{15} + 1, 10^{15} + 2)$, every coordinate is exact in `f64` ($10^{15} < 2^{53}$), yet the intermediate products equal $10^{30} + 2 \cdot 10^{15}$ and $10^{30} + 2 \cdot 10^{15} + 1$. Because $2^{99} < 10^{30} < 2^{100}$, adjacent `f64` values near $10^{30}$ are separated by $2^{99 - 52} = 2^{47} = 140{,}737{,}488{,}355{,}328$; the difference of $1$ falls 47 bits below the least significant bit of `f64`, causing complete cancellation to `0.0`. In `i128`, $10^{30} + 2 \cdot 10^{15} + 1 < 2^{100} \ll 2^{127} - 1$, so exact subtraction returns `-1`. $\blacksquare$

---

## 4. Conforming 2.5D-to-3D Prism-to-Tetrahedron Extrusion & Watertight Manifold Certification

**Implementation:** `crates/thaum-mesh/src/extrude.rs`, `crates/thaum-mesh/src/mesh.rs`, `crates/thaum-mesh/src/operators.rs`.

`thaum-mesh::extrude` provides two globally conforming 2.5D-to-3D tetrahedral extrusion pipelines plus an independent topological watertightness auditor:
- **Single-polygon extrusion (`extrude_polygon_to_tetrahedra`)**: validates a simple counter-clockwise `Polygon2D` (accepting typed `Length` coordinates or integer DBU coordinates via `Polygon2D::from_i64_dbu`), triangulates it without Steiner points via quality-maximizing ear clipping (`triangulate_polygon_2d`, tolerances `AREA_REL_TOL = 1e-14`, `GEOM_REL_TOL = 1e-12`, fallback `DEGENERACY_REL_TOL = 1e-15`), extrudes across `z_subdivisions >= 1` vertical slabs, and splits each triangular prism into 3 tetrahedra via `dompierre_prism_tets`.
- **Multi-layer rectilinear PDK stack extrusion (`extrude_rectilinear_stack`)**: collects all X and Y mask breakpoints from `StackLayerSpec` / `RectMaskBox` across all layers (deduplicated within `GEOM_REL_TOL * span`), validates Z-stack contiguity without gaps or overlaps, and decomposes every rectilinear voxel via the conforming 6-tetrahedron Kuhn / Freudenthal rule (`hex_kuhn_tets`) with zero hanging nodes.
- **Topological audit (`check_watertight_surface`)**: extracts outward faces of every tetrahedron, cancels matched opposite interior faces, checks boundary edge incidence and half-edge winding, and reports `BoundaryTopologyReport` including $\chi = V - E + F$.

### 4.1 Dompierre's Global-Vertex-Index Diagonal Rule and Exact Volume Conservation

For a counter-clockwise 2D triangle $\Delta = [v_0, v_1, v_2]$ of positive area $A_\Delta > 0$ extruded between Z-levels $z_k$ and $z_{k+1} = z_k + h$ ($h > 0$), `dompierre_prism_tets` cyclically rotates $[v_0, v_1, v_2]$ into $(a, b, c)$ so that $a = \min(v_0, v_1, v_2)$ (preserving CCW orientation in the $xy$-plane). Writing bottom vertices $(a_0, b_0, c_0)$ at $z_k$ and top vertices $(a_1, b_1, c_1)$ at $z_{k+1}$:
- **Case 1 ($a < b < c$):**
  $$K_1 = [a_0, b_0, c_0, c_1], \qquad K_2 = [a_0, b_0, c_1, b_1], \qquad K_3 = [a_0, b_1, c_1, a_1].$$
- **Case 2 ($a < c < b$):**
  $$K_1 = [a_0, b_0, c_0, b_1], \qquad K_2 = [a_0, c_0, c_1, b_1], \qquad K_3 = [a_0, b_1, c_1, a_1].$$

**Theorem 4.1 (Conforming Global-Index Face Matching and Exact Prism Volume Conservation).** *For every CCW triangle $\Delta = [v_0, v_1, v_2]$ ($A_\Delta > 0$) and vertical slab thickness $h > 0$:*
1. *(Conforming vertical quad diagonals)* *In both Case 1 and Case 2, the three vertical quadrilateral walls over undirected 2D edges $\{a, b\}$, $\{b, c\}$, and $\{a, c\}$ are each triangulated along the **exact diagonal connecting the lower-index bottom vertex to the higher-index top vertex**, $\min(u, v)_0 \to \max(u, v)_1$. Because this choice depends solely on the global 2D vertex indices $\{u, v\}$ and never on the third vertex of either adjacent triangle, every pair of adjacent prisms sharing an interior 2D edge triangulates their common vertical quad identically (zero non-conforming diagonal crossings or T-junctions).*
2. *(Positive orientation and exact volume sum)* *All three tetrahedra $K_1, K_2, K_3$ have identical strictly positive signed volume*
   $$V^{\text{signed}}(K_1) = V^{\text{signed}}(K_2) = V^{\text{signed}}(K_3) = +\frac{1}{3} A_\Delta h > 0,$$
   *summing identically to the exact prism volume $V(K_1) + V(K_2) + V(K_3) = A_\Delta h = V_{\text{prism}}$.*
3. *(Global volume conservation)* *Summing across all $n - 2$ triangles of `triangulate_polygon_2d` and all $n_z$ slabs in `extrude_polygon_to_tetrahedra` yields exact total volume $V_{\text{mesh}} = \operatorname{area}(\text{polygon}) \cdot \texttt{thickness}$; identically, in `extrude_rectilinear_stack`, every voxel splits via `hex_kuhn_tets` into 6 positively oriented tetrahedra of exact volume $\frac{1}{6} \Delta x_i \Delta y_j \Delta z_k$, summing to $(\Delta X)(\Delta Y)\sum_\ell h_\ell$.*

*Proof.*
**Part 1:** Inspect the vertical wall faces of $K_1, K_2, K_3$:
- In **Case 1 ($a < b < c$)**:
  - Quad $(a, b)$ ($a < b$): split into $[a_0, b_0, b_1] \subset \partial K_2$ and $[a_0, b_1, a_1] \subset \partial K_3$ along diagonal $a_0 \to b_1 = \min(a, b)_0 \to \max(a, b)_1$.
  - Quad $(b, c)$ ($b < c$): split into $[b_0, c_0, c_1] \subset \partial K_1$ and $[b_0, c_1, b_1] \subset \partial K_2$ along diagonal $b_0 \to c_1 = \min(b, c)_0 \to \max(b, c)_1$.
  - Quad $(a, c)$ ($a < c$): split into $[a_0, c_0, c_1] \subset \partial K_1$ and $[a_0, c_1, a_1] \subset \partial K_3$ along diagonal $a_0 \to c_1 = \min(a, c)_0 \to \max(a, c)_1$.
  - Interior shared faces: $[a_0, b_0, c_1]$ (shared by $K_1, K_2$) and $[a_0, b_1, c_1]$ (shared by $K_2, K_3$).
- In **Case 2 ($a < c < b$)**:
  - Quad $(a, b)$ ($a < b$): split into $[a_0, b_0, b_1] \subset \partial K_1$ and $[a_0, b_1, a_1] \subset \partial K_3$ along diagonal $a_0 \to b_1 = \min(a, b)_0 \to \max(a, b)_1$.
  - Quad $(b, c)$ ($c < b$): split into $[c_0, b_0, b_1] \subset \partial K_1$ and $[c_0, c_1, b_1] \subset \partial K_2$ along diagonal $c_0 \to b_1 = \min(b, c)_0 \to \max(b, c)_1$.
  - Quad $(a, c)$ ($a < c$): split into $[a_0, c_0, c_1] \subset \partial K_2$ and $[a_0, c_1, a_1] \subset \partial K_3$ along diagonal $a_0 \to c_1 = \min(a, c)_0 \to \max(a, c)_1$.
  - Interior shared faces: $[a_0, c_0, b_1]$ (shared by $K_1, K_2$) and $[a_0, b_1, c_1]$ (shared by $K_2, K_3$).

Every perimeter boundary face emitted by `extrude_polygon_to_tetrahedra` uses the exact same `if u < v { u0 -> v1 } else { v0 -> u1 }` rule, matching the outer tetrahedron wall triangles identically. Horizontally, adjacent Z-slabs $k$ and $k + 1$ share identical triangle faces $[a_1, b_1, c_1]$.

**Part 2:** Let $u = (p_b - p_a)_{xy} = (u_x, u_y)$ and $v = (p_c - p_a)_{xy} = (v_x, v_y)$. Because $(a, b, c)$ is a cyclic permutation of CCW $[v_0, v_1, v_2]$, $D := u_x v_y - u_y v_x = 2 A_\Delta > 0$. Evaluating $6 V^{\text{signed}}(P_0, P_1, P_2, P_3) = \det[P_1 - P_0,\, P_2 - P_0,\, P_3 - P_0]$ using column operations:
- **Case 1:**
  - $K_1 = [a_0, b_0, c_0, c_1]$: $\det[(u, 0), (v, 0), (v, h)] = \det[(u, 0), (v, 0), (0, h)] = +D h = +2 A_\Delta h$.
  - $K_2 = [a_0, b_0, c_1, b_1]$: $\det[(u, 0), (v, h), (u, h)] = \det[(u, 0), (v, h), (0, h)] = +D h = +2 A_\Delta h$.
  - $K_3 = [a_0, b_1, c_1, a_1]$: $\det[(u, h), (v, h), (0, h)] = \det[(u, 0), (v, 0), (0, h)] = +D h = +2 A_\Delta h$.
- **Case 2:**
  - $K_1 = [a_0, b_0, c_0, b_1]$: $\det[(u, 0), (v, 0), (u, h)] = \det[(u, 0), (v, 0), (0, h)] = +D h = +2 A_\Delta h$.
  - $K_2 = [a_0, c_0, c_1, b_1]$: $\det[(v, 0), (v, h), (u, h)] = \det[(v, 0), (0, h), (u, 0)] = -h(v_x u_y - v_y u_x) = +D h = +2 A_\Delta h$.
  - $K_3 = [a_0, b_1, c_1, a_1]$: $\det[(u, h), (v, h), (0, h)] = +D h = +2 A_\Delta h$.

Dividing by $6$ gives $V^{\text{signed}}(K_1) = V^{\text{signed}}(K_2) = V^{\text{signed}}(K_3) = \frac{1}{3} A_\Delta h > 0$ and $\sum_{m=1}^3 V(K_m) = A_\Delta h$.

**Part 3:** Ear clipping partitions any simple $n$-gon into $n - 2$ disjoint triangles whose areas sum to $\operatorname{area}(\text{polygon})$, and `hex_kuhn_tets` partitions each rectangular prism $[x_i, x_{i+1}] \times [y_j, y_{j+1}] \times [z_k, z_{k+1}]$ into 6 congruent order-simplices of volume $\frac{1}{6} \Delta x_i \Delta y_j \Delta z_k$ matching opposite face diagonals across every shared interior voxel face. $\blacksquare$

### 4.2 Closed 2-Manifold Watertight Boundary, Euler Characteristic, and Discrete de Rham Exactness

**Theorem 4.2 (Watertight 2-Manifold Certification, Euler Characteristic, and Discrete de Rham Invariants).** *Let $\mathcal{M}$ be any 3D tetrahedral `Mesh<F>` produced by `extrude_polygon_to_tetrahedra` over a simple $n$-gon ($n \ge 3$, $n_z \ge 1$) or by `extrude_rectilinear_stack` ($n_x, n_y, n_z \ge 1$). Then:*
1. *(Watertight oriented 2-manifold boundary)* *In `check_watertight_surface(&M)`, every interior triangular face has exact incidence `(pos_count = 1, neg_count = 1)` and cancels cleanly, and every remaining boundary edge has exact half-edge incidence `(forward = 1, reverse = 1)`, yielding `open_edges == 0`, `non_manifold_edges == 0`, `orientation_mismatches == 0`, and `is_watertight_manifold == true`.*
2. *(Exact genus-0 Euler characteristic)* *The extracted boundary triangulation $\partial \mathcal{M}$ is homeomorphic to the 2-sphere $S^2$ and satisfies the exact Euler–Poincaré identity*
   $$\chi(\partial \mathcal{M}) = V_{\partial} - E_{\partial} + F_{\partial} = 2.$$
3. *(Exact discrete de Rham cochain complex)* *Passing $\mathcal{M}$ to `SimplicialComplex::from_tetrahedral_mesh` yields an exact 3D simplicial cochain complex satisfying*
   $$d_1 d_0 = 0, \qquad d_2 d_1 = 0, \qquad \operatorname{curl\_faces}(\operatorname{grad\_edges}(\phi)) = 0, \qquad \operatorname{div\_cells}(\operatorname{curl\_faces}(\mathbf{H})) = 0$$
   *for all nodal 0-cochains $\phi$ and edge 1-cochains $\mathbf{H}$ (up to IEEE-754 roundoff).*

*Proof.*
**1.** For a positively oriented tetrahedron $[a, b, c, d]$, `check_watertight_surface` emits the four outward-oriented faces $[a, c, b]$, $[a, b, d]$, $[a, d, c]$, $[b, c, d]$ (each normal points strictly away from the opposite vertex). By Theorem 4.1 (and Kuhn conformance for `extrude_rectilinear_stack`), every interior triangular face is shared by exactly two tetrahedra lying on opposite sides of the face, hence induces opposite canonical orientations `(pos_count = 1, neg_count = 1)` and cancels. Every exterior triangular face belongs to exactly one tetrahedron (`(1, 0)` or `(0, 1)`) with outward normal; because every pair of adjacent exterior boundary triangles shares a boundary edge with consistent outward orientation across the edge, the two triangles traverse that edge in opposite directions (`forward = 1, reverse = 1`). Thus `open_edges = non_manifold_edges = orientation_mismatches = 0` and `is_watertight_manifold = true`.

**2.** Direct combinatorial count on `extrude_polygon_to_tetrahedra` for an $n$-gon extruded through $n_z$ slabs:
- **Boundary vertices:** every perimeter vertex across all $n_z + 1$ Z-levels lies on $\partial \mathcal{M}$, so $V_\partial = n(n_z + 1)$.
- **Boundary faces:** two caps of $n - 2$ triangles each plus $n \cdot n_z$ vertical quads split into $2$ triangles each:
  $$F_\partial = 2(n - 2) + 2 n n_z.$$
- **Boundary edges:** since every boundary edge is incident to exactly 2 boundary triangles (`3 F_∂ = 2 E_∂`),
  $$E_\partial = \frac{3}{2} F_\partial = 3(n - 2) + 3 n n_z.$$
- **Euler characteristic:**
  $$\chi(\partial \mathcal{M}) = V_\partial - E_\partial + F_\partial = n(n_z + 1) - \bigl(n - 2 + n n_z\bigr) = n n_z + n - n + 2 - n n_z = 2.$$
An identical count on `extrude_rectilinear_stack` ($n_x \times n_y \times n_z$ cells) gives $V_\partial = 2(n_x n_y + n_y n_z + n_z n_x) + 2$, $F_\partial = 4(n_x n_y + n_y n_z + n_z n_x)$, and $E_\partial = \frac{3}{2} F_\partial = 6(n_x n_y + n_y n_z + n_z n_x)$, whence $V_\partial - E_\partial + F_\partial = 2$.

**3.** By Theorem 4.1 and Part 1, $\mathcal{M}$ is a valid conforming tetrahedral `Mesh<F>` with strictly non-degenerate cells and uniquely matched interior faces and edges. Theorem 1.2 of `docs/proofs/mesh_operators_and_gum_supplements.md` therefore applies directly to `SimplicialComplex::from_tetrahedral_mesh(&M)`, yielding $d_1 d_0 = 0$, $d_2 d_1 = 0$, $\operatorname{curl\_faces} \circ \operatorname{grad\_edges} = 0$, and $\operatorname{div\_cells} \circ \operatorname{curl\_faces} = 0$. $\blacksquare$

---

## 5. Formal Verification Coverage (`#[cfg(kani)]` + `cargo-fuzz`)

The algebraic, boundary, and parser-robustness properties proved in Sections 1–4 and in `docs/proofs/mesh_operators_and_gum_supplements.md` are backed by both bounded model checking under Kani (`#[cfg(kani)]`) and structure-aware/coverage-guided fuzzing (`cargo-fuzz` + deterministic CI regression corpus).

### 5.1 Kani Bounded Model-Checking Harnesses (`crates/thaum-core/src/kani_proofs.rs`)

| # | Kani Harness (`crates/thaum-core/src/kani_proofs.rs`) | Verified Property / Invariant |
| :-: | :--- | :--- |
| 1 | `dimension_abelian_group_laws` | Free abelian group laws (identity, commutativity, associativity, inverse, and division cancellation) across all bounded 8-tuple `Dimension` exponents ($[-16, 16]^8$) |
| 2 | `si_prefix_exact_power_of_ten_invariants` | Strict positivity, finiteness, mirror-pair exponent negation across `SiPrefix::ALL`, and exact `pow10_exact` identity for all $|e| \le 22$ |
| 3 | `temperature_affine_torsor_invariants` | Affine torsor zero-translation/round-trip identities (`(t + dt) - t`), bit-preserving `Temperature::from_kelvin`, and `ABSOLUTE_ZERO..` guard rejecting all NaN and negative kelvin values |
| 4 | `absolute_pressure_non_negative_invariant` | Vacuum non-negativity ($p \ge 0$, finite) across `AbsolutePressure::new` and `AbsolutePressure::checked_add` |
| 5 | `dyn_quantity_dimension_safety` | `DynQuantity::try_add` succeeds if and only if physical `Dimension`s match, preserving dimension and computing the exact SI sum |
| 6 | `dbu_length_roundtrip_and_checked_arithmetic` | Exact integer-femtometer `DbuScale` validation, zero-drift `DbuLength` round-trip (`-10^9..=10^9`), `NANOMETER ↔ PICOMETER` rescale identity, and non-wrapping `i64` / `i128` checked arithmetic across `i64::MIN..=i64::MAX` |
| 7 | `dbu_orient2d_antisymmetry_and_box_invariants` | Checked `i128` `DbuCoord::orient2d_exact` antisymmetry ($\operatorname{orient2d}(a, b, c) = -\operatorname{orient2d}(a, c, b)$), collinearity degeneracy, and `DbuBox` containment / non-negative span / inverted-bound rejection |

### 5.2 Standalone `cargo-fuzz` Targets (`fuzz/fuzz_targets/`) & Deterministic CI Corpus

| # | `cargo-fuzz` Target (`fuzz/fuzz_targets/`) | Deterministic CI Regression Mirror (`tests/fuzz_corpus_regression.rs`) | Invariants Verified Under Arbitrary Adversarial Inputs |
| :-: | :--- | :--- | :--- |
| 1 | `spice_dialect.rs` | `spice_dialect_fuzz_corpus_zero_panics_and_roundtrip` | Zero panics across `parse_spice::<Resistance>`, `parse_spice::<Capacitance>`, `SpiceDialect::{StrictSpice, SiRoundTrip}::parse_quantity::<Voltage>`, `parse_spice_leading_quantity`, and `DynQuantity::parse_spice_with`; finite `Ok(q)` formats via `format_quantity` / `format_scalar` and round-trips identically under both `StrictSpice` and `SiRoundTrip` |
| 2 | `ucum_parser.rs` | `ucum_parser_fuzz_corpus_zero_panics_and_roundtrip` | Zero panics across `parse_ucum_unit`, `parse_ucum_quantity::<Length>`, `parse_ucum_quantity::<Voltage>`, `parse_ucum_temperature`, and `DynQuantity::parse_ucum`; finite typed and dynamic `Ok` values format via `format_ucum_quantity` / `to_ucum_string` and round-trip cleanly preserving dimension and exact SI value |
| 3 | `dsi_parser.rs` | `dsi_xml_and_json_fuzz_corpus_zero_panics_and_roundtrip` (`#[cfg(feature = "d-si")]`) | Zero panics across `dsi_unit_to_ucum`, `parse_dsi_unit`, `DsiReal::<Voltage>::{from_dsi_xml, from_dsi_json}`, `DsiRealDyn::{from_dsi_xml, from_dsi_json}`, and `DsiRealList::<Voltage>`; valid translated units parse as valid UCUM, and `Ok` records re-serialize to XML and JSON and re-parse cleanly |
| 4 | `dbu_parser.rs` | `crates/thaum-core/tests/dbu_bridge.rs` (plus `axis_formatter_fuzz_corpus_zero_panics` in `tests/fuzz_corpus_regression.rs`) | Zero panics across `DbuScale::from_femtometers`, `DbuLength::{parse_dbu, parse_dbu_rounded, from_length_rounded}` across all 5 `Rounding` modes, `Floor <= Ceil` monotonicity, and `DbuCoord::orient2d_exact` antisymmetry ($\operatorname{orient2d}(a, b, c) = -\operatorname{orient2d}(a, c, b)$) and cyclic symmetry across both mid-range and full-`i64` inputs |
