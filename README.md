# Active Inference is Optimal Control — POMDP Benchmark Suite

Self-contained, reproducible `pymdp` POMDP benchmark code for two companion papers by Rafael Kaufmann (2026):

1. **Paper 1:** *Active Inference is Optimal Control* ([SSRN 7504418](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418))
2. **Paper 2:** *When Does Optimal Control Look Like Information Gain? A Bridge Between Active Inference and Decision Theory* ([SSRN 7693121](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7693121))

All experiments use the [`inferactively-pymdp`](https://github.com/infer-actively/pymdp) JAX backend alongside exact closed-loop and Bayes-adaptive dynamic programming on shared factored `(A, B, C, D[, pA])` POMDP tensors, with automated tests checking controller identities and `pymdp.agent.Agent` agreement.

---

## Quickstart

Requires Python `3.11`–`3.12` and [`uv`](https://docs.astral.sh/uv/) (or standard `pip`).

```bash
# 1. Create the locked virtual environment and install dependencies
uv sync

# 2. Reproduce both POMDP figures (PDF + PNG) and benchmark JSON into ./outputs/
uv run reproduce-all
```

Reproduce a single paper or choose a custom output directory:

```bash
uv run reproduce-all --paper 1 --output-dir outputs/paper1
uv run reproduce-all --paper 2 --output-dir outputs/paper2
```

Run the test suite (checking DP vs. policy-tree agreement, `pymdp.agent.Agent` parity, and every published table entry):

```bash
uv sync --extra dev
uv run pytest -v
```

Any benchmark module can also be executed standalone:

```bash
uv run python -m aif_optimal_control.paper1.verify_controller_equivalence --output-dir outputs
uv run python -m aif_optimal_control.paper1.pomdp_simulations --output-dir outputs
uv run python -m aif_optimal_control.paper2.regimes_tmaze_simulations --output-dir outputs
```

---

## Benchmarks & Figures

| Paper Artifact | Module | Generated Output(s) |
| :--- | :--- | :--- |
| **Paper 1 — Tables 2 & 3:** 6-controller POMDP suite (Tasks A, B, C1, C2) & $\kappa$-precision sweep | `aif_optimal_control.paper1.verify_controller_equivalence` | `pomdp_benchmark_results.json` + console tables |
| **Paper 1 — Figure 5:** Diagnostic POMDP benchmarks & $\kappa$-precision sweep | `aif_optimal_control.paper1.pomdp_simulations` | `pomdp_simulations.pdf`, `.png` |
| **Paper 2 — Figure 3 & Table 2:** Unified 5-regime `pymdp` T-Maze + Noisy TV benchmarks | `aif_optimal_control.paper2.regimes_tmaze_simulations` | `regimes_tmaze_benchmarks.pdf`, `.png` + console summary |

### Paper 1, Figure 5 — Diagnostic POMDP Benchmarks & Preference-Precision Sweep

![Paper 1, Figure 5: Diagnostic POMDP benchmarks and kappa-precision sweep](figures/pomdp_simulations.png)

Compares six `(functional, lookahead)` combinations on identical factored `(A, B, C, D)` tensors and movement cost $c_{\mathrm{move}} = 0.10$ nats: canonical $\mathbf{G}$ under closed-loop lookahead (Bellman DP and direct policy-tree minimization), canonical $\mathbf{G}$ under open-loop lookahead (OLFC), outcome EFE $G_1$ under open-loop lookahead (`pymdp`), state EFE $G_2$ under open-loop lookahead, and outcome EFE $G_1$ under closed-loop lookahead (Sophisticated Inference).

- **(A) Canonical T-Maze ($H = 0$):** Two-step hidden-context maze with deterministic observations throughout. Closed-loop $\mathbf{G}$ (DP and Tree), open-loop $G_1$, and closed-loop $G_1$ (SI) inspect the cue and reach the baited arm ($100\%$, $+1.30$ nats), while open-loop $\mathbf{G}$ and open-loop $G_2$ never inspect the cue ($50\%$, $-0.10$ nats).
- **(B) T-Maze + 16-State Noisy TV ($H = 0$, $H(Z) = \ln 16$):** Adds a task-irrelevant 16-state stochastic distractor while keeping observation likelihoods deterministic everywhere. Closed-loop $\mathbf{G}$ (DP and Tree) ignores the distractor and solves the maze ($100\%$, $+1.30$ nats), whereas unweighted Shannon information gain diverts $G_1$ under both open-loop and closed-loop lookahead to the Noisy TV at unit precision ($0\%$, $-1.60$ nats).
- **(C1) Known Dark Pantry ($H = \ln 2$):** Single-step choice between a dark pantry with known food ($+0.50$ nats, binary sensor noise $H = \ln 2$) and an empty bright room ($0$ nats, $H = 0$). Canonical $\mathbf{G}$ (DP, Tree, and OLFC) enters the pantry ($100\%$, $+0.40$ nats), whereas explicit ambiguity penalization under $G_2$ and exact pushforward $G_1^{\mathrm{push}}$ (both open-loop and closed-loop, which coincide at $T=1$) keeps the agent in the bright room at unit precision ($0\%$, $-0.10$ nats).
- **(C2) Dark Room + Light Switch ($H: \ln 2 \to 0$):** Two-step hidden-food maze whose visual channel is uninformative in the dark ($H = \ln 2$) unless the agent first flips a light switch ($H = 0$). Closed-loop $\mathbf{G}$ (DP and Tree) flips the switch via Bayes' rule without an explicit ambiguity penalty ($100\%$, $+1.30$ nats), matching $G_1$ (open-loop and closed-loop) and $G_2$, while open-loop $\mathbf{G}$ remains at $50\%$.
- **(D) Task B preference-precision sweep ($C \mapsto \kappa C$):** Closed-loop $\mathbf{G}$ (DP / Tree) stays at $100\%$ for all $\kappa$. Open-loop $G_1$ never visits the cue at any $\kappa$ (capping at $50\%$ once guessing on step 2 beats watching the TV twice). Closed-loop $G_1$ (Sophisticated Inference) transitions to $100\%$ above $\kappa_B^* = \ln(16)/1.5 \approx 1.85$, where scaled preferences dominate the $O(1)$ node-level Shannon term and converge to closed-loop $\mathbf{G}$.
- **(E) Task C1 preference-precision sweep ($C \mapsto \kappa C$):** Canonical $\mathbf{G}$ acquires food for all $\kappa$, while $G_1^{\mathrm{push}} = G_2$ (OL and CL coincide at $T=1$) transitions to $100\%$ above $\kappa_{C1}^* = \ln(2)/0.5 \approx 1.39$, where scaled pragmatic value outweighs the $\ln 2$ ambiguity penalty.

### Paper 2, Figure 3 — Unified T-Maze & Noisy TV Benchmarks Across Regimes 1–5

![Paper 2, Figure 3: Unified T-Maze and Noisy TV benchmarks across Regimes 1-5](figures/regimes_tmaze_benchmarks.png)

Evaluates Exact Closed-Loop / Bayes-Adaptive Bellman DP against `pymdp` controllers—Pragmatic ($\alpha = 0$), Unscoped EFE 1, Fixed Scoped ($\alpha = 1$), and parameter-free VOI-aligned Scoped surrogates—across the five truncated-horizon regimes of Paper 2.

- **(A) T-Maze & Noisy TV:** Shared base environment across Regimes 1–5: Start, Left/Right Arms, informative Cue, and a 16-state task-irrelevant Noisy TV alcove.
- **(B) Open-Loop Lookahead ($T = 2$):** Expected return as a function of epistemic weight $\alpha$ under receding-horizon execution. Pragmatic open-loop planning ($\alpha = 0$) scores $-0.10$ nats; unscoped EFE diverts to the Noisy TV ($-1.60$ nats); scoping information gain to control-relevant modalities recovers Exact DP ($+1.30$ nats) for all $\alpha > c_{\mathrm{move}}/\ln 2 \approx 0.144$, including unit weight $\alpha = 1$.
- **(C) Finite Budget ($B = 20$):** Cumulative return versus fraction of step budget spent in a multi-arm explore-and-harvest corridor. Pragmatic ($\alpha = 0$) never explores ($2.00$ nats), unscoped EFE stays on the Noisy TV ($0.00$ nats), and fixed-weight scoped EFE ($\alpha = 1$) explores all 20 steps with zero harvests ($0.00$ nats). Remaining-budget weighting $(1 - f)$ achieves $14.05$ nats ($87.7\%$ of Exact Budget DP at $16.02$ nats), trailing DP only when a top-tier arm is discovered early and value-blind Shannon entropy keeps inspecting.
- **(D) Multi-Episode Learning ($K \in \{1,\dots,40\}$):** Mean return per episode under Dirichlet `pA` parameter learning (`learn_A=True`, `lr_pA=1.0`). Under uniform priors, fixed-weight scoped EFE ($\alpha = 1$) never explores ($+0.25$ nats/ep). Weighting parameter novelty by remaining episodes $(K - k)$ unlocks exploration ($+0.32$ nats/ep) and respects the $K = 1$ boundary across priors, but trails Exact Bayes-Adaptive DP ($+0.46$ nats/ep at $K = 40$, approaching the $+0.57$ nats/ep full-information ceiling) because visit-count novelty ignores empirical payoff deficits.
- **(E) Mortal Horizon ($T \sim \mathrm{Geom}(h)$, $T_{\max} = 5$):** Expected return across per-step stopping hazard $h$. Fixed-deadline DP defers cue inspection too late ($+0.38$ nats at $h = 0.25$); unweighted scoped EFE still detours to the cue under high hazard ($+0.10$ nats at $h = 0.85$). Survival-weighted VOI Scoped tracks Exact Hazard DP ($+0.79$ nats at $h = 0.25$; $+0.17$ nats at $h = 0.85$), switching to immediate prior-best arm commitment near the optimal hazard crossover.
- **(F) Unknown Task ($V \sim \mathcal{P}_V$, $M = 4$):** Expected return after a single pre-play sensing step before a random downstream task potential is revealed. Subspace-scoped VOI chooses the full cue and matches Exact $\mathcal{P}_V$-Averaged DP ($+1.14$ nats), outperforming Single-Task DP ($+0.88$ nats, coarse cue), Pragmatic ($+0.71$ nats, stay), and Unscoped EFE ($+0.61$ nats, Noisy TV).

---

## Verification Invariants

Running `uv run pytest -v` checks:

- **Closed-loop equivalence:** Belief-space Bellman DP matches direct minimization over closed-loop policy trees $\Pi_{\mathrm{tree}}$ to $< 10^{-12}$ across Tasks A, B, C1, and C2.
- **`pymdp` agent agreement:** Batched JAX `pymdp.control` evaluators match `pymdp.agent.Agent.infer_states`, `Agent.infer_policies`, and `Agent.infer_parameters(..., lr_pA=1.0)` to $< 10^{-5}$.
- **Zero-ambiguity & pushforward identities:** Tasks A and B satisfy $H[P(o\mid\eta)] \equiv 0$ across every state and modality; Task C1 ($T=1$) satisfies $G_1^{\mathrm{push}} = G_2$ (open- and closed-loop coincide) to $< 10^{-5}$.
- **Analytical precision thresholds:** Closed-loop $G_1$ (Sophisticated Inference) transitions at $\kappa_B^* = \ln(16)/1.5 \approx 1.848$ (Task B) and $\kappa_{C1}^* = \ln(2)/0.5 \approx 1.386$ (Task C1), while open-loop $G_1$ remains capped at $50\%$ on Task B for all $\kappa \to \infty$.
- **Regimes 1–5 benchmarks:** Quantitative reproduction of Table 2 in Paper 2 across lookahead, finite-budget harvesting, multi-episode Dirichlet learning, mortal hazard stopping, and unknown downstream tasks.

---

## Citation

```bibtex
@article{kaufmann2026aifpic,
  author  = {Kaufmann, Rafael},
  title   = {Active Inference is Optimal Control},
  journal = {SSRN Electronic Journal},
  year    = {2026},
  note    = {Available at \url{https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418}}
}

@article{kaufmann2026epistemic,
  author  = {Kaufmann, Rafael},
  title   = {When Does Optimal Control Look Like Information Gain? {A} Bridge Between Active Inference and Decision Theory},
  journal = {SSRN Electronic Journal},
  year    = {2026},
  note    = {Available at \url{https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7693121}}
}
```

## License

MIT License — see [LICENSE](LICENSE).
