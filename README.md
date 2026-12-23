# Active Inference is Optimal Control — POMDP Benchmark Suite

Self-contained, reproducible `pymdp` POMDP benchmark code for two companion papers by Rafael Kaufmann (2026):

1. **Paper 1:** *Active Inference is Optimal Control* ([SSRN 7504418](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418))
2. **Paper 2:** *When Does Optimal Control Look Like Information Gain? A Bridge Between Active Inference and Decision Theory* ([SSRN 7693121](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7693121))

Every experiment executes live against the stock [`inferactively-pymdp`](https://github.com/infer-actively/pymdp) JAX backend and exact closed-loop / Bayes-adaptive dynamic programming on shared factored `(A, B, C, D[, pA])` POMDP tensors, with automated assertions verifying controller identities and stock `pymdp.agent.Agent` parity.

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

Run the automated verification suite (asserting DP vs. Policy Tree agreement, stock `pymdp.agent.Agent` parity, and every published table entry):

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

Head-to-head comparison of six controllers—Closed-Loop KL Control (Belief DP), Canonical Min-EFE (Policy Tree), Open-Loop KL Control (OLFC), Vanilla stock `pymdp` ($G_1$), Open-Loop State EFE ($G_2$), and Sophisticated Inference ($G_{\mathrm{SI}}$)—across four diagnostic tasks (A: Canonical T-Maze, B: T-Maze + 16-State Noisy TV, C1: Known Dark Pantry with irrelevant noise $H = \ln 2$, C2: Uncertain Dark Room with Light Switch where noise is operationally consequential), together with the preference-precision sweep $C \mapsto \kappa C$.

![Paper 1, Figure 5: Diagnostic POMDP benchmarks and kappa-precision sweep](figures/pomdp_simulations.png)

### Paper 2, Figure 3 — Unified T-Maze & Noisy TV Benchmarks Across Regimes 1–5

Comparison of Exact Closed-Loop / Bayes-Adaptive Bellman DP against stock `pymdp` controllers (Pragmatic, Unscoped EFE 1, Fixed Scoped, and parameter-free VOI-aligned Scoped surrogates) across all five truncated-horizon regimes: (B) open-loop lookahead ($T=2$), (C) finite actuation budget ($B=20$), (D) multi-episode Dirichlet parameter learning (`learn_A=True`, $K \in \{1,\dots,40\}$), (E) mortal geometric stopping horizon ($T \sim \mathrm{Geom}(h)$), and (F) unknown downstream task potential ($V \sim \mathcal{P}_V$).

![Paper 2, Figure 3: Unified T-Maze and Noisy TV benchmarks across Regimes 1-5](figures/regimes_tmaze_benchmarks.png)

---

## Built-in Verification Invariants

Running `uv run pytest -v` (or executing the benchmark modules directly) asserts:

- **Exact closed-loop equivalence:** Belief-space Bellman DP agrees with direct minimization over closed-loop policy trees $\Pi_{\mathrm{tree}}$ to $< 10^{-12}$ across Tasks A, B, C1, and C2.
- **Authentic `pymdp` parity:** Batched JAX `pymdp.control` evaluators agree with stock `pymdp.agent.Agent.infer_states`, `Agent.infer_policies`, and `Agent.infer_parameters(..., lr_pA=1.0)` to $< 10^{-5}$.
- **Zero-ambiguity & pushforward identities:** Tasks A and B satisfy $H[P(o\mid\eta)] \equiv 0$ identically across every state and modality; Task C1 satisfies exact equality $G_1^{\mathrm{push}} = G_2 = G_{\mathrm{SI}}$ ($< 10^{-5}$).
- **Analytical precision thresholds:** Sophisticated Inference transitions at $\kappa_B^* = \ln(16)/1.5 \approx 1.848$ (Task B) and $\kappa_{C1}^* = \ln(2)/0.5 \approx 1.386$ (Task C1), while open-loop $G_1$ remains capped at $50\%$ on Task B for all $\kappa \to \infty$.
- **Regimes 1–5 tables:** Quantitative reproduction of Table 2 in Paper 2 across lookahead, finite-budget harvesting, multi-episode Dirichlet learning, mortal hazard stopping, and unknown downstream tasks.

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
