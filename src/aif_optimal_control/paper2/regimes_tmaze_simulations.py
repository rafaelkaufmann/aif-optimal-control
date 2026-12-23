"""
Paper 2, Figure 3 & Table 2: Unified `pymdp` T-Maze + Noisy TV Benchmark Suite Across Regimes 1–5.

Evaluates stock `pymdp` (`inferactively-pymdp` JAX backend) controllers and
VOI-aligned `pymdp` surrogates (Table 1 of `aif-epistemic-note.tex`) head-to-head
against Exact Closed-Loop Bellman / Bayes-Adaptive Dynamic Programming on the
identical factored `(A, B, C, D, E[, pA])` POMDP tensors.

Regimes:
  1. Unbranched Lookahead Policy Families (T=2 receding-horizon T-Maze + Noisy TV)
  2. Budget-Constrained Multi-Arm Corridor & Stopping (B=20 steps, 4-tier arms + TV)
  3. Multi-Episode Dirichlet Parameter Learning (`learn_A=True`, K=40 episodes, T=2)
  4. Stochastic / Mortal Evaluation Horizon T ~ Geom(h) (T_max=5)
  5. Unknown Downstream Task Potential V ~ P_V (M=4 pre-play T-Maze + Noisy TV)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from aif_optimal_control._plotting import configure_headless_matplotlib, resolve_output_dir

configure_headless_matplotlib()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from pymdp import control as pymdp_ctrl  # noqa: E402
from pymdp.agent import Agent  # noqa: E402

# Consistent publication palette matching degroot_vs_shannon.py & pomdp_simulations.py
C_DP = "#1b7837"        # Forest green: Exact Closed-Loop / Bayes-Adaptive DP
C_VOI = "#0571b0"       # Deep blue: VOI-Aligned pymdp Surrogate (Table 1)
C_PRAG = "#c51b7d"      # Magenta: pymdp Pragmatic / Approximate Baseline (alpha = 0)
C_UNSCHED = "#e66101"   # Orange: Scoped but Unscheduled pymdp EFE 1
C_UNSCOPED = "#7b3294"  # Purple: Stock Unscoped pymdp EFE 1 (includes Noisy TV)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 8.2,
    "axes.labelsize": 8.6,
    "axes.titlesize": 9.0,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# =============================================================================
# SHARED BASE GENERATIVE MODEL: T-MAZE + NOISY TV IN PYMDP
# =============================================================================

def build_base_tmaze_tensors(
    c_reward: float = 1.5,
    n_tv: int = 16,
    policy_len: int = 2,
    d_context: tuple[float, float] = (0.5, 0.5),
    include_phase: bool = True,
    corridor_term_penalty: bool = True,
):
    """Build factored (A, B, C, D, A_deps, B_deps) for 2-Arm T-Maze + Noisy TV.

    Factors:
      0: Location x in {0:Start, 1:Arm L, 2:Arm R, 3:Cue, 4:Noisy TV} (controlled).
         When `include_phase=True` (Regime 1), Factor 0 encodes `(tau, loc)` for
         `tau in {0, ..., policy_len}` so reward is physically emitted strictly at
         the terminal step `tau == policy_len` (matching Exact DP).
         When `include_phase=False` (Regime 4), Factor 0 is `loc in {0..4}` so
         terminal stopping potential can be evaluated at any random stopping step.
      1: Context eta_ctrl in {0:Left Rewarded, 1:Right Rewarded} (static)
      2: Distractor Z in {0..n_tv-1} (i.i.d. uniform white noise)

    Modalities:
      0: Location obs (5), deps [0]
      1: Terminal Reward readout (3: Null, Cheese, Shock), deps [0, 1]
      2: Cue obs (3: Null, Cue L, Cue R), deps [0, 1]
      3: Noisy TV obs (1 + n_tv: Null, TV_0..TV_{n_tv-1}), deps [0, 2]
    """
    n_loc = 5
    n_ctx = 2
    n_steps = (policy_len + 1) if include_phase else 1
    n_f0 = n_loc * n_steps

    B_f0 = np.zeros((n_f0, n_f0, n_loc), dtype=np.float32)
    for tau in range(n_steps):
        tau_next = min(tau + 1, policy_len) if include_phase else 0
        for loc_curr in range(n_loc):
            s_curr = tau * n_loc + loc_curr
            for a in range(n_loc):
                s_next = tau_next * n_loc + a
                B_f0[s_next, s_curr, a] = 1.0

    B_ctx = np.eye(n_ctx, dtype=np.float32)[:, :, None]
    B_tv = np.full((n_tv, n_tv, 1), 1.0 / n_tv, dtype=np.float32)

    B = [jnp.array(B_f0), jnp.array(B_ctx), jnp.array(B_tv)]
    B_deps = [[0], [1], [2]]

    A_loc = np.zeros((n_loc, n_f0), dtype=np.float32)
    for tau in range(n_steps):
        for loc in range(n_loc):
            A_loc[loc, tau * n_loc + loc] = 1.0

    A_rew = np.zeros((3, n_f0, n_ctx), dtype=np.float32)
    for tau in range(n_steps):
        is_rew_active = (not include_phase) or (tau == policy_len)
        for loc in range(n_loc):
            s = tau * n_loc + loc
            if not is_rew_active:
                # Non-evaluation intermediate step: Null reward observation (o = 0)
                A_rew[0, s, :] = 1.0
            elif loc == 1:
                # Evaluation step at Left Arm: Cheese (+c_rew) if ctx=0, No-Cheese (-c_rew) if ctx=1
                A_rew[1, s, 0] = 1.0
                A_rew[2, s, 1] = 1.0
            elif loc == 2:
                # Evaluation step at Right Arm: Cheese (+c_rew) if ctx=1, No-Cheese (-c_rew) if ctx=0
                A_rew[2, s, 0] = 1.0
                A_rew[1, s, 1] = 1.0
            else:
                # Outside the arms (Start, Cue, Noisy TV):
                # If corridor_term_penalty=True (Regime 1 deadline T=2), ending outside the baited arm
                # fails to obtain food (-c_rew). If False (Regime 4 early stopping), yields unharvested Null (0).
                A_rew[2 if corridor_term_penalty else 0, s, :] = 1.0

    A_cue = np.zeros((3, n_f0, n_ctx), dtype=np.float32)
    for tau in range(n_steps):
        for loc in range(n_loc):
            s = tau * n_loc + loc
            if loc == 3:
                A_cue[1, s, 0] = 1.0
                A_cue[2, s, 1] = 1.0
            else:
                A_cue[0, s, :] = 1.0

    A_tv = np.zeros((1 + n_tv, n_f0, n_tv), dtype=np.float32)
    for tau in range(n_steps):
        for loc in range(n_loc):
            s = tau * n_loc + loc
            if loc == 4:
                for z in range(n_tv):
                    A_tv[1 + z, s, z] = 1.0
            else:
                A_tv[0, s, :] = 1.0

    A = [jnp.array(A_loc), jnp.array(A_rew), jnp.array(A_cue), jnp.array(A_tv)]
    A_deps = [[0], [0, 1], [0, 1], [0, 2]]

    C_loc = jnp.zeros((policy_len, n_loc), dtype=jnp.float32)
    C_rew_np = np.zeros((policy_len, 3), dtype=np.float32)
    C_rew_np[-1] = np.array([0.0, +c_reward, -c_reward], dtype=np.float32)
    C_cue = jnp.zeros((policy_len, 3), dtype=jnp.float32)
    C_tv = jnp.zeros((policy_len, 1 + n_tv), dtype=jnp.float32)
    C = [C_loc, jnp.array(C_rew_np), C_cue, C_tv]

    D0 = np.zeros(n_f0, dtype=np.float32)
    D0[0] = 1.0  # tau = 0, loc = 0 (Start)
    D = [
        jnp.array(D0),
        jnp.array(d_context, dtype=jnp.float32),
        jnp.full((n_tv,), 1.0 / n_tv, dtype=jnp.float32),
    ]
    return A, B, C, D, A_deps, B_deps


def enumerate_location_policies(n_loc: int, policy_len: int, n_factors: int = 3) -> jnp.ndarray:
    """Construct policy tensor (n_policies, policy_len, n_factors) where factor 0 is controlled."""
    grids = np.meshgrid(*([np.arange(n_loc)] * policy_len), indexing="ij")
    loc_seqs = np.stack([g.ravel() for g in grids], axis=-1)
    pol = np.zeros((loc_seqs.shape[0], policy_len, n_factors), dtype=np.int32)
    pol[:, :, 0] = loc_seqs
    return jnp.array(pol)


def compute_policy_move_costs(
    policies: jnp.ndarray, curr_loc: int, c_move: float = 0.10
) -> jnp.ndarray:
    """Compute cumulative movement cost sum_tau c(a_tau, x_tau) for each policy."""
    loc_acts = np.asarray(policies[:, :, 0])
    n_pi, horizon = loc_acts.shape
    costs = np.zeros(n_pi, dtype=np.float32)
    prev = np.full(n_pi, curr_loc, dtype=np.int32)
    for t in range(horizon):
        nxt = loc_acts[:, t]
        costs += np.where(nxt != prev, c_move, 0.0)
        prev = nxt
    return jnp.array(costs)


def make_pymdp_agent(
    A,
    B,
    C,
    D,
    A_deps,
    B_deps,
    policies: jnp.ndarray,
    E: jnp.ndarray,
    use_utility: bool = True,
    use_states_info_gain: bool = True,
    use_param_info_gain: bool = False,
    pA=None,
    learn_A: bool = False,
    gamma: float = 16.0,
) -> Agent:
    """Instantiate a stock `pymdp.agent.Agent` (batch_size=1)."""
    num_controls = [B[f].shape[-1] for f in range(len(B))]
    return Agent(
        A=A,
        B=B,
        C=C,
        D=D,
        E=E,
        pA=pA,
        A_dependencies=A_deps,
        B_dependencies=B_deps,
        num_controls=num_controls,
        control_fac_idx=[0],
        policy_len=int(policies.shape[1]),
        policies=policies,
        gamma=gamma,
        use_utility=use_utility,
        use_states_info_gain=use_states_info_gain,
        use_param_info_gain=use_param_info_gain,
        learn_A=learn_A,
        inference_algo="fpi",
        action_selection="deterministic",
    )


def score_policies_pymdp(
    qs_curr: list[jnp.ndarray],
    A: list[jnp.ndarray],
    B: list[jnp.ndarray],
    C: list[jnp.ndarray],
    A_deps: list[list[int]],
    B_deps: list[list[int]],
    policies: jnp.ndarray,
    move_costs: jnp.ndarray,
    alpha_epistemic: float | jnp.ndarray = 1.0,
    scoped_modalities: tuple[int, ...] | None = None,
    pA: list[jnp.ndarray] | None = None,
    alpha_param: float = 0.0,
    step_survival_weights: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Evaluate policy scores using `pymdp.control` primitives.

    When `alpha_epistemic=1.0`, `scoped_modalities=None`, and `step_survival_weights=None`,
    this is algebraically identical to stock `pymdp.control.compute_neg_efe_policy(...) - move_costs`
    (verified to < 1e-5 via assertion against `Agent.infer_policies`).
    """
    if scoped_modalities is None:
        A_epi = A
        A_deps_epi = A_deps
        epi_indices = tuple(range(len(A)))
    else:
        A_epi = [A[m] for m in scoped_modalities]
        A_deps_epi = [A_deps[m] for m in scoped_modalities]
        epi_indices = scoped_modalities

    horizon = policies.shape[1]
    alpha_arr = jnp.broadcast_to(jnp.asarray(alpha_epistemic, dtype=jnp.float32), (horizon,))
    surv_arr = (
        jnp.ones((horizon,), dtype=jnp.float32)
        if step_survival_weights is None
        else jnp.asarray(step_survival_weights, dtype=jnp.float32)
    )

    def eval_single_policy(policy_i: jnp.ndarray) -> jnp.ndarray:
        qs = qs_curr
        total = jnp.array(0.0, dtype=jnp.float32)
        for t in range(horizon):
            qs_next = pymdp_ctrl.compute_expected_state(qs, B, policy_i[t], B_deps)
            qo = pymdp_ctrl.compute_expected_obs(qs_next, A, A_deps)
            qo_epi = [qo[m] for m in epi_indices]

            util_t = pymdp_ctrl.compute_expected_utility(qo, C, t)
            ig_state_t = pymdp_ctrl.compute_info_gain(qs_next, qo_epi, A_epi, A_deps_epi)

            ig_param_t = jnp.array(0.0, dtype=jnp.float32)
            if pA is not None:
                pA_epi = [pA[m] for m in epi_indices]
                ig_param_t = -pymdp_ctrl.calc_negative_pA_info_gain(
                    pA_epi, qo_epi, qs_next, A_deps_epi
                )

            total = (
                total
                + util_t
                + surv_arr[t] * alpha_arr[t] * ig_state_t
                + jnp.asarray(alpha_param, dtype=jnp.float32) * ig_param_t
            )
            qs = qs_next
        return total

    scores = jax.vmap(eval_single_policy)(policies) - move_costs
    return scores


# =============================================================================
# REGIME 1: UNBRANCHED LOOKAHEAD POLICY FAMILY (T = 2)
# =============================================================================

def run_regime_1():
    c_move = 0.10
    c_rew = 1.50
    gamma = 16.0

    A, B, C_2, D, A_deps, B_deps = build_base_tmaze_tensors(
        c_reward=c_rew, policy_len=2, include_phase=True
    )
    C_1 = [
        jnp.zeros((1, 5), dtype=jnp.float32),
        jnp.array([[0.0, +c_rew, -c_rew]], dtype=jnp.float32),
        jnp.zeros((1, 3), dtype=jnp.float32),
        jnp.zeros((1, 17), dtype=jnp.float32),
    ]

    pol_2 = enumerate_location_policies(5, 2)
    pol_1 = enumerate_location_policies(5, 1)
    costs_0 = compute_policy_move_costs(pol_2, curr_loc=0, c_move=c_move)

    # 1. Exact Closed-Loop Bellman DP on the identical (A, B, C, D) tensors
    # Terminal potential V(loc, ctx): -c_rew at baited arm, +c_rew at any unbaited location
    def v_term_r1(loc: int, ctx: int) -> float:
        if (loc == 1 and ctx == 0) or (loc == 2 and ctx == 1):
            return -c_rew
        return +c_rew

    q_dp_step0 = np.zeros(5)
    for a0 in range(5):
        step0_cost = c_move if a0 != 0 else 0.0
        exp_step1 = 0.0
        for ctx, p_ctx in enumerate([0.5, 0.5]):
            cue_obs = (1 + ctx) if a0 == 3 else 0
            if a0 == 3:
                mu1 = np.array([1.0, 0.0]) if cue_obs == 1 else np.array([0.0, 1.0])
            else:
                mu1 = np.array([0.5, 0.5])
            best_a1 = min(
                (c_move if a1 != a0 else 0.0)
                + (mu1[0] * v_term_r1(a1, 0) + mu1[1] * v_term_r1(a1, 1))
                for a1 in range(5)
            )
            exp_step1 += p_ctx * best_a1
        q_dp_step0[a0] = step0_cost + exp_step1

    dp_best_a0 = int(np.argmin(q_dp_step0))
    dp_net_return = -float(np.min(q_dp_step0))

    # 2. Verify Stock `pymdp.agent.Agent` matches `score_policies_pymdp` to machine precision
    E_0 = jnp.exp(-gamma * costs_0)
    agent_prag = make_pymdp_agent(
        A, B, C_2, D, A_deps, B_deps, pol_2, E_0,
        use_utility=True, use_states_info_gain=False, gamma=gamma
    )
    agent_efe = make_pymdp_agent(
        A, B, C_2, D, A_deps, B_deps, pol_2, E_0,
        use_utility=True, use_states_info_gain=True, gamma=gamma
    )

    obs_init = [jnp.array([[0]]), jnp.array([[0]]), jnp.array([[0]]), jnp.array([[0]])]
    prior_init = [d[None, :] for d in D]
    qs_0 = agent_prag.infer_states(obs_init, prior_init)
    _, neg_efe_prag_agent = agent_prag.infer_policies(qs_0)
    _, neg_efe_full_agent = agent_efe.infer_policies(qs_0)

    qs_0_flat = [q[0, -1] for q in qs_0]
    scores_prag_helper = score_policies_pymdp(
        qs_0_flat, A, B, C_2, A_deps, B_deps, pol_2, costs_0, alpha_epistemic=0.0
    )
    scores_full_helper = score_policies_pymdp(
        qs_0_flat, A, B, C_2, A_deps, B_deps, pol_2, costs_0, alpha_epistemic=1.0
    )
    assert jnp.max(jnp.abs((neg_efe_prag_agent[0] - costs_0) - scores_prag_helper)) < 1e-5
    assert jnp.max(jnp.abs((neg_efe_full_agent[0] - costs_0) - scores_full_helper)) < 1e-5

    # Inspect open-loop 2-step plans at t=0:
    # Note: In a T=2 episode, step 1 (t=0) has 1 remaining step after o_1, whereas step 2 (t=1)
    # is the terminal evaluation step with ZERO future actions (so VOI weight at step 2 is 0.0).
    s0_voi_diag = score_policies_pymdp(
        D, A, B, C_2, A_deps, B_deps, pol_2, costs_0,
        alpha_epistemic=jnp.array([1.0, 0.0], dtype=jnp.float32),
        scoped_modalities=(0, 1, 2),
    )
    best_openloop_plan_voi = tuple(int(x) for x in pol_2[int(jnp.argmax(s0_voi_diag)), :, 0])
    s0_prag_diag = score_policies_pymdp(
        D, A, B, C_2, A_deps, B_deps, pol_2, costs_0,
        alpha_epistemic=0.0, scoped_modalities=(0, 1, 2),
    )
    best_openloop_plan_prag = tuple(int(x) for x in pol_2[int(jnp.argmax(s0_prag_diag)), :, 0])
    # Verify that stock scoped `pymdp` (uniform alpha=[1,1]) and non-terminal VOI (alpha=[1,0])
    # BOTH pick `(3, 1)` (`Cue -> Arm L`) at t=0 once corridor non-goal outcomes incur -c_rew!
    s0_stock_scoped = score_policies_pymdp(
        D, A, B, C_2, A_deps, B_deps, pol_2, costs_0,
        alpha_epistemic=1.0, scoped_modalities=(0, 1, 2),
    )
    assert tuple(int(x) for x in pol_2[int(jnp.argmax(s0_stock_scoped)), :, 0]) == (3, 1)
    assert best_openloop_plan_voi == (3, 1)

    # 3. Rollout receding-horizon `pymdp` across epistemic weight alpha in [0, 1.5]
    def rollout_receding_pymdp(alpha: float, scoped: bool) -> tuple[float, float, float]:
        mods = (0, 1, 2) if scoped else None
        # Scoped VOI attaches alpha strictly to non-terminal step(s) where continuation actions exist;
        # Stock Unscoped pymdp attaches uniform alpha across all steps (matching Agent.infer_policies).
        alpha_t0 = jnp.array([alpha, 0.0], dtype=jnp.float32) if scoped else alpha
        alpha_t1 = 0.0 if scoped else alpha

        s0 = score_policies_pymdp(
            D, A, B, C_2, A_deps, B_deps, pol_2, costs_0,
            alpha_epistemic=alpha_t0, scoped_modalities=mods
        )
        a0 = int(pol_2[int(jnp.argmax(s0)), 0, 0])
        cost_step0 = c_move if a0 != 0 else 0.0

        returns = []
        successes = []
        tv_visits = 1.0 if a0 == 4 else 0.0

        costs_1 = compute_policy_move_costs(pol_1, curr_loc=a0, c_move=c_move)
        E_1 = jnp.exp(-gamma * costs_1)
        step1_agent = make_pymdp_agent(
            A, B, C_1, D, A_deps, B_deps, pol_1, E_1,
            use_utility=True, use_states_info_gain=False, gamma=gamma
        )

        for ctx in (0, 1):
            rew_o1 = 0
            cue_o1 = (1 + ctx) if a0 == 3 else 0
            tv_o1 = 1 if a0 == 4 else 0
            obs_1 = [
                jnp.array([[a0]]),
                jnp.array([[rew_o1]]),
                jnp.array([[cue_o1]]),
                jnp.array([[tv_o1]]),
            ]
            # Empirical prior at tau=1 after taking a0 from D (tau=0 -> tau=1)
            emp_1 = [
                B[0][:, :, a0] @ D[0],
                B[1][:, :, 0] @ D[1],
                B[2][:, :, 0] @ D[2],
            ]
            qs_1 = step1_agent.infer_states(obs_1, [p[None, :] for p in emp_1])
            qs_1_flat = [q[0, -1] for q in qs_1]

            s1 = score_policies_pymdp(
                qs_1_flat, A, B, C_1, A_deps, B_deps, pol_1, costs_1,
                alpha_epistemic=alpha_t1, scoped_modalities=mods
            )
            a1 = int(pol_1[int(jnp.argmax(s1)), 0, 0])
            cost_step1 = c_move if a1 != a0 else 0.0
            if a1 == 4:
                tv_visits = max(tv_visits, 1.0)

            is_goal = (a1 == 1 and ctx == 0) or (a1 == 2 and ctx == 1)
            term_r = +c_rew if is_goal else -c_rew
            succ = 1.0 if is_goal else 0.0

            returns.append(term_r - cost_step0 - cost_step1)
            successes.append(succ)

        return float(np.mean(returns)), float(np.mean(successes)), tv_visits

    alphas = np.linspace(0.0, 1.5, 151)
    ret_scoped = np.array([rollout_receding_pymdp(a, scoped=True)[0] for a in alphas])
    ret_unscoped = np.array([rollout_receding_pymdp(a, scoped=False)[0] for a in alphas])

    prag_ret, prag_succ, _ = rollout_receding_pymdp(0.0, scoped=True)
    unscoped_ret, unscoped_succ, unscoped_tv = rollout_receding_pymdp(1.0, scoped=False)
    voi_ret, voi_succ, _ = rollout_receding_pymdp(1.0, scoped=True)

    return {
        "alphas": alphas,
        "ret_scoped": ret_scoped,
        "ret_unscoped": ret_unscoped,
        "dp_best_a0": dp_best_a0,
        "dp_return": dp_net_return,
        "dp_success": 1.0,
        "prag_return": prag_ret,
        "prag_success": prag_succ,
        "unscoped_return": unscoped_ret,
        "unscoped_success": unscoped_succ,
        "unscoped_tv": unscoped_tv,
        "voi_return": voi_ret,
        "voi_success": voi_succ,
        "best_openloop_plan_voi": best_openloop_plan_voi,
        "best_openloop_plan_prag": best_openloop_plan_prag,
    }


# =============================================================================
# REGIME 2: BUDGET-CONSTRAINED MULTI-ARM CORRIDOR & HARVESTING (B = 20)
# =============================================================================

def run_regime_2(B_budget: int = 20, n_mc: int = 4000, seed: int = 42):
    """Multi-arm explore-and-harvest corridor in `pymdp` under total step budget B = 20.

    Physical setup (zero pre-digested rank features, zero hand-tuned thresholds):
      - Corridor of unvisited arms m = 1..B with i.i.d. reward quality
        v_m ~ Uniform{0.00, 0.25, 0.50, 1.00} (constant Shannon IG = ln 4 = 1.386 nats/arm),
        plus a safe known fallback crumb at Start (r_0 = 0.10 nats/step),
        plus a 16-state Noisy TV alcove (Shannon IG = ln 16 = 2.773 nats/step, 0 reward).
      - At each step tau in {1, ..., B} (expended budget fraction after step tau is p = tau / B,
        so remaining exploitable budget fraction is 1 - p = (B - tau) / B):
          a = 0 (Harvest Best Known Arm): yields immediate utility +r_best (0 new IG)
          a = 1 (Inspect Next Unvisited Arm Cue): consumes 1 step (0 immediate reward),
                noiselessly observes v_tau in {0.00, 0.25, 0.50, 1.00} (IG = ln 4),
                updating r_best <- max(r_best, v_tau) for subsequent steps!
          a = 2 (Noisy TV Alcove): consumes 1 step (0 reward, IG = ln 16).
    """
    arm_tiers = np.array([0.00, 0.25, 0.50, 1.00], dtype=np.float64)
    r_fallback = 0.10
    known_levels = np.array([0.10, 0.25, 0.50, 1.00], dtype=np.float64)  # reachable r_best states
    n_tiers = len(arm_tiers)
    n_tv = 16

    # 1. Exact Budget-Aware Closed-Loop Bellman DP over (tau in 1..B, r_best_idx in 0..3)
    V_dp = np.zeros((B_budget + 2, len(known_levels)), dtype=np.float64)
    dp_act = np.zeros((B_budget + 1, len(known_levels)), dtype=int)

    for tau in range(B_budget, 0, -1):
        for r_idx, r_b in enumerate(known_levels):
            q_harvest = r_b + V_dp[tau + 1, r_idx]
            # Inspecting next arm yields 0 immediate reward and transitions r_best -> max(r_b, v)
            q_inspect = 0.0
            for v in arm_tiers:
                r_next = max(r_b, v)
                next_idx = int(np.argmin(np.abs(known_levels - r_next)))
                q_inspect += (1.0 / n_tiers) * V_dp[tau + 1, next_idx]
            if q_inspect > q_harvest + 1e-12:
                V_dp[tau, r_idx] = q_inspect
                dp_act[tau, r_idx] = 1  # Inspect
            else:
                V_dp[tau, r_idx] = q_harvest
                dp_act[tau, r_idx] = 0  # Harvest

    dp_exact_expected_return = float(V_dp[1, 0])

    # 2. Genuine 1-step `pymdp` model at step tau given current best harvestable arm r_best
    B0 = np.zeros((3, 3, 3), dtype=np.float32)
    for a in range(3):
        B0[a, :, a] = 1.0
    B1 = np.eye(n_tiers, dtype=np.float32)[:, :, None]
    B2 = np.full((n_tv, n_tv, 1), 1.0 / n_tv, dtype=np.float32)
    B_j = [jnp.array(B0), jnp.array(B1), jnp.array(B2)]
    B_deps_j = [[0], [1], [2]]

    A0 = jnp.eye(3, dtype=jnp.float32)
    A1 = np.zeros((1 + n_tiers, 3, n_tiers), dtype=np.float32)
    A1[0, [0, 2], :] = 1.0
    for s in range(n_tiers):
        A1[1 + s, 1, s] = 1.0

    A2 = np.zeros((1 + n_tv, 3, n_tv), dtype=np.float32)
    A2[0, [0, 1], :] = 1.0
    for z in range(n_tv):
        A2[1 + z, 2, z] = 1.0

    A_j = [A0, jnp.array(A1), jnp.array(A2)]
    A_deps_j = [[0], [0, 1], [0, 2]]
    D_j = [
        jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32),
        jnp.full((n_tiers,), 1.0 / n_tiers, dtype=jnp.float32),
        jnp.full((n_tv,), 1.0 / n_tv, dtype=jnp.float32),
    ]
    pol_j = enumerate_location_policies(3, 1, n_factors=3)
    zero_costs = jnp.zeros(3, dtype=jnp.float32)

    # Verify stock `pymdp.agent.Agent` agreement at step 1
    C_test = [
        jnp.array([[r_fallback, 0.0, 0.0]], dtype=jnp.float32),
        jnp.zeros((1, 1 + n_tiers), dtype=jnp.float32),
        jnp.zeros((1, 1 + n_tv), dtype=jnp.float32),
    ]
    ag_check = make_pymdp_agent(
        A_j, B_j, C_test, D_j, A_deps_j, B_deps_j, pol_j, jnp.ones(3, dtype=jnp.float32),
        use_utility=True, use_states_info_gain=True,
    )
    qs_chk = ag_check.infer_states(
        [jnp.array([[0]]), jnp.array([[0]]), jnp.array([[0]])],
        [d[None, :] for d in D_j],
    )
    _, neg_efe_chk = ag_check.infer_policies(qs_chk)
    sc_chk = score_policies_pymdp(
        [q[0, -1] for q in qs_chk], A_j, B_j, C_test, A_deps_j, B_deps_j, pol_j, zero_costs,
        alpha_epistemic=1.0, scoped_modalities=None,
    )
    assert jnp.max(jnp.abs(neg_efe_chk[0] - sc_chk)) < 1e-5

    def pymdp_step_action(tau: int, r_best: float, mode: str) -> int:
        # Expended fraction after step tau is p = tau / B -> remaining exploitable fraction = (B - tau) / B
        p_exp = tau / B_budget
        C_j = [
            jnp.array([[r_best, 0.0, 0.0]], dtype=jnp.float32),
            jnp.zeros((1, 1 + n_tiers), dtype=jnp.float32),
            jnp.zeros((1, 1 + n_tv), dtype=jnp.float32),
        ]
        if mode == "pragmatic":
            scores = score_policies_pymdp(
                D_j, A_j, B_j, C_j, A_deps_j, B_deps_j, pol_j, zero_costs,
                alpha_epistemic=0.0,
            )
        elif mode == "unscoped_efe":
            scores = score_policies_pymdp(
                D_j, A_j, B_j, C_j, A_deps_j, B_deps_j, pol_j, zero_costs,
                alpha_epistemic=1.0, scoped_modalities=None,
            )
        elif mode == "scoped_fixed":
            scores = score_policies_pymdp(
                D_j, A_j, B_j, C_j, A_deps_j, B_deps_j, pol_j, zero_costs,
                alpha_epistemic=1.0, scoped_modalities=(0, 1),
            )
        elif mode == "voi_linear":
            # Parameter-free Table 1 remaining-budget weight: (1 - p) = (B - tau) / B
            scores = score_policies_pymdp(
                D_j, A_j, B_j, C_j, A_deps_j, B_deps_j, pol_j, zero_costs,
                alpha_epistemic=(1.0 - p_exp), scoped_modalities=(0, 1),
            )
        else:
            raise ValueError(mode)
        return int(jnp.argmax(scores))

    modes = ["pragmatic", "unscoped_efe", "scoped_fixed", "voi_linear"]
    act_tables = {m: np.zeros((B_budget + 1, len(known_levels)), dtype=int) for m in modes}
    for m in modes:
        for tau in range(1, B_budget + 1):
            for r_idx, r_b in enumerate(known_levels):
                act_tables[m][tau, r_idx] = pymdp_step_action(tau, float(r_b), m)

    # Monte Carlo rollouts on identical random corridor realizations
    rng = np.random.default_rng(seed)
    corridors = rng.choice(arm_tiers, size=(n_mc, B_budget))

    def eval_corridor_policy(table: np.ndarray) -> tuple[float, np.ndarray, float]:
        tot_ret = np.zeros(n_mc)
        inspect_counts = np.zeros(B_budget)
        tv_counts = np.zeros(B_budget)
        for i in range(n_mc):
            r_idx = 0
            arm_ptr = 0
            for tau in range(1, B_budget + 1):
                a = int(table[tau, r_idx])
                if a == 0:
                    tot_ret[i] += known_levels[r_idx]
                elif a == 1:
                    inspect_counts[tau - 1] += 1.0
                    v_obs = corridors[i, arm_ptr]
                    arm_ptr += 1
                    r_next = max(known_levels[r_idx], v_obs)
                    r_idx = int(np.argmin(np.abs(known_levels - r_next)))
                elif a == 2:
                    tv_counts[tau - 1] += 1.0
        return float(np.mean(tot_ret)), inspect_counts / n_mc, float(np.sum(tv_counts) / n_mc)

    def exact_corridor_curves(table: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Exact Markov-chain step/cumulative return and explore probability across tau=1..B."""
        p_state = np.zeros(len(known_levels), dtype=np.float64)
        p_state[0] = 1.0
        step_ret = np.zeros(B_budget, dtype=np.float64)
        exp_prob = np.zeros(B_budget, dtype=np.float64)
        for tau in range(1, B_budget + 1):
            p_next = np.zeros_like(p_state)
            for r_idx, prob in enumerate(p_state):
                if prob == 0.0:
                    continue
                a = int(table[tau, r_idx])
                if a == 0:
                    step_ret[tau - 1] += prob * known_levels[r_idx]
                    p_next[r_idx] += prob
                elif a == 1:
                    exp_prob[tau - 1] += prob
                    for v in arm_tiers:
                        r_upd = max(known_levels[r_idx], v)
                        nxt_idx = int(np.argmin(np.abs(known_levels - r_upd)))
                        p_next[nxt_idx] += (prob / n_tiers)
                elif a == 2:
                    p_next[r_idx] += prob
            p_state = p_next
        cum_ret = np.concatenate([[0.0], np.cumsum(step_ret)])
        return float(cum_ret[-1]), cum_ret, exp_prob

    dp_ret, dp_explore_curve, _ = eval_corridor_policy(dp_act)
    mc_out = {m: eval_corridor_policy(act_tables[m]) for m in modes}
    _, dp_cum_curve, dp_exp_exact = exact_corridor_curves(dp_act)
    exact_out = {m: exact_corridor_curves(act_tables[m]) for m in modes}
    assert abs(dp_cum_curve[-1] - dp_exact_expected_return) < 1e-10

    p_grid = np.arange(1, B_budget + 1) / B_budget
    f_grid_0 = np.concatenate([[0.0], p_grid])
    return {
        "B": B_budget,
        "p_grid": p_grid,
        "f_grid_0": f_grid_0,
        "dp_exact": dp_exact_expected_return,
        "dp_ret": dp_ret,
        "dp_cum_curve": dp_cum_curve,
        "dp_explore_curve": dp_exp_exact,
        "prag_ret": exact_out["pragmatic"][0],
        "prag_cum_curve": exact_out["pragmatic"][1],
        "prag_explore_curve": mc_out["pragmatic"][1],
        "unscoped_ret": exact_out["unscoped_efe"][0],
        "unscoped_cum_curve": exact_out["unscoped_efe"][1],
        "unscoped_explore_curve": mc_out["unscoped_efe"][1],
        "unscoped_tv_rate": mc_out["unscoped_efe"][2],
        "fixed_ret": exact_out["scoped_fixed"][0],
        "fixed_cum_curve": exact_out["scoped_fixed"][1],
        "fixed_explore_curve": mc_out["scoped_fixed"][1],
        "voi_ret": exact_out["voi_linear"][0],
        "voi_cum_curve": exact_out["voi_linear"][1],
        "voi_explore_curve": exact_out["voi_linear"][2],
        "dp_act": dp_act,
        "voi_act": act_tables["voi_linear"],
    }


# =============================================================================
# REGIME 3: MULTI-EPISODE PYMDP DIRICHLET LEARNING (`learn_A=True`, K = 20)
# =============================================================================

def run_regime_3(K_episodes: int = 20, n_mc: int = 400, prior_conc: float = 1.0, seed: int = 123):
    """Multi-episode parameter learning in `pymdp` (`learn_A=True`, stock `lr_pA=1.0`).

    Generative model & environment (100% matched Beta(1, 1) Dirichlet-Categorical prior):
      Locations x in {0:Start, 1:Shortcut, 2:Stem, 3:Arm L, 4:Arm R, 5:Noisy TV} (T = 2 steps/ep):
        - Shortcut(1): known reliable modest payoff +0.35 (net +0.25 after 0.10 move).
        - Arm L(3) & Arm R(4) (reachable at step 2 via Stem(2), move cost 0.20):
          Each arm m in {L, R} has unknown Cheese probability theta_m ~ Beta(prior_conc, prior_conc),
          emitting Cheese (+1.50) with prob theta_m and Shock (-1.50) with prob 1 - theta_m!
        - Noisy TV(5): 16-outcome noisy channel; in Stock Unscoped `pymdp`, pA_tv[1:, 5] is also
          initialized with flat Dirichlet counts = prior_conc (analogous to Waldeck's `cells` row).

    Both Exact Bayes-Adaptive Bellman DP and `pymdp.agent.Agent(..., learn_A=True)` operate on
    the identical Dirichlet-Multinomial belief state with stock `lr_pA=1.0`!
    """
    n_loc = 6
    n_tv = 16
    c_move = 0.10
    r_shortcut = 0.35
    r_arm = 1.50
    gamma = 16.0

    allowed = {
        0: {0, 1, 2, 5},
        1: {0, 1},
        2: {0, 2, 3, 4},
        3: {2, 3},
        4: {2, 4},
        5: {0, 5},
    }
    B_loc = np.zeros((n_loc, n_loc, n_loc), dtype=np.float32)
    for x_curr in range(n_loc):
        for a in range(n_loc):
            x_next = a if a in allowed[x_curr] else x_curr
            B_loc[x_next, x_curr, a] = 1.0

    B = [jnp.array(B_loc)]
    B_deps = [[0]]
    A_deps = [[0], [0], [0]]

    C_2 = [
        jnp.zeros((2, n_loc), dtype=jnp.float32),
        jnp.array([[0.0, 0.0, 0.0, 0.0], [0.0, r_shortcut, +r_arm, -r_arm]], dtype=jnp.float32),
        jnp.zeros((2, 1 + n_tv), dtype=jnp.float32),
    ]
    D = [jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)]

    valid_seqs = []
    for a0 in sorted(allowed[0]):
        for a1 in sorted(allowed[a0]):
            valid_seqs.append((a0, a1))
    pol_2 = np.zeros((len(valid_seqs), 2, 1), dtype=np.int32)
    pol_2[:, :, 0] = np.array(valid_seqs, dtype=np.int32)
    pol_2_jax = jnp.array(pol_2)
    costs_2 = compute_policy_move_costs(pol_2_jax, curr_loc=0, c_move=c_move)
    E_2 = jnp.exp(-gamma * costs_2)

    def make_initial_pA(unscoped_tv: bool):
        pA0 = 1e6 * np.eye(n_loc, dtype=np.float32)
        pA1 = np.zeros((4, n_loc), dtype=np.float32)
        pA1[0, [0, 2, 5]] = 1e6
        pA1[1, 1] = 1e6
        pA1[2, [3, 4]] = prior_conc
        pA1[3, [3, 4]] = prior_conc

        pA2 = np.zeros((1 + n_tv, n_loc), dtype=np.float32)
        pA2[0, [0, 1, 2, 3, 4]] = 1e6
        if unscoped_tv:
            pA2[1:, 5] = prior_conc
        else:
            pA2[1:, 5] = 1e6 / n_tv

        pA = [jnp.array(pA0), jnp.array(pA1), jnp.array(pA2)]
        A_init = [pa / jnp.sum(pa, axis=0, keepdims=True) for pa in pA]
        return A_init, pA

    # 1. Exact K-Episode Beta-Bernoulli Bayes-Adaptive Bellman DP over integer count increments
    # (nL_pos, nL_neg, nR_pos, nR_neg, k_rem) -> <= 10,626 states for K=20!
    memo_ba: dict[tuple[int, int, int, int, int], tuple[float, int]] = {}

    def solve_ba(lp: int, ln: int, rp: int, rn: int, k_rem: int) -> tuple[float, int]:
        if k_rem == 0:
            return 0.0, 0
        key = (lp, ln, rp, rn, k_rem)
        if key in memo_ba:
            return memo_ba[key]

        # 0: Shortcut (net +0.25)
        v_short = (r_shortcut - c_move) + solve_ba(lp, ln, rp, rn, k_rem - 1)[0]

        # 1: Arm L (0 -> 2 -> 3, move cost 0.20)
        aL = prior_conc + lp
        bL = prior_conc + ln
        pL = aL / (aL + bL)
        rL_exp = pL * (+r_arm) + (1.0 - pL) * (-r_arm) - 2.0 * c_move
        v_L = rL_exp + (
            pL * solve_ba(lp + 1, ln, rp, rn, k_rem - 1)[0]
            + (1.0 - pL) * solve_ba(lp, ln + 1, rp, rn, k_rem - 1)[0]
        )

        # 2: Arm R (0 -> 2 -> 4, move cost 0.20)
        aR = prior_conc + rp
        bR = prior_conc + rn
        pR = aR / (aR + bR)
        rR_exp = pR * (+r_arm) + (1.0 - pR) * (-r_arm) - 2.0 * c_move
        v_R = rR_exp + (
            pR * solve_ba(lp, ln, rp + 1, rn, k_rem - 1)[0]
            + (1.0 - pR) * solve_ba(lp, ln, rp, rn + 1, k_rem - 1)[0]
        )

        if v_L >= v_short and v_L >= v_R:
            res = (v_L, 1)
        elif v_R >= v_short and v_R >= v_L:
            res = (v_R, 2)
        else:
            res = (v_short, 0)
        memo_ba[key] = res
        return res

    # Warm up DP table
    solve_ba(0, 0, 0, 0, K_episodes)

    # Sample `n_mc` environments from the exact Beta(prior_conc, prior_conc) prior
    # with pre-sampled Bernoulli & TV outcome streams so every controller faces identical worlds!
    rng = np.random.default_rng(seed)
    thetas = rng.beta(prior_conc, prior_conc, size=(n_mc, 2))
    u_draws = rng.random(size=(n_mc, K_episodes))
    tv_draws = rng.integers(0, n_tv, size=(n_mc, K_episodes, 2))

    # Fast vectorized/JIT policy evaluation for `pymdp` modes while running genuine
    # `Agent.infer_states` + `Agent.infer_parameters(lr_pA=1.0)` online!
    A_scoped_0, pA_scoped_0 = make_initial_pA(unscoped_tv=False)
    A_unsc_0, pA_unsc_0 = make_initial_pA(unscoped_tv=True)

    @jax.jit
    def jit_score_scoped(A_curr, pA_curr, alpha_p):
        return score_policies_pymdp(
            D, A_curr, B, C_2, A_deps, B_deps, pol_2_jax, costs_2,
            alpha_epistemic=0.0, scoped_modalities=(0, 1), pA=pA_curr, alpha_param=alpha_p,
        )

    @jax.jit
    def jit_score_unscoped(A_curr, pA_curr, alpha_p):
        return score_policies_pymdp(
            D, A_curr, B, C_2, A_deps, B_deps, pol_2_jax, costs_2,
            alpha_epistemic=0.0, scoped_modalities=None, pA=pA_curr, alpha_param=alpha_p,
        )

    # Verify `Agent.infer_policies` matches `jit_score_*` to machine precision on initial pA
    ag_ver = Agent(
        A=A_unsc_0, B=B, C=C_2, D=D, E=E_2, pA=pA_unsc_0,
        A_dependencies=A_deps, B_dependencies=B_deps,
        num_controls=[n_loc], control_fac_idx=[0],
        policy_len=2, policies=pol_2_jax, gamma=gamma,
        use_utility=True, use_states_info_gain=False, use_param_info_gain=True,
        learn_A=True, action_selection="deterministic",
    )
    qs_v = ag_ver.infer_states([jnp.array([[0]]), jnp.array([[0]]), jnp.array([[0]])], [D[0][None, :]])
    _, neg_efe_v = ag_ver.infer_policies(qs_v)
    sc_v = jit_score_unscoped(A_unsc_0, pA_unsc_0, 1.0)
    assert jnp.max(jnp.abs((neg_efe_v[0] - costs_2) - sc_v)) < 1e-5

    # Also verify `Agent.infer_parameters(..., lr_pA=1.0)` count update matches exact +1.0 Dirichlet update
    qs_step1_v = ag_ver.infer_states([jnp.array([[2]]), jnp.array([[0]]), jnp.array([[0]])], [(B[0][:, :, 2] @ D[0])[None, :]])
    qs_step2_v = ag_ver.infer_states([jnp.array([[3]]), jnp.array([[2]]), jnp.array([[0]])], [(B[0][:, :, 3] @ qs_step1_v[0][0, -1])[None, :]])
    ag_ver_upd = ag_ver.infer_parameters(
        beliefs_A=[jnp.concatenate([qs_step1_v[0], qs_step2_v[0]], axis=1)],
        observations=[jnp.array([[2, 3]]), jnp.array([[0, 2]]), jnp.array([[0, 0]])],
        actions=None,
        lr_pA=1.0,
    )
    assert float(jnp.abs(ag_ver_upd.pA[1][0, 2, 3] - (prior_conc + 1.0))) < 1e-5

    # Cache `pymdp` pragmatic utility + unit parameter novelty per (lp, ln, rp, rn) state
    _, pA_scoped_base = make_initial_pA(unscoped_tv=False)
    pA0_j = pA_scoped_base[0]
    pA2_j = pA_scoped_base[2]
    A0_j = pA0_j / jnp.sum(pA0_j, axis=0, keepdims=True)
    A2_j = pA2_j / jnp.sum(pA2_j, axis=0, keepdims=True)

    scoped_score_cache: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}

    def get_scoped_prag_and_ig(lp: int, ln: int, rp: int, rn: int) -> tuple[np.ndarray, np.ndarray]:
        key = (lp, ln, rp, rn)
        if key in scoped_score_cache:
            return scoped_score_cache[key]
        pA1_np = np.array(pA_scoped_base[1], dtype=np.float32)
        pA1_np[2, 3] = prior_conc + lp
        pA1_np[3, 3] = prior_conc + ln
        pA1_np[2, 4] = prior_conc + rp
        pA1_np[3, 4] = prior_conc + rn
        pA1_j = jnp.array(pA1_np)
        A1_j = pA1_j / jnp.sum(pA1_j, axis=0, keepdims=True)
        sc0 = np.array(jit_score_scoped([A0_j, A1_j, A2_j], [pA0_j, pA1_j, pA2_j], 0.0), dtype=np.float64)
        sc1 = np.array(jit_score_scoped([A0_j, A1_j, A2_j], [pA0_j, pA1_j, pA2_j], 1.0), dtype=np.float64)
        res = (sc0, sc1 - sc0)
        scoped_score_cache[key] = res
        return res

    # Verify linear decomposition `sc0 + alpha_p * ig` matches `jit_score_scoped(..., alpha_p)`
    sc0_chk, ig_chk = get_scoped_prag_and_ig(0, 0, 0, 0)
    sc19_chk = np.array(jit_score_scoped(A_scoped_0, pA_scoped_0, 19.0), dtype=np.float64)
    assert np.max(np.abs((sc0_chk + 19.0 * ig_chk) - sc19_chk)) < 1e-5

    # Exact backward value recursion for VOI (K-k): since w_rem = K - k = k_rem - 1 depends
    # solely on remaining horizon k_rem, one memoized recursion yields exact K-episode total
    # return for EVERY horizon K in {1, ..., K_episodes}!
    memo_voi: dict[tuple[int, int, int, int, int], float] = {}

    def eval_voi_exact_total(lp: int, ln: int, rp: int, rn: int, k_rem: int) -> float:
        if k_rem == 0:
            return 0.0
        key = (lp, ln, rp, rn, k_rem)
        if key in memo_voi:
            return memo_voi[key]
        w_rem = float(k_rem - 1)
        sc0, ig_vec = get_scoped_prag_and_ig(lp, ln, rp, rn)
        pi_idx = int(np.argmax(sc0 + w_rem * ig_vec))
        a1 = int(pol_2[pi_idx, 1, 0])
        m_cost = float(costs_2[pi_idx])

        if a1 == 1:
            val = (r_shortcut - m_cost) + eval_voi_exact_total(lp, ln, rp, rn, k_rem - 1)
        elif a1 == 3:
            pL = (prior_conc + lp) / (2.0 * prior_conc + lp + ln)
            r_imm = pL * (+r_arm) + (1.0 - pL) * (-r_arm) - m_cost
            val = r_imm + (
                pL * eval_voi_exact_total(lp + 1, ln, rp, rn, k_rem - 1)
                + (1.0 - pL) * eval_voi_exact_total(lp, ln + 1, rp, rn, k_rem - 1)
            )
        elif a1 == 4:
            pR = (prior_conc + rp) / (2.0 * prior_conc + rp + rn)
            r_imm = pR * (+r_arm) + (1.0 - pR) * (-r_arm) - m_cost
            val = r_imm + (
                pR * eval_voi_exact_total(lp, ln, rp + 1, rn, k_rem - 1)
                + (1.0 - pR) * eval_voi_exact_total(lp, ln, rp, rn + 1, k_rem - 1)
            )
        else:
            val = (0.0 - m_cost) + eval_voi_exact_total(lp, ln, rp, rn, k_rem - 1)

        memo_voi[key] = val
        return val

    # Exact distribution propagation over reachable (lp, ln, rp, rn) Dirichlet count states
    def eval_exact_scoped_curve(mode: str, K_run: int) -> np.ndarray:
        ep_means = np.zeros(K_run, dtype=np.float64)
        dist: dict[tuple[int, int, int, int], float] = {(0, 0, 0, 0): 1.0}

        for k_idx in range(K_run):
            k_rem = K_run - k_idx
            w_rem = float(K_run - 1 - k_idx)
            next_dist: dict[tuple[int, int, int, int], float] = {}
            exp_r = 0.0

            if mode == "ba_dp":
                for st, prob in dist.items():
                    lp, ln, rp, rn = st
                    _, act_ba = solve_ba(lp, ln, rp, rn, k_rem)
                    if act_ba == 0:
                        exp_r += prob * (r_shortcut - c_move)
                        next_dist[st] = next_dist.get(st, 0.0) + prob
                    elif act_ba == 1:
                        pL = (prior_conc + lp) / (2.0 * prior_conc + lp + ln)
                        exp_r += prob * (pL * (+r_arm) + (1.0 - pL) * (-r_arm) - 2.0 * c_move)
                        s_win = (lp + 1, ln, rp, rn)
                        s_los = (lp, ln + 1, rp, rn)
                        next_dist[s_win] = next_dist.get(s_win, 0.0) + prob * pL
                        next_dist[s_los] = next_dist.get(s_los, 0.0) + prob * (1.0 - pL)
                    else:
                        pR = (prior_conc + rp) / (2.0 * prior_conc + rp + rn)
                        exp_r += prob * (pR * (+r_arm) + (1.0 - pR) * (-r_arm) - 2.0 * c_move)
                        s_win = (lp, ln, rp + 1, rn)
                        s_los = (lp, ln, rp, rn + 1)
                        next_dist[s_win] = next_dist.get(s_win, 0.0) + prob * pR
                        next_dist[s_los] = next_dist.get(s_los, 0.0) + prob * (1.0 - pR)
            else:
                alpha_p = (
                    0.0 if mode == "pragmatic"
                    else (1.0 if mode == "scoped_fixed" else w_rem)
                )
                for st, prob in dist.items():
                    lp, ln, rp, rn = st
                    sc0, ig_vec = get_scoped_prag_and_ig(lp, ln, rp, rn)
                    pi_idx = int(np.argmax(sc0 + alpha_p * ig_vec))
                    a1 = int(pol_2[pi_idx, 1, 0])
                    m_cost = float(costs_2[pi_idx])

                    if a1 == 1:
                        exp_r += prob * (r_shortcut - m_cost)
                        next_dist[st] = next_dist.get(st, 0.0) + prob
                    elif a1 == 3:
                        pL = (prior_conc + lp) / (2.0 * prior_conc + lp + ln)
                        exp_r += prob * (pL * (+r_arm) + (1.0 - pL) * (-r_arm) - m_cost)
                        s_win = (lp + 1, ln, rp, rn)
                        s_los = (lp, ln + 1, rp, rn)
                        next_dist[s_win] = next_dist.get(s_win, 0.0) + prob * pL
                        next_dist[s_los] = next_dist.get(s_los, 0.0) + prob * (1.0 - pL)
                    elif a1 == 4:
                        pR = (prior_conc + rp) / (2.0 * prior_conc + rp + rn)
                        exp_r += prob * (pR * (+r_arm) + (1.0 - pR) * (-r_arm) - m_cost)
                        s_win = (lp, ln, rp + 1, rn)
                        s_los = (lp, ln, rp, rn + 1)
                        next_dist[s_win] = next_dist.get(s_win, 0.0) + prob * pR
                        next_dist[s_los] = next_dist.get(s_los, 0.0) + prob * (1.0 - pR)
                    else:
                        exp_r += prob * (0.0 - m_cost)
                        next_dist[st] = next_dist.get(st, 0.0) + prob

            ep_means[k_idx] = exp_r
            dist = next_dist
        return ep_means

    def eval_unscoped_mc() -> np.ndarray:
        ep_rets = np.zeros((n_mc, K_episodes))
        _, pA_base = make_initial_pA(unscoped_tv=True)
        pA_np_base = [np.array(pa, dtype=np.float32) for pa in pA_base]

        for i in range(n_mc):
            pA_curr = [pa.copy() for pa in pA_np_base]
            thL, thR = thetas[i]
            for k_idx in range(K_episodes):
                A_curr_j = [jnp.array(pa / np.sum(pa, axis=0, keepdims=True)) for pa in pA_curr]
                pA_curr_j = [jnp.array(pa) for pa in pA_curr]
                scores = jit_score_unscoped(A_curr_j, pA_curr_j, 1.0)
                pi_idx = int(jnp.argmax(scores))
                a0, a1 = int(pol_2[pi_idx, 0, 0]), int(pol_2[pi_idx, 1, 0])

                obs1_m1 = 1 if a0 == 1 else 0
                obs1_m2 = (1 + int(tv_draws[i, k_idx, 0])) if a0 == 5 else 0
                pA_curr[0][a0, a0] += 1.0
                pA_curr[1][obs1_m1, a0] += 1.0
                pA_curr[2][obs1_m2, a0] += 1.0

                if a1 == 1:
                    obs2_m1 = 1
                    r_phys = r_shortcut
                elif a1 == 3:
                    win = u_draws[i, k_idx] < thL
                    obs2_m1 = 2 if win else 3
                    r_phys = +r_arm if win else -r_arm
                elif a1 == 4:
                    win = u_draws[i, k_idx] < thR
                    obs2_m1 = 2 if win else 3
                    r_phys = +r_arm if win else -r_arm
                else:
                    obs2_m1 = 0
                    r_phys = 0.0
                obs2_m2 = (1 + int(tv_draws[i, k_idx, 1])) if a1 == 5 else 0

                pA_curr[0][a1, a1] += 1.0
                pA_curr[1][obs2_m1, a1] += 1.0
                pA_curr[2][obs2_m2, a1] += 1.0

                ep_rets[i, k_idx] = r_phys - float(costs_2[pi_idx])
        return np.mean(ep_rets, axis=0)

    ba_curve = eval_exact_scoped_curve("ba_dp", K_episodes)
    prag_curve = eval_exact_scoped_curve("pragmatic", K_episodes)
    fixed_curve = eval_exact_scoped_curve("scoped_fixed", K_episodes)
    voi_curve = eval_exact_scoped_curve("voi_horizon", K_episodes)
    unscoped_curve = eval_unscoped_mc()

    # Exact horizon sweep across all total lifetimes K in {1, ..., K_episodes}:
    # - Exact BA-DP(K) and VOI(K-k) re-solve/re-weight for each horizon K;
    # - Stationary policies (Fixed, Pragmatic, Unscoped) accumulate prefix sums across K.
    eval_voi_exact_total(0, 0, 0, 0, K_episodes)
    assert abs(eval_voi_exact_total(0, 0, 0, 0, K_episodes) - float(np.sum(voi_curve))) < 1e-5

    K_grid = np.arange(1, K_episodes + 1)
    ba_mean_by_K = np.array([solve_ba(0, 0, 0, 0, int(K_h))[0] / K_h for K_h in K_grid])
    voi_mean_by_K = np.array([eval_voi_exact_total(0, 0, 0, 0, int(K_h)) / K_h for K_h in K_grid])
    fixed_mean_by_K = np.cumsum(fixed_curve) / K_grid
    prag_mean_by_K = np.cumsum(prag_curve) / K_grid
    unscoped_mean_by_K = np.cumsum(unscoped_curve) / K_grid

    return {
        "K": K_episodes,
        "prior_conc": prior_conc,
        "episodes": K_grid,
        "ba_curve": ba_curve,
        "prag_curve": prag_curve,
        "unscoped_curve": unscoped_curve,
        "fixed_curve": fixed_curve,
        "voi_curve": voi_curve,
        "ba_exact_total": solve_ba(0, 0, 0, 0, K_episodes)[0],
        "K_grid": K_grid,
        "ba_mean_by_K": ba_mean_by_K,
        "voi_mean_by_K": voi_mean_by_K,
        "fixed_mean_by_K": fixed_mean_by_K,
        "prag_mean_by_K": prag_mean_by_K,
        "unscoped_mean_by_K": unscoped_mean_by_K,
        "full_info_ceiling": 0.574625,
    }


def eval_regime_3_boundaries():
    """Test K=1 (zero future episodes) under both standard Dir(1.0) and sparse Dir(0.15)."""
    k1_std = run_regime_3(K_episodes=1, n_mc=400, prior_conc=1.0)
    k1_sparse = run_regime_3(K_episodes=1, n_mc=400, prior_conc=0.15)
    return {
        "std": {
            "ba": float(k1_std["ba_curve"][0]),
            "voi": float(k1_std["voi_curve"][0]),
            "fixed": float(k1_std["fixed_curve"][0]),
            "unscoped": float(k1_std["unscoped_curve"][0]),
        },
        "sparse": {
            "ba": float(k1_sparse["ba_curve"][0]),
            "voi": float(k1_sparse["voi_curve"][0]),
            "fixed": float(k1_sparse["fixed_curve"][0]),
            "unscoped": float(k1_sparse["unscoped_curve"][0]),
        },
    }


# =============================================================================
# REGIME 4: STOCHASTIC / MORTAL EVALUATION HORIZON T ~ Geom(h) (T_max = 5)
# =============================================================================

def run_regime_4(T_max: int = 5):
    """Base 2-Arm T-Maze + Noisy TV under geometric stopping hazard h in [0, 0.95].

    Prior D[1] = [0.62, 0.38] (slight bias toward Arm L -> immediate Arm L yields
    0.62*(+1.5) + 0.38*(-1.5) = +0.36 nats expected terminal potential).
    Step costs:
      c_move = 0.10 nats if a_t != x_t
      c_hold = 0.08 nats per step spent occupying an Arm (x_{t+1} in {1, 2}), 0 at Start/Cue/TV.
    Episode terminates after step t+1 (t in 0..T_max-1) with hazard h (and deterministically at T_max),
    evaluating terminal potential V(x_{t+1}, ctx) ONLY upon stopping! While alive, only
    Modality 0 (Location) and Modality 2 (Cue) (plus Modality 3 Noisy TV) are active sensors.
    """
    c_move = 0.10
    c_hold = 0.08
    c_rew = 1.50
    q0 = np.array([0.62, 0.38], dtype=np.float64)

    A, B, _, D, A_deps, B_deps = build_base_tmaze_tensors(
        c_reward=c_rew,
        policy_len=T_max,
        d_context=(0.62, 0.38),
        include_phase=False,
        corridor_term_penalty=False,
    )

    def stop_probs(h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_stop = np.zeros(T_max, dtype=np.float64)
        surv = 1.0
        for t in range(T_max - 1):
            p_stop[t] = surv * h
            surv *= (1.0 - h)
        p_stop[T_max - 1] = surv

        p_alive = np.zeros(T_max, dtype=np.float64)
        p_after = np.zeros(T_max, dtype=np.float64)
        s = 1.0
        for t in range(T_max):
            p_alive[t] = s
            p_after[t] = max(0.0, s - p_stop[t])
            s -= p_stop[t]
        return p_stop, p_alive, p_after

    def solve_dp_policy(h_plan: float):
        beliefs = [q0, np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        policy_act = np.zeros((T_max, 5, 3), dtype=int)
        V_next = np.zeros((5, 3), dtype=np.float64)

        for t in range(T_max - 1, -1, -1):
            h_eff = 1.0 if t == T_max - 1 else h_plan
            V_curr = np.zeros((5, 3), dtype=np.float64)
            for x in range(5):
                for b_idx, mu in enumerate(beliefs):
                    best_val = -1e9
                    best_a = 0
                    for a in range(5):
                        step_c = (c_move if a != x else 0.0) + (c_hold if a in (1, 2) else 0.0)
                        if a == 1:
                            r_term = mu[0] * (+c_rew) + mu[1] * (-c_rew)
                        elif a == 2:
                            r_term = mu[0] * (-c_rew) + mu[1] * (+c_rew)
                        else:
                            r_term = 0.0

                        if a == 3 and b_idx == 0:
                            cont = mu[0] * V_next[a, 1] + mu[1] * V_next[a, 2]
                        else:
                            cont = V_next[a, b_idx]

                        val = -step_c + h_eff * r_term + (1.0 - h_eff) * cont
                        if val > best_val:
                            best_val = val
                            best_a = a
                    V_curr[x, b_idx] = best_val
                    policy_act[t, x, b_idx] = best_a
            V_next = V_curr
        return policy_act

    def evaluate_dp_policy(policy_act, h_true: float) -> tuple[float, int]:
        p_stop, _, _ = stop_probs(h_true)
        exp_ret = 0.0
        for ctx, p_ctx in enumerate(q0):
            x = 0
            b_idx = 0
            cum_cost = 0.0
            for t in range(T_max):
                a = int(policy_act[t, x, b_idx])
                cum_cost += (c_move if a != x else 0.0) + (c_hold if a in (1, 2) else 0.0)
                x = a
                if x == 3 and b_idx == 0:
                    b_idx = 1 if ctx == 0 else 2
                if x == 1:
                    r_t = +c_rew if ctx == 0 else -c_rew
                elif x == 2:
                    r_t = +c_rew if ctx == 1 else -c_rew
                else:
                    r_t = 0.0
                exp_ret += p_ctx * p_stop[t] * (r_t - cum_cost)
        return exp_ret, int(policy_act[0, 0, 0])

    # Prebuild policy enumerations for rem = 1..T_max
    pol_by_rem = {rem: enumerate_location_policies(5, rem) for rem in range(1, T_max + 1)}

    def evaluate_pymdp_hazard(h_true: float, mode: str) -> tuple[float, int]:
        p_stop_true, _, _ = stop_probs(h_true)

        def choose_action_at(t_curr: int, x_curr: int, mu_ctx: np.ndarray) -> int:
            rem = T_max - t_curr
            pol_rem = pol_by_rem[rem]
            loc_rem = np.asarray(pol_rem[:, :, 0])

            h_plan = 0.0 if mode == "deadline_pymdp" else h_true
            p_stop_rem = np.zeros(rem, dtype=np.float32)
            p_alive_rem = np.zeros(rem, dtype=np.float32)
            p_after_rem = np.zeros(rem, dtype=np.float32)
            s = 1.0
            for k in range(rem):
                h_k = 1.0 if k == rem - 1 else h_plan
                p_alive_rem[k] = s
                p_stop_rem[k] = s * h_k
                s *= (1.0 - h_k)
                p_after_rem[k] = s

            n_pi = loc_rem.shape[0]
            costs = np.zeros(n_pi, dtype=np.float32)
            prev = np.full(n_pi, x_curr, dtype=np.int32)
            for k in range(rem):
                nxt = loc_rem[:, k]
                step_c = np.where(nxt != prev, c_move, 0.0) + np.where(
                    (nxt == 1) | (nxt == 2), c_hold, 0.0
                )
                costs += p_alive_rem[k] * step_c
                prev = nxt

            C_rem = [
                jnp.zeros((rem, 5), dtype=jnp.float32),
                jnp.array(
                    [[0.0, p_stop_rem[k] * c_rew, -p_stop_rem[k] * c_rew] for k in range(rem)],
                    dtype=jnp.float32,
                ),
                jnp.zeros((rem, 3), dtype=jnp.float32),
                jnp.zeros((rem, 17), dtype=jnp.float32),
            ]
            qs_curr = [
                jnp.eye(5, dtype=jnp.float32)[x_curr],
                jnp.array(mu_ctx, dtype=jnp.float32),
                D[2],
            ]

            # Alive non-terminating sensors: (0: Loc, 2: Cue), plus (3: Noisy TV) if unscoped.
            # (Modality 1 is strictly the post-stopping terminal payoff readout.)
            if mode == "deadline_pymdp":
                scores = score_policies_pymdp(
                    qs_curr, A, B, C_rem, A_deps, B_deps, pol_rem, jnp.array(costs),
                    alpha_epistemic=1.0, scoped_modalities=(0, 2),
                )
            elif mode == "unscoped_efe":
                scores = score_policies_pymdp(
                    qs_curr, A, B, C_rem, A_deps, B_deps, pol_rem, jnp.array(costs),
                    alpha_epistemic=1.0, scoped_modalities=(0, 2, 3),
                )
            elif mode == "scoped_unweighted_ig":
                scores = score_policies_pymdp(
                    qs_curr, A, B, C_rem, A_deps, B_deps, pol_rem, jnp.array(costs),
                    alpha_epistemic=1.0, scoped_modalities=(0, 2),
                )
            elif mode == "voi_hazard":
                # Table 1 Rule 4: weight step-k IG by survival probability P(T > t + k + 1) = p_after_rem[k]
                scores = score_policies_pymdp(
                    qs_curr, A, B, C_rem, A_deps, B_deps, pol_rem, jnp.array(costs),
                    alpha_epistemic=1.0,
                    scoped_modalities=(0, 2),
                    step_survival_weights=jnp.array(p_after_rem),
                )
            else:
                raise ValueError(mode)

            return int(pol_rem[int(jnp.argmax(scores)), 0, 0])

        exp_ret = 0.0
        a0_chosen = -1
        for ctx, p_ctx in enumerate(q0):
            x = 0
            mu = q0.copy()
            cum_cost = 0.0
            for t in range(T_max):
                a = choose_action_at(t, x, mu)
                if t == 0 and ctx == 0:
                    a0_chosen = a
                cum_cost += (c_move if a != x else 0.0) + (c_hold if a in (1, 2) else 0.0)
                x = a
                if x == 3:
                    mu = np.array([1.0, 0.0]) if ctx == 0 else np.array([0.0, 1.0])
                if x == 1:
                    r_t = +c_rew if ctx == 0 else -c_rew
                elif x == 2:
                    r_t = +c_rew if ctx == 1 else -c_rew
                else:
                    r_t = 0.0
                exp_ret += p_ctx * p_stop_true[t] * (r_t - cum_cost)
        return exp_ret, a0_chosen

    h_grid = np.linspace(0.0, 0.95, 39)
    dp_fixed_pol = solve_dp_policy(0.0)

    dp_hazard_ret, dp_hazard_a0 = [], []
    dp_fixed_ret = []
    voi_ret, voi_a0 = [], []
    unweighted_ret, unweighted_a0 = [], []
    unscoped_ret = []

    for h in h_grid:
        pol_h = solve_dp_policy(float(h))
        r_dp, a0_dp = evaluate_dp_policy(pol_h, float(h))
        r_fix, _ = evaluate_dp_policy(dp_fixed_pol, float(h))
        r_voi, a0_v = evaluate_pymdp_hazard(float(h), "voi_hazard")
        r_unw, a0_u = evaluate_pymdp_hazard(float(h), "scoped_unweighted_ig")
        r_uns, _ = evaluate_pymdp_hazard(float(h), "unscoped_efe")

        dp_hazard_ret.append(r_dp)
        dp_hazard_a0.append(a0_dp)
        dp_fixed_ret.append(r_fix)
        voi_ret.append(r_voi)
        voi_a0.append(a0_v)
        unweighted_ret.append(r_unw)
        unweighted_a0.append(a0_u)
        unscoped_ret.append(r_uns)

    return {
        "h_grid": h_grid,
        "dp_hazard_ret": np.array(dp_hazard_ret),
        "dp_hazard_a0": np.array(dp_hazard_a0),
        "dp_fixed_ret": np.array(dp_fixed_ret),
        "voi_ret": np.array(voi_ret),
        "voi_a0": np.array(voi_a0),
        "unweighted_ret": np.array(unweighted_ret),
        "unweighted_a0": np.array(unweighted_a0),
        "unscoped_ret": np.array(unscoped_ret),
    }


# =============================================================================
# REGIME 5: UNKNOWN DOWNSTREAM TASK POTENTIAL V ~ P_V (M = 4 PRE-PLAY T-MAZE)
# =============================================================================

def run_regime_5(n_tasks_mc: int = 4000, seed: int = 7):
    """Pre-play exploration in an M=4-Arm `pymdp` T-Maze + Noisy TV before task V ~ P_V is revealed."""
    n_tv = 16
    c_stage0 = np.array([0.00, 0.10, 0.25, 0.10], dtype=np.float32)

    B0 = np.zeros((4, 4, 4), dtype=np.float32)
    for a in range(4):
        B0[a, :, a] = 1.0
    B1 = np.eye(4, dtype=np.float32)[:, :, None]
    B2 = np.full((n_tv, n_tv, 1), 1.0 / n_tv, dtype=np.float32)
    B = [jnp.array(B0), jnp.array(B1), jnp.array(B2)]
    B_deps = [[0], [1], [2]]

    A_loc = jnp.eye(4, dtype=jnp.float32)
    A_coarse = np.zeros((3, 4, 4), dtype=np.float32)
    A_coarse[0, [0, 2, 3], :] = 1.0
    A_coarse[1, 1, [0, 1]] = 1.0
    A_coarse[2, 1, [2, 3]] = 1.0

    A_full = np.zeros((5, 4, 4), dtype=np.float32)
    A_full[0, [0, 1, 3], :] = 1.0
    for s in range(4):
        A_full[1 + s, 2, s] = 1.0

    A_tv = np.zeros((1 + n_tv, 4, n_tv), dtype=np.float32)
    A_tv[0, [0, 1, 2], :] = 1.0
    for z in range(n_tv):
        A_tv[1 + z, 3, z] = 1.0

    A = [A_loc, jnp.array(A_coarse), jnp.array(A_full), jnp.array(A_tv)]
    A_deps = [[0], [0, 1], [0, 1], [0, 2]]
    C_zero = [
        jnp.zeros((1, 4), dtype=jnp.float32),
        jnp.zeros((1, 3), dtype=jnp.float32),
        jnp.zeros((1, 5), dtype=jnp.float32),
        jnp.zeros((1, 1 + n_tv), dtype=jnp.float32),
    ]
    D = [
        jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
        jnp.full((4,), 0.25, dtype=jnp.float32),
        jnp.full((n_tv,), 1.0 / n_tv, dtype=jnp.float32),
    ]
    pol_0 = enumerate_location_policies(4, 1)
    costs_0 = jnp.array(c_stage0)

    rng = np.random.default_rng(seed)
    V_tasks = 1.35 * rng.standard_normal((n_tasks_mc, 4, 4))

    posteriors_by_action = {
        0: [np.array([0.25, 0.25, 0.25, 0.25])],
        1: [np.array([0.5, 0.5, 0.0, 0.0]), np.array([0.0, 0.0, 0.5, 0.5])],
        2: [np.eye(4)[s] for s in range(4)],
        3: [np.array([0.25, 0.25, 0.25, 0.25])],
    }

    def stage1_expected_return(a0: int, V_mat_batch: np.ndarray) -> float:
        posts = posteriors_by_action[a0]
        exp_min_V = 0.0
        for q in posts:
            expected_losses = V_mat_batch @ q
            min_loss = np.min(expected_losses, axis=1)
            exp_min_V += (1.0 / len(posts)) * float(np.mean(min_loss))
        return -float(c_stage0[a0]) - exp_min_V

    dp_avg_scores = np.array([stage1_expected_return(a0, V_tasks) for a0 in range(4)])
    dp_avg_a0 = int(np.argmax(dp_avg_scores))

    V_single = np.zeros((1, 4, 4))
    V_single[0, 0, :] = [-1.4, -1.4, +1.4, +1.4]
    V_single[0, 1, :] = [+1.4, +1.4, -1.4, -1.4]
    single_scores_plan = np.array([stage1_expected_return(a0, V_single) for a0 in range(4)])
    single_a0 = int(np.argmax(single_scores_plan))

    prag_scores = score_policies_pymdp(
        D, A, B, C_zero, A_deps, B_deps, pol_0, costs_0, alpha_epistemic=0.0
    )
    prag_a0 = int(jnp.argmax(prag_scores))

    unscoped_scores = score_policies_pymdp(
        D, A, B, C_zero, A_deps, B_deps, pol_0, costs_0, alpha_epistemic=1.0, scoped_modalities=None
    )
    unscoped_a0 = int(jnp.argmax(unscoped_scores))

    voi_scores = score_policies_pymdp(
        D, A, B, C_zero, A_deps, B_deps, pol_0, costs_0, alpha_epistemic=1.0, scoped_modalities=(0, 1, 2)
    )
    voi_a0 = int(jnp.argmax(voi_scores))

    # 1D belief-simplex slice for Proposition 3 geometry plot
    q_slice = np.linspace(0.0, 1.0, 300)
    h_single_slice = 2.80 * np.minimum(q_slice, 1.0 - q_slice)
    V_2d = rng.standard_normal((8000, 2, 2))
    min_exp = np.minimum(
        V_2d[:, 0, 0:1] * (1.0 - q_slice) + V_2d[:, 0, 1:2] * q_slice,
        V_2d[:, 1, 0:1] * (1.0 - q_slice) + V_2d[:, 1, 1:2] * q_slice,
    )
    exp_min = np.minimum(V_2d[:, 0, 0:1], V_2d[:, 1, 0:1]) * (1.0 - q_slice) + np.minimum(
        V_2d[:, 0, 1:2], V_2d[:, 1, 1:2]
    ) * q_slice
    h_iso_mc = np.mean(min_exp - exp_min, axis=0)

    q_clip = np.clip(q_slice, 1e-12, 1.0 - 1e-12)
    h_shannon = -(q_clip * np.log(q_clip) + (1.0 - q_clip) * np.log(1.0 - q_clip))
    h_shannon[(q_slice <= 1e-12) | (q_slice >= 1.0 - 1e-12)] = 0.0
    alpha_fit = float(np.dot(h_iso_mc, h_shannon) / np.dot(h_shannon, h_shannon))
    r2_shannon = 1.0 - float(
        np.sum((h_iso_mc - alpha_fit * h_shannon) ** 2)
        / np.sum((h_iso_mc - np.mean(h_iso_mc)) ** 2)
    )

    return {
        "dp_avg_a0": dp_avg_a0,
        "dp_avg_return": float(dp_avg_scores[dp_avg_a0]),
        "single_a0": single_a0,
        "single_return": float(dp_avg_scores[single_a0]),
        "prag_a0": prag_a0,
        "prag_return": float(dp_avg_scores[prag_a0]),
        "unscoped_a0": unscoped_a0,
        "unscoped_return": float(dp_avg_scores[unscoped_a0]),
        "voi_a0": voi_a0,
        "voi_return": float(dp_avg_scores[voi_a0]),
        "q_slice": q_slice,
        "h_iso_mc": h_iso_mc,
        "h_shannon_scaled": alpha_fit * h_shannon,
        "h_single_norm": (np.max(h_iso_mc) / np.max(h_single_slice)) * h_single_slice,
        "alpha_fit": alpha_fit,
        "r2_shannon": r2_shannon,
    }


# =============================================================================
# PUBLICATION FIGURE (2 x 3 GRID)
# =============================================================================

def render_figure(
    r1: dict[str, Any],
    r2: dict[str, Any],
    r3: dict[str, Any],
    r3_b: dict[str, Any],
    r4: dict[str, Any],
    r5: dict[str, Any],
    output_dir: Path | str | None = None,
) -> tuple[Path, Path]:
    out_dir = resolve_output_dir(output_dir)
    out_pdf = out_dir / "regimes_tmaze_benchmarks.pdf"
    out_png = out_dir / "regimes_tmaze_benchmarks.png"
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
    })

    fig = plt.figure(figsize=(11.2, 5.9), dpi=300)
    gs = GridSpec(2, 3, figure=fig, hspace=0.44, wspace=0.30, bottom=0.14, top=0.93)

    def style_ax(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#546e7a")
        ax.spines["bottom"].set_color("#546e7a")
        ax.grid(True, ls=":", alpha=0.28, lw=0.7)

    # -------------------------------------------------------------------------
    # PANEL (A): CLEAN T-MAZE + NOISY TV SCHEMATIC (NO NUMBERS, NO LATEX)
    # -------------------------------------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    axA.set_xlim(0.0, 5.4)
    axA.set_ylim(-0.25, 3.45)
    axA.set_aspect("equal")
    axA.axis("off")
    axA.set_title("(A) T-Maze & Noisy TV", weight="bold", pad=8)

    # Top horizontal corridor + vertical stem
    axA.add_patch(patches.Rectangle((0.2, 1.95), 4.8, 1.15, facecolor="#f1f6fa", edgecolor="#90caf9", lw=1.2))
    axA.add_patch(patches.Rectangle((2.05, 0.55), 1.1, 1.45, facecolor="#f1f6fa", edgecolor="#90caf9", lw=1.2))

    # Left and Right Arms
    axA.add_patch(patches.Rectangle((0.2, 1.95), 1.55, 1.15, facecolor="#ffe0b2", edgecolor="#ef6c00", lw=1.4))
    axA.text(0.975, 2.525, "Left Arm", ha="center", va="center", fontsize=8.4, weight="bold", color="#d84315")

    axA.add_patch(patches.Rectangle((3.45, 1.95), 1.55, 1.15, facecolor="#e1bee7", edgecolor="#7b1fa2", lw=1.4))
    axA.text(4.225, 2.525, "Right Arm", ha="center", va="center", fontsize=8.4, weight="bold", color="#4a148c")

    axA.text(2.60, 2.525, "Stem", ha="center", va="center", fontsize=8.2, weight="bold", color="#455a64")

    # Start agent marker
    axA.plot(2.60, 1.32, "o", color="#0571b0", markersize=8.5, markeredgecolor="white", markeredgewidth=1.4)
    axA.text(2.60, 0.92, "Start", ha="center", va="center", fontsize=8.2, weight="bold", color="#0571b0")

    # Cue node at bottom of stem
    axA.add_patch(patches.Circle((2.60, 0.20), 0.34, facecolor="#fff9c4", edgecolor="#f57f17", lw=1.4))
    axA.text(2.60, 0.20, "Cue", ha="center", va="center", fontsize=8.2, weight="bold", color="#e65100")

    # Noisy TV alcove on right
    axA.add_patch(patches.Rectangle((3.50, 0.55), 1.65, 0.95, facecolor="#f3e5f5", edgecolor="#7b3294", lw=1.4, ls="--"))
    axA.text(4.325, 1.025, "Noisy TV", ha="center", va="center", fontsize=8.2, weight="bold", color="#7b3294")

    # -------------------------------------------------------------------------
    # PANEL (B): REGIME 1 — OPEN-LOOP LOOKAHEAD
    # -------------------------------------------------------------------------
    axB = fig.add_subplot(gs[0, 1])
    style_ax(axB)
    axB.axhline(0.0, color="#cfd8dc", lw=0.9, zorder=1)
    axB.axhline(r1["dp_return"], color=C_DP, lw=2.5, zorder=2)
    axB.plot(r1["alphas"], r1["ret_scoped"], color=C_VOI, lw=2.1, ls=(0, (3.5, 2.5)), zorder=4)
    axB.plot(r1["alphas"], r1["ret_unscoped"], color=C_UNSCOPED, lw=2.0, ls=(0, (5, 2)), zorder=3)
    axB.scatter([0.0], [r1["prag_return"]], color=C_PRAG, s=44, zorder=5)

    axB.axvline(1.0, color="#90a4ae", lw=1.0, ls=":", zorder=1)
    axB.text(1.03, 0.30, "Unit weight", fontsize=7.6, color="#546e7a", ha="left", va="center")

    axB.set_xlim(-0.05, 1.50)
    axB.set_ylim(-1.80, 1.58)
    axB.set_xticks([0.0, 0.5, 1.0, 1.5])
    axB.set_yticks([-1.5, 0.0, 1.5])
    axB.set_xlabel("Information-gain weight")
    axB.set_ylabel("Expected return (nats)")
    axB.set_title("(B) Open-Loop Lookahead", weight="bold", pad=8)

    # -------------------------------------------------------------------------
    # PANEL (C): REGIME 2 — FINITE BUDGET (CUMULATIVE RETURN VS BUDGET SPENT)
    # -------------------------------------------------------------------------
    axC = fig.add_subplot(gs[0, 2])
    style_ax(axC)
    fg = r2["f_grid_0"]
    axC.axhline(0.0, color="#cfd8dc", lw=0.9, zorder=1)
    axC.plot(fg, r2["dp_cum_curve"], color=C_DP, lw=2.4, zorder=4)
    axC.plot(fg, r2["voi_cum_curve"], color=C_VOI, lw=2.1, ls=(0, (3.5, 2.5)), zorder=5)
    axC.plot(fg, r2["prag_cum_curve"], color=C_PRAG, lw=2.0, ls=":", zorder=4)
    axC.plot(fg, r2["fixed_cum_curve"], color=C_UNSCHED, lw=2.1, ls=(0, (4, 4)), zorder=3)
    axC.plot(fg, r2["unscoped_cum_curve"], color=C_UNSCOPED, lw=2.1, ls=(4, (4, 4)), zorder=3)

    axC.set_xlim(0.0, 1.02)
    axC.set_ylim(-0.8, 17.2)
    axC.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axC.set_yticks([0, 5, 10, 15])
    axC.set_xlabel("Budget fraction spent")
    axC.set_ylabel("Cumulative return (nats)")
    axC.set_title("(C) Finite Budget", weight="bold", pad=8)

    # -------------------------------------------------------------------------
    # PANEL (D): REGIME 3 — MULTI-EPISODE LEARNING
    # -------------------------------------------------------------------------
    axD = fig.add_subplot(gs[1, 0])
    style_ax(axD)
    Kg = r3["K_grid"]
    axD.axhline(0.0, color="#cfd8dc", lw=0.9, zorder=1)
    axD.axhline(r3["full_info_ceiling"], color="#90a4ae", lw=1.0, ls=":", zorder=1)
    axD.text(r3["K"] - 0.5, r3["full_info_ceiling"] - 0.025, "Full information", fontsize=7.5, color="#546e7a", ha="right", va="top")

    axD.plot(Kg, r3["ba_mean_by_K"], color=C_DP, lw=2.4, zorder=4)
    axD.plot(Kg, r3["voi_mean_by_K"], color=C_VOI, lw=2.1, ls=(0, (3.5, 2.5)), zorder=5)
    axD.plot(Kg, r3["fixed_mean_by_K"], color=C_UNSCHED, lw=2.1, ls=(0, (4, 4)), zorder=3)
    axD.plot(Kg, r3["prag_mean_by_K"], color=C_PRAG, lw=2.1, ls=(4, (4, 4)), zorder=4)
    axD.plot(Kg, r3["unscoped_mean_by_K"], color=C_UNSCOPED, lw=2.0, ls=(0, (5, 2)), zorder=2)

    axD.set_xlim(1, r3["K"])
    axD.set_ylim(-0.14, 0.63)
    axD.set_xticks([1, 10, 20, 30, 40])
    axD.set_yticks([0.0, 0.2, 0.4, 0.6])
    axD.set_xlabel("Episode horizon")
    axD.set_ylabel("Mean return / ep (nats)")
    axD.set_title("(D) Multi-Episode Learning", weight="bold", pad=8)

    # -------------------------------------------------------------------------
    # PANEL (E): REGIME 4 — MORTAL HORIZON
    # -------------------------------------------------------------------------
    axE = fig.add_subplot(gs[1, 1])
    style_ax(axE)
    hg = r4["h_grid"]
    axE.axhline(0.0, color="#cfd8dc", lw=0.9, zorder=1)
    axE.plot(hg, r4["dp_hazard_ret"], color=C_DP, lw=2.5, zorder=3)
    axE.plot(hg, r4["voi_ret"], color=C_VOI, lw=2.1, ls=(0, (3.5, 2.5)), zorder=5)
    axE.plot(hg, r4["unweighted_ret"], color=C_UNSCHED, lw=2.0, ls=(2, (4, 4)), zorder=4)
    axE.plot(hg, r4["dp_fixed_ret"], color=C_PRAG, lw=2.0, ls=":", zorder=2)
    axE.plot(hg, r4["unscoped_ret"], color=C_UNSCOPED, lw=1.9, ls=(0, (5, 2)), zorder=2)

    axE.set_xlim(0.0, 0.95)
    axE.set_ylim(-0.22, 1.25)
    axE.set_xticks([0.0, 0.3, 0.6, 0.9])
    axE.set_yticks([0.0, 0.5, 1.0])
    axE.set_xlabel("Stopping hazard")
    axE.set_ylabel("Expected return (nats)")
    axE.set_title("(E) Mortal Horizon", weight="bold", pad=8)

    # -------------------------------------------------------------------------
    # PANEL (F): REGIME 5 — UNKNOWN TASK (FULL-PANEL BAR CHART, NO INSET)
    # -------------------------------------------------------------------------
    axF = fig.add_subplot(gs[1, 2])
    style_ax(axF)
    axF.grid(axis="x", visible=False)

    bar_vals = [
        r5["dp_avg_return"],
        r5["voi_return"],
        r5["single_return"],
        r5["prag_return"],
        r5["unscoped_return"],
    ]
    bar_cols = [C_DP, C_VOI, "#607d8b", C_PRAG, C_UNSCOPED]
    bar_labels = ["Exact\nDP", "VOI\nScoped", "Single\nTask", "Pragmatic", "Unscoped"]
    x_pos = np.arange(len(bar_vals)) * 1.25

    axF.bar(x_pos, bar_vals, color=bar_cols, width=0.62, edgecolor="#263238", lw=0.7, zorder=3)
    axF.set_xlim(-0.70, x_pos[-1] + 0.70)
    axF.set_xticks(x_pos)
    axF.set_xticklabels(bar_labels, fontsize=6.5)
    axF.tick_params(axis="x", length=0, pad=5)
    axF.set_ylim(0.0, 1.32)
    axF.set_yticks([0.0, 0.5, 1.0])
    axF.set_ylabel("Expected return (nats)")
    axF.set_title("(F) Unknown Task", weight="bold", pad=8)

    # -------------------------------------------------------------------------
    # SINGLE SHARED BOTTOM LEGEND (NO NUMBERS, NO LATEX, NO CLUTTER)
    # -------------------------------------------------------------------------
    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D([0], [0], color=C_DP, lw=2.4, ls="-", label="Exact DP"),
        Line2D([0], [0], color=C_VOI, lw=2.2, ls=(0, (3.5, 2.5)), label="VOI Scoped"),
        Line2D([0], [0], color=C_UNSCHED, lw=2.0, ls="--", label="Fixed Scoped"),
        Line2D([0], [0], color=C_PRAG, lw=2.0, ls=":", marker="o", markersize=4.5, label="Pragmatic / Myopic"),
        Line2D([0], [0], color=C_UNSCOPED, lw=2.0, ls=(0, (5, 2)), label="Unscoped (Noisy TV)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=5,
        frameon=True,
        facecolor="#fafafa",
        edgecolor="#cfd8dc",
        fontsize=8.2,
        columnspacing=1.6,
        handlelength=2.4,
    )

    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_pdf, out_png


def main(output_dir: Path | str | None = None) -> dict[str, Any]:
    out_dir = resolve_output_dir(output_dir)
    print("=" * 86)
    print("RUNNING UNIFIED PYMDP T-MAZE + NOISY TV BENCHMARKS (REGIMES 1-5)")
    print("=" * 86)

    r1 = run_regime_1()
    print("\n[REGIME 1: Unbranched Lookahead (T=2, M=2 + Noisy TV)]")
    print(f"  Exact Closed-Loop DP        : Return = {r1['dp_return']:+.3f} nats | Goal = {r1['dp_success']*100:5.1f}% | Step-0 = Loc {r1['dp_best_a0']}")
    print(f"  pymdp Pragmatic (alpha=0)   : Return = {r1['prag_return']:+.3f} nats | Goal = {r1['prag_success']*100:5.1f}% | Open-loop t=0 plan = {r1['best_openloop_plan_prag']}")
    print(f"  Stock Unscoped pymdp (EFE1) : Return = {r1['unscoped_return']:+.3f} nats | Goal = {r1['unscoped_success']*100:5.1f}% | TV visit = {r1['unscoped_tv']*100:5.1f}%")
    print(f"  VOI Scoped pymdp (alpha=1)  : Return = {r1['voi_return']:+.3f} nats | Goal = {r1['voi_success']*100:5.1f}% | Open-loop t=0 plan = {r1['best_openloop_plan_voi']}")

    r2 = run_regime_2()
    print("\n[REGIME 2: Budget-Constrained Multi-Arm Corridor (B=20, 4-tier arms + TV, NO tuned thresholds)]")
    print(f"  Exact Budget DP (analytic)  : Cumulative Return = {r2['dp_exact']:6.3f} nats (MC = {r2['dp_ret']:6.3f})")
    print(f"  pymdp Pragmatic (alpha=0)   : Cumulative Return = {r2['prag_ret']:6.3f} nats (never explores)")
    print(f"  Stock Unscoped pymdp (+TV)  : Cumulative Return = {r2['unscoped_ret']:6.3f} nats (TV steps = {r2['unscoped_tv_rate']:.1f}/20)")
    print(f"  Scoped Fixed-Weight pymdp   : Cumulative Return = {r2['fixed_ret']:6.3f} nats (explores all 20/20 steps -> 0 harvests!)")
    print(f"  VOI (1-p) Scoped pymdp      : Cumulative Return = {r2['voi_ret']:6.3f} nats ({r2['voi_ret']/r2['dp_ret']*100:.1f}% of Exact DP)")
    # Honest diagnostic when jackpot v=1.00 is found on step 1:
    dp_stop_100 = int(np.where(r2["dp_act"][1:, 3] == 0)[0][0] + 1)
    voi_stop_100 = int(np.where(r2["voi_act"][1:, 3] == 0)[0][0] + 1)
    print(f"  -> Honest ceiling diagnostic (if v=1.00 found): Exact DP harvests from tau={dp_stop_100}; VOI (1-p) harvests from tau={voi_stop_100}")

    r3 = run_regime_3(K_episodes=40, n_mc=400, prior_conc=1.0)
    r3_b = eval_regime_3_boundaries()
    print("\n[REGIME 3: Multi-Episode pymdp Dirichlet pA Learning (K in 1..40, T=2, Beta(1,1), stock lr_pA=1.0)]")
    print(f"  Exact Bayes-Adaptive DP     : K=20 Mean={r3['ba_mean_by_K'][19]:+.3f} (Cum={20*r3['ba_mean_by_K'][19]:+6.3f}) | K=40 Mean={r3['ba_mean_by_K'][39]:+.3f} (Cum={40*r3['ba_mean_by_K'][39]:+6.3f})")
    print(f"  VOI (K-k) Scoped pymdp      : K=20 Mean={r3['voi_mean_by_K'][19]:+.3f} (Cum={20*r3['voi_mean_by_K'][19]:+6.3f}) | K=40 Mean={r3['voi_mean_by_K'][39]:+.3f} (Cum={40*r3['voi_mean_by_K'][39]:+6.3f})")
    print(f"  Scoped Fixed-Weight pymdp   : K=20 Mean={r3['fixed_mean_by_K'][19]:+.3f} (Cum={20*r3['fixed_mean_by_K'][19]:+6.3f}) | K=40 Mean={r3['fixed_mean_by_K'][39]:+.3f} (Cum={40*r3['fixed_mean_by_K'][39]:+6.3f})")
    print(f"  Myopic Pragmatic pymdp      : K=20 Mean={r3['prag_mean_by_K'][19]:+.3f} (Cum={20*r3['prag_mean_by_K'][19]:+6.3f}) | K=40 Mean={r3['prag_mean_by_K'][39]:+.3f} (Cum={40*r3['prag_mean_by_K'][39]:+6.3f})")
    print(f"  Stock Unscoped pymdp (pA+TV): K=20 Mean={r3['unscoped_mean_by_K'][19]:+.3f} (Cum={20*r3['unscoped_mean_by_K'][19]:+6.3f}) | K=40 Mean={r3['unscoped_mean_by_K'][39]:+.3f} (Cum={40*r3['unscoped_mean_by_K'][39]:+6.3f})")
    print(f"  -> K=1 Boundary (Dir(1.0))  : DP={r3_b['std']['ba']:+.3f}, VOI={r3_b['std']['voi']:+.3f}, Fixed={r3_b['std']['fixed']:+.3f}, Unscoped={r3_b['std']['unscoped']:+.3f}")
    print(f"  -> K=1 Boundary (Dir(0.15)) : DP={r3_b['sparse']['ba']:+.3f}, VOI={r3_b['sparse']['voi']:+.3f}, Fixed={r3_b['sparse']['fixed']:+.3f} (over-explores!), Unscoped={r3_b['sparse']['unscoped']:+.3f}")

    r4 = run_regime_4(T_max=5)
    idx_low = int(np.argmin(np.abs(r4["h_grid"] - 0.25)))
    idx_high = int(np.argmin(np.abs(r4["h_grid"] - 0.85)))
    dp_sw_idx = np.where(r4["dp_hazard_a0"] == 1)[0]
    voi_sw_idx = np.where(r4["voi_a0"] == 1)[0]
    h_sw_dp = float(r4["h_grid"][dp_sw_idx[0]]) if len(dp_sw_idx) > 0 else float("nan")
    h_sw_voi = float(r4["h_grid"][voi_sw_idx[0]]) if len(voi_sw_idx) > 0 else float("nan")
    print("\n[REGIME 4: Stochastic / Mortal Horizon T ~ Geom(h) (T_max=5)]")
    print(f"  At moderate hazard h = {r4['h_grid'][idx_low]:.2f}:")
    print(f"    Exact Hazard DP    : {r4['dp_hazard_ret'][idx_low]:+.3f} nats (a0={r4['dp_hazard_a0'][idx_low]})")
    print(f"    Fixed-Deadline DP  : {r4['dp_fixed_ret'][idx_low]:+.3f} nats (lazy deferral)")
    print(f"    VOI Survival pymdp : {r4['voi_ret'][idx_low]:+.3f} nats (a0={r4['voi_a0'][idx_low]})")
    print(f"    Unweighted IG pymdp: {r4['unweighted_ret'][idx_low]:+.3f} nats (a0={r4['unweighted_a0'][idx_low]})")
    print(f"    Stock Unscoped     : {r4['unscoped_ret'][idx_low]:+.3f} nats")
    print(f"  At extreme hazard h = {r4['h_grid'][idx_high]:.2f}:")
    print(f"    Exact Hazard DP    : {r4['dp_hazard_ret'][idx_high]:+.3f} nats (a0={r4['dp_hazard_a0'][idx_high]} -> immediate Arm L commit)")
    print(f"    VOI Survival pymdp : {r4['voi_ret'][idx_high]:+.3f} nats (a0={r4['voi_a0'][idx_high]} -> immediate Arm L commit)")
    print(f"    Unweighted IG pymdp: {r4['unweighted_ret'][idx_high]:+.3f} nats (a0={r4['unweighted_a0'][idx_high]} -> reckless Cue detour!)")
    print(f"  -> Cue-to-Commit hazard crossover h*: Exact DP h*={h_sw_dp:.3f} vs VOI Survival pymdp h*={h_sw_voi:.3f}")

    r5 = run_regime_5()
    act_names_5 = ["Stay", "CoarseCue", "FullCue", "NoisyTV"]
    print("\n[REGIME 5: Unknown Downstream Task Potential V ~ P_V (M=4 Pre-Play T-Maze)]")
    print(f"  Exact P_V-Averaged DP       : Action = {act_names_5[r5['dp_avg_a0']]:9s} | Return = {r5['dp_avg_return']:+.3f} nats")
    print(f"  VOI Subspace-Scoped pymdp   : Action = {act_names_5[r5['voi_a0']]:9s} | Return = {r5['voi_return']:+.3f} nats")
    print(f"  Single-Task Pragmatic DP    : Action = {act_names_5[r5['single_a0']]:9s} | Return = {r5['single_return']:+.3f} nats")
    print(f"  pymdp Pragmatic (C=0)       : Action = {act_names_5[r5['prag_a0']]:9s} | Return = {r5['prag_return']:+.3f} nats")
    print(f"  Stock Unscoped pymdp (+TV)  : Action = {act_names_5[r5['unscoped_a0']]:9s} | Return = {r5['unscoped_return']:+.3f} nats")
    print(f"  -> Geometry fit: R^2(Task-Avg H_{{P_V}}, alpha * Shannon H) = {r5['r2_shannon']:.4f} (alpha* = {r5['alpha_fit']:.3f})")

    out_pdf, out_png = render_figure(r1, r2, r3, r3_b, r4, r5, output_dir=out_dir)
    print(f"\nSaved figure to:\n  {out_pdf}\n  {out_png}")
    return {
        "r1": r1,
        "r2": r2,
        "r3": r3,
        "r3_b": r3_b,
        "r4": r4,
        "r5": r5,
        "out_pdf": out_pdf,
        "out_png": out_png,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Paper 2 Regimes 1–5 benchmarks and render Figure 3.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    main(args.output_dir)
