"""
Generate Paper 1, Figure 5 (`pomdp_simulations.pdf` / `.png`) strictly from
live execution of `verify_controller_equivalence.py` (zero hardcoded numbers).

Panels:
  Row 1 (baseline precision kappa = 1.0 across all 6 controllers):
    (A)  Canonical T-Maze with Cue (zero ambiguity)
    (B)  T-Maze + 16-State Stochastic Distractor / Noisy TV (zero ambiguity)
    (C1) Known Dark Pantry (operationally irrelevant noise H = ln 2)
    (C2) Uncertain Dark Room + Light Switch (operationally consequential noise H: ln 2 -> 0)
  Row 2 (preference-precision sweep C -> kappa * C):
    (D)  Task B (Noisy TV): Closed-Loop KL DP vs. Sophisticated Inference vs. Vanilla pymdp G1
    (E)  Task C1 (Known Dark Pantry): Closed-Loop KL DP vs. Pushforward G1 / G2 / Sophisticated Inf.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from aif_optimal_control._plotting import configure_headless_matplotlib, resolve_output_dir

configure_headless_matplotlib()

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

from aif_optimal_control.paper1.verify_controller_equivalence import run_all_benchmarks  # noqa: E402

# Consistent publication palette
C_DP = "#1b7837"     # Forest green: Closed-Loop KL (DP)
C_TREE = "#02818a"   # Teal: Canonical Min-EFE (Tree)
C_OL = "#c51b7d"     # Magenta: Open-Loop KL (OLFC)
C_G1 = "#e66101"     # Deep orange: Vanilla pymdp (G1)
C_G2 = "#7b3294"     # Purple: State EFE (G2, OL)
C_SI = "#0571b0"     # Deep blue: Sophisticated Inference (G_SI)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 8.0,
    "axes.labelsize": 8.4,
    "axes.titlesize": 8.8,
    "legend.fontsize": 6.9,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 7.5,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.7,
})


def load_or_run_results(results_json: Path, force_run: bool = False) -> dict[str, Any]:
    if not force_run and results_json.exists():
        return json.loads(results_json.read_text())
    res = run_all_benchmarks()
    results_json.write_text(json.dumps(res, indent=2))
    return res


def plot_task_bars(ax, task_dict: dict, title: str, subtitle: str, show_ylabel: bool = False):
    keys = [
        "Closed-Loop KL (DP)",
        "Canonical Min-EFE (Tree)",
        "Open-Loop KL (OLFC)",
        "Vanilla pymdp (G1)",
        "State EFE (G2, OL)",
        "Sophisticated Inf. (G_SI)",
    ]
    short_labels = [
        "Closed KL\n(DP)",
        "Canon. EFE\n(Tree)",
        "Open-Loop\nKL",
        "Vanilla\n" r"$\mathtt{pymdp}$ ($G_1$)",
        "State EFE\n" r"($G_2$, OL)",
        "Sophist.\n" r"Inf. ($G_{\mathrm{SI}}$)",
    ]
    colors = [C_DP, C_TREE, C_OL, C_G1, C_G2, C_SI]

    vals = [task_dict["controllers"][k]["success"] * 100.0 for k in keys]
    x = np.arange(len(keys))

    bars = ax.bar(
        x, vals, color=colors, width=0.62,
        edgecolor="#222222", linewidth=0.65, zorder=3
    )

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=6.2, rotation=38, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", linestyle="--", alpha=0.45, linewidth=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if show_ylabel:
        ax.set_ylabel("Task Success (%)", fontsize=8.3, fontweight="bold")
    else:
        ax.set_yticklabels([])

    ax.set_title(f"{title}\n{subtitle}", fontsize=8.2, fontweight="bold", pad=6)

    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 3.0,
            f"{v:.0f}%",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            color="#222222",
        )


def plot_precision_sweep_B(ax, sweep_dense: list[dict], kappa_star_B: float):
    kappas = np.array([r["kappa"] for r in sweep_dense])
    mask = kappas <= 4.0
    ks = kappas[mask]

    dp_y = np.array([r["B_dp_succ"] * 100.0 for r in sweep_dense])[mask]
    si_y = np.array([r["B_si_succ"] * 100.0 for r in sweep_dense])[mask]
    g1_y = np.array([r["B_pymdp_succ"] * 100.0 for r in sweep_dense])[mask]

    ax.step(ks, dp_y, where="post", color=C_DP, lw=2.3, label="Closed-Loop KL (DP) / Canonical Tree", zorder=4)
    ax.step(ks, si_y, where="post", color=C_SI, lw=2.0, ls="-.", label=r"Sophisticated Inference ($G_{\mathrm{SI}}$)", zorder=5)
    ax.step(ks, g1_y, where="post", color=C_G1, lw=1.9, ls="--", label=r"Vanilla open-loop $\mathtt{pymdp}$ ($G_1$)", zorder=3)

    ax.axvline(kappa_star_B, color="#444444", ls=":", lw=1.2, zorder=2)
    ax.annotate(
        rf"$\kappa_B^* = \frac{{\ln 16}}{{1.5}} \approx {kappa_star_B:.2f}$" "\n" r"($G_{\mathrm{SI}} \to$ Closed-Loop DP)",
        xy=(kappa_star_B, 78),
        xytext=(kappa_star_B + 0.30, 74),
        fontsize=6.9,
        color="#222222",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8),
        bbox=dict(boxstyle="round,pad=0.25", fc="#f7f7f7", ec="#cccccc", lw=0.6),
    )

    ax.annotate(
        r"Open-loop $G_1$: TV $\to$ guess" "\n" r"(50% ceiling for all $\kappa \to \infty$)",
        xy=(2.35, 50),
        xytext=(0.28, 60),
        fontsize=6.7,
        color=C_G1,
        arrowprops=dict(arrowstyle="->", color=C_G1, lw=0.85, connectionstyle="arc3,rad=0.12"),
        bbox=dict(boxstyle="round,pad=0.24", fc="#fff8f2", ec="#f0c8a8", lw=0.6),
    )

    ax.set_xlim(0.2, 4.0)
    ax.set_ylim(-6, 114)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel(r"Preference Precision Scaling $\kappa$  ($C \mapsto \kappa C$)", fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Task Success (%)", fontsize=8.3, fontweight="bold")
    ax.set_title(r"(D) Task B (Noisy TV): Precision Limit $\kappa \to \infty$", fontsize=8.6, fontweight="bold", pad=6)
    ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", framealpha=0.95, edgecolor="#cccccc")


def plot_precision_sweep_C1(ax, sweep_dense: list[dict], kappa_star_C1: float):
    kappas = np.array([r["kappa"] for r in sweep_dense])
    mask = kappas <= 4.0
    ks = kappas[mask]

    dp_y = np.array([r["C1_dp_succ"] * 100.0 for r in sweep_dense])[mask]
    si_y = np.array([r["C1_si_succ"] * 100.0 for r in sweep_dense])[mask]

    ax.step(ks, dp_y, where="post", color=C_DP, lw=2.3, label="Closed-Loop KL (DP) / Canonical Tree", zorder=4)
    ax.step(ks, si_y, where="post", color=C_G2, lw=2.0, ls="--", label=r"Extant EFE ($G_1^{\mathrm{push}} = G_2 = G_{\mathrm{SI}}$)", zorder=5)

    ax.axvline(kappa_star_C1, color="#444444", ls=":", lw=1.2, zorder=2)
    ax.annotate(
        rf"$\kappa_{{C1}}^* = \frac{{\ln 2}}{{0.5}} \approx {kappa_star_C1:.2f}$" "\n" r"($\kappa V$ overcomes $H = \ln 2$)",
        xy=(kappa_star_C1, 52),
        xytext=(kappa_star_C1 + 0.38, 45),
        fontsize=6.9,
        color="#222222",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8),
        bbox=dict(boxstyle="round,pad=0.25", fc="#f7f7f7", ec="#cccccc", lw=0.6),
    )

    ax.set_xlim(0.2, 4.0)
    ax.set_ylim(-6, 114)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel(r"Preference Precision Scaling $\kappa$  ($C \mapsto \kappa C$)", fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Food Acquired (%)", fontsize=8.3, fontweight="bold")
    ax.set_title(r"(E) Task C1 (Dark Pantry): Precision Limit $\kappa \to \infty$", fontsize=8.6, fontweight="bold", pad=6)
    ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", framealpha=0.92, edgecolor="#cccccc")


def main(
    output_dir: Path | str | None = None,
    results: dict[str, Any] | None = None,
    force_run: bool = True,
) -> tuple[Path, Path]:
    out_dir = resolve_output_dir(output_dir)
    results_json = out_dir / "pomdp_benchmark_results.json"
    out_pdf = out_dir / "pomdp_simulations.pdf"
    out_png = out_dir / "pomdp_simulations.png"

    if results is None:
        results = load_or_run_results(results_json, force_run=force_run)

    fig = plt.figure(figsize=(11.8, 6.3), dpi=300)
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.05, 1.0], hspace=0.56)
    top_gs = outer[0].subgridspec(1, 4, wspace=0.18)
    bot_gs = outer[1].subgridspec(1, 2, wspace=0.24)

    ax_A = fig.add_subplot(top_gs[0, 0])
    ax_B = fig.add_subplot(top_gs[0, 1])
    ax_C1 = fig.add_subplot(top_gs[0, 2])
    ax_C2 = fig.add_subplot(top_gs[0, 3])

    plot_task_bars(ax_A, results["task_A"], "(A) Canonical T-Maze", r"(zero ambiguity, $H=0$)", show_ylabel=True)
    plot_task_bars(ax_B, results["task_B"], "(B) T-Maze + Noisy TV", r"(zero ambiguity, $H(Z)=\ln 16$)")
    plot_task_bars(ax_C1, results["task_C1"], "(C1) Known Dark Pantry", r"(irrelevant noise, $H=\ln 2$)")
    plot_task_bars(ax_C2, results["task_C2"], "(C2) Dark Room + Switch", r"(consequential, $H:\ln 2 \to 0$)")

    ax_D = fig.add_subplot(bot_gs[0, 0])
    ax_E = fig.add_subplot(bot_gs[0, 1])

    plot_precision_sweep_B(ax_D, results["kappa_sweep_dense"], results["thresholds"]["kappa_star_B_si"])
    plot_precision_sweep_C1(ax_E, results["kappa_sweep_dense"], results["thresholds"]["kappa_star_C1_si"])

    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out_pdf} and {out_png} directly from live verified benchmarks.")
    return out_pdf, out_png


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Paper 1, Figure 5 (POMDP benchmarks).")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    main(args.output_dir)
