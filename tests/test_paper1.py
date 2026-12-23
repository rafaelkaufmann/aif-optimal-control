"""Verification tests for Paper 1: 'Active Inference is Optimal Control'."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from aif_optimal_control.paper1 import pomdp_simulations, verify_controller_equivalence


@pytest.fixture(scope="module")
def paper1_results() -> dict:
    return verify_controller_equivalence.run_all_benchmarks()


def test_dp_equals_policy_tree_machine_precision(paper1_results: dict) -> None:
    for task_key in ("task_A", "task_B", "task_C1", "task_C2"):
        assert paper1_results[task_key]["dp_tree_max_err"] < 1e-12


def test_pushforward_g1_equals_g2_on_dark_pantry(paper1_results: dict) -> None:
    assert paper1_results["task_C1"]["g1_g2_gap"] < 1e-5


def test_table2_baseline_benchmark_outcomes(paper1_results: dict) -> None:
    # Task (A): Canonical T-Maze (zero ambiguity)
    cA = paper1_results["task_A"]["controllers"]
    assert cA["Closed-Loop KL (DP)"]["success"] == pytest.approx(1.0)
    assert cA["Closed-Loop KL (DP)"]["net_return"] == pytest.approx(1.30)
    assert cA["Canonical Min-EFE (Tree)"]["success"] == pytest.approx(1.0)
    assert cA["Open-Loop KL (OLFC)"]["success"] == pytest.approx(0.5)
    assert cA["Open-Loop KL (OLFC)"]["net_return"] == pytest.approx(-0.10)
    assert cA["Vanilla pymdp (G1)"]["success"] == pytest.approx(1.0)
    assert cA["State EFE (G2, OL)"]["success"] == pytest.approx(0.5)
    assert cA["Sophisticated Inf. (G_SI)"]["success"] == pytest.approx(1.0)

    # Task (B): T-Maze + 16-State Noisy TV (zero ambiguity)
    cB = paper1_results["task_B"]["controllers"]
    assert cB["Closed-Loop KL (DP)"]["success"] == pytest.approx(1.0)
    assert cB["Closed-Loop KL (DP)"]["net_return"] == pytest.approx(1.30)
    assert cB["Canonical Min-EFE (Tree)"]["success"] == pytest.approx(1.0)
    assert cB["Open-Loop KL (OLFC)"]["success"] == pytest.approx(0.5)
    assert cB["Vanilla pymdp (G1)"]["success"] == pytest.approx(0.0)
    assert cB["Vanilla pymdp (G1)"]["net_return"] == pytest.approx(-1.60)
    assert cB["State EFE (G2, OL)"]["success"] == pytest.approx(0.5)
    assert cB["Sophisticated Inf. (G_SI)"]["success"] == pytest.approx(0.0)
    assert cB["Sophisticated Inf. (G_SI)"]["net_return"] == pytest.approx(-1.60)

    # Task (C1): Known Dark Pantry (operationally irrelevant noise H = ln 2)
    cC1 = paper1_results["task_C1"]["controllers"]
    assert cC1["Closed-Loop KL (DP)"]["success"] == pytest.approx(1.0)
    assert cC1["Closed-Loop KL (DP)"]["net_return"] == pytest.approx(0.40)
    assert cC1["Canonical Min-EFE (Tree)"]["success"] == pytest.approx(1.0)
    assert cC1["Open-Loop KL (OLFC)"]["success"] == pytest.approx(1.0)
    assert cC1["Vanilla pymdp (G1)"]["success"] == pytest.approx(0.0)
    assert cC1["State EFE (G2, OL)"]["success"] == pytest.approx(0.0)
    assert cC1["Sophisticated Inf. (G_SI)"]["success"] == pytest.approx(0.0)

    # Task (C2): Uncertain Dark Room + Light Switch (consequential noise H: ln 2 -> 0)
    cC2 = paper1_results["task_C2"]["controllers"]
    assert cC2["Closed-Loop KL (DP)"]["success"] == pytest.approx(1.0)
    assert cC2["Closed-Loop KL (DP)"]["a0_name"] == "Light Switch"
    assert cC2["Closed-Loop KL (DP)"]["net_return"] == pytest.approx(1.30)
    assert cC2["Canonical Min-EFE (Tree)"]["success"] == pytest.approx(1.0)
    assert cC2["Open-Loop KL (OLFC)"]["success"] == pytest.approx(0.5)
    assert cC2["Vanilla pymdp (G1)"]["success"] == pytest.approx(1.0)
    assert cC2["State EFE (G2, OL)"]["success"] == pytest.approx(1.0)
    assert cC2["Sophisticated Inf. (G_SI)"]["success"] == pytest.approx(1.0)


def test_table3_kappa_precision_sweep(paper1_results: dict) -> None:
    thresholds = paper1_results["thresholds"]
    assert thresholds["kappa_star_B_si"] == pytest.approx(math.log(16.0) / 1.5)
    assert thresholds["kappa_star_C1_si"] == pytest.approx(math.log(2.0) / 0.5)

    by_k = {row["kappa"]: row for row in paper1_results["kappa_sweep_table"]}
    for row in by_k.values():
        assert row["B_dp_succ"] == pytest.approx(1.0)
        assert row["C1_dp_succ"] == pytest.approx(1.0)

    assert by_k[1.0]["B_pymdp_succ"] == pytest.approx(0.0)
    assert by_k[1.5]["B_pymdp_succ"] == pytest.approx(0.5)
    assert by_k[10.0]["B_pymdp_succ"] == pytest.approx(0.5)

    assert by_k[1.75]["B_si_succ"] == pytest.approx(0.5)
    assert by_k[2.0]["B_si_succ"] == pytest.approx(1.0)
    assert by_k[1.25]["C1_si_succ"] == pytest.approx(0.0)
    assert by_k[1.5]["C1_si_succ"] == pytest.approx(1.0)


def test_paper1_figure_generates_cleanly(tmp_path: Path, paper1_results: dict) -> None:
    for path in pomdp_simulations.main(tmp_path, results=paper1_results):
        assert path.exists() and path.stat().st_size > 1_000
