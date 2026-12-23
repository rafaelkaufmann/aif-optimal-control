"""Verification tests for Paper 2: 'When Does Optimal Control Look Like Information Gain?'."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aif_optimal_control.paper2 import regimes_tmaze_simulations


@pytest.fixture(scope="module")
def regime_outputs() -> dict:
    return {
        "r1": regimes_tmaze_simulations.run_regime_1(),
        "r2": regimes_tmaze_simulations.run_regime_2(),
        "r3": regimes_tmaze_simulations.run_regime_3(K_episodes=40, n_mc=400, prior_conc=1.0),
        "r3_b": regimes_tmaze_simulations.eval_regime_3_boundaries(),
        "r4": regimes_tmaze_simulations.run_regime_4(T_max=5),
        "r5": regimes_tmaze_simulations.run_regime_5(),
    }


def test_regime_1_open_loop_lookahead(regime_outputs: dict) -> None:
    r1 = regime_outputs["r1"]
    assert r1["dp_return"] == pytest.approx(1.30, abs=1e-6)
    assert r1["prag_return"] == pytest.approx(-0.10, abs=1e-6)
    assert r1["unscoped_return"] == pytest.approx(-1.60, abs=1e-6)
    assert r1["voi_return"] == pytest.approx(1.30, abs=1e-6)
    assert r1["unscoped_tv"] == pytest.approx(1.0)


def test_regime_2_finite_budget(regime_outputs: dict) -> None:
    r2 = regime_outputs["r2"]
    assert r2["dp_exact"] == pytest.approx(16.02, abs=0.02)
    assert r2["prag_ret"] == pytest.approx(2.00, abs=1e-6)
    assert r2["unscoped_ret"] == pytest.approx(0.00, abs=1e-6)
    assert r2["fixed_ret"] == pytest.approx(0.00, abs=1e-6)
    assert r2["voi_ret"] == pytest.approx(14.05, abs=0.02)


def test_regime_3_multi_episode_dirichlet_learning(regime_outputs: dict) -> None:
    r3 = regime_outputs["r3"]
    r3_b = regime_outputs["r3_b"]

    assert r3_b["sparse"]["ba"] == pytest.approx(0.25, abs=1e-6)
    assert r3_b["sparse"]["voi"] == pytest.approx(0.25, abs=1e-6)
    assert r3_b["sparse"]["fixed"] == pytest.approx(-0.20, abs=1e-6)
    assert r3_b["sparse"]["unscoped"] == pytest.approx(-0.10, abs=1e-6)

    assert r3["ba_mean_by_K"][39] == pytest.approx(0.46, abs=0.01)
    assert r3["prag_mean_by_K"][39] == pytest.approx(0.25, abs=1e-6)
    assert r3["fixed_mean_by_K"][39] == pytest.approx(0.25, abs=1e-6)
    assert r3["voi_mean_by_K"][39] == pytest.approx(0.32, abs=0.01)
    assert r3["unscoped_mean_by_K"][39] < 0.20


def test_regime_4_mortal_horizon(regime_outputs: dict) -> None:
    r4 = regime_outputs["r4"]
    idx_low = int(np.argmin(np.abs(r4["h_grid"] - 0.25)))
    idx_high = int(np.argmin(np.abs(r4["h_grid"] - 0.85)))

    assert r4["dp_hazard_ret"][idx_low] == pytest.approx(0.79, abs=0.01)
    assert r4["dp_fixed_ret"][idx_low] == pytest.approx(0.38, abs=0.01)
    assert r4["unscoped_ret"][idx_low] == pytest.approx(-0.10, abs=1e-6)
    assert r4["voi_ret"][idx_low] == pytest.approx(0.79, abs=0.01)

    assert r4["dp_hazard_ret"][idx_high] == pytest.approx(0.17, abs=0.01)
    assert r4["dp_fixed_ret"][idx_high] == pytest.approx(0.00, abs=0.01)
    assert r4["unscoped_ret"][idx_high] == pytest.approx(-0.10, abs=1e-6)
    assert r4["unweighted_ret"][idx_high] == pytest.approx(0.10, abs=0.01)
    assert r4["voi_ret"][idx_high] == pytest.approx(0.17, abs=0.01)


def test_regime_5_unknown_task(regime_outputs: dict) -> None:
    r5 = regime_outputs["r5"]
    assert r5["dp_avg_return"] == pytest.approx(1.14, abs=0.02)
    assert r5["voi_return"] == pytest.approx(r5["dp_avg_return"], abs=1e-9)
    assert r5["prag_return"] == pytest.approx(0.71, abs=0.02)
    assert r5["unscoped_return"] == pytest.approx(0.61, abs=0.02)
    assert r5["r2_shannon"] > 0.94


def test_paper2_figure_generates_cleanly(tmp_path: Path, regime_outputs: dict) -> None:
    out_pdf, out_png = regimes_tmaze_simulations.render_figure(
        regime_outputs["r1"],
        regime_outputs["r2"],
        regime_outputs["r3"],
        regime_outputs["r3_b"],
        regime_outputs["r4"],
        regime_outputs["r5"],
        output_dir=tmp_path,
    )
    assert out_pdf.exists() and out_pdf.stat().st_size > 1_000
    assert out_png.exists() and out_png.stat().st_size > 1_000
