"""Command-line driver to reproduce all POMDP benchmarks and figures for both papers."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from aif_optimal_control._plotting import resolve_output_dir


def run_paper1(output_dir: Path) -> list[Path]:
    """Reproduce Paper 1 POMDP benchmarks (Tables 2–3, JSON) and Figure 5."""
    from aif_optimal_control.paper1 import pomdp_simulations, verify_controller_equivalence

    results = verify_controller_equivalence.main(output_dir)
    created: list[Path] = [output_dir / "pomdp_benchmark_results.json"]
    created.extend(pomdp_simulations.main(output_dir, results=results))
    return created


def run_paper2(output_dir: Path) -> list[Path]:
    """Reproduce Paper 2 five-regime POMDP benchmarks (Table 2) and Figure 3."""
    from aif_optimal_control.paper2 import regimes_tmaze_simulations

    reg_out = regimes_tmaze_simulations.main(output_dir)
    return [reg_out["out_pdf"], reg_out["out_png"]]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce all pymdp POMDP benchmarks and figures for "
            "'Active Inference is Optimal Control' (Paper 1) and "
            "'When Does Optimal Control Look Like Information Gain?' (Paper 2)."
        )
    )
    parser.add_argument(
        "--paper",
        choices=["1", "2", "all"],
        default="all",
        help="Select which paper's POMDP benchmarks to reproduce (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for generated PDF/PNG figures and JSON results (default: ./outputs).",
    )
    args = parser.parse_args(argv)
    out_dir = resolve_output_dir(args.output_dir)

    t0 = time.perf_counter()
    created: list[Path] = []
    if args.paper in ("1", "all"):
        print("\n=== Reproducing Paper 1: Diagnostic POMDP Benchmarks (Tables 2–3, Figure 5) ===")
        created.extend(run_paper1(out_dir))
    if args.paper in ("2", "all"):
        print("\n=== Reproducing Paper 2: Five-Regime POMDP Benchmarks (Table 2, Figure 3) ===")
        created.extend(run_paper2(out_dir))

    elapsed = time.perf_counter() - t0
    print(f"\nDone in {elapsed:.1f}s. Generated {len(created)} artifacts in {out_dir.resolve()}:")
    for path in created:
        print(f"  - {path.name}")


if __name__ == "__main__":
    main()
