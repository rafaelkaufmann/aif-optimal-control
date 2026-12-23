"""Headless-safe Matplotlib configuration and output directory helpers."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def configure_headless_matplotlib() -> None:
    """Configure a writable Matplotlib cache directory and non-interactive Agg backend."""
    cache_dir = Path(tempfile.gettempdir()) / "aif_optimal_control_mplcache"
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    import matplotlib

    matplotlib.use("Agg", force=False)


def resolve_output_dir(output_dir: Path | str | None = None) -> Path:
    """Resolve and create the target output directory (defaults to `./outputs`)."""
    out = Path("outputs") if output_dir is None else Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out
