"""Load the outputs that M1, M2 and M3 leave on disk. Each loader returns None if missing.

M1  <benchmark_results_dir>/<run_id>/metrics.csv, spsa_history.csv, spsa_best_parameters.json,
    examples/*.jpg                                   (newest run folder is used)
M2  <uncertainty_dir>/uncertainty_summary.csv, reliability_*.png, degradation_comparison.png
M3  <stability_dir>/metrics/condition_summary.csv, per_image_stability.csv,
    report/plots/*.png
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def latest_run_dir(results_dir: str | Path) -> Path | None:
    """Newest M1 run folder (run ids are timestamps, so the name sorts by time)."""
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        return None
    runs = sorted(p for p in results_dir.iterdir() if (p / "metrics.csv").is_file())
    return runs[-1] if runs else None


def load_benchmark(results_dir: str | Path) -> dict | None:
    run_dir = latest_run_dir(results_dir)
    if run_dir is None:
        return None
    history_path = run_dir / "spsa_history.csv"
    best_path = run_dir / "spsa_best_parameters.json"
    return {
        "run_dir": run_dir,
        "metrics": pd.read_csv(run_dir / "metrics.csv"),
        "spsa_history": pd.read_csv(history_path) if history_path.is_file() else None,
        "spsa_best": json.loads(best_path.read_text(encoding="utf-8"))
        if best_path.is_file()
        else None,
        "examples": sorted((run_dir / "examples").glob("*.jpg")),
    }


def load_uncertainty(uncertainty_dir: str | Path) -> dict | None:
    uncertainty_dir = Path(uncertainty_dir)
    summary_path = uncertainty_dir / "uncertainty_summary.csv"
    if not summary_path.is_file():
        return None
    return {
        "dir": uncertainty_dir,
        "summary": pd.read_csv(summary_path),
        "plots": sorted(uncertainty_dir.glob("*.png")),
    }


def load_stability(stability_dir: str | Path) -> dict | None:
    stability_dir = Path(stability_dir)
    summary_path = stability_dir / "metrics" / "condition_summary.csv"
    if not summary_path.is_file():
        return None
    per_image_path = stability_dir / "metrics" / "per_image_stability.csv"
    return {
        "dir": stability_dir,
        "summary": pd.read_csv(summary_path),
        "per_image": pd.read_csv(per_image_path) if per_image_path.is_file() else None,
        "plots": sorted((stability_dir / "report" / "plots").glob("*.png")),
    }


def load_inputs(inputs: dict) -> dict:
    """All three inputs keyed benchmark / uncertainty / stability (values may be None)."""
    return {
        "benchmark": load_benchmark(inputs["benchmark_results_dir"]),
        "uncertainty": load_uncertainty(inputs["uncertainty_dir"]),
        "stability": load_stability(inputs["stability_dir"]),
    }
