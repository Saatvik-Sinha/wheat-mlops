"""Reproducibility metadata and MLflow logging for one robustness run.

Every run records the git commit, the SHA-256 of the checkpoint and of each config file, so a
result can be traced back to the exact code, model and settings. The whole run folder (report,
CSVs, plots, step logs, copied M1-M3 figures) is logged as MLflow artifacts.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import yaml


def sha256_file(path: str | Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(cwd: str | Path | None = None) -> tuple[str | None, bool | None]:
    """(commit, has uncommitted changes); (None, None) outside a git checkout."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=cwd, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, cwd=cwd, check=True
        ).stdout.strip()
        return commit, bool(dirty)
    except (OSError, subprocess.CalledProcessError):
        return None, None


def reproducibility_meta(checkpoint: str | Path, config_files: list[str]) -> dict:
    commit, dirty = git_state()
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "git_commit": commit,
        "git_dirty": dirty,
        "config_hashes": {name: sha256_file(name) or "missing" for name in config_files},
    }


def tracking_uri(params_path: str | Path = "params.yaml") -> str | None:
    path = Path(params_path)
    if not path.is_file():
        return None
    return (
        (yaml.safe_load(path.read_text(encoding="utf-8")) or {})
        .get("mlflow", {})
        .get("tracking_uri")
    )


def log_run(
    *,
    experiment: str,
    run_dir: Path,
    meta: dict,
    scores: dict,
    steps: list[dict],
    verdict: str,
    verdict_code: int,
    uri: str | None = None,
) -> str:
    """Log one robustness run to MLflow; returns the MLflow run id."""
    import mlflow

    if uri:
        mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"robustness-suite-{meta['run_id']}") as run:
        mlflow.set_tags(
            {
                "verdict": verdict,
                "status": meta["status"],
                "git_commit": meta.get("git_commit") or "unknown",
            }
        )
        params = {
            "run_id": meta["run_id"],
            "checkpoint": meta.get("checkpoint"),
            "checkpoint_sha256": meta.get("checkpoint_sha256") or "missing",
            "git_dirty": meta.get("git_dirty"),
        }
        params.update({f"config_sha256.{k}": v for k, v in meta.get("config_hashes", {}).items()})
        params.update({f"step.{s['name']}": s["status"] for s in steps})
        mlflow.log_params(params)
        metrics = {f"score.{k}": float(v) for k, v in scores.items()}
        metrics.update({f"step_seconds.{s['name']}": float(s["seconds"]) for s in steps})
        metrics["duration_seconds"] = float(meta["duration_seconds"])
        metrics["verdict_code"] = float(verdict_code)
        metrics["failed_steps"] = float(sum(s["status"] == "failed" for s in steps))
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(run_dir), artifact_path="robustness_suite")
        return run.info.run_id
