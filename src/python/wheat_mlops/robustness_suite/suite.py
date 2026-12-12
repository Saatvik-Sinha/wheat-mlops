"""One robustness run: steps -> aggregate -> gate -> report -> MLflow -> Prometheus summary.

Outputs under <out_dir> (robustness_suite.yaml):
    runs/<run_id>/            everything of one run: report, CSVs, plots, step logs, figures
    latest/                   copy of the newest run (what DVC tracks and the API reads)
    latest/robustness_summary.json   exported by the API as wheat_api_robustness_* metrics
    runs_history.jsonl        one line per run (status, verdict, duration) for run counts
"""

from __future__ import annotations

import json
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from wheat_mlops.robustness_suite import tracking
from wheat_mlops.robustness_suite.aggregate import aggregate
from wheat_mlops.robustness_suite.collect import load_inputs
from wheat_mlops.robustness_suite.gate import VERDICT_CODES, evaluate_gate
from wheat_mlops.robustness_suite.orchestrate import FAILED, SKIPPED, StepResult, run_steps
from wheat_mlops.robustness_suite.report import build_report

SUMMARY_NAME = "robustness_summary.json"
HISTORY_NAME = "runs_history.jsonl"


def load_config(path: str | Path) -> dict:
    """Read a suite config. ``base: other.yaml`` inherits every top-level key it does not set."""
    path = Path(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = config.pop("base", None)
    if base:
        return {**load_config(path.parent / base), **config}
    return config


def read_history(out_dir: Path) -> list[dict]:
    path = out_dir / HISTORY_NAME
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_tables(run_dir: Path, agg: dict, checks: list[dict]) -> None:
    tables_dir = run_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, table in agg["tables"].items():
        if table is not None and not table.empty:
            table.to_csv(tables_dir / f"{name}.csv", index=False)
    if checks:
        pd.DataFrame(checks).to_csv(tables_dir / "gate_checks.csv", index=False)
    (run_dir / "scores.json").write_text(
        json.dumps({"scores": agg["scores"], "highlights": agg["highlights"]}, indent=2),
        encoding="utf-8",
    )


def build_summary(meta, steps, agg, verdict, checks, history) -> dict:
    """The JSON the API turns into Prometheus metrics (kept flat and small)."""
    conditions = []
    table = agg["tables"].get("conditions") if agg else None
    if table is not None and not table.empty:
        for row in table.to_dict("records"):
            entry = {"corruption": row["corruption"], "severity": int(row["severity"])}
            for key in ("map_retained", "matched_ratio", "conf_diff", "count_diff"):
                value = row.get(key)
                if value is not None and value == value:  # skip NaN
                    entry[key] = float(value)
            conditions.append(entry)
    scores = agg["scores"] if agg else {}
    return {
        "run_id": meta["run_id"],
        "started_at": meta["started_at"],
        "finished_at_unix": meta["finished_at_unix"],
        "duration_seconds": meta["duration_seconds"],
        "status": meta["status"],
        "error": meta.get("error"),
        "verdict": verdict,
        "verdict_code": VERDICT_CODES.get(verdict, 2),
        "steps": [{k: s[k] for k in ("name", "status", "seconds")} for s in steps],
        "checks": [{"name": c["name"], "status": c["status"]} for c in checks],
        "scores": scores,
        "reference": {
            k: scores[k] for k in ("clean_mean_confidence", "clean_mean_detections") if k in scores
        },
        "conditions": conditions,
        "runs": {
            "success": sum(h["status"] == "success" for h in history),
            "failed": sum(h["status"] != "success" for h in history),
        },
        "mlflow_run_id": meta.get("mlflow_run_id"),
    }


def run_suite(
    config: dict,
    *,
    only: list[str] | None = None,
    skip: list[str] | None = None,
    reuse_outputs: bool = False,
    checkpoint: str | None = None,
    log_mlflow: bool = True,
) -> dict:
    """Run the whole suite and return the summary dict (also written to disk)."""
    out_dir = Path(config.get("out_dir", "data/robustness_suite"))
    started = time.time()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = out_dir / "runs" / run_id
    suffix = 1
    while run_dir.exists():  # two runs in the same second
        run_dir = out_dir / "runs" / f"{run_id}_{suffix}"
        suffix += 1
    run_id = run_dir.name
    run_dir.mkdir(parents=True)
    if not checkpoint:
        configured = config.get("checkpoint", "data/working/trained/best.pt")
        for candidate in (configured, "checkpoints/trained/best.pt"):
            if Path(candidate).is_file():
                checkpoint = candidate
                break
        else:
            checkpoint = configured

    # 1. run the M1-M3 steps (or reuse what is on disk)
    if reuse_outputs:
        step_results = [
            StepResult(name, SKIPPED, detail="reused existing outputs")
            for name in config.get("steps", {})
        ]
    else:
        step_results = run_steps(
            config.get("steps", {}),
            checkpoint=checkpoint,
            log_dir=run_dir / "logs",
            only=only,
            skip=skip or (),
        )
    steps = [s.to_dict() for s in step_results]

    meta = {
        "run_id": run_id,
        "started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(),
    }
    meta.update(tracking.reproducibility_meta(checkpoint, config.get("config_files", [])))
    agg: dict = {"tables": {}, "scores": {}, "highlights": {}, "available": {}}
    verdict, checks = "FAIL", []
    error = None

    # 2. aggregate, gate and report; any crash is recorded as a failed run
    try:
        inputs = load_inputs(config["inputs"])
        agg = aggregate(inputs)
        gate_verdict, results = evaluate_gate(agg["scores"], config.get("gate", {}))
        verdict, checks = gate_verdict, [r.to_dict() for r in results]
        if not any(agg["available"].values()):
            error = "no M1-M3 outputs found to aggregate"
        meta["status"] = (
            "failed" if error or any(s["status"] == FAILED for s in steps) else "success"
        )
        meta["duration_seconds"] = round(time.time() - started, 3)
        _write_tables(run_dir, agg, checks)
        build_report(
            run_dir, meta=meta, steps=steps, agg=agg, verdict=verdict, checks=checks, inputs=inputs
        )
    except Exception as exc:  # noqa: BLE001 - a broken evaluation must still be reported
        error = f"{type(exc).__name__}: {exc}"
        (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    meta["error"] = error
    meta["status"] = "failed" if error or any(s["status"] == FAILED for s in steps) else "success"
    meta["finished_at_unix"] = time.time()
    meta["duration_seconds"] = round(meta["finished_at_unix"] - started, 3)
    (run_dir / "run_status.json").write_text(
        json.dumps({"meta": meta, "steps": steps, "verdict": verdict}, indent=2), encoding="utf-8"
    )

    # 3. MLflow (non-fatal: tracking problems never hide the result)
    if log_mlflow:
        try:
            meta["mlflow_run_id"] = tracking.log_run(
                experiment=config.get("mlflow", {}).get("experiment", "wheat-robustness"),
                run_dir=run_dir,
                meta=meta,
                scores=agg["scores"],
                steps=steps,
                verdict=verdict,
                verdict_code=VERDICT_CODES.get(verdict, 2),
                uri=tracking.tracking_uri(),
            )
        except Exception as exc:  # noqa: BLE001
            meta["mlflow_error"] = f"{type(exc).__name__}: {exc}"

    # 4. history, summary for Prometheus, latest/ copy
    history_entry = {
        "run_id": run_id,
        "finished_at_unix": meta["finished_at_unix"],
        "duration_seconds": meta["duration_seconds"],
        "status": meta["status"],
        "verdict": verdict,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / HISTORY_NAME).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(history_entry) + "\n")
    summary = build_summary(meta, steps, agg, verdict, checks, read_history(out_dir))
    (run_dir / SUMMARY_NAME).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    latest = out_dir / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(run_dir, latest)
    summary["run_dir"] = str(run_dir)
    return summary
