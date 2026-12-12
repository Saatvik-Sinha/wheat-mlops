"""Synthetic M1-M3 outputs with the real file layout, for tests and the CI demo.

They let the whole M4 chain (aggregate -> gate -> report -> summary) run without the Kaggle
data or a trained model. ``quality="good"`` passes the default gate, ``"poor"`` fails it.
Numbers are made up but shaped like a real run; they are never used as results.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

CORRUPTIONS = ["gaussian_blur", "gaussian_noise", "brightness", "contrast", "jpeg_compression"]
# share of clean mAP lost per severity step, per corruption
LOSS_PER_STEP = {
    "good": {
        "gaussian_blur": 0.040,
        "gaussian_noise": 0.055,
        "brightness": 0.020,
        "contrast": 0.030,
        "jpeg_compression": 0.015,
    },
    "poor": {
        "gaussian_blur": 0.120,
        "gaussian_noise": 0.150,
        "brightness": 0.060,
        "contrast": 0.080,
        "jpeg_compression": 0.050,
    },
}
CLEAN = {"precision": 0.921, "recall": 0.897, "map50": 0.948, "map50_95": 0.557}


def write_inputs(root: str | Path, quality: str = "good") -> dict:
    """Write synthetic M1/M2/M3 outputs under root; return the matching `inputs` config."""
    root = Path(root)
    loss = LOSS_PER_STEP[quality]
    poor = quality == "poor"

    # M1: benchmark run folder
    run_dir = root / "robustness" / "results" / "20260101_000000_000000"
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"condition": "clean", **CLEAN}]
    for corruption in CORRUPTIONS:
        for severity in range(1, 6):
            keep = max(0.05, 1 - loss[corruption] * severity)
            rows.append(
                {
                    "condition": f"{corruption}_s{severity}",
                    "precision": round(CLEAN["precision"] * (0.5 + keep / 2), 4),
                    "recall": round(CLEAN["recall"] * keep, 4),
                    "map50": round(CLEAN["map50"] * keep, 4),
                    "map50_95": round(CLEAN["map50_95"] * keep, 4),
                }
            )
    spsa_keep = 0.40 if poor else 0.62
    rows.append(
        {
            "condition": "spsa_best_heldout",
            "precision": 0.80,
            "recall": round(CLEAN["recall"] * spsa_keep, 4),
            "map50": round(CLEAN["map50"] * spsa_keep, 4),
            "map50_95": round(CLEAN["map50_95"] * spsa_keep, 4),
        }
    )
    pd.DataFrame(rows).to_csv(run_dir / "metrics.csv", index=False)
    history = []
    best = 0.0
    for i in range(1, 9):
        plus = round(1 - CLEAN["map50_95"] * (0.9 - 0.035 * i), 4)
        minus = round(1 - CLEAN["map50_95"] * (0.95 - 0.03 * i), 4)
        best = max(best, plus, minus)
        history.append(
            {
                "iteration": i,
                "objective_plus": plus,
                "objective_minus": minus,
                "best_objective": best,
                "updated_blur_sigma": 0.3 * i,
                "updated_noise_sigma": 2.5 * i,
                "updated_brightness_delta": -0.04 * i,
            }
        )
    pd.DataFrame(history).to_csv(run_dir / "spsa_history.csv", index=False)
    (run_dir / "spsa_best_parameters.json").write_text(
        json.dumps({"blur_sigma": 2.4, "noise_sigma": 20.0, "brightness_delta": -0.32}),
        encoding="utf-8",
    )

    # M2: uncertainty summary
    unc_dir = root / "uncertainty"
    unc_dir.mkdir(parents=True, exist_ok=True)
    ece = {
        "clean": 0.05,
        "mild_degraded": 0.07,
        "moderate_degraded": 0.10,
        "heavy_degraded": 0.28 if poor else 0.14,
        "domain_shifted_fog": 0.16,
        "domain_shifted_illumination": 0.12,
    }
    unc_rows = []
    for i, (condition, e) in enumerate(ece.items()):
        total = 4000 - 400 * i
        accuracy = 0.88 - 0.06 * i
        tp = int(total * accuracy)
        unc_rows.append(
            {
                "condition": condition,
                "total_predictions": total,
                "tp_count": tp,
                "fp_count": total - tp,
                "accuracy_precision": round(accuracy, 4),
                "mean_confidence": round(accuracy + e * 0.8, 4),
                "brier_score": round(0.08 + e / 2, 4),
                "ece": e,
                "mce": round(e * 2.2, 4),
            }
        )
    pd.DataFrame(unc_rows).to_csv(unc_dir / "uncertainty_summary.csv", index=False)

    # M3: stability summary and per-image metrics
    metrics_dir = root / "stability" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary, per_image = [], []
    images = [f"img{i:03d}" for i in range(5)]
    for corruption in CORRUPTIONS:
        for severity in range(1, 6):
            drop = loss[corruption] * severity
            matched = max(0.05, 1 - drop * 0.8)
            iou = max(0.3, 0.93 - drop * 0.4)
            summary.append(
                {
                    "condition": f"{corruption}_s{severity}",
                    "corruption": corruption,
                    "severity": severity,
                    "n_images": len(images),
                    "total_clean_boxes": 215,
                    "total_degraded_boxes": int(215 * (1 - drop * 0.5)),
                    "matched_ratio": round(matched, 4),
                    "mean_iou": round(iou, 4),
                    "stability_iou": round(matched * iou, 4),
                    "center_disp_px": round(1 + 10 * drop, 3),
                    "abs_count_diff": round(40 * drop, 3),
                    "count_diff": round(-35 * drop, 3),
                    "conf_diff": round(-0.2 * drop, 4),
                }
            )
            for j, image_id in enumerate(images):
                per_image.append(
                    {
                        "image_id": image_id,
                        "condition": f"{corruption}_s{severity}",
                        "corruption": corruption,
                        "severity": severity,
                        "n_clean": 43,
                        "stability_iou": round(matched * iou - 0.02 * j, 4),
                        "mean_conf_clean": 0.62,
                    }
                )
    pd.DataFrame(summary).to_csv(metrics_dir / "condition_summary.csv", index=False)
    pd.DataFrame(per_image).to_csv(metrics_dir / "per_image_stability.csv", index=False)

    return {
        "benchmark_results_dir": str(root / "robustness" / "results"),
        "uncertainty_dir": str(unc_dir),
        "stability_dir": str(root / "stability"),
    }
