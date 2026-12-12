"""Merge the M1-M3 results into per-condition tables and a flat set of robustness scores.

Tables
    performance   corruption x severity: precision, recall, mAP and the share of clean mAP kept
    stability     corruption x severity: matched ratio, IoU, box drift, count change (M3)
    uncertainty   per M2 condition: ECE, MCE, Brier, false-positive share, over-confidence
    conditions    performance and stability side by side (one row per corruption x severity)

Scores (flat dict of floats, the names the deployment gate checks), e.g.
    clean_map50_95, mean_map_retained, min_map_retained_s3, spsa_map_retained,
    clean_ece, worst_ece, mean_matched_ratio_s3, mean_iou_s3,
    clean_mean_confidence, clean_mean_detections  (reference values for live monitoring)
"""

from __future__ import annotations

import math
import re

import pandas as pd

CONDITION_RE = re.compile(r"^(?P<corruption>.+)_s(?P<severity>\d+)$")
MODERATE_SEVERITY = 3
STABILITY_COLUMNS = [
    "matched_ratio",
    "pooled_matched_ratio",
    "mean_iou",
    "stability_iou",
    "center_disp_px",
    "width_change_pct",
    "height_change_pct",
    "count_diff",
    "abs_count_diff",
    "conf_diff",
]


def _num(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def performance_table(metrics: pd.DataFrame) -> tuple[dict, pd.DataFrame, dict | None]:
    """Split M1 metrics.csv into clean metrics, per-condition rows and SPSA held-out metrics."""
    rows = metrics.set_index("condition")
    if "clean" not in rows.index:
        raise ValueError("M1 metrics.csv has no 'clean' row")
    clean = {k: _num(v) for k, v in rows.loc["clean"].items()}
    spsa = None
    if "spsa_best_heldout" in rows.index:
        spsa = {k: _num(v) for k, v in rows.loc["spsa_best_heldout"].items()}
    records = []
    for condition, values in rows.iterrows():
        match = CONDITION_RE.match(str(condition))
        if not match:
            continue
        record = {
            "condition": condition,
            "corruption": match["corruption"],
            "severity": int(match["severity"]),
        }
        record.update({k: _num(v) for k, v in values.items()})
        for metric in ("map50_95", "map50"):
            base = clean.get(metric)
            value = record.get(metric)
            record[f"{metric}_retained"] = value / base if base and value is not None else None
        records.append(record)
    table = pd.DataFrame(records)
    if not table.empty:
        table = table.rename(columns={"map50_95_retained": "map_retained"})
        table = table.sort_values(["corruption", "severity"], ignore_index=True)
    return clean, table, spsa


def stability_table(summary: pd.DataFrame) -> pd.DataFrame:
    keep = ["condition", "corruption", "severity"] + [
        c for c in STABILITY_COLUMNS if c in summary.columns
    ]
    table = summary[keep].copy()
    table["severity"] = table["severity"].astype(int)
    return table.sort_values(["corruption", "severity"], ignore_index=True)


def uncertainty_table(summary: pd.DataFrame) -> pd.DataFrame:
    table = summary.copy()
    total = table["total_predictions"].where(table["total_predictions"] > 0)
    table["fp_share"] = table["fp_count"] / total
    table["overconfidence"] = table["mean_confidence"] - table["accuracy_precision"]
    clean = table.loc[table["condition"] == "clean", "mean_confidence"]
    if not clean.empty:
        table["confidence_shift"] = table["mean_confidence"] - float(clean.iloc[0])
    return table


def condition_table(performance: pd.DataFrame | None, stability: pd.DataFrame | None):
    frames = [f for f in (performance, stability) if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    merged = frames[0]
    for other in frames[1:]:
        merged = merged.merge(other, on=["condition", "corruption", "severity"], how="outer")
    return merged.sort_values(["corruption", "severity"], ignore_index=True)


def _mean(series) -> float | None:
    return _num(pd.to_numeric(series, errors="coerce").mean()) if len(series) else None


def _min(series) -> float | None:
    return _num(pd.to_numeric(series, errors="coerce").min()) if len(series) else None


def aggregate(inputs: dict) -> dict:
    """Return {"tables": {...}, "scores": {...}, "highlights": {...}, "available": {...}}."""
    tables: dict[str, pd.DataFrame] = {}
    scores: dict[str, float | None] = {}
    highlights: dict[str, object] = {}
    bench, unc, stab = inputs.get("benchmark"), inputs.get("uncertainty"), inputs.get("stability")

    performance = None
    if bench is not None:
        clean, performance, spsa = performance_table(bench["metrics"])
        tables["performance"] = performance
        scores["clean_map50_95"] = clean.get("map50_95")
        scores["clean_map50"] = clean.get("map50")
        scores["clean_precision"] = clean.get("precision")
        scores["clean_recall"] = clean.get("recall")
        if not performance.empty:
            retained = performance["map_retained"]
            scores["mean_map_retained"] = _mean(retained)
            moderate = performance.loc[performance["severity"] == MODERATE_SEVERITY]
            scores["min_map_retained_s3"] = _min(moderate["map_retained"])
            worst = performance.loc[pd.to_numeric(retained, errors="coerce").idxmin()]
            scores["worst_map_retained"] = _num(worst["map_retained"])
            highlights["worst_condition"] = str(worst["condition"])
            for corruption, group in performance.groupby("corruption"):
                scores[f"map_retained_{corruption}"] = _mean(group["map_retained"])
        if spsa is not None:
            scores["spsa_map50_95"] = spsa.get("map50_95")
            base = clean.get("map50_95")
            if base and spsa.get("map50_95") is not None:
                scores["spsa_map_retained"] = spsa["map50_95"] / base
        if bench.get("spsa_best"):
            highlights["spsa_best_parameters"] = bench["spsa_best"]

    if unc is not None:
        uncertainty = uncertainty_table(unc["summary"])
        tables["uncertainty"] = uncertainty
        by_condition = uncertainty.set_index("condition")
        if "clean" in by_condition.index:
            scores["clean_ece"] = _num(by_condition.loc["clean", "ece"])
            scores["clean_brier"] = _num(by_condition.loc["clean", "brier_score"])
            scores["clean_fp_share"] = _num(by_condition.loc["clean", "fp_share"])
        if "heavy_degraded" in by_condition.index:
            scores["heavy_ece"] = _num(by_condition.loc["heavy_degraded", "ece"])
            scores["heavy_confidence_shift"] = _num(
                by_condition.loc["heavy_degraded"].get("confidence_shift")
            )
        scores["worst_ece"] = _num(uncertainty["ece"].max())
        scores["worst_brier"] = _num(uncertainty["brier_score"].max())
        domain = uncertainty.loc[uncertainty["condition"].str.startswith("domain_shifted")]
        if not domain.empty:
            scores["domain_shift_worst_ece"] = _num(domain["ece"].max())
            scores["domain_shift_mean_fp_share"] = _mean(domain["fp_share"])
        scores["clean_mean_confidence"] = (
            _num(by_condition.loc["clean", "mean_confidence"])
            if "clean" in by_condition.index
            else None
        )

    stability = None
    if stab is not None:
        stability = stability_table(stab["summary"])
        tables["stability"] = stability
        scores["mean_matched_ratio"] = _mean(stability["matched_ratio"])
        scores["min_matched_ratio"] = _min(stability["matched_ratio"])
        moderate = stability.loc[stability["severity"] == MODERATE_SEVERITY]
        scores["mean_matched_ratio_s3"] = _mean(moderate["matched_ratio"])
        if "mean_iou" in stability:
            scores["mean_iou_s3"] = _mean(moderate["mean_iou"])
        for column in ("center_disp_px", "abs_count_diff", "conf_diff"):
            if column in stability:
                scores[f"mean_{column}"] = _mean(stability[column])
        summary = stab["summary"]
        if {"total_clean_boxes", "n_images"} <= set(summary.columns) and len(summary):
            first = summary.iloc[0]
            if first["n_images"]:
                scores["clean_mean_detections"] = float(first["total_clean_boxes"]) / float(
                    first["n_images"]
                )
        per_image = stab.get("per_image")
        if per_image is not None and "mean_conf_clean" in per_image:
            # deployment-like threshold (M3 uses conf 0.25 like the API), so prefer it
            clean_conf = per_image.drop_duplicates("image_id")["mean_conf_clean"]
            scores["clean_mean_confidence"] = _mean(clean_conf)
        if per_image is not None and "stability_iou" in per_image:
            worst_images = (
                per_image.groupby("image_id")["stability_iou"].mean().nsmallest(10).round(4)
            )
            highlights["least_stable_images"] = worst_images.to_dict()

    tables["conditions"] = condition_table(performance, stability)
    return {
        "tables": tables,
        "scores": {k: v for k, v in scores.items() if v is not None},
        "highlights": highlights,
        "available": {
            "benchmark": bench is not None,
            "uncertainty": unc is not None,
            "stability": stab is not None,
        },
    }
