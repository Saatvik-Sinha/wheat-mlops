"""Robustness evaluation report (Markdown + HTML) and the M4 plots.

Sections: run summary, deployment assessment, performance degradation (incl. SPSA),
unreliable predictions (M2), bounding-box stability (M3), failure examples, how to reproduce.
Figures from M1-M3 are copied under figures/ so the report folder is self-contained.
"""

from __future__ import annotations

import html
import shutil
from pathlib import Path

import pandas as pd

MAX_EXAMPLES = 6


# --------------------------------------------------------------------------- plots


def plot_map_retained(performance: pd.DataFrame, path: Path) -> Path | None:
    if performance is None or performance.empty:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for corruption, group in performance.groupby("corruption"):
        ax.plot(group["severity"], group["map_retained"], marker="o", label=corruption)
    ax.axhline(1.0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xlabel("severity")
    ax.set_ylabel("mAP@0.5:0.95 kept (1.0 = clean)")
    ax.set_xticks(sorted(performance["severity"].unique()))
    ax.set_ylim(0, 1.05)
    ax.set_title("Performance as images degrade")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_spsa_history(history: pd.DataFrame | None, path: Path) -> Path | None:
    if history is None or history.empty:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2))
    it = history["iteration"]
    ax.plot(it, 1 - history["objective_plus"], marker="o", label="mAP at + probe")
    ax.plot(it, 1 - history["objective_minus"], marker="o", label="mAP at - probe")
    ax.plot(it, 1 - history["best_objective"], linewidth=2.5, label="lowest mAP found so far")
    ax.set_xlabel("SPSA iteration")
    ax.set_ylabel("mAP@0.5:0.95 on search images")
    ax.set_title("SPSA search for the hardest degradation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- helpers


def _fmt(value) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def pivot(table: pd.DataFrame | None, column: str) -> pd.DataFrame | None:
    if table is None or table.empty or column not in table:
        return None
    wide = table.pivot_table(index="corruption", columns="severity", values=column)
    wide.columns = [f"s{c}" for c in wide.columns]
    return wide.reset_index()


def copy_figures(inputs: dict, figures_dir: Path) -> dict[str, list[Path]]:
    """Copy M1 examples and M2/M3 plots next to the report; return them per section."""
    copied: dict[str, list[Path]] = {"uncertainty": [], "stability": [], "examples": []}
    sources = []
    if inputs.get("uncertainty"):
        sources += [("uncertainty", p) for p in inputs["uncertainty"]["plots"]]
    if inputs.get("stability"):
        sources += [("stability", p) for p in inputs["stability"]["plots"]]
    if inputs.get("benchmark"):
        sources += [("examples", p) for p in inputs["benchmark"]["examples"][:MAX_EXAMPLES]]
    for section, source in sources:
        target = figures_dir / section / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied[section].append(target)
    return copied


# --------------------------------------------------------------------------- rendering


class Doc:
    """Tiny document model rendered to both Markdown and HTML."""

    def __init__(self) -> None:
        self.blocks: list[tuple] = []

    def h(self, level: int, text: str) -> None:
        self.blocks.append(("h", level, text))

    def p(self, text: str) -> None:
        self.blocks.append(("p", text))

    def items(self, items: list[str]) -> None:
        self.blocks.append(("list", items))

    def table(self, df: pd.DataFrame | None, empty: str = "No data.") -> None:
        if df is None or df.empty:
            self.p(empty)
        else:
            self.blocks.append(("table", df))

    def img(self, path: Path | None, base: Path, caption: str) -> None:
        if path is not None and Path(path).is_file():
            self.blocks.append(("img", Path(path).relative_to(base).as_posix(), caption))

    def markdown(self) -> str:
        out: list[str] = []
        for block in self.blocks:
            kind = block[0]
            if kind == "h":
                out.append(f"{'#' * block[1]} {block[2]}")
            elif kind == "p":
                out.append(block[1])
            elif kind == "list":
                out.append("\n".join(f"- {item}" for item in block[1]))
            elif kind == "table":
                df = block[1]
                head = "| " + " | ".join(str(c) for c in df.columns) + " |"
                rule = "|" + "---|" * len(df.columns)
                rows = [
                    "| " + " | ".join(_fmt(v) for v in row) + " |" for row in df.itertuples(False)
                ]
                out.append("\n".join([head, rule, *rows]))
            elif kind == "img":
                out.append(f"![{block[2]}]({block[1]})\n\n*{block[2]}*")
        return "\n\n".join(out) + "\n"

    def html(self, title: str) -> str:
        body: list[str] = []
        for block in self.blocks:
            kind = block[0]
            if kind == "h":
                body.append(f"<h{block[1]}>{html.escape(block[2])}</h{block[1]}>")
            elif kind == "p":
                body.append(f"<p>{html.escape(block[1])}</p>")
            elif kind == "list":
                lis = "".join(f"<li>{html.escape(i)}</li>" for i in block[1])
                body.append(f"<ul>{lis}</ul>")
            elif kind == "table":
                df = block[1]
                head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
                rows = "".join(
                    "<tr>" + "".join(f"<td>{html.escape(_fmt(v))}</td>" for v in row) + "</tr>"
                    for row in df.itertuples(False)
                )
                body.append(f"<table><tr>{head}</tr>{rows}</table>")
            elif kind == "img":
                body.append(
                    f'<figure><img src="{html.escape(block[1])}" alt="{html.escape(block[2])}">'
                    f"<figcaption>{html.escape(block[2])}</figcaption></figure>"
                )
        style = (
            "body{font-family:Segoe UI,Arial,sans-serif;max-width:960px;margin:24px auto;"
            "padding:0 16px;color:#1f2a1f}table{border-collapse:collapse;margin:8px 0 16px}"
            "td,th{border:1px solid #ccd5c8;padding:4px 8px;font-size:13px;text-align:left}"
            "th{background:#2e4a2f;color:#fff}img{max-width:100%}figcaption{color:#5b6b5b;"
            "font-size:13px}h1,h2{color:#2e4a2f}"
        )
        return (
            f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{style}</style></head><body>{''.join(body)}</body></html>\n"
        )


# --------------------------------------------------------------------------- report


def build_report(
    run_dir: Path,
    *,
    meta: dict,
    steps: list[dict],
    agg: dict,
    verdict: str,
    checks: list[dict],
    inputs: dict,
) -> dict[str, Path]:
    """Write robustness_report.md/.html (+ plots, figures) into run_dir; return the paths."""
    run_dir = Path(run_dir)
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables, scores, highlights = agg["tables"], agg["scores"], agg["highlights"]
    performance = tables.get("performance")
    bench = inputs.get("benchmark")
    map_plot = plot_map_retained(performance, plots_dir / "map_retained_vs_severity.png")
    spsa_plot = plot_spsa_history(
        bench.get("spsa_history") if bench else None, plots_dir / "spsa_history.png"
    )
    figures = copy_figures(inputs, run_dir / "figures")

    doc = Doc()
    doc.h(1, "Robustness Evaluation Report")
    doc.p(
        f"Deployment verdict: {verdict}. Run {meta['run_id']} finished with status "
        f"{meta['status']} in {meta['duration_seconds']:.0f} s."
    )
    digest = meta.get("checkpoint_sha256")
    doc.items(
        [
            f"Model: {meta.get('checkpoint')} "
            + (f"(sha256 {digest[:12]})" if digest else "(file not found on this machine)"),
            f"Code: git {str(meta.get('git_commit'))[:10]}"
            + (" (uncommitted changes)" if meta.get("git_dirty") else ""),
            f"Started: {meta.get('started_at')}",
        ]
    )

    doc.h(2, "1. Steps")
    doc.table(
        pd.DataFrame(steps)[["name", "status", "seconds", "detail"]] if steps else None,
        "No steps were run (report built from existing outputs).",
    )
    if any(s["status"] == "failed" for s in steps):
        doc.p(
            "Warning: at least one step failed. Results for that step come from the newest "
            "outputs on disk, which may be from an earlier run; check the step logs in logs/."
        )

    doc.h(2, "2. Deployment assessment")
    doc.p(
        "PASS: deploy. WARN: deploy with caution and review the warnings. FAIL: do not deploy. "
        "Thresholds live in robustness_suite.yaml."
    )
    if checks:
        frame = pd.DataFrame(checks)
        frame["rule"] = frame["op"] + " " + frame["threshold"].map(_fmt)
        doc.table(frame[["name", "status", "level", "value", "rule", "why"]])

    doc.h(2, "3. Performance degradation (M1)")
    if performance is not None and not performance.empty:
        doc.p(
            f"Clean mAP@0.5:0.95 = {_fmt(scores.get('clean_map50_95'))}. Averaged over all "
            f"corruptions and severities the model keeps {_fmt(scores.get('mean_map_retained'))} "
            f"of it; the worst condition is {highlights.get('worst_condition', '-')} "
            f"({_fmt(scores.get('worst_map_retained'))})."
        )
        doc.p("Share of clean mAP@0.5:0.95 kept (1.0 = no loss):")
        doc.table(pivot(performance, "map_retained"))
        doc.img(map_plot, run_dir, "mAP kept vs severity, one line per corruption")
    else:
        doc.p("The benchmark step produced no results.")
    if "spsa_map50_95" in scores:
        params = highlights.get("spsa_best_parameters") or {}
        doc.h(3, "SPSA-guided search")
        doc.p(
            "SPSA searched blur, noise and brightness inside realistic bounds for the setting "
            f"that hurts the model most. On held-out images that setting gives mAP@0.5:0.95 = "
            f"{_fmt(scores['spsa_map50_95'])} ({_fmt(scores.get('spsa_map_retained'))} of clean)."
        )
        doc.items([f"{k} = {_fmt(float(v))}" for k, v in params.items()])
        doc.img(spsa_plot, run_dir, "SPSA optimisation history")

    doc.h(2, "4. Unreliable predictions (M2)")
    uncertainty = tables.get("uncertainty")
    if uncertainty is not None:
        cols = [
            c
            for c in [
                "condition",
                "total_predictions",
                "mean_confidence",
                "accuracy_precision",
                "overconfidence",
                "fp_share",
                "ece",
                "mce",
                "brier_score",
            ]
            if c in uncertainty
        ]
        doc.p(
            "ECE: gap between confidence and accuracy (0 = perfectly calibrated). "
            "Over-confidence > 0 means the model is more sure than it is right."
        )
        doc.table(uncertainty[cols])
        for path in figures["uncertainty"]:
            doc.img(path, run_dir, path.stem.replace("_", " "))
    else:
        doc.p("The uncertainty step produced no results.")

    doc.h(2, "5. Bounding-box stability (M3)")
    stability = tables.get("stability")
    if stability is not None:
        doc.p(
            "Matched ratio: share of clean-image boxes still found on the degraded image "
            "(1.0 = nothing lost)."
        )
        doc.table(pivot(stability, "matched_ratio"))
        doc.p("Mean IoU between a box and its clean position:")
        doc.table(pivot(stability, "mean_iou"))
        for path in figures["stability"]:
            doc.img(path, run_dir, path.stem.replace("_", " "))
    else:
        doc.p("The stability step produced no results.")

    doc.h(2, "6. Failure examples")
    worst = highlights.get("least_stable_images")
    if worst:
        doc.p("Images whose boxes change the most under degradation (lowest stability IoU):")
        doc.table(pd.DataFrame({"image_id": list(worst), "stability_iou": list(worst.values())}))
    for path in figures["examples"]:
        doc.img(path, run_dir, f"clean vs SPSA-degraded: {path.stem}")
    if not worst and not figures["examples"]:
        doc.p("No failure examples available.")

    doc.h(2, "7. Reproduce")
    doc.items(
        [
            "python -m wheat_mlops.robustness_suite run",
            "Config hashes: "
            + ", ".join(f"{k} {v[:10]}" for k, v in (meta.get("config_hashes") or {}).items()),
        ]
    )

    md_path = run_dir / "robustness_report.md"
    html_path = run_dir / "robustness_report.html"
    md_path.write_text(doc.markdown(), encoding="utf-8")
    html_path.write_text(doc.html("Robustness Evaluation Report"), encoding="utf-8")
    return {"markdown": md_path, "html": html_path}
