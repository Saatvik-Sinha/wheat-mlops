# Wheat Detection MLOps Project

This project trains and serves a YOLO wheat-head detector with a reproducible local MLOps
pipeline. Its end-term extension studies whether detection remains reliable when field images
are degraded or come from changed conditions. The extension is organized as four stages that
share the same validation images and model checkpoint.

## Robustness extension: four stages

### 1. Image perturbation and domain shift

The generator preserves each validation image's labels and creates clean copies plus five
severity levels of Gaussian blur, Gaussian noise, brightness shift, contrast shift, and JPEG
compression. `manifest.csv` records the source image, generated image, corruption, severity,
and seed. The benchmark measures standard corruption levels and uses a small SPSA search over
blur, noise, and brightness to find a difficult parameter combination.

The current pipeline uses synthetic corruptions of the existing validation split. A separate,
externally sourced domain-shift dataset is not included; add and evaluate such data separately
if labelled images from other locations, cameras, seasons, or growth stages become available.

### 2. Detection uncertainty

Predictions are matched one-to-one with ground-truth boxes. Confidence calibration is summarized
with reliability diagrams, ECE, MCE, and Brier score across clean, degraded, and simulated
domain-shift conditions. Results are written to `data/working/uncertainty/` and can be logged
to the local MLflow store.

### 3. Bounding-box stability

Clean-image predictions are matched with predictions on each degraded copy. The analysis reports
matched detections, missed and new boxes, overlap (IoU), location and size changes, and confidence
changes. It writes per-image and per-condition tables, plots, and a report under `data/stability/`.

### 4. Automated robustness testing

The suite runs the evaluation stages, combines their results, checks configurable deployment
thresholds, and writes a report and machine-readable summary. Each run is saved under
`data/robustness_suite/runs/`; `data/robustness_suite/latest/` contains the newest outputs.
The summary can also be consumed by the API's Prometheus metrics and Grafana dashboard. A
synthetic demo is available to check the reporting flow without evaluating a model.

## Fresh local setup

Commands below assume a terminal opened at the repository root. Install [Git](https://git-scm.com/),
[uv](https://docs.astral.sh/uv/getting-started/installation/), and Python 3.14 (uv can install it).
The full evaluation uses Ultralytics and can run on CPU or GPU; the CPU run may take a long time.

### 1. Install the project

```powershell
git clone https://github.com/Saatvik-Sinha/wheat-mlops.git
cd wheat-mlops
git checkout pipeline-a
uv sync --all-groups
```

Use `uv run` before project commands below; it runs them in the managed environment without
requiring manual activation.

### 2. Download and prepare the dataset

Accept the [Kaggle competition rules](https://www.kaggle.com/competitions/global-wheat-detection)
and configure Kaggle API credentials for the Kaggle CLI. The downloader reads
`KAGGLE_API_TOKEN` from the repository-root `.env` or the process environment. Then run:

```powershell
uv run dvc repro prepare_data
```

This runs the DVC download and preparation stages, producing `data/raw/` and the YOLO-formatted
`data/processed/` dataset, including its train/validation split. If these datasets are already
available locally, the download step can use them without downloading again.

### 3. Train or provide a checkpoint

The full extension evaluates `data/working/trained/best.pt` by default. Train it after preparing
the dataset, or place your trained checkpoint at that path:

```powershell
uv run python -m wheat_mlops.train --data-yaml data/processed/dataset.yaml --out-dir data/working/trained --params train_params.yaml
```

Training uses the settings in `train_params.yaml` (50 epochs by default) and can be run on a
GPU host if local CPU training is too slow. Override the checkpoint with `--checkpoint` for the
M1/M3 commands, `--model-path` for M2, or `--checkpoint` / the suite config for M4.

### 4. Run the four stages

**Stage 1 — Generate the perturbation dataset and run the benchmark/SPSA search:**

```powershell
uv run dvc repro generate_perturbations
uv run python -m wheat_mlops.robustness --dataset-dir data/perturbed
```

The first command also runs any required upstream DVC stages. The generated dataset and
manifest are in `data/perturbed/`; benchmark results are in timestamped folders under
`data/robustness/results/`.

**Stage 2 — Evaluate confidence reliability:**

```powershell
uv run python -m wheat_mlops.evaluate_uncertainty --model-path data/working/trained/best.pt
```

For a quick 15-image check, add `--smoke`. Use `--no-mlflow` to skip MLflow logging.

**Stage 3 — Measure bounding-box stability:**

```powershell
uv run python -m wheat_mlops.stability.collect --checkpoint data/working/trained/best.pt --overwrite
uv run python -m wheat_mlops.stability.metrics
uv run python -m wheat_mlops.stability.report
```

For a small check, add `--max-images 10` to the collection command. The full run uses the
perturbed dataset and writes results under `data/stability/`.

**Stage 4 — Run the integrated evaluation:**

```powershell
uv run python -m wheat_mlops.robustness_suite run
```

This runs the configured M1–M3 evaluations, aggregates the results, applies the configured
gate, and writes a Markdown/HTML report. To check the flow quickly on a small subset, run:

```powershell
uv run python -m wheat_mlops.robustness_suite run --config robustness_suite.mini.yaml
```

Mini-run metrics are for checking the pipeline, not for drawing conclusions about model quality.
To exercise only the report and gate with synthetic inputs (no dataset or model required):

```powershell
uv run python -m wheat_mlops.robustness_suite demo
```

## Local experiment tracking and monitoring

DVC defines the local dataset stages in `dvc.yaml`; generated datasets and evaluation outputs
remain in the local `data/` tree. MLflow uses the SQLite store `mlflow.db` by default. Start its
UI with:

```powershell
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Then open <http://localhost:5000>. M4's latest summary is written to
`data/robustness_suite/latest/robustness_summary.json`; the repository also includes API,
Prometheus, and Grafana configuration for displaying robustness summaries locally.

## Key configuration files

- `params.yaml` — dataset paths, split, model, and MLflow settings.
- `perturbations.yaml` — corruption severities, evaluation settings, and SPSA search bounds.
- `stability.yaml` — checkpoint selection and box-matching/report settings.
- `robustness_suite.yaml` — M4 steps, outputs, and deployment-gate thresholds.
- `robustness_suite.mini.yaml` — reduced-size end-to-end evaluation settings.

The robustness gate thresholds are starting values for this project; interpret them alongside
the reported metrics and the size and source of the evaluation data.
