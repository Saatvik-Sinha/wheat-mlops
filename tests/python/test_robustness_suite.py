"""M4 automated robustness testing: orchestration, aggregation, gate, report and summary."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from wheat_mlops.robustness_suite import synthetic
from wheat_mlops.robustness_suite.__main__ import exit_code, main
from wheat_mlops.robustness_suite.aggregate import aggregate, performance_table
from wheat_mlops.robustness_suite.collect import latest_run_dir, load_inputs
from wheat_mlops.robustness_suite.gate import evaluate_gate, run_checks, verdict
from wheat_mlops.robustness_suite.orchestrate import render_command, run_steps, select_steps
from wheat_mlops.robustness_suite.suite import HISTORY_NAME, SUMMARY_NAME, run_suite

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "robustness_suite.yaml").read_text(encoding="utf-8"))


def _config(tmp_path, quality="good"):
    config = json.loads(json.dumps(CONFIG))  # deep copy
    config["out_dir"] = str(tmp_path / "suite")
    config["inputs"] = synthetic.write_inputs(tmp_path / "inputs", quality)
    return config


class _Done:
    def __init__(self, code):
        self.returncode = code


# --------------------------------------------------------------------------- orchestration


def test_render_command_fills_checkpoint_and_uses_current_python():
    parts = render_command(["python", "-m", "x", "--checkpoint", "{checkpoint}"], "m/best.pt")
    assert parts == [sys.executable, "-m", "x", "--checkpoint", "m/best.pt"]


def test_select_steps_only_skip_and_unknown():
    steps = {"a": {}, "b": {}, "c": {}}
    assert select_steps(steps, only=["b"]) == {
        "a": "not selected (--only)",
        "b": "",
        "c": "not selected (--only)",
    }
    assert select_steps(steps, skip=["c"])["c"] == "skipped (--skip)"
    with pytest.raises(ValueError, match="unknown step"):
        select_steps(steps, skip=["nope"])


def test_failed_step_is_recorded_and_later_steps_still_run(tmp_path):
    calls = []

    def runner(parts, **kwargs):
        calls.append(parts[-1])
        return _Done(1 if parts[-1] == "boom" else 0)

    steps = {
        "first": {"commands": [["python", "ok1"], ["python", "boom"], ["python", "never"]]},
        "second": {"commands": [["python", "ok2"]]},
    }
    results = run_steps(steps, checkpoint="m.pt", log_dir=tmp_path, runner=runner)
    assert [r.status for r in results] == ["failed", "success"]
    assert calls == ["ok1", "boom", "ok2"]  # stops inside the failed step only
    assert results[0].returncode == 1 and (tmp_path / "first.log").is_file()


def test_skip_if_exists_and_missing_executable(tmp_path):
    (tmp_path / "done.txt").write_text("x")
    steps = {
        "cached": {"skip_if_exists": "done.txt", "commands": [["python", "x"]]},
        "broken": {"commands": [["definitely-not-a-real-program-xyz"]]},
    }
    results = run_steps(steps, checkpoint="m.pt", log_dir=tmp_path / "logs", cwd=tmp_path)
    assert results[0].status == "skipped" and "done.txt" in results[0].detail
    assert results[1].status == "failed" and results[1].returncode == 127


def test_real_subprocess_step(tmp_path):
    steps = {"echo": {"commands": [["python", "-c", "print('hello from step')"]]}}
    (result,) = run_steps(steps, checkpoint="m.pt", log_dir=tmp_path, runner=subprocess.run)
    assert result.status == "success"
    assert "hello from step" in Path(result.log).read_text(encoding="utf-8")


# --------------------------------------------------------------------------- aggregation


def test_latest_run_dir_picks_newest(tmp_path):
    for name in ("20260101_000000", "20260301_000000", "20260201_000000"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "metrics.csv").write_text("condition\n")
    (tmp_path / "20260401_000000").mkdir()  # no metrics.csv: ignored
    assert latest_run_dir(tmp_path).name == "20260301_000000"
    assert latest_run_dir(tmp_path / "missing") is None


def test_aggregate_scores_from_synthetic_outputs(tmp_path):
    inputs = load_inputs(synthetic.write_inputs(tmp_path))
    agg = aggregate(inputs)
    scores = agg["scores"]
    assert agg["available"] == {"benchmark": True, "uncertainty": True, "stability": True}
    assert scores["clean_map50_95"] == pytest.approx(0.557)
    # synthetic loss per step at severity 3: 0.12/0.165/0.06/0.09/0.045 -> worst keeps 0.835
    assert scores["min_map_retained_s3"] == pytest.approx(1 - 0.055 * 3, abs=2e-3)
    assert 0.8 < scores["mean_map_retained"] < 1
    assert scores["spsa_map_retained"] == pytest.approx(0.62, abs=1e-3)
    assert scores["clean_ece"] == 0.05 and scores["worst_ece"] == 0.16
    assert scores["clean_mean_detections"] == 43.0
    assert scores["clean_mean_confidence"] == pytest.approx(0.62)  # from M3 (conf 0.25)
    assert agg["highlights"]["worst_condition"] == "gaussian_noise_s5"
    conditions = agg["tables"]["conditions"]
    assert len(conditions) == 25
    assert {"map_retained", "matched_ratio", "conf_diff"} <= set(conditions.columns)


def test_aggregate_with_missing_inputs_is_empty_not_an_error():
    agg = aggregate({"benchmark": None, "uncertainty": None, "stability": None})
    assert agg["scores"] == {} and not any(agg["available"].values())


def test_performance_table_requires_clean_row():
    import pandas as pd

    with pytest.raises(ValueError, match="clean"):
        performance_table(pd.DataFrame([{"condition": "gaussian_blur_s1", "map50_95": 0.4}]))


# --------------------------------------------------------------------------- gate


CHECKS = [
    {"name": "hard", "metric": "a", "op": ">=", "threshold": 0.5, "level": "fail"},
    {"name": "soft", "metric": "b", "op": "<=", "threshold": 0.1, "level": "warn"},
]


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ({"a": 0.6, "b": 0.05}, "PASS"),
        ({"a": 0.6, "b": 0.20}, "WARN"),
        ({"a": 0.4, "b": 0.05}, "FAIL"),
        ({"a": 0.6}, "WARN"),  # b missing -> missing_level warn
    ],
)
def test_gate_verdicts(scores, expected):
    assert evaluate_gate(scores, {"checks": CHECKS, "missing_level": "warn"})[0] == expected


def test_missing_metric_can_block_deployment():
    results = run_checks({}, CHECKS)
    assert {r.status for r in results} == {"missing"}
    assert verdict(results, missing_level="fail") == "FAIL"


def test_gate_rejects_bad_operator():
    with pytest.raises(ValueError, match="operator"):
        run_checks({"a": 1}, [{"name": "x", "metric": "a", "op": "=>", "threshold": 1}])


def test_default_gate_passes_good_and_fails_poor_synthetic_model(tmp_path):
    good = aggregate(load_inputs(synthetic.write_inputs(tmp_path / "g", "good")))["scores"]
    poor = aggregate(load_inputs(synthetic.write_inputs(tmp_path / "p", "poor")))["scores"]
    assert evaluate_gate(good, CONFIG["gate"])[0] == "PASS"
    assert evaluate_gate(poor, CONFIG["gate"])[0] == "FAIL"


# --------------------------------------------------------------------------- whole run


def test_run_suite_writes_report_summary_history_and_latest(tmp_path):
    config = _config(tmp_path)
    summary = run_suite(config, reuse_outputs=True, log_mlflow=False)
    out = Path(config["out_dir"])
    run_dir = Path(summary["run_dir"])
    assert summary["status"] == "success" and summary["verdict"] == "PASS"
    for name in (
        "robustness_report.md",
        "robustness_report.html",
        SUMMARY_NAME,
        "run_status.json",
        "scores.json",
        "tables/conditions.csv",
        "tables/gate_checks.csv",
        "plots/map_retained_vs_severity.png",
        "plots/spsa_history.png",
    ):
        assert (run_dir / name).is_file(), name
        assert (out / "latest" / name).is_file(), name
    report = (run_dir / "robustness_report.md").read_text(encoding="utf-8")
    for section in (
        "Deployment assessment",
        "Performance degradation",
        "SPSA-guided search",
        "Unreliable predictions",
        "Bounding-box stability",
        "Failure examples",
    ):
        assert section in report
    saved = json.loads((out / "latest" / SUMMARY_NAME).read_text(encoding="utf-8"))
    assert saved["verdict_code"] == 0 and len(saved["conditions"]) == 25
    assert saved["reference"] == {"clean_mean_confidence": 0.62, "clean_mean_detections": 43.0}
    assert {s["name"] for s in saved["steps"]} == set(CONFIG["steps"])

    run_suite(config, reuse_outputs=True, log_mlflow=False)  # a second run is counted
    lines = (out / HISTORY_NAME).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    again = json.loads((out / "latest" / SUMMARY_NAME).read_text(encoding="utf-8"))
    assert again["runs"] == {"success": 2, "failed": 0}


def test_run_without_any_outputs_is_a_failed_run(tmp_path):
    config = _config(tmp_path)
    config["inputs"] = {k: str(tmp_path / "nothing" / k) for k in config["inputs"]}
    summary = run_suite(config, reuse_outputs=True, log_mlflow=False)
    assert summary["status"] == "failed" and summary["error"]
    assert summary["verdict"] == "WARN"  # every check is missing -> missing_level warn
    assert exit_code(summary, "never") == 1


def test_failed_step_marks_run_failed_but_still_reports(tmp_path, monkeypatch):
    config = _config(tmp_path)
    config["steps"] = {
        "broken": {"commands": [["python", "-c", "import sys; sys.exit(3)"]]},
        "fine": {"commands": [["python", "-c", "pass"]]},
    }
    summary = run_suite(config, log_mlflow=False)
    assert summary["status"] == "failed"
    assert [s["status"] for s in summary["steps"]] == ["failed", "success"]
    assert (Path(summary["run_dir"]) / "robustness_report.html").is_file()
    assert "at least one step failed" in (
        Path(summary["run_dir"]) / "robustness_report.md"
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("status", "verdict_", "fail_on", "code"),
    [
        ("success", "PASS", "fail", 0),
        ("success", "WARN", "fail", 0),
        ("success", "WARN", "warn", 3),
        ("success", "FAIL", "fail", 2),
        ("success", "FAIL", "never", 0),
        ("failed", "PASS", "never", 1),
    ],
)
def test_exit_codes(status, verdict_, fail_on, code):
    assert exit_code({"status": status, "verdict": verdict_}, fail_on) == code


def test_cli_demo_poor_model_blocks_deployment(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)  # the CLI reads robustness_suite.yaml from the repo root
    out = tmp_path / "demo"
    args = [
        "demo",
        "--quality",
        "poor",
        "--skip-mlflow",
        "--fail-on",
        "fail",
        "--out-dir",
        str(out),
    ]
    assert main(args) == 2
    assert main([*args[:2], "good", *args[3:]]) == 0


def test_mini_config_inherits_gate_and_overrides_steps():
    from wheat_mlops.robustness_suite.suite import load_config

    mini = load_config(ROOT / "robustness_suite.mini.yaml")
    assert "base" not in mini
    assert mini["gate"] == CONFIG["gate"]  # thresholds come from the main config
    assert mini["checkpoint"] == CONFIG["checkpoint"]
    assert list(mini["steps"]) == [
        "subset",
        "perturbations",
        "benchmark",
        "uncertainty",
        "stability",
    ]
    assert all("mini" in v for v in mini["inputs"].values())
    assert mini["out_dir"] != CONFIG["out_dir"]
    for name in mini["config_files"]:
        assert (ROOT / name).is_file(), name


def test_subset_copies_a_source_balanced_mini_dataset(tmp_path):
    import pandas as pd
    from wheat_mlops.robustness_suite.subset import make_subset, pick_images

    processed = tmp_path / "processed"
    for kind in ("images", "labels"):
        (processed / kind / "val").mkdir(parents=True)
    rows = []
    for i in range(12):
        image_id = f"img{i:02d}"
        source = ["siteA", "siteB", "siteC"][i % 3]
        rows.append({"image_id": image_id, "split": "val", "source": source, "n_boxes": i})
        (processed / "images" / "val" / f"{image_id}.jpg").write_bytes(b"jpg")
        if i != 0:  # img00 is a background image without a label file
            (processed / "labels" / "val" / f"{image_id}.txt").write_text("0 .5 .5 .1 .1\n")
    rows.append({"image_id": "trainimg", "split": "train", "source": "siteA", "n_boxes": 3})
    pd.DataFrame(rows).to_csv(processed / "split.csv", index=False)

    split = pd.read_csv(processed / "split.csv", dtype={"image_id": str})
    picked = pick_images(split, 6, seed=1)
    assert picked == pick_images(split, 6, seed=1)  # deterministic
    sources = split.set_index("image_id").loc[picked, "source"]
    assert sources.value_counts().to_dict() == {"siteA": 2, "siteB": 2, "siteC": 2}

    out = tmp_path / "mini"
    chosen = make_subset(processed, out, 12)
    assert len(list((out / "images" / "val").iterdir())) == 12
    assert (out / "labels" / "val" / "img00.txt").read_text() == ""
    mini_split = pd.read_csv(out / "split.csv")
    assert set(mini_split["image_id"]) == set(chosen) and set(mini_split["split"]) == {"val"}
    assert yaml.safe_load((out / "dataset.yaml").read_text())["val"] == "images/val"
    with pytest.raises(ValueError, match="only 12 validation images"):
        make_subset(processed, tmp_path / "too_many", 13)


def test_mlflow_run_has_reproducibility_params_and_artifacts(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)  # tracking_uri() finds no params.yaml -> set it explicitly
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setattr("wheat_mlops.robustness_suite.tracking.tracking_uri", lambda *a, **k: uri)
    (tmp_path / "best.pt").write_bytes(b"fake weights")
    config = _config(tmp_path)
    config["checkpoint"] = "best.pt"
    config["config_files"] = ["missing.yaml"]
    summary = run_suite(config, reuse_outputs=True, log_mlflow=True)
    assert summary["mlflow_run_id"]
    mlflow.set_tracking_uri(uri)
    run = mlflow.get_run(summary["mlflow_run_id"])
    assert run.data.tags["verdict"] == "PASS"
    assert len(run.data.params["checkpoint_sha256"]) == 64
    assert run.data.params["config_sha256.missing.yaml"] == "missing"
    assert run.data.metrics["score.clean_map50_95"] == pytest.approx(0.557)
    artifacts = {
        a.path for a in mlflow.MlflowClient().list_artifacts(run.info.run_id, "robustness_suite")
    }
    assert "robustness_suite/robustness_report.html" in artifacts
