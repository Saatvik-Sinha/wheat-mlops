"""M4 integration: Prometheus gauges from the robustness summary, dashboard, alerts, DVC, k8s."""

import json
from pathlib import Path

import pytest
import yaml

try:
    from fastapi.testclient import TestClient
    from wheat_mlops import api
except (ImportError, RuntimeError) as exc:  # serving extras not installed
    pytest.skip(f"serving dependencies missing: {exc}", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = {
    "run_id": "20261201_120000",
    "finished_at_unix": 1796140800.0,
    "duration_seconds": 1234.5,
    "status": "success",
    "verdict": "WARN",
    "verdict_code": 1,
    "steps": [
        {"name": "benchmark", "status": "success", "seconds": 900.0},
        {"name": "uncertainty", "status": "failed", "seconds": 12.0},
        {"name": "perturbations", "status": "skipped", "seconds": 0.0},
    ],
    "checks": [
        {"name": "clean_accuracy", "status": "pass"},
        {"name": "clean_calibration", "status": "missing"},
    ],
    "scores": {"clean_map50_95": 0.557, "mean_map_retained": 0.88, "bad": None},
    "reference": {"clean_mean_confidence": 0.62, "clean_mean_detections": 43.0},
    "conditions": [
        {
            "corruption": "gaussian_blur",
            "severity": 3,
            "map_retained": 0.85,
            "matched_ratio": 0.9,
            "conf_diff": -0.02,
            "count_diff": -3.5,
        },
        {"corruption": "gaussian_noise", "severity": 5, "map_retained": 0.6},
    ],
    "runs": {"success": 4, "failed": 1},
}


class _Detector:
    def detect(self, image, conf, iou):
        return []


@pytest.fixture()
def summary_path(tmp_path, monkeypatch):
    path = tmp_path / "robustness_summary.json"
    monkeypatch.setattr(api, "ROBUSTNESS_SUMMARY_PATH", str(path))
    return path


@pytest.fixture()
def client():
    return TestClient(api.create_app(detector=_Detector()), raise_server_exceptions=False)


def test_nothing_exported_before_the_first_run(client, summary_path):
    text = client.get("/metrics").text
    assert "wheat_api_robustness_last_run_timestamp_seconds{" not in text
    assert "wheat_api_robustness_gate_verdict{" not in text
    assert client.get("/robustness/summary").status_code == 404


def test_gauges_exported_and_refreshed_on_change(client, summary_path):
    summary_path.write_text(json.dumps(SUMMARY), encoding="utf-8")
    text = client.get("/metrics").text
    run = 'run_id="20261201_120000"'
    assert f"wheat_api_robustness_gate_verdict{{{run}}} 1.0" in text
    assert f"wheat_api_robustness_last_run_success{{{run}}} 1.0" in text
    assert f"wheat_api_robustness_last_run_duration_seconds{{{run}}} 1234.5" in text
    assert 'wheat_api_robustness_runs{status="failed"} 1.0' in text
    assert 'wheat_api_robustness_step_duration_seconds{step="benchmark"} 900.0' in text
    assert 'wheat_api_robustness_step_success{step="uncertainty"} 0.0' in text
    assert 'wheat_api_robustness_step_success{step="perturbations"} -1.0' in text
    assert 'wheat_api_robustness_gate_check_passed{check="clean_calibration"} -1.0' in text
    assert 'wheat_api_robustness_score{score="clean_map50_95"} 0.557' in text
    assert 'score="bad"' not in text  # null scores are skipped
    assert 'wheat_api_robustness_reference{quantity="clean_mean_detections"} 43.0' in text
    assert 'wheat_api_robustness_map_retained{corruption="gaussian_blur",severity="3"} 0.85' in text
    assert "wheat_api_robustness_confidence_shift{" in text
    assert (
        'wheat_api_robustness_detection_count_change{corruption="gaussian_blur",severity="3"} -3.5'
        in text
    )

    newer = {**SUMMARY, "run_id": "20261202_090000", "verdict_code": 2, "conditions": []}
    summary_path.write_text(json.dumps(newer), encoding="utf-8")
    text = client.get("/metrics").text
    assert 'wheat_api_robustness_gate_verdict{run_id="20261202_090000"} 2.0' in text
    assert "20261201_120000" not in text  # the old run's series are gone
    assert "wheat_api_robustness_map_retained{" not in text


def test_corrupt_summary_is_ignored(client, summary_path):
    summary_path.write_text("{not json", encoding="utf-8")
    assert client.get("/metrics").status_code == 200
    assert client.get("/robustness/summary").status_code == 404


def test_summary_endpoint_and_not_counted_as_traffic(client, summary_path):
    summary_path.write_text(json.dumps(SUMMARY), encoding="utf-8")
    body = client.get("/robustness/summary").json()
    assert body["verdict"] == "WARN" and body["runs"]["success"] == 4
    assert 'endpoint="/robustness/summary"' not in client.get("/metrics").text


def test_dashboard_is_valid_embedded_and_uses_known_metrics():
    dashboard = json.loads((ROOT / "monitoring/dashboards/wheat-robustness.json").read_text())
    assert dashboard["uid"] == "wheat-robustness" and dashboard["panels"]
    exprs = [t["expr"] for p in dashboard["panels"] for t in p.get("targets", [])]
    assert exprs and all("wheat_api_" in e for e in exprs)
    # live drift panels compare live API histograms with the M4 clean reference
    assert any("wheat_api_detection_confidence_sum" in e for e in exprs)
    assert any('quantity="clean_mean_confidence"' in e for e in exprs)
    docs = yaml.safe_load_all((ROOT / "monitoring/20-grafana-config.yaml").read_text())
    config = next(d for d in docs if d and d["metadata"]["name"] == "grafana-dashboards")
    assert json.loads(config["data"]["wheat-robustness.json"]) == dashboard
    assert "wheat-stability.json" in config["data"]  # M3 dashboard untouched


def test_robustness_alert_rules():
    docs = yaml.safe_load_all((ROOT / "monitoring/10-prometheus-config.yaml").read_text())
    prom = next(d for d in docs if d and d["metadata"]["name"] == "prometheus-config")
    rules = yaml.safe_load(prom["data"]["alert_rules.yml"])
    alerts = {r["alert"]: r for g in rules["groups"] for r in g["rules"]}
    for name in (
        "WheatRobustnessGateFailed",
        "WheatRobustnessRunFailed",
        "WheatRobustnessRunStale",
        "WheatLiveConfidenceShift",
        "WheatLiveDetectionCountShift",
    ):
        assert name in alerts, name
        assert "wheat_api_robustness_" in alerts[name]["expr"]
    assert "WheatApiHighP95Latency" in alerts  # existing rules kept


def test_dvc_stage_and_mlproject_entry_declared():
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]
    stage = stages["robustness_suite"]
    assert stage["cmd"].startswith("python -m wheat_mlops.robustness_suite run")
    assert "data/stability" in stage["deps"] and "data/perturbed" in stage["deps"]
    assert stage["outs"] == ["data/robustness_suite/latest"]
    entries = yaml.safe_load((ROOT / "MLproject").read_text())["entry_points"]
    assert "robustness_suite" in entries["robustness_suite"]["command"]


def test_k8s_mounts_optional_robustness_summary():
    deployment = yaml.safe_load((ROOT / "k8s/10-deployment.yaml").read_text())
    pod = deployment["spec"]["template"]["spec"]
    container = pod["containers"][0]
    env = {e["name"]: e.get("value") for e in container["env"]}
    assert env["ROBUSTNESS_SUMMARY_PATH"] == "/app/robustness/robustness_summary.json"
    mounts = {m["name"]: m["mountPath"] for m in container["volumeMounts"]}
    assert mounts["robustness-summary"] == "/app/robustness"
    volume = next(v for v in pod["volumes"] if v["name"] == "robustness-summary")
    assert volume["configMap"] == {"name": "wheat-robustness-summary", "optional": True}
