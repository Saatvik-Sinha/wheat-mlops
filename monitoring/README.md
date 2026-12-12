# Monitoring (Part 4: Prometheus & Grafana)

Plain Kubernetes manifests for running Prometheus and Grafana on the local minikube cluster without heavy operators or Helm charts.

---

## Architecture & Resources

- **Namespace**: `wheat-mlops`
- **Memory & Resource Limits**:
  - **Prometheus**: Requests `100m` CPU / `256Mi` Memory; Limits `500m` CPU / `512Mi` Memory.
  - **Grafana**: Requests `100m` CPU / `128Mi` Memory; Limits `500m` CPU / `256Mi` Memory.
- **Storage**: Uses `emptyDir` volumes (no persistent volume claims required).
- **Retention**: TSDB retention set to 2 days (`--storage.tsdb.retention.time=2d`).
- **Images**: Pinned Docker Hub images:
  - `prom/prometheus:v2.51.2`
  - `grafana/grafana:10.4.2`

---

## File Layout

```
monitoring/
├── README.md                           # Documentation, handover details, and metric contract
├── 10-prometheus-config.yaml           # ConfigMap with prometheus.yml & alert_rules.yml
├── 11-prometheus.yaml                  # Prometheus Deployment & ClusterIP Service
├── 20-grafana-config.yaml              # ConfigMaps: datasources, dashboard provider, dashboards
├── 21-grafana.yaml                     # Grafana Deployment & ClusterIP Service
└── dashboards/
    └── wheat-api-overview.json         # Raw Grafana dashboard JSON (Traffic, Latency, Errors, Quality)
```

---

## Exact `kubectl` Commands (Handover for Saatvik / Part 5)

### 1. Apply Monitoring Stack

```bash
kubectl apply -f monitoring/
```

*(Or apply individually in order:)*
```bash
kubectl apply -f monitoring/10-prometheus-config.yaml
kubectl apply -f monitoring/11-prometheus.yaml
kubectl apply -f monitoring/20-grafana-config.yaml
kubectl apply -f monitoring/21-grafana.yaml
```

### 2. Verify Pod & Service Status

```bash
kubectl get pods,svc -n wheat-mlops -l "app in (prometheus, grafana, wheat-api)"
```

### 3. Access UIs Locally via Port-Forward

- **Prometheus**:
  ```bash
  kubectl port-forward -n wheat-mlops svc/prometheus 9090:9090
  ```
  Open: [http://localhost:9090](http://localhost:9090)
  - Targets page: [http://localhost:9090/targets](http://localhost:9090/targets)
    - `prometheus` target will show as **UP**.
    - `wheat-api` target (`wheat-api.wheat-mlops.svc:80/metrics`) will show as **DOWN** until Part 8 API is implemented.
  - Alerts page: [http://localhost:9090/alerts](http://localhost:9090/alerts)

- **Grafana**:
  ```bash
  kubectl port-forward -n wheat-mlops svc/grafana 3000:3000
  ```
  Open: [http://localhost:3000](http://localhost:3000)
  - Anonymous admin access is enabled by default for convenience, or login with `admin` / `admin`.
  - The **Wheat Detection API - Performance & Quality** dashboard is automatically provisioned under the **Wheat Detection** folder.

---

## Services & Ports Summary

| Service Name | Namespace | Type | Port | Target Port | Description |
|---|---|---|---|---|---|
| `prometheus` | `wheat-mlops` | ClusterIP | `9090` | `9090` | Prometheus server & TSDB |
| `grafana` | `wheat-mlops` | ClusterIP | `3000` | `3000` | Grafana visual analytics & dashboards |

---

## Prometheus Scrape Targets & Alert Rules

### Scrape Targets:
1. `prometheus`: `localhost:9090` (Self-scrape, proves operational status).
2. `wheat-api`: `wheat-api.wheat-mlops.svc:80` with path `/metrics` (Shows down until Part 8 backend API provides `/metrics`).

### Alert Rules:
- `WheatApiHighP95Latency`: Triggers when 95th percentile latency exceeds 500ms over 5 minutes.
- `WheatApiHighErrorRate`: Triggers when HTTP error percentage exceeds 5% over 5 minutes.
- `WheatApiDown`: Triggers when the wheat-api endpoint is unreachable for 2 minutes.

---

## Metric Contract for Backend Writer (Part 8)

The backend service (`wheat-api`) is expected to expose a standard Prometheus text endpoint at `/metrics` with the following metrics:

### 1. `wheat_api_requests_total`
- **Type**: Counter
- **Description**: Total number of HTTP requests handled by the API.
- **Labels**:
  - `endpoint`: Request path (e.g., `/predict`, `/health`).
  - `method`: HTTP method (e.g., `POST`, `GET`).
  - `status`: HTTP status code as string (e.g., `"200"`, `"400"`, `"500"`).

### 2. `wheat_api_errors_total`
- **Type**: Counter
- **Description**: Total count of failed or erroneous requests.
- **Labels**:
  - `endpoint`: Request path (e.g., `/predict`).
  - `error_type`: Error classification (e.g., `"bad_input"`, `"inference_failure"`, `"timeout"`, `"internal_error"`).
  - `status`: HTTP status code (e.g., `"422"`, `"500"`).

### 3. `wheat_api_request_duration_seconds`
- **Type**: Histogram
- **Description**: Latency duration of API request processing in seconds.
- **Labels**:
  - `endpoint`: Request path (e.g., `/predict`).
- **Recommended Buckets**:
  `[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]`

### 4. `wheat_api_detections_per_image`
- **Type**: Histogram (or Summary)
- **Description**: Number of wheat heads detected per image by YOLO.
- **Labels**:
  - `model_version`: Identifier/tag of the model checkpoint (e.g., `"yolov8n-0.1.0"`).
- **Recommended Buckets**:
  `[0, 1, 5, 10, 20, 30, 50, 75, 100, 150]`

### 5. `wheat_api_detection_confidence`
- **Type**: Histogram (or Summary)
- **Description**: Confidence scores of detected bounding boxes (0.0 to 1.0).
- **Labels**:
  - `model_version`: Identifier/tag of the model checkpoint.
- **Recommended Buckets**:
  `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]`

### 6. `wheat_api_uncertain_detections_total`
- **Type**: Counter
- **Description**: Total detected boxes with confidence below `0.50`.
- **Labels**:
  - `model_version`: Identifier/tag of the model checkpoint.

---

## Bounding-box stability (M3)

Dashboard `wheat-stability.json` (uid `wheat-stability`, also embedded in the `grafana-dashboards`
ConfigMap) shows how stable the detector's boxes are under image degradation. The data comes from
the offline run `python -m wheat_mlops.stability.metrics`, not from live traffic.

| Metric | Labels | Meaning |
|---|---|---|
| `wheat_api_stability_matched_ratio` | `corruption`, `severity` | share of clean boxes still found (1 = none lost) |
| `wheat_api_stability_mean_iou` | same | mean IoU of matched clean/degraded box pairs |
| `wheat_api_stability_center_disp_px` | same | mean box-centre displacement (px) |
| `wheat_api_stability_abs_count_diff` | same | mean absolute detection-count difference |
| `wheat_api_stability_width_change_pct`, `_height_change_pct` | same | mean absolute size change (%) |
| `wheat_api_stability_conf_diff` | same | mean confidence change |

The API reads `STABILITY_SUMMARY_PATH` (default `data/stability/metrics/condition_summary.csv`) and
re-reads it when it changes. In Kubernetes the file is mounted from the optional ConfigMap
`wheat-stability-summary` (see the main README). Without the file the gauges are simply absent
and the dashboard shows "no stability run". Panels filter on `severity="5"` (the strongest level
generated by M1).

## Automated robustness testing (M4)

`python -m wheat_mlops.robustness_suite run` writes `robustness_summary.json`; the API exports it
on `/metrics` (and as JSON at `GET /robustness/summary`). Run-level series carry a `run_id` label,
so nothing is exported before the first run.

| Metric | Labels | Meaning |
|---|---|---|
| `wheat_api_robustness_last_run_timestamp_seconds` | `run_id` | when the last run finished |
| `wheat_api_robustness_last_run_duration_seconds` | `run_id` | execution time of the last run |
| `wheat_api_robustness_last_run_success` | `run_id` | 1 = no step failed, 0 = a step failed |
| `wheat_api_robustness_gate_verdict` | `run_id` | 0 PASS, 1 WARN, 2 FAIL |
| `wheat_api_robustness_runs` | `status` | number of successful / failed runs so far |
| `wheat_api_robustness_step_duration_seconds` | `step` | time per step (benchmark, uncertainty, ...) |
| `wheat_api_robustness_step_success` | `step` | 1 success, 0 failed, -1 skipped |
| `wheat_api_robustness_gate_check_passed` | `check` | 1 pass, 0 fail, -1 metric missing |
| `wheat_api_robustness_score` | `score` | aggregate scores (`clean_map50_95`, `mean_map_retained`, `worst_ece`, ...) |
| `wheat_api_robustness_reference` | `quantity` | clean-image `clean_mean_confidence`, `clean_mean_detections` |
| `wheat_api_robustness_map_retained` | `corruption`, `severity` | share of clean mAP kept |
| `wheat_api_robustness_matched_ratio` | same | share of clean boxes still found |
| `wheat_api_robustness_confidence_shift` | same | mean confidence change vs clean |
| `wheat_api_robustness_detection_count_change` | same | mean detection count change vs clean |

Alert rules (group `wheat_robustness_alerts`): `WheatRobustnessGateFailed` (verdict FAIL),
`WheatRobustnessRunFailed` (a step failed), `WheatRobustnessRunStale` (no run for 7 days),
`WheatLiveConfidenceShift` (live mean confidence differs from the clean reference by more than
0.15 for 15 min) and `WheatLiveDetectionCountShift` (live detections per image differ by more
than 30%). The live checks need no new API metric: they compare the existing confidence and
detection histograms with `wheat_api_robustness_reference`.
