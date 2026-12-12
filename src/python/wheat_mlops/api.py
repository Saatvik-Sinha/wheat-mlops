"""FastAPI inference service for wheat head detection.

Standalone on purpose: it imports nothing from the rest of the package.

Run:  uvicorn wheat_mlops.api:app --host 0.0.0.0 --port 8000
Env:  MODEL_PATH         default /app/models/best.pt
      MODEL_VERSION      label used in /health and the Prometheus metrics
      MLFLOW_TRACKING_URI MLflow tracking server URI (default sqlite:///mlflow.db)
      MLFLOW_EXPERIMENT_NAME experiment used for API prediction traces
      NGROK_AUTHTOKEN      enable a public ngrok endpoint when set
      NGROK_DOMAIN         optional reserved ngrok domain
      IMGSZ              inference size, default 640 (match training)
      INFERENCE_THREADS  torch CPU threads, default 2
      CORS_ORIGINS       comma-separated origins, default "*"
      MAX_UPLOAD_MB      default 10
      STABILITY_SUMMARY_PATH  M3 condition_summary.csv exported as wheat_api_stability_* gauges
      ROBUSTNESS_SUMMARY_PATH M4 robustness_summary.json exported as wheat_api_robustness_* gauges
      UNCERTAINTY_SUMMARY_PATH path to offline uncertainty summary JSON

Endpoints: POST /predict, GET /health, GET /metrics (Prometheus),
           GET /uncertainty/summary, GET /docs.
Metric names and labels follow the contract in monitoring/README.md.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    ProcessCollector,
    generate_latest,
)
from pydantic import BaseModel

LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
DETECTION_BUCKETS = (0, 1, 5, 10, 20, 30, 50, 75, 100, 150)
CONFIDENCE_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)
UNTRACKED_PATHS = {
    "/metrics",
    "/health",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/uncertainty/summary",
    "/stability/summary",
    "/robustness/summary",
}
MAX_PIXELS = 25_000_000
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT_NAME", "wheat-api")
# M3 bounding-box stability, written by `python -m wheat_mlops.stability.metrics`.
STABILITY_SUMMARY_PATH = os.getenv(
    "STABILITY_SUMMARY_PATH", "data/stability/metrics/condition_summary.csv"
)
# metric column in condition_summary.csv -> Prometheus help text
STABILITY_METRICS = {
    "matched_ratio": "Share of clean-image boxes still detected under degradation",
    "mean_iou": "Mean IoU between matched clean and degraded boxes",
    "center_disp_px": "Mean displacement of matched box centres in pixels",
    "abs_count_diff": "Mean absolute difference in detection count vs the clean image",
    "width_change_pct": "Mean absolute width change of matched boxes in percent",
    "height_change_pct": "Mean absolute height change of matched boxes in percent",
    "conf_diff": "Mean change in detection confidence vs the clean image",
}


# M4 automated robustness testing, written by `python -m wheat_mlops.robustness_suite run`.
ROBUSTNESS_SUMMARY_PATH = os.getenv(
    "ROBUSTNESS_SUMMARY_PATH", "data/robustness_suite/latest/robustness_summary.json"
)
# per-condition field in robustness_summary.json -> (metric name, Prometheus help text)
ROBUSTNESS_CONDITION_METRICS = {
    "map_retained": ("map_retained", "Share of clean mAP@0.5:0.95 kept under degradation"),
    "matched_ratio": ("matched_ratio", "Share of clean-image boxes still found (M3)"),
    "conf_diff": ("confidence_shift", "Mean detection confidence change vs the clean image"),
    "count_diff": ("detection_count_change", "Mean detection count change vs the clean image"),
}
STEP_STATES = {"success": 1.0, "failed": 0.0, "skipped": -1.0}
CHECK_STATES = {"pass": 1.0, "fail": 0.0, "missing": -1.0}


def load_robustness_summary(path: str | Path) -> dict:
    """The M4 summary JSON, or {} if it is missing or unreadable."""
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _finite(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def load_condition_summary(path: str | Path) -> list[dict]:
    """Rows of the stability summary (``corruption``, ``severity``, metrics); [] if missing.

    Missing or NaN values are left out of a row.
    """
    path = Path(path)
    if not path.is_file():
        return []
    rows: list[dict] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row: dict = {"corruption": raw["corruption"], "severity": int(float(raw["severity"]))}
            for metric in STABILITY_METRICS:
                try:
                    value = float(raw.get(metric, ""))
                except ValueError:
                    continue
                if math.isfinite(value):
                    row[metric] = value
            rows.append(row)
    return rows


class ApiError(Exception):
    def __init__(self, status: int, error_type: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.error_type = error_type
        self.detail = detail


class Detection(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


class PredictResponse(BaseModel):
    count: int
    mean_confidence: float | None
    detections: list[Detection]
    image_width: int
    image_height: int
    inference_ms: float
    model_version: str


class Metrics:
    """All Prometheus metrics, on a private registry (so tests can build many apps)."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        ProcessCollector(registry=self.registry)  # process_resident_memory_bytes etc.
        self.requests = Counter(
            "wheat_api_requests_total",
            "HTTP requests",
            ["endpoint", "method", "status"],
            registry=self.registry,
        )
        self.errors = Counter(
            "wheat_api_errors_total",
            "Failed HTTP requests",
            ["endpoint", "error_type", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "wheat_api_request_duration_seconds",
            "Request duration",
            ["endpoint"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.detections = Histogram(
            "wheat_api_detections_per_image",
            "Wheat heads detected per image",
            ["model_version"],
            buckets=DETECTION_BUCKETS,
            registry=self.registry,
        )
        self.confidence = Histogram(
            "wheat_api_detection_confidence",
            "Confidence of each detected box",
            ["model_version"],
            buckets=CONFIDENCE_BUCKETS,
            registry=self.registry,
        )
        self.uncertain_detections = Counter(
            "wheat_api_uncertain_detections_total",
            "Total detected boxes with low confidence / high uncertainty",
            ["model_version"],
            registry=self.registry,
        )
        # M3: bounding-box stability per degradation, exported from the offline stability run.
        self.stability = {
            metric: Gauge(
                f"wheat_api_stability_{metric}",
                help_text,
                ["corruption", "severity"],
                registry=self.registry,
            )
            for metric, help_text in STABILITY_METRICS.items()
        }
        self._stability_stamp: tuple | None = None
        # M4: automated robustness testing, exported from the latest robustness_summary.json.
        # Run-level gauges carry a run_id label so that nothing is exported before the first
        # run (an unlabeled gauge would report 0, e.g. a 1970 "last run" timestamp).
        rob = "wheat_api_robustness_"
        reg = self.registry
        self.rob_last_run = Gauge(
            rob + "last_run_timestamp_seconds",
            "When the last robustness run finished",
            ["run_id"],
            registry=reg,
        )
        self.rob_duration = Gauge(
            rob + "last_run_duration_seconds",
            "Execution time of the last robustness run",
            ["run_id"],
            registry=reg,
        )
        self.rob_success = Gauge(
            rob + "last_run_success",
            "1 if the last robustness run had no failed step, else 0",
            ["run_id"],
            registry=reg,
        )
        self.rob_verdict = Gauge(
            rob + "gate_verdict",
            "Deployment gate of the last run: 0 PASS, 1 WARN, 2 FAIL",
            ["run_id"],
            registry=reg,
        )
        self.rob_runs = Gauge(
            rob + "runs",
            "Robustness runs so far, by outcome (from the run history)",
            ["status"],
            registry=reg,
        )
        self.rob_step_seconds = Gauge(
            rob + "step_duration_seconds",
            "Execution time of each step in the last run",
            ["step"],
            registry=reg,
        )
        self.rob_step_state = Gauge(
            rob + "step_success",
            "Step outcome in the last run: 1 success, 0 failed, -1 skipped",
            ["step"],
            registry=reg,
        )
        self.rob_check = Gauge(
            rob + "gate_check_passed",
            "Gate check in the last run: 1 pass, 0 fail, -1 missing",
            ["check"],
            registry=reg,
        )
        self.rob_score = Gauge(
            rob + "score", "Aggregate robustness score of the last run", ["score"], registry=reg
        )
        self.rob_reference = Gauge(
            rob + "reference",
            "Clean-image reference values for live drift checks (mean confidence, detections)",
            ["quantity"],
            registry=reg,
        )
        self.rob_condition = {
            field: Gauge(rob + name, help_text, ["corruption", "severity"], registry=reg)
            for field, (name, help_text) in ROBUSTNESS_CONDITION_METRICS.items()
        }
        self._robustness_stamp: tuple | None = None

    def refresh_robustness(self, path: str | Path) -> None:
        """Re-read the M4 summary when the file changed (cheap, called per scrape)."""
        path = Path(path)
        stamp = (path.stat().st_mtime_ns, path.stat().st_size) if path.is_file() else None
        if stamp == self._robustness_stamp:
            return
        self._robustness_stamp = stamp
        gauges = [
            self.rob_last_run,
            self.rob_duration,
            self.rob_success,
            self.rob_verdict,
            self.rob_runs,
            self.rob_step_seconds,
            self.rob_step_state,
            self.rob_check,
            self.rob_score,
            self.rob_reference,
            *self.rob_condition.values(),
        ]
        for gauge in gauges:
            gauge.clear()  # drop series of the previous run
        summary = load_robustness_summary(path)
        if not summary:
            return
        run_id = str(summary.get("run_id", "unknown"))
        for gauge, value in (
            (self.rob_last_run, summary.get("finished_at_unix")),
            (self.rob_duration, summary.get("duration_seconds")),
            (self.rob_success, 1.0 if summary.get("status") == "success" else 0.0),
            (self.rob_verdict, summary.get("verdict_code")),
        ):
            if _finite(value) is not None:
                gauge.labels(run_id).set(_finite(value))
        for status, count in (summary.get("runs") or {}).items():
            if _finite(count) is not None:
                self.rob_runs.labels(status).set(_finite(count))
        for step in summary.get("steps") or []:
            self.rob_step_state.labels(step["name"]).set(STEP_STATES.get(step["status"], 0.0))
            if _finite(step.get("seconds")) is not None:
                self.rob_step_seconds.labels(step["name"]).set(_finite(step["seconds"]))
        for check in summary.get("checks") or []:
            self.rob_check.labels(check["name"]).set(CHECK_STATES.get(check["status"], 0.0))
        for name, value in (summary.get("scores") or {}).items():
            if _finite(value) is not None:
                self.rob_score.labels(name).set(_finite(value))
        for name, value in (summary.get("reference") or {}).items():
            if _finite(value) is not None:
                self.rob_reference.labels(name).set(_finite(value))
        for row in summary.get("conditions") or []:
            for field, gauge in self.rob_condition.items():
                if _finite(row.get(field)) is not None:
                    gauge.labels(row["corruption"], str(row["severity"])).set(_finite(row[field]))

    def refresh_stability(self, path: str | Path) -> None:
        """Re-read the stability summary when the file changed (cheap, called per scrape)."""
        path = Path(path)
        stamp = (path.stat().st_mtime_ns, path.stat().st_size) if path.is_file() else None
        if stamp == self._stability_stamp:
            return
        self._stability_stamp = stamp
        for gauge in self.stability.values():
            gauge.clear()  # drop series of conditions that no longer exist
        for row in load_condition_summary(path):
            for metric, gauge in self.stability.items():
                if metric in row:
                    gauge.labels(row["corruption"], str(row["severity"])).set(row[metric])


class YoloDetector:
    """Thin wrapper around an Ultralytics model (the only place that knows its API)."""

    def __init__(self, model, imgsz: int = 640) -> None:
        self.model = model
        self.imgsz = imgsz
        self._lock = threading.Lock()  # one prediction at a time; the model is not thread-safe

    @classmethod
    def from_env(cls) -> YoloDetector:
        import torch  # heavy imports only when really loading a model
        from ultralytics import YOLO

        path = Path(os.getenv("MODEL_PATH", "/app/models/best.pt"))
        print("Model Path", path)
        if not path.is_file():
            raise FileNotFoundError(f"model file not found: {path}")
        torch.set_num_threads(int(os.getenv("INFERENCE_THREADS", "2")))
        imgsz = int(os.getenv("IMGSZ", "640"))
        detector = cls(YOLO(str(path)), imgsz=imgsz)
        detector.detect(Image.new("RGB", (imgsz, imgsz)), 0.25, 0.7)  # warm-up
        return detector

    def detect(self, image: Image.Image, conf: float, iou: float) -> list[tuple]:
        """Return a list of (x1, y1, x2, y2, score) in the coordinates of ``image``."""
        with self._lock:
            print("Predict Called")
            result = self.model.predict(
                image, imgsz=self.imgsz, device="cpu", verbose=False, conf=conf, iou=iou
            )[0]
        xyxy = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        return [
            (float(x1), float(y1), float(x2), float(y2), float(s))
            for (x1, y1, x2, y2), s in zip(xyxy, scores, strict=True)
        ]


def _decode_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_PIXELS:
            raise ApiError(400, "image_too_large", "image has too many pixels")
        image.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ApiError(400, "invalid_image", "the uploaded file is not a readable image") from exc
    # Apply the EXIF rotation, so box coordinates match what a browser shows.
    return ImageOps.exif_transpose(image).convert("RGB")


def start_ngrok() -> tuple[str, object] | None:
    """Open an ngrok tunnel to this server if NGROK_AUTHTOKEN is set. Never fails the API."""
    token = os.getenv("NGROK_AUTHTOKEN")
    if not token:
        return None
    try:
        from pyngrok import ngrok
        from pyngrok.conf import PyngrokConfig

        # /tmp is writable for the non-root container user; pyngrok downloads the binary there.
        config = PyngrokConfig(auth_token=token, config_version="3")
        domain = os.getenv("NGROK_DOMAIN")
        port = int(os.getenv("PORT", "8000"))
        options = {"upstream": {"url": f"http://localhost:{port}"}}
        if domain:
            options["url"] = f"https://{domain}"
        url = ngrok.connect(pyngrok_config=config, **options).public_url
        print(f"ngrok tunnel open: {url}")
        return url, config
    except Exception as exc:  # noqa: BLE001 - the API must keep running without the tunnel
        print(f"WARNING: ngrok did not start: {exc}")
        return None


def stop_ngrok(tunnel: tuple[str, object] | None) -> None:
    if tunnel:
        from pyngrok import ngrok

        ngrok.kill(pyngrok_config=tunnel[1])


def create_app(detector: YoloDetector | None = None) -> FastAPI:
    # Use the same MLflow backend as the UI. For an API running in another
    # container, set MLFLOW_TRACKING_URI to a reachable MLflow tracking server.
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    metrics = Metrics()
    model_version = os.getenv("MODEL_VERSION", "unversioned")
    # Initialize labeled counter at 0.0 so Prometheus/Grafana sees the series at startup.
    metrics.uncertain_detections.labels(model_version)
    max_bytes = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.detector is None:
            app.state.detector = YoloDetector.from_env()  # fails fast if the model is missing
        tunnel = start_ngrok()
        try:
            yield
        finally:
            stop_ngrok(tunnel)

    app = FastAPI(title="Wheat Detection API", version="1.0", lifespan=lifespan)
    app.state.detector = detector

    @app.exception_handler(ApiError)
    async def api_error_handler(request: Request, exc: ApiError):
        request.state.error_type = exc.error_type
        return JSONResponse(
            {"detail": exc.detail, "error_type": exc.error_type}, status_code=exc.status
        )

    @app.middleware("http")
    async def track(request: Request, call_next):
        if request.url.path in UNTRACKED_PATHS:
            return await call_next(request)
        start = time.perf_counter()
        status, error_type = 500, "internal"  # what we record if an exception escapes
        try:
            response = await call_next(request)
            status = response.status_code
            default = "client_error" if status < 500 else "server_error"
            error_type = getattr(request.state, "error_type", default)
            return response
        finally:
            endpoint = getattr(request.scope.get("route"), "path", "unmatched")
            metrics.requests.labels(endpoint, request.method, str(status)).inc()
            metrics.latency.labels(endpoint).observe(time.perf_counter() - start)
            if status >= 400:
                metrics.errors.labels(endpoint, error_type, str(status)).inc()

    # Added after the tracking middleware, so CORS is the outermost layer.
    origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health():
        if app.state.detector is None:
            return JSONResponse({"status": "loading", "model_loaded": False}, status_code=503)
        return {"status": "ok", "model_loaded": True, "model_version": model_version}

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics():
        metrics.refresh_stability(STABILITY_SUMMARY_PATH)
        metrics.refresh_robustness(ROBUSTNESS_SUMMARY_PATH)
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/predict", response_model=PredictResponse)
    def predict(
        request: Request,
        file: Annotated[UploadFile, File()],
        conf: Annotated[float, Query(ge=0.01, le=0.99)] = 0.25,
        iou: Annotated[float, Query(ge=0.1, le=0.95)] = 0.7,
    ):
        # Do not record the uploaded image or request object in MLflow. The trace
        # contains only safe request metadata, inference timing, and result summary.
        with mlflow.start_span("wheat.predict", span_type="CHAIN") as trace:
            trace.set_inputs({"confidence_threshold": conf, "iou_threshold": iou})
            active = request.app.state.detector
            if active is None:
                raise ApiError(503, "model_unavailable", "the model is not loaded yet")
            data = file.file.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ApiError(
                    413, "file_too_large", f"file is larger than {max_bytes // 2**20} MB"
                )

            with mlflow.start_span("decode_image", span_type="PARSER") as decode_span:
                image = _decode_image(data)
                decode_span.set_inputs({"content_length": len(data)})
                decode_span.set_outputs({"image_width": image.width, "image_height": image.height})

            with mlflow.start_span("yolo_inference", span_type="TOOL") as inference_span:
                inference_span.set_inputs(
                    {
                        "model_version": model_version,
                        "confidence_threshold": conf,
                        "iou_threshold": iou,
                    }
                )
                start = time.perf_counter()
                boxes = active.detect(image, conf, iou)
                inference_ms = (time.perf_counter() - start) * 1000
                inference_span.set_outputs(
                    {"detection_count": len(boxes), "inference_ms": round(inference_ms, 1)}
                )

            scores = [b[4] for b in boxes]
            metrics.detections.labels(model_version).observe(len(boxes))
            for score in scores:
                metrics.confidence.labels(model_version).observe(score)
                if score < 0.5:
                    metrics.uncertain_detections.labels(model_version).inc()
            result = PredictResponse(
                count=len(boxes),
                mean_confidence=sum(scores) / len(scores) if scores else None,
                detections=[
                    Detection(x1=b[0], y1=b[1], x2=b[2], y2=b[3], confidence=b[4]) for b in boxes
                ],
                image_width=image.width,
                image_height=image.height,
                inference_ms=round(inference_ms, 1),
                model_version=model_version,
            )
            trace.set_outputs(
                {
                    "detection_count": result.count,
                    "inference_ms": result.inference_ms,
                    "model_version": result.model_version,
                }
            )
            return result

    @app.get("/uncertainty/summary")
    def uncertainty_summary():
        summary_path = Path(
            os.getenv(
                "UNCERTAINTY_SUMMARY_PATH",
                "data/working/uncertainty/uncertainty_summary.json",
            )
        )
        if summary_path.is_file():
            import json

            return JSONResponse(json.loads(summary_path.read_text(encoding="utf-8")))
        return JSONResponse({"status": "no_uncertainty_run_yet"}, status_code=404)

    @app.get("/stability/summary")
    def stability_summary():
        rows = load_condition_summary(STABILITY_SUMMARY_PATH)
        if not rows:
            return JSONResponse({"status": "no_stability_run_yet"}, status_code=404)
        return JSONResponse({"conditions": rows})

    @app.get("/robustness/summary")
    def robustness_summary():
        summary = load_robustness_summary(ROBUSTNESS_SUMMARY_PATH)
        if not summary:
            return JSONResponse({"status": "no_robustness_run_yet"}, status_code=404)
        return JSONResponse(summary)

    return app


app = create_app()
