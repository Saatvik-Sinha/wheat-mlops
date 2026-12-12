"""Stream live prediction traffic to the Wheat Detection API for Grafana demos.

Sends real images from data/processed/images/val (or any folder) to POST /predict
at a steady interval so Prometheus scrapes live request rate, latency, detections,
confidence, and uncertainty metrics in Grafana.

Usage:
    python scripts/simulate_traffic.py
    python scripts/simulate_traffic.py --url http://localhost:8000 --interval 1.0 --conf 0.10
    python scripts/simulate_traffic.py --count 20 --drift
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live traffic generator for Wheat Detection API")
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="Base URL of the Wheat Detection API (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--images-dir",
        default="data/processed/images/val",
        help="Directory containing .jpg/.png field images",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.5,
        help="Seconds to sleep between requests (default: 1.5)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.10,
        help="Confidence threshold query param (default: 0.10 to capture uncertain boxes < 0.50)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.70,
        help="NMS IoU threshold query param (default: 0.70)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=0,
        help="Total requests to send (0 = run continuously until Ctrl+C)",
    )
    parser.add_argument(
        "--drift",
        action="store_true",
        help="Apply periodic blur/haze perturbations (requires Pillow) to vary uncertainty ratio",
    )
    parser.add_argument(
        "--include-errors",
        action="store_true",
        help="Send occasional invalid payloads (~1 in 15) to exercise error rate panels",
    )
    return parser.parse_args()


def _maybe_degrade(image_bytes: bytes, step: int) -> tuple[bytes, str]:
    """Optionally apply synthetic field blur/haze on every 2nd/3rd request."""
    mode = ("clean", "mild_blur", "haze")[step % 3]
    if mode == "clean":
        return image_bytes, "clean"
    try:
        from PIL import Image, ImageEnhance, ImageFilter
    except ImportError:
        return image_bytes, "clean"

    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        if mode == "mild_blur":
            out = rgb.filter(ImageFilter.GaussianBlur(radius=2.0))
        else:
            out = ImageEnhance.Contrast(rgb).enhance(0.65)
            out = ImageEnhance.Brightness(out).enhance(1.15)
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=85)
        return buf.getvalue(), mode


def post_multipart_image(
    url: str, filename: str, payload: bytes, timeout: float = 30.0
) -> tuple[int, dict]:
    boundary = f"----WheatBoundary{uuid.uuid4().hex}"
    body = (
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n"
        ).encode("utf-8")
        + payload
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"detail": raw}


def wait_for_health(base_url: str, retries: int = 10, delay: float = 2.0) -> bool:
    health_url = f"{base_url.rstrip('/')}/health"
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(health_url, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if resp.status == 200 and data.get("model_loaded"):
                    print(f"[health] API ready ({data})")
                    return True
        except Exception as exc:  # noqa: BLE001
            print(f"[health] Waiting for {health_url} ({attempt}/{retries}): {exc}")
        time.sleep(delay)
    return False


def main() -> int:
    args = parse_args()
    images_dir = Path(args.images_dir)
    if not images_dir.is_dir():
        images_dir = Path("data/processed/images/train")
    images = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not images:
        print(f"No images found in {images_dir}", file=sys.stderr)
        return 1

    if not wait_for_health(args.url):
        print(f"API at {args.url} did not become healthy.", file=sys.stderr)
        return 1

    predict_url = f"{args.url.rstrip('/')}/predict?conf={args.conf}&iou={args.iou}"
    print(
        f"Streaming live predictions from {len(images)} images -> {predict_url} "
        f"(interval={args.interval}s, drift={args.drift})"
    )

    step = 0
    try:
        while args.count == 0 or step < args.count:
            step += 1
            img_path = random.choice(images)
            condition = "clean"

            if args.include_errors and step % 15 == 0:
                payload = b"not-a-valid-image"
                filename = "corrupt.jpg"
                condition = "invalid_payload"
            else:
                payload = img_path.read_bytes()
                filename = img_path.name
                if args.drift:
                    payload, condition = _maybe_degrade(payload, step)

            t0 = time.perf_counter()
            status, body = post_multipart_image(predict_url, filename, payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            ts = time.strftime("%H:%M:%S")

            if status == 200:
                detections = body.get("detections", [])
                uncertain = sum(1 for d in detections if d.get("confidence", 1.0) < 0.5)
                mean_conf = body.get("mean_confidence")
                mean_str = f"{mean_conf:.3f}" if mean_conf is not None else "n/a"
                print(
                    f"[{ts}] #{step:03d} {filename} ({condition}) -> 200 | "
                    f"boxes={body.get('count', 0)} uncertain={uncertain} "
                    f"mean_conf={mean_str} api_ms={body.get('inference_ms')} "
                    f"total_ms={elapsed_ms:.0f}"
                )
            else:
                print(
                    f"[{ts}] #{step:03d} {filename} ({condition}) -> {status} | "
                    f"error={body.get('error_type', body.get('detail'))}"
                )

            if args.count == 0 or step < args.count:
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped live traffic stream.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
