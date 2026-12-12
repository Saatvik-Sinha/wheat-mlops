"""Make a small copy of the prepared dataset (a few validation images) for a quick M4 run.

The mini dataset has the same layout as data/processed (images/val, labels/val, split.csv,
dataset.yaml), so M1-M3 run on it unchanged. Images are picked round-robin over the field
sites (``source``) with a fixed seed, so even a tiny subset covers several domains.

Usage:
    python -m wheat_mlops.robustness_suite.subset --n-images 15
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import pandas as pd
import yaml


def pick_images(split: pd.DataFrame, n_images: int, seed: int = 42) -> list[str]:
    """Deterministic, source-balanced choice of n validation image ids."""
    validation = split.loc[split["split"] == "val"].copy()
    if len(validation) < n_images:
        raise ValueError(f"only {len(validation)} validation images, asked for {n_images}")
    source = validation["source"] if "source" in validation else pd.Series("all", validation.index)
    rng = random.Random(seed)
    groups: dict[str, list[str]] = {}
    for key, ids in validation.groupby(source.fillna("unknown").astype(str))["image_id"]:
        ids = sorted(ids.astype(str))
        rng.shuffle(ids)
        groups[str(key)] = ids
    picked: list[str] = []
    while len(picked) < n_images:
        for key in sorted(groups):
            if groups[key] and len(picked) < n_images:
                picked.append(groups[key].pop())
    return sorted(picked)


def make_subset(
    processed_dir: str | Path, out_dir: str | Path, n_images: int, seed: int = 42
) -> list[str]:
    processed_dir, out_dir = Path(processed_dir), Path(out_dir)
    split = pd.read_csv(processed_dir / "split.csv", dtype={"image_id": str})
    picked = pick_images(split, n_images, seed)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for kind in ("images", "labels"):
        (out_dir / kind / "val").mkdir(parents=True)
    for image_id in picked:
        image = next((processed_dir / "images" / "val").glob(f"{image_id}.*"))
        shutil.copy2(image, out_dir / "images" / "val" / image.name)
        label = processed_dir / "labels" / "val" / f"{image_id}.txt"
        target = out_dir / "labels" / "val" / f"{image_id}.txt"
        if label.is_file():
            shutil.copy2(label, target)
        else:
            target.write_text("", encoding="utf-8")  # background image
    split.loc[split["image_id"].isin(picked)].to_csv(out_dir / "split.csv", index=False)
    spec = {"train": "images/val", "val": "images/val", "nc": 1, "names": {0: "wheat"}}
    (out_dir / "dataset.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--out-dir", default="data/processed_mini")
    parser.add_argument("--n-images", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    picked = make_subset(args.processed_dir, args.out_dir, args.n_images, args.seed)
    print(f"Wrote {len(picked)} validation images to {args.out_dir}: {', '.join(picked)}")


if __name__ == "__main__":
    main()
