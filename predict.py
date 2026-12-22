#!/usr/bin/env python3
"""The prediction contract (E10). Supplied by the course; you should not need to edit it.

    uv run python predict.py --images <folder> --out predictions.csv

It hands every image in the folder to your flysort.predict_images(),
using your frozen model, then applies your routine-sorting thresholds and
writes one row per image:

    filename,p_male,call        call is M, F or U (unsure)

Two files must exist first. Notebook 02 writes models/final_model.pt.
Notebook 03 writes models/thresholds.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

import flysort

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "final_model.pt"
THRESHOLDS = ROOT / "models" / "thresholds.json"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", required=True, type=Path, help="folder of fly images")
    parser.add_argument("--out", required=True, type=Path, help="where to write the predictions CSV")
    args = parser.parse_args()

    if not MODEL.is_file():
        print(f"No model at {MODEL}. Run notebook 02 to the end first.")
        return 1
    if not THRESHOLDS.is_file():
        print(f"No thresholds at {THRESHOLDS}. Run notebook 03 to the end first.")
        return 1
    routine = json.loads(THRESHOLDS.read_text())["routine"]
    low, high = float(routine["low"]), float(routine["high"])

    filenames = sorted(p.name for p in args.images.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not filenames:
        print(f"No images found in {args.images}.")
        return 1

    table = flysort.predict_images(str(MODEL), filenames, str(args.images))[["filename", "p_male"]]

    def call(p: float) -> str:
        if p >= high:
            return "M"
        if low == high or p <= low:
            return "F"
        return "U"

    table["call"] = [call(p) for p in table["p_male"]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6f")
    counts = table["call"].value_counts()
    print(f"Wrote {len(table)} predictions to {args.out}  "
          f"(M={counts.get('M', 0)}, F={counts.get('F', 0)}, U={counts.get('U', 0)}; thresholds low={low}, high={high})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
