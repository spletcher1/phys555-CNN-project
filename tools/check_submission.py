#!/usr/bin/env python3
"""Check that a predictions file meets the contract in ASSIGNMENT.docx.

    uv run python tools/check_submission.py --images <folder> --predictions predictions.csv

Add --labels data/labels.csv when the images are ones you have labels for
(your validation flies, say). The script then also reports accuracy, which is
the quickest way to catch a model whose "male" and "female" are swapped.

The contract: one row per image in the folder, with columns
    filename   the image file name, exactly as it appears in the folder
    p_male     your model's probability that the fly is male, between 0 and 1
    call       M, F, or U (unsure: the robot should look again or set the fly aside)

This script checks the format. It cannot tell you whether the model is any good.
Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path, help="the folder predict.py was run on")
    ap.add_argument("--predictions", required=True, type=Path, help="the CSV that predict.py wrote")
    ap.add_argument("--labels", type=Path, default=None, help="optional labels.csv, to report accuracy on labeled images")
    args = ap.parse_args()

    fails: list[str] = []
    warns: list[str] = []

    if not args.images.is_dir():
        print(f"FAIL  images folder not found: {args.images}")
        return 1
    if not args.predictions.is_file():
        print(f"FAIL  predictions file not found: {args.predictions}")
        return 1
    expected = {p.name for p in args.images.iterdir() if p.suffix.lower() in EXTS}
    if not expected:
        print(f"FAIL  no image files in {args.images}")
        return 1

    with open(args.predictions, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        rows = list(reader)
    for need in ("filename", "p_male", "call"):
        if need not in cols:
            fails.append(f"missing column `{need}` (found: {', '.join(cols) or 'none'}). Column names are lowercase.")
    if fails:
        for f in fails:
            print("FAIL  " + f)
        return 1

    seen: dict[str, dict] = {}
    dupes, bad_p, bad_call, inconsistent, with_path = [], [], [], [], 0
    for r in rows:
        name = (r["filename"] or "").strip()
        if "/" in name or "\\" in name:
            with_path += 1
        if name in seen:
            dupes.append(name)
            continue
        try:
            p = float(r["p_male"])
            if math.isnan(p) or not 0.0 <= p <= 1.0:
                raise ValueError
        except (TypeError, ValueError):
            bad_p.append(name)
            p = None
        call = (r["call"] or "").strip()
        if call not in ("M", "F", "U"):
            bad_call.append(f"{name}: {call!r}")
        elif p is not None and ((call == "M" and p < 0.5) or (call == "F" and p > 0.5)):
            inconsistent.append(name)
        seen[name] = {"p": p, "call": call}

    missing = sorted(expected - set(seen))
    extra = sorted(set(seen) - expected)
    if with_path:
        fails.append(f"{with_path} filename(s) include a folder path; write the bare file name (img_000123.jpg).")
    if missing:
        fails.append(f"{len(missing)} image(s) in the folder have no prediction (e.g. {missing[0]}).")
    if extra:
        fails.append(f"{len(extra)} row(s) name files that are not in the folder (e.g. {extra[0]}).")
    if dupes:
        fails.append(f"{len(dupes)} filename(s) appear more than once (e.g. {dupes[0]}).")
    if bad_p:
        fails.append(f"{len(bad_p)} row(s) have p_male missing, not a number, or outside 0-1 (e.g. {bad_p[0]}).")
    if bad_call:
        fails.append(f"{len(bad_call)} row(s) have a call that is not M, F or U (e.g. {bad_call[0]}).")
    if inconsistent:
        fails.append(f"{len(inconsistent)} row(s) contradict themselves: call M with p_male < 0.5, or call F with p_male > 0.5 "
                     f"(e.g. {inconsistent[0]}).")

    ps = [v["p"] for v in seen.values() if v["p"] is not None]
    calls = [v["call"] for v in seen.values()]
    if ps and max(ps) - min(ps) < 1e-6:
        warns.append("every p_male is identical. Is the model loaded, and are images preprocessed as in training?")
    if ps and all(p in (0.0, 1.0) for p in ps):
        warns.append("every p_male is exactly 0 or 1. Write the probability, not the rounded call.")
    if calls and calls.count("U") == 0:
        warns.append("no image is called U. That is allowed, but check it is a decision and not an omission.")
    if calls and calls.count("U") > 0.5 * len(calls):
        warns.append("more than half the images are called U. A robot built on this would mostly recirculate flies.")

    print(f"Images in folder: {len(expected)}   rows in file: {len(rows)}")
    print(f"Calls: M={calls.count('M')}  F={calls.count('F')}  U={calls.count('U')}"
          + (f"   mean p_male={sum(ps) / len(ps):.3f}" if ps else ""))

    if args.labels and args.labels.is_file():
        with open(args.labels, newline="", encoding="utf-8-sig") as fh:
            truth = {r["filename"]: r["sex"].strip().upper()[:1] for r in csv.DictReader(fh)}
        scored = [(truth[n], v) for n, v in seen.items() if n in truth and v["p"] is not None]
        if scored:
            forced = sum((("M" if v["p"] >= 0.5 else "F") == t) for t, v in scored)
            acc = forced / len(scored)
            print(f"Accuracy on {len(scored)} labeled image(s), forced call at 0.5: {100 * acc:.1f}%")
            if acc < 0.35:
                warns.append("accuracy is far below chance. p_male may actually be the probability of FEMALE.")
        else:
            warns.append("--labels given, but none of these images appear in it.")

    for w in warns:
        print("WARN  " + w)
    for f in fails:
        print("FAIL  " + f)
    if fails:
        print("\nNot ready to submit.")
        return 1
    print("\nPASS  The file meets the format contract." + ("" if not warns else " Read the warnings above."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
