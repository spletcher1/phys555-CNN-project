#!/usr/bin/env python3
"""Pre-class check: is this laptop ready for Session 1?

    uv run python tools/check_setup.py

It checks the Python version, the packages you need, the data folder, and how
fast this machine trains a small CNN. Fix every FAIL before class. A WARN is
worth reading but will not stop you.
"""
from __future__ import annotations

import csv
import importlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
fails = warns = 0


def ok(msg: str) -> None:
    print("PASS  " + msg)


def warn(msg: str) -> None:
    global warns
    warns += 1
    print("WARN  " + msg)


def fail(msg: str) -> None:
    global fails
    fails += 1
    print("FAIL  " + msg)


def check_python() -> None:
    v = sys.version_info
    if v >= (3, 11):
        ok(f"Python {v.major}.{v.minor}.{v.micro}")
    else:
        fail(f"Python {v.major}.{v.minor} found; the project needs 3.11 or newer. Run this with `uv run`.")


def check_packages() -> bool:
    base = [("numpy", "numpy"), ("pandas", "pandas"), ("matplotlib", "matplotlib"), ("PIL", "pillow"), ("ipykernel", "ipykernel")]
    extra = [("torch", "torch"), ("torchvision", "torchvision"), ("sklearn", "scikit-learn")]
    for mod, pkg in base:
        try:
            m = importlib.import_module(mod)
            ok(f"{pkg} {getattr(m, '__version__', '')}".strip())
        except ImportError:
            fail(f"{pkg} is missing. Run `uv sync` in the project folder.")
    have_torch = True
    for mod, pkg in extra:
        try:
            m = importlib.import_module(mod)
            ok(f"{pkg} {getattr(m, '__version__', '')}".strip())
        except ImportError:
            fail(f"{pkg} is missing. Add it now, not in class: `uv add {pkg}`")
            have_torch = have_torch and mod == "sklearn"
    for mod in ("flysort", "coursekit"):
        try:
            importlib.import_module(mod)
            ok(f"the project package `{mod}` imports")
        except ImportError:
            fail(f"cannot import `{mod}`. Run `uv sync` from the project folder (the one with pyproject.toml).")
    return have_torch


def check_data() -> None:
    labels = ROOT / "data" / "labels.csv"
    images = ROOT / "data" / "images"
    if not labels.is_file() or not images.is_dir():
        fail("data not found. Unpack the course dataset so that data/labels.csv and data/images/ exist.")
        return
    with open(labels, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    need = {"filename", "sex", "fly_id"}
    if not rows or not need <= set(rows[0]):
        fail(f"data/labels.csv should have columns {sorted(need)}; found {list(rows[0]) if rows else 'no rows'}.")
        return
    missing = [r["filename"] for r in rows if not (images / r["filename"]).is_file()]
    if missing:
        fail(f"{len(missing)} image(s) listed in labels.csv are not in data/images/ (e.g. {missing[0]}).")
    else:
        n_m = sum(r["sex"] == "M" for r in rows)
        n_f = sum(r["sex"] == "F" for r in rows)
        ok(f"data: {len(rows)} images ({n_m} male, {n_f} female) of {len({r['fly_id'] for r in rows})} flies")


def check_speed() -> None:
    import torch
    from torch import nn

    if torch.cuda.is_available():
        device, name = torch.device("cuda"), f"GPU ({torch.cuda.get_device_name(0)})"
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device, name = torch.device("mps"), "Apple GPU (mps)"
    else:
        device, name = torch.device("cpu"), f"CPU ({torch.get_num_threads()} threads)"
    ok(f"PyTorch will train on: {name}")

    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 2),
    ).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    x = torch.randn(32, 3, 128, 128, device=device)
    y = torch.randint(0, 2, (32,), device=device)
    for _ in range(2):  # warm-up
        opt.zero_grad(); nn.functional.cross_entropy(net(x), y).backward(); opt.step()
    steps, t0 = 6, time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(); nn.functional.cross_entropy(net(x), y).backward(); opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    rate = steps * 32 / (time.perf_counter() - t0)
    per_epoch = 2000 / rate
    msg = (f"small CNN, 128x128 images: about {rate:.0f} images/s, so roughly {per_epoch:.0f} s per pass over 2,000 "
           "images (model arithmetic only; reading images from disk adds time)")
    if per_epoch > 120:
        warn(msg + ". That is slow. Plan on smaller images or fewer epochs, or ask about a GPU option.")
    else:
        ok(msg)


def main() -> int:
    print(f"Project folder: {ROOT}\n")
    check_python()
    have_torch = check_packages()
    check_data()
    if have_torch:
        try:
            check_speed()
        except Exception as exc:  # keep going: the rest of the report is still useful
            warn(f"speed test did not run ({exc.__class__.__name__}: {exc})")
    print()
    if fails:
        print(f"{fails} FAIL, {warns} WARN. Fix the FAIL lines before Session 1; bring anything you cannot fix to office hours.")
        return 1
    print(f"Ready for Session 1 ({warns} WARN).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
