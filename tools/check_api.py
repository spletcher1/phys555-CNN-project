#!/usr/bin/env python3
"""Does your `flysort` package match API_CONTRACT.md?

    uv run python tools/check_api.py            # names and parameters only (instant)
    uv run python tools/check_api.py --smoke    # also run every function once on 32 images (about a minute)

The smoke run trains for one epoch on 16 images, so the numbers it produces mean
nothing. It checks only that each function runs and returns the right shape of
thing. It never opens the test split: it confirms that final_test_predictions
refuses to run without its flag, and stops there.

This is a check Claude Code is allowed to run.
"""
from __future__ import annotations

import argparse
import inspect
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONTRACT = {
    "make_split": ["labels", "seed", "val_fraction", "test_fraction"],
    "simple_baseline": ["manifest", "data_dir"],
    "default_config": [],
    "describe_model": ["config"],
    "train_model": ["manifest", "config", "seed", "shuffle_labels", "max_train_images", "train_fraction", "save_as", "data_dir"],
    "predict_images": ["model_path", "filenames", "image_dir"],
    "final_test_predictions": ["model_path", "manifest", "i_have_frozen_the_model", "data_dir"],
    "evaluate": ["predictions", "threshold"],
    "confidence_interval": ["predictions", "metric", "level", "n_boot", "seed"],
    "roc_points": ["predictions"],
    "coverage_curve": ["predictions"],
    "sorting_outcome": ["predictions", "low", "high"],
}

problems = 0


def ok(msg: str) -> None:
    print("PASS  " + msg)


def bad(msg: str) -> None:
    global problems
    problems += 1
    print("FAIL  " + msg)


def need_columns(table, columns, what) -> bool:
    import pandas as pd

    if not isinstance(table, pd.DataFrame):
        bad(f"{what} should be a pandas DataFrame, got {type(table).__name__}")
        return False
    missing = [c for c in columns if c not in table.columns]
    if missing:
        bad(f"{what} is missing column(s) {missing}; it has {list(table.columns)}")
        return False
    return True


def need_keys(d, keys, what) -> bool:
    if not isinstance(d, dict):
        bad(f"{what} should be a dictionary, got {type(d).__name__}")
        return False
    missing = [k for k in keys if k not in d]
    if missing:
        bad(f"{what} is missing key(s) {missing}; it has {list(d)}")
        return False
    return True


def check_names():
    try:
        import flysort
    except Exception as exc:
        bad(f"cannot import flysort ({exc.__class__.__name__}: {exc}). Run `uv sync`, and check src/flysort/__init__.py.")
        return None
    for name, params in CONTRACT.items():
        fn = getattr(flysort, name, None)
        if fn is None:
            bad(f"flysort.{name} does not exist (or is not imported in src/flysort/__init__.py)")
            continue
        if not callable(fn):
            bad(f"flysort.{name} is not a function")
            continue
        have = list(inspect.signature(fn).parameters)
        missing = [p for p in params if p not in have]
        if missing:
            bad(f"flysort.{name} is missing parameter(s) {missing}; it has {have}")
        else:
            ok(f"flysort.{name}({', '.join(params)})")
    return flysort


def smoke(flysort) -> None:
    import pandas as pd

    labels_file = ROOT / "data" / "labels.csv"
    if not labels_file.is_file():
        bad("data/labels.csv not found; the smoke run needs the course dataset in data/")
        return
    labels = pd.read_csv(labels_file)
    flies = labels.drop_duplicates("fly_id")
    keep = pd.concat([flies[flies["sex"] == s].head(16) for s in ("M", "F")])["fly_id"]
    tiny = labels[labels["fly_id"].isin(keep)].groupby("fly_id").head(1).reset_index(drop=True)  # 32 images, 32 flies
    print(f"\nSmoke run on {len(tiny)} images ...")
    t0 = time.time()

    # 1 make_split
    manifest = flysort.make_split(tiny, seed=555, val_fraction=0.25, test_fraction=0.25)
    if not need_columns(manifest, ["filename", "fly_id", "sex", "split"], "make_split's result"):
        return
    if len(manifest) != len(tiny):
        bad(f"make_split returned {len(manifest)} rows for {len(tiny)} images")
    elif not set(manifest["split"]) <= {"train", "val", "test"}:
        bad(f"make_split used split names {sorted(set(manifest['split']))}; allowed are train, val, test")
    elif manifest.groupby("fly_id")["split"].nunique().max() > 1:
        bad("make_split put one fly in more than one split")
    elif not flysort.make_split(tiny, seed=555, val_fraction=0.25, test_fraction=0.25)["split"].equals(manifest["split"]):
        bad("make_split gives a different answer when called twice with the same seed")
    else:
        ok("make_split: right columns, one split per fly, repeatable")
    whole = flysort.make_split(labels)
    if whole.groupby("fly_id")["split"].nunique().max() > 1:
        bad("make_split, on the full dataset, put one fly in more than one split")

    # 2 simple_baseline
    try:
        base = flysort.simple_baseline(manifest, data_dir=str(ROOT / "data"))
        if need_keys(base, ["name", "val_accuracy", "n_val_images"], "simple_baseline's result"):
            if 0.0 <= float(base["val_accuracy"]) <= 1.0:
                ok("simple_baseline: returns name, val_accuracy, n_val_images")
            else:
                bad(f"simple_baseline val_accuracy should be between 0 and 1, got {base['val_accuracy']}")
    except Exception as exc:
        bad(f"simple_baseline raised {exc.__class__.__name__}: {exc}")

    # 3 default_config, 4 describe_model
    config = flysort.default_config()
    if not need_keys(config, ["image_size", "epochs", "batch_size", "learning_rate"], "default_config's result"):
        return
    ok("default_config: has image_size, epochs, batch_size, learning_rate")
    try:
        table = flysort.describe_model(config)
        if need_columns(table, ["layer", "output_shape", "n_parameters"], "describe_model's result") and len(table):
            ok(f"describe_model: {len(table)} layers, {int(table['n_parameters'].sum()):,} parameters")
    except Exception as exc:
        bad(f"describe_model raised {exc.__class__.__name__}: {exc}")

    # 5 train_model
    with tempfile.TemporaryDirectory() as tmp:
        model_file = Path(tmp) / "smoke_model.pt"
        quick = dict(config, epochs=1)
        try:
            result = flysort.train_model(manifest, quick, seed=0, max_train_images=16, save_as=str(model_file),
                                         data_dir=str(ROOT / "data"))
        except Exception as exc:
            bad(f"train_model raised {exc.__class__.__name__}: {exc}")
            return
        if not need_keys(result, ["history", "best_epoch", "model_path", "seconds"], "train_model's result"):
            return
        if need_columns(result["history"], ["epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy"],
                        "train_model's history"):
            if len(result["history"]) != 1:
                bad(f"train_model was asked for 1 epoch; history has {len(result['history'])} rows")
            elif not model_file.is_file():
                bad("train_model did not save a model file at save_as")
            else:
                ok("train_model: history has the right columns; model file saved")
        for option in ("shuffle_labels", "train_fraction"):
            try:
                kwargs = {"shuffle_labels": True} if option == "shuffle_labels" else {"train_fraction": 0.5}
                flysort.train_model(manifest, quick, seed=0, data_dir=str(ROOT / "data"), **kwargs)
                ok(f"train_model: runs with {option}")
            except Exception as exc:
                bad(f"train_model with {option} raised {exc.__class__.__name__}: {exc}")

        # 6 predict_images
        val = manifest[manifest["split"] == "val"]
        try:
            pred = flysort.predict_images(str(model_file), list(val["filename"]), str(ROOT / "data" / "images"))
        except Exception as exc:
            bad(f"predict_images raised {exc.__class__.__name__}: {exc}")
            return
        if not need_columns(pred, ["filename", "p_male"], "predict_images' result"):
            return
        if list(pred["filename"]) != list(val["filename"]):
            bad("predict_images must return one row per file name, in the order given")
        elif not pred["p_male"].between(0, 1).all():
            bad("predict_images returned p_male values outside 0-1")
        else:
            ok("predict_images: one row per file, p_male between 0 and 1")

        # 7 final_test_predictions must refuse
        try:
            flysort.final_test_predictions(str(model_file), manifest, data_dir=str(ROOT / "data"))
            bad("final_test_predictions ran without i_have_frozen_the_model=True. It must refuse.")
        except Exception:
            ok("final_test_predictions: refuses to run without its flag (not run any further here)")

    # 8-12 evaluation functions, on the validation predictions
    table = val[["filename", "fly_id", "sex"]].merge(pred, on="filename")
    try:
        ev = flysort.evaluate(table)
        if need_keys(ev, ["n_images", "n_flies", "accuracy", "male_recall", "female_recall", "auc", "confusion"], "evaluate's result") \
                and need_keys(ev["confusion"], ["MM", "MF", "FM", "FF"], "evaluate's confusion"):
            mine = float(((table["p_male"] >= 0.5) == (table["sex"] == "M")).mean())
            c = ev["confusion"]
            if abs(float(ev["accuracy"]) - mine) > 1e-9:
                bad(f"evaluate reports accuracy {ev['accuracy']:.4f}; an independent count gives {mine:.4f}")
            elif c["MM"] + c["MF"] != int((table["sex"] == "M").sum()) or c["FM"] + c["FF"] != int((table["sex"] == "F").sum()):
                bad("evaluate's confusion counts do not add up to the number of male and female images "
                    "(first letter = true sex, second = call)")
            else:
                ok("evaluate: keys present; accuracy and confusion agree with an independent count")
    except Exception as exc:
        bad(f"evaluate raised {exc.__class__.__name__}: {exc}")
    try:
        low, high = flysort.confidence_interval(table, metric="accuracy", n_boot=50, seed=0)
        ok("confidence_interval: returns (low, high)") if 0 <= low <= high <= 1 else bad(f"confidence_interval returned ({low}, {high})")
    except Exception as exc:
        bad(f"confidence_interval raised {exc.__class__.__name__}: {exc}")
    try:
        r = flysort.roc_points(table)
        if need_columns(r, ["false_positive_rate", "true_positive_rate"], "roc_points' result"):
            ok("roc_points: right columns")
    except Exception as exc:
        bad(f"roc_points raised {exc.__class__.__name__}: {exc}")
    try:
        cc = flysort.coverage_curve(table)
        if need_columns(cc, ["coverage", "accuracy"], "coverage_curve's result"):
            ok("coverage_curve: right columns")
    except Exception as exc:
        bad(f"coverage_curve raised {exc.__class__.__name__}: {exc}")
    try:
        so = flysort.sorting_outcome(table, 0.3, 0.7)
        keys = ["n_images", "n_called_male", "n_called_female", "n_unsure", "coverage", "male_pile_purity",
                "female_pile_purity", "males_in_female_pile", "females_in_male_pile"]
        if need_keys(so, keys, "sorting_outcome's result"):
            n_m = int((table["p_male"] >= 0.7).sum())
            n_f = int((table["p_male"] <= 0.3).sum())
            if (so["n_called_male"], so["n_called_female"]) != (n_m, n_f) or so["n_unsure"] != len(table) - n_m - n_f:
                bad("sorting_outcome's counts disagree with an independent count (male if p_male >= high, female if p_male <= low)")
            else:
                ok("sorting_outcome: keys present; counts agree with an independent count")
    except Exception as exc:
        bad(f"sorting_outcome raised {exc.__class__.__name__}: {exc}")
    print(f"Smoke run took {time.time() - t0:.0f} s.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="also run each function once on 32 images")
    args = ap.parse_args()

    flysort = check_names()
    if flysort is not None and problems == 0 and args.smoke:
        smoke(flysort)
    elif args.smoke and problems:
        print("\nFix the names and parameters first; the smoke run was skipped.")
    print()
    if problems:
        print(f"{problems} problem(s). The package does not yet match API_CONTRACT.md.")
        return 1
    print("The package matches the contract" + (" and every function ran." if args.smoke else ". Run with --smoke to try each function."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
