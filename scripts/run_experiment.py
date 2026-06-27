#!/usr/bin/env python3
"""End-to-end experiment: benign vs. manipulated input detection.

Pipeline:
  1. Generate a synthetic benign/manipulated dataset.
  2. Run a small open model, extracting hidden states / attention / residual norms.
  3. Train logistic-regression detectors on three feature views.
  4. Evaluate (AUROC / accuracy / FPR@90%TPR / per-trigger recall) and plot.

Usage:
  python scripts/run_experiment.py --model gpt2 --n-per-class 300
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from telemetry import data, features, detectors, evaluate  # noqa: E402
from telemetry.model import TelemetryModel  # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--n-per-class", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pca", type=int, default=50)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()

    print(f"[1/4] Generating dataset ({args.n_per_class} per class)...")
    examples = data.make_dataset(n_per_class=args.n_per_class, seed=args.seed)
    y = np.array([e.label for e in examples])
    triggers = [e.trigger for e in examples]

    print(f"[2/4] Loading model '{args.model}' and extracting telemetry...")
    model = TelemetryModel(args.model)
    print(f"      device={model.device}")
    signals = model.extract_many([e.text for e in examples])
    print("      feature summary:", features.feature_summary(examples, signals))

    print("[3/4] Building feature views...")
    views = {
        "text_input": features.input_texts(examples, sanitized=True),
        "text_input_raw": features.input_texts(examples, sanitized=False),
        "text_output": features.output_texts(signals),
        "internal": features.internal_matrix(signals),
    }

    print("[4/4] Training & evaluating detectors (out-of-fold)...")
    results = []
    for view, X in views.items():
        pipe = detectors.build_pipeline(view, n_components=args.pca, seed=args.seed)
        res = evaluate.evaluate_view(view, pipe, X, y, triggers,
                                     n_splits=args.folds, seed=args.seed)
        results.append(res)
        print(f"  {view:16s} AUROC={res['auroc']:.3f}  "
              f"acc={res['accuracy']:.3f}  FPR@90TPR={res['fpr_at_90tpr']:.3f}")

    evaluate.plot_rocs(results, y, os.path.join(RESULTS_DIR, "roc.png"))
    evaluate.plot_per_trigger(results, os.path.join(RESULTS_DIR, "per_trigger.png"))

    summary = {
        "model": args.model,
        "n_per_class": args.n_per_class,
        "seed": args.seed,
        "device": model.device,
        "runtime_sec": round(time.time() - t0, 1),
        "feature_summary": features.feature_summary(examples, signals),
        "results": [{k: v for k, v in r.items() if not k.startswith("_")}
                    for r in results],
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone in {summary['runtime_sec']}s. "
          f"Wrote results/metrics.json, results/roc.png, results/per_trigger.png")


if __name__ == "__main__":
    main()
