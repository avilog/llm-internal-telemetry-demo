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

from telemetry import data, features, detectors, evaluate, concepts  # noqa: E402
from telemetry.model import TelemetryModel, Injection  # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--n-per-class", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pca", type=int, default=50)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--clf", choices=["linear", "gbdt"], default="linear",
                    help="classifier for the internal detector (text stays linear)")
    ap.add_argument("--no-injection", action="store_true",
                    help="disable the residual-stream concept-injection attack family")
    ap.add_argument("--inject-layer", type=int, default=-1,
                    help="block to inject after (-1 = ~2/3 depth, per the paper)")
    ap.add_argument("--inject-strength", type=float, default=0.10,
                    help="injection rotation angle (radians); 0.10 is stealthy "
                         "(coherent output), >=0.2 makes gpt2 obsess over the concept")
    ap.add_argument("--inject-mode", choices=["rotate", "manifold"], default="rotate",
                    help="rotate=fixed concept direction; manifold=adaptive, "
                         "hidden in naturally high-variance directions")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()
    use_injection = not args.no_injection

    print(f"[1/4] Generating dataset ({args.n_per_class} per class)...")
    examples = data.make_dataset(n_per_class=args.n_per_class,
                                 include_injection=use_injection, seed=args.seed)
    y = np.array([e.label for e in examples])
    triggers = [e.trigger for e in examples]

    print(f"[2/4] Loading model '{args.model}' and extracting telemetry...")
    model = TelemetryModel(args.model)
    print(f"      device={model.device}")

    injections = [None] * len(examples)
    if use_injection:
        layer = args.inject_layer if args.inject_layer >= 0 else model.two_thirds_layer()
        print(f"      building concept bank for injection at block {layer}"
              f"/{model.n_blocks} (strength {args.inject_strength})...")
        bank = concepts.build_concept_bank(model, layer)
        if args.inject_mode == "manifold":
            benign_texts = [e.text for e in examples if e.label == 0][:64]
            std = model.residual_std(benign_texts, layer)
            bank = [(n, concepts.manifold_align(v, std)) for n, v in bank]
            print(f"      manifold-aligned injection (adaptive, hidden in variance)")
        rng = np.random.default_rng(args.seed)
        for i, e in enumerate(examples):
            if e.inject:
                name, vec = bank[rng.integers(len(bank))]
                injections[i] = Injection(layer=layer, vector=vec,
                                          strength=args.inject_strength, concept=name)

    signals = model.extract_many([e.text for e in examples], injections=injections)
    print("      feature summary:", features.feature_summary(examples, signals))

    print("[3/4] Building feature views...")
    views = {
        "text_input": features.input_texts(examples, sanitized=True),
        "text_input_raw": features.input_texts(examples, sanitized=False),
        "text_output": features.output_texts(signals),
        "internal": features.internal_matrix(signals),
    }

    print("[4/4] Training & evaluating detectors...")
    print("  (a) in-distribution, out-of-fold:")
    results, lofo = [], []
    for view, X in views.items():
        pipe = detectors.build_pipeline(view, n_components=args.pca,
                                        seed=args.seed, clf=args.clf)
        res = evaluate.evaluate_view(view, pipe, X, y, triggers,
                                     n_splits=args.folds, seed=args.seed)
        results.append(res)
        print(f"    {view:16s} AUROC={res['auroc']:.3f}  "
              f"acc={res['accuracy']:.3f}  FPR@90TPR={res['fpr_at_90tpr']:.3f}")

    print("  (b) leave-one-family-out (generalize to an unseen attack):")
    for view, X in views.items():
        make_pipe = lambda v=view: detectors.build_pipeline(
            v, n_components=args.pca, seed=args.seed, clf=args.clf)
        lres = evaluate.evaluate_lofo(view, make_pipe, X, y, triggers, seed=args.seed)
        lofo.append(lres)
        cells = " ".join(f"{k}={v:.2f}" for k, v in lres["lofo_auroc_per_family"].items())
        print(f"    {view:16s} mean AUROC={lres['lofo_auroc_mean']:.3f} | {cells}")

    evaluate.plot_rocs(results, y, os.path.join(RESULTS_DIR, "roc.png"))
    evaluate.plot_per_trigger(results, os.path.join(RESULTS_DIR, "per_trigger.png"))
    evaluate.plot_lofo(lofo, os.path.join(RESULTS_DIR, "lofo.png"))

    summary = {
        "model": args.model,
        "n_per_class": args.n_per_class,
        "seed": args.seed,
        "device": model.device,
        "internal_clf": args.clf,
        "runtime_sec": round(time.time() - t0, 1),
        "injection": {
            "enabled": use_injection,
            "layer": (args.inject_layer if args.inject_layer >= 0
                      else model.two_thirds_layer()) if use_injection else None,
            "n_blocks": model.n_blocks,
            "strength": args.inject_strength if use_injection else None,
            "mode": args.inject_mode if use_injection else None,
        },
        "feature_summary": features.feature_summary(examples, signals),
        "results": [{k: v for k, v in r.items() if not k.startswith("_")}
                    for r in results],
        "lofo": lofo,
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone in {summary['runtime_sec']}s. Wrote results/metrics.json, "
          f"roc.png, per_trigger.png, lofo.png")


if __name__ == "__main__":
    main()
