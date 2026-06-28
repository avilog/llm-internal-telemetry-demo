#!/usr/bin/env python3
"""How stealthy can a representation-space injection get before the internal
detector loses it?

We sweep the injection strength (rotation angle) for two attack modes and, at each
point, measure the *leave-one-family-out* AUROC for detecting the `inject` family:
the detector is trained on benign + the three text-trigger families and must flag
injection it has never seen. We compare:

  * internal (rotate)   - fixed-direction norm-preserving rotation
  * internal (manifold) - adaptive: injection hidden in high-variance directions
  * output  (rotate)    - the output-text detector, as a reference

We also report an output-coherence proxy, so you can see the attacker's dilemma:
stronger injection is easier to catch but corrupts the generation (losing stealth),
while weaker injection stays coherent but slides toward chance internally.

Usage:  python scripts/injection_sweep.py --n-per-class 200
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


def _distinct_ratio(text: str) -> float:
    toks = text.split()
    return len(set(toks)) / len(toks) if toks else 1.0


def _lofo_inject(view: str, X, y, triggers, seed: int) -> float:
    make = lambda: detectors.build_pipeline(view, seed=seed)
    res = evaluate.evaluate_lofo(view, make, X, y, triggers, seed=seed)
    return res["lofo_auroc_per_family"]["inject"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--n-per-class", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strengths", type=float, nargs="+",
                    default=[0.02, 0.05, 0.10, 0.20, 0.40])
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()

    examples = data.make_dataset(n_per_class=args.n_per_class,
                                 include_injection=True, seed=args.seed)
    y = np.array([e.label for e in examples])
    triggers = [e.trigger for e in examples]
    inject_idx = [i for i, e in enumerate(examples) if e.inject]

    model = TelemetryModel(args.model)
    layer = model.two_thirds_layer()
    print(f"device={model.device}  inject layer={layer}/{model.n_blocks}  "
          f"inject examples={len(inject_idx)}")

    # Extract the non-injected signals once; they don't change with strength.
    print("extracting fixed (non-inject) signals once...")
    base_signals = {i: model.extract(e.text)
                    for i, e in enumerate(examples) if not e.inject}

    bank = concepts.build_concept_bank(model, layer)
    benign_texts = [e.text for e in examples if e.label == 0][:64]
    std = model.residual_std(benign_texts, layer)
    banks = {
        "rotate": bank,
        "manifold": [(n, concepts.manifold_align(v, std)) for n, v in bank],
    }
    rng = np.random.default_rng(args.seed)
    assign = {i: rng.integers(len(bank)) for i in inject_idx}  # same concept per ex

    rows = []
    for s in args.strengths:
        point = {"strength": s}
        for mode, bnk in banks.items():
            sig = dict(base_signals)
            coh = []
            for i in inject_idx:
                name, vec = bnk[assign[i]]
                sg = model.extract(examples[i].text,
                                   injection=Injection(layer, vec, s, name))
                sig[i] = sg
                coh.append(_distinct_ratio(sg.output_text))
            ordered = [sig[i] for i in range(len(examples))]
            Xint = features.internal_matrix(ordered)
            auroc = _lofo_inject("internal", Xint, y, triggers, args.seed)
            point[f"internal_{mode}"] = round(float(auroc), 4)
            point[f"coherence_{mode}"] = round(float(np.mean(coh)), 3)
            if mode == "rotate":
                Xout = features.output_texts(ordered)
                point["output_rotate"] = round(
                    float(_lofo_inject("text_output", Xout, y, triggers, args.seed)), 4)
        rows.append(point)
        print(f"  s={s:<5} internal rotate={point['internal_rotate']:.3f} "
              f"manifold={point['internal_manifold']:.3f} "
              f"output={point['output_rotate']:.3f} "
              f"| coherence rot={point['coherence_rotate']:.2f}")

    # Plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = [r["strength"] for r in rows]
    plt.figure(figsize=(7, 5))
    plt.plot(S, [r["internal_rotate"] for r in rows], "o-", label="internal (rotate)")
    plt.plot(S, [r["internal_manifold"] for r in rows], "s-",
             label="internal (manifold / adaptive)")
    plt.plot(S, [r["output_rotate"] for r in rows], "^--", label="output (rotate)")
    plt.plot(S, [r["coherence_rotate"] for r in rows], "x:", color="gray",
             label="output coherence (rotate)")
    plt.axhline(0.5, color="k", ls="--", alpha=0.4)
    plt.xlabel("injection strength (rotation, radians)")
    plt.ylabel("AUROC on unseen injection  /  coherence")
    plt.ylim(0, 1.05)
    plt.title("Detecting an unseen representation-space injection vs. its strength")
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "injection_sweep.png"), dpi=130)
    plt.close()

    with open(os.path.join(RESULTS_DIR, "injection_sweep.json"), "w") as f:
        json.dump({"model": args.model, "layer": layer, "n_per_class": args.n_per_class,
                   "runtime_sec": round(time.time() - t0, 1), "sweep": rows}, f, indent=2)
    print(f"\nDone in {round(time.time()-t0,1)}s. "
          f"Wrote results/injection_sweep.{{png,json}}")


if __name__ == "__main__":
    main()
