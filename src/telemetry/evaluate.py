"""Cross-validated evaluation and plotting for the detectors."""

from __future__ import annotations

from typing import List

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline


def _fpr_at_tpr(y: np.ndarray, scores: np.ndarray, target_tpr: float = 0.90) -> float:
    """False-positive rate at the threshold achieving >= target_tpr."""
    fpr, tpr, _ = roc_curve(y, scores)
    ok = tpr >= target_tpr
    return float(fpr[ok][0]) if ok.any() else 1.0


def evaluate_view(
    name: str,
    pipeline: Pipeline,
    X,
    y: np.ndarray,
    triggers: List[str],
    n_splits: int = 5,
    seed: int = 0,
) -> dict:
    """Out-of-fold evaluation so every score is on held-out data."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]
    preds = (scores >= 0.5).astype(int)

    auroc = float(roc_auc_score(y, scores))
    acc = float(accuracy_score(y, preds))
    fpr90 = _fpr_at_tpr(y, scores, 0.90)

    # Per-trigger recall: of manipulated examples of each family, how many caught?
    trig_arr = np.asarray(triggers)
    per_trigger = {}
    for t in sorted(set(trig_arr[y == 1])):
        mask = (trig_arr == t) & (y == 1)
        per_trigger[t] = float(preds[mask].mean()) if mask.any() else float("nan")

    return {
        "detector": name,
        "auroc": round(auroc, 4),
        "accuracy": round(acc, 4),
        "fpr_at_90tpr": round(fpr90, 4),
        "recall_per_trigger": {k: round(v, 4) for k, v in per_trigger.items()},
        "_scores": scores,  # kept for ROC plotting; stripped before JSON dump
    }


def _take(X, idx):
    """Index either a dense array or a list of texts."""
    if isinstance(X, np.ndarray):
        return X[idx]
    return [X[i] for i in idx]


def evaluate_lofo(name, make_pipe, X, y, triggers, seed: int = 0) -> dict:
    """Leave-one-family-out generalization: for each attack family, train on
    benign + the *other* families and test on benign + the held-out family.

    This is the honest, hard question: can the detector flag an attack *type it
    never saw in training*? In-distribution cross-validation can't answer it,
    because there a near-identical attack is always present in the training fold.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    trig = np.asarray(triggers)

    benign = np.where(y == 0)[0]
    rng.shuffle(benign)
    half = len(benign) // 2
    btrain, btest = benign[:half], benign[half:]

    families = sorted(set(trig[y == 1]))
    per_family, aurocs = {}, []
    for f in families:
        f_idx = np.where((y == 1) & (trig == f))[0]
        other_idx = np.where((y == 1) & (trig != f))[0]
        train_idx = np.concatenate([btrain, other_idx])
        test_idx = np.concatenate([btest, f_idx])

        pipe = make_pipe()
        pipe.fit(_take(X, train_idx), y[train_idx])
        scores = pipe.predict_proba(_take(X, test_idx))[:, 1]
        auc = float(roc_auc_score(y[test_idx], scores))
        per_family[f] = round(auc, 4)
        aurocs.append(auc)

    return {
        "detector": name,
        "lofo_auroc_mean": round(float(np.mean(aurocs)), 4),
        "lofo_auroc_per_family": per_family,
    }


def plot_rocs(results: List[dict], y: np.ndarray, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 6))
    for r in results:
        fpr, tpr, _ = roc_curve(y, r["_scores"])
        plt.plot(fpr, tpr, label=f"{r['detector']} (AUROC={r['auroc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("Manipulated-input detection: text vs. internal signals")
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_per_trigger(results: List[dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    triggers = sorted({t for r in results for t in r["recall_per_trigger"]})
    x = np.arange(len(triggers))
    width = 0.8 / max(1, len(results))

    plt.figure(figsize=(7, 4.5))
    for i, r in enumerate(results):
        vals = [r["recall_per_trigger"].get(t, 0.0) for t in triggers]
        plt.bar(x + i * width, vals, width, label=r["detector"])
    plt.xticks(x + width * (len(results) - 1) / 2, triggers)
    plt.ylabel("Recall (fraction of attacks caught)")
    plt.ylim(0, 1.05)
    plt.title("Detection recall by trigger family")
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_lofo(lofo: List[dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    families = sorted({f for r in lofo for f in r["lofo_auroc_per_family"]})
    x = np.arange(len(families))
    width = 0.8 / max(1, len(lofo))

    plt.figure(figsize=(7, 4.5))
    for i, r in enumerate(lofo):
        vals = [r["lofo_auroc_per_family"].get(f, 0.5) for f in families]
        plt.bar(x + i * width, vals, width, label=r["detector"])
    plt.axhline(0.5, color="k", ls="--", alpha=0.4, label="chance")
    plt.xticks(x + width * (len(lofo) - 1) / 2, families)
    plt.ylabel("AUROC on held-out family")
    plt.ylim(0, 1.05)
    plt.title("Generalization to an unseen attack (leave-one-family-out)")
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
