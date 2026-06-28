"""Simple, honest detectors built on each feature view.

The default classifier is logistic regression so that any performance gap comes
from the *features* (text vs. internal signals), not from model capacity, and so a
clean linear boundary means the manipulation is *linearly decodable* from the
activations. Internal features get StandardScaler + PCA to avoid overfitting the
high-dimensional activations on a small dataset.

A nonlinear option (``clf="gbdt"``, gradient-boosted trees) is also provided. It
gives up the linear-decodability interpretation but is a stronger detector — and,
because trees split on raw thresholds and do not standardize features, it is less
fooled by the adaptive ``manifold`` injection that is designed to defeat the
StandardScaler. See the README's "Linear vs. nonlinear detectors" section.
"""

from __future__ import annotations

from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import make_text_vectorizer


def _gbdt_classifier(seed: int):
    """LightGBM if available, else sklearn's histogram GBDT (same family)."""
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=300, num_leaves=31, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.5, min_child_samples=10,
            verbose=-1, random_state=seed)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=seed)


def build_internal_pipeline(n_components: int = 50, seed: int = 0,
                            clf: str = "linear") -> Pipeline:
    if clf == "gbdt":
        # Trees need neither scaling nor PCA; feed raw telemetry.
        return Pipeline([("clf", _gbdt_classifier(seed))])
    return Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=n_components, random_state=seed)),
        ("clf", LogisticRegression(max_iter=2000, C=1.0)),
    ])


def build_text_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", make_text_vectorizer()),
        ("clf", LogisticRegression(max_iter=2000, C=1.0)),
    ])


def build_pipeline(view: str, n_components: int = 50, seed: int = 0,
                   clf: str = "linear") -> Pipeline:
    if view == "internal":
        return build_internal_pipeline(n_components=n_components, seed=seed, clf=clf)
    if view in ("text_input", "text_input_raw", "text_output"):
        return build_text_pipeline()
    raise ValueError(f"unknown view: {view}")
