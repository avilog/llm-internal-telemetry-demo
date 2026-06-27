"""Simple, honest detectors built on each feature view.

Everything is logistic regression so that any performance gap comes from the
*features* (text vs. internal signals), not from model capacity. Internal
features get StandardScaler + PCA to avoid overfitting the high-dimensional
activations on a small dataset.
"""

from __future__ import annotations

from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import make_text_vectorizer


def build_internal_pipeline(n_components: int = 50, seed: int = 0) -> Pipeline:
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


def build_pipeline(view: str, n_components: int = 50, seed: int = 0) -> Pipeline:
    if view == "internal":
        return build_internal_pipeline(n_components=n_components, seed=seed)
    if view in ("text_input", "text_input_raw", "text_output"):
        return build_text_pipeline()
    raise ValueError(f"unknown view: {view}")
