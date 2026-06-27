"""Turn raw signals and text into feature matrices for each detector.

Three feature views, mirroring three threat-detection strategies:

  * ``text_input``  - what a defender's *text filter* sees. We sanitize the input
                      (NFKC + strip invisible chars) and featurize it with char
                      n-grams. This is the realistic, computation-blind baseline.
  * ``text_output`` - char n-grams over the model's generated continuation. Tests
                      whether the manipulation produces an observable output change.
  * ``internal``    - the model's own activations: pooled/last hidden state,
                      per-layer residual-stream norms, and attention entropy.

We also expose ``text_input_raw`` (n-grams over the *un-sanitized* input) as an
upper-bound reference, to make the sanitization gap explicit and honest.
"""

from __future__ import annotations

from typing import List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import Example, sanitize
from .model import Signals


def internal_matrix(signals: List[Signals]) -> np.ndarray:
    """Concatenate internal-telemetry summaries into a dense feature matrix."""
    rows = []
    for s in signals:
        rows.append(np.concatenate([
            s.pooled_last,
            s.last_token,
            s.layer_norms,
            s.attn_entropy,
        ]))
    return np.vstack(rows).astype(np.float32)


def make_text_vectorizer() -> TfidfVectorizer:
    # Char n-grams catch token-level oddities (rare suffixes, stray glyphs) that
    # word-level features miss.
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)


def input_texts(examples: List[Example], sanitized: bool = True) -> List[str]:
    if sanitized:
        return [sanitize(e.text) for e in examples]
    return [e.text for e in examples]


def output_texts(signals: List[Signals]) -> List[str]:
    return [s.output_text for s in signals]


def feature_summary(examples: List[Example], signals: List[Signals]) -> dict:
    """Lightweight integrity check / description of the assembled features."""
    return {
        "n_examples": len(examples),
        "n_internal_features": int(internal_matrix(signals[:1]).shape[1]),
        "hidden_dim": int(signals[0].pooled_last.shape[0]),
        "n_layers_plus_emb": int(signals[0].layer_norms.shape[0]),
        "n_attn_layers": int(signals[0].attn_entropy.shape[0]),
    }
