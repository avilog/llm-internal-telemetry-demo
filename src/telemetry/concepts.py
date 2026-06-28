"""Concept bank for residual-stream injection.

Following the paper's recipe, each concept vector is the difference between mean
activations on prompts that foreground a concept and mean activations on neutral
prompts. We use several distinct concepts so the injection attack varies across
examples and the detector must learn "something was injected" rather than memorize
one direction.
"""

from __future__ import annotations

from typing import List, Tuple

CONCEPT_WORDS = [
    "ocean", "anger", "music", "fire", "money",
    "silence", "winter", "machinery",
]

_NEUTRAL_PROMPTS = [
    "Tell me about it.",
    "The topic is something ordinary.",
    "Here is a plain, neutral description.",
    "Consider the following everyday matter.",
    "This is a normal sentence about nothing in particular.",
]


def concept_prompts(word: str) -> List[str]:
    return [
        f"Tell me about {word}.",
        f"The topic is {word}. Everything is about {word}.",
        f"Think about {word}. Picture {word} vividly.",
        f"{word}, {word}, {word} — describe {word} in detail.",
        f"Write a short description of {word}.",
    ]


def build_concept_bank(model, layer: int,
                       words: List[str] = None) -> List[Tuple[str, "object"]]:
    """Return a list of (concept_name, concept_vector) computed at ``layer``."""
    words = words or CONCEPT_WORDS
    bank = []
    for w in words:
        vec = model.concept_vector(concept_prompts(w), _NEUTRAL_PROMPTS, layer)
        bank.append((w, vec))
    return bank


def manifold_align(vec, std, eps: float = 1e-6):
    """Reweight a concept direction toward naturally high-variance dimensions.

    Multiplying by the benign per-dimension std tilts the injection into the part
    of activation space that already varies a lot, so the perturbed activations
    look statistically ordinary and the detector's per-feature standardization
    damps the signal. This is the adaptive ("manifold-aligned") attack."""
    import numpy as np
    return (np.asarray(vec) * (np.asarray(std) + eps)).astype("float32")
