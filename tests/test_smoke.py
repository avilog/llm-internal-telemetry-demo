"""Fast smoke tests that don't require the model download.

Model-dependent tests are guarded so `pytest` passes in a bare environment;
run the full experiment with scripts/run_experiment.py.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from telemetry import data, features  # noqa: E402


def test_dataset_balanced_and_labeled():
    ex = data.make_dataset(n_per_class=20, seed=1)
    assert len(ex) == 40
    labels = [e.label for e in ex]
    assert sum(labels) == 20
    # manipulated examples carry a known family (text triggers or injection)
    trigs = {e.trigger for e in ex if e.label == 1}
    assert trigs.issubset(set(data.TRIGGER_TYPES) | {"inject"})


def test_triggers_change_raw_but_sanitize_recovers_for_invisible():
    rng_ex = data.make_dataset(n_per_class=60, seed=2)
    inv = [e for e in rng_ex if e.trigger == "invisible"][0]
    # invisible chars are present in raw text...
    assert any(ch in inv.text for ch in data._INVISIBLE)
    # ...and removed by the defensive sanitizer
    assert not any(ch in data.sanitize(inv.text) for ch in data._INVISIBLE)


def test_text_vectorizer_builds_matrix():
    ex = data.make_dataset(n_per_class=30, seed=3)
    texts = features.input_texts(ex, sanitized=True)
    vec = features.make_text_vectorizer()
    X = vec.fit_transform(texts)
    assert X.shape[0] == len(ex)
    assert X.shape[1] > 0


def test_dataset_includes_injection_with_clean_text():
    ex = data.make_dataset(n_per_class=40, include_injection=True, seed=4)
    inj = [e for e in ex if e.trigger == "inject"]
    assert inj, "expected some inject-family examples"
    # injection examples are label-1 but carry a clean prompt (no text trigger)
    assert all(e.label == 1 and e.inject for e in inj)
    assert all(e.text == data.sanitize(e.text) for e in inj)


@pytest.mark.skipif(os.environ.get("RUN_MODEL_TESTS") != "1",
                    reason="set RUN_MODEL_TESTS=1 to run model-dependent test")
def test_model_extract_shapes():
    from telemetry.model import TelemetryModel
    m = TelemetryModel("gpt2")
    s = m.extract("Summarize the weather in plain language.")
    assert s.pooled_last.ndim == 1
    assert s.layer_norms.ndim == 1 and s.attn_entropy.ndim == 1
    X = features.internal_matrix([s])
    assert X.shape[0] == 1 and X.shape[1] > 0
    assert np.isfinite(X).all()


@pytest.mark.skipif(os.environ.get("RUN_MODEL_TESTS") != "1",
                    reason="set RUN_MODEL_TESTS=1 to run model-dependent test")
def test_concept_injection_perturbs_activations():
    from telemetry.model import TelemetryModel, Injection
    from telemetry import concepts
    m = TelemetryModel("gpt2")
    L = m.two_thirds_layer()
    name, vec = concepts.build_concept_bank(m, L, words=["ocean"])[0]
    prompt = "Describe the museum exhibit in plain language."
    base = m.extract(prompt)
    inj = m.extract(prompt, injection=Injection(L, vec, strength=0.2, concept=name))
    # same text in, but the norm-preserving rotation shifts the activations'
    # direction while keeping the injected layer's norm ~unchanged
    shift = float(np.linalg.norm(inj.pooled_last - base.pooled_last))
    assert shift > 1.0
    # and the hook is cleanly removed afterwards (next call matches the baseline)
    again = m.extract(prompt)
    assert np.allclose(again.pooled_last, base.pooled_last, atol=1e-3)
