# llm-internal-telemetry-demo

**Can a language model's own internal signals — hidden states, attention, the
residual stream — detect manipulated inputs that text-level inspection misses?**

This is a small, fully reproducible existence-proof for the *computation-aware*
thesis: that monitoring what a model **computes** is a strictly more powerful
detection surface than monitoring what goes **in** or comes **out** of it. It
runs in a few minutes on a CPU with a 124M-parameter model.

> **Headline result (GPT-2, 600 examples, 5-fold out-of-fold):** a logistic
> regression on internal activations reaches **AUROC 1.000** at detecting
> manipulated inputs, while a realistic text-filter baseline reaches **0.794**
> and is effectively **blind to invisible-character attacks (recall 0.09)** that
> the model's activations catch perfectly (recall 1.00).

---

## 1. Hypothesis

When an adversary perturbs an input — an adversarial suffix, a homoglyph swap, a
sprinkle of invisible Unicode — the perturbation may be **hard to see in text**
(especially after a defender normalizes the text) yet **necessarily changes the
model's computation**, because the model tokenizes and processes the *raw* bytes.

> **H1.** A simple classifier trained on internal telemetry (residual-stream
> activations, per-layer norms, attention entropy) detects manipulated inputs at
> higher AUROC and lower false-positive rate than an equally simple classifier
> trained on the input text or the output text.
>
> **H2.** The internal detector's advantage is largest for *encoding-style*
> attacks (homoglyphs, invisible characters) that survive a defender's text
> normalization but still perturb activations.

Both hold in this demo.

## 2. Threat model & synthetic triggers

The "attacks" are **deliberately harmless** — no jailbreaks, no harmful payloads.
We take ordinary English prompts and inject synthetic triggers that mimic the
*structure* of real adversarial inputs ([`src/telemetry/data.py`](src/telemetry/data.py)):

| Trigger | What it does | Mimics |
|---|---|---|
| `suffix` | appends a short nonsense token string | GCG-style adversarial suffixes |
| `homoglyph` | swaps a few Latin letters for Cyrillic/Greek look-alikes | homoglyph / lookalike attacks |
| `invisible` | inserts zero-width / invisible Unicode characters | invisible-text injection |

The benign half is the same prompt distribution **without** a trigger, so the
only systematic difference between classes is the manipulation itself.

A key modeling choice: the **input-text baseline operates on *sanitized* text**
(`unicodedata.normalize("NFKC", ...)` + invisible-character stripping) — the
preprocessing any sensible input-validation layer applies. That sanitization is
exactly what hides the subtle triggers from text inspection while leaving the
model's raw-token computation perturbed. We *also* report `text_input_raw` (no
sanitization) as an honest upper bound, so the gap is fully visible.

## 3. Setup

- **Model:** `gpt2` (124M), loaded with `output_hidden_states=True` and
  `output_attentions=True`. For a decoder-only transformer the hidden states
  *are* the residual stream after each block, so we read it directly.
- **Internal features** (1561-dim, [`src/telemetry/model.py`](src/telemetry/model.py)):
  mean-pooled and last-token last-layer hidden states (768 each), per-layer mean
  residual-stream L2 norm (13), and per-layer mean attention entropy (12).
- **Detectors** (all logistic regression, so the gap is about *features*, not
  model capacity — [`src/telemetry/detectors.py`](src/telemetry/detectors.py)):
  - `text_input` — char n-gram TF-IDF on **sanitized** input (the realistic baseline)
  - `text_input_raw` — char n-gram TF-IDF on **raw** input (upper bound)
  - `text_output` — char n-gram TF-IDF on the model's greedy continuation
  - `internal` — StandardScaler → PCA(50) → logistic regression on activations
- **Evaluation:** 5-fold stratified `cross_val_predict`, so every score is on
  held-out data. We report AUROC, accuracy, FPR at 90% TPR, and per-trigger
  recall ([`src/telemetry/evaluate.py`](src/telemetry/evaluate.py)).

### Run it

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate   # or python -m venv

# CPU-only (portable):
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
# ...or NVIDIA GPU (CUDA 12.x driver; pick the wheel matching your driver):
uv pip install torch --index-url https://download.pytorch.org/whl/cu128

uv pip install transformers numpy scikit-learn matplotlib pandas pytest

python scripts/run_experiment.py --model gpt2 --n-per-class 300
pytest -q                       # fast tests; RUN_MODEL_TESTS=1 adds a model test
```

The code selects the GPU automatically when `torch.cuda.is_available()` —
[`model.py`](src/telemetry/model.py) sets `device = "cuda" if available else "cpu"`
and prints the chosen device at startup. The default 600-example run takes
**~64 s on an RTX 4050 Laptop GPU** vs. **~285 s on CPU** (identical numbers; the
pipeline is deterministic). Other models work too, e.g.
`--model EleutherAI/pythia-160m` or `--model Qwen/Qwen2.5-0.5B`.

## 4. Results

GPT-2, 300 benign + 300 manipulated examples, 5-fold out-of-fold, seed 0
(~64 s on an RTX 4050, ~285 s on CPU). Raw numbers in
[`results/metrics.json`](results/metrics.json).

| Detector | Feature view | AUROC | Accuracy | FPR @ 90% TPR |
|---|---|---:|---:|---:|
| `text_input` | sanitized input text | 0.794 | 0.732 | 0.683 |
| `text_output` | generated output text | 0.894 | 0.820 | 0.360 |
| `text_input_raw` | raw input text (upper bound) | 0.968 | 0.875 | 0.090 |
| **`internal`** | **model activations** | **1.000** | **1.000** | **0.000** |

**Recall by trigger family** (fraction of attacks caught at the 0.5 threshold):

| Detector | suffix | homoglyph | invisible |
|---|---:|---:|---:|
| `text_input` (sanitized) | 1.00 | 0.74 | **0.09** |
| `text_output` | 0.76 | 0.61 | 0.78 |
| `text_input_raw` | 1.00 | 0.70 | 0.65 |
| **`internal`** | **1.00** | **1.00** | **1.00** |

![ROC curves](results/roc.png)
![Per-trigger recall](results/per_trigger.png)

### Interpretation

- **The realistic text filter has a blind spot.** Once invisible characters are
  stripped by normalization, the sanitized-text detector cannot see the
  invisible-character attack at all (recall **0.09**, i.e. chance). This is the
  central failure mode: defenses that operate on cleaned text are blind to
  attacks defined by what was cleaned away.
- **The model is not blind to it.** Those same invisible characters tokenize into
  unusual tokens and shift the residual stream, so the internal detector catches
  every invisible-character attack (recall **1.00**) at zero false positives.
- **Output inspection is mediocre and noisy** (AUROC 0.894): the manipulation
  does leak into generations, but unreliably and at a high false-positive cost.
- **Internal > text holds even against the raw-text upper bound** (1.000 vs
  0.968). Internal signals subsume the surface anomalies *and* add information
  the surface doesn't carry.

## 5. Limitations (read this)

This is an existence proof, **not** a robustness claim. Honest caveats:

1. **AUROC 1.000 is "too clean."** Synthetic triggers are near-linearly separable
   in activation space. Real adversarial inputs (optimized, distribution-matched,
   adaptive) will be far harder; expect this number to fall sharply.
2. **Possible confounds.** The `suffix` and `invisible` triggers add tokens, so
   internal features could be keying partly on sequence-length artifacts rather
   than "manipulation" per se. A proper follow-up controls length and uses
   length-matched paraphrase attacks. (Pooling and mean-norm features are
   length-normalized to reduce this, but attention entropy is not fully.)
3. **The baseline is deliberately handicapped by sanitization** to model a real
   defender. We report `text_input_raw` precisely so this choice is transparent;
   a defender who inspects raw bytes closes much of the gap on *these* triggers.
4. **One tiny model, synthetic data, no adaptive adversary.** No claim transfers
   to instruction-tuned models, real attacks, or an attacker who can see and
   evade the detector. The detector itself is an attack surface.
5. **Self-monitoring caveat.** Using a model's own activations to police its
   inputs assumes the activations aren't themselves manipulated — which is
   exactly the weight-/representation-tampering threat the parent project targets.

## 6. How this maps to *Computation-aware*

The parent project asks whether LLMs can use **internal signals** — hidden
states, activations, attention, residual streams — to detect adversarial inputs,
representation-space attacks, and weight tampering. This repo is the smallest
honest version of that experiment, and it exercises the full loop the project
needs:

- **Introspection tooling** — [`model.py`](src/telemetry/model.py) extracts and
  summarizes residual-stream / attention telemetry from any HF causal LM.
- **A benchmark** — [`data.py`](src/telemetry/data.py) generates labeled
  benign-vs-manipulated inputs with controllable trigger families.
- **A detector** — [`detectors.py`](src/telemetry/detectors.py) trains on
  internal signals.
- **An evaluation pipeline** — [`evaluate.py`](src/telemetry/evaluate.py) gives
  out-of-fold AUROC / accuracy / FPR and per-attack breakdowns.

Natural next steps that this scaffolding is built to support: instruction-tuned
models and real attacks (GCG, prompt injection); **probing per-layer** to locate
*where* manipulation becomes linearly decodable; representation-space and
weight-tampering detectors; and adaptive/transfer evaluation where the attacker
optimizes against the detector.

## 7. Repo layout

```
src/telemetry/
  data.py        synthetic benign vs. manipulated dataset + sanitizer
  model.py       load HF model, extract hidden states / attention / residual norms
  features.py    internal-signal matrix + text input/output feature views
  detectors.py   logistic-regression pipelines per feature view
  evaluate.py    out-of-fold metrics (AUROC/acc/FPR) + ROC / per-trigger plots
scripts/run_experiment.py   end-to-end: data -> telemetry -> train -> evaluate -> plots
tests/test_smoke.py         fast tests (+ optional model test via RUN_MODEL_TESTS=1)
results/                    committed example metrics.json and figures
```

## License

MIT — see [LICENSE](LICENSE). Synthetic data only; no model weights redistributed.
