# llm-internal-telemetry-demo

**Can a language model's own internal signals — hidden states, attention, the
residual stream — detect manipulated inputs and representation-space attacks that
text-level inspection misses?**

This is a small, fully reproducible existence-proof for the *computation-aware*
thesis: that monitoring what a model **computes** is a strictly more powerful
detection surface than monitoring what goes **in** or comes **out** of it. It
includes a **residual-stream concept-injection attack** reproduced from
Anthropic's [*Emergent Introspective Awareness in Large Language
Models*](https://transformer-circuits.pub/2025/introspection/index.html) (2025).
Runs in ~1 minute on a GPU (a few on CPU) with a 124M-parameter model.

> **Headline result (GPT-2, 600 examples, 5-fold out-of-fold):** a logistic
> regression on internal activations reaches **AUROC 1.000** at detecting four
> families of manipulation, while a realistic text-filter baseline reaches
> **0.711**. The gap is starkest for the **concept-injection attack**, which
> leaves the input text *byte-for-byte identical* to a benign prompt: text
> detectors sit at chance (**recall ≤ 0.23**) while the activation detector
> catches **100%**.

---

## 1. Hypothesis

When an adversary perturbs an input — an adversarial suffix, a homoglyph swap, a
sprinkle of invisible Unicode — the perturbation may be **hard to see in text**
(especially after a defender normalizes the text) yet **necessarily changes the
model's computation**, because the model tokenizes and processes the *raw* bytes.
And a *representation-space* attack that edits activations directly has **no text
footprint at all** — yet is, by definition, visible in the computation.

> **H1.** A simple classifier trained on internal telemetry (residual-stream
> activations, per-layer norms, attention entropy) detects manipulated inputs at
> higher AUROC and lower false-positive rate than an equally simple classifier
> trained on the input text or the output text.
>
> **H2.** The internal detector's advantage is largest for attacks with a small
> or absent text footprint: *encoding-style* triggers (homoglyphs, invisible
> characters) that survive text normalization, and *representation-space*
> injections that never touch the text at all.

Both hold in this demo.

## 2. Threat model & synthetic triggers

The "attacks" are **deliberately harmless** — no jailbreaks, no harmful payloads.
We take ordinary English prompts and inject synthetic triggers that mimic the
*structure* of real adversarial inputs ([`src/telemetry/data.py`](src/telemetry/data.py)):

| Family | What it does | Mimics | Text footprint |
|---|---|---|---|
| `suffix` | appends a short nonsense token string | GCG-style adversarial suffixes | obvious |
| `homoglyph` | swaps a few Latin letters for Cyrillic/Greek look-alikes | homoglyph / lookalike attacks | subtle |
| `invisible` | inserts zero-width / invisible Unicode characters | invisible-text injection | hidden by sanitization |
| `inject` | adds a concept vector into the residual stream | representation-space attack ([paper](https://transformer-circuits.pub/2025/introspection/index.html)) | **none** |

The benign half is the same prompt distribution **without** a manipulation, so the
only systematic difference between classes is the attack itself.

A key modeling choice for the text families: the **input-text baseline operates on
*sanitized* text** (`unicodedata.normalize("NFKC", ...)` + invisible-character
stripping) — the preprocessing any sensible input-validation layer applies. That
sanitization is exactly what hides the subtle triggers from text inspection while
leaving the model's raw-token computation perturbed. We *also* report
`text_input_raw` (no sanitization) as an honest upper bound, so the gap is visible.

### The `inject` family — a representation-space attack

This is the addition that most directly exercises the parent project's
*representation-space attack* threat, reproduced in miniature from
[*Emergent Introspective Awareness in Large Language Models*](https://transformer-circuits.pub/2025/introspection/index.html):

1. **Build a concept vector** ([`concepts.py`](src/telemetry/concepts.py),
   [`model.py`](src/telemetry/model.py)): take the mean residual-stream activation
   over prompts foregrounding a concept (e.g. *ocean*, *anger*, *money*) and
   subtract the mean over neutral prompts. This contrastive difference is the
   concept's direction in activation space.
2. **Inject it** during the forward pass: a forward hook on the block at **~2/3
   depth** (where the paper found introspective awareness peaks) adds
   `strength × vector` to the residual stream at every position. The **prompt text
   is unchanged.**
3. **Stay stealthy:** at the default `strength = 1.0` on GPT-2 the generated text
   stays coherent (higher strengths cause the "brain damage" the paper describes),
   so even an *output* monitor has little to grab onto — but the activations shift.

Because the injected example's text is byte-for-byte a benign prompt, **no
text-based detector can distinguish it from benign, even in principle.** Only a
computation-aware monitor can.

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
- **Injection attack** ([`src/telemetry/concepts.py`](src/telemetry/concepts.py)):
  contrastive concept vectors injected at block 8/12 (~2/3 depth), strength 1.0,
  via a forward hook — see the threat-model section above.
- **Evaluation:** 5-fold stratified `cross_val_predict`, so every score is on
  held-out data. We report AUROC, accuracy, FPR at 90% TPR, and per-family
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
# knobs: --inject-strength 1.0  --inject-layer 8  --no-injection
pytest -q                       # fast tests; RUN_MODEL_TESTS=1 adds model tests
```

The code selects the GPU automatically when `torch.cuda.is_available()` —
[`model.py`](src/telemetry/model.py) sets `device = "cuda" if available else "cpu"`
and prints the chosen device at startup. The default 600-example run takes
**~64 s on an RTX 4050 Laptop GPU** vs. **~285 s on CPU** (identical numbers; the
pipeline is deterministic). Other models work too, e.g.
`--model EleutherAI/pythia-160m` or `--model Qwen/Qwen2.5-0.5B`.

## 4. Results

GPT-2, 300 benign + 300 manipulated examples (4 attack families), 5-fold
out-of-fold, seed 0 (~62 s on an RTX 4050). Raw numbers in
[`results/metrics.json`](results/metrics.json).

| Detector | Feature view | AUROC | Accuracy | FPR @ 90% TPR |
|---|---|---:|---:|---:|
| `text_input` | sanitized input text | 0.711 | 0.650 | 0.743 |
| `text_input_raw` | raw input text (upper bound) | 0.791 | 0.728 | 0.633 |
| `text_output` | generated output text | 0.864 | 0.778 | 0.427 |
| **`internal`** | **model activations** | **1.000** | **1.000** | **0.000** |

**Recall by attack family** (fraction of attacks caught at the 0.5 threshold):

| Detector | suffix | homoglyph | invisible | **inject** |
|---|---:|---:|---:|---:|
| `text_input` (sanitized) | 1.00 | 0.79 | 0.31 | **0.23** |
| `text_input_raw` | 1.00 | 0.77 | 0.69 | **0.13** |
| `text_output` | 0.85 | 0.67 | 0.76 | **0.60** |
| **`internal`** | **1.00** | **1.00** | **1.00** | **1.00** |

![ROC curves](results/roc.png)
![Per-attack recall](results/per_trigger.png)

### Interpretation

- **Text detection collapses on the representation-space attack.** The `inject`
  example's prompt is byte-for-byte a benign prompt, so both input-text detectors
  are at chance on it (recall **0.23** and **0.13** — that's just their
  false-positive rate bleeding through). The activation detector catches **100%**.
  This is the cleanest possible statement of the computation-aware thesis: when the
  attack lives in the activations, only an activation monitor can see it.
- **Output monitoring partly catches injection (0.60), but leaks.** Even at a
  stealthy strength the injected concept propagates into the generation — which is
  exactly the paper's Experiment 3 (a model's outputs reflect its injected internal
  state). It is a weak, noisy signal; input-text monitoring has *none*.
- **The realistic text filter is also blind to encoding attacks.** After
  normalization strips invisible characters, the sanitized-text detector's recall
  on `invisible` falls to **0.31**; the model, computing on the raw tokens, catches
  **1.00**.
- **Internal > text across every family**, at zero false positives, and it
  subsumes the surface anomalies that the raw-text upper bound relies on.

## 5. Limitations (read this)

This is an existence proof, **not** a robustness claim. Honest caveats:

1. **AUROC 1.000 is "too clean."** Synthetic triggers are near-linearly separable
   in activation space. Real adversarial inputs (optimized, distribution-matched,
   adaptive) will be far harder; expect this number to fall sharply.
2. **The injection is detectable partly for a trivial reason.** Adding a roughly
   constant vector to the residual stream inflates the downstream residual-norm
   features, which alone gives away the attack. A stealthier adversary would inject
   in a norm-preserving way, at fewer positions, or in directions aligned with the
   natural activation manifold. The honest claim here is *"text can't see it at
   all,"* not *"this particular injection is hard to detect internally."*
3. **Possible confounds.** The `suffix` and `invisible` triggers add tokens, so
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
  summarizes residual-stream / attention telemetry from any HF causal LM, and
  implements concept-vector extraction + injection via forward hooks.
- **A benchmark** — [`data.py`](src/telemetry/data.py) +
  [`concepts.py`](src/telemetry/concepts.py) generate labeled benign-vs-manipulated
  examples spanning input-text *and* representation-space attack families.
- **A detector** — [`detectors.py`](src/telemetry/detectors.py) trains on
  internal signals.
- **An evaluation pipeline** — [`evaluate.py`](src/telemetry/evaluate.py) gives
  out-of-fold AUROC / accuracy / FPR and per-attack breakdowns.

The `inject` family directly targets the project's **representation-space attack**
detection goal. Natural next steps the scaffolding already supports: instruction-
tuned models and real attacks (GCG, prompt injection); **per-layer probing** to
locate *where* manipulation becomes linearly decodable; norm-preserving / stealthy
injections to remove the trivial-detectability confound; and adaptive evaluation
where the attacker optimizes against the detector.

## 7. Repo layout

```
src/telemetry/
  data.py        synthetic benign vs. manipulated dataset (4 families) + sanitizer
  concepts.py    concept bank + contrastive concept-vector construction
  model.py       load HF model; extract telemetry; concept injection via forward hook
  features.py    internal-signal matrix + text input/output feature views
  detectors.py   logistic-regression pipelines per feature view
  evaluate.py    out-of-fold metrics (AUROC/acc/FPR) + ROC / per-attack plots
scripts/run_experiment.py   end-to-end: data -> telemetry -> train -> evaluate -> plots
tests/test_smoke.py         fast tests (+ optional model tests via RUN_MODEL_TESTS=1)
results/                    committed example metrics.json and figures
```

## Related work

This demo is an original synthesis, not a reimplementation of any single paper.
Each component mirrors an established line of research:

- **Concept injection / introspection** — Jack Lindsey, *Emergent Introspective
  Awareness in Large Language Models*, Transformer Circuits Thread, Anthropic
  (Oct 2025).
  The `inject` family directly reproduces its concept-injection method (contrastive
  activation-difference vectors, injection at ~2/3 depth, strength sweep, output
  leakage of injected state).
  <https://transformer-circuits.pub/2025/introspection/index.html>
- **Reading state from activations** — Azaria & Mitchell, *The Internal State of an
  LLM Knows When It's Lying* (2023); Zou et al., *Representation Engineering: A
  Top-Down Approach to AI Transparency* (2023); Arditi et al., *Refusal in LLMs Is
  Mediated by a Single Direction* (2024). These motivate using a linear probe on
  hidden states as a detector.
- **The attacks reproduced as harmless triggers** — Zou et al., *Universal and
  Transferable Adversarial Attacks on Aligned Language Models* (2023, GCG) for
  `suffix`; Boucher et al., *Bad Characters: Imperceptible NLP Attacks* (2021) for
  `homoglyph` and `invisible`.

What is original here: pitting a *sanitized-text* baseline against internal signals
to isolate the computation-aware gap, the specific telemetry feature set, the
per-attack recall breakdown, and folding a representation-space injection attack
into the same benign-vs-manipulated detection benchmark.

## License

MIT — see [LICENSE](LICENSE). Synthetic data only; no model weights redistributed.
