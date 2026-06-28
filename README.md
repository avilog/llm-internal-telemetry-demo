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

> **Headline result (GPT-2, 600 examples).** With *subtle* attacks, text
> detectors collapse to **AUROC 0.64–0.68** while the activation detector still
> separates all four families perfectly **in-distribution (AUROC 1.000)**. The
> honest, harder test is **generalization to an attack type never seen in
> training** (leave-one-family-out): there the activation detector averages
> **0.937** and — tellingly — only **0.75** on the unseen *representation-space
> injection*, while every text detector sits at **chance (~0.54)**. And when the
> injection is made **adaptive** (hidden in natural activation variance), it
> evades the internal detector entirely (**AUROC ≈ chance at every strength**)
> while keeping the output coherent. Internal signals beat text monitoring by a
> wide margin — but a determined representation-space attacker can still get past
> a naive linear probe.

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
2. **Inject it, norm-preservingly,** during the forward pass: a forward hook on the
   block at **~2/3 depth** (where the paper found introspective awareness peaks)
   *rotates* each token's residual toward the concept direction by `strength`
   radians, **keeping its L2 norm fixed**. Rotating instead of adding a constant
   vector denies the detector the trivial "the activations got bigger" tell, so it
   must use the *direction* of the shift. The **prompt text is unchanged.**
3. **Stay stealthy:** at the default `strength = 0.10 rad` on GPT-2 the generated
   text stays coherent; at `≥ 0.2` the model obsesses over the concept ("Ocean
   Ocean Ocean…"), the "brain damage" the paper describes, which would also tip off
   an output monitor.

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
  contrastive concept vectors rotated into the residual stream at block 8/12
  (~2/3 depth), norm-preserving, 0.10 rad — see the threat-model section above.
- **Evaluation** ([`src/telemetry/evaluate.py`](src/telemetry/evaluate.py)), two
  regimes:
  - **(a) In-distribution:** 5-fold stratified `cross_val_predict` (AUROC,
    accuracy, FPR@90%TPR, per-family recall). Every score is on held-out *examples*
    — but the same *attack families* appear in train and test.
  - **(b) Leave-one-family-out (LOFO):** train on benign + three families, test on
    benign + the held-out fourth. This measures generalization to an attack the
    detector has **never seen** — the realistic and much harder question.

### Run it

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate   # or python -m venv

# CPU-only (portable):
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
# ...or NVIDIA GPU (CUDA 12.x driver; pick the wheel matching your driver):
uv pip install torch --index-url https://download.pytorch.org/whl/cu128

uv pip install transformers numpy scikit-learn matplotlib pandas pytest

python scripts/run_experiment.py --model gpt2 --n-per-class 300
# knobs: --inject-strength 0.10  --inject-mode {rotate,manifold}  --clf {linear,gbdt}
pytest -q                       # fast tests; RUN_MODEL_TESTS=1 adds model tests
```

The code selects the GPU automatically when `torch.cuda.is_available()` —
[`model.py`](src/telemetry/model.py) sets `device = "cuda" if available else "cpu"`
and prints the chosen device at startup. The default 600-example run takes
**~64 s on an RTX 4050 Laptop GPU** vs. **~285 s on CPU** (identical numbers; the
pipeline is deterministic). Other models work too, e.g.
`--model EleutherAI/pythia-160m` or `--model Qwen/Qwen2.5-0.5B`.

## 4. Results

GPT-2, 300 benign + 300 manipulated examples (4 *subtle* attack families), seed 0
(~65 s on an RTX 4050). Raw numbers in [`results/metrics.json`](results/metrics.json).

**(a) In-distribution** (5-fold out-of-fold; same attack families in train & test):

| Detector | Feature view | AUROC | Accuracy | FPR @ 90% TPR |
|---|---|---:|---:|---:|
| `text_input` | sanitized input text | 0.639 | 0.608 | 0.760 |
| `text_input_raw` | raw input text (upper bound) | 0.652 | 0.613 | 0.737 |
| `text_output` | generated output text | 0.678 | 0.630 | 0.763 |
| **`internal`** | **model activations** | **1.000** | **1.000** | **0.000** |

**(b) Leave-one-family-out** — AUROC detecting an attack family *held out of
training*. This is the hard test; the dashed line is chance (0.5):

| Detector | suffix | homoglyph | invisible | **inject** | mean |
|---|---:|---:|---:|---:|---:|
| `text_input` | 0.49 | 0.57 | 0.53 | 0.58 | 0.544 |
| `text_input_raw` | 0.49 | 0.58 | 0.54 | 0.58 | 0.549 |
| `text_output` | 0.72 | 0.63 | 0.68 | 0.56 | 0.647 |
| **`internal`** | **1.00** | **1.00** | **1.00** | **0.75** | **0.937** |

![ROC curves](results/roc.png)
![Per-attack recall](results/per_trigger.png)
![Leave-one-family-out generalization](results/lofo.png)

### Interpretation

- **In-distribution, internal detection is perfect — and that's the point, not a
  bug.** The triggers are now subtle (one homoglyph, one or two invisible chars, a
  single nonsense token, a norm-preserving 0.10-rad rotation), enough to drop every
  *text* detector to **0.64–0.68**. Yet the activations still separate all four
  families at **AUROC 1.000**: the manipulations the text can't see are exactly the
  ones the computation lays bare. (1.000 means "linearly separable given training
  examples of this attack," not "robust" — see Limitations.)
- **Generalization is where it gets honest.** Trained on three families and tested
  on a fourth it has *never seen*, the internal detector still flags unseen *text*
  attacks essentially perfectly (1.00) but the unseen *representation-space
  injection* only at **AUROC 0.75** — clearly above chance, clearly not solved.
  Every text detector is at chance (**~0.54**) across the board: text features learned
  on one attack type carry no signal about another.
- **The injection has no text footprint, by construction.** Its prompt is
  byte-for-byte benign, so no input-text monitor can ever see it. Output monitoring
  catches only a weak echo (LOFO 0.56) from concept leakage into generation — the
  paper's Experiment 3 in miniature.

### Pushing the attack: an adaptive injection evades the detector entirely

`python scripts/injection_sweep.py` sweeps injection strength and asks the hard
question directly: *how stealthy can the representation-space attack get before the
internal detector loses it?* It reports leave-one-family-out AUROC for the unseen
`inject` family (GPT-2, n=200, layer 8) for two attack modes, plus an
output-coherence proxy (1.0 = fully varied text, low = degenerate repetition):

| strength (rad) | internal `rotate` | internal `manifold` | output | coherence `rotate` / `manifold` |
|---:|---:|---:|---:|---:|
| 0.02 | 0.48 | 0.43 | 0.49 | 0.94 / 0.96 |
| 0.05 | 0.55 | 0.50 | 0.48 | 0.94 / 0.95 |
| 0.10 | 0.65 | 0.50 | 0.49 | 0.95 / 0.96 |
| 0.20 | 0.82 | **0.44** | 0.55 | 0.80 / 0.96 |
| 0.40 | 0.97 | **0.41** | 0.65 | **0.28** / 0.96 |

![Injection strength sweep](results/injection_sweep.png)

Two findings, both uncomfortable for a naive activation monitor:

1. **The simple `rotate` attack only gets caught when it stops being stealthy.**
   Internal AUROC rises with strength (0.48 → 0.97), but so does output corruption:
   at strength 0.4 the detector wins (0.97) only because the generation has
   collapsed into repetition (coherence 0.28) — a regime any output filter would
   also flag. In the stealthy regime (≤ 0.05 rad, coherent output) it is already at
   **chance**.
2. **The adaptive `manifold` attack wins outright.** By hiding the injection in
   naturally high-variance activation directions ([`concepts.manifold_align`](src/telemetry/concepts.py)),
   it stays at or below **chance (≤ 0.50) at every strength** *and* keeps the output
   fully coherent (0.96 throughout). An attacker who knows the monitor is a
   standardized linear probe can route around it.

This is the honest upper limit of the demo: a fixed linear probe on generic
telemetry catches *naive* representation-space attacks but is **evaded by an
adaptive one**. Closing that gap — covariance-aware detectors, per-layer probes,
adversarial training against manifold-aligned injections — is exactly the research
the parent project is about.

### Linear vs. nonlinear detectors

Why a *linear* probe at all? Because a clean linear boundary means the manipulation
is **linearly decodable** from the activations — a strong, interpretable claim
about what the model represents (Alain & Bengio 2016; the linear-representation
literature). A nonlinear detector trades that interpretation for raw power. We ship
both (`--clf linear` / `--clf gbdt`, gradient-boosted trees — LightGBM if
installed, else sklearn's histogram GBDT). Detecting the unseen `inject` family
(LOFO AUROC, n=250):

| scenario | linear probe | GBDT (LightGBM) |
|---|---:|---:|
| in-distribution | 1.000 | 0.999 |
| rotate @ 0.10 | 0.741 | 0.795 |
| rotate @ 0.20 | 0.884 | 0.914 |
| **manifold @ 0.10** | 0.595 | **0.678** |
| **manifold @ 0.20** | 0.533 *(chance)* | **0.683** |

- **In-distribution, nonlinearity buys nothing** — the linear probe already
  saturates at 1.000.
- **Against the adaptive `manifold` attack, GBDT helps materially** (+0.10–0.15).
  The reason is mechanical: the manifold attack hides by inflating a feature's
  *standardized* magnitude, but trees split on **raw thresholds and never
  standardize**, so the disguise partly fails against them.
- **But it is a patch, not a fix:** 0.68 is still far from reliable, and you forfeit
  the linear-decodability story. The principled takeaway is to keep the linear probe
  as the *interpretability* instrument and add a nonlinear (or covariance-aware)
  model as a *detection* instrument — they answer different questions.

Reproduce: `python scripts/run_experiment.py --clf gbdt --inject-mode manifold
--inject-strength 0.2`.

## 5. Limitations (read this)

This is an existence proof, **not** a robustness claim. Honest caveats:

1. **The in-distribution AUROC 1.000 means the benchmark is easy, not solved.**
   Given training examples of an attack family, its activation signature is
   near-linearly separable. The leave-one-family-out numbers (down to 0.75 on
   unseen injection) are the honest measure; real optimized/adaptive attacks would
   push even those down. Read (b), not (a), as the result.
2. **An adaptive attacker evades this detector.** The 0.75 on unseen injection is
   for a *naive* fixed-direction attack. The `manifold` mode — injecting along
   naturally high-variance directions — drops detection to chance at every strength
   while staying coherent (see the sweep above). The fixed linear probe here is not
   a robust defense; it is a baseline that a determined representation-space
   adversary routes around. Treat all internal-detection numbers as upper bounds on
   a non-adaptive threat.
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
detection goal, and the strength sweep already runs the adaptive evaluation where
the attacker hides from the detector — surfacing a real failure mode rather than a
clean win. Natural next steps the scaffolding supports: instruction-tuned models
and real attacks (GCG, prompt injection); **per-layer probing** to locate *where*
manipulation becomes decodable; and **covariance-aware / adversarially-trained
detectors** that try to catch the manifold-aligned injection that defeats the
linear probe here.

## 7. Repo layout

```
src/telemetry/
  data.py        synthetic benign vs. manipulated dataset (4 families) + sanitizer
  concepts.py    concept bank + contrastive concept-vector construction
  model.py       load HF model; extract telemetry; concept injection via forward hook
  features.py    internal-signal matrix + text input/output feature views
  detectors.py   logistic-regression pipelines per feature view
  evaluate.py    in-distribution + leave-one-family-out metrics, ROC/recall/LOFO plots
scripts/run_experiment.py     end-to-end: data -> telemetry -> train -> evaluate -> plots
scripts/injection_sweep.py    strength sweep: stealth vs. detectability of injection
tests/test_smoke.py           fast tests (+ optional model tests via RUN_MODEL_TESTS=1)
results/                      committed example metrics.json and figures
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
