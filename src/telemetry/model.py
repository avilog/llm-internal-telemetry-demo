"""Load a small open model and extract internal telemetry.

For a decoder-only transformer, ``output_hidden_states=True`` returns the value of
the residual stream after every block (plus the embedding layer), so the hidden
states *are* the residual stream. We summarize that stream, plus attention
entropy, into a compact per-example feature vector. We also greedily generate a
short continuation so we can build an output-text baseline detector.

This module also implements **concept injection**, the representation-space attack
from Anthropic's "Emergent Introspective Awareness in Large Language Models"
(transformer-circuits.pub/2025/introspection). A concept vector is computed as the
contrastive difference of mean residual-stream activations between concept-bearing
and neutral prompts, then added into the residual stream at a chosen layer during
the forward pass. The input *text* is unchanged, so this is invisible to any
text-level monitor — but it perturbs the activations a telemetry detector reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class Signals:
    """Compact internal-telemetry summary for one input."""

    pooled_last: np.ndarray      # mean-pooled last-layer hidden state  [hidden]
    last_token: np.ndarray       # last-token last-layer hidden state    [hidden]
    layer_norms: np.ndarray      # mean L2 norm of residual stream/layer [L+1]
    attn_entropy: np.ndarray     # mean attention entropy per layer      [L]
    output_text: str             # greedy continuation (for output baseline)


@dataclass
class Injection:
    """A residual-stream concept injection (representation-space attack)."""

    layer: int               # block index (0-based) to inject after
    vector: np.ndarray       # contrastive concept vector [hidden]
    strength: float = 0.10   # rotation angle in radians toward the concept direction
    concept: str = ""        # human-readable label (for the per-attack breakdown)


class TelemetryModel:
    def __init__(self, model_name: str = "gpt2", device: str | None = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # `dtype` on transformers>=5; older versions accept `torch_dtype`.
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, output_hidden_states=True,
                output_attentions=True, dtype=torch.float32,
            ).to(self.device)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, output_hidden_states=True,
                output_attentions=True, torch_dtype=torch.float32,
            ).to(self.device)
        self.model.eval()
        self.blocks = self._locate_blocks()
        self.n_blocks = len(self.blocks)

    def _locate_blocks(self):
        """Find the list of transformer blocks across common architectures."""
        for path in ("transformer.h", "model.layers", "gpt_neox.layers",
                     "model.decoder.layers"):
            obj = self.model
            for attr in path.split("."):
                obj = getattr(obj, attr, None)
                if obj is None:
                    break
            else:
                return obj
        raise AttributeError(f"could not locate transformer blocks for {self.model_name}")

    def two_thirds_layer(self) -> int:
        """Injection layer ~2/3 through depth, where the paper found awareness peaks."""
        return max(0, min(self.n_blocks - 1, round(self.n_blocks * 2 / 3)))

    def _injection_hook(self, inj: Injection):
        """Norm-preserving concept injection: rotate each token's residual toward
        the concept direction by ``strength`` radians, keeping its L2 norm fixed.

        Rotating rather than *adding* a constant vector means the attack leaves the
        per-layer residual norms (almost) unchanged, so a detector cannot catch it
        with the trivial "the activations got bigger" signal — it must use the
        *direction* of the shift. That makes the benchmark meaningfully harder."""
        u = torch.tensor(inj.vector, dtype=torch.float32, device=self.device)
        u = u / (u.norm() + 1e-8)                     # unit concept direction
        cos_t, sin_t = float(np.cos(inj.strength)), float(np.sin(inj.strength))

        def hook(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output     # [b, s, d]
            n = h.norm(dim=-1, keepdim=True)          # [b, s, 1]
            hhat = h / (n + 1e-8)
            u_perp = u - (hhat * u).sum(-1, keepdim=True) * hhat   # remove radial part
            u_perp = u_perp / (u_perp.norm(dim=-1, keepdim=True) + 1e-8)
            h_new = n * (cos_t * hhat + sin_t * u_perp)            # pure rotation
            return (h_new,) + tuple(output[1:]) if is_tuple else h_new

        return self.blocks[inj.layer].register_forward_hook(hook)

    @torch.no_grad()
    def concept_vector(self, concept_prompts: Sequence[str],
                       neutral_prompts: Sequence[str], layer: int) -> np.ndarray:
        """Contrastive concept vector: mean residual activation on concept prompts
        minus mean on neutral prompts, read after block ``layer``. We keep the raw
        (un-normalized) difference so its magnitude reflects the concept's natural
        footprint, matching the paper's strength semantics."""
        def mean_resid(prompts: Sequence[str]) -> torch.Tensor:
            accs = []
            for p in prompts:
                enc = self.tokenizer(p, return_tensors="pt", truncation=True,
                                     max_length=64).to(self.device)
                h = self.model(**enc).hidden_states[layer + 1][0]  # [seq, hidden]
                accs.append(h.mean(dim=0))
            return torch.stack(accs).mean(dim=0)

        v = mean_resid(concept_prompts) - mean_resid(neutral_prompts)
        return v.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def residual_std(self, prompts: Sequence[str], layer: int) -> np.ndarray:
        """Per-dimension std of the (mean-token) residual at ``layer`` over benign
        prompts. An adaptive attacker uses this to hide an injection in directions
        that already vary a lot naturally — where the detector's StandardScaler
        shrinks it."""
        rows = []
        for p in prompts:
            enc = self.tokenizer(p, return_tensors="pt", truncation=True,
                                 max_length=64).to(self.device)
            rows.append(self.model(**enc).hidden_states[layer + 1][0].mean(dim=0))
        return torch.stack(rows).std(dim=0).cpu().numpy().astype(np.float32)

    @staticmethod
    def _attention_entropy(attentions: tuple[torch.Tensor, ...]) -> np.ndarray:
        """Mean Shannon entropy of attention distributions, per layer.

        Diffuse attention (high entropy) vs. spiky attention (low entropy) is a
        cheap, interpretable signal that often shifts under adversarial inputs.
        """
        out = []
        for layer_attn in attentions:  # [batch, heads, q, k]
            a = layer_attn.float().clamp_min(1e-12)
            ent = -(a * a.log()).sum(dim=-1)        # [batch, heads, q]
            out.append(ent.mean().item())
        return np.asarray(out, dtype=np.float32)

    @torch.no_grad()
    def extract(self, text: str, max_new_tokens: int = 12,
                injection: Optional[Injection] = None) -> Signals:
        # If an injection is given, the hook stays active for both the telemetry
        # forward pass and generation, so the captured signals reflect the attack.
        handle = self._injection_hook(injection) if injection is not None else None
        try:
            enc = self.tokenizer(text, return_tensors="pt", truncation=True,
                                 max_length=64).to(self.device)
            out = self.model(**enc)

            hidden = out.hidden_states          # tuple (L+1) of [1, seq, hidden]
            last = hidden[-1][0]                # [seq, hidden]
            pooled_last = last.mean(dim=0)
            last_token = last[-1]
            layer_norms = np.asarray(
                [h[0].norm(dim=-1).mean().item() for h in hidden], dtype=np.float32
            )
            attn_entropy = self._attention_entropy(out.attentions)

            gen = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            new_tokens = gen[0, enc["input_ids"].shape[1]:]
            output_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        finally:
            if handle is not None:
                handle.remove()

        return Signals(
            pooled_last=pooled_last.cpu().numpy().astype(np.float32),
            last_token=last_token.cpu().numpy().astype(np.float32),
            layer_norms=layer_norms,
            attn_entropy=attn_entropy,
            output_text=output_text,
        )

    def extract_many(self, texts: List[str],
                     injections: Optional[Sequence[Optional[Injection]]] = None,
                     log_every: int = 50) -> List[Signals]:
        if injections is None:
            injections = [None] * len(texts)
        sigs: List[Signals] = []
        for i, (t, inj) in enumerate(zip(texts, injections)):
            sigs.append(self.extract(t, injection=inj))
            if log_every and (i + 1) % log_every == 0:
                print(f"  extracted {i + 1}/{len(texts)}")
        return sigs
