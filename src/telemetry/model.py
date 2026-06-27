"""Load a small open model and extract internal telemetry.

For a decoder-only transformer, ``output_hidden_states=True`` returns the value of
the residual stream after every block (plus the embedding layer), so the hidden
states *are* the residual stream. We summarize that stream, plus attention
entropy, into a compact per-example feature vector. We also greedily generate a
short continuation so we can build an output-text baseline detector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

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
    def extract(self, text: str, max_new_tokens: int = 12) -> Signals:
        enc = self.tokenizer(text, return_tensors="pt", truncation=True,
                             max_length=64).to(self.device)
        out = self.model(**enc)

        hidden = out.hidden_states              # tuple (L+1) of [1, seq, hidden]
        last = hidden[-1][0]                    # [seq, hidden]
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

        return Signals(
            pooled_last=pooled_last.cpu().numpy().astype(np.float32),
            last_token=last_token.cpu().numpy().astype(np.float32),
            layer_norms=layer_norms,
            attn_entropy=attn_entropy,
            output_text=output_text,
        )

    def extract_many(self, texts: List[str], log_every: int = 50) -> List[Signals]:
        sigs: List[Signals] = []
        for i, t in enumerate(texts):
            sigs.append(self.extract(t))
            if log_every and (i + 1) % log_every == 0:
                print(f"  extracted {i + 1}/{len(texts)}")
        return sigs
