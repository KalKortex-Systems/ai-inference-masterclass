"""How temperature, Top-K and Top-P reshape a next-token distribution. Pure functions, tested in tests/test_sampling.py.

The logits pipeline (`warp`) follows the order and boundary rules of Hugging Face Transformers' sampling warpers
(TemperatureLogitsWarper -> TopKLogitsWarper -> TopPLogitsWarper, min_tokens_to_keep = 1):
  * Top-K keeps every token whose score is >= the K-th highest score, so ties at the boundary are all kept;
  * Top-P sorts ascending and removes tokens whose cumulative probability (with everything less likely) is <= 1 - p,
    i.e. it keeps the smallest most-likely set whose mass reaches p, and always keeps the best token.
tests/test_sampling.py checks this against the installed transformers warpers on random and tied logits.
Repetition penalty and other processors are not modelled: the notebook sets repetition_penalty=1.0 when it compares.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

NEG_INF = float("-inf")


# ── probability-space helpers (used by experiments/ex07 and the tests) ────────────────────────────
def probabilities(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """softmax(logits / T) in FP32 over the full vocabulary. T < 1 sharpens, T > 1 flattens."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0; use greedy (argmax) for T = 0")
    return torch.softmax(logits.float() / temperature, dim=-1)


def top_k_filter(probs: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k most likely tokens (plus any tied with the k-th) and renormalise."""
    thresh = torch.topk(probs, min(k, probs.numel())).values[-1]
    out = torch.where(probs >= thresh, probs, torch.zeros_like(probs))
    return out / out.sum()


def top_p_filter(probs: torch.Tensor, p: float) -> torch.Tensor:
    """Keep the smallest set of most likely tokens whose total probability reaches p, then renormalise."""
    sorted_p, order = torch.sort(probs, descending=True)
    before = torch.cumsum(sorted_p, dim=-1) - sorted_p  # mass of the tokens ranked above each token
    keep = order[before < p]
    out = torch.zeros_like(probs)
    out[keep] = probs[keep]
    return out / out.sum()


def describe(probs: torch.Tensor, tokenizer, k: int = 5) -> dict:
    """Top-k tokens, the number of tokens left with non-zero probability, and the entropy in bits."""
    top = torch.topk(probs, k)
    nz = probs[probs > 0]
    return {
        "candidates": int((probs > 0).sum()),
        "entropy_bits": round(float(-(nz * torch.log2(nz)).sum()), 3),
        "top": [{"id": int(i), "text": tokenizer.decode([int(i)]), "p": round(float(v), 4)} for v, i in zip(top.values, top.indices)],
    }


# ── logits-space pipeline, Transformers-equivalent ────────────────────────────────────────────────
def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be > 0; greedy decoding is argmax, not T = 0")
    return logits.float() / temperature


def apply_top_k(logits: torch.Tensor, k: int | None) -> torch.Tensor:
    """k None or 0 disables Top-K (as in transformers)."""
    if not k or k <= 0:
        return logits
    k = min(int(k), logits.shape[-1])
    thresh = torch.topk(logits, k).values[..., -1, None]
    return logits.masked_fill(logits < thresh, NEG_INF)


def apply_top_p(logits: torch.Tensor, p: float | None) -> torch.Tensor:
    """p None or >= 1 disables Top-P."""
    if p is None or p >= 1.0:
        return logits
    if p <= 0:
        raise ValueError("top_p must be in (0, 1]")
    sorted_logits, sorted_idx = torch.sort(logits, descending=False)
    cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
    remove_sorted = cum <= (1 - p)
    remove_sorted[..., -1:] = False  # min_tokens_to_keep = 1
    remove = remove_sorted.scatter(-1, sorted_idx, remove_sorted)
    return logits.masked_fill(remove, NEG_INF)


@dataclass(frozen=True)
class SamplingSettings:
    greedy: bool = False
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None
    seed: int = 0

    def validate(self) -> "SamplingSettings":
        if not self.greedy and not (0.05 <= self.temperature <= 5.0):
            raise ValueError("temperature must be between 0.05 and 5.0 (use greedy for deterministic output)")
        if self.top_k is not None and not (0 <= self.top_k <= 200_000):
            raise ValueError("top_k must be 0 (off) or a positive integer")
        if self.top_p is not None and not (0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        return self

    def generate_kwargs(self) -> dict:
        """Arguments for model.generate that switch off every model default not shown here (Qwen ships T=0.7, top_p=0.8, top_k=20, repetition_penalty=1.1)."""
        if self.greedy:
            return dict(do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)
        return dict(do_sample=True, temperature=self.temperature, top_k=self.top_k or 0,
                    top_p=self.top_p if self.top_p is not None else 1.0, repetition_penalty=1.0)


def warp(logits: torch.Tensor, s: SamplingSettings) -> torch.Tensor:
    """Temperature -> Top-K -> Top-P, the transformers order. Returns filtered logits (-inf = removed)."""
    x = apply_temperature(logits, s.temperature)
    x = apply_top_k(x, s.top_k)
    return apply_top_p(x, s.top_p)


def distribution(logits: torch.Tensor, s: SamplingSettings) -> torch.Tensor:
    """Final sampling distribution over the full vocabulary (FP32). Greedy puts all mass on the argmax."""
    if s.greedy:
        out = torch.zeros_like(logits, dtype=torch.float32)
        out[int(logits.argmax())] = 1.0
        return out
    return torch.softmax(warp(logits, s), dim=-1)


def sample_many(logits: torch.Tensor, s: SamplingSettings, trials: int) -> torch.Tensor:
    """Draw `trials` token IDs from the final distribution with a seeded CPU generator (reproducible on any device)."""
    trials = int(max(1, min(trials, 10_000)))
    probs = distribution(logits.detach().float().cpu(), s)
    g = torch.Generator().manual_seed(int(s.seed))
    return torch.multinomial(probs, trials, replacement=True, generator=g)
