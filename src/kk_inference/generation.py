"""Autoregressive generation, KV-cache inspection and streaming. Used by the notebook's experiments 07 to 09 and the playground.

The notebook shows the loop itself in a visible cell; these helpers are the reusable, bounded versions
(the playground and tests call them). Nothing here sleeps: presentation pacing is left to the video edit.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import torch

from .sampling import SamplingSettings, distribution

MAX_NEW_TOKENS_LIMIT = 64      # hard cap for interactive cells
MAX_PROMPT_TOKENS = 256        # longer prompts are refused in interactive cells


def eos_ids(model, tokenizer) -> set[int]:
    """Every end-of-sequence ID the model's generation config declares (Qwen2.5-Instruct lists two), plus the tokenizer's."""
    ids = model.generation_config.eos_token_id
    ids = set(ids if isinstance(ids, (list, tuple)) else [ids] if ids is not None else [])
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    return ids


def check_prompt(tokenizer, prompt: str, max_tokens: int = MAX_PROMPT_TOKENS) -> int:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("The prompt is empty.")
    n = len(tokenizer(prompt).input_ids)
    if n > max_tokens:
        raise ValueError(f"The prompt has {n} tokens; this cell accepts at most {max_tokens}.")
    return n


@dataclass
class Step:
    step: int
    context_tokens: int      # tokens fed to the model in this step
    token_id: int
    text: str
    probability: float       # probability of the chosen token under the distribution it was drawn from
    sequence_length: int     # length after appending
    ms: float

    def as_dict(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


@dataclass
class Trace:
    prompt: str
    settings: dict
    use_cache: bool
    steps: list[Step] = field(default_factory=list)
    stopped_on_eos: bool = False
    completion: str = ""

    def as_dict(self) -> dict:
        return {"prompt": self.prompt, "settings": self.settings, "use_cache": self.use_cache,
                "steps": [s.as_dict() for s in self.steps], "stopped_on_eos": self.stopped_on_eos,
                "completion": self.completion, "new_tokens": len(self.steps)}


def manual_generate(model, tokenizer, prompt: str, max_new_tokens: int = 12,
                    settings: SamplingSettings | None = None, use_cache: bool = False) -> Trace:
    """Forward -> final-position logits -> choose -> append -> repeat, stopping on EOS or the token limit.

    use_cache=False re-runs the whole growing sequence every step (the unoptimised loop of experiment 07).
    use_cache=True feeds only the newest token and passes past_key_values back in (prefill once, then decode).
    """
    settings = (settings or SamplingSettings(greedy=True)).validate()
    max_new_tokens = int(max(1, min(max_new_tokens, MAX_NEW_TOKENS_LIMIT)))
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    ids, mask = enc.input_ids, enc.attention_mask
    stop = eos_ids(model, tokenizer)
    g = torch.Generator().manual_seed(settings.seed)
    trace = Trace(prompt, settings.__dict__.copy(), use_cache)
    past, feed = None, ids
    with torch.inference_mode():
        for step in range(1, max_new_tokens + 1):
            t0 = time.perf_counter()
            if use_cache:
                out = model(input_ids=feed, attention_mask=mask, use_cache=True, **{cache_arg(model): past})
                past = returned_cache(out)
            else:
                out = model(input_ids=ids, attention_mask=mask, use_cache=False)
            logits = out.logits[0, -1].float().cpu()
            probs = distribution(logits, settings)
            nxt = int(probs.argmax()) if settings.greedy else int(torch.multinomial(probs, 1, generator=g))
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            fed = feed.shape[1] if use_cache else ids.shape[1]
            new = torch.tensor([[nxt]], device=device)
            ids = torch.cat([ids, new], dim=1)
            mask = torch.cat([mask, torch.ones_like(new)], dim=1)
            feed = new
            trace.steps.append(Step(step, fed, nxt, tokenizer.decode([nxt]), float(probs[nxt]), ids.shape[1], ms))
            if nxt in stop:
                trace.stopped_on_eos = True
                break
    trace.completion = tokenizer.decode([s.token_id for s in trace.steps], skip_special_tokens=True)
    return trace


# ── KV cache argument names (renamed in transformers 5.x: past_key_values -> cache) ───────────────
def cache_arg(model) -> str:
    """Name of the forward() argument that takes the KV cache in the installed transformers version."""
    import inspect
    return "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"


def returned_cache(out):
    """The KV cache a forward pass returned, whatever the output field is called."""
    for name in ("cache", "past_key_values"):
        try:
            c = getattr(out, name, None)
        except Exception:  # deprecated aliases may raise
            c = None
        if c is not None:
            return c
    return None


# ── KV cache inspection (the cache API differs between transformers versions) ──────────────────
def cache_tensors(past) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(key, value) per layer for the cache classes of transformers 4.4x-4.5x (key_cache lists),
    5.x (cache.layers[i].keys/values) and the legacy tuple-of-tuples format. Raises TypeError for anything else."""
    if past is None:
        raise TypeError("no cache returned (use_cache=False?)")
    if hasattr(past, "layers") and past.layers and hasattr(past.layers[0], "keys"):
        return [(layer.keys, layer.values) for layer in past.layers]
    if hasattr(past, "key_cache") and hasattr(past, "value_cache"):
        return list(zip(past.key_cache, past.value_cache))
    if isinstance(past, (tuple, list)) and past and isinstance(past[0], (tuple, list)):
        return [(k, v) for k, v, *_ in past]
    raise TypeError(f"unrecognised cache type {type(past).__name__}")


def describe_cache(past) -> dict:
    """Measured facts about a cache object: class, layers, one layer's tensor shape, total bytes actually held."""
    kv = cache_tensors(past)
    k0, v0 = kv[0]
    total = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv)
    return {
        "cache_class": type(past).__name__,
        "layers": len(kv),
        "key_shape_layer0": list(k0.shape),      # [batch, kv_heads, seq_len, head_dim]
        "value_shape_layer0": list(v0.shape),
        "dtype": str(k0.dtype).replace("torch.", ""),
        "seq_len": int(k0.shape[-2]),
        "measured_bytes": int(total),
    }


def theoretical_cache_bytes(config, tokens: int, bytes_per_value: int, batch: int = 1) -> int:
    """2 (K and V) x layers x kv_heads x head_dim x tokens x bytes. An estimate from the config, not a measurement."""
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
    return 2 * config.num_hidden_layers * kv_heads * head_dim * tokens * bytes_per_value * batch


# ── streaming ──────────────────────────────────────────────────────────────────────────────────
@dataclass
class StreamResult:
    chunks: list[dict]
    text: str
    new_tokens: int
    seconds: float
    first_chunk_seconds: float | None
    error: str | None = None


def stream_generate(model, tokenizer, inputs: dict, settings: SamplingSettings, max_new_tokens: int,
                    on_chunk=None, timeout: float = 120.0) -> StreamResult:
    """model.generate (KV cache on) in a background thread, read through TextIteratorStreamer in this one.

    A chunk is whatever the streamer releases: it buffers until it has printable text (a word boundary or a
    complete character), so one chunk can hold several tokens. Exceptions in the thread are re-raised here;
    `timeout` bounds the wait for each chunk.
    """
    from transformers import TextIteratorStreamer

    settings.validate()
    max_new_tokens = int(max(1, min(max_new_tokens, 256)))
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=timeout)
    box: dict = {}

    def work():
        try:
            if not settings.greedy:
                torch.manual_seed(settings.seed)
            with torch.inference_mode():
                box["out"] = model.generate(**inputs, streamer=streamer, max_new_tokens=max_new_tokens,
                                            use_cache=True, pad_token_id=tokenizer.eos_token_id, **settings.generate_kwargs())
        except Exception as e:  # surfaced to the caller below
            box["error"] = e
            streamer.end()

    t0 = time.perf_counter()
    th = threading.Thread(target=work, daemon=True)
    th.start()
    chunks, first, err = [], None, None
    try:
        for piece in streamer:
            now = time.perf_counter() - t0
            first = first if first is not None else now
            chunks.append({"t": round(now, 4), "text": piece})
            if on_chunk:
                on_chunk(piece)
    except Exception as e:  # queue.Empty on timeout
        err = f"stream timed out or failed: {type(e).__name__}: {e}"
    th.join(timeout=timeout)
    if "error" in box:
        err = f"{type(box['error']).__name__}: {box['error']}"
    n_new = int(box["out"].shape[1] - inputs["input_ids"].shape[1]) if "out" in box else 0
    return StreamResult(chunks, "".join(c["text"] for c in chunks), n_new, time.perf_counter() - t0, first, err)
