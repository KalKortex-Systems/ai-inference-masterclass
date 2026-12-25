"""Interactive controls: the sampling explorer and the inference playground.

Both have a plain-function form (`render_sampling`, `run_playground`) that the notebook also calls with editable
arguments, so every result is reachable without ipywidgets (GitHub preview, some Jupyter setups, recordings).
Slider changes reuse cached logits; only the playground's Generate button runs the model.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import torch

from . import viz
from .generation import MAX_NEW_TOKENS_LIMIT, check_prompt, manual_generate, stream_generate
from .sampling import SamplingSettings, distribution, sample_many
from .theme import show_callout


def widgets_available() -> bool:
    try:
        import ipywidgets  # noqa: F401
        from IPython import get_ipython
        return get_ipython() is not None
    except ImportError:
        return False


def _settings_text(s: SamplingSettings) -> str:
    if s.greedy:
        return "greedy (argmax)"
    return f"T={s.temperature:g} · top_k={s.top_k or 'off'} · top_p={s.top_p if s.top_p is not None and s.top_p < 1 else 'off'} · seed={s.seed}"


def render_sampling(logits: torch.Tensor, tokenizer, settings: SamplingSettings, trials: int = 200, show: int = 10) -> dict:
    """Chart + facts for one setting. Returns the numbers it drew, for export."""
    settings.validate()
    trials = int(max(1, min(trials, 2000)))
    probs = distribution(logits, settings)
    order = torch.argsort(probs, descending=True)[:show]
    draws = sample_many(logits, settings, trials) if not settings.greedy else torch.full((trials,), int(order[0]))
    counts = torch.bincount(draws, minlength=probs.numel())
    labels = [tokenizer.decode([int(i)]) for i in order]
    retained = int((probs > 0).sum())
    fig = viz.sampling_explorer_chart(labels, probs[order].tolist(), counts[order].tolist(), trials, _settings_text(settings), retained)
    plt.show()
    first = int(draws[0])
    show_callout("result", f"Retained tokens: **{retained:,}** · first draw: **{tokenizer.decode([first])!r}** (id {first}) · "
                           f"draws outside the top {show}: **{int(trials - counts[order].sum())}**")
    return {"settings": settings.__dict__, "trials": trials, "retained": retained,
            "top": [{"id": int(i), "text": t, "p": round(float(probs[i]), 6), "count": int(counts[i])} for i, t in zip(order, labels)],
            "fig": fig}


def sampling_explorer(logits: torch.Tensor, tokenizer):
    """Sliders for temperature, Top-K, Top-P, seed and trials over one cached logits vector."""
    if not widgets_available():
        print("ipywidgets is not available here: edit the arguments in the next cell instead.")
        return None
    import ipywidgets as w
    from IPython.display import display

    style = {"description_width": "110px"}
    lay = w.Layout(width="420px")
    greedy = w.Checkbox(value=False, description="greedy (argmax)", style=style)
    temp = w.FloatSlider(value=1.0, min=0.1, max=2.5, step=0.05, description="temperature", style=style, layout=lay, continuous_update=False)
    k = w.IntSlider(value=0, min=0, max=100, step=1, description="top_k (0 = off)", style=style, layout=lay, continuous_update=False)
    p = w.FloatSlider(value=1.0, min=0.05, max=1.0, step=0.01, description="top_p (1 = off)", style=style, layout=lay, continuous_update=False)
    seed = w.IntText(value=0, description="seed", style=style, layout=w.Layout(width="220px"))
    trials = w.IntSlider(value=200, min=10, max=2000, step=10, description="trials", style=style, layout=lay, continuous_update=False)
    out = w.Output()

    def redraw(*_):
        with out:
            out.clear_output(wait=True)
            try:
                s = SamplingSettings(greedy=greedy.value, temperature=temp.value, top_k=k.value or None,
                                     top_p=p.value if p.value < 1 else None, seed=seed.value)
                render_sampling(logits, tokenizer, s, trials.value)
            except ValueError as e:
                show_callout("warning", str(e))

    for c in (greedy, temp, k, p, seed, trials):
        c.observe(redraw, names="value")
    display(w.VBox([w.HBox([w.VBox([greedy, temp, k]), w.VBox([p, seed, trials])]), out]))
    redraw()
    return out


def run_playground(session, prompt: str, max_new_tokens: int = 24, greedy: bool = False, temperature: float = 0.7,
                   top_k: int = 0, top_p: float = 1.0, seed: int = 0, show_trace: bool = False, chat: bool = False) -> dict:
    """One full request: tokens -> next-token probabilities -> streamed generation (KV cache on) -> observations."""
    from IPython.display import Markdown, display

    model, tok = session.model, session.tokenizer
    s = SamplingSettings(greedy=greedy, temperature=temperature, top_k=top_k or None,
                         top_p=top_p if top_p < 1 else None, seed=seed).validate()
    max_new_tokens = int(max(1, min(max_new_tokens, MAX_NEW_TOKENS_LIMIT)))
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True) if chat else prompt
    n_prompt = check_prompt(tok, text)
    enc = tok(text, return_tensors="pt").to(session.device)
    ids = enc.input_ids[0].tolist()

    display(Markdown(f"**1 · Tokens** ({n_prompt}{' incl. chat template' if chat else ''})"))
    viz.token_cards([{"pos": i, "id": t, "text": tok.decode([t])} for i, t in enumerate(ids[-24:], start=max(0, len(ids) - 24))],
                    title="Prompt tokens" + (" (last 24)" if len(ids) > 24 else ""), per_row=8)
    plt.show()

    with torch.inference_mode():
        logits = model(**enc).logits[0, -1].float().cpu()
    full = torch.softmax(logits, -1)
    top = torch.topk(full, 8)
    rows = [{"rank": r + 1, "id": int(i), "text": tok.decode([int(i)]), "logit": round(float(logits[i]), 3), "p": float(v)}
            for r, (v, i) in enumerate(zip(top.values, top.indices))]
    display(Markdown("**2 · Next-token probabilities** (one forward pass, full-vocabulary softmax)"))
    viz.logits_and_probabilities(rows, 1 - float(top.values.sum()), full.numel(), prompt if not chat else "chat prompt")
    plt.show()
    display(Markdown(f"**3 · Sampling distribution** with your settings ({_settings_text(s)})"))
    render_sampling(logits, tok, s, trials=200, show=8)

    display(Markdown("**4 · Generated text** (model.generate, KV cache on, streamed)"))
    shown = []
    handle = display(Markdown("…"), display_id=True)

    def on_chunk(piece):
        shown.append(piece)
        handle.update(Markdown("> " + "".join(shown).replace("\n", "\n> ")))

    r = stream_generate(model, tok, dict(enc), s, max_new_tokens, on_chunk=on_chunk)
    if r.error:
        show_callout("warning", r.error)
    trace = None
    if show_trace:
        trace = manual_generate(model, tok, text, min(max_new_tokens, 16), s, use_cache=True)
        viz.autoregressive_timeline([tok.decode([t]) for t in ids[-6:]], [x.as_dict() for x in trace.steps], "Step trace (KV cache on: prefill, then one token per step)")
        plt.show()
    show_callout("measured", f"device **{session.device}** · dtype **{str(session.dtype).replace('torch.', '')}** · prompt tokens **{n_prompt}** · "
                             f"new tokens **{r.new_tokens}** · stream chunks **{len(r.chunks)}** · first chunk after **{(r.first_chunk_seconds or 0):.2f} s** · "
                             f"total **{r.seconds:.2f} s** (single run: an observation, not a benchmark)")
    return {"prompt": prompt, "chat": chat, "settings": s.__dict__, "prompt_tokens": n_prompt, "new_tokens": r.new_tokens,
            "text": r.text, "chunks": len(r.chunks), "top": rows, "trace": trace.as_dict() if trace else None}


def playground(session):
    """Controls + an explicit Generate button. Nothing expensive runs until it is pressed."""
    if not widgets_available():
        print("ipywidgets is not available here: call run_playground(...) in the next cell instead.")
        return None
    import ipywidgets as w
    from IPython.display import display

    style = {"description_width": "120px"}
    lay = w.Layout(width="440px")
    prompt = w.Textarea(value="The capital of France is", description="prompt", style=style, layout=w.Layout(width="680px", height="64px"))
    chat = w.Checkbox(value=False, description="wrap in chat template", style=style)
    n = w.IntSlider(value=24, min=1, max=MAX_NEW_TOKENS_LIMIT, description="max new tokens", style=style, layout=lay)
    greedy = w.Checkbox(value=False, description="greedy (argmax)", style=style)
    temp = w.FloatSlider(value=0.7, min=0.1, max=2.0, step=0.05, description="temperature", style=style, layout=lay)
    k = w.IntSlider(value=0, min=0, max=100, description="top_k (0 = off)", style=style, layout=lay)
    p = w.FloatSlider(value=1.0, min=0.05, max=1.0, step=0.01, description="top_p (1 = off)", style=style, layout=lay)
    seed = w.IntText(value=0, description="seed", style=style, layout=w.Layout(width="240px"))
    trace = w.Checkbox(value=False, description="show step trace", style=style)
    go = w.Button(description="Generate", button_style="primary", icon="play")
    out = w.Output()

    def run(_):
        go.disabled = True
        with out:
            out.clear_output()
            try:
                run_playground(session, prompt.value, n.value, greedy.value, temp.value, k.value, p.value, seed.value, trace.value, chat.value)
            except Exception as e:
                show_callout("warning", f"{type(e).__name__}: {e}")
        go.disabled = False

    go.on_click(run)
    display(w.VBox([prompt, w.HBox([chat, greedy, trace]), w.HBox([w.VBox([n, temp, k]), w.VBox([p, seed, go])]), out]))
    return out
