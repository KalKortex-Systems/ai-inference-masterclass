"""Visual components for the notebook. Each function takes plain data (lists, dicts, tensors) and returns a
Matplotlib figure, so it works on CPU or GPU, for any model or prompt, and exports to PNG/SVG with `save`.

Every chart says in its corner whether it shows MEASURED values (from this runtime) or ILLUSTRATIVE ones.
Optional Plotly versions (`*_plotly`) return None when Plotly is missing; the Matplotlib figure is always the fallback.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .theme import PALETTE as P
from .theme import THEME

MONO = "DejaVu Sans Mono"
DIVERGING = LinearSegmentedColormap.from_list("kk_div", [P["pick"], P["panel"], P["token"]])


_CMAP: set | None = None


def _glyphs() -> set:
    """Code points the chart font can draw (DejaVu ships with Matplotlib, so this is the same everywhere)."""
    global _CMAP
    if _CMAP is None:
        try:
            from matplotlib.font_manager import FontProperties, findfont
            from matplotlib.ft2font import FT2Font
            _CMAP = set(FT2Font(findfont(FontProperties(family=MONO))).get_charmap())
        except Exception:
            _CMAP = set(range(0x20, 0x250))
    return _CMAP


def visible(text: str) -> str:
    """Make a token fragment drawable: space -> '·', newline -> '↵', tab -> '⇥'; characters the font lacks
    (emoji, CJK) -> U+XXXX, so a card never shows an empty box."""
    text = text.replace(" ", "·").replace("\n", "↵").replace("\t", "⇥")
    g = _glyphs()
    return "".join(ch if ord(ch) in g else f"U+{ord(ch):04X}" for ch in text)


def _stamp(fig, kind: str, note: str = "") -> None:
    colour = P["gpu"] if kind == "measured" else P["cpu"]
    label = "MEASURED on this runtime" if kind == "measured" else "ILLUSTRATIVE values"
    fig.text(0.995, 0.005, label + (f" · {note}" if note else ""), ha="right", va="bottom", fontsize=9, color=colour, alpha=0.95)


def save(fig, name: str, outdir: str | Path = "kk_outputs/visualizations", svg: bool = True) -> list[str]:
    """Write <name>.png (high resolution) and, if asked, <name>.svg. Failures are reported, never raised."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in ("png", "svg") if svg else ("png",):
        try:
            p = out / f"{name}.{ext}"
            fig.savefig(p)
            written.append(str(p))
        except Exception as e:  # export never blocks the lesson
            print(f"[export skipped] {name}.{ext}: {e}")
    return written


def save_chart_json(name: str, data: dict, outdir: str | Path = "kk_outputs/visualizations") -> str:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.json"
    p.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    return str(p)


# ── cards and dashboards ────────────────────────────────────────────────────────────────────────
def _card(ax, x, y, w, h, title, value, colour, value_size=17):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.02", fc=P["panel"], ec=colour, lw=1.6))
    ax.text(x + 0.015, y + h - 0.05, title, fontsize=10, color=P["sub"], va="top")
    ax.text(x + 0.015, y + 0.05, value, fontsize=value_size, color=P["text"], weight="bold", va="bottom", family=MONO)


def dashboard(items: list[tuple[str, str, str]], title: str, cols: int = 4, kind: str = "measured", note: str = ""):
    """Grid of (label, value, colour role) cards. Used for the environment, model and GPU dashboards."""
    THEME.apply()
    rows = -(-len(items) // cols)
    fig = plt.figure(figsize=(12, 0.4 + 1.15 * rows))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    top = 1 - 0.35 / (0.4 + 1.15 * rows)
    fig.text(0.012, 1 - 0.12 / (0.4 + 1.15 * rows), title, fontsize=THEME.title_size, weight="bold", va="top")
    gap, cw = 0.012, (1 - 0.012 * (cols + 1)) / cols
    ch = (top - 0.06) / rows - gap
    for i, (label, value, role) in enumerate(items):
        r, c = divmod(i, cols)
        x = gap + c * (cw + gap)
        y = top - (r + 1) * (ch + gap)
        _card(ax, x, y, cw, ch, label, value, P.get(role, role), value_size=17 if len(str(value)) < 16 else 13)
    _stamp(fig, kind, note)
    return fig


def environment_dashboard(env: dict):
    gpu = env.get("gpu") or {}
    items = [
        ("Runtime", "Google Colab" if env.get("google_colab") else "Local / other", "sub"),
        ("Device", env.get("device", "?").upper(), "gpu" if env.get("device") == "cuda" else "cpu"),
        ("GPU", gpu.get("name", "none (CPU fallback)"), "gpu"),
        ("GPU memory", f"{gpu['total_memory_mib'] / 1024:.1f} GiB" if gpu else "—", "gpu"),
        ("Python", env.get("python", "?"), "sub"),
        ("PyTorch", env["packages"]["torch"], "model"),
        ("Transformers", env["packages"]["transformers"], "model"),
        ("CUDA (PyTorch build)", str(gpu.get("cuda_runtime") or env.get("torch_cuda") or "—"), "gpu"),
    ]
    return dashboard(items, "Environment", note="detected at run time")


def model_dashboard(info: dict):
    items = [
        ("Model", info["model_id"].split("/")[-1], "model"),
        ("Architecture", info["architecture"], "model"),
        ("Parameters", f"{info['parameters'] / 1e6:,.1f} M", "model"),
        ("Weight storage", f"{info['parameter_bytes'] / 2**20:,.0f} MiB", "gpu"),
        ("Device · dtype", f"{info['device']} · {info['dtype']}", "gpu"),
        ("Transformer layers", str(info["num_hidden_layers"]), "model"),
        ("Hidden size", str(info["hidden_size"]), "token"),
        ("Attention heads · KV heads", f"{info['num_attention_heads']} · {info['num_key_value_heads']}", "model"),
        ("Tokenizer vocabulary", f"{info['tokenizer_vocab']:,}", "token"),
        ("Output vocabulary (LM head)", f"{info['output_vocab']:,}", "pick"),
        ("Context (config)", f"{info['max_position_embeddings']:,} tokens", "cpu"),
        ("Tied input/output embeddings", "yes" if info["tied_embeddings"] else "no", "token"),
    ]
    return dashboard(items, "Model dashboard · " + info["model_id"], note="values read from the loaded model and its config")


# ── architecture and tensor-shape diagrams ──────────────────────────────────────────────────────
def _box(ax, x, y, w, h, label, colour, sub=None, fill=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.03", fc=fill or P["panel"], ec=colour, lw=2))
    ax.text(x + w / 2, y + h / 2 + (0.06 if sub else 0), label, ha="center", va="center", fontsize=12, weight="bold", color=P["text"])
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.1, sub, ha="center", va="center", fontsize=10, color=colour, family=MONO)


def _arrow(ax, x0, y0, x1, y1, colour):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, color=colour, lw=1.8))


def decoder_pipeline(num_layers: int, shapes: dict | None = None, highlight: str | None = None, title: str | None = None):
    """TransformerArchitectureDiagram + TensorShapeDiagram: IDs -> embeddings -> N blocks -> final norm -> LM head -> logits,
    in Part A's order, arrow direction and colours. `shapes` maps stage -> shape string (measured), `highlight` one stage."""
    THEME.apply()
    stages = [("ids", "Token IDs", P["token"]), ("emb", "Embeddings", P["token"]), ("blocks", f"{num_layers} transformer\nblocks", P["model"]),
              ("norm", "Final norm", P["model"]), ("head", "LM head", P["model"]), ("logits", "Logits", P["pick"])]
    fig = plt.figure(figsize=(12, 2.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 6.2)
    ax.set_ylim(0.1, 1.25)
    if title:
        fig.text(0.012, 0.95, title, fontsize=THEME.title_size, weight="bold", va="top")
    w, h, y = 0.82, 0.52, 0.42
    for i, (key, label, colour) in enumerate(stages):
        x = 0.12 + i * 1.0
        fill = "#2A1F33" if key == highlight else None
        _box(ax, x, y, w, h, label, colour if key != highlight else P["pick"], fill=fill)
        if shapes and key in shapes:
            ax.text(x + w / 2, y - 0.1, shapes[key], ha="center", va="top", fontsize=10, color=P["sub"], family=MONO)
        if i:
            _arrow(ax, x - 0.18, y + h / 2, x - 0.01, y + h / 2, P["sub"])
    _stamp(fig, "measured" if shapes else "illustrative", "shapes from a real forward pass" if shapes else "layout as in Part A")
    return fig


# ── tokens ──────────────────────────────────────────────────────────────────────────────────────
def token_cards(tokens: list[dict], title: str = "Token cards", per_row: int = 8, highlight_last: bool = False):
    """TokenCards: one card per token with position, visible fragment and ID. tokens: [{'pos','id','text'}]."""
    THEME.apply()
    n = len(tokens)
    rows = max(1, -(-n // per_row))
    fig = plt.figure(figsize=(12, 0.95 + 1.25 * rows))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, per_row)
    ax.set_ylim(-0.3, rows + 0.55)
    fig.text(0.012, 1 - 0.1 / (0.95 + 1.25 * rows), title, fontsize=THEME.title_size, weight="bold", va="top")
    for i, t in enumerate(tokens):
        r, c = divmod(i, per_row)
        y = rows - 1 - r + 0.08
        colour = P["pick"] if highlight_last and i == n - 1 else P["token"]
        ax.add_patch(FancyBboxPatch((c + 0.06, y), 0.88, 0.78, boxstyle="round,pad=0.01,rounding_size=0.06", fc=P["panel"], ec=colour, lw=1.8))
        frag = visible(t["text"])
        frag = frag if len(frag) <= 11 else frag[:10] + "…"
        ax.text(c + 0.5, y + 0.47, frag, ha="center", va="center", fontsize=14 if len(frag) < 8 else 11, family=MONO, weight="bold", color=P["text"])
        ax.text(c + 0.5, y + 0.15, str(t["id"]), ha="center", va="center", fontsize=11, family=MONO, color=colour)
        ax.text(c + 0.1, y + 0.7, str(t["pos"]), ha="left", va="center", fontsize=8, color=P["muted"])
    _stamp(fig, "measured", "· = space, ↵ = newline, small number = position")
    return fig


def token_count_comparison(rows: list[dict]):
    """Characters vs tokens for several texts (actual tokenizer output)."""
    THEME.apply()
    labels = [r["label"] for r in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(12, 0.9 + 0.55 * len(rows)))
    ax.barh(y + 0.2, [r["characters"] for r in rows], 0.38, color=P["muted"], label="characters")
    ax.barh(y - 0.2, [r["tokens"] for r in rows], 0.38, color=P["token"], label="tokens")
    for i, r in enumerate(rows):
        ax.text(r["tokens"] + 0.5, i - 0.2, f"{r['tokens']} tokens · {r['characters'] / max(r['tokens'], 1):.1f} chars/token", va="center", fontsize=10, color=P["text"])
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("count")
    ax.set_title("Same tokenizer, different kinds of text")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    _stamp(fig, "measured")
    fig.tight_layout()
    return fig


# ── embeddings ──────────────────────────────────────────────────────────────────────────────────
def embedding_heatmap(values: np.ndarray, row_labels: list[str], dim_start: int, hidden: int, title: str | None = None):
    """EmbeddingHeatmap: token rows x a window of embedding dimensions, diverging scale centred on zero."""
    THEME.apply()
    values = np.asarray(values, dtype=np.float32)
    lim = float(np.abs(values).max()) or 1.0
    fig, ax = plt.subplots(figsize=(12, 1.4 + 0.5 * len(row_labels)))
    im = ax.imshow(values, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(len(row_labels)), [visible(r) for r in row_labels], family=MONO)
    cols = values.shape[1]
    ticks = list(range(0, cols, max(1, cols // 8)))
    ax.set_xticks(ticks, [str(dim_start + t) for t in ticks])
    ax.set_xlabel(f"embedding dimension (showing {cols} of {hidden})")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("value (0 = centre)", color=P["sub"])
    cb.ax.tick_params(colors=P["sub"])
    ax.set_title(title or f"Input embeddings · {len(row_labels)} tokens × {cols} dimensions")
    _stamp(fig, "measured", f"subset: dims {dim_start}–{dim_start + cols - 1}; a single dimension has no fixed meaning")
    fig.tight_layout()
    return fig


def embedding_heatmap_plotly(values, row_labels, dim_start):
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None
    values = np.asarray(values, dtype=np.float32)
    lim = float(np.abs(values).max()) or 1.0
    fig = go.Figure(go.Heatmap(z=values, x=[str(dim_start + i) for i in range(values.shape[1])], y=[visible(r) for r in row_labels],
                               zmin=-lim, zmax=lim, zmid=0, colorscale=[[0, P["pick"]], [0.5, P["panel"]], [1, P["token"]]],
                               hovertemplate="token %{y}<br>dim %{x}<br>value %{z:.4f}<extra></extra>", colorbar={"title": "value"}))
    fig.update_layout(template="plotly_dark", paper_bgcolor=P["bg"], plot_bgcolor=P["bg"], height=160 + 32 * len(row_labels),
                      title="Input embeddings (measured, hover for values)", yaxis={"autorange": "reversed"}, margin={"l": 90, "r": 20, "t": 50, "b": 40})
    return fig


# ── logits and probabilities ────────────────────────────────────────────────────────────────────
def logits_and_probabilities(rows: list[dict], rest_mass: float, vocab: int, prompt: str):
    """LogitsChart + ProbabilityDistributionChart side by side. rows: [{'rank','text','logit','p'}] from the FULL softmax."""
    THEME.apply()
    labels = [f"{visible(r['text'])}" for r in rows]
    y = np.arange(len(rows))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 1.2 + 0.42 * len(rows)), sharey=True)
    colours = [P["pick"] if i == 0 else P["model"] for i in range(len(rows))]
    a.barh(y, [r["logit"] for r in rows], color=colours)
    for i, r in enumerate(rows):
        a.text(r["logit"], i, f" {r['logit']:.2f}", va="center", fontsize=10, color=P["text"])
    a.set_yticks(y, labels, family=MONO)
    a.invert_yaxis()
    a.set_title("Logits (raw scores)")
    a.set_xlabel("logit")
    pc = [P["pick"] if i == 0 else P["token"] for i in range(len(rows))]
    b.barh(y, [r["p"] for r in rows], color=pc)
    for i, r in enumerate(rows):
        b.text(r["p"], i, f" {r['p']:.1%}", va="center", fontsize=10, color=P["text"])
    b.set_title("Probability (softmax over all tokens)")
    b.set_xlabel("probability")
    b.set_xlim(0, min(1.0, max(r["p"] for r in rows) * 1.25 + 0.02))
    for ax in (a, b):
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Next token after {prompt!r}", x=0.012, ha="left", fontsize=THEME.title_size, weight="bold")
    fig.text(0.5, 0.01, f"Top {len(rows)} shown · the other {vocab - len(rows):,} tokens share {rest_mass:.2%} of the probability",
             ha="center", fontsize=10, color=P["sub"])
    _stamp(fig, "measured")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def probabilities_plotly(rows: list[dict], prompt: str):
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None
    fig = go.Figure(go.Bar(x=[r["p"] for r in rows], y=[visible(r["text"]) for r in rows], orientation="h",
                           marker_color=[P["pick"]] + [P["token"]] * (len(rows) - 1),
                           customdata=[[r["id"], r["logit"]] for r in rows],
                           hovertemplate="token %{y}<br>id %{customdata[0]}<br>logit %{customdata[1]:.3f}<br>p %{x:.4%}<extra></extra>"))
    fig.update_layout(template="plotly_dark", paper_bgcolor=P["bg"], plot_bgcolor=P["bg"], height=140 + 34 * len(rows),
                      title=f"Next-token probabilities after {prompt!r} (measured)", yaxis={"autorange": "reversed"},
                      xaxis={"tickformat": ".0%"}, margin={"l": 110, "r": 20, "t": 50, "b": 40})
    return fig


def softmax_illustration(scores: dict[str, float]):
    """Part A's five-city example: made-up scores, real softmax arithmetic."""
    THEME.apply()
    names, s = list(scores), np.array(list(scores.values()), dtype=float)
    p = np.exp(s) / np.exp(s).sum()
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.0), sharey=True)
    y = np.arange(len(names))
    a.barh(y, s, color=P["model"])
    b.barh(y, p, color=[P["pick"]] + [P["token"]] * (len(names) - 1))
    for i in y:
        a.text(s[i], i, f" {s[i]:.1f}", va="center", fontsize=10)
        b.text(p[i], i, f" {p[i]:.1%}", va="center", fontsize=10)
    a.set_yticks(y, names)
    a.invert_yaxis()
    a.set_title("Made-up scores")
    b.set_title("softmax → probabilities (sum = 1)")
    b.set_xlim(0, 1)
    for ax in (a, b):
        ax.grid(axis="y", visible=False)
    _stamp(fig, "illustrative", "Part A example; the arithmetic is real")
    fig.tight_layout()
    return fig


# ── sampling ────────────────────────────────────────────────────────────────────────────────────
def temperature_comparison(labels: list[str], dists: dict[str, np.ndarray], greedy_index: int = 0):
    """TemperatureComparisonChart: the same top candidates under several temperatures, plus greedy, from identical logits."""
    THEME.apply()
    keys = list(dists)
    fig, axes = plt.subplots(1, len(keys), figsize=(12, 3.6), sharey=True)
    y = np.arange(len(labels))
    for ax, k in zip(axes, keys):
        d = dists[k]
        colours = [P["pick"] if i == greedy_index else P["token"] for i in range(len(labels))]
        ax.barh(y, d, color=colours)
        for i, v in enumerate(d):
            ax.text(min(v, 0.62), i, f" {v:.0%}" if v >= 0.005 else " <1%", va="center", fontsize=9)
        ax.set_title(k, fontsize=12)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", ".5", "1"])
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [visible(t) for t in labels], family=MONO)
    axes[0].invert_yaxis()
    fig.suptitle("One set of logits, different temperatures (probability of each top candidate)", x=0.012, ha="left", fontsize=THEME.title_size, weight="bold")
    _stamp(fig, "measured", "full-vocabulary softmax; bars show the same 8 tokens")
    fig.tight_layout()
    return fig


def top_k_view(labels, original, filtered, k):
    """TopKVisualization: original probabilities, which survive, and the renormalised result."""
    THEME.apply()
    y = np.arange(len(labels))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 1.2 + 0.4 * len(labels)), sharey=True)
    kept = np.asarray(filtered) > 0
    a.barh(y, original, color=[P["token"] if m else P["bad"] for m in kept], hatch=None)
    for i, (v, m) in enumerate(zip(original, kept)):
        a.text(v, i, f" {v:.1%}" + ("" if m else "  removed"), va="center", fontsize=9, color=P["text"] if m else P["bad"])
    b.barh(y, filtered, color=P["pick"])
    for i, v in enumerate(filtered):
        b.text(v, i, f" {v:.1%}" if v > 0 else " 0", va="center", fontsize=9)
    a.set_yticks(y, [visible(t) for t in labels], family=MONO)
    a.invert_yaxis()
    a.set_title(f"Original (T = 1) · keep the top {k}")
    b.set_title("After Top-K, renormalised to sum to 1")
    hi = max(max(original), max(filtered)) * 1.3
    for ax in (a, b):
        ax.set_xlim(0, min(1.05, hi))
        ax.grid(axis="y", visible=False)
    _stamp(fig, "measured", f"{int(kept.sum())} of the {len(labels)} shown survive; every token outside the top {k} is removed too")
    fig.tight_layout()
    return fig


def top_p_view(labels, sorted_probs, p, kept_count):
    """TopPVisualization: sorted probabilities, the running total, and where it crosses p."""
    THEME.apply()
    sp = np.asarray(sorted_probs)
    cum = np.cumsum(sp)
    x = np.arange(len(sp))
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.bar(x, sp, color=[P["token"] if i < kept_count else P["bad"] for i in x], label="probability (kept / removed)")
    ax.plot(x, cum, color=P["cpu"], marker="o", lw=2, label="cumulative probability")
    ax.axhline(p, color=P["pick"], ls="--", lw=1.5)
    ax.text(-0.4, p + 0.025, f"top_p = {p}", ha="left", va="bottom", color=P["pick"], fontsize=11, weight="bold")
    ax.set_xticks(x, [visible(t) for t in labels], rotation=35, ha="right", family=MONO, fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("probability")
    ax.set_title(f"Top-P keeps the smallest top set whose total reaches {p}: {kept_count} token{'s' if kept_count != 1 else ''}")
    ax.legend(loc="lower right")
    ax.grid(axis="x", visible=False)
    _stamp(fig, "measured")
    fig.tight_layout()
    return fig


def sampling_explorer_chart(labels, probs, counts, trials, settings_text, retained):
    """Distribution after the settings, next to the empirical frequency of `trials` seeded draws."""
    THEME.apply()
    y = np.arange(len(labels))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 1.4 + 0.38 * len(labels)), sharey=True)
    a.barh(y, probs, color=P["token"])
    b.barh(y, np.asarray(counts) / max(trials, 1), color=P["pick"])
    for i, (v, c) in enumerate(zip(probs, counts)):
        a.text(v, i, f" {v:.1%}", va="center", fontsize=9)
        b.text(c / max(trials, 1), i, f" {c}", va="center", fontsize=9)
    a.set_yticks(y, [visible(t) for t in labels], family=MONO)
    a.invert_yaxis()
    a.set_title("Sampling distribution after the settings")
    b.set_title(f"What {trials} seeded draws picked")
    hi = max(max(probs), max(np.asarray(counts) / max(trials, 1))) * 1.3 + 0.02
    for ax in (a, b):
        ax.set_xlim(0, min(1.1, hi))
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"{settings_text} · {retained:,} token(s) can be drawn", x=0.012, ha="left", fontsize=13, weight="bold")
    _stamp(fig, "measured", "cached logits, no new forward pass")
    fig.tight_layout()
    return fig


# ── generation ──────────────────────────────────────────────────────────────────────────────────
def autoregressive_timeline(prompt_tokens: list[str], steps: list[dict], title: str = "Autoregressive generation, step by step", max_rows: int = 24):
    """AutoregressiveTimeline: one row per step. The strip is the sequence at that step (cyan = prompt, violet = earlier
    output, pink = the token chosen in this step), then the chosen token and its probability, then how many tokens the
    model was fed in that step (the whole sequence without a KV cache, one token with it)."""
    THEME.apply()
    rows = steps[:max_rows]
    n = max(1, len(rows))
    hgt = 1.7 + 0.36 * n
    fig = plt.figure(figsize=(12, hgt))
    top = 1 - 1.0 / hgt
    bottom = 0.6 / hgt
    strip = fig.add_axes([0.07, bottom, 0.5, top - bottom])
    words = fig.add_axes([0.58, bottom, 0.2, top - bottom])
    bars = fig.add_axes([0.81, bottom, 0.17, top - bottom])
    fig.text(0.012, 1 - 0.12 / hgt, title, fontsize=THEME.title_size, weight="bold", va="top")
    prompt_text = "".join(prompt_tokens)
    fig.text(0.07, 1 - 0.48 / hgt, f"prompt: {prompt_text!r}  ({len(prompt_tokens)} tokens)", fontsize=10, color=P["token"], va="center", family=MONO)
    longest = len(prompt_tokens) + n
    for ax in (strip, words):
        ax.set_axis_off()
        ax.set_ylim(n - 0.5, -0.5)
    strip.set_xlim(-0.2, longest + 0.2)
    words.set_xlim(0, 1)
    for r, s in enumerate(rows):
        seq_len = len(prompt_tokens) + r + 1
        for j in range(seq_len):
            colour = P["token"] if j < len(prompt_tokens) else (P["pick"] if j == seq_len - 1 else P["model"])
            strip.add_patch(FancyBboxPatch((j + 0.08, r - 0.3), 0.84, 0.6, boxstyle="round,pad=0,rounding_size=0.12", fc=colour, ec="none", alpha=0.9 if j == seq_len - 1 else 0.55))
        strip.text(-0.35, r, f"{s['step']}", ha="right", va="center", fontsize=10, color=P["sub"])
        frag = visible(s["text"])
        words.text(0.02, r, frag if len(frag) <= 14 else frag[:13] + "…", va="center", fontsize=11, family=MONO, weight="bold", color=P["text"])
        words.text(0.98, r, f"p={s['probability']:.2f}", va="center", ha="right", fontsize=10, color=P["pick"])
    fig.text(0.07, top + 0.14 / hgt, "step · sequence at that step", fontsize=10, color=P["sub"])
    fig.text(0.58, top + 0.14 / hgt, "chosen token", fontsize=10, color=P["sub"])
    fed = [s["context_tokens"] for s in rows]
    bars.barh(np.arange(n), fed, color=[P["bad"] if v > 1 and i else P["gpu"] if v == 1 else P["token"] for i, v in enumerate(fed)], height=0.6)
    bars.set_ylim(n - 0.5, -0.5)
    bars.set_yticks([])
    fig.text(0.81, top + 0.14 / hgt, "tokens fed to the model", fontsize=10, color=P["sub"])
    for i, v in enumerate(fed):
        bars.text(v, i, f" {v}", va="center", fontsize=9)
    bars.set_xlim(0, max(fed) * 1.4)
    bars.grid(axis="y", visible=False)
    more = f" · first {max_rows} of {len(steps)} steps" if len(steps) > max_rows else ""
    _stamp(fig, "measured", "cyan = prompt, violet = earlier output, pink = new token" + more)
    return fig


def cache_comparison(uncached: list[int], cached: list[int]):
    """Tokens the model processes per step, without and with the KV cache (counts from the actual loops)."""
    THEME.apply()
    x = np.arange(1, len(uncached) + 1)
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.bar(x - 0.2, uncached, 0.4, color=P["bad"], label=f"use_cache=False · total {sum(uncached)}")
    ax.bar(x + 0.2, cached, 0.4, color=P["cpu"], label=f"use_cache=True · total {sum(cached)}")
    ax.set_xlabel("generation step")
    ax.set_ylabel("tokens fed to the model")
    ax.set_xticks(x)
    ax.set_title("Same output, different work: tokens processed per step")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    _stamp(fig, "measured", "token counts; not a timing benchmark")
    fig.tight_layout()
    return fig


def kv_cache_growth(tokens: list[int], measured_bytes: list[int], theoretical_bytes: list[int]):
    """KVCacheVisualization: bytes actually held by the cache tensors vs the config estimate."""
    THEME.apply()
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.plot(tokens, np.array(measured_bytes) / 2**10, color=P["cpu"], marker="o", ms=7, lw=3.5, label="measured: bytes held by the cache tensors")
    ax.plot(tokens, np.array(theoretical_bytes) / 2**10, color=P["text"], ls="--", lw=1.3, label="estimate from config (2 × layers × KV heads × head dim × bytes)")
    if list(measured_bytes) == list(theoretical_bytes):
        ax.text(0.99, 0.04, "the two lines coincide: measured = estimate", transform=ax.transAxes, ha="right", fontsize=10, color=P["sub"])
    ax.set_xlabel("tokens in the cache")
    ax.set_ylabel("KiB")
    ax.set_title("The KV cache grows with every token")
    ax.legend(loc="upper left")
    _stamp(fig, "measured", "theoretical line labelled separately")
    fig.tight_layout()
    return fig


def gpu_memory_dashboard(snapshots: list[dict], weight_mib: float | None = None):
    """GPUMemoryDashboard: PyTorch allocated / reserved / peak per stage (grouped, never stacked), and device-wide use
    in its own panel because it also counts the CUDA context and other processes."""
    THEME.apply()
    labels = [s["label"].replace("_", " ") for s in snapshots]
    x = np.arange(len(snapshots))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw={"width_ratios": [3, 2]})
    series = [("torch_allocated_mib", "allocated (tensors)", P["gpu"]), ("torch_reserved_mib", "reserved (caching allocator)", P["token"]),
              ("torch_max_allocated_mib", "peak allocated since reset", P["pick"])]
    w = 0.26
    for i, (key, name, colour) in enumerate(series):
        vals = [s.get(key, 0) for s in snapshots]
        a.bar(x + (i - 1) * w, vals, w, color=colour, label=name)
    if weight_mib:
        a.axhline(weight_mib, color=P["cpu"], ls="--", lw=1.2)
        a.text(len(x) - 0.5, weight_mib, f" parameter storage {weight_mib:,.0f} MiB (computed)", color=P["cpu"], fontsize=9, va="bottom", ha="right")
    a.set_xticks(x, labels, rotation=15)
    a.set_ylabel("MiB")
    a.set_title("PyTorch memory, by stage")
    a.legend(loc="upper left", fontsize=9)
    a.grid(axis="x", visible=False)
    b.bar(x, [s.get("device_used_mib", 0) for s in snapshots], color=P["muted"], edgecolor=P["gpu"])
    b.set_xticks(x, labels, rotation=15)
    b.set_title("Whole GPU in use (driver view)")
    b.set_ylabel("MiB")
    b.grid(axis="x", visible=False)
    _stamp(fig, "measured", "single run, not a benchmark")
    fig.tight_layout()
    return fig
