"""NotebookTheme: the KalKortex palette, Matplotlib style and the notebook's callout components.

Colours are the INF-001-A palette (explanation/remotion/src/theme.ts), so a chart in the notebook uses the same
colour for the same idea as the video. Every callout also carries a text label and a symbol, never colour alone.
Charts draw on their own dark panel, so they read the same in Colab's light and dark themes.
"""
from __future__ import annotations

from dataclasses import dataclass

# INF-001-A palette. Semantic roles used across the notebook.
PALETTE = {
    "bg": "#0D1117",       # chart panel (Part A panel colour)
    "panel": "#161B22",
    "line": "#2B3440",
    "text": "#F5F7FA",
    "sub": "#9BA7B4",
    "muted": "#5C6875",
    "token": "#22D3EE",    # tokens, IDs, embeddings, data flow (Part A 'data')
    "model": "#A78BFA",    # transformer, attention, logits/scores (Part A 'model')
    "cpu": "#FBBF24",      # CPU side, KV cache, time (Part A 'cpu')
    "gpu": "#4ADE80",      # GPU side and GPU memory (Part A 'gpu')
    "pick": "#F472B6",     # selected token, current focus (Part A 'pick')
    "bad": "#FF6B6B",      # warnings, removed candidates, waste (Part A 'bad')
}
# What each colour means in this notebook (printed in the legend cell, so learners can look it up).
ROLES = {
    "token": "tokens, token IDs, embeddings",
    "model": "transformer computation, logits (raw scores)",
    "pick": "probabilities of the chosen token, the selected token",
    "cpu": "KV cache, time",
    "gpu": "GPU memory",
    "bad": "removed candidates, warnings",
}


@dataclass(frozen=True)
class NotebookTheme:
    font_size: int = 12
    title_size: int = 15
    dpi: int = 110            # on-screen
    export_dpi: int = 220     # PNG export

    def apply(self) -> None:
        """Matplotlib defaults for every chart in the notebook."""
        import matplotlib as mpl
        p = PALETTE
        mpl.rcParams.update({
            "figure.facecolor": p["bg"], "axes.facecolor": p["bg"], "savefig.facecolor": p["bg"],
            "axes.edgecolor": p["line"], "axes.labelcolor": p["sub"], "axes.titlecolor": p["text"],
            "axes.titlesize": self.title_size, "axes.titleweight": "bold", "axes.titlelocation": "left",
            "axes.labelsize": self.font_size, "axes.grid": True, "grid.color": p["line"], "grid.alpha": 0.5,
            "axes.spines.top": False, "axes.axisbelow": True, "axes.spines.right": False,
            "xtick.color": p["sub"], "ytick.color": p["sub"], "xtick.labelsize": self.font_size - 1, "ytick.labelsize": self.font_size - 1,
            "text.color": p["text"], "font.size": self.font_size, "legend.frameon": False, "legend.labelcolor": p["text"],
            "figure.dpi": self.dpi, "savefig.dpi": self.export_dpi, "savefig.bbox": "tight",
            "font.family": ["DejaVu Sans"], "svg.fonttype": "none",
        })


THEME = NotebookTheme()

# ── Callout components ────────────────────────────────────────────────────────────────────────────
# Markdown blockquotes: they render in Colab, Jupyter and on GitHub, in light and dark mode, without CSS.
_KINDS = {
    "objective": ("🎯", "Learning objective"),
    "concept": ("💡", "Concept"),
    "insight": ("⚙️", "Engineering insight"),
    "misconception": ("⚠️", "Common misconception"),
    "result": ("📊", "Result"),
    "math": ("∑", "The math"),
    "performance": ("⏱️", "Performance implication"),
    "exercise": ("✏️", "Try it"),
    "checkpoint": ("✅", "Knowledge checkpoint"),
    "summary": ("🧭", "Summary"),
    "recall": ("🔁", "Recall from Part A"),
    "illustrative": ("🎨", "Illustrative, not measured"),
    "measured": ("🔬", "Measured on this runtime"),
    "warning": ("🛑", "Heads-up"),
}


def callout(kind: str, body: str, title: str | None = None) -> str:
    """Markdown for one callout. kind is one of _KINDS; the label is always written out."""
    icon, label = _KINDS[kind]
    head = f"**{icon} {label}{': ' + title if title else ''}**"
    lines = [head, ""] + body.strip().split("\n")
    return "\n".join("> " + line if line else ">" for line in lines)


def show_callout(kind: str, body: str, title: str | None = None) -> None:
    """Display a callout from code (for results computed at run time)."""
    from IPython.display import Markdown, display
    display(Markdown(callout(kind, body, title)))


def show_table(rows: list[dict], caption: str | None = None, max_rows: int = 30) -> None:
    """A compact table: pandas when available (prettier in Colab), plain text otherwise."""
    from IPython.display import Markdown, display
    if caption:
        display(Markdown(f"**{caption}**"))
    try:
        import pandas as pd
        df = pd.DataFrame(rows[:max_rows])
        display(df.style.hide(axis="index") if hasattr(df.style, "hide") else df)
    except Exception:  # pandas missing or styler unavailable
        keys = list(rows[0]) if rows else []
        print(" | ".join(keys))
        for r in rows[:max_rows]:
            print(" | ".join(str(r[k]) for k in keys))
