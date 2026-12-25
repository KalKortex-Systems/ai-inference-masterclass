"""Printing, logs and JSON results. Every experiment writes results/<device>-<dtype>/<name>.json and logs/<name>.txt."""
from __future__ import annotations

import io
import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .config import MODEL_ID
from .runtime import Session, load

# Old terminal-script experiments write here: ./results in the current folder, or .
RESULTS_ROOT = Path(os.environ.get("KK_RESULTS", Path.cwd() / "results"))


def show(label: str, value) -> None:
    print(f"{label:<22} {value}")


def rule(title: str = "") -> None:
    print(f"\n── {title} " + "─" * max(0, 60 - len(title)) if title else "─" * 64)


def run_dir(s: Session) -> Path:
    d = RESULTS_ROOT / s.tag
    (d / "logs").mkdir(parents=True, exist_ok=True)
    return d


def save(s: Session, name: str, data: dict) -> Path:
    payload = {
        "experiment": name,
        "model": MODEL_ID,
        "revision": s.revision,
        "device": s.device,
        "dtype": str(s.dtype).replace("torch.", ""),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **data,
    }
    p = run_dir(s) / f"{name}.json"
    p.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    return p


class _Tee(io.TextIOBase):
    def __init__(self, a, b):
        self.a, self.b = a, b

    def write(self, t):
        self.a.write(t)
        self.b.write(t)
        return len(t)

    def flush(self):
        self.a.flush()


@contextmanager
def capture(path: Path):
    """Print as usual and keep a copy of everything printed."""
    buf, old = io.StringIO(), sys.stdout
    sys.stdout = _Tee(old, buf)
    try:
        yield
    finally:
        sys.stdout = old
        path.write_text(buf.getvalue())


def main(run, name: str, device: str | None = None) -> dict:
    """Run one experiment: load (or reuse) the model, print, then save JSON and the log."""
    s = load(device)
    with capture(run_dir(s) / "logs" / f"{name}.txt"):
        data = run(s)
    path = save(s, name, data)
    print(f"\n[saved] {path.relative_to(RESULTS_ROOT.parent) if path.is_relative_to(RESULTS_ROOT.parent) else path}")
    return data
