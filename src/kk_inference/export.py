"""Experiment results as JSON with one shared header, plus a ZIP of everything the notebook exported.

Each file: kk_outputs/experiment-results/<name>.json. Header fields: experiment id, prompt, model, revision,
hardware, dtype, seed, date, measurement method, classification (measured | illustrative | mixed) and status
(ok | skipped | error). A skipped experiment records why and carries no measurements.
"""
from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

OUT = Path("kk_outputs")
RESULT_NAMES = (
    "environment_metadata", "model_configuration", "tokenization_results", "embedding_results", "forward_pass_results",
    "next_token_probabilities", "sampling_results", "generation_trace", "kv_cache_results", "gpu_memory_results",
)
SCHEMA_VERSION = "1.0"
REQUIRED = ("schema_version", "result", "experiment_id", "status", "classification", "measurement_method",
            "model_id", "model_revision", "device", "dtype", "hardware", "seed", "generated_at", "data")


class Results:
    def __init__(self, session, seed: int, hardware: str, out: Path = OUT):
        self.s, self.seed, self.hardware = session, seed, hardware
        self.dir = out / "experiment-results"
        self.dir.mkdir(parents=True, exist_ok=True)

    def _header(self, name, experiment_id, status, classification, method, prompt):
        return {
            "schema_version": SCHEMA_VERSION,
            "result": name,
            "experiment_id": experiment_id,
            "status": status,
            "classification": classification,
            "measurement_method": method,
            "prompt": prompt,
            "model_id": self.s.model_id,
            "model_revision": self.s.revision,
            "device": self.s.device,
            "dtype": str(self.s.dtype).replace("torch.", ""),
            "hardware": self.hardware,
            "seed": self.seed,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    def save(self, name: str, experiment_id: str, data: dict, *, classification: str = "measured",
             method: str = "", prompt: str | None = None) -> None:
        assert name in RESULT_NAMES, name
        payload = {**self._header(name, experiment_id, "ok", classification, method, prompt), "data": data}
        p = self.dir / f"{name}.json"
        p.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=_jsonable) + "\n")
        print(f"[saved] {p}")

    def skip(self, name: str, experiment_id: str, reason: str) -> None:
        payload = {**self._header(name, experiment_id, "skipped", "none", "not run", None), "reason": reason, "data": None}
        p = self.dir / f"{name}.json"
        p.write_text(json.dumps(payload, indent=1) + "\n")
        print(f"[skipped] {p}: {reason}")


def _jsonable(o):
    try:
        import numpy as np
        import torch
        if isinstance(o, torch.Tensor):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    return str(o)


def validate_result(payload: dict) -> list[str]:
    """Schema problems in one result file (empty list = valid)."""
    errs = [f"missing {k}" for k in REQUIRED if k not in payload]
    if payload.get("status") == "ok" and not payload.get("data"):
        errs.append("status ok but no data")
    if payload.get("status") == "skipped" and payload.get("data") not in (None, {}):
        errs.append("skipped result carries data")
    if payload.get("classification") not in ("measured", "illustrative", "mixed", "none"):
        errs.append("bad classification")
    return errs


def package(out: Path = OUT, name: str = "inf001b_results.zip") -> Path:
    """Zip kk_outputs/ (results, charts, chart data). No weights, no full embedding matrix are ever written there."""
    z = out.parent / name if out.parent != Path("") else Path(name)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                f.write(p, p.relative_to(out.parent) if out.parent != Path("") else p)
    return z
