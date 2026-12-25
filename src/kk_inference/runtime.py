"""Device, precision, model loading, memory snapshots and timers.

Policy: FP16 on an NVIDIA GPU, FP32 on CPU. Apple MPS (FP16) only when asked for with --device mps or KK_DEVICE=mps.
"""
from __future__ import annotations

import os
import platform
import resource
import shutil
import subprocess
import sys
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # no fork warnings from ! shell cells

import torch
import transformers
from packaging.version import Version
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import MODEL_ID, REVISION

transformers.logging.set_verbosity_error()  # keeps the terminal readable for the recording
# The Instruct model ships sampling defaults (T=0.7, top_p=0.8, top_k=20); greedy calls would warn about them on every run.
warnings.filterwarnings("ignore", message=r".*`do_sample` is set to `False`.*")


def pick_device(requested: str | None = None) -> str:
    req = (requested or os.environ.get("KK_DEVICE") or "auto").lower()
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but no NVIDIA GPU is visible to PyTorch.")
    if req == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS was requested but is not available.")
    if req not in ("cpu", "cuda", "mps"):
        raise SystemExit(f"Unknown device {req!r}: use auto, cpu, cuda or mps.")
    return req


def pick_dtype(device: str) -> torch.dtype:
    return torch.float16 if device in ("cuda", "mps") else torch.float32


def sync(device: str) -> None:
    """GPU work is asynchronous: wait for it before reading a clock."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


class Timer:
    seconds: float = 0.0

    @property
    def ms(self) -> float:
        return self.seconds * 1000


@contextmanager
def timed(device: str):
    t = Timer()
    sync(device)
    start = time.perf_counter()
    yield t
    sync(device)
    t.seconds = time.perf_counter() - start


def nvidia_smi(query: str | None = None) -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    cmd = ["nvidia-smi"] + ([f"--query-gpu={query}", "--format=csv,noheader,nounits"] if query else [])
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=True).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


def _max_rss_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10  # bytes on macOS, KiB on Linux


def memory_snapshot(device: str, label: str) -> dict:
    snap: dict = {"label": label, "process_max_rss_mib": round(_max_rss_mib(), 1)}
    if device == "cuda":
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        snap.update(
            torch_allocated_mib=round(torch.cuda.memory_allocated() / 2**20, 1),
            torch_reserved_mib=round(torch.cuda.memory_reserved() / 2**20, 1),
            torch_max_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
            device_used_mib=round((total - free) / 2**20, 1),
            device_total_mib=round(total / 2**20, 1),
        )
        used = nvidia_smi("memory.used")
        if used:
            snap["nvidia_smi_used_mib"] = float(used.splitlines()[0])
    return snap


@dataclass
class Session:
    model: torch.nn.Module
    tokenizer: object
    device: str
    dtype: torch.dtype
    revision: str
    load_seconds: float
    memory: list = field(default_factory=list)

    @property
    def model_id(self) -> str:
        return MODEL_ID

    @property
    def tag(self) -> str:
        return f"{self.device}-{str(self.dtype).replace('torch.', '')}"

    def encode(self, text: str):
        """Tokenize and move the tensors to the model's device."""
        return self.tokenizer(text, return_tensors="pt").to(self.device)


_SESSION: Session | None = None


def load(device: str | None = None) -> Session:
    """Load tokenizer and model once per process; later calls reuse them."""
    global _SESSION
    device = pick_device(device)
    if _SESSION is not None and _SESSION.device == device:
        return _SESSION
    dtype = pick_dtype(device)
    memory = [memory_snapshot(device, "before_load")]
    dtype_arg = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, **{dtype_arg: dtype})
    model.to(device)
    model.eval()  # inference behaviour: no dropout, no training-only layers
    sync(device)
    load_seconds = time.perf_counter() - start
    memory.append(memory_snapshot(device, "after_load"))
    revision = getattr(model.config, "_commit_hash", None) or REVISION
    _SESSION = Session(model, tokenizer, device, dtype, revision, load_seconds, memory)
    return _SESSION


def seed_everything(seed: int) -> None:
    """Seeds Python, NumPy and PyTorch (CPU and CUDA). Sampling stays hardware- and version-dependent across machines."""
    import random

    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def model_info(s: Session) -> dict:
    """Architecture facts from the loaded model and config. Parameter storage counts each tensor once:
    Qwen2.5-0.5B ties the LM head to the input embedding matrix, and model.parameters() yields a shared tensor only once."""
    m, cfg = s.model, s.model.config
    params = list(m.parameters())  # deduplicated by PyTorch
    emb, head = m.get_input_embeddings().weight, m.get_output_embeddings().weight
    tied = emb.data_ptr() == head.data_ptr()
    by_dtype: dict = {}
    for p in params:
        k = str(p.dtype).replace("torch.", "")
        by_dtype[k] = by_dtype.get(k, 0) + p.numel() * p.element_size()
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return {
        "model_id": MODEL_ID,
        "revision": s.revision,
        "architecture": (cfg.architectures or [type(m).__name__])[0],
        "model_type": cfg.model_type,
        "device": s.device,
        "dtype": str(s.dtype).replace("torch.", ""),
        "parameters": sum(p.numel() for p in params),
        "parameter_bytes": sum(by_dtype.values()),
        "parameter_bytes_by_dtype": by_dtype,
        "tied_embeddings": bool(tied),
        "embedding_parameters": emb.numel(),
        "tokenizer_vocab": len(s.tokenizer),
        "output_vocab": head.shape[0],
        "hidden_size": cfg.hidden_size,
        "intermediate_size": getattr(cfg, "intermediate_size", None),
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": getattr(cfg, "num_key_value_heads", cfg.num_attention_heads),
        "head_dim": head_dim,
        "max_position_embeddings": getattr(cfg, "max_position_embeddings", None),
        "rope_theta": getattr(cfg, "rope_theta", None),
    }


def environment_metadata(s: Session) -> dict:
    import huggingface_hub
    import numpy
    import tokenizers

    gpu = None
    if s.device == "cuda":
        p = torch.cuda.get_device_properties(0)
        gpu = {
            "name": p.name,
            "total_memory_mib": round(p.total_memory / 2**20),
            "compute_capability": f"{p.major}.{p.minor}",
            "driver": nvidia_smi("driver_version"),
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        }
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        try:
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or cpu
        except OSError:
            pass
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_id": MODEL_ID,
        "model_revision_requested": REVISION,
        "model_revision_loaded": s.revision,
        "device": s.device,
        "dtype": str(s.dtype).replace("torch.", ""),
        "inference_mode": "torch.inference_mode() + model.eval()",
        "gpu": gpu,
        "cpu": cpu,
        "torch_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "google_colab": "google.colab" in sys.modules,
        "torch_cuda": torch.version.cuda,
        "packages": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "huggingface_hub": huggingface_hub.__version__,
            "numpy": numpy.__version__,
        },
        "model_load_seconds": round(s.load_seconds, 2),
    }
