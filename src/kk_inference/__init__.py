"""kk_inference: helper package for the KalKortex AI Inference Optimization Masterclass notebooks.

The lesson code lives in the notebooks; this package holds the plumbing: device and precision policy, chart components,
Transformers-equivalent sampling maths, generation/cache/streaming helpers, widgets and result export.
"""
__version__ = "1.0.0"
from .config import CHAT_QUESTION, MODEL_ID, PROMPT, REVISION, SEEDS, STREAM_QUESTION
from .results import RESULTS_ROOT, main, rule, save, show
from .runtime import Session, environment_metadata, load, memory_snapshot, model_info, nvidia_smi, pick_device, pick_dtype, seed_everything, sync, timed

__all__ = [
    "CHAT_QUESTION", "MODEL_ID", "PROMPT", "REVISION", "SEEDS", "STREAM_QUESTION",
    "RESULTS_ROOT", "main", "rule", "save", "show",
    "Session", "environment_metadata", "load", "memory_snapshot", "model_info", "nvidia_smi", "seed_everything", "pick_device", "pick_dtype", "sync", "timed",
]
