"""Library checks that need no model: Transformers-equivalent sampling, settings, export schema, charts, notebook build."""
import json
import math

import matplotlib
import pytest
import torch

matplotlib.use("Agg")

from kk_inference import sampling as S
from kk_inference import viz
from kk_inference.export import RESULT_NAMES, validate_result


def _hf(logits, temperature=1.0, top_k=None, top_p=None):
    """The installed transformers warpers, in generate()'s order."""
    from transformers.generation.logits_process import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper
    x = logits[None].clone()
    ids = torch.zeros((1, 1), dtype=torch.long)
    x = TemperatureLogitsWarper(temperature)(ids, x)
    if top_k:
        x = TopKLogitsWarper(top_k=top_k, min_tokens_to_keep=1)(ids, x)
    if top_p is not None and top_p < 1:
        x = TopPLogitsWarper(top_p=top_p, min_tokens_to_keep=1)(ids, x)
    return x[0]


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("t,k,p", [(1.0, 5, None), (0.7, None, 0.8), (1.5, 20, 0.9), (0.3, 3, 0.5), (2.0, 50, 0.95), (1.0, None, 0.05)])
def test_warp_matches_transformers(seed, t, k, p):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(2000, generator=g) * 3
    ours = S.warp(logits, S.SamplingSettings(temperature=t, top_k=k, top_p=p))
    theirs = _hf(logits, t, k, p)
    assert torch.equal(torch.isinf(ours), torch.isinf(theirs))
    keep = ~torch.isinf(ours)
    assert torch.allclose(ours[keep], theirs[keep])


def test_top_k_keeps_ties_like_transformers():
    logits = torch.tensor([3.0, 2.0, 2.0, 2.0, 1.0])
    ours = S.apply_top_k(logits, 2)
    assert int((~torch.isinf(ours)).sum()) == 4          # the three tied at the 2nd score all survive
    assert torch.equal(torch.isinf(ours), torch.isinf(_hf(logits, top_k=2)))


def test_top_p_boundary_and_min_keep():
    logits = torch.log(torch.tensor([0.5, 0.3, 0.2]))
    for p in (0.5, 0.8, 0.81, 1e-6):
        assert torch.equal(torch.isinf(S.apply_top_p(logits, p)), torch.isinf(_hf(logits, top_p=p)))
    assert int((~torch.isinf(S.apply_top_p(logits, 1e-6))).sum()) == 1


def test_distribution_sums_to_one_and_is_nonempty():
    logits = torch.randn(151936)
    for s in [S.SamplingSettings(temperature=t, top_k=k, top_p=p) for t in (0.2, 1, 2) for k in (None, 1, 50) for p in (None, 0.1, 0.9)]:
        d = S.distribution(logits, s)
        assert math.isclose(float(d.double().sum()), 1.0, abs_tol=1e-3)  # FP32 over a full vocabulary
        assert int((d > 0).sum()) >= 1


def test_greedy_is_argmax_not_division_by_zero():
    logits = torch.tensor([0.1, 5.0, 4.9])
    d = S.distribution(logits, S.SamplingSettings(greedy=True))
    assert d.tolist() == [0.0, 1.0, 0.0]
    with pytest.raises(ValueError):
        S.apply_temperature(logits, 0)


def test_generate_kwargs_override_model_defaults():
    kw = S.SamplingSettings(temperature=1.2).generate_kwargs()
    assert kw == dict(do_sample=True, temperature=1.2, top_k=0, top_p=1.0, repetition_penalty=1.0)
    assert S.SamplingSettings(greedy=True).generate_kwargs()["do_sample"] is False


def test_sampling_is_seeded_and_bounded():
    logits = torch.randn(100)
    s = S.SamplingSettings(temperature=1.0, seed=7)
    assert torch.equal(S.sample_many(logits, s, 50), S.sample_many(logits, s, 50))
    assert S.sample_many(logits, s, 10**9).numel() == 10_000


@pytest.mark.parametrize("bad", [dict(temperature=0.0), dict(temperature=9.0), dict(top_p=0.0), dict(top_p=1.5), dict(top_k=-1)])
def test_settings_validation(bad):
    with pytest.raises(ValueError):
        S.SamplingSettings(**bad).validate()


def test_result_schema():
    ok = {k: "x" for k in ("schema_version", "result", "experiment_id", "measurement_method", "model_id", "model_revision",
                           "device", "dtype", "hardware", "generated_at")}
    ok.update(status="ok", classification="measured", seed=0, data={"a": 1})
    assert validate_result(ok) == []
    assert "status ok but no data" in validate_result({**ok, "data": {}})
    assert validate_result({**ok, "status": "skipped", "data": None}) == []
    assert len(RESULT_NAMES) == 10


def test_charts_render_with_any_data(tmp_path):
    figs = [
        viz.dashboard([("a", "1", "token"), ("b", "2", "gpu")], "t"),
        viz.decoder_pipeline(24, {"ids": "(1, 5)"}, highlight="logits"),
        viz.token_cards([{"pos": i, "id": i, "text": t} for i, t in enumerate(["The", " capital", "\n", "長い"])]),
        viz.token_count_comparison([{"label": "a", "characters": 10, "tokens": 3}]),
        viz.embedding_heatmap(torch.randn(5, 24).numpy(), list("abcde"), 0, 896),
        viz.logits_and_probabilities([{"rank": 1, "id": 1, "text": " Paris", "logit": 20.0, "p": 0.5}, {"rank": 2, "id": 2, "text": " a", "logit": 18.0, "p": 0.1}], 0.4, 100, "x"),
        viz.softmax_illustration({"Paris": 4.0, "London": 2.4}),
        viz.temperature_comparison(["a", "b"], {"T=0.2": torch.tensor([0.9, 0.1]).numpy(), "greedy": torch.tensor([1.0, 0.0]).numpy()}),
        viz.top_k_view(["a", "b", "c"], [0.5, 0.3, 0.2], [0.625, 0.375, 0.0], 2),
        viz.top_p_view(["a", "b", "c"], [0.5, 0.3, 0.2], 0.8, 2),
        viz.sampling_explorer_chart(["a", "b"], [0.6, 0.4], [55, 45], 100, "T=1", 2),
        viz.autoregressive_timeline(["The"], [{"step": 1, "text": " Paris", "probability": 0.5, "context_tokens": 1}]),
        viz.cache_comparison([5, 6], [5, 1]),
        viz.kv_cache_growth([1, 2], [100, 200], [100, 200]),
        viz.gpu_memory_dashboard([{"label": "after_load", "torch_allocated_mib": 900, "torch_reserved_mib": 950, "torch_max_allocated_mib": 920, "device_used_mib": 1200}], 942),
    ]
    for i, f in enumerate(figs):
        assert viz.save(f, f"c{i}", tmp_path)
    assert len(list(tmp_path.glob("*.png"))) == len(figs)


def test_visible_whitespace():
    assert viz.visible(" a\n\tb") == "·a↵⇥b"
    assert viz.visible("🙂") == "U+1F642"          # glyph the chart font lacks -> code point, never an empty box
