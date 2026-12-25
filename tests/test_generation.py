"""Generation, cache and streaming against the real model (CPU, FP32). Skipped when the pinned revision is not cached."""
import pytest
import torch

from kk_inference import MODEL_ID, PROMPT, REVISION

try:
    from huggingface_hub import try_to_load_from_cache
    CACHED = isinstance(try_to_load_from_cache(MODEL_ID, "config.json", revision=REVISION), str)
except Exception:  # pragma: no cover
    CACHED = False

pytestmark = [pytest.mark.model, pytest.mark.skipif(not CACHED, reason="model not cached")]


@pytest.fixture(scope="module")
def s():
    from kk_inference import load
    return load("cpu")


def test_full_vocab_softmax_sums_to_one(s):
    with torch.inference_mode():
        logits = s.model(**s.encode(PROMPT)).logits
    assert logits.shape == (1, 5, s.model.get_output_embeddings().weight.shape[0])
    p = torch.softmax(logits[0, -1].float(), -1)
    assert abs(float(p.double().sum()) - 1) < 1e-3   # FP32 rounding over 151,936 entries is ~1e-4


def test_cache_and_no_cache_choose_the_same_greedy_tokens(s):
    from kk_inference.generation import manual_generate
    a = manual_generate(s.model, s.tokenizer, PROMPT, 8, use_cache=False)
    b = manual_generate(s.model, s.tokenizer, PROMPT, 8, use_cache=True)
    assert [x.token_id for x in a.steps] == [x.token_id for x in b.steps]
    assert [x.context_tokens for x in a.steps] == list(range(5, 5 + len(a.steps)))
    assert [x.context_tokens for x in b.steps] == [5] + [1] * (len(b.steps) - 1)
    assert a.steps[0].text == " Paris"


def test_generation_is_bounded(s):
    from kk_inference.generation import MAX_NEW_TOKENS_LIMIT, check_prompt, manual_generate
    from kk_inference.sampling import SamplingSettings
    t = manual_generate(s.model, s.tokenizer, PROMPT, 10**6, SamplingSettings(temperature=1.0, seed=1), use_cache=True)
    assert len(t.steps) <= MAX_NEW_TOKENS_LIMIT
    with pytest.raises(ValueError):
        check_prompt(s.tokenizer, "word " * 400)
    with pytest.raises(ValueError):
        check_prompt(s.tokenizer, "   ")


def test_cache_inspection_matches_config(s):
    from kk_inference.generation import describe_cache, theoretical_cache_bytes
    with torch.inference_mode():
        out = s.model(**s.encode(PROMPT), use_cache=True)
    from kk_inference.generation import returned_cache
    d = describe_cache(returned_cache(out))
    cfg = s.model.config
    assert d["layers"] == cfg.num_hidden_layers
    assert d["key_shape_layer0"] == [1, cfg.num_key_value_heads, 5, cfg.hidden_size // cfg.num_attention_heads]
    assert d["measured_bytes"] == theoretical_cache_bytes(cfg, 5, 4)


def test_eos_ids_include_both_qwen_ends(s):
    from kk_inference.generation import eos_ids
    assert {151645, 151643} <= eos_ids(s.model, s.tokenizer)


def test_stream_returns_text_and_no_error(s):
    from kk_inference.generation import stream_generate
    from kk_inference.sampling import SamplingSettings
    r = stream_generate(s.model, s.tokenizer, dict(s.encode(PROMPT)), SamplingSettings(greedy=True), 6)
    assert r.error is None and r.new_tokens == 6 and r.text.startswith(" Paris")


def test_model_info_counts_tied_weights_once(s):
    from kk_inference import model_info
    info = model_info(s)
    assert info["tied_embeddings"] is True
    assert info["parameter_bytes"] == info["parameters"] * 4
    assert info["output_vocab"] == 151936 and info["tokenizer_vocab"] < info["output_vocab"]
