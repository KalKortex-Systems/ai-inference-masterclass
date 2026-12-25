"""The sampling maths, on small hand-made logits. No model needed."""
import math

import pytest
import torch

from kk_inference.sampling import probabilities, top_k_filter, top_p_filter

LOGITS = torch.tensor([4.0, 2.4, 2.0, 1.7, 1.2])


def test_softmax_sums_to_one_and_keeps_order():
    p = probabilities(LOGITS)
    assert math.isclose(float(p.sum()), 1.0, rel_tol=1e-6)
    assert torch.equal(torch.argsort(p, descending=True), torch.arange(5))


def test_softmax_matches_formula():
    e = [math.exp(x) for x in LOGITS.tolist()]
    assert float(probabilities(LOGITS)[0]) == pytest.approx(e[0] / sum(e), rel=1e-6)


def test_temperature_sharpens_and_flattens():
    cold, base, hot = (float(probabilities(LOGITS, t)[0]) for t in (0.5, 1.0, 2.0))
    assert cold > base > hot


def test_temperature_must_be_positive():
    with pytest.raises(ValueError):
        probabilities(LOGITS, 0)


def test_top_k_keeps_k_and_renormalises():
    p = top_k_filter(probabilities(LOGITS), 2)
    assert int((p > 0).sum()) == 2
    assert set(torch.nonzero(p).flatten().tolist()) == {0, 1}
    assert math.isclose(float(p.sum()), 1.0, rel_tol=1e-6)


def test_top_p_keeps_smallest_set_reaching_p():
    base = probabilities(LOGITS)
    p = top_p_filter(base, 0.8)
    kept = torch.nonzero(p).flatten().tolist()
    mass = float(base[kept].sum())
    assert mass >= 0.8
    assert float(base[kept[:-1]].sum()) < 0.8          # one fewer would not reach p
    assert kept == list(range(len(kept)))              # the most likely ones


def test_top_p_always_keeps_the_best_token():
    p = top_p_filter(probabilities(torch.tensor([10.0, 0.0, 0.0])), 0.1)
    assert int((p > 0).sum()) == 1 and float(p[0]) == pytest.approx(1.0)
