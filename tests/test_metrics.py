import numpy as np

from src.calibrate import fit_temperature
from src.cascade import pick_threshold
from src.metrics import ece, softmax


def test_softmax_rows_sum_to_one():
    p = softmax(np.random.default_rng(0).normal(size=(5, 77)))
    assert np.allclose(p.sum(1), 1.0)


def test_ece_zero_when_perfect():
    probs = np.eye(3)[[0, 1, 2, 0]]
    assert ece(probs, np.array([0, 1, 2, 0])) == 0.0


def test_temperature_shrinks_overconfident_logits():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 10, size=2000)
    logits = rng.normal(size=(2000, 10))
    noisy_correct = rng.random(2000) < 0.6
    logits[np.arange(2000), np.where(noisy_correct, y, (y + 1) % 10)] += 3
    logits *= 4  # make it over-confident
    T = fit_temperature(logits, y)
    assert T > 1.5
    assert ece(softmax(logits, T), y) < ece(softmax(logits, 1.0), y)


def test_threshold_reaches_target():
    probs = np.array([[0.99, 0.01], [0.9, 0.1], [0.6, 0.4], [0.55, 0.45]])
    labels = np.array([0, 0, 1, 0])
    thr = pick_threshold(probs, labels, target=1.0)
    assert thr == 0.9


def test_threshold_unreachable_sends_everything_to_llm():
    probs = np.array([[0.9, 0.1], [0.8, 0.2]])
    labels = np.array([1, 1])  # the model is always wrong
    assert pick_threshold(probs, labels, target=0.9) > 1.0


def test_temperature_does_not_change_predictions():
    logits = np.random.default_rng(2).normal(size=(50, 77))
    assert (softmax(logits, 0.5).argmax(1) == softmax(logits, 3.0).argmax(1)).all()
