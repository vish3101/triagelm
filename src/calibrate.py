"""Temperature scaling + reliability diagram.

A model is calibrated when, among predictions made with 90% confidence,
about 90% are correct. Fine-tuned networks are usually over-confident.
Temperature scaling divides the logits by one scalar T > 0, fitted by
minimising negative log-likelihood on the VALIDATION set. It never changes
which class wins, so accuracy is unchanged; only the confidences move.

Usage: python -m src.calibrate --logits-dir results/lora
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

from src.metrics import accuracy, ece, nll, reliability_bins, softmax


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    res = minimize_scalar(lambda t: nll(softmax(val_logits, t), val_labels),
                          bounds=(0.05, 10.0), method="bounded")
    return float(res.x)


def plot_reliability(before, after, labels, path: Path):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="perfect calibration")
    for probs, name in ((before, "before (T=1)"), (after, "after temperature scaling")):
        rows = reliability_bins(probs, labels)
        ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-", label=name)
    ax.set_xlabel("Mean confidence in bin")
    ax.set_ylabel("Accuracy in bin")
    ax.set_title("Reliability diagram, test set")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits-dir", default="results/lora")
    a = ap.parse_args()
    d = Path(a.logits_dir)
    vl, vy = np.load(d / "val_logits.npy"), np.load(d / "val_labels.npy")
    tl, ty = np.load(d / "test_logits.npy"), np.load(d / "test_labels.npy")

    T = fit_temperature(vl, vy)
    before, after = softmax(tl, 1.0), softmax(tl, T)
    report = {
        "temperature": T,
        "test_accuracy": accuracy(after, ty),
        "test_ece_before": ece(before, ty),
        "test_ece_after": ece(after, ty),
        "test_nll_before": nll(before, ty),
        "test_nll_after": nll(after, ty),
    }
    (d / "calibration.json").write_text(json.dumps(report, indent=2))
    plot_reliability(before, after, ty, d / "reliability.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
