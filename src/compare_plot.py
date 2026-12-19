"""One chart comparing both models' coverage curves on the test set.

For every possible threshold: x = share of messages the model keeps,
y = accuracy on the kept messages. Higher and further right is better.
Usage: python -m src.compare_plot   (after calibrate has run for both models)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.cascade import coverage_curve
from src.metrics import softmax

fig, ax = plt.subplots(figsize=(6.4, 4.2))
for key, name in (("tfidf", "TF-IDF + logistic regression"), ("lora", "Qwen3-0.6B + LoRA")):
    d = Path("results") / key
    T = json.loads((d / "calibration.json").read_text())["temperature"]
    cov, acc, _ = coverage_curve(softmax(np.load(d / "test_logits.npy"), T), np.load(d / "test_labels.npy"))
    ax.plot(cov * 100, acc * 100, label=name, lw=2)
ax.axhline(97, ls="--", color="grey", lw=1)
ax.text(2, 97.3, "97% accuracy target", color="grey", fontsize=9)
ax.set_xlim(0, 100)
ax.set_ylim(85, 100.5)
ax.set_xlabel("Messages the small model keeps (%)")
ax.set_ylabel("Accuracy on kept messages (%)")
ax.set_title("At 97% accuracy, LoRA keeps far more messages than TF-IDF\n(Banking77 test set, 3,080 messages)", fontsize=10)
ax.legend(loc="lower left", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("results/coverage_comparison.png", dpi=150)
print("saved results/coverage_comparison.png")
