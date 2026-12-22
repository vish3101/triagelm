"""Coverage curves of every model on the English test set, and accuracy on English vs Hinglish.

Coverage curve: for every possible threshold, x = share of messages the model keeps,
y = accuracy on the kept messages. Higher and further right is better.
Usage: python -m src.compare_plot   (after calibrate, and eval_hinglish for the bar chart)
Writes results/coverage_comparison.png and results/hinglish_comparison.png.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.cascade import coverage_curve
from src.metrics import softmax

MODELS = {
    "tfidf": "TF-IDF + logistic regression",
    "lora": "Qwen3-0.6B (English only)",
    "qwen_hinglish": "Qwen3-0.6B",
    "modernbert": "ModernBERT-base",
    "mmbert": "mmBERT-small",
}
present = {k: v for k, v in MODELS.items() if (Path("results") / k / "calibration.json").exists()}

fig, ax = plt.subplots(figsize=(6.8, 4.4))
for key, name in present.items():
    d = Path("results") / key
    T = json.loads((d / "calibration.json").read_text())["temperature"]
    cov, acc, _ = coverage_curve(softmax(np.load(d / "test_logits.npy"), T), np.load(d / "test_labels.npy"))
    ax.plot(cov * 100, acc * 100, label=name, lw=1.2 if key in ("tfidf", "lora") else 2,
            ls="--" if key in ("tfidf", "lora") else "-")
ax.axhline(97, ls=":", color="grey", lw=1)
ax.text(2, 97.3, "97% accuracy target", color="grey", fontsize=9)
ax.set_xlim(0, 100)
ax.set_ylim(85, 100.5)
ax.set_xlabel("Messages the small model keeps (%)")
ax.set_ylabel("Accuracy on kept messages (%)")
ax.set_title("Coverage vs accuracy, Banking77 English test set (3,080 messages)", fontsize=10)
ax.legend(loc="lower left", frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("results/coverage_comparison.png", dpi=150)
print("saved results/coverage_comparison.png")

rows = [(name, json.loads((Path("results") / k / "calibration.json").read_text())["test_accuracy"],
         json.loads((Path("results") / k / "hinglish.json").read_text())["accuracy"])
        for k, name in present.items() if (Path("results") / k / "hinglish.json").exists()]
if rows:
    fig, ax = plt.subplots(figsize=(7.2, 4))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r[1] * 100 for r in rows], 0.4, label="English (Banking77 test)")
    ax.bar(x + 0.2, [r[2] * 100 for r in rows], 0.4, label="Hinglish (held-out, 231 msgs)")
    for i, r in enumerate(rows):
        ax.text(i - 0.2, r[1] * 100 + 1, f"{r[1]:.0%}", ha="center", fontsize=8)
        ax.text(i + 0.2, r[2] * 100 + 1, f"{r[2]:.0%}", ha="center", fontsize=8)
    ax.set_xticks(x, [r[0] for r in rows], fontsize=8, rotation=12)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy on English vs Hinglish messages", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/hinglish_comparison.png", dpi=150)
    print("saved results/hinglish_comparison.png")
