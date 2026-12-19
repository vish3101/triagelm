"""Selective prediction and the small-model-first cascade.

1. Coverage curve: sort test predictions by calibrated confidence; for each
   threshold, coverage = share of messages the small model keeps, and
   selective accuracy = accuracy on that kept share.
2. Threshold: chosen on VALIDATION as the lowest confidence at which the
   kept messages reach --target accuracy. Then applied unchanged to test.
3. Cascade on the LLM sample: kept messages use the small model, the rest
   use the LLM's real zero-shot answer (results/llm_zero_shot.jsonl).
   Cost uses real token counts from that run and prices YOU enter from the
   provider's pricing page (the free tier costs 0, but report the paid-tier
   equivalent so the saving means something at scale).

Usage:
    python -m src.cascade --target 0.97 --in-price 0.30 --out-price 2.50
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.metrics import softmax


def coverage_curve(probs: np.ndarray, labels: np.ndarray):
    conf = probs.max(1)
    correct = probs.argmax(1) == labels
    order = np.argsort(-conf)
    kept_correct = np.cumsum(correct[order])
    n = np.arange(1, len(order) + 1)
    return n / len(order), kept_correct / n, conf[order]


def pick_threshold(probs: np.ndarray, labels: np.ndarray, target: float) -> float:
    cov, acc, conf_sorted = coverage_curve(probs, labels)
    ok = np.where(acc >= target)[0]
    if len(ok) == 0:
        return 1.01  # nothing reaches the target: send everything to the LLM
    return float(conf_sorted[ok.max()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits-dir", default="results/lora")
    ap.add_argument("--llm-file", default="results/llm_zero_shot.jsonl")
    ap.add_argument("--target", type=float, default=0.97)
    ap.add_argument("--in-price", type=float, default=None, help="USD per 1M input tokens (LLM step only)")
    ap.add_argument("--out-price", type=float, default=None, help="USD per 1M output tokens (LLM step only)")
    a = ap.parse_args()
    d = Path(a.logits_dir)
    T = json.loads((d / "calibration.json").read_text())["temperature"]
    vp = softmax(np.load(d / "val_logits.npy"), T)
    vy = np.load(d / "val_labels.npy")
    tp = softmax(np.load(d / "test_logits.npy"), T)
    ty = np.load(d / "test_labels.npy")

    thr = pick_threshold(vp, vy, a.target)
    keep = tp.max(1) >= thr
    small_pred = tp.argmax(1)
    test_report = {
        "threshold": thr,
        "test_coverage": float(keep.mean()),
        "test_selective_accuracy": float((small_pred[keep] == ty[keep]).mean()) if keep.any() else None,
        "test_small_only_accuracy": float((small_pred == ty).mean()),
    }

    # Same rule at several targets, so the trade-off is visible (all thresholds from validation).
    test_report["by_target"] = {}
    for tgt in (0.95, 0.97, 0.98, 0.99):
        t_ = pick_threshold(vp, vy, tgt)
        k_ = tp.max(1) >= t_
        test_report["by_target"][str(tgt)] = {
            "threshold": t_,
            "test_coverage": float(k_.mean()),
            "test_selective_accuracy": float((small_pred[k_] == ty[k_]).mean()) if k_.any() else None,
        }

    report = {"target_accuracy": a.target, "test": test_report}
    llm_path = Path(a.llm_file)
    if llm_path.exists() and a.in_price is not None and a.out_price is not None:
        report["llm_sample"] = llm_cascade(llm_path, keep, small_pred, ty, a.in_price, a.out_price)
    else:
        report["llm_sample"] = "not run: needs results/llm_zero_shot.jsonl (python -m src.baselines llm) and --in-price/--out-price"
    (d / "cascade.json").write_text(json.dumps(report, indent=2))
    plot_coverage(tp, ty, test_report, thr, d / "coverage.png")
    print(json.dumps(report, indent=2))


def llm_cascade(llm_path, keep, small_pred, ty, in_price, out_price) -> dict:
    """Kept messages use the small model, the rest use the LLM's real answer."""
    rows = [json.loads(l) for l in llm_path.read_text().splitlines()]
    idx = np.array([r["test_index"] for r in rows])
    llm_pred = np.array([r["pred"] for r in rows])
    y = ty[idx]
    k = keep[idx]
    cascade_pred = np.where(k, small_pred[idx], llm_pred)
    cost_per_call = np.array([
        (r["input_tokens"] or 0) * in_price / 1e6 + (r["output_tokens"] or 0) * out_price / 1e6
        for r in rows
    ])
    llm_lat = np.array([r["latency_s"] for r in rows])
    return {
        "n": len(rows),
        "accuracy_llm_only": float((llm_pred == y).mean()),
        "accuracy_small_only": float((small_pred[idx] == y).mean()),
        "accuracy_cascade": float((cascade_pred == y).mean()),
        "share_sent_to_llm": float((~k).mean()),
        "llm_cost_per_1000_llm_only_usd": float(cost_per_call.mean() * 1000),
        "llm_cost_per_1000_cascade_usd": float(cost_per_call[~k].sum() / len(rows) * 1000),
        "p50_llm_latency_s": float(np.median(llm_lat)),
    }


def plot_coverage(tp, ty, test_report, thr, path):
    cov, acc, _ = coverage_curve(tp, ty)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(cov, acc)
    ax.axvline(test_report["test_coverage"], ls="--", color="grey")
    ax.set_xlabel("Coverage (share handled by the small model)")
    ax.set_ylabel("Accuracy on handled messages")
    ax.set_title(f"Selective accuracy, test set (threshold {thr:.2f})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
