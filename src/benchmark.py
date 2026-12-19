"""Latency benchmark and the final results table.

Latency is measured one message at a time (batch size 1), the way a live
API call would see it, on the same 200 random test messages for every model.
Only the forward pass is timed for the LoRA model, plus tokenisation.

Usage: python -m src.benchmark --n 200
Writes results/summary.json and results/summary.md.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import torch

from src.data import load_splits

RESULTS = Path("results")


def time_calls(fn, texts) -> dict:
    fn(texts[0])  # warm-up: the first call pays one-off setup costs
    ms = []
    for t in texts:
        t0 = time.perf_counter()
        fn(t)
        ms.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--adapter", default="results/lora/adapter")
    a = ap.parse_args()
    torch.set_num_threads(4)
    test = load_splits()["test"]
    idx = np.random.default_rng(0).choice(len(test), size=a.n, replace=False)
    texts = test.loc[idx, "text"].tolist()

    lat = {}
    clf = joblib.load(RESULTS / "tfidf" / "tfidf_lr.joblib")
    lat["tfidf"] = time_calls(lambda t: clf.predict_proba([t]), texts)

    if Path(a.adapter).exists():
        from peft import AutoPeftModelForSequenceClassification
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.adapter)
        model = AutoPeftModelForSequenceClassification.from_pretrained(a.adapter, num_labels=77, dtype=torch.float32).eval()
        model.config.pad_token_id = tok.pad_token_id
        model = model.merge_and_unload()  # fold LoRA into the base weights: same output, faster

        def run(t):
            with torch.no_grad():
                return model(**tok(t, return_tensors="pt", truncation=True, max_length=48)).logits

        lat["lora"] = time_calls(run, texts)

    def load(p):
        p = Path(p)
        return json.loads(p.read_text()) if p.exists() else None

    summary = {
        "machine": f"{platform.processor() or platform.machine()}, {torch.get_num_threads()} CPU threads, no GPU",
        "latency_batch1": lat,
        "tfidf": {"calibration": load("results/tfidf/calibration.json"), "cascade": load("results/tfidf/cascade.json")},
        "lora": {"calibration": load("results/lora/calibration.json"), "cascade": load("results/lora/cascade.json"),
                 "train": {k: v for k, v in (load("results/lora/train_log.json") or {}).items() if k != "log_history"}},
        "llm": load("results/baseline_llm.json") or "not run (no API key in the build environment)",
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))

    rows = ["| Model | Test accuracy | ECE before -> after T | Coverage at 97% target | p50 latency (CPU, 1 msg) |",
            "| --- | --- | --- | --- | --- |"]
    for key, name in (("tfidf", "TF-IDF + logistic regression"), ("lora", "TriageLM: Qwen3-0.6B + LoRA")):
        cal, cas = summary[key]["calibration"], summary[key]["cascade"]
        if not cal:
            continue
        cov = cas["test"]["by_target"]["0.97"] if cas else None
        rows.append(f"| {name} | {cal['test_accuracy']:.1%} | {cal['test_ece_before']:.3f} -> {cal['test_ece_after']:.3f} "
                    f"| {cov['test_coverage']:.1%} kept at {cov['test_selective_accuracy']:.1%} |" if cov else "| n/a |")
        rows[-1] += f" {lat[key]['p50_ms']:.1f} ms |" if key in lat else " n/a |"
    (RESULTS / "summary.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))
    print(json.dumps(lat, indent=2))


if __name__ == "__main__":
    main()
