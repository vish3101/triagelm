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


MODELS = {  # results folder -> display name
    "tfidf": "TF-IDF + logistic regression",
    "lora": "Qwen3-0.6B + LoRA (English only)",
    "qwen_hinglish": "Qwen3-0.6B + LoRA (English + Hinglish)",
    "modernbert": "ModernBERT-base + LoRA (English + Hinglish)",
    "mmbert": "mmBERT-small + LoRA (English + Hinglish)",
}


def load_json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def lora_runner(adapter: Path):
    from peft import AutoPeftModelForSequenceClassification
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(adapter)
    model = AutoPeftModelForSequenceClassification.from_pretrained(adapter, num_labels=77, dtype=torch.float32).eval()
    model.config.pad_token_id = tok.pad_token_id
    model = model.merge_and_unload()  # fold LoRA into the base weights: same output, faster

    def run(t):
        with torch.no_grad():
            return model(**tok(t, return_tensors="pt", truncation=True, max_length=48)).logits

    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    torch.set_num_threads(4)
    test = load_splits()["test"]
    idx = np.random.default_rng(0).choice(len(test), size=a.n, replace=False)
    texts = test.loc[idx, "text"].tolist()

    lat = {}
    for key in MODELS:
        d = RESULTS / key
        if key == "tfidf":
            clf = joblib.load(d / "tfidf_lr.joblib")
            lat[key] = time_calls(lambda t: clf.predict_proba([t]), texts)
        elif (d / "adapter").exists():
            lat[key] = time_calls(lora_runner(d / "adapter"), texts)  # one model in memory at a time
        print(key, lat.get(key), flush=True)

    summary = {
        "machine": f"{platform.processor() or platform.machine()}, {torch.get_num_threads()} CPU threads, no GPU",
        "latency_batch1": lat,
        "llm": load_json("results/baseline_llm.json") or "not run (needs GEMINI_API_KEY)",
    }
    for key in MODELS:
        d = RESULTS / key
        summary[key] = {"calibration": load_json(d / "calibration.json"), "cascade": load_json(d / "cascade.json"),
                        "hinglish": load_json(d / "hinglish.json")}
        if (d / "train_log.json").exists():
            summary[key]["train"] = {k: v for k, v in load_json(d / "train_log.json").items() if k != "log_history"}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))

    rows = ["| Model | English accuracy | Hinglish accuracy | ECE before -> after T | English kept at 97% target "
            "| p50 latency (CPU, 1 msg) |",
            "| --- | --- | --- | --- | --- | --- |"]
    for key, name in MODELS.items():
        cal, cas, hin = summary[key]["calibration"], summary[key]["cascade"], summary[key]["hinglish"]
        if not cal:
            continue
        cov = cas["test"]["by_target"]["0.97"]
        rows.append(f"| {name} | {cal['test_accuracy']:.1%} | {hin['accuracy']:.1%} | " if hin else
                    f"| {name} | {cal['test_accuracy']:.1%} | n/a | ")
        rows[-1] += (f"{cal['test_ece_before']:.3f} -> {cal['test_ece_after']:.3f} "
                     f"| {cov['test_coverage']:.1%} kept at {cov['test_selective_accuracy']:.1%} |")
        rows[-1] += f" {lat[key]['p50_ms']:.1f} ms |" if key in lat else " n/a |"
    (RESULTS / "summary.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
