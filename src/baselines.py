"""Baselines.

1. TF-IDF + logistic regression: classic ML, CPU, seconds to train.
   Gives calibrated-ish probabilities we can compare to the LoRA model.
2. Zero-shot LLM (Gemini free tier) on a fixed random sample of the test set.
   Records prediction, latency and token usage per message, so the cascade
   simulation can use real numbers instead of guesses.

Usage:
    python -m src.baselines tfidf
    GEMINI_API_KEY=... python -m src.baselines llm --n 300
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.data import label_names, load_splits
from src.metrics import accuracy, ece, nll

RESULTS = Path("results")
SAMPLE_SEED = 7


def run_tfidf() -> dict:
    s = load_splits()
    clf = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
        LogisticRegression(max_iter=2000, C=10.0),
    )
    clf.fit(s["train"]["text"], s["train"]["label"])
    d = RESULTS / "tfidf"
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for split in ("val", "test"):
        probs = clf.predict_proba(s[split]["text"])
        y = s[split]["label"].to_numpy()
        out[split] = {"accuracy": accuracy(probs, y), "ece": ece(probs, y), "nll": nll(probs, y)}
        # log-probabilities act as "logits": softmax(log p / T) is temperature scaling,
        # so src.calibrate and src.cascade work on this baseline unchanged.
        np.save(d / f"{split}_logits.npy", np.log(np.clip(probs, 1e-12, 1.0)).astype(np.float32))
        np.save(d / f"{split}_labels.npy", y)
    (RESULTS / "baseline_tfidf.json").write_text(json.dumps(out, indent=2))
    joblib.dump(clf, d / "tfidf_lr.joblib")
    return out


def sample_indices(n: int, total: int) -> np.ndarray:
    return np.random.default_rng(SAMPLE_SEED).choice(total, size=n, replace=False)


def run_llm(n: int, model: str) -> dict:
    from google import genai  # pip install google-genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    names = label_names()
    s = load_splits()
    test = s["test"]
    idx = sample_indices(n, len(test))
    label_list = "\n".join(names)
    rows = []
    for i in idx:
        text = test.loc[i, "text"]
        prompt = (
            "Classify the banking customer message into exactly one intent from this list.\n"
            f"Intents:\n{label_list}\n\nMessage: {text}\n\n"
            "Answer with the intent name only."
        )
        t0 = time.perf_counter()
        resp = client.models.generate_content(model=model, contents=prompt)
        latency = time.perf_counter() - t0
        pred_name = (resp.text or "").strip().splitlines()[0].strip() if resp.text else ""
        pred = names.index(pred_name) if pred_name in names else -1
        usage = resp.usage_metadata
        rows.append({
            "test_index": int(i),
            "label": int(test.loc[i, "label"]),
            "pred": pred,
            "latency_s": latency,
            "input_tokens": getattr(usage, "prompt_token_count", None),
            "output_tokens": getattr(usage, "candidates_token_count", None),
        })
        time.sleep(4.5)  # stay under free-tier requests-per-minute limits
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "llm_zero_shot.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    acc = float(np.mean([r["pred"] == r["label"] for r in rows]))
    summary = {
        "model": model,
        "n": n,
        "accuracy": acc,
        "invalid_label_rate": float(np.mean([r["pred"] == -1 for r in rows])),
        "p50_latency_s": float(np.median([r["latency_s"] for r in rows])),
        "mean_input_tokens": float(np.mean([r["input_tokens"] or 0 for r in rows])),
    }
    (RESULTS / "baseline_llm.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["tfidf", "llm"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--model", default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
                    help="Check the current free-tier model name in Google AI Studio")
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    print(json.dumps(run_tfidf() if a.which == "tfidf" else run_llm(a.n, a.model), indent=2))
