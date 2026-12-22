"""Evaluate every trained model on the held-out Hinglish test set (hinglish/test.tsv).

Banking77 is English only, so this measures how well each model transfers to
romanized Hindi-English ("mera card kho gaya") without seeing any Hinglish in
training. Confidence uses each model's own temperature (fitted on English
validation) and its 97%-target threshold from cascade.json.

Usage: python -m src.eval_hinglish            (all models found in results/)
Writes results/<model>/hinglish.json and prints a comparison table.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import label_names
from src.metrics import ece, softmax

MODELS = {  # results folder -> display name
    "tfidf": "TF-IDF + logistic regression",
    "lora": "Qwen3-0.6B + LoRA (original, English only)",
    "qwen_hinglish": "Qwen3-0.6B + LoRA (English + Hinglish)",
    "modernbert": "ModernBERT-base + LoRA (English + Hinglish)",
    "mmbert": "mmBERT-small + LoRA (English + Hinglish)",
}


def load_test() -> tuple[list[str], np.ndarray]:
    df = pd.read_csv("hinglish/test.tsv", sep="\t")
    to_id = {n: i for i, n in enumerate(label_names())}
    return df["text"].tolist(), df["category"].map(to_id).to_numpy()


def logits_for(key: str, texts: list[str]) -> np.ndarray:
    d = Path("results") / key
    if key == "tfidf":
        import joblib

        clf = joblib.load(d / "tfidf_lr.joblib")
        return np.log(np.clip(clf.predict_proba(texts), 1e-12, None))  # log-probs act as logits
    from peft import AutoPeftModelForSequenceClassification
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(d / "adapter")
    model = AutoPeftModelForSequenceClassification.from_pretrained(d / "adapter", num_labels=77,
                                                                   dtype=torch.float32).merge_and_unload().eval()
    model.config.pad_token_id = tok.pad_token_id
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], return_tensors="pt", padding=True, truncation=True, max_length=48)
            out.append(model(**enc).logits.float().numpy())
    return np.concatenate(out)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="results folders to evaluate, e.g. mmbert modernbert (default: all)")
    only = ap.parse_args().only
    texts, y = load_test()
    rows = []
    for key, name in MODELS.items():
        d = Path("results") / key
        if not (d / "calibration.json").exists():
            continue
        if only and key not in only:
            if (d / "hinglish.json").exists():  # still show earlier results in the table
                rows.append((name, json.loads((d / "hinglish.json").read_text())))
            continue
        T = json.loads((d / "calibration.json").read_text())["temperature"]
        cas = json.loads((d / "cascade.json").read_text())["test"]
        thr = cas["threshold"]
        probs = softmax(logits_for(key, texts), T)
        pred, conf = probs.argmax(1), probs.max(1)
        keep = conf >= thr
        report = {
            "n": len(y),
            "accuracy": float((pred == y).mean()),
            "ece": float(ece(probs, y)),
            "threshold_97": thr,
            "coverage_at_97_threshold": float(keep.mean()),
            "accuracy_on_kept": float((pred[keep] == y[keep]).mean()) if keep.any() else None,
            "english_test_accuracy": json.loads((d / "calibration.json").read_text())["test_accuracy"],
        }
        (d / "hinglish.json").write_text(json.dumps(report, indent=2))
        rows.append((name, report))
        print(name, json.dumps(report))

    print("\n| Model | English test acc | Hinglish test acc | Hinglish kept at 97% threshold | Accuracy on kept |")
    print("| --- | --- | --- | --- | --- |")
    for name, r in rows:
        kept = f"{r['accuracy_on_kept']:.1%}" if r["accuracy_on_kept"] is not None else "n/a"
        print(f"| {name} | {r['english_test_accuracy']:.1%} | {r['accuracy']:.1%} | {r['coverage_at_97_threshold']:.1%} | {kept} |")


if __name__ == "__main__":
    main()
