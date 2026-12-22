"""FastAPI service: small model first, LLM only when unsure. Three fine-tuned models to choose from.

    uvicorn src.serve:app --port 8000
    curl -X POST localhost:8000/classify -H 'content-type: application/json' \
         -d '{"text": "my card got eaten by the ATM", "model": "mmbert"}'

Models (each one's LoRA adapter, temperature and threshold live in results/<folder>):
    mmbert         mmBERT-small + LoRA, English + Hinglish     (results/mmbert, multilingual)
    modernbert     ModernBERT-base + LoRA, English + Hinglish  (results/modernbert)
    qwen_hinglish  Qwen3-0.6B-Base + LoRA, English + Hinglish  (results/qwen_hinglish)
    qwen           Qwen3-0.6B-Base + LoRA, original English-only adapter (results/lora)
Models whose folder has no calibration.json yet are hidden.

A model is loaded the first time it is used. Only MAX_LOADED models stay in
memory at once (default 2), so the app fits on an 8 GB laptop.

Env: DEFAULT_MODEL (default mmbert), MAX_LOADED, ADAPTER_DIR / RESULTS_DIR (override
     the qwen paths, e.g. with an HF Hub repo id), GEMINI_API_KEY (optional; without
     it, low-confidence messages are returned with routed_to="needs_review").
"""
from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from peft import AutoPeftModelForSequenceClassification
from pydantic import BaseModel
from transformers import AutoTokenizer

from src.data import label_names

REGISTRY = {  # key -> (display name, results folder)
    "mmbert": ("mmBERT-small + LoRA (140M, multilingual, English + Hinglish)", "results/mmbert"),
    "modernbert": ("ModernBERT-base + LoRA (150M, English + Hinglish)", "results/modernbert"),
    "qwen_hinglish": ("Qwen3-0.6B + LoRA (600M, English + Hinglish)", "results/qwen_hinglish"),
    "qwen": ("Qwen3-0.6B + LoRA (600M, original, English only)", os.environ.get("RESULTS_DIR", "results/lora")),
}
AVAILABLE = {k: v for k, v in REGISTRY.items() if (Path(v[1]) / "calibration.json").exists()}
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "mmbert")  # best on Hinglish, and the smallest
if DEFAULT_MODEL not in AVAILABLE:
    DEFAULT_MODEL = next(iter(AVAILABLE))
MAX_LOADED = int(os.environ.get("MAX_LOADED", "2"))
NAMES = label_names()
_loaded: OrderedDict[str, dict] = OrderedDict()


def settings(key: str) -> dict:
    results = Path(AVAILABLE[key][1])
    cas = json.loads((results / "cascade.json").read_text())
    return {"T": json.loads((results / "calibration.json").read_text())["temperature"],
            "threshold": cas["test"]["threshold"]}


def get_model(key: str) -> dict:
    if key in _loaded:
        _loaded.move_to_end(key)
        return _loaded[key]
    while len(_loaded) >= MAX_LOADED:
        _loaded.popitem(last=False)  # forget the least recently used model to free memory
    results = Path(AVAILABLE[key][1])
    adapter = os.environ.get("ADAPTER_DIR", str(results / "adapter")) if key == "qwen" else str(results / "adapter")
    tok = AutoTokenizer.from_pretrained(adapter)
    # merge_and_unload folds the LoRA update B@A into the base weights: same outputs, no extra latency
    model = AutoPeftModelForSequenceClassification.from_pretrained(
        adapter, num_labels=len(NAMES), dtype=torch.float32).merge_and_unload().eval()
    model.config.pad_token_id = tok.pad_token_id  # the head needs it to find the last real token (decoders)
    _loaded[key] = {"tok": tok, "model": model, **settings(key)}
    return _loaded[key]


THRESHOLD = settings(DEFAULT_MODEL)["threshold"]  # kept for older callers
app = FastAPI(title="TriageLM")


class Req(BaseModel):
    text: str
    model: str | None = None


def ask_llm(text: str) -> str | None:
    if not os.environ.get("GEMINI_API_KEY"):
        return None
    from google import genai

    client = genai.Client()
    prompt = ("Classify the banking customer message into one intent from this list:\n"
              + "\n".join(NAMES) + f"\n\nMessage: {text}\nAnswer with the intent name only.")
    resp = client.models.generate_content(model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
                                          contents=prompt)
    return (resp.text or "").strip()


@app.get("/models")
def models():
    return {"default": DEFAULT_MODEL, "models": {k: v[0] for k, v in AVAILABLE.items()}}


@app.post("/classify")
def classify(req: Req):
    key = req.model or DEFAULT_MODEL
    if key not in AVAILABLE:
        raise HTTPException(400, f"unknown model {key!r}; choose one of {list(AVAILABLE)}")
    m = get_model(key)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = m["model"](**m["tok"](req.text, return_tensors="pt", truncation=True, max_length=48)).logits[0]
    probs = torch.softmax(logits / m["T"], dim=-1)
    conf, idx = probs.max(dim=-1)
    top3 = torch.topk(probs, 3)
    out = {
        "model": key,
        "intent": NAMES[int(idx)],
        "confidence": round(float(conf), 4),
        "threshold": round(m["threshold"], 4),
        "top3": [{"intent": NAMES[int(i)], "p": round(float(p), 4)} for p, i in zip(top3.values, top3.indices)],
        "routed_to": "small_model",
        "small_model_ms": round((time.perf_counter() - t0) * 1000, 1),
    }
    if float(conf) < m["threshold"]:
        llm = ask_llm(req.text)
        out["routed_to"] = "llm" if llm else "needs_review"
        if llm:
            out["intent"] = llm
    return out
