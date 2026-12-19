"""FastAPI service: small model first, LLM only when unsure.

    uvicorn src.serve:app --port 8000
    curl -X POST localhost:8000/classify -H 'content-type: application/json' \
         -d '{"text": "my card got eaten by the ATM"}'

Env: ADAPTER_DIR (default results/lora/adapter, or an HF Hub repo id),
     GEMINI_API_KEY (optional; without it, low-confidence messages are
     returned with routed_to="needs_review" instead of calling the LLM).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from fastapi import FastAPI
from peft import AutoPeftModelForSequenceClassification
from pydantic import BaseModel
from transformers import AutoTokenizer

from src.data import label_names

ADAPTER = os.environ.get("ADAPTER_DIR", "results/lora/adapter")
RESULTS = Path(os.environ.get("RESULTS_DIR", "results/lora"))
CAL = json.loads((RESULTS / "calibration.json").read_text())
CAS = json.loads((RESULTS / "cascade.json").read_text())
T, THRESHOLD = CAL["temperature"], CAS["test"]["threshold"]
NAMES = label_names()

tok = AutoTokenizer.from_pretrained(ADAPTER)
# merge_and_unload folds the LoRA update B@A into the base weights: same outputs, no extra latency
model = AutoPeftModelForSequenceClassification.from_pretrained(ADAPTER, num_labels=len(NAMES), dtype=torch.float32).merge_and_unload().eval()
model.config.pad_token_id = tok.pad_token_id  # the base config has no pad id; the head needs it to find the last real token
app = FastAPI(title="TriageLM")


class Req(BaseModel):
    text: str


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


@app.post("/classify")
def classify(req: Req):
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(**tok(req.text, return_tensors="pt", truncation=True, max_length=48)).logits[0]
    probs = torch.softmax(logits / T, dim=-1)
    conf, idx = probs.max(dim=-1)
    top3 = torch.topk(probs, 3)
    out = {
        "intent": NAMES[int(idx)],
        "confidence": round(float(conf), 4),
        "top3": [{"intent": NAMES[int(i)], "p": round(float(p), 4)} for p, i in zip(top3.values, top3.indices)],
        "routed_to": "small_model",
        "small_model_ms": round((time.perf_counter() - t0) * 1000, 1),
    }
    if float(conf) < THRESHOLD:
        llm = ask_llm(req.text)
        out["routed_to"] = "llm" if llm else "needs_review"
        if llm:
            out["intent"] = llm
    return out
