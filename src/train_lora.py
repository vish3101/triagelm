"""LoRA fine-tune of a small pretrained model (Qwen3, ModernBERT, mmBERT) with a classification head.

Runs on a laptop CPU (slow, see results/*/train_log.json) or much faster on a
free Kaggle T4: see notebooks/train_kaggle.ipynb.

Why a classification head instead of generating the label as text?
- One forward pass gives a probability for every one of the 77 intents.
- No parsing, no invalid labels, and the probabilities can be calibrated.

Outputs (in --out):
- adapter/            LoRA weights + classification head (small, push to HF Hub)
- val_logits.npy, test_logits.npy, val_labels.npy, test_labels.npy
- train_log.json      loss / accuracy per evaluation step
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from src.data import load_splits, load_splits_with_hinglish

# Default base model when --model is not given. Qwen3-0.6B-Base is a plain text LM;
# Qwen3.5-0.8B is an image + text model without a sequence-classification class.
# Models used in this project:
#   Qwen/Qwen3-0.6B-Base         600M, decoder              (results/lora, results/qwen_hinglish)
#   answerdotai/ModernBERT-base  149M, English encoder      (results/modernbert)
#   jhu-clsp/mmBERT-small        141M, multilingual encoder (results/mmbert)
CANDIDATES = ["Qwen/Qwen3-0.6B-Base"]
NUM_LABELS = 77


def load_model(name: str | None):
    names = [name] if name else CANDIDATES
    last_err = None
    for n in names:
        try:
            tok = AutoTokenizer.from_pretrained(n)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForSequenceClassification.from_pretrained(
                n, num_labels=NUM_LABELS, dtype=torch.float32
            )
            model.config.pad_token_id = tok.pad_token_id
            print(f"Loaded {n}")
            return n, tok, model
        except Exception as e:  # noqa: BLE001 - we want to try the next candidate
            print(f"Could not load {n} for classification: {e}")
            last_err = e
    raise RuntimeError(f"No candidate model loaded: {last_err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="HF model id; default tries CANDIDATES")
    ap.add_argument("--out", default="results/lora")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=48)  # median message is 11 tokens; 48 covers ~98.5%
    ap.add_argument("--hinglish", action="store_true",
                    help="add hinglish/train.tsv to train and validation (test stays English Banking77)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the last checkpoint in --out/checkpoints (after a crash or reboot)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model_name, tok, model = load_model(a.model)
    if model.config.model_type == "modernbert":
        # ModernBERT / mmBERT: fused attention (Wqkv, Wo) and MLP (Wi, Wo); "head" is the dense+norm
        # layer before the classifier, trained in full like the classifier itself.
        targets, extra_modules = ["Wqkv", "Wo", "Wi"], ["head"]
    else:  # Qwen-style decoders
        targets, extra_modules = ["q_proj", "k_proj", "v_proj", "o_proj"], None
    lora = LoraConfig(
        task_type="SEQ_CLS",
        r=a.rank,
        lora_alpha=2 * a.rank,
        lora_dropout=0.05,
        target_modules=targets,
        modules_to_save=extra_modules,
    )
    model = get_peft_model(model, lora)  # SEQ_CLS keeps the new head ("score") trainable
    model.print_trainable_parameters()

    s = load_splits_with_hinglish() if a.hinglish else load_splits()

    def to_ds(df):
        ds = Dataset.from_pandas(df[["text", "label"]].rename(columns={"label": "labels"}))
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=a.max_len), batched=True,
                      remove_columns=["text"])

    train, val, test = to_ds(s["train"]), to_ds(s["val"]), to_ds(s["test"])

    def compute_metrics(p):
        return {"accuracy": float((p.predictions.argmax(-1) == p.label_ids).mean())}

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=64,
        warmup_steps=0.05,  # transformers 5: a float < 1 is a ratio of total steps
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        save_total_limit=1,
        fp16=torch.cuda.is_available(),  # T4 has no bf16
        logging_steps=25,
        report_to="none",
        seed=42,
        train_sampling_strategy="group_by_length",  # batch similar-length messages together: less padding, faster on CPU
    )
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if a.resume else None)  # train_minutes then covers only the resumed part
    train_minutes = (time.time() - t0) / 60

    # transformers 5 applies the length-grouped (shuffled) sampler to evaluation too, which
    # would save logits in a different order from data/*.csv. Switch it off before predicting
    # so row i of the logits is message i of the CSV.
    trainer.args.train_sampling_strategy = "random"
    for name, ds in (("val", val), ("test", test)):
        pred = trainer.predict(ds)
        np.save(out / f"{name}_logits.npy", pred.predictions.astype(np.float32))
        np.save(out / f"{name}_labels.npy", pred.label_ids)
        print(name, pred.metrics)

    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    (out / "train_log.json").write_text(json.dumps({
        "base_model": model_name,
        "train_minutes": round(train_minutes, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "args": vars(a),
        "log_history": trainer.state.log_history,
    }, indent=2))


if __name__ == "__main__":
    main()
