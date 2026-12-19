# TriageLM

**A small fine-tuned model that routes banking customer messages, and knows when it is unsure.**

TriageLM fine-tunes Qwen3-0.6B with LoRA to classify 77 banking intents, calibrates its confidence with temperature scaling, and answers only the messages it is confident about. The rest go to a large LLM or a human. Every number below comes from a real run whose outputs are in `results/` (trained on a 4-core CPU, no GPU, December 2026).

## Results (Banking77 test set, 3,080 messages)

| Model | Test accuracy | ECE before -> after temperature | Kept at the 97% target (threshold from validation) | Latency p50 / p95 (CPU, 1 message) | Training |
| --- | --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | 88.7% | 0.168 -> 0.010 (T = 0.60) | 74.4% of messages, 97.7% correct | 0.5 / 0.6 ms | 20 s |
| **TriageLM: Qwen3-0.6B + LoRA** | **91.7%** | 0.021 -> 0.014 (T = 1.11) | **90.5% of messages, 96.5% correct** | 134 / 201 ms | 28.8 min, 4 CPU cores |
| Zero-shot LLM (Gemini) | not run yet (needs a free API key) | | | | |

On the test curves, at 99% accuracy on kept messages, LoRA keeps 71.9% of messages and TF-IDF keeps 62.9%.

![Coverage comparison](results/coverage_comparison.png)

Other plots: `results/lora/reliability.png`, `results/lora/coverage.png`, and the same for `results/tfidf/`.

For context, published full fine-tunes reach 93.7% (BERT) and 94.35% (ConvFiT) on Banking77 ([ConvFiT, Table 2](https://arxiv.org/pdf/2109.10126)). This run trains 0.78% of the weights for 2 CPU epochs.

## How it works

1. **Data** (`src/data.py`): [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) CSVs from PolyAI's GitHub; a stratified 10% validation split (1,001) carved from train (9,002 left). Label ids are the alphabetical order of intent names, which matches the Hugging Face copy.
2. **Baseline** (`src/baselines.py`): TF-IDF (1-2 grams) + logistic regression. Optional zero-shot Gemini run with real latency and token counts.
3. **Fine-tune** (`src/train_lora.py`): LoRA rank 16, alpha 32, on q/k/v/o attention projections of Qwen3-0.6B-Base, with a new 77-way classification head. 4.67M trainable of 600.8M parameters. 2 epochs, lr 3e-4, cosine schedule, 5% warmup, batch 32, max 48 tokens.
4. **Calibrate** (`src/calibrate.py`): temperature fitted on validation only; ECE, NLL and a reliability diagram on test.
5. **Route** (`src/cascade.py`): the confidence threshold is the lowest one that reaches a target accuracy on validation (95/97/98/99%); coverage is then measured on test.
6. **Serve** (`src/serve.py`, `app/gradio_app.py`): FastAPI `/classify` and a Gradio demo. LoRA is merged into the base weights at load time, so it adds no latency.

## Reproduce

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m src.data
python -m src.baselines tfidf
python -m src.calibrate --logits-dir results/tfidf
python -m src.cascade   --logits-dir results/tfidf
python -m src.train_lora --model Qwen/Qwen3-0.6B-Base --epochs 2 --lr 3e-4   # ~30 min on 4 CPU cores, minutes on a T4
python -m src.calibrate --logits-dir results/lora
python -m src.cascade   --logits-dir results/lora
python -m src.benchmark
python -m src.compare_plot
pytest -q
uvicorn src.serve:app --port 8000
```

Optional LLM comparison (free Gemini key from Google AI Studio):

```bash
GEMINI_API_KEY=... python -m src.baselines llm --n 300
python -m src.cascade --logits-dir results/lora --in-price <USD per 1M input tokens> --out-price <USD per 1M output tokens>
```

```bash
curl -X POST localhost:8000/classify -H 'content-type: application/json' -d '{"text": "my card got eaten by the ATM"}'
# {"intent": "card_swallowed", "confidence": 0.9978, "routed_to": "small_model", ...}
```

## Design decisions

- **Classification head, not generated text**: one forward pass, a probability for every class, no invalid labels.
- **Calibrate on validation, report on test**: fitting the temperature or threshold on test would overstate results.
- **Threshold from a target accuracy**: the business question is "what share can the small model handle at 97% accuracy?", not "what is the overall accuracy?".
- **LoRA, not QLoRA, here**: no GPU in the build environment, and a 0.6B model fits in memory at 32-bit. QLoRA is the path for 7B+ models on a T4.

## Limitations

- One English dataset of short messages; real support traffic is longer, noisier and often in Hinglish.
- The threshold is fitted on 1,001 validation messages; at the 97% target it gave 96.5% on test.
- Two epochs, one seed, no hyperparameter search.
- No drift monitoring yet.

## Roadmap

- Run the Gemini zero-shot baseline and the full cascade cost comparison
- Hinglish messages and an Indian banking/insurance intent set
- Compare with a ModernBERT encoder fine-tune
- Drift detection on the confidence distribution
