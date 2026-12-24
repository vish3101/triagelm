# TriageLM

**Small fine-tuned models that route banking customer messages, in English and Hinglish, and know when they are unsure.**

TriageLM fine-tunes three open-source models with LoRA to classify 77 banking intents, calibrates their confidence with temperature scaling, and answers only the messages they are confident about. The rest go to a large LLM or a human. It handles romanized Hindi-English ("mera card kho gaya") as well as English, and the demo lets you pick the model or compare all of them side by side.

Every number below comes from a real run whose outputs are in `results/`. All models were trained on a laptop CPU (Intel i5-1235U, 8 GB RAM, no GPU).

## See it in action

![TriageLM demo](docs/images/triagelm_demo.gif)

*The Gradio demo running locally with mmBERT-small: an English and a Hinglish message, each classified with its confidence and routing decision.*

| Classify | Compare all models | Scoreboard |
| --- | --- | --- |
| ![Classify tab](docs/images/triagelm_classify.png) | ![Compare tab](docs/images/triagelm_compare.png) | ![Scoreboard tab](docs/images/triagelm_scoreboard.png) |

In the compare screenshot the Qwen rows show 4-5 s because the laptop (8 GB RAM) was swapping models in and out of memory; the measured latencies are in the table below.

Run it yourself: `python -m app.gradio_app`, then open http://127.0.0.1:7860.

## Results

| Model | Params | English accuracy (Banking77 test, 3,080) | Hinglish accuracy (held-out, 231) | English kept at the 97% target | Latency p50 (CPU, 1 msg) |
| --- | --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | - | 88.7% | 50.6% | 74.4% (97.7% correct) | 1.5 ms |
| Qwen3-0.6B + LoRA, English only | 600M | 91.7% | 38.5% | 90.5% (96.5% correct) | 334 ms |
| Qwen3-0.6B + LoRA | 600M | 93.1% | 79.2% | 88.7% (97.2% correct) | 277 ms |
| ModernBERT-base + LoRA | 150M | **93.2%** | 81.8% | 89.7% (97.5% correct) | 80 ms |
| **mmBERT-small + LoRA** | 140M | 92.6% | **90.9%** | **90.7%** (96.8% correct) | **42 ms** |

The last three rows were trained on Banking77 plus 910 Hinglish messages. "Kept at the 97% target" means the share of test messages the model answers itself, using a confidence threshold picked on validation to reach 97% accuracy; everything below the threshold is routed onward.

![English vs Hinglish](results/hinglish_comparison.png)

**What the numbers say**

- **Hinglish was the real gap.** The English-only Qwen model got 91.7% on English but 38.5% on Hinglish, below even TF-IDF, and it was confidently wrong: at its 97% threshold it kept 34.6% of Hinglish messages with only 72.5% of them correct.
- **Adding Hinglish training data fixed most of it.** The same Qwen model trained on English + Hinglish went from 38.5% to 79.2% on Hinglish, and also gained on English (91.7% to 93.1%).
- **A multilingual encoder does best.** mmBERT-small reaches 90.9% on Hinglish while staying at 92.6% on English. Its tokenizer keeps words like "mera", "gaya", "hai" whole, while English-centric tokenizers break them into fragments. It is also 4x smaller and about 7x faster than Qwen (42 ms vs about 300 ms per message on a laptop CPU), so it is the default model in the demo.
- **Calibration holds up.** After temperature scaling, every LoRA model has expected calibration error of 0.014 or below on English, so the routing threshold means what it says.

![Coverage comparison](results/coverage_comparison.png)

**Reproduced on a GPU.** All three LoRA models were retrained from scratch on Kaggle's free Tesla T4 with the same settings ([notebook](notebooks/train_kaggle.ipynb), scores and charts in [results/kaggle_run](results/kaggle_run)). Training took about 2 minutes per model there, against hours on the laptop CPU. A second run lands within about a point of the first, which is the normal run-to-run spread:

| Model | English, laptop → Kaggle | Hinglish, laptop → Kaggle | Kept at 97%, laptop → Kaggle (correct on kept) |
| --- | --- | --- | --- |
| Qwen3-0.6B + LoRA | 93.1% → 92.3% | 79.2% → 79.7% | 88.7% → 88.5% (97.4%) |
| ModernBERT-base + LoRA | 93.2% → 93.1% | 81.8% → 83.5% | 89.7% → 90.5% (97.2%) |
| mmBERT-small + LoRA | 92.6% → 91.9% | 90.9% → 92.6% | 90.7% → 85.1% (97.8%) |

The ranking does not change: mmBERT is best on Hinglish, ModernBERT is best on English. mmBERT's threshold came out stricter on the Kaggle run (0.82 vs 0.69), so it kept fewer messages but got more of them right. The demo and the table above use the laptop run.

For context, published full fine-tunes reach 93.7% (BERT) and 94.35% (ConvFiT) on Banking77 English ([ConvFiT, Table 2](https://arxiv.org/pdf/2109.10126)). These runs train under 3% of the weights for 2-3 CPU epochs.

## How it works

1. **Data** (`src/data.py`): [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) CSVs from PolyAI's GitHub; a stratified 10% validation split (1,001) carved from train (9,002 left). Label ids are the alphabetical order of intent names, which matches the Hugging Face copy.
2. **Hinglish** (`hinglish/`): hand-written romanized Hindi-English messages for all 77 intents. `test.tsv` (3 per intent, 231) was written first and kept apart; `train.tsv` (910) was written separately, and any training message too similar to a test message (difflib ratio >= 0.85) was removed. 2 per intent go to validation.
3. **Baseline** (`src/baselines.py`): TF-IDF (1-2 grams) + logistic regression. Optional zero-shot Gemini run with real latency and token counts.
4. **Fine-tune** (`src/train_lora.py`): LoRA rank 16, alpha 32, with a new 77-way classification head.
   - Qwen3-0.6B-Base: LoRA on q/k/v/o attention projections, 2 epochs, lr 3e-4.
   - ModernBERT-base and mmBERT-small: LoRA on the fused attention and MLP layers (Wqkv, Wo, Wi), head trained in full, 3 epochs, lr 5e-4.
   - All: cosine schedule, 5% warmup, batch 32, max 48 tokens, seed 42.
5. **Calibrate** (`src/calibrate.py`): temperature fitted on validation only; ECE, NLL and a reliability diagram on test.
6. **Route** (`src/cascade.py`): the confidence threshold is the lowest one that reaches a target accuracy on validation (95/97/98/99%); coverage is then measured on test.
7. **Evaluate on Hinglish** (`src/eval_hinglish.py`): accuracy and routing on the held-out Hinglish set, using each model's own temperature and threshold.
8. **Serve** (`src/serve.py`, `app/gradio_app.py`): FastAPI `/classify` with a `model` field, and a Gradio demo with a model picker, a side-by-side comparison tab and a scoreboard. LoRA is merged into the base weights at load time, so it adds no latency.

## Run it

```bash
python -m venv venv
venv\Scripts\activate            # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
python -m app.gradio_app         # demo at http://127.0.0.1:7860
```

`notebooks/run_local.ipynb` reproduces every number above from the trained adapters on a CPU (about 25 minutes), with its outputs saved.

## Retrain on a free GPU (Kaggle)

Training all three models takes many hours on a laptop CPU but well under an hour on Kaggle's free T4.

1. `python scripts/make_kaggle_zip.py` builds `triagelm_kaggle.zip` (code + Hinglish data).
2. On [kaggle.com](https://www.kaggle.com), verify your phone number (Settings), then **Datasets → New Dataset** and upload the zip.
3. **Code → New Notebook → File → Import Notebook** and choose `notebooks/train_kaggle.ipynb`.
4. **Add Input** → your dataset; **Session options** → Accelerator **GPU T4 x2**, Internet **On**.
5. **Save Version → Save & Run All**. When it finishes, download `triagelm_results.zip` from **Output** and unzip it into the project folder.

Command-line equivalent:

```bash
python -m src.data
python -m src.baselines tfidf
python -m src.train_lora --model jhu-clsp/mmBERT-small --epochs 3 --lr 5e-4 --out results/mmbert --hinglish
python -m src.calibrate --logits-dir results/mmbert
python -m src.cascade   --logits-dir results/mmbert
python -m src.eval_hinglish
python -m src.benchmark
python -m src.compare_plot
pytest -q
```

Optional LLM comparison (free Gemini key from Google AI Studio, put it in `.env` or the environment):

```bash
GEMINI_API_KEY=... python -m src.baselines llm --n 300
python -m src.cascade --logits-dir results/mmbert --in-price <USD per 1M input tokens> --out-price <USD per 1M output tokens>
```

```bash
uvicorn src.serve:app --port 8000
curl -X POST localhost:8000/classify -H 'content-type: application/json' -d '{"text": "mera card kho gaya", "model": "mmbert"}'
```

## Design decisions

- **Classification head, not generated text**: one forward pass, a probability for every class, no invalid labels.
- **Calibrate on validation, report on test**: fitting the temperature or threshold on test would overstate results.
- **Threshold from a target accuracy**: the business question is "what share can the small model handle at 97% accuracy?", not "what is the overall accuracy?".
- **Encoders next to a decoder**: a 140-150M encoder matches or beats the 600M Qwen decoder here, at a fraction of the latency and memory.
- **LoRA, not QLoRA**: trained without a GPU, and models of this size fit in memory at 32-bit. QLoRA is the path for 7B+ models on a T4.

## Limitations

- The Hinglish data is small and hand-written by one person, so the test set shares a writing style with the training set; real customer Hinglish is messier (spelling, slang, longer messages). Treat 90.9% as optimistic.
- Romanized Hinglish only; no Devanagari script yet.
- English thresholds are fitted on about 1,150 validation messages; at the 97% target the models land between 96.5% and 97.5% on test.
- No hyperparameter search, and only two runs per model (laptop CPU and Kaggle GPU), so error bars are rough. The Qwen + Hinglish run was interrupted and resumed from its epoch-1 checkpoint, so its training time is not comparable.
- No drift monitoring yet.

## Roadmap

- Real Hinglish customer messages and a Devanagari test set
- Run the Gemini zero-shot baseline and the full cascade cost comparison
- An Indian banking/insurance intent set
- Drift detection on the confidence distribution

## Future work

Ideas for where this project could go next, kept simple on purpose:

- **Fix Hinglish phrases like "fas gaya" being sent to the wrong intent.** Add 100-200 more Hinglish training examples for the confused intents (card_swallowed, card_not_working, declined_card_payment) and retrain on Kaggle.
- **Add a Devanagari (Hindi script) test set.** Translate ~300 test messages to Devanagari, evaluate all three models, and add a column to the results table.
- **Compare against a zero-shot LLM baseline.** Send the Banking77 test set to a hosted LLM with the list of 77 intents and measure accuracy, cost and latency.
- **Deploy the demo to Hugging Face Spaces.** Push mmBERT-small (the default model) to a free CPU Space so anyone can try it from the README.
