| Model | English accuracy | Hinglish accuracy | ECE before -> after T | English kept at 97% target | p50 latency (CPU, 1 msg) |
| --- | --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | 88.7% | 50.6% | 0.168 -> 0.010 | 74.4% kept at 97.7% | 1.5 ms |
| Qwen3-0.6B + LoRA (English only) | 91.7% | 38.5% | 0.021 -> 0.014 | 90.5% kept at 96.5% | 334.4 ms |
| Qwen3-0.6B + LoRA (English + Hinglish) | 93.1% | 79.2% | 0.013 -> 0.013 | 88.7% kept at 97.2% | 276.9 ms |
| ModernBERT-base + LoRA (English + Hinglish) | 93.2% | 81.8% | 0.021 -> 0.008 | 89.7% kept at 97.5% | 80.3 ms |
| mmBERT-small + LoRA (English + Hinglish) | 92.6% | 90.9% | 0.036 -> 0.012 | 90.7% kept at 96.8% | 42.0 ms |
