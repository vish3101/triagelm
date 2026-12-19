| Model | Test accuracy | ECE before -> after T | Coverage at 97% target | p50 latency (CPU, 1 msg) |
| --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | 88.7% | 0.168 -> 0.010 | 74.4% kept at 97.7% | 0.5 ms |
| TriageLM: Qwen3-0.6B + LoRA | 91.7% | 0.021 -> 0.014 | 90.5% kept at 96.5% | 134.3 ms |
