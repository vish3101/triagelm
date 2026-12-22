"""Gradio demo: pick one of three fine-tuned models, or compare all of them on the same message.

    python -m app.gradio_app      then open http://127.0.0.1:7860

For a Hugging Face Space, copy this file as app.py together with src/ and the
results/<model> folders you want to offer (adapter, calibration.json, cascade.json).
The LLM fallback is off without an API key, so low-confidence messages show
"needs_review" instead.
"""
import json
from pathlib import Path

import gradio as gr

from src.serve import AVAILABLE, DEFAULT_MODEL, Req, classify

CHOICES = [(name, key) for key, (name, _) in AVAILABLE.items()]


def scoreboard() -> list[list]:
    rows = []
    for key, (name, folder) in AVAILABLE.items():
        d = Path(folder)
        cal = json.loads((d / "calibration.json").read_text())
        cov = json.loads((d / "cascade.json").read_text())["test"]["by_target"]["0.97"]["test_coverage"]
        hin = json.loads((d / "hinglish.json").read_text())["accuracy"] if (d / "hinglish.json").exists() else None
        rows.append([name, f"{cal['test_accuracy']:.1%}", f"{cov:.1%}", f"{hin:.1%}" if hin is not None else "n/a"])
    return rows


def run_one(text: str, model: str):
    r = classify(Req(text=text, model=model))
    table = [[x["intent"], x["p"]] for x in r["top3"]]
    route = f"{r['routed_to']} (confidence {r['confidence']:.2f}, threshold {r['threshold']:.2f}, {r['small_model_ms']} ms)"
    return r["intent"], route, table


def run_all(text: str):
    rows = []
    for key, (name, _) in AVAILABLE.items():
        r = classify(Req(text=text, model=key))
        rows.append([name, r["intent"], r["confidence"], r["routed_to"], r["small_model_ms"]])
    return rows


EXAMPLES = ["my card got eaten by the ATM", "why is there a fee on my transfer?",
            "mera card fas gaya hai", "ek hi cheez ke liye do baar paise kat gaye"]

with gr.Blocks(title="TriageLM") as demo:
    gr.Markdown("# TriageLM: a small model that knows when it is unsure\n"
                "Routes banking messages to one of 77 intents. Low-confidence messages go to a human or a large LLM.")
    with gr.Tab("Classify"):
        model = gr.Dropdown(CHOICES, value=DEFAULT_MODEL, label="Model")
        text = gr.Textbox(label="Customer message", placeholder="I was charged twice for the same coffee")
        btn = gr.Button("Classify", variant="primary")
        intent, route = gr.Textbox(label="Intent"), gr.Textbox(label="Routing")
        top3 = gr.Dataframe(headers=["intent", "probability"], label="Top 3")
        btn.click(run_one, [text, model], [intent, route, top3])
        text.submit(run_one, [text, model], [intent, route, top3])
        gr.Examples([[e] for e in EXAMPLES], inputs=text)
    with gr.Tab("Compare all models"):
        text2 = gr.Textbox(label="Customer message", placeholder="mera card fas gaya hai")
        btn2 = gr.Button("Compare", variant="primary")
        out2 = gr.Dataframe(headers=["model", "intent", "confidence", "routed_to", "ms"], label="Side by side")
        btn2.click(run_all, text2, out2)
        text2.submit(run_all, text2, out2)
        gr.Examples([[e] for e in EXAMPLES], inputs=text2)
    with gr.Tab("Scoreboard"):
        gr.Markdown("Measured on held-out test sets: Banking77 English (3,080 messages) and a hand-written "
                    "Hinglish set (231 messages, 3 per intent). Coverage = share of English messages the model "
                    "answers itself at the threshold chosen for 97% accuracy on validation.")
        gr.Dataframe(scoreboard(), headers=["model", "English accuracy", "English kept at 97% target",
                                            "Hinglish accuracy"], interactive=False)

if __name__ == "__main__":
    demo.launch()
