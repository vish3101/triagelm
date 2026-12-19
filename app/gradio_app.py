"""Gradio demo for Hugging Face Spaces (CPU is enough for a 0.6-0.8B model).

Copy this file as app.py into a Space, together with src/, results/lora/calibration.json
and results/lora/cascade.json, and set ADAPTER_DIR to your HF Hub adapter repo.
The LLM fallback is off in the public demo (no API key), so low-confidence
messages show "needs_review" instead.
"""
import gradio as gr

from src.serve import Req, THRESHOLD, classify


def run(text: str):
    r = classify(Req(text=text))
    table = [[x["intent"], x["p"]] for x in r["top3"]]
    route = f"{r['routed_to']} (confidence {r['confidence']:.2f}, threshold {THRESHOLD:.2f}, {r['small_model_ms']} ms)"
    return r["intent"], route, table


demo = gr.Interface(
    fn=run,
    inputs=gr.Textbox(label="Customer message", placeholder="I was charged twice for the same coffee"),
    outputs=[gr.Textbox(label="Intent"), gr.Textbox(label="Routing"),
             gr.Dataframe(headers=["intent", "probability"], label="Top 3")],
    title="TriageLM: a small model that knows when it is unsure",
    examples=[["my card got eaten by the ATM"], ["why is there a fee on my transfer?"],
              ["can I get a card in another colour"]],
)

if __name__ == "__main__":
    demo.launch()
