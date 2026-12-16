"""Gradio UI over pipeline.run.

Owner: Phakphoom Wongchaiya.
"""

import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from pipeline import run


def display_name(label):
    """Take a full class name. Return a readable name, such as "Early blight"."""
    return label.split("___")[1].split(" ")[0].replace("_", " ").capitalize()


def describe(result):
    """Take a PipelineResult. Return the Markdown text that the user reads."""
    if not result["usable_leaf"]:
        return f"## Please try another photo\nUse a clear photo of one whole tomato leaf on a plain background. (Error: {result['recon_error']:.4f})"

    opinions = f"Photo says: {display_name(result['cnn_label'])}"
    if result["nlp_label"]:
        opinions += f". Text says: {display_name(result['nlp_label'])}"

    if result["abstain"]:
        title = "Uncertain: try a clearer photo or add more detail"
        opinions += "\n\nFor a reliable diagnosis, contact your local extension office."
    else:
        title = f"{display_name(result['label'])} ({result['confidence']:.0%} confidence)"

    return f"## {title}\n{opinions}\n\n**Care tips:** {result['tips']}"


def diagnose(photo, text):
    """Take a uint8 RGB photo and symptom text. Return the result text, rebuilt photo, healed image and warning image."""
    if photo is None:
        raise gr.Error("Add a photo of a tomato leaf first.")

    result = run(photo, text)
    return describe(result), result["reconstruction"], result.get("healed"), result.get("warning")


demo = gr.Interface(
    fn=diagnose,
    inputs=[
        gr.Image(type="numpy", label="Photo of one tomato leaf"),
        gr.Textbox(label="Symptoms (optional)", placeholder="brown rings on the lower leaves"),
    ],
    outputs=[
        gr.Markdown(),
        gr.Image(label="What the input check sees"),
        gr.Image(label="AI-generated illustration: healthy target"),
        gr.Image(label="AI-generated illustration: if it persists"),
    ],
    title="Plant Doctor",
    description="Diagnoses tomato leaf disease. This is a student project, not professional advice.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
