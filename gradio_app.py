from __future__ import annotations

from typing import Dict, Iterable, Tuple

import gradio as gr
from PIL import Image

from model_inference import (
    CLASS_NAMES,
    DEFAULT_MODELS,
    DEVICE,
    MODEL_CHECKPOINTS,
    classify_image,
    validate_checkpoints,
)


def classify(
    image: Image.Image,
    model_names: Iterable[str],
    use_ensemble: bool,
) -> Tuple[Dict[str, float], str]:
    if image is None:
        raise gr.Error("Please upload a microscopy image first.")

    predicted_class, confidence, probabilities, model_label = classify_image(
        image=image,
        model_names=model_names,
        use_ensemble=use_ensemble,
    )
    rounded_probabilities = {
        class_name: round(probability, 6)
        for class_name, probability in probabilities.items()
    }
    summary = (
        f"Prediction: {predicted_class}\n"
        f"Confidence: {confidence:.2%}\n"
        f"Model: {model_label}\n"
        f"Device: {DEVICE}"
    )
    return rounded_probabilities, summary


with gr.Blocks(title="Immune Cell Classifier") as demo:
    gr.Markdown("# Immune Cell Classifier")
    gr.Markdown(
        "Upload a cell image and choose one or more checkpoint models for inference."
    )

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Cell image")
            model_input = gr.CheckboxGroup(
                choices=list(MODEL_CHECKPOINTS.keys()),
                value=DEFAULT_MODELS,
                label="Checkpoint model(s)",
            )
            ensemble_input = gr.Checkbox(value=True, label="Use soft-vote ensemble")
            classify_button = gr.Button("Classify", variant="primary")

        with gr.Column():
            label_output = gr.Label(num_top_classes=len(CLASS_NAMES), label="Probabilities")
            text_output = gr.Textbox(label="Result", lines=5)

    classify_button.click(
        classify,
        inputs=[image_input, model_input, ensemble_input],
        outputs=[label_output, text_output],
    )


if __name__ == "__main__":
    validate_checkpoints()
    demo.launch(server_name="127.0.0.1", server_port=7860)
