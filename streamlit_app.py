from __future__ import annotations

import pandas as pd
import streamlit as st
from PIL import Image

from model_inference import (
    CLASS_NAMES,
    DEFAULT_MODELS,
    DEVICE,
    MODEL_CHECKPOINTS,
    classify_image,
    validate_checkpoints,
)


st.set_page_config(
    page_title="Immune Cell Classifier",
    page_icon=":microscope:",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading checkpoint models...")
def check_files() -> bool:
    validate_checkpoints()
    return True


def probability_table(probabilities: dict[str, float]) -> pd.DataFrame:
    rows = [
        {"Class": class_name, "Probability": probabilities[class_name]}
        for class_name in CLASS_NAMES
    ]
    return pd.DataFrame(rows).sort_values("Probability", ascending=False)


check_files()

st.title("Immune Cell Classifier")
st.caption("Checkpoint-based image classification using DenseNet121, EfficientNet-B0, ResNet50, and a soft-vote ensemble.")

with st.sidebar:
    st.header("Model Settings")
    mode = st.radio(
        "Prediction mode",
        ["DenseNet + EfficientNet Ensemble", "Single model", "Custom model selection"],
        index=0,
    )

    if mode == "DenseNet + EfficientNet Ensemble":
        selected_models = list(DEFAULT_MODELS)
        use_ensemble = True
    elif mode == "Single model":
        selected_models = [
            st.selectbox("Model", list(MODEL_CHECKPOINTS.keys()), index=0)
        ]
        use_ensemble = False
    else:
        selected_models = st.multiselect(
            "Models",
            list(MODEL_CHECKPOINTS.keys()),
            default=list(DEFAULT_MODELS),
        )
        use_ensemble = st.checkbox("Average probabilities with soft voting", value=True)

    st.divider()
    st.write("Classes")
    for class_name in CLASS_NAMES:
        st.write(f"- {class_name}")
    st.divider()
    st.write(f"Device: `{DEVICE}`")

left, right = st.columns([1, 1], gap="large")

with left:
    uploaded_file = st.file_uploader(
        "Upload a microscopy image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded image", use_container_width=True)
    else:
        image = None
        st.info("Upload an image to run the classifier.")

with right:
    st.subheader("Prediction")

    if image is None:
        st.empty()
    elif not selected_models:
        st.warning("Select at least one model.")
    else:
        with st.spinner("Running inference..."):
            predicted_class, confidence, probabilities, model_label = classify_image(
                image=image,
                model_names=selected_models,
                use_ensemble=use_ensemble,
            )

        metric_left, metric_right = st.columns(2)
        metric_left.metric("Predicted class", predicted_class)
        metric_right.metric("Confidence", f"{confidence:.2%}")

        st.write(f"Model used: `{model_label}`")

        probabilities_df = probability_table(probabilities)
        st.bar_chart(probabilities_df.set_index("Class"))
        st.dataframe(
            probabilities_df.assign(
                Probability=probabilities_df["Probability"].map(lambda value: f"{value:.2%}")
            ),
            hide_index=True,
            use_container_width=True,
        )

st.divider()

info_left, info_right, info_third = st.columns(3)
with info_left:
    st.subheader("Preprocessing")
    st.write("Images are converted to RGB, resized to 224 x 224, transformed to tensors, and normalized with ImageNet mean and standard deviation.")

with info_right:
    st.subheader("Checkpoints")
    st.write("Each model architecture is rebuilt first, then its saved `.pt` checkpoint weights are loaded for inference.")

with info_third:
    st.subheader("Ensemble")
    st.write("The default final setting averages DenseNet121 and EfficientNet-B0 class probabilities, then selects the class with the highest average probability.")
