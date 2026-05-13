from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints-20260509T050929Z-3-001" / "checkpoints"

CLASS_NAMES = ["B_Cells", "Macrophages", "T_Cells"]

MODEL_CHECKPOINTS = {
    "DenseNet121": CHECKPOINT_DIR / "densenet_best.pt",
    "EfficientNet-B0": CHECKPOINT_DIR / "efficientnet_best.pt",
    "ResNet50": CHECKPOINT_DIR / "resnet_best.pt",
}

DEFAULT_MODELS = ["DenseNet121", "EfficientNet-B0"]

IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


class CellResNet50(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        base_model = models.resnet50(weights=None)
        self.features = nn.Sequential(
            base_model.conv1,
            base_model.bn1,
            base_model.relu,
            base_model.maxpool,
            base_model.layer1,
            base_model.layer2,
            base_model.layer3,
            base_model.layer4,
        )
        self.avgpool = base_model.avgpool
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
            nn.Linear(256, len(CLASS_NAMES)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = get_device()
MODEL_CACHE: Dict[str, nn.Module] = {}


def build_model(model_name: str) -> nn.Module:
    if model_name == "DenseNet121":
        model = models.densenet121(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.classifier.in_features, len(CLASS_NAMES)),
        )
        return model

    if model_name == "EfficientNet-B0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, len(CLASS_NAMES)),
        )
        return model

    if model_name == "ResNet50":
        return CellResNet50()

    raise ValueError(f"Unknown model: {model_name}")


def load_model(model_name: str) -> nn.Module:
    if model_name in MODEL_CACHE:
        return MODEL_CACHE[model_name]

    checkpoint_path = MODEL_CHECKPOINTS[model_name]
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = build_model(model_name)
    state_dict = torch.load(checkpoint_path, map_location=DEVICE)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    MODEL_CACHE[model_name] = model
    return model


def prepare_image(image: Image.Image) -> torch.Tensor:
    image = image.convert("RGB")
    return IMAGE_TRANSFORM(image).unsqueeze(0).to(DEVICE)


def predict_with_model(model_name: str, image_tensor: torch.Tensor) -> torch.Tensor:
    model = load_model(model_name)
    with torch.no_grad():
        logits = model(image_tensor)
        return F.softmax(logits, dim=1).squeeze(0).detach().cpu()


def normalise_model_selection(model_names: Iterable[str] | str | None) -> List[str]:
    if model_names is None:
        return list(DEFAULT_MODELS)
    if isinstance(model_names, str):
        return [model_names]

    selected = list(model_names)
    return selected or list(DEFAULT_MODELS)


def format_probabilities(probabilities: torch.Tensor) -> Dict[str, float]:
    return {
        class_name: float(probabilities[idx])
        for idx, class_name in enumerate(CLASS_NAMES)
    }


def classify_image(
    image: Image.Image,
    model_names: Iterable[str] | str | None,
    use_ensemble: bool,
) -> Tuple[str, float, Dict[str, float], str]:
    selected_models = normalise_model_selection(model_names)
    image_tensor = prepare_image(image)

    per_model_probabilities = {
        model_name: predict_with_model(model_name, image_tensor)
        for model_name in selected_models
    }

    if use_ensemble and len(per_model_probabilities) > 1:
        probabilities = torch.stack(list(per_model_probabilities.values())).mean(dim=0)
        model_label = "Soft-vote ensemble: " + ", ".join(selected_models)
    else:
        first_model = selected_models[0]
        probabilities = per_model_probabilities[first_model]
        model_label = first_model

    predicted_idx = int(torch.argmax(probabilities).item())
    confidence = float(probabilities[predicted_idx])
    return (
        CLASS_NAMES[predicted_idx],
        confidence,
        format_probabilities(probabilities),
        model_label,
    )


def validate_checkpoints() -> None:
    for checkpoint_name, checkpoint_path in MODEL_CHECKPOINTS.items():
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"{checkpoint_name} checkpoint missing: {checkpoint_path}")
