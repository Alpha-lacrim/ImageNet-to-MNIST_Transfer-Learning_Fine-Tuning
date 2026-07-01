from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision import models


SUPPORTED_MODELS = ("vgg16", "resnet50")


def _resolve_weights(model_name: str, pretrained: bool) -> Any:
    if not pretrained:
        return None

    try:
        if model_name == "vgg16":
            return models.VGG16_Weights.DEFAULT
        if model_name == "resnet50":
            return models.ResNet50_Weights.DEFAULT
    except AttributeError:
        return True

    raise ValueError(f"Unsupported model: {model_name}")


def _load_base_model(model_name: str, weights: Any) -> nn.Module:
    kwargs = {"weights": weights}
    if weights is True:
        kwargs = {"pretrained": True}

    try:
        if model_name == "vgg16":
            return models.vgg16(**kwargs)
        if model_name == "resnet50":
            return models.resnet50(**kwargs)
    except TypeError:
        pretrained = weights is not None
        if model_name == "vgg16":
            return models.vgg16(pretrained=pretrained)
        if model_name == "resnet50":
            return models.resnet50(pretrained=pretrained)

    raise ValueError(f"Unsupported model: {model_name}")


def _weights_baseline(model_name: str, weights: Any) -> dict[str, Any]:
    fallback = {
        "vgg16": {"imagenet_top1": 71.592, "imagenet_top5": 90.382},
        "resnet50": {"imagenet_top1": 76.130, "imagenet_top5": 92.862},
    }
    baseline = {
        "imagenet_top1": None,
        "imagenet_top5": None,
        "baseline_source": "torchvision ImageNet weights metadata",
    }

    meta = getattr(weights, "meta", None)
    if isinstance(meta, dict):
        metrics = meta.get("_metrics", {}).get("ImageNet-1K", {})
        baseline["imagenet_top1"] = metrics.get("acc@1")
        baseline["imagenet_top5"] = metrics.get("acc@5")

    if baseline["imagenet_top1"] is None:
        baseline.update(fallback[model_name])
        baseline["baseline_source"] = "common torchvision ImageNet-1K reference"

    return baseline


def create_model(
    model_name: str,
    num_classes: int = 10,
    pretrained: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    model_name = model_name.lower()
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model {model_name}. Choose from {SUPPORTED_MODELS}.")

    weights = _resolve_weights(model_name, pretrained)
    model = _load_base_model(model_name, weights)
    baseline = _weights_baseline(model_name, weights)

    if model_name == "vgg16":
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)
    elif model_name == "resnet50":
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    return model, baseline


def set_feature_extraction(model: nn.Module, model_name: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in _classifier_parameters(model, model_name):
        parameter.requires_grad = True


def set_fine_tuning(model: nn.Module, model_name: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in _classifier_parameters(model, model_name):
        parameter.requires_grad = True

    if model_name == "vgg16":
        # VGG16 feature indices 17: cover convolutional blocks 4 and 5.
        for layer in model.features[17:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
    elif model_name == "resnet50":
        for layer in (model.layer3, model.layer4):
            for parameter in layer.parameters():
                parameter.requires_grad = True
    else:
        raise ValueError(f"Unsupported model: {model_name}")


def _classifier_parameters(model: nn.Module, model_name: str):
    if model_name == "vgg16":
        return model.classifier[6].parameters()
    if model_name == "resnet50":
        return model.fc.parameters()
    raise ValueError(f"Unsupported model: {model_name}")


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {"total_params": total, "trainable_params": trainable}


def architecture_summary(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
) -> str:
    try:
        from torchinfo import summary

        was_training = model.training
        model.eval()
        text = str(
            summary(
                model,
                input_size=input_size,
                depth=4,
                col_names=("input_size", "output_size", "num_params", "trainable"),
                verbose=0,
            )
        )
        model.train(was_training)
        return text
    except Exception as exc:
        return f"torchinfo summary failed: {exc}\n\n{model}"


def save_architecture_summary(model: nn.Module, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(architecture_summary(model), encoding="utf-8")
    return output_path

