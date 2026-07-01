from __future__ import annotations

from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from .data import denormalize_image_batch


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader,
    device: torch.device,
    collect_predictions: bool = False,
) -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    all_true: list[int] = []
    all_pred: list[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        predictions = logits.argmax(dim=1)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_examples += batch_size

        if collect_predictions:
            all_true.extend(labels.cpu().tolist())
            all_pred.extend(predictions.cpu().tolist())

    result = {
        "test_loss": total_loss / total_examples,
        "test_accuracy": total_correct / total_examples,
    }
    if collect_predictions:
        result["y_true"] = np.array(all_true)
        result["y_pred"] = np.array(all_pred)
    return result


def plot_training_curves(
    history: list[dict],
    output_path: str | Path,
    title: str,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    phases = list(dict.fromkeys(record["phase"] for record in history))

    for phase in phases:
        rows = [record for record in history if record["phase"] == phase]
        epochs = [record["epoch"] for record in rows]
        axes[0].plot(epochs, [record["train_loss"] for record in rows], marker="o", label=f"{phase} train")
        axes[0].plot(epochs, [record["val_loss"] for record in rows], marker="s", label=f"{phase} val")
        axes[1].plot(epochs, [record["train_accuracy"] for record in rows], marker="o", label=f"{phase} train")
        axes[1].plot(epochs, [record["val_accuracy"] for record in rows], marker="s", label=f"{phase} val")

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    try:
        from sklearn.metrics import confusion_matrix

        return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    except Exception:
        matrix = np.zeros((num_classes, num_classes), dtype=int)
        for actual, predicted in zip(y_true, y_pred):
            matrix[int(actual), int(predicted)] += 1
        return matrix


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_path: str | Path,
    title: str,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = _confusion_matrix(y_true, y_pred, len(class_names))

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    threshold = matrix.max() * 0.55 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            color = "white" if matrix[row, col] > threshold else "black"
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


@torch.no_grad()
def plot_misclassified_examples(
    model: nn.Module,
    loader,
    device: torch.device,
    class_names: list[str],
    output_path: str | Path,
    max_images: int = 16,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()

    wrong_images = []
    wrong_true = []
    wrong_pred = []

    for images, labels in loader:
        logits = model(images.to(device, non_blocking=True))
        predictions = logits.argmax(dim=1).cpu()
        mask = predictions != labels

        if mask.any():
            selected = mask.nonzero(as_tuple=False).flatten()
            for index in selected:
                wrong_images.append(images[index].cpu())
                wrong_true.append(labels[index].item())
                wrong_pred.append(predictions[index].item())
                if len(wrong_images) >= max_images:
                    break
        if len(wrong_images) >= max_images:
            break

    if not wrong_images:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No misclassified examples found.", ha="center", va="center")
        ax.axis("off")
        fig.savefig(output_path, dpi=180)
        plt.close(fig)
        return output_path

    images_tensor = denormalize_image_batch(torch.stack(wrong_images))
    cols = 4
    rows = int(np.ceil(len(wrong_images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 2.4))
    axes = np.array(axes).reshape(-1)

    for index, ax in enumerate(axes):
        ax.axis("off")
        if index >= len(wrong_images):
            continue
        ax.imshow(images_tensor[index].permute(1, 2, 0).numpy())
        ax.set_title(
            f"T: {class_names[wrong_true[index]]}  P: {class_names[wrong_pred[index]]}",
            fontsize=9,
        )

    fig.suptitle("Misclassified test examples")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


@torch.no_grad()
def measure_inference_time(
    model: nn.Module,
    loader,
    device: torch.device,
    target_images: int = 1000,
) -> dict[str, float | int]:
    model.eval()

    iterator = iter(loader)
    try:
        warm_images, _ = next(iterator)
        _ = model(warm_images.to(device, non_blocking=True))
        if device.type == "cuda":
            torch.cuda.synchronize()
    except StopIteration:
        return {"inference_images": 0, "inference_seconds_per_1000": float("nan")}

    seen = 0
    elapsed = 0.0
    for images, _ in iterator:
        images = images.to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        _ = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        seen += images.size(0)
        if seen >= target_images:
            break

    seconds_per_1000 = elapsed / seen * 1000 if seen else float("nan")
    return {
        "inference_images": seen,
        "inference_seconds_per_1000": seconds_per_1000,
    }


def estimate_model_complexity(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
) -> dict[str, int | None]:
    try:
        from torchinfo import summary

        was_training = model.training
        model.eval()
        stats = summary(model, input_size=input_size, verbose=0)
        model.train(was_training)
        macs = getattr(stats, "total_mult_adds", None)
        return {
            "macs": int(macs) if macs is not None else None,
            "approx_flops": int(macs * 2) if macs is not None else None,
        }
    except Exception:
        return {"macs": None, "approx_flops": None}

