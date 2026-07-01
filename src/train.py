from __future__ import annotations

from pathlib import Path
import time

import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

from .config import ExperimentConfig


def get_device(device_name: str = "auto") -> torch.device:
    device_name = device_name.strip()
    if device_name.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but this PyTorch install cannot use CUDA. "
            f"torch={torch.__version__}, "
            f"torch.version.cuda={torch.version.cuda}, "
            f"cuda_device_count={torch.cuda.device_count()}. "
            "Install a CUDA-enabled torch/torchvision build, then rerun."
        )
    return device


def device_diagnostics() -> str:
    details = [
        f"torch={torch.__version__}",
        f"torch_cuda_build={torch.version.cuda or 'none'}",
        f"cuda_available={torch.cuda.is_available()}",
        f"cuda_device_count={torch.cuda.device_count()}",
    ]
    if torch.cuda.is_available():
        details.append(f"cuda_device={torch.cuda.get_device_name(0)}")
    return ", ".join(details)


def _progress(iterable, **kwargs):
    if tqdm is None:
        return iterable
    return tqdm(iterable, **kwargs)


def _accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    return (predictions == labels).sum().item()


def _set_frozen_batchnorm_eval(module: nn.Module) -> None:
    if isinstance(module, nn.modules.batchnorm._BatchNorm):
        params = list(module.parameters(recurse=False))
        if params and not any(parameter.requires_grad for parameter in params):
            module.eval()


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: GradScaler,
    freeze_batchnorm_stats: bool,
) -> dict[str, float]:
    model.train()
    if freeze_batchnorm_stats:
        model.apply(_set_frozen_batchnorm_eval)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for images, labels in _progress(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=scaler.is_enabled()):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += _accuracy(logits.detach(), labels)
        total_examples += batch_size

    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
    }


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for images, labels in _progress(loader, desc="val", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += _accuracy(logits, labels)
        total_examples += batch_size

    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
    }


def fit_phase(
    model: nn.Module,
    model_name: str,
    phase: str,
    loaders: dict,
    config: ExperimentConfig,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    checkpoint_path: str | Path,
) -> list[dict]:
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise RuntimeError(f"No trainable parameters found for {model_name} {phase}.")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        trainable_parameters,
        lr=learning_rate,
        momentum=config.momentum,
    )
    scaler = GradScaler(enabled=config.use_amp and device.type == "cuda")

    history: list[dict] = []
    best_val_accuracy = -1.0
    stale_epochs = 0
    use_early_stopping = (
        phase == "fine_tuning"
        and config.early_stopping_patience is not None
        and config.early_stopping_patience > 0
    )

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_metrics = train_one_epoch(
            model,
            loaders["train"],
            criterion,
            optimizer,
            device,
            scaler,
            freeze_batchnorm_stats=config.freeze_batchnorm_stats,
        )
        val_metrics = validate_one_epoch(model, loaders["val"], criterion, device)
        elapsed = time.perf_counter() - start

        record = {
            "model": model_name,
            "phase": phase,
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "epoch_seconds": elapsed,
        }
        history.append(record)

        print(
            f"{model_name} {phase} epoch {epoch}/{epochs} "
            f"train_acc={record['train_accuracy']:.4f} "
            f"val_acc={record['val_accuracy']:.4f} "
            f"time={elapsed:.1f}s"
        )

        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            stale_epochs = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            stale_epochs += 1
            if use_early_stopping and stale_epochs >= config.early_stopping_patience:
                print(f"Early stopping {model_name} {phase} after epoch {epoch}.")
                break

    if history and checkpoint_path.exists():
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    return history
