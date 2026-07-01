from __future__ import annotations

from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms
from torchvision.utils import make_grid

from .config import ExperimentConfig


MNIST_CLASSES = [str(i) for i in range(10)]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_mnist_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def denormalize_image_batch(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0, 1)


def _limit_dataset(dataset: Dataset, limit: int | None, seed: int) -> Dataset:
    if limit is None or limit >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:limit].tolist()
    return Subset(dataset, indices)


def get_mnist_loaders(config: ExperimentConfig) -> dict[str, DataLoader]:
    transform = build_mnist_transform(config.image_size)
    train_full = datasets.MNIST(
        root=config.data_dir,
        train=True,
        transform=transform,
        download=True,
    )
    test_dataset = datasets.MNIST(
        root=config.data_dir,
        train=False,
        transform=transform,
        download=True,
    )

    val_size = min(config.val_size, len(train_full) - 1)
    train_size = len(train_full) - val_size
    generator = torch.Generator().manual_seed(config.seed)
    train_dataset, val_dataset = random_split(
        train_full,
        [train_size, val_size],
        generator=generator,
    )

    train_dataset = _limit_dataset(train_dataset, config.limit_train, config.seed + 1)
    val_dataset = _limit_dataset(val_dataset, config.limit_val, config.seed + 2)
    test_dataset = _limit_dataset(test_dataset, config.limit_test, config.seed + 3)

    pin_memory = config.pin_memory and torch.cuda.is_available()
    common = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": pin_memory,
    }

    return {
        "train": DataLoader(train_dataset, shuffle=True, **common),
        "val": DataLoader(val_dataset, shuffle=False, **common),
        "test": DataLoader(test_dataset, shuffle=False, **common),
    }


def save_preprocessed_samples(
    loader: DataLoader,
    output_path: str | Path,
    max_images: int = 16,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    images, labels = next(iter(loader))
    images = denormalize_image_batch(images[:max_images])
    labels = labels[:max_images].tolist()
    grid = make_grid(images, nrow=4, padding=3)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(grid.permute(1, 2, 0).cpu().numpy())
    ax.set_title("Preprocessed MNIST samples: 224x224 RGB")
    ax.set_xlabel("Labels: " + ", ".join(str(label) for label in labels))
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path

