from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json


@dataclass
class ExperimentConfig:
    data_dir: str = "data"
    output_dir: str = "outputs"
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 0
    val_size: int = 10000
    seed: int = 42
    models: tuple[str, ...] = ("vgg16", "resnet50")

    epochs_feature: int = 5
    epochs_finetune: int = 5
    lr_feature: float = 1e-3
    lr_finetune: float = 1e-5
    momentum: float = 0.9
    early_stopping_patience: int = 3

    device: str = "auto"
    pretrained: bool = True
    use_amp: bool = True
    freeze_batchnorm_stats: bool = True
    pin_memory: bool = True
    save_models: bool = True
    num_classes: int = 10

    limit_train: int | None = None
    limit_val: int | None = None
    limit_test: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

