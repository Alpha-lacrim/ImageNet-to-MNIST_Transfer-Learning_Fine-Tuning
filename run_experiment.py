from __future__ import annotations

import argparse

from src.config import ExperimentConfig
from src.experiment import run_experiment
from src.models import SUPPORTED_MODELS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare ImageNet-pretrained VGG16 and ResNet50 on MNIST."
    )
    parser.add_argument("--models", nargs="+", default=list(SUPPORTED_MODELS), choices=SUPPORTED_MODELS)
    parser.add_argument("--epochs-feature", type=int, default=5)
    parser.add_argument("--epochs-finetune", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-feature", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-5)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--limit-test", type=int, default=None)
    parser.add_argument("--no-save-models", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        models=tuple(args.models),
        epochs_feature=args.epochs_feature,
        epochs_finetune=args.epochs_finetune,
        lr_feature=args.lr_feature,
        lr_finetune=args.lr_finetune,
        momentum=args.momentum,
        early_stopping_patience=args.patience,
        device=args.device,
        use_amp=not args.no_amp,
        save_models=not args.no_save_models,
        limit_train=args.limit_train,
        limit_val=args.limit_val,
        limit_test=args.limit_test,
    )
    run_experiment(config)


if __name__ == "__main__":
    main()

