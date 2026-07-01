from __future__ import annotations

from pathlib import Path
import csv
import json
import math

import numpy as np
import torch

from .config import ExperimentConfig
from .data import MNIST_CLASSES, get_mnist_loaders, save_preprocessed_samples, seed_everything
from .evaluate import (
    estimate_model_complexity,
    evaluate_model,
    measure_inference_time,
    plot_confusion_matrix,
    plot_misclassified_examples,
    plot_training_curves,
)
from .models import (
    count_parameters,
    create_model,
    save_architecture_summary,
    set_feature_extraction,
    set_fine_tuning,
)
from .report import generate_pdf_report
from .train import device_diagnostics, fit_phase, get_device


COMPARISON_COLUMNS = [
    "model",
    "phase",
    "imagenet_top1",
    "imagenet_top5",
    "baseline_source",
    "test_accuracy",
    "test_loss",
    "total_params",
    "trainable_params",
    "model_size_mb",
    "training_time_sec",
    "avg_epoch_time_sec",
    "inference_images",
    "inference_seconds_per_1000",
    "macs",
    "approx_flops",
]


HISTORY_COLUMNS = [
    "model",
    "phase",
    "epoch",
    "learning_rate",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "epoch_seconds",
]


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _clean_metric(value):
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _save_model(model: torch.nn.Module, path: Path, enabled: bool) -> float:
    if not enabled:
        return 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path.stat().st_size / (1024 * 1024)


def _phase_row(
    model_name: str,
    phase: str,
    baseline: dict,
    params: dict,
    test_metrics: dict,
    model_size_mb: float,
    history: list[dict],
    inference: dict,
    complexity: dict,
) -> dict:
    return {
        "model": model_name,
        "phase": phase,
        "imagenet_top1": _clean_metric(baseline.get("imagenet_top1")),
        "imagenet_top5": _clean_metric(baseline.get("imagenet_top5")),
        "baseline_source": baseline.get("baseline_source"),
        "test_accuracy": _clean_metric(test_metrics["test_accuracy"]),
        "test_loss": _clean_metric(test_metrics["test_loss"]),
        "total_params": params["total_params"],
        "trainable_params": params["trainable_params"],
        "model_size_mb": _clean_metric(model_size_mb),
        "training_time_sec": sum(record["epoch_seconds"] for record in history),
        "avg_epoch_time_sec": (
            sum(record["epoch_seconds"] for record in history) / len(history)
            if history
            else 0.0
        ),
        "inference_images": inference["inference_images"],
        "inference_seconds_per_1000": _clean_metric(
            inference["inference_seconds_per_1000"]
        ),
        "macs": _clean_metric(complexity["macs"]),
        "approx_flops": _clean_metric(complexity["approx_flops"]),
    }


def run_experiment(config: ExperimentConfig | None = None) -> dict:
    config = config or ExperimentConfig()
    seed_everything(config.seed)

    output_dir = Path(config.output_dir)
    figures_dir = output_dir / "figures"
    summaries_dir = output_dir / "summaries"
    checkpoints_dir = output_dir / "checkpoints"
    models_dir = output_dir / "models"

    for directory in (figures_dir, summaries_dir, checkpoints_dir, models_dir):
        directory.mkdir(parents=True, exist_ok=True)

    config.save(output_dir / "config.json")
    device = get_device(config.device)
    print(f"Using device: {device}")
    print(f"Device diagnostics: {device_diagnostics()}")

    loaders = get_mnist_loaders(config)
    sample_path = save_preprocessed_samples(
        loaders["train"],
        figures_dir / "preprocessed_samples.png",
    )

    all_history: list[dict] = []
    comparison_rows: list[dict] = []
    figure_paths = {
        "samples": str(sample_path),
        "curves": {},
        "confusions": {},
        "misclassified": {},
    }

    for model_name in config.models:
        model_name = model_name.lower()
        print(f"\n=== {model_name.upper()} ===")
        model, baseline = create_model(
            model_name,
            num_classes=config.num_classes,
            pretrained=config.pretrained,
        )
        save_architecture_summary(model, summaries_dir / f"{model_name}_summary.txt")
        model.to(device)

        complexity = estimate_model_complexity(
            model,
            input_size=(1, 3, config.image_size, config.image_size),
        )

        set_feature_extraction(model, model_name)
        feature_params = count_parameters(model)
        feature_history = fit_phase(
            model=model,
            model_name=model_name,
            phase="feature_extraction",
            loaders=loaders,
            config=config,
            device=device,
            epochs=config.epochs_feature,
            learning_rate=config.lr_feature,
            checkpoint_path=checkpoints_dir / f"{model_name}_feature_best.pt",
        )
        all_history.extend(feature_history)

        feature_test = evaluate_model(model, loaders["test"], device)
        feature_size_mb = _save_model(
            model,
            models_dir / f"{model_name}_feature_extraction.pt",
            enabled=config.save_models,
        )
        feature_inference = measure_inference_time(model, loaders["test"], device)
        comparison_rows.append(
            _phase_row(
                model_name,
                "feature_extraction",
                baseline,
                feature_params,
                feature_test,
                feature_size_mb,
                feature_history,
                feature_inference,
                complexity,
            )
        )

        set_fine_tuning(model, model_name)
        finetune_params = count_parameters(model)
        finetune_history = fit_phase(
            model=model,
            model_name=model_name,
            phase="fine_tuning",
            loaders=loaders,
            config=config,
            device=device,
            epochs=config.epochs_finetune,
            learning_rate=config.lr_finetune,
            checkpoint_path=checkpoints_dir / f"{model_name}_finetune_best.pt",
        )
        all_history.extend(finetune_history)

        finetune_test = evaluate_model(
            model,
            loaders["test"],
            device,
            collect_predictions=True,
        )
        finetune_size_mb = _save_model(
            model,
            models_dir / f"{model_name}_fine_tuning.pt",
            enabled=config.save_models,
        )
        finetune_inference = measure_inference_time(model, loaders["test"], device)
        comparison_rows.append(
            _phase_row(
                model_name,
                "fine_tuning",
                baseline,
                finetune_params,
                finetune_test,
                finetune_size_mb,
                finetune_history,
                finetune_inference,
                complexity,
            )
        )

        model_history = [record for record in all_history if record["model"] == model_name]
        curves_path = plot_training_curves(
            model_history,
            figures_dir / f"{model_name}_training_curves.png",
            title=f"{model_name.upper()} feature extraction vs fine-tuning",
        )
        confusion_path = plot_confusion_matrix(
            finetune_test["y_true"],
            finetune_test["y_pred"],
            MNIST_CLASSES,
            figures_dir / f"{model_name}_confusion_matrix.png",
            title=f"{model_name.upper()} fine-tuned confusion matrix",
        )
        misclassified_path = plot_misclassified_examples(
            model,
            loaders["test"],
            device,
            MNIST_CLASSES,
            figures_dir / f"{model_name}_misclassified.png",
        )

        figure_paths["curves"][model_name] = str(curves_path)
        figure_paths["confusions"][model_name] = str(confusion_path)
        figure_paths["misclassified"][model_name] = str(misclassified_path)

    _write_csv(output_dir / "history.csv", all_history, HISTORY_COLUMNS)
    _write_csv(output_dir / "comparison.csv", comparison_rows, COMPARISON_COLUMNS)

    results = {
        "config": config.to_dict(),
        "comparison": comparison_rows,
        "history": all_history,
        "figures": figure_paths,
    }
    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2, default=_json_default),
        encoding="utf-8",
    )

    report_path = generate_pdf_report(
        config,
        comparison_rows,
        figure_paths,
        output_dir / "report.pdf",
    )
    results["report"] = str(report_path)

    print(f"\nSaved comparison table: {output_dir / 'comparison.csv'}")
    print(f"Saved PDF report: {report_path}")
    return results
