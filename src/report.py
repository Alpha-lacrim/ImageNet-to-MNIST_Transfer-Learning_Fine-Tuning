from __future__ import annotations

from pathlib import Path
from textwrap import wrap
import math

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from .config import ExperimentConfig


def _format_percent(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float) and math.isnan(value):
        return "-"
    return f"{float(value) * 100:.2f}%"


def _format_baseline_percent(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float) and math.isnan(value):
        return "-"
    value = float(value)
    return f"{value:.2f}%" if value > 1 else f"{value * 100:.2f}%"


def _format_number(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float) and math.isnan(value):
        return "-"
    value = float(value)
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.2f}K"
    return f"{value:.0f}"


def _add_text_page(pdf: PdfPages, title: str, lines: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.axis("off")
    ax.text(0.08, 0.94, title, fontsize=18, fontweight="bold", va="top")

    y = 0.88
    for line in lines:
        for wrapped in wrap(line, width=88) or [""]:
            ax.text(0.08, y, wrapped, fontsize=10, va="top")
            y -= 0.027
        y -= 0.01

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _add_table_page(pdf: PdfPages, rows: list[dict]) -> None:
    columns = [
        "model",
        "phase",
        "img_top1",
        "img_top5",
        "test_acc",
        "test_loss",
        "trainable",
        "size_mb",
        "sec_per_1000",
        "macs",
    ]
    table_rows = []
    for row in rows:
        table_rows.append(
            [
                row["model"],
                row["phase"],
                _format_baseline_percent(row.get("imagenet_top1")),
                _format_baseline_percent(row.get("imagenet_top5")),
                _format_percent(row.get("test_accuracy")),
                f"{row.get('test_loss', 0):.4f}",
                _format_number(row.get("trainable_params")),
                f"{row.get('model_size_mb', 0):.1f}",
                (
                    f"{row.get('inference_seconds_per_1000'):.3f}"
                    if row.get("inference_seconds_per_1000") is not None
                    else "-"
                ),
                _format_number(row.get("macs")),
            ]
        )

    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis("off")
    ax.set_title("Comparison Table", fontsize=16, fontweight="bold", pad=18)
    table = ax.table(
        cellText=table_rows,
        colLabels=columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _add_image_page(pdf: PdfPages, image_path: Path, title: str) -> None:
    if not image_path.is_file():
        return

    image = mpimg.imread(image_path)
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.imshow(image)
    ax.set_title(title, fontsize=16, fontweight="bold", pad=12)
    ax.axis("off")
    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def generate_pdf_report(
    config: ExperimentConfig,
    comparison_rows: list[dict],
    figure_paths: dict,
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    title_lines = [
        "Objective: compare VGG16 and ResNet50 ImageNet transfer learning on MNIST.",
        f"Input adaptation: MNIST 28x28 grayscale -> {config.image_size}x{config.image_size} RGB with ImageNet normalization.",
        f"Feature extraction: frozen backbone, SGD lr={config.lr_feature}, momentum={config.momentum}.",
        f"Fine-tuning: VGG16 blocks 4-5 and ResNet50 layers 3-4 unfrozen, SGD lr={config.lr_finetune}.",
        "Baseline ImageNet metrics are read from torchvision weights metadata when available.",
    ]

    insight_lines = [
        "ResNet50 normally gives a stronger accuracy/resource trade-off because residual connections make optimization easier and the model has far fewer parameters than VGG16.",
        "VGG16 is useful pedagogically because the architecture is simple, but its large classifier makes the saved model much larger.",
        "On MNIST, feature extraction can already perform well because the target task is simple. Fine-tuning may improve validation/test accuracy, but gains are often modest compared with the extra compute.",
        "If fine-tuning accuracy drops, the likely cause is overfitting or too much adaptation from a small/simple target domain. Lower learning rate, early stopping, and fewer unfrozen layers help.",
    ]

    with PdfPages(output_path) as pdf:
        _add_text_page(pdf, "ImageNet to MNIST Transfer Learning Report", title_lines)
        if comparison_rows:
            _add_table_page(pdf, comparison_rows)

        sample_path = Path(figure_paths.get("samples", ""))
        _add_image_page(pdf, sample_path, "Preprocessed MNIST Samples")

        for model_name, path in figure_paths.get("curves", {}).items():
            _add_image_page(pdf, Path(path), f"{model_name.upper()} Training Curves")

        for model_name, path in figure_paths.get("confusions", {}).items():
            _add_image_page(pdf, Path(path), f"{model_name.upper()} Confusion Matrix")

        for model_name, path in figure_paths.get("misclassified", {}).items():
            _add_image_page(pdf, Path(path), f"{model_name.upper()} Misclassified Examples")

        _add_text_page(pdf, "Discussion and Insights", insight_lines)

    return output_path
