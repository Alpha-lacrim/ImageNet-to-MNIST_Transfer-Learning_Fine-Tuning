# Transfer Learning and Fine-Tuning: ImageNet to MNIST

This project compares VGG16 and ResNet50 pre-trained on ImageNet after adapting them to MNIST.

The implementation is a small Python pipeline, with `main.ipynb` acting as the notebook entry point for running and presenting results.

## What It Produces

Running the experiment creates:

- preprocessed MNIST sample visualization
- architecture summaries for VGG16 and ResNet50
- feature extraction training curves
- fine-tuning training curves
- test accuracy/loss comparison table
- parameter counts, saved model sizes, and inference timing
- confusion matrices
- misclassified example grids
- a PDF report at `outputs/report.pdf`

## Current Results

The analyzed outputs were generated with the full MNIST train/validation/test split, 224x224 RGB preprocessing, batch size 32, 5 feature-extraction epochs, 5 fine-tuning epochs, ImageNet weights, AMP enabled, and seed 42.

| Model | Phase | Test accuracy | Test loss | Trainable params | Model size | Training time | Inference / 1000 images |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VGG16 | Feature extraction | 93.97% | 0.2285 | 0.04M | 512.3 MB | 20.0 min | 3.88 sec |
| VGG16 | Fine-tuning | 98.13% | 0.0610 | 13.02M | 512.3 MB | 24.4 min | 3.87 sec |
| ResNet50 | Feature extraction | 94.66% | 0.2025 | 0.02M | 90.1 MB | 12.6 min | 1.89 sec |
| ResNet50 | Fine-tuning | 96.29% | 0.1486 | 22.08M | 90.1 MB | 15.5 min | 1.89 sec |

Key observations from the generated outputs:

- Fine-tuning improved both models: VGG16 gained 4.16 percentage points over feature extraction, while ResNet50 gained 1.63 percentage points.
- VGG16 produced the best final accuracy at 98.13%, with steadily improving validation loss and validation accuracy through the fine-tuning stage.
- ResNet50 was much lighter and faster: about 90 MB vs. 512 MB for VGG16, and about 1.89 seconds vs. 3.87 seconds per 1000 test images.
- The confusion matrices show VGG16 made fewer broad class confusions. The largest visible VGG16 confusions include `6 -> 0`, `4 -> 9`, `7 -> 9`, and `9 -> 8`; ResNet50 struggled more with `5 -> 3`, `0 -> 6`, `2 -> 7`, and `9 -> 4`.
- MAC/FLOP fields in `outputs/comparison.csv` are empty for this run because `torchinfo` was unavailable when the artifacts were generated. Install the requirements and rerun to populate those complexity estimates.

Detailed artifacts are saved under `outputs/`, including `comparison.csv`, `history.csv`, `results.json`, training curves, confusion matrices, misclassified grids, saved models, checkpoints, architecture summaries, and `report.pdf`.

## Setup

Use Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
```

PyTorch/TorchVision will download MNIST and ImageNet weights the first time you run the project.

### NVIDIA GPU Setup

The project uses CUDA automatically when PyTorch can see it. Verify your PyTorch install before training:

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')"
```

If this prints a `+cpu` torch build, `None` for `torch.version.cuda`, or `False` for CUDA availability, install a CUDA-enabled PyTorch build from the official selector:

```bash
python -m pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Use the CUDA wheel that matches your Python version and GPU driver. If you stay on an older Python version, choose a compatible previous PyTorch build or create a Python 3.10+ environment first.

## Run Full Experiment

```bash
python run_experiment.py --epochs-feature 5 --epochs-finetune 5 --batch-size 32
```

For a quick smoke test:

```bash
python run_experiment.py --epochs-feature 1 --epochs-finetune 1 --limit-train 1024 --limit-val 256 --limit-test 256
```

## Notebook

Open `main.ipynb` and run the cells from top to bottom. The notebook uses the same pipeline and then displays the generated comparison table and report artifacts.

## Notes

- MNIST images are resized from `28x28` grayscale to `224x224` RGB and normalized with ImageNet mean/std.
- Feature extraction freezes the pre-trained backbone and trains only the new 10-class classifier.
- Fine-tuning unfreezes VGG16 blocks 4-5 and ResNet50 layers 3-4 with a lower learning rate.
- Resource metrics are saved in `outputs/comparison.csv`.
