# Traffic Sign Classifier (GTSRB) — ADAS Perception Project

A CNN-based traffic sign classifier, built from the ground up to learn computer vision and deep learning fundamentals for automotive perception / ADAS applications. This project complements [Racing Line Optimizer](https://github.com/yessin-hamdi/racing-line-optimizer) (mathematics, optimization, algorithms) by covering the AI / computer vision side of an automotive-AI portfolio.
![Sample GTSRB training images (32×32, with augmentation)](assets/sample_images.png)

## Status: Complete (v4 — final)

Regularized CNN with data augmentation, dropout, batch normalization, and early stopping — **94.73% test accuracy**, 2.71-point train/test gap. Full evaluation completed (confusion matrix, per-class precision/recall/F1) with documented limitations and identified error clusters.

## Dataset

[German Traffic Sign Recognition Benchmark (GTSRB)](https://benchmark.ini.rub.de/) — 43 traffic sign classes, ~26,600 training images / 12,630 test images, real photographs (varying lighting, angle, blur). Images resized to 32×32 RGB. Note: classes are imbalanced (150–1,500 images per class).

## Setup
```bash
git clone https://github.com/yessin-hamdi/traffic-sign-classifier.git
cd traffic-sign-classifier

python -m venv venv
source venv/bin/activate        # Linux/macOS
# source venv/Scripts/activate  # Windows (Git Bash)

# Install PyTorch for your machine first (CPU or your CUDA version):
# see https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```
```

## Usage

```bash
python src/dataset.py     # downloads GTSRB, verifies loading
python src/visualize.py   # sample images + class distribution
python src/train.py       # trains the CNN, saves best checkpoint
python src/evaluate.py    # confusion matrix, per-class metrics, train/test gap
```

## Architecture

`Input(32×32×3) → Conv(3→16)+BatchNorm+ReLU+Pool → Conv(16→32)+BatchNorm+ReLU+Pool → Flatten → FC(128)+Dropout(0.5) → FC(43)`. ~273K parameters.

**Training setup:** data augmentation (random rotation ±10°, translation ±10%, color jitter) applied to training data only; batch normalization after each convolution; dropout (p=0.5) on the FC layer; early stopping (patience=5) saving only the best-performing checkpoint.

## Results

| Version | Peak test accuracy | Notes |
|---|---|---|
| v1 — baseline | 85.64% | No regularization; clear overfitting (train loss → 0.04 while accuracy plateaued/degraded) |
| v2 — + augmentation, dropout, early stopping | 89.63% | Regularized, but epoch budget (30) capped before convergence |
| v3 — same as v2, full epoch budget | 91.91% | Early stopping triggered naturally at epoch 49 |
| v3.5 — + class-weighted loss + batch norm together | 56.34% | Regression — two changes at once made the cause unidentifiable; rolled back |
| **v4 — + batch norm only (final)** | **94.73%** | Isolated batch norm confirmed the earlier regression came from class-weighted loss, not batch norm. Train/test gap: 2.71 points. |

Full analysis and charts: [`notebooks/02_training_results.ipynb`](notebooks/02_training_results.ipynb) through [`notebooks/05_evaluation.ipynb`](notebooks/05_evaluation.ipynb).

## Limitations

- The imbalance between training images per class (150 to 1,500) leaves a gap between the macro F1 (0.926) and weighted F1 (0.947), even after regularization. Notably, adding batch normalization improved both numbers by a similar amount, confirming it improves training quality broadly rather than specifically correcting for class imbalance.
![Confusion matrix on the test set](confusion_matrix.png)
- Errors concentrate in explainable visual clusters rather than random noise — most persistently, a cluster of red-triangle warning signs (right-of-way, general caution, pedestrians, ice/snow, dangerous curves) that share the same shape and color, differing only in a small internal pictogram. This cluster persisted across model versions (v3 and v4), even as the specific "default guess" class within it shifted — strong evidence this is a genuine resolution limitation (32×32 input) rather than an artifact of one training run.
- The speed-limit digit confusion (adjacent km/h values) observed in v3 also reflects this same fine-detail limitation.
- This model was only trained and tested on GTSRB images — real-world robustness (occlusion, night driving, adverse weather, non-German signage) is untested.
- Results come from a single train/test split, not cross-validation — 94.73% is one measurement, not a statistically averaged estimate.
- The model is fairly small, with only 273K parameters, due to the hardware constraints it was trained on.

## Future Improvements

- Class-weighted loss was attempted to directly target the imbalance-driven error clusters, but combined with batch normalization it caused a severe regression (56.34%) — isolating the two changes confirmed batch norm was safe and the weighted loss (or its interaction with batch norm) was the cause. A gentler weighting scheme (capped ratio, tuned learning rate) is worth revisiting in isolation.
- Potentially use a higher-resolution input to help resolve fine details (digits, pictograms).
- Deeper architecture, and k-fold cross-validation for a statistically robust accuracy estimate.
- Extend toward real ADAS perception: moving from classification (pre-cropped signs) to detection (locating signs within a full road scene).

## Roadmap

- [x] Early stopping (save best model, not just final epoch)
- [x] Data augmentation
- [x] Dropout regularization
- [x] Batch normalization
- [x] Full evaluation: confusion matrix, per-class precision/recall
- [x] Final write-up and limitations
