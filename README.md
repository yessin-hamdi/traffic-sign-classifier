
# Traffic Sign Classifier (GTSRB) — ADAS Perception Project

A CNN-based traffic sign classifier, built from the ground up to learn computer vision and deep learning fundamentals for automotive perception / ADAS applications. This project complements [Racing Line Optimizer](https://github.com/yessin-hamdi/racing-line-optimizer) (mathematics, optimization, algorithms) by covering the AI / computer vision side of an automotive-AI portfolio.
![Sample GTSRB training images (32×32, with augmentation)](assets/sample_images.png)

## Status: Complete (v5 — final)

Regularized CNN with data augmentation, dropout, batch normalization and early stopping — **92.29% test accuracy**, macro F1 0.891, 5.95-point train/test gap. The number of training epochs was chosen on a validation split grouped by GTSRB track, the model was then retrained on the full training set, and the test set was used only once, for the final evaluation. Earlier versions reported 94.73%, but that model was selected using the test set, so the figure was optimistic (see [Evaluation protocol](#evaluation-protocol)). Full evaluation completed (confusion matrix, per-class precision/recall/F1) with documented limitations and identified error clusters.

**Technical report** (covers this classifier and the full detection pipeline): [English (PDF)](https://github.com/yessin-hamdi/sign-detection/blob/main/report/traffic_sign_report.pdf) · [Français (PDF)](https://github.com/yessin-hamdi/sign-detection/blob/main/report/rapport_panneaux_routiers.pdf)

 · Demo video of the full pipeline: [YouTube](https://youtu.be/n62Rn03JEAs)

## Dataset

[German Traffic Sign Recognition Benchmark (GTSRB)](https://benchmark.ini.rub.de/) — 43 traffic sign classes, 26,640 training images / 12,630 test images, real photographs (varying lighting, angle, blur). Images resized to 32×32 RGB. Note: classes are imbalanced (150–1,500 images per class).

The training images come in **tracks**: each physical sign was photographed 30 times in a row as the vehicle approached it (888 tracks × 30 images). Images in the same track are near-duplicates, which matters for how the data is split (see below). The official test set contains different physical signs.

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

## Usage

```bash
python src/dataset.py      # downloads GTSRB, builds the train / val / test split, verifies loading
python src/visualize.py    # sample images + class distribution
python src/train.py        # trains on the train split, early stopping on the validation split
python src/train_full.py   # final model: retrains on train + val for the epoch count found above
python src/evaluate.py --checkpoint models/model_v5_full.pth --name v5_full --full
                           # test set: confusion matrix, per-class metrics, train/test gap
```

The train/validation split is created in [`notebooks/07_validation_split.ipynb`](notebooks/07_validation_split.ipynb) and saved to [`splits/train_val_split.csv`](splits/train_val_split.csv), so every run uses the same split.

## Architecture

`Input(32×32×3) → Conv(3→16)+BatchNorm+ReLU+Pool → Conv(16→32)+BatchNorm+ReLU+Pool → Flatten → FC(128)+Dropout(0.5) → FC(43)`. ~273K parameters.

**Training setup:** data augmentation (random rotation ±10°, translation ±10%, color jitter) applied to training data only; batch normalization after each convolution; dropout (p=0.5) on the FC layer; Adam (lr 0.001); early stopping (patience 5) on **validation loss**, keeping the best checkpoint.

## Evaluation protocol

Up to v4, the test set was checked after every epoch and used both for early stopping and to choose the saved checkpoint. That makes the reported test accuracy optimistic, because the model was picked for scoring well on that exact set. Version choices (v1 → v4) were also compared on the test set.

From v5 onwards:

1. **Validation split grouped by track.** About 20% of each class's tracks (at least one) are held out as a validation set: 176 tracks / 5,280 images, versus 712 tracks / 21,360 images for training. Whole tracks are moved, never individual images, so validation only contains physical signs the model has never seen. A random image-level split would put near-identical frames of the same sign on both sides and make validation accuracy meaningless.
2. **Early stopping on validation.** Training stops after 5 epochs without improvement in validation loss. The best epoch was **27** (validation accuracy 93.33%).
3. **Retrain on all training data.** Holding out 20% of the tracks left the rarest classes with only 4 training signs, so the final model is retrained on train + validation (all 26,640 images) for a fixed 27 epochs, with no early stopping.
4. **Test set used once.** The test set is not loaded during training. It is evaluated once, on the final model.

Train accuracy is now measured on non-augmented training images; earlier versions measured it on augmented images, which understated the train/test gap.

## Results

| Version | Test accuracy | Notes |
|---|---|---|
| v1 — baseline | 85.64%* | No regularization; clear overfitting (train loss → 0.04 while accuracy plateaued/degraded) |
| v2 — + augmentation, dropout, early stopping | 89.63%* | Regularized, but epoch budget (30) capped before convergence |
| v3 — same as v2, full epoch budget | 91.91%* | Early stopping triggered naturally at epoch 49 |
| v3.5 — + class-weighted loss + batch norm together | 56.34%* | Regression — two changes at once made the cause unidentifiable; rolled back |
| v4 — + batch norm only | 94.73%* | Isolated batch norm confirmed the earlier regression came from class-weighted loss, not batch norm |
| v5 — v4 settings, early stopping on validation | 89.71% | Trained on 80% of the data (validation held out); the rarest classes suffered most (class 0 recall 0.17) |
| **v5-full — retrained on all data, 27 epochs (final)** | **92.29%** | Macro F1 0.891, weighted F1 0.923, train/test gap 5.95 points |

\* Peak test accuracy, with the checkpoint selected on the test set — optimistic, not directly comparable to v5.

v5-full uses the same data, model and settings as v4; the main difference is that the test set played no part in choosing the model. Each figure comes from a single training run, and run-to-run variation is roughly ±1 point, so the exact size of v4's optimism can't be isolated.

Full outputs: [`results/v5_test.txt`](results/v5_test.txt), [`results/v5_full_test.txt`](results/v5_full_test.txt). Training curves: `models/history_v5_val.csv`. Earlier analysis and charts: [`notebooks/02_training_results.ipynb`](notebooks/02_training_results.ipynb) through [`notebooks/05_evaluation.ipynb`](notebooks/05_evaluation.ipynb). The v4 code and results are preserved under the git tag `v0-test-leak`.

## Limitations

![Confusion matrix on the test set (v5-full)](confusion_matrix_v5_full.png)

- **Fine details are the main error source.** Errors concentrate in explainable visual clusters rather than random noise, and these clusters persisted across versions:
  - Speed-limit digits: 20 km/h is most often predicted as 30 or 70 km/h (class 0 recall 0.37).
  - "End of" signs, which differ from their counterparts mainly by a thin diagonal bar: end of no passing is confused with no passing, and end of all limits with end of 80 km/h.
  - Red-triangle warning signs that share shape and color and differ only by a small pictogram (e.g. ice/snow predicted as right-of-way; many warning signs wrongly predicted as pedestrians, whose precision is only 0.41).

  All three point to the 32×32 input resolution as a genuine limitation.
- **Class imbalance.** Classes range from 5 to 50 physical signs (150 to 1,500 images), which leaves a gap between macro F1 (0.891) and weighted F1 (0.923). The weakest classes are mostly the rarest ones.
- **Generalization gap.** The model reaches 98.24% on its own training images but 92.29% on unseen signs: it partly memorizes the specific signs it has seen.
- **Noisy validation signal.** Validation loss fluctuated between epochs, because one track moves 30 images at once and the rarest classes have a single validation track. Early stopping may therefore have stopped slightly early.
- **Single runs.** Every figure is one training run, not an average over seeds or folds.
- This model was only trained and tested on GTSRB images — real-world robustness (occlusion, night driving, adverse weather, non-German signage) is untested.
- The model is fairly small, with only 273K parameters, due to the hardware constraints it was trained on.

## Future Improvements

- Repeat training over several seeds, or use track-grouped k-fold cross-validation, to report a mean ± standard deviation instead of a single run.
- A larger early-stopping patience or a learning-rate schedule, given the noisy validation loss.
- Class-weighted loss was attempted to directly target the imbalance-driven error clusters, but combined with batch normalization it caused a severe regression (56.34%). A gentler weighting scheme (capped ratio, tuned learning rate) is worth revisiting in isolation.
- Higher-resolution input to help resolve fine details (digits, pictograms, diagonal bars).
- Deeper architecture.
- Extend toward real ADAS perception: moving from classification (pre-cropped signs) to detection (locating signs within a full road scene).

## Roadmap

- [x] Early stopping (save best model, not just final epoch)
- [x] Data augmentation
- [x] Dropout regularization
- [x] Batch normalization
- [x] Full evaluation: confusion matrix, per-class precision/recall
- [x] Final write-up and limitations
- [x] Validation split grouped by track; test set used once (v5)
