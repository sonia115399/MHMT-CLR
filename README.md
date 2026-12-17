# MHMT-CLR

**Domain-Specific Contrastive Representation Learning for Cross-Species Leaf Disease Classification under Limited Annotations**

MHMT-CLR learns a representation from tomato leaves without using disease labels. For each downstream species, a trainable input head adapts the image to a frozen ResNet18 encoder. A trainable tail maps the resulting features to the disease classes for that species.

This repository contains one implementation of the manuscript's model. The supervised comparison **MHMT-Net** uses the same downstream architecture with a supervised source encoder. The two methods share the data partitions, training code and evaluation metrics.

[Model](mhmt/models.py) · [Data partitions](mhmt/splits.py) · [Experiment settings](configs/paper.json) · [Tests](tests/)

## Environment

Run the commands from the repository root in a Python 3.8 environment. The manuscript specifies PyTorch 1.10.0 and CUDA 11.3. For GPU training, install the matching PyTorch and torchvision builds from the [PyTorch archive](https://pytorch.org/get-started/previous-versions/) before installing the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

## Data

| Dataset | Images | Classes | Input directory |
| --- | ---: | ---: | --- |
| [Tomato](https://www.kaggle.com/datasets/kaustubhb999/tomatoleaf) | 11,000 | 10 | `data/tomato/<class>/` |
| [Corn](https://github.com/spMohanty/PlantVillage-Dataset/tree/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/raw/color) | 3,852 | 4 | `data/corn/raw/color/` |
| [Date palm](https://www.kaggle.com/datasets/hadjerhamaidi/date-palm-data) | 1,200 | 3 | `data/datepalm/{train,test}/<class>/` |
| [Tea](https://www.kaggle.com/datasets/mexwell/tea-sickness-dataset) | 885 | 8 | `data/tea/{train,test}/<class>/` |

**Tomato.** Use 1,100 images per class. When the source has separate `train/` and `test/` folders, the loader combines them for source pretraining.

**Corn.** Preserve the four original PlantVillage corn folders and filenames from revision `7f7ecc7`. The loader checks the files against the source revision and groups images by recoverable source identifier and identical decoded RGB pixels. It selects a fixed test set of 770 images and assigns whole groups to training or validation. The target counts in Table 1 are 2,465 training, 617 validation and 770 test images. Seeds 21, 42, 123 and 1568 meet these counts. Keeping groups intact gives 2,464 training and 618 validation images for seed 3407, with the same 770 test images.

**Date palm and tea.** Keep the fixed test folders. The loader reserves approximately 20% of each remaining class for validation. It sorts class names and preserves the file enumeration order within each class. This order can vary across filesystems, so matching seeds alone cannot guarantee identical image assignments on another machine.

Each run saves its relative file paths in `split.json`. Compare these files when pairing runs. The repository contains the partitioning code. Images, original partition manifests, file-order indices and pretrained checkpoints are excluded.

## Train the models

### 1. Pretrain on tomato

Section 4.2 uses 1,000 epochs of contrastive pretraining and 100 epochs of supervised pretraining. Each command writes a source checkpoint named `source.pth`.

```bash
python -m mhmt.pretrain --method clr --data-root data/tomato --strict-paper-source --output-dir outputs/source/clr
python -m mhmt.pretrain --method net --data-root data/tomato --strict-paper-source --output-dir outputs/source/net
```

### 2. Train the species-specific branches

The encoder weights and BatchNorm running statistics remain fixed. Gradients propagate through the encoder to the input head. The training schedule and five seeds (21, 42, 123, 1568 and 3407) come from [paper.json](configs/paper.json).

```bash
for method in clr net; do
  for crop in corn datepalm tea; do
    python -m mhmt.train --method "$method" --species "$crop" \
      --data-root "data/$crop" --checkpoint "outputs/source/$method/source.pth"
  done
done
```

The best validation checkpoint is evaluated on the fixed test set. Each seed directory contains `best.pth`, `split.json`, `history.json` and `metrics.json`. The summary reports the mean and sample standard deviation of top-1 accuracy, macro precision, macro recall and macro F1 on a 0–1 scale.

### 3. Annotation fractions and ablations

For Figure 12, add `--fraction 0.25`, `--fraction 0.5` or `--fraction 0.75` to the downstream command. The default uses the full training set. Within each seed the subsets are nested by class, with fixed validation and test sets.

For Tables 5 and 6, pass the following settings to `python -m mhmt.train --method clr` along with the species, data root and source checkpoint.

| Setting | Input adaptation | Classifier | Manuscript |
| --- | --- | --- | --- |
| `--ablation full` (default) | Species-specific head | CNN tail | Table 5, Table 6 E |
| `--ablation no-head-tail` | None | Fully connected | Table 5 |
| `--ablation no-head` | None | CNN tail | Table 5, Table 6 A |
| `--ablation no-tail` | Species-specific head | Fully connected | Table 5 |
| `--ablation resize` | Bilinear resize to 128 × 128 | CNN tail | Table 6 B |
| `--ablation plain-head` | Parameter-matched CNN | CNN tail | Table 6 C |
| `--ablation matched-mlp` | Species-specific head | Parameter-matched MLP | Table 6 D |

The pretraining command accepts `--epochs` for the durations studied in Appendix F. Use a separate output directory for each run.

## Evaluate and predict

For corn, pass the same PlantVillage root used in training. For date palm and tea, pass the corresponding `test/` directory.

```bash
model=outputs/clr/corn/full_fraction1/seed_42/best.pth
python -m mhmt.evaluate --checkpoint "$model" --data-root data/corn
python -m mhmt.predict --checkpoint "$model" --image path/to/leaf.jpg
```

## Tests

```bash
python -m pip install pytest==7.4.4
python -m pytest -q
```

The tests cover data partitioning, the frozen encoder, the module parameter counts in Table 7, the ablations and the end-to-end training and inference workflow.
