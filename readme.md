# Data-Efficient Satellite Image Classification with CLIP

An experimental study of transfer learning, pretrained visual
representations and data-efficient image classification using
the EuroSAT remote sensing dataset.

The project investigates how pretrained vision-language models
can be adapted to satellite image classification when the
availability of labelled training data is limited.

## Research Objectives

- Evaluate pretrained visual representations for remote sensing.
- Investigate classification under limited training data.
- Compare convolutional architectures and transfer learning strategies.
- Explore the impact of data augmentation.
- Analyse classification performance across different land cover classes.

## Dataset

[EuroSAT](https://github.com/phelber/EuroSAT) is a land use
and land cover classification dataset based on Sentinel-2
satellite imagery.

| Property | Value |
|---|---|
| Total images | 27,000 |
| Classes | 10 |
| Spatial resolution | 64 × 64 pixels |
| Image modality | RGB |
| Task | Multiclass classification |

The dataset includes agricultural, urban, industrial,
vegetation and water-related land cover categories.

## Methodology

The main approach uses pretrained CLIP ViT-L/14 visual
representations combined with a trainable multilayer
perceptron (MLP).

The CLIP encoder remains frozen throughout training.
Only the classification head is optimised.

```mermaid
flowchart TD
    A["Satellite image"] --> B["Image preprocessing"]
    B --> C["Frozen CLIP ViT-L/14"]
    C --> D["768-dimensional visual representation"]
    D --> E["Linear: 768 to 512"]
    E --> F["ReLU"]
    F --> G["Linear: 512 to 10"]
    G --> H["Land cover classification"]
```

This approach investigates the extent to which general-purpose
pretrained visual representations can be transferred to
a specialised remote sensing classification task.

### Classification Head

| Layer | Configuration |
|---|---|
| Input representation | 768 dimensions |
| Hidden layer | 512 neurons |
| Activation | ReLU |
| Output layer | 10 classes |
| Loss function | Cross-entropy |
| Optimiser | Adam |

## Experimental Results

### Data-Efficient Transfer Learning

The following results were obtained using a frozen CLIP encoder
and a trainable MLP classification head under different
training data budgets.

| Training data | Training images | Validation images | Test images | Accuracy | Weighted F1 |
|---:|---:|---:|---:|---:|---:|
| 0.3% | 81 | 540 | 7,560 | 84.02% | 83.69% |
| 5% | 1,350 | 4,050 | 4,050 | 95.19% | 95.18% |
| 70% | 18,900 | 4,050 | 4,050 | 96.35% | 96.34% |

The recorded experiments suggest that pretrained CLIP
representations retain useful discriminative information
even when the classification head is trained using a
small fraction of the available dataset.

In the 5% training data experiment, the recorded accuracy
was within 1.16 percentage points of the experiment using
70% of the dataset for training.

These results are exploratory and were obtained using
independently generated dataset partitions. They should
not be interpreted as a controlled comparison under
an identical evaluation protocol.

### Convolutional Baselines

Additional experiments investigated custom convolutional
neural networks, ResNet architectures and data augmentation.

| Architecture | Training strategy | Accuracy | Weighted F1 |
|---|---|---:|---:|
| Custom CNN | Training from scratch | 90.69% | 90.65% |
| Custom CNN | Training with augmentation | 93.11% | 93.11% |
| ResNet-18 | Training from scratch | 74.02% | 70.82% |
| ResNet-18 | Pretrained model adaptation | 94.10% | 94.11% |
| ResNet-18 | Training with augmentation | 94.22% | 94.22% |

These experiments provide preliminary reference points
for the different architectural and training strategies.

Dataset partitions and checkpoint selection procedures
are not fully consistent across experiments.

### Data Augmentation

The repository includes an offline data augmentation pipeline
using:

- Horizontal and vertical flipping.
- Random rotations.
- Brightness transformations.
- Contrast transformations.
- Colour saturation transformations.

The original dataset is split before applying augmentation.
Augmentation is restricted to the training partition.

### Zero-Shot Classification

An additional experiment investigates CLIP-based zero-shot
classification using textual descriptions of the land
cover categories.

The original zero-shot implementation contains a preprocessing
inconsistency and requires correction before its results
can be considered a reliable baseline.

## Evaluation

The experimental notebooks include:

- Training and validation learning curves.
- Classification accuracy.
- Weighted F1 scores.
- Per-class precision and recall.
- Confusion matrices.
- Classification reports.
- Model checkpointing.

The original experimental outputs are preserved
within the notebooks.

## Repository Structure

```text
eurosat_clean/
├── CLIP_few_shot.ipynb
├── CLIP_lowdata_finetuning.ipynb
├── CLIP_finetuning.ipynb
├── CLIP_zeroshot.ipynb
├── CNN.ipynb
├── CNN_augmentation.ipynb
├── generate_augmentation.py
├── CLIP_zeroshot/
├── CNN/
├── CNN_augmented/
└── BONUS/
    ├── ResNet experiments
    └── Failed_strategies/
```

The main notebooks investigate CLIP-based transfer learning
and convolutional classification baselines.

The `BONUS` directory contains additional experiments,
including ResNet, Vision Transformers, autoencoders
and unsuccessful or incomplete exploratory strategies.

## Model Checkpoints

Model checkpoints associated with the original experiments
are available on Hugging Face:

[Hugging Face — PDLR Models](https://huggingface.co/agutig/PDLR_models)

## Getting Started

The experiments were implemented using Python
and Jupyter notebooks.

### Dependencies

- PyTorch
- torchvision
- Hugging Face Transformers
- NumPy
- scikit-learn
- Matplotlib
- Seaborn
- Pillow
- tqdm

Download the RGB version of EuroSAT and configure the dataset
path in the corresponding notebook.

The original experiments expect an ImageFolder-compatible
directory structure:

```text
EuroSAT/
└── 2750/
    ├── AnnualCrop/
    ├── Forest/
    ├── HerbaceousVegetation/
    ├── Highway/
    ├── Industrial/
    ├── Pasture/
    ├── PermanentCrop/
    ├── Residential/
    ├── River/
    └── SeaLake/
```

A version-pinned execution environment is not yet provided.

## Experimental Limitations

This repository preserves the original academic experiments.

The following limitations should be considered when
interpreting the reported results:

- Dataset partitions are not shared across all experiments.
- Random seeds are not consistently controlled.
- The limited-data experiment does not enforce a fixed
  number of training samples per class.
- Labelled validation data is used for model selection.
- CLIP experiments use ImageNet normalisation rather than
  the original CLIP preprocessing configuration.
- Some convolutional experiments evaluate the final model
  rather than the best validation checkpoint.
- Geographically independent evaluation has not been performed.
- Statistical variability across multiple runs has not been measured.

The reported metrics should therefore be considered exploratory
results rather than a definitive architecture benchmark.

## Future Work

- [ ] Establish reproducible and shared dataset partitions.
- [ ] Correct CLIP preprocessing.
- [ ] Recompute the zero-shot baseline.
- [ ] Cache frozen visual representations.
- [ ] Evaluate balanced K-shot learning protocols.
- [ ] Compare linear classifiers, MLPs and prototype-based methods.
- [ ] Report statistical variability across multiple random seeds.
- [ ] Investigate geographically independent evaluation.

## Technologies

**Deep Learning:** PyTorch, torchvision, CLIP, Vision Transformers,
CNN, ResNet

**Machine Learning:** Transfer learning, representation learning,
limited-data classification, data augmentation

**Experimental Evaluation:** scikit-learn, NumPy, Matplotlib, Seaborn

## References

- Helber, P., Bischke, B., Dengel, A., and Borth, D. (2019).
  *EuroSAT: A Novel Dataset and Deep Learning Benchmark for
  Land Use and Land Cover Classification.*
  IEEE Journal of Selected Topics in Applied Earth Observations
  and Remote Sensing.
  [Paper](https://arxiv.org/abs/1709.00029)

- Radford, A., et al. (2021).
  *Learning Transferable Visual Models From Natural Language
  Supervision.*
  International Conference on Machine Learning.
  [Paper](https://arxiv.org/abs/2103.00020)

- He, K., Zhang, X., Ren, S., and Sun, J. (2016).
  *Deep Residual Learning for Image Recognition.*
  IEEE Conference on Computer Vision and Pattern Recognition.
  [Paper](https://arxiv.org/abs/1512.03385)

## Author

**Álvaro Gutiérrez García**

[GitHub](https://github.com/agutig) |
[LinkedIn](https://www.linkedin.com/in/alvaro-gutierrez-garcia-/)
