# CPSformer: Cell Patch Set Transformer for Pathology Image Analysis

[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-ee4c37.svg)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-BSD%203--orange.svg)](LICENSE)

**CPSformer** (Cell Patch Set Transformer) is a graph-based framework for whole-slide image (WSI) analysis in computational pathology. It models pathology images as **cell-level graphs** — where each cell is a node with visual and spatial features, and edges capture cell-cell spatial relationships — enabling interpretable, structure-aware representation learning for cancer diagnosis, prognosis prediction, and treatment response.

## Overview

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
│  ROI Image   │───▶│   Nucleus    │───▶│   Cell-level│───▶│  CPSformer   │
│  (H&E patch) │    │ Segmentation │    │   Graph +    │    │  Feature     │
│              │    │  (Auto/Custom)│    │   Transformer│    │  (1024-dim)  │
└─────────────┘    └──────────────┘    └─────────────┘    └──────┬───────┘
                                                           │
              ┌────────────────┬────────────────┬─────────┴──────────┐
              ▼                ▼                ▼                    ▼
        ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐
        │ Survival │  │ Mutation│  │   Drug   │  │ TNM Staging │
        │ Prognosis│  │  Status  │  │Response  │  │ Gleason Grading│
        └──────────┘  └──────────┘  └──────────┘  └──────────────┘
```

### Key Features

- **Cell-level representation**: Each cell is explicitly modeled as a graph node with visual features (from a distilled foundation model) and spatial coordinates
- **Two-scale spatial graph**: Combines local KNN neighbors (fine-grained) with global connections (context-aware) via attention-weighted GAT
- **Dual pooling**: Mean pooling + sparse-attention query pooling for complementary bag-level representations
- **Cross-scale contrastive pre-training**: Full-patch view vs. random subgraph crop augmentation for scale-invariant representations
- **Automatic nucleus segmentation**: Users only need to provide ROI images — nucleus segmentation runs automatically with built-in DeepLabV3 + UNet ensemble
- **Customizable segmentation**: Users can provide their own segmentation masks or replace the segmentation model entirely

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Demo Data](#demo-data)
- [Data Preparation](#data-preparation)
- [Training](#training)
- [Inference / Feature Extraction](#inference--feature-extraction)
- [Downstream Tasks](#downstream-tasks)
- [Advanced: WSI-Level Analysis](#advanced-wsi-level-analysis)
- [Pre-trained Models](#pre-trained-models)
- [Project Structure](#project-structure)
- [Performance Benchmark](#performance-benchmark)
- [Citation](#citation)
- [License](#license)

## Installation

### Prerequisites
- Python >= 3.10
- PyTorch >= 1.12 with CUDA support
- NVIDIA GPU (recommended; CPU mode possible but slow)

### Setup

```bash
git clone https://github.com/YankongSJTU/CPSformer.git
cd CPSformer

# Option 1: One-click environment setup
bash scripts/setup_env.sh

# Option 2: Manual setup
conda create -n cpsformer python=3.10 -y
conda activate cpsformer
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric
pip install -r requirements.txt
```

## Quick Start

```bash
# 1. Download pre-trained models and demo data
#    See [Demo Data](#demo-data) and [Pre-trained Models](#pre-trained-models) sections

# 2. Prepare data (auto segmentation included)
bash scripts/1_prepare_data.sh \
    --input_dir ./demo/TCGA \
    --output_dir ./demo/prepared \
    --gpu 0

# 3. Fine-tune on your data
bash scripts/2_train_finetune.sh \
    --pkl_dir ./demo/prepared \
    --gpu 0 \
    --batch_size 64 \
    --epochs 50

# 4. Extract features for downstream tasks
bash scripts/3_extract_features.sh \
    --input_dir ./demo/TCGA \
    --gpu 0

# 5. Run downstream evaluation
bash scripts/4_run_downstream.sh \
    --features_dir ./demo/TCGA/features \
    --clinical_dir ./demo/clinical
```

## Demo Data

We provide a small demo dataset to help you get started quickly:

| Cohort | # Images | Cancer Type | Description |
|--------|----------|-------------|-------------|
| BRCA   | 78       | Breast      | Invasive breast carcinoma |
| LUAD   | 78       | Lung        | Lung adenocarcinoma |


### Expected Directory Structure

```
demo/
├── TCGA/
│   ├── BRCA/
│   │   ├── TCGA-3C-AALI-01Z-00-DX1.png
│   │   ├── TCGA-3C-AALI-01Z-00-DX1.png
│   │   ├── ...
│   │   └── segment/                    # Optional: pre-computed masks
│   │       ├── TCGA-3C-AALI-01Z-00-DX1.png
│   │       └── ...
│   └── LUAD/
│       ├── ...
│       └── segment/
└── clinical/
    ├── survival/
    │   └── BRCA.survival.csv
    ├── mutation/
    │   └── BRCA.all
    └── drug/
        └── drug.csv
```

Each image should be a **1000×1000 pixel** ROI patch (region of interest) cropped from a diagnostic whole-slide image, in PNG, JPG, or TIF format.

## Data Preparation

CPSformer operates on **cell-level graphs** extracted from ROI images. The data preparation pipeline converts your images into training-ready PKL files.

### Automatic Nucleus Segmentation (Recommended)

If you only have ROI images (no segmentation masks), CPSformer will **automatically segment nuclei** using our built-in:

- **DeepLabV3** (ResNet50 backbone, trained on IHC histopathology) — **included**
- Followed by **Watershed splitting** for touching nuclei

```
ROI Image (1000×1000)
        │
        ▼
  ┌─────────────┐
  │ DeepLabV3   │──▶ binary mask
  │ (ResNet50)  │
  └─────────────┘
        │
        ▼
    Watershed Split
        │
        ▼
  Cell patches (56×56) + Centroid coordinates
        │
        ▼
    Training PKL file
```

> **Note:** An optional UNet+Attention ensemble model is available upon request for marginally better segmentation quality (adds ~519 MB). The default DeepLabV3 alone provides excellent results for most pathology images.

### One-Click Preparation

```bash
bash scripts/1_prepare_data.sh \
    --input_dir ./my_data \
    --output_dir ./prepared_data \
    --gpu 0
```

This script:
- Scans each cohort subdirectory for images
- Automatically runs segmentation for images without masks
- Extracts cell patches (56×56) and centroid coordinates
- Saves to PKL format

### Using Your Own Segmentation

You can provide pre-computed segmentation masks:

```
my_data/
├── BRCA/
│   ├── image1.png
│   ├── image2.png
│   └── segment/           # Put masks here
│       ├── image1.png     # Binary mask (255=nucleus, 0=background)
│       └── image2.png
```

Run with `--skip_seg` to use existing masks:

```bash
bash scripts/1_prepare_data.sh \
    --input_dir ./my_data \
    --output_dir ./prepared_data \
    --skip_seg
```

### Replacing the Segmentation Model

To use a custom segmentation model, replace the `run_deeplabv3_seg()` function in `nucseg_modules/nucseg_deeplabv3.py`. Your function should return:

```python
def run_deeplabv3_seg(image_paths, work_dir, gpu_id=0):
    """
    Custom nucleus segmentation function.
    
    Args:
        image_paths: List of paths to ROI images
        work_dir: Directory for intermediate files
        gpu_id: GPU device ID
        
    Returns:
        dict: {filename: numpy_mask}  # mask is H×W uint8 (0=background, 255=nucleus)
    """
    # Load and run your custom model here
    ...
```

### PKL File Format

Each PKL file contains a dictionary with the following keys:

| Key | Type | Description |
|-----|------|-------------|
| `x_samplename` | `list[str]` | Patient/sample ID |
| `x_imgname` | `list[str]` | Image filename |
| `x_nucpatch` | `list[np.ndarray]` | Cell patches, each `[N, 56, 56, 3]` uint8 |
| `x_nucpatch_pos` | `list[np.ndarray]` | Cell centroid coordinates, each `[N, 2]` float32 (pixel space [0, 1000)) |
| `x_tumor` | `list[str]` | Tumor type / cohort label |

### Extracted Feature Format

After feature extraction, each cohort produces a CSV file:

```csv
samplename,imgname,feature_0,feature_1,...,feature_1023
TCGA-XX-XXXX,TCGA-XX-XXXX-01Z-00-DX1.png,0.123,-0.456,...,0.789
```

## Training

CPSformer uses **pre-trained weights + fine-tuning**: start from weights pre-trained on 24 TCGA cancer types, then fine-tune on your own dataset.

### One-Click Fine-Tuning

```bash
bash scripts/2_train_finetune.sh \
    --pkl_dir ./prepared_data \
    --gpu 0 \
    --batch_size 64 \
    --epochs 100
```

### Direct Python Usage

```bash
python train_single_cohort.py \
    --pkl_dir ./prepared_data \
    --pretrained_model_path ./checkpoints/best_model.pth \
    --distilled_cell_path ./checkpoints/checkpoints_cellfeature/model.pth \
    --checkpoints_dir ./checkpoints_finetuned \
    --batch_size 64 \
    --epoch_count 100 \
    --lr 5e-5 \
    --gpu_id 0 \
    --gradient_checkpointing \
    --encoder_chunk_size 32000
```

### Key Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--batch_size` | 32 | Batch size per GPU |
| `--accum_steps` | 1 | Gradient accumulation steps (effective = batch × accum) |
| `--max_cells` | 2500 | Maximum cells per image (reduce if OOM) |
| `--lr` | 5e-5 | Learning rate |
| `--epoch_count` | 200 | Number of training epochs |
| `--alpha` | 0.1 | Instance diversity loss weight |
| `--gamma` | 0.1 | Feature diversity loss weight |
| `--delta` | 0.8 | Classification loss weight |
| `--beta` | 0.1 | Supervised contrastive loss weight |
| `--temp` | 0.1 | Contrastive temperature |
| `--gradient_checkpointing` | flag | Enable Transformer gradient checkpointing (saves memory) |
| `--encoder_chunk_size` | 0 | Chunk size for cell encoder (0=disabled; use 32000 for large batches) |

### Loss Functions

CPSformer uses a composite loss:

```
L_total = w_con × L_contrastive + w_div × L_diversity + w_ins × L_instance + w_cls × L_classification + w_supcon × L_SupCon
```

- **L_contrastive** (NTXentLoss): Cross-view contrastive loss between cell-dropout and subgraph-crop augmentations
- **L_diversity**: Covariance off-diagonal penalty for feature uniformity
- **L_instance**: Instance-level diversity via pairwise cosine similarity
- **L_classification**: Cross-entropy for tumor type classification
- **L_SupCon** (SupConLoss): Supervised contrastive loss using class labels

## Inference / Feature Extraction

Two extraction paths, both loading the evaluated checkpoint with
`MILCellModelV2` (`--ckpt checkpoints_revision/full_v2/best_model.pth`):

**Stress-test feature caches** (cross-resolution, perturbation, permutation,
hard-negative and TNM batteries): `bash scripts/3_extract_features.sh` runs
`eval_suite.py` for every encoder and writes `feat_cache/<task>__<model>.npz`.

**Clinical region features** (patient-level benchmarks):
`scripts/extract_cps_clinical.py` takes the region list of a reference library
(`--ref_dir`), rebuilds the nucleus graph of every region with the
training-consistent pipeline (DeepLabv3 mask → distance transform →
`peak_local_max` → 56-px crops) and writes `{cohort}.cps_feature.csv`
(columns `0..1023`, `samplename`, `imgname`) plus a cell-count sidecar:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/extract_cps_clinical.py \
    --ckpt checkpoints_revision/full_v2/best_model.pth \
    --out_dir features_cpsformer_v2 --ref_dir features_UNI2 --workers 16
```

Regions and masks are produced by `scripts/1_prepare_data.sh`
(`data<COHORT>/image`, `data<COHORT>/segment`). The paper's
"CPSformer (distilled)" is the re-trained `full_v2` checkpoint in
`checkpoints_revision_best.zip`.

## Downstream Tasks

The canonical clinical benchmarks of the paper (patient-level cross-validation,
no test-set model selection, 95% bootstrap CIs):

| Task | Script | Protocol |
|---|---|---|
| Survival (DSS, OS) | `scripts/survival_threeway.py --endpoint dss\|os [--models M]` | random survival forest on PCA-10 features; clinical / image / fused |
| Driver mutation | `scripts/mutation_canonical.py --model M [--cpu]` | SVM on patient-mean region features, 5×5-fold CV |
| Fusion test | `scripts/fusion_test.py` | UNI2 ⊕ CPSformer concatenation, same SVM protocol |
| Tumour type (22-way) | `scripts/classify_crossmodel.py --model M` | RBF-SVM probe, 5-fold balanced accuracy |
| Drug response (BRCA) | `scripts/drug_clean_benchmark.py` | patient-mean features, per-compound RBF-SVR, fold-wise standardisation |
| MSI-H (COAD/READ) | `scripts/msi_clean_benchmark.py --part A\|B1\|B2\|summary` | frozen features + 4 heads; frozen CPSformer-E; supervised graph arms (leakage audit) |

Feature libraries are read from the `MODEL_DIRS` / `FEATURE_DIRS` dictionaries at
the top of each script (`features_<encoder>/{cohort}.fm_feature.csv` for the
foundation encoders, `features_cpsformer_v2/{cohort}.cps_feature.csv` for
CPSformer). `scripts/merge_cps_v2_results.py` folds a re-run of the CPSformer rows
into the canonical result CSVs. Legacy task scripts remain in `DownstreamTask/`.

### One-Click: Run All Tasks

```bash
bash scripts/4_run_downstream.sh
```

## Advanced: WSI-Level Analysis

For whole-slide image (SVS format) analysis:

### WSI Tumor Classification

```bash
python wsi_mil_classify.py
```

### Survival Risk Heatmap on WSI

```bash
python DownstreamTask/wsi_survival_heatmap.py \
    --svs_path ./WSIs/patient001.svs \
    --cohort BRCA \
    --cps_model ./checkpoints/best_model.pth
```

### Grad-CAM Visualization

```bash
python gradcam_wsi_v2.py
```

> **Note:** WSI analysis requires `openslide-python` (`pip install openslide-python`).

## Pre-trained Models

Download pre-trained model weights before running inference or fine-tuning:

| Model | File | Size | Description |
|-------|------|------|-------------|
| CPSformer (SupCon) | `checkpoints/best_model.pth` | 118 MB | Full model with SupCon pre-training on 24 TCGA cohorts |
| Cell Encoder | `checkpoints/checkpoints_cellfeature/model.pth` | 43 MB | Distilled ResNet-18 cell feature extractor (from UNI2) |
| Nucleus Segmentation | `checkpoints/nucseg_deeplabv3/models/model.pth` | 152 MB | DeepLabV3 (ResNet50) for automatic nucleus segmentation |
| Revision checkpoints (9 variants) | `checkpoints_revision_best.zip` | 485 MB | best_model.pth for full_v2, full_v2_enh (CPSformer-E), and 7 ablation/control variants + MANIFEST — [Google Drive](https://drive.google.com/file/d/1mYg4jUbbfYqqJnZXBeHGfqMKVQKSd-bz/view?usp=sharing) |
| Typed control checkpoint | `full_v2_enh_typed.zip` | 24 MB | Morphology-typed Enhanced backbone (16-cluster phenotype embedding control) — [Google Drive](https://drive.google.com/file/d/1I0g7-KobSNuJbDx4fLGfTDP0BufqtXo4/view?usp=sharing) |


## Project Structure

```
CPSformer/
├── README.md
├── requirements.txt
├── LICENSE
├── scripts/                    # All pipeline code + one-click workflow
│   ├── setup_env.sh            # conda env + dependencies
│   ├── 1_prepare_data.sh ... 5_stress_tests.sh   # one-click pipeline
│   ├── 2b_train_enhanced.sh    # Enhanced backbone (CPSformer-E)
│   ├── prepare_data.py         # data preparation pipeline
│   ├── train_single_cohort.py  # original single-cohort trainer
│   ├── train_variant.py        # controlled-variant trainer (revision)
│   ├── train_enhanced.py       # Enhanced backbone trainer
│   ├── models.py               # MILCellModelmerge + MILCellModelV2
│   ├── eval_suite.py / metrics_suite.py           # training-consistent evaluation
│   ├── mosaic_test.py / mosaic_stats400.py        # population-motif protocol
│   ├── survival_threeway.py / mutation_canonical.py / fusion_test.py /
│   │   classify_crossmodel.py                     # canonical downstream
│   ├── drug_clean_benchmark.py / msi_clean_benchmark.py   # leak-free drug / MSI-H benchmarks
│   ├── extract_cps_clinical.py / models_fm_cpsformer_msi.py  # clinical features (full_v2) / legacy MSI model
│   ├── extract_uni2_cellfeats.py / cluster_ids.py # UNI2 cell-feature / phenotype caches
│   ├── make_figures.py / make_fig4_mosaic.py / make_fig5_clinical.py /
│   │   make_supplementary_v5.py / write_clinical_text.py / md2docx.py
│   └── utils/                  # datasets / loaders / losses
├── nucseg_modules/
│   ├── nucseg_pipeline.py     # Segmentation orchestrator
│   ├── nucseg_deeplabv3.py    # DeepLabV3 segmentation (PyTorch)
│   └── nucseg_unet.py         # UNet segmentation (optional)
├── DownstreamTask/
│   └── downstream_*.py              # Downstream task scripts
└── checkpoints/               # Pre-trained model weights
```


## Citation

If you use CPSformer in your research, please cite:

```bibtex
@article{cpsformer2026,
  title={CPSformer: Cell Patch Set Transformer for Pathology Image Analysis},
  author={},
  journal={},
  year={2024}
}
```

## License

This project is released under the BSD 3-Clause License. See [LICENSE](LICENSE) for details.

## Acknowledgments

- Foundation model features: [UNI2](https://github.com/mahmoodlab/UNI), [CONCH](https://github.com/MahmoodLab/CONCH), [TITAN](https://github.com/dccxi/TITAN),[CHIEF](https://github.com/hms-dbmi/CHIEF).
- Nucleus segmentation models trained on H&E histopathology datasets
- TCGA project for providing publicly available cancer genomics and pathology data

## Updated pipeline (December 2026) — corrected evaluation & the mosaic protocol

The repository now carries the **complete revised pipeline** accompanying the
Patterns submission, in place at the top level. Headline changes:

- **Corrected, training-consistent evaluation** (`scripts/eval_suite.py` /
  `scripts/metrics_suite.py`): the legacy evaluation divided coordinates by 1000
  (collapsing every positional-embedding index to 0) and omitted ImageNet
  normalization; Task-B labels were swapped. Both are fixed, with bootstrap
  CIs and paired Wilcoxon tests throughout.
- **Real two-scale graph with functional edge weights** (`scripts/models.py`,
  `MILCellModelV2`): disjoint rank rings (local = self + 7 nearest; global =
  ranks 8–39) and distance-decay weights fed into attention (`edge_dim=1`).
  Ablations report nulls honestly (neither change helps retrieval).
- **Enhanced backbone (CPSformer-E)** (`scripts/extract_uni2_cellfeats.py` →
  `scripts/train_enhanced.py`): the identical graph stack pre-trained directly on
  UNI2 cell-crop embeddings; evaluated via `scripts/eval_suite.py --kind enh`.
- **Mosaic protocol** (`scripts/mosaic_test.py` + `scripts/mosaic_stats400.py`): the direct,
  annotation-free test of population-motif similarity (400 anchors).
- **Canonical, leak-free downstream benchmarks** (`scripts/survival_threeway.py`,
  `scripts/mutation_canonical.py`, `scripts/fusion_test.py`, `scripts/classify_crossmodel.py`).
- **Clinical features of the evaluated checkpoint** (`scripts/extract_cps_clinical.py`):
  replaces the legacy extractor, which loaded a different model class and a
  checkpoint that was not the one evaluated in the stress tests and the mosaic.
- **Leak-free MSI-H and drug-response benchmarks** (`scripts/msi_clean_benchmark.py`,
  `scripts/drug_clean_benchmark.py`): deterministic patient-level cross-validation
  and no test-set model selection. `msi_clean_benchmark.py --part B2` re-trains the
  earlier MSI protocol's architecture (`scripts/models_fm_cpsformer_msi.py`) under
  nested CV and reproduces its leakage (hash-randomised folds + best-epoch-on-test)
  fold by fold.

One-click workflow:

```bash
bash scripts/1_prepare_data.sh      # WSI -> regions -> DeepLabv3(HENUC1000)+watershed -> cells pkl
bash scripts/2_train.sh             # pre-train CPSformer + all controlled variants
bash scripts/2b_train_enhanced.sh   # Enhanced backbone: UNI2 cell-feature cache + training
bash scripts/3_extract_features.sh  # stress-test feature caches (+ extract_cps_clinical.py for the clinical libraries)
bash scripts/4_run_downstream.sh    # survival (3-way) / mutation / classification / fusion / MSI-H / drug response
bash scripts/5_stress_tests.sh      # stress suite + mosaic protocol + metrics with CIs
```

GPU selection must be via shell-level `CUDA_VISIBLE_DEVICES` (not in-Python
`os.environ`). Pre-trained weights for all revision variants and the Enhanced backbone are
in [`checkpoints_revision_best.zip`](https://drive.google.com/file/d/1mYg4jUbbfYqqJnZXBeHGfqMKVQKSd-bz/view?usp=sharing) (see the table above). Result figures/tables are not stored in Git.
