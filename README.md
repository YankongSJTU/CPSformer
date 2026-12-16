# CPSformer: Dissecting Cell-Population Representations in Histopathology

[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-ee4c37.svg)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-BSD%203--orange.svg)](LICENSE)

Official code repository for **"Dissecting Cell-Population Representations in Histopathology: Objective, Host Features, and Auxiliary Supervision versus Spatial Graph Topology"** (*Patterns* submission).

**CPSformer** (Cell Patch Set Transformer) provides a compact (3.4–6.8M-parameter) cell-population representation framework and a **58-model, dual-host controlled dissection suite** separating three forces commonly conflated in computational pathology: (i) spatial graph architecture, (ii) pre-training objective (scale-agnostic contrastive learning vs. auxiliary cancer-type supervision), and (iii) the frozen visual host supplying nuclear features (distilled ResNet-18 student vs. UNI2-h).

### Key Findings (58-Model Dual-Host Dissection)

- **Spatial graph topology adds zero measurable gain on either host**: across both distilled ResNet-18 and UNI2-h cell crops, a 3.4M-parameter appearance-only mean-pooling MLP (no coordinates, no graph, no transformer) matches or surpasses the full two-scale GAT–transformer across TCGA cross-scale retrieval, external CPTAC retrieval, stain robustness, and paired mosaics (all paired p ≥ 0.32).
- **Auxiliary cancer-type supervision ($\mathcal{L}_{\mathrm{cls}}$) drives cross-type gains over foundation models**: removing $\mathcal{L}_{\mathrm{cls}}$ ($\delta = 0$) drops CPSformer-E's density-matched mosaic gap by 76% (+0.181 → +0.044, tying tiled UNI2 at p = 0.90) and returns LUAD/LUSC hard-negative Top-1 below UNI2 (0.444–0.468 vs. 0.602); removing SAC ($w_{\mathrm{con}} = 0$) inflates cross-type scores (+0.414 mosaic, 0.821 LUAD/LUSC) while destroying within-type margin and pathological stage concordance (p = 0.595).
- **Pure zero-label SAC ($\delta = 0$) delivers an architecture-free geometric gain**: a 3.4M mean-pooling MLP trained with pure SAC on UNI2 cell crops (1.5 GPU-hours, zero cancer labels) expands cross-scale positive–negative margin 9.2× over untrained cell-mean pooling (+0.046 → +0.420; full stack +0.440, 72–80% above UNI2's +0.244), achieves the highest external CPTAC retrieval (R@1@300 = 0.975 vs. UNI2 0.960), removes mosaic density confounding (+0.071 → +0.070), and preserves within-type stage concordance (p = 0.042).
- **Six leak-free clinical benchmarks, completed into a 2×2 architecture-by-objective dissection of the UNI2 host & transparent audit**: patient-level nested CV across 19–22 TCGA cohorts (survival DSS/OS, driver mutation, 22-way classification, BRCA drug sensitivity, CRC MSI-H) scores the distilled model, four UNI2 cell-crop encoders (full stack and mean-pooling MLP under each objective) and the untrained mean of the same cell crops on identical patients, folds and heads. Graph layers never beat the mean-pooling MLP (small significant losses on DSS, mutation and drug response); the host swap that lifts external retrieval 0.774 → 0.975 leaves every clinical endpoint within noise of the distilled model; the auxiliary type loss lifts only the label-mirroring 22-way classification (0.915 vs UNI2 0.845); no trained cell-crop encoder beats the untrained mean of its inputs on drug response or MSI-H (0.618 vs 0.767); no encoder adds value over clinical covariates. Four corrected methodological confounds are documented (mosaic density confounding, black-canvas baseline anchors, training-time BatchNorm drift in the frozen distilled student, and clinical fold/epoch leakage).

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

**UNI2 cell-crop clinical feature libraries** (CPSformer-E family, Table 2 rows
"UNI2 cell crops"): `scripts/extract_enh_clinical.py` embeds the nuclei of every
clinical region with frozen UNI2-h exactly as in pre-training (bilinear 224,
ImageNet normalisation, fp16; `--max_cells 100` nuclei per region, deterministic
per-region permutation) and writes **five** region-level libraries from one pass —
CPSformer-E (`full_v2_enh`), `enh_app_only` (Mean+MLP, SAC + L_cls),
`enh_app_only_no_cls` (Mean+MLP, pure SAC), `enh_no_cls` (full stack, pure SAC) and
the untrained `cellmean_uni2` mean — into
`features_{cpsformer_enh,cpsformer_enh_app_only,cpsformer_enh_pure_sac,cpsformer_enh_no_cls,cellmean_uni2}<suffix>/`
(≈400 crops s⁻¹ on one A800; 34.7M crops for the 22 cohorts). Range-tagged shards
(`--row_start/--row_end`) are merged with `--merge_ranges`; a second pass with all
nuclei (`--max_cells 2500 --suffix _fullcells`, COAD/READ/BRCA) checks the cap.
`scripts/lane_enh_clin.sh` distributes cohorts over GPUs through an NFS queue and
`scripts/shard_enh_clin.sh` runs one row-range shard:

```bash
python scripts/extract_enh_clinical.py --cohorts COAD --max_cells 100 \
    --out_parent $CPS_FEATURE_ROOT --ref_dir $CPS_FEATURE_ROOT/features_UNI2 --workers 8
python scripts/extract_enh_clinical.py --merge_ranges --cohorts BRCA --suffix _fullcells
```

`scripts/run_enh_clinical_suite.py --phase A|B --task {msi,drug,classify,survival_dss,survival_os,mutation,fusion}`
then runs the canonical benchmarks of the table below on the five libraries (importing
the benchmark modules directly, so folds, seeds and heads are bit-identical) and writes
`results_enh_clinical*/`. `scripts/pretrain_clinical_overlap.py` quantifies how much the
clinical cohorts overlap the pre-training corpus (91.6% of benchmark patients).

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
| All six, UNI2 cell-crop family | `scripts/run_enh_clinical_suite.py --phase A\|B --task msi\|drug\|classify\|survival_dss\|survival_os\|mutation\|fusion` | the five UNI2 cell-crop libraries (CPSformer-E, Mean+MLP × 2 objectives, full-stack pure SAC, untrained cell mean) on the protocols above |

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


## Manuscript package (`paper/`)

`paper/` holds the submitted article and everything it reports: `manuscript/` (full manuscript in Word and
Markdown, Cell Press numbered-reference version, cover letter, highlights), `figures/` (Figures 1–5 and
S1–S2 in PDF/PNG; `panels/` holds Figure 4 a–c as separate files), `tables/` (Table 1 mosaic, Table 2 clinical benchmarks, `clinical_summary.csv`,
`clinical_facts.json` with every paired test), `supplementary/` (37-sheet Supplementary Data workbook; `S1_Model_key`
maps every model name used in the sheets to the raw run identifiers) and
`results/` (stress-test metrics for all 58 models, paired mosaic tables, and the six clinical benchmarks incl.
the five UNI2 cell-crop libraries at cap 100 and with all nuclei). Index: [`paper/README.md`](paper/README.md).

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
│   ├── extract_enh_clinical.py / run_enh_clinical_suite.py    # UNI2 cell-crop clinical libraries (5 encoders) + benchmarks
│   │   lane_enh_clin.sh / shard_enh_clin.sh / pretrain_clinical_overlap.py   # queue lanes, shards, corpus overlap
│   ├── extract_uni2_cellfeats.py / cluster_ids.py # UNI2 cell-feature / phenotype caches
│   ├── make_figures.py / make_fig4_mosaic.py / make_fig5_clinical.py /
│   │   make_table1_mosaic.py / profile_table.py / stage_concordance.py /
│   │   make_supplementary_v7.py / model_names.py / write_clinical_text.py / cellpress_refs.py /
│   │   md2docx.py / lane.sh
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

If you use CPSformer or the controlled dissection suite in your research, please cite:

```bibtex
@article{kong2026cpsformer,
  title={Dissecting Cell-Population Representations in Histopathology: Objective, Host Features, and Auxiliary Supervision versus Spatial Graph Topology},
  author={Kong, Yan and Lu, Hui},
  journal={Patterns (submitted)},
  year={2026}
}
```

## License

This project is released under the BSD 3-Clause License. See [LICENSE](LICENSE) for details.

## Acknowledgments

- Foundation model features: [UNI2](https://github.com/mahmoodlab/UNI), [CONCH](https://github.com/MahmoodLab/CONCH), [TITAN](https://github.com/dccxi/TITAN), [CHIEF](https://github.com/hms-dbmi/CHIEF), [Prov-GigaPath](https://github.com/prov-gigapath/prov-gigapath).
- Nucleus segmentation models trained on H&E histopathology datasets
- TCGA and CPTAC projects for providing publicly available cancer genomics and pathology data

## Updated pipeline (December 2026) — 58-model dual-host dissection & paired mosaic protocol

The repository carries the **complete revised pipeline** accompanying the
*Patterns* submission, with all scripts under `scripts/`. Headline updates:

- **Dual-host controlled dissection** (`scripts/train_variant.py`, `scripts/train_enhanced.py`,
  `scripts/lane.sh`): matched architecture controls (`app_only` 3.4M mean+MLP, `no_gat`
  transformer-only, `gcn`, `sage`, `k1_only`, `k2_only`, `no_edge_w`, `coord_only`,
  `random_init`), three-seed replicates, and four-level objective controls (`--delta 0` pure
  SAC, joint SAC + $0.8\,\mathcal{L}_{\mathrm{cls}}$, `--w_con 0` type-only, and untrained
  cell-mean pooling) across both frozen visual hosts (distilled ResNet-18 with `--bn_eval`
  and UNI2-h).
- **Corrected, training-consistent evaluation** (`scripts/eval_suite.py` /
  `scripts/metrics_suite.py` / `scripts/profile_table.py` / `scripts/stage_concordance.py`):
  fixes coordinate normalization, ImageNet normalization, BatchNorm drift (`--bn_eval`), and
  Task-B label order; computes bootstrap 95% CIs, paired Wilcoxon tests, external CPTAC
  retrieval, and within-type pathological stage concordance across 2,285 pairs.
- **Paired, density-matched mosaic protocol** (`scripts/mosaic_test.py`,
  `scripts/mosaic_stats400.py`, `scripts/make_table1_mosaic.py`): 370 shared anchors across
  SAME, MIXED, and MIXED-MATCHED conditions, with native single-region FM anchors, seam-free
  `*-mean` FM controls, untrained `cellmean` controls, and pooled-SD standardised gaps.
- **Canonical, leak-free clinical benchmarks** (`scripts/survival_threeway.py`,
  `scripts/mutation_canonical.py`, `scripts/fusion_test.py`, `scripts/classify_crossmodel.py`,
  `scripts/drug_clean_benchmark.py`, `scripts/msi_clean_benchmark.py`,
  `scripts/extract_cps_clinical.py`): features extracted from the evaluated checkpoint under
  deterministic patient-level nested CV with no test-set model selection.
- **Clinical dissection of the UNI2 host** (`scripts/extract_enh_clinical.py`,
  `scripts/run_enh_clinical_suite.py`, `scripts/lane_enh_clin.sh`, `scripts/shard_enh_clin.sh`,
  `scripts/pretrain_clinical_overlap.py`): UNI2 cell-crop feature libraries for all 22 clinical
  cohorts (≤100 nuclei per region, one UNI2 pass → five encoders incl. the untrained cell mean),
  every clinical benchmark re-run on them with identical patients / folds / heads, a cap-100
  vs all-nuclei check (COAD/READ/BRCA), and the pre-training/benchmark overlap audit.
- **Figures, tables & supplementary workbook** (`scripts/make_figures.py`,
  `scripts/make_fig4_mosaic.py`, `scripts/make_fig5_clinical.py`,
  `scripts/make_supplementary_v7.py` + `scripts/model_names.py` (display names and the model key),
  `scripts/cellpress_refs.py`, `scripts/md2docx.py`, `scripts/mendeley_add_refs.py` / `scripts/download_ref_pdfs.py`
  for the Mendeley-cited manuscript and its open-access PDFs).

One-click workflow:

```bash
bash scripts/1_prepare_data.sh      # WSI -> regions -> DeepLabv3(HENUC1000)+watershed -> cells pkl
bash scripts/2_train.sh             # pre-train CPSformer + all controlled variants
bash scripts/2b_train_enhanced.sh   # Enhanced backbone: UNI2 cell-feature cache + training
bash scripts/3_extract_features.sh  # stress-test feature caches (+ extract_cps_clinical.py / extract_enh_clinical.py for the clinical libraries)
bash scripts/4_run_downstream.sh    # survival (3-way) / mutation / classification / fusion / MSI-H / drug response
                                    # (+ run_enh_clinical_suite.py for the UNI2 cell-crop family)
bash scripts/5_stress_tests.sh      # stress suite + mosaic protocol + metrics with CIs
```

GPU selection must be via shell-level `CUDA_VISIBLE_DEVICES` (not in-Python
`os.environ`). Pre-trained weights for all revision variants and the Enhanced backbone are
in [`checkpoints_revision_best.zip`](https://drive.google.com/file/d/1mYg4jUbbfYqqJnZXBeHGfqMKVQKSd-bz/view?usp=sharing) (see the table above). The final manuscript package (Word + Markdown manuscript, cover letter, highlights, all figures, Tables 1–2, the 36-sheet supplementary workbook and every CSV behind the figures) is under [`paper/`](paper/) — see [`paper/README.md`](paper/README.md).
