# SPAN: Sparse Hierarchical Modeling for Digital Pathology

[![Paper](https://img.shields.io/badge/Paper-CVPR%202026-b31b1b?logo=adobeacrobatreader\&logoColor=white)](https://openaccess.thecvf.com/content/CVPR2026F/papers/Wu_Learning_Spatial-Preserving_Hierarchical_Representations_for_Digital_Pathology_CVPRF_2026_paper.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**SPAN (Sparse Pyramid Attention Networks)** is a PyTorch framework for spatially
aware whole-slide image (WSI) analysis in computational pathology.

SPAN builds multiscale representations of gigapixel images from single-scale
patch embeddings. It uses patch coordinates to preserve the tissue layout and
sparse attention to model relationships between patches. The framework supports
multiple instance learning (MIL) for slide classification, patch-level
segmentation, and slide-level survival prediction.

<p align="center">
  <img src="assets/sparse_compute.gif" alt="How SPAN computes on a sparse patch grid: index, window attention, downsample, upsample" width="85%">
</p>

Official implementation of **SPAN: Learning Spatial-Preserving Hierarchical Representations for Digital Pathology**.

[Preprocessed datasets (Google Drive)](https://drive.google.com/drive/folders/1N7yNi_QigARVNeOuxuzFia53UUTspAPd?usp=sharing) ·
[Usage](#usage) · [FAQ](#frequently-asked-questions)

---

## News

* [HiST](https://github.com/wwyi1828/HiST), our follow-up work on spatial gene expression prediction from histology, is now available with code (ICML 2026). [ICML 2026 Poster](https://icml.cc/virtual/2026/poster/61463)

---

## Overview

Whole-slide images are extremely large, but tissue patches usually occupy only a sparse subset of the full slide canvas. SPAN is designed to model this sparse spatial structure directly.

To build a custom model, combine the sparse blocks in [`src.span`](src/span)
and configure downsampling, upsampling, and local/global attention through
[`slide_configs` and the model settings](#configuration).

The recommended preprocessing workflow is:

```text
raw WSIs
  -> modified CLAM patch extraction
  -> PatchPreprocess feature extraction
  -> SPAN training / evaluation through data_root
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/wwyi1828/SPAN.git
cd SPAN
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Related repositories

| Repository | Role |
|---|---|
| [Coordinate-aligned CLAM](https://github.com/wwyi1828/CLAM) | Extract WSI patches on a globally aligned grid. |
| [PatchPreprocess](https://github.com/wwyi1828/PatchPreprocess#wsi-feature-extraction) | Encode extracted patches and export feature files for SPAN. |
| [HiST](https://github.com/wwyi1828/HiST) | Related hierarchical sparse transformer for spatial gene expression prediction from H&E histology. |

## Data preparation

For the downloadable processed datasets linked above, proceed directly to
[Usage](#usage). For your own WSIs, follow the preprocessing route below.

SPAN does **not** read raw WSI files directly. It consumes pre-extracted slide-level feature files that contain both patch features and patch coordinates.

We recommend [PatchPreprocess](https://github.com/wwyi1828/PatchPreprocess#wsi-feature-extraction) with PNG patches from [coordinate-aligned CLAM](https://github.com/wwyi1828/CLAM). Match the saved coordinate step to the loader as described below.

### Why the coordinate convention matters

The model uses integer lattice coordinates for spatial indexing, downsampling,
and attention windows. The default loader divides stored coordinates by 224, subtracts the per-axis
minimum, and casts them to integers. It does not check whether this conversion
merges sites.
See [`normalize_coords`](tasks/vision/shared/h5.py).

| Stored `cords` | After normalization and integer conversion | Interpretation |
|---|---|---|
| `(0, 0), (224, 0), (448, 224)` | `(0, 0), (1, 0), (2, 1)` | Aligned grid with distinct sites. |
| `(0, 0), (224, 0), (240, 0)` | `(0, 0), (1, 0), (1, 0)` | Two sites collapse to the same lattice coordinate. |

Use globally aligned coordinates with a step matching the loader's divisor.
Check the saved coordinate units when changing patch level, magnification, or
step size. For a different coordinate step, adapt `coord_div` in the data-loading
code; it is not exposed as a top-level Hydra setting. After conversion, each
patch must have a unique, non-negative integer coordinate pair.

Each H5 feature file should correspond to one slide and contain at least:

```text
feats: patch features, shape [num_patches, feature_dim]
cords: patch coordinates, shape [num_patches, 2]
```

Optional fields include:

```text
label:   slide-level label
ratios:  patch-level annotation overlap ratios
caption: optional slide caption
```

Custom preprocessing pipelines can also be used if they produce the feature fields
and coordinate convention described above.

Set `data_root` to the folder containing the prepared feature files:

```bash
python -m tasks.vision.slide.classification.main \
  data_root=/path/to/features
```

The exact dataset-specific folder names are defined by the corresponding config and dataset loader.

---

## Quick feature-file check

Before training, you can quickly inspect one H5 file:

```python
import h5py

path = "/path/to/features/example_slide.h5"

with h5py.File(path, "r") as f:
    print(list(f.keys()))
    print("feats:", f["feats"].shape)
    print("cords:", f["cords"].shape)
    print("first coords:", f["cords"][:5])
```

Expected fields include `feats` and `cords`. For the default 224 x 224 non-overlapping patch setup, coordinates usually follow a 224-step WSI grid.

---

## Usage

### Slide-level classification

```bash
python -m tasks.vision.slide.classification.main \
  data_root=/path/to/features
```

You can override the dataset and feature variant from the command line:

```bash
python -m tasks.vision.slide.classification.main \
  dataset=C16 \
  features_variant=R50 \
  data_root=/path/to/features
```

### Patch-level segmentation

```bash
python -m tasks.vision.patch.segmentation.main \
  dataset=C16 \
  features_variant=R50 \
  data_root=/path/to/features
```

For patch-level segmentation, each slide should provide patch-level labels or annotation overlap ratios, usually stored as `ratios` in H5.

### Slide-level survival analysis

```bash
python -m tasks.vision.slide.survival.main \
  data_root=/path/to/features
```

If the clinical metadata is stored separately, set:

```bash
export SPAN_CLINICAL_ROOT=/path/to/clinical_metadata
```

or pass it directly:

```bash
python -m tasks.vision.slide.survival.main \
  data_root=/path/to/features \
  clinical_root=/path/to/clinical_metadata
```

---

## Configuration

SPAN is configured with [Hydra](https://hydra.cc/). Everything lives under `configs/`:

```text
configs/
├── classification.yaml          # task config: slide-level classification
├── segmentation.yaml            # task config: patch-level segmentation
├── survival.yaml                # task config: slide-level survival
├── model/
│   ├── span.yaml                # model config used by classification / survival
│   └── segmentation_span.yaml   # model config used by segmentation (encoder–decoder)
└── logging/
    └── default.yaml             # logging / W&B config
```

### How the configs compose

Each **task config** (`classification.yaml`, `segmentation.yaml`, `survival.yaml`) is the
entrypoint config for that task. Its `defaults:` list pulls in a **model config** and the
**logging config**, then `_self_` lets the task file override any of their values:

```yaml
defaults:
  - model: span        # load configs/model/span.yaml
  - logging: default   # load configs/logging/default.yaml
  - _self_             # values in this file win over the loaded defaults
```

Override individual settings on the command line with dotted paths:

```bash
python -m tasks.vision.slide.classification.main \
  data_root=/path/to/features \
  model.trans_type=swin \
  logging.wandb.enabled=true
```

### Task config (`classification.yaml` / `segmentation.yaml` / `survival.yaml`)

Top-level run settings shared by all tasks:

| Key | Meaning |
| --- | --- |
| `task` | Task name, used for run naming and result paths. |
| `dataset` | Which dataset/loader to use (e.g. `C16`, `TCGA_BRAC`). |
| `features_variant` | Feature set name: `R50` / `UNI` (1024), `PLIP` (768), `V2` (1280), or `CONCH` (512). Custom names require `features_dim`. |
| `data_root` | Folder holding the H5 feature files. Defaults to `$SPAN_DATA_ROOT` or `data`. |
| `features_dim` | Optional explicit input dimension for custom feature variants; known variants are resolved automatically. |
| `seed` / `epochs` / `num_workers` | Standard training run settings. |
| `n_groups` | (survival only) Number of discrete-time risk bins. |
| `clinical_root` | (survival only) Clinical metadata folder; defaults to `$SPAN_CLINICAL_ROOT` or `data_root/TCGA_clinical`. |

Each task file also has a block of **task-specific** options:

| Block | Key fields | Meaning |
| --- | --- | --- |
| `training` | `lr`, `weight_decay`, `early_stop_patience` | Optimization settings. |
| `training.coord_aug` | `enabled`, `schedule`, `mirror` / `shear` / `rotate` / `drop` | Coordinate-space augmentation on the patch grid, with an optional cosine schedule that anneals the augmentation strength over training. |
| `classification` | `aggr_method`, `cls_drop`, `head_act`, `head_div`, `head_norm` | Slide-level aggregation head and its dropout/activation/norm. |
| `segmentation` | `dice_weight`, `threshold` | Dice/BCE loss mix and the decision threshold for patch prediction. |
| `survival` | `alpha`, `aggregation`, `cls_drop` | Survival loss balance and the aggregation head. |

### Model config (`model/span.yaml`, `model/segmentation_span.yaml`)

This file defines the network architecture. See [Supported modules](#supported-modules) for
the block-type menus; the remaining fields are:

| Key | Meaning |
| --- | --- |
| `slide_configs` | Network spec: each digit is the number of transformer layers in a stage; `-` separates the encoder from an optional decoder. |
| `channel_factor` | Channel-width multiplier applied at each downsampling stage. |
| `embed_dim_div` | Sets the working width: `embed_dim = feature_dim / embed_dim_div` (and `num_heads = embed_dim / 64`). |
| `econvs_type` / `dconvs_type` | Encoder / decoder down/upsampling block type. |
| `trans_type` / `dtrans_type` | Encoder / decoder attention block type. |
| `window_size` | Attention window extent (windows span `2 * window_size` grid cells). |
| `ff_ratio`, `attn_drop`, `proj_drop`, `drop_path` | Transformer feed-forward ratio and dropout/stochastic-depth rates. |
| `input_projection` | The first-stage linear projection (`mlp_ratio`, `dropout`, `prenorm`, `bias`, …) that maps raw patch features into the working width. |
| `token_init_types` | Global summary tokens prepended to the sequence; each entry is `max` / `mean` / `std` pooling, or a `fix…` (fixed) / `lrn…` (learnable) randomly-initialized token. |
| `global_strategy` | How the global token interacts with conv stages: `identity`, `proj`, or `kernel`. |
| `pos_emb` | Positional encoding for attention: `rpb`, `alibi`, `rope`, or `none`. |
| `kernel_size` / `stride` / `dilation` | Sparse conv geometry on the patch grid. |
| `edge_mode` | Boundary handling for sparse convs: `none`, `count`, or `partial`. |
| `conv_bias`, `conv_norm_position`, `share_qkv` | Conv bias, pre/post norm placement, and whether Q/K/V projections are shared. |
| `skip_first` / `connection` | (Decoder only) encoder→decoder skip connections and how they merge (`concat`, `add`, `none`). |

### Logging config (`logging/default.yaml`)

| Key | Meaning |
| --- | --- |
| `mode` | Logging mode; does not select the best model. `disabled` requests offline W&B logging. |
| `results.dir` | Directory for metrics and logs. |
| `wandb.enabled` | W&B logging, **off by default**; enable with `logging.wandb.enabled=true`. |
| `wandb.project` / `wandb.entity` / `wandb.tags` / `wandb.notes` | W&B run metadata. |

---

## Supported modules

SPAN is built from interchangeable sparse blocks selected through the model config (`configs/model/*.yaml`) and overridable on the command line. Because every block operates on the integer patch grid, downsampling and upsampling stay index-consistent across resolution levels.

### Down/upsampling (`econvs_type` / `dconvs_type`)

| Type | Role | Notes |
| --- | --- | --- |
| `dwpatchconv` / `patchconv` | Sparse strided convolution downsampling | Depthwise (`dw`) or full conv; default encoder block |
| `patchmerge` | Sparse Swin-style patch merging | Concatenates a `stride × stride` neighborhood, then projects |
| `dwpatchinvs` / `patchinvs` | Sparse strided **upsample** (transpose conv) | Used in the decoder for segmentation |
| `pixelshuffle` | Sparse pixel-shuffle upsample | Sub-pixel expansion on the grid |
| `convnext` / `linear` / `projection` / `identity` | Same-resolution feature blocks | No spatial change |

Convolution, resampling, and attention now use custom GPU kernels on the patch grid, improving runtime over the previous release. On a TITAN RTX, a 128×128 grid with about 30% of the cells occupied (4853 patches, 1024-d, FP32):

| Blocks | Forward | Training |
| --- | --- | --- |
| depthwise down, transpose up | 40.8 ms → 21.4 ms | 104.1 ms → 62.3 ms |
| convolution, pixel shuffle | 42.3 ms → 30.1 ms | 94.8 ms → 79.0 ms |
| patch merge, transpose up | 41.7 ms → 23.3 ms | 102.9 ms → 67.9 ms |

Depthwise convolution variants use one group per input channel, so the output
channel count must be a multiple of the input channel count. In particular,
`dwpatchinvs` cannot directly reduce decoder channels. For a depthwise decoder,
use compatible settings such as `model.channel_factor=1 model.connection=add`;
use `patchinvs` or `pixelshuffle` when reducing channels or using concat skips.
Incompatible grouped convolution settings are rejected during configuration building.

### Window / global attention (`trans_type` / `dtrans_type`)

| Mode | Description |
| --- | --- |
| `long` | Longformer-style: shifted + non-shifted window self-attention plus a global-token relay (default) |
| `long_noshift` | Same as `long` without the shifted window |
| `swin` / `tradswin` | Pure shifted/non-shifted window self-attention (Swin-style), no global tokens |
| `swin_global` | Window attention with an added global-token stage |

The window extent is controlled by `window_size` (windows span `2 * window_size` grid cells). Example overrides:

```bash
python -m tasks.vision.slide.classification.main \
  data_root=/path/to/features \
  model.econvs_type=patchmerge \
  model.trans_type=swin \
  model.window_size=4
```

---

## Repository layout

```text
configs/          Hydra configs for vision tasks and model variants
src/span/         Core SPAN modules
tasks/vision/     Classification, segmentation, and survival entrypoints
lib/utils/        Runtime helpers used by the vision tasks
assets/           Figures and README assets
```

---

## Frequently Asked Questions

### How is SPAN different from traditional MIL methods?

In attention-based MIL (ABMIL), a slide can be represented as an unordered bag
of patch embeddings. SPAN also uses each patch's coordinates, so nearby patches
can exchange information before the model pools features for slide classification.

### How does SPAN compare with CLAM, TransMIL, and ABMIL?

On CAMELYON16 with UNI features, SPAN-MIL achieved 99.3% mean classification
accuracy, compared with 99.0% for both CLAM-SB and CLAM-MB, 95.7% for TransMIL,
and 98.0% for ABMIL. See [Table 1 of the paper](https://openaccess.thecvf.com/content/CVPR2026F/papers/Wu_Learning_Spatial-Preserving_Hierarchical_Representations_for_Digital_Pathology_CVPRF_2026_paper.pdf#page=7)
for variation across runs, other feature extractors, and additional datasets.

### Can SPAN process gigapixel whole-slide images efficiently?

SPAN works on precomputed tissue patch features. Windowed attention limits
local interactions to nearby patches, and downsampling reduces the number of
sites at coarser scales. Start with [data preparation](#data-preparation)
if you have raw slides.

### Does SPAN require multi-scale patch extraction?

No. Extract patches at one scale and keep their coordinates. The encoder
creates coarser representations by combining neighboring sites on the grid.

### Can I use UNI, CONCH, or other pathology foundation models?

Yes. Set `features_variant=UNI` for 1,024-dimensional embeddings or
`features_variant=CONCH` for 512-dimensional embeddings. For a custom encoder,
set `features_dim` to the embedding width and check the [feature file layout](#quick-feature-file-check).

### How does SPAN preserve spatial relationships between patches?

SPAN assigns each patch to an integer grid site and groups sites by their
coordinates during attention and downsampling. Check the [coordinate convention](#why-the-coordinate-convention-matters)
to make sure two patches never collapse onto the same site.

### Can SPAN be used for weakly supervised WSI segmentation?

Slide labels alone are insufficient for the released [segmentation trainer](tasks/vision/patch/segmentation/trainer.py).
It needs a target for each patch, such as an annotation overlap ratio.
For slide labels alone, use [slide-level classification](#slide-level-classification).

### How can I train SPAN on my own pathology dataset?

Save one H5 file per slide with aligned `feats`, `cords`, and the labels
required by your task. Check the [dataset loader](tasks/vision/shared/data.py)
for folder names and split rules. Add a loader for a new layout if needed,
then run the corresponding [training command](#usage) with your `data_root`.

---

## Citation

If you find this repository useful, please consider citing our paper:

```bibtex
@inproceedings{wu2026learning,
  title={Learning Spatial-Preserving Hierarchical Representations for Digital Pathology},
  author={Wu, Weiyi and Diao, Xingjian and Zhang, Chunhui and Gao, Chongyang and Xu, Xinwen and Li, Siting and Gui, Jiang},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={5484--5494},
  year={2026}
}
```

---

## License

This code is released under the MIT License.
