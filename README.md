# Contrastive Tensor Pre-training (CTP)

[![arXiv](https://img.shields.io/badge/arXiv-2603.07874-b31b1b.svg)](https://arxiv.org/abs/2603.07874)
[![Hugging Face Collection](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Collection-FFD21E)](https://huggingface.co/collections/Ximeng0831/ctp)
[![GitHub](https://img.shields.io/badge/GitHub-CTP-lightgrey?logo=github)](https://github.com/TAMU-CVRL/CTP)

Contrastive Tensor Pre-training (CTP) jointly aligns text, images, and point
clouds in a shared embedding space. It scores multimodal tuples in a
similarity tensor and masks negatives that partially match the anchor.

![Contrastive Tensor Pre-training framework](./figures/pipeline.jpg)

## Setup

Run commands from the repository root in a CUDA environment.

```bash
bash scripts/bash/setup_env.sh
conda activate ctp
```

Use `--check-only` to preview the installation. Add `--with-data` for raw
dataset processing and `--with-caption` for caption generation. See the
[LitePT-S setup notes](models/litept/README.md) for CUDA dependencies and an
encoder smoke test.

## Data

### Download sources

| Dataset | Data for the paper workflow | Download |
| --- | --- | --- |
| nuScenes 10-Sweep | 29,917 training and 10,711 validation triplets with RGB crops, aggregated LiDAR point clouds, and captions for the main and caption-ablation runs | [CTP-nuScenes-10Sweeps](https://huggingface.co/datasets/Ximeng0831/CTP-nuScenes-10Sweeps) |
| ULIP-ShapeNet | Point clouds, RGB renders, captions, taxonomy, and object lists | [ULIP ShapeNet Triplets](https://huggingface.co/datasets/SFXX/ulip/tree/main/ULIP_Shapenet_Triplets) |
| KITTI Tracking | 764 validation triplets for cross-dataset classification | [CTP-KITTI-Tracking](https://huggingface.co/datasets/Ximeng0831/CTP-KITTI-Tracking) |
| Waymo Open Dataset | Perception v2.0.1 modular validation data. Get `camera_image`, `lidar`, `lidar_box`, `projected_lidar_box`, and `lidar_calibration` | [Waymo downloads](https://waymo.com/open/download/) |

### Use the Hugging Face releases

The nuScenes and KITTI releases already include the image crops, point clouds,
and captions. Export each release once to the local format used by CTP.

1. Set the data roots below and install `datasets` and `pyarrow` in the Python
   environment you will use for the export.
2. On each dataset card, run the loading and export snippets in order. Set the
   nuScenes export directory to `CTP_PROTOCOL_ROOT` and the KITTI export
   directory to `CTP_DATA_ROOT/sweeps/kitti_tracking_triplets`.
3. Run the training or evaluation commands below. The loader reads the exported
   JSONL manifests and resolves the image and `.npy` point-cloud paths under
   `Dataset.asset_root`.

### Configure data paths

Set the dataset, manifest, and output paths before running an experiment. You
can edit `Dataset.train_data_path`, `Dataset.val_data_path`, and
`Dataset.asset_root` in the selected YAML or set the roots used by the configs.

```bash
export CTP_DATA_ROOT=/path/to/data
export CTP_PROTOCOL_ROOT="$CTP_DATA_ROOT/protocols"
export CTP_SHAPENET_ROOT=/path/to/ctp_shapenet
export CTP_RESULTS_ROOT="$PWD/results/checkpoints"
```

`asset_root` resolves relative paths in the manifests. The experiment YAMLs
expect the following prepared inputs.

- **nuScenes.** Put the 10-sweep triplet manifests for the paper split at
  `$CTP_PROTOCOL_ROOT/nuscenes_matched_ground01_train_eval/sweeps10/{train,eval}.jsonl`.
  Use the [nuScenes export example](https://huggingface.co/datasets/Ximeng0831/CTP-nuScenes-10Sweeps#export-files-for-ctp)
  to create these manifests and the caption-ablation manifests. The Hugging Face
  `validation` split is exported as `eval.jsonl`.
- **KITTI Tracking.** Use the [KITTI export example](https://huggingface.co/datasets/Ximeng0831/CTP-KITTI-Tracking#export-files-for-ctp-evaluation)
  to write `$CTP_DATA_ROOT/sweeps/kitti_tracking_triplets/kitti_tracking_triplet_val.jsonl`
  and its assets for `configs/eval/kitti_tracking.yaml`.
- **ULIP-ShapeNet.** Follow [Prepare ULIP-ShapeNet](#prepare-ulip-shapenet) to
  build the indexed TAR shards and the paper's train/evaluation manifests.
- **Waymo.** Follow [Waymo evaluation](#waymo-evaluation) to produce the local
  validation manifest and run cross-dataset classification.

### Prepare ULIP-ShapeNet

Use the [upstream ULIP release](https://huggingface.co/datasets/SFXX/ulip/tree/main/ULIP_Shapenet_Triplets).
Keep the downloaded archives in their original layout. The shard builder runs
on Linux and uses `numpy`, `Pillow`, and `ijson`.

```bash
python -m pip install huggingface_hub numpy Pillow ijson
hf download SFXX/ulip --type dataset --include 'ULIP_Shapenet_Triplets/*' \
  --local-dir "$CTP_DATA_ROOT/ulip"

python scripts/prepare/prepare_ulip_shapenet.py \
  --source "$CTP_DATA_ROOT/ulip/ULIP_Shapenet_Triplets" \
  --output "$CTP_SHAPENET_ROOT" --views 4 --image-size 224 --seed 831

python scripts/prepare/split_shapenet.py --source "$CTP_SHAPENET_ROOT" \
  --output "$CTP_PROTOCOL_ROOT/shapenet_train_eval_80_20_s42"
```

Seed 831 selects views during shard preparation. The split script uses seed 42
for the paper's category-stratified 80/20 object split (41,968 train, 10,492
evaluation, 55 classes). The loader uses the first stored view and its first
caption for training and evaluation. To reproduce the ShapeNet CTP-mask run:

```bash
bash scripts/bash/run_main.sh shapenet ctp_mask train
bash scripts/bash/run_main.sh shapenet ctp_mask eval
```

## Evaluate released checkpoints

The [Hugging Face model repository](https://huggingface.co/Ximeng0831/CTP#checkpoints)
provides five checkpoints each for nuScenes 10-Sweeps and ULIP-ShapeNet. All use
LitePT-S for point clouds and CLIP ViT-B/32 for images and text.

After preparing the data above, use `hf` from `huggingface_hub` to download and
evaluate a checkpoint. These examples use CTP on each dataset.

```bash
nuscenes_checkpoint=$(hf download Ximeng0831/CTP nuscenes-10sweeps/ctp_mask/model.pt)
python -m main.run --config configs/main/nuscenes/ctp_mask.yaml \
  --action eval --checkpoint "$nuscenes_checkpoint"

shapenet_checkpoint=$(hf download Ximeng0831/CTP ulip-shapenet/ctp_mask/model.pt)
python -m main.run --config configs/main/shapenet/ctp_mask.yaml \
  --action eval --checkpoint "$shapenet_checkpoint"
```

For ULIP-style, Symile, TRIANGLE, or GRAM, use `pairwise`, `symile`, `triangle`,
or `gram` in both the checkpoint path and the config filename. Use the
nuScenes checkpoint with the Vehicle8 launcher and the KITTI Tracking and
Waymo evaluation commands below. The released files support evaluation. To
resume training, use the `last.pt` from your training run.

## Train and evaluate

```bash
config=configs/main/nuscenes/ctp_mask.yaml

python -m main.run --config "$config" --action check
python -m main.run --config "$config" --action train
python -m main.run --config "$config" --action train --resume /path/to/last.pt
python -m main.run --config "$config" --action eval --checkpoint /path/to/last.pt
```

Omitting the config selects `configs/default.yaml`. Omitting the action
selects `check`. Use `preflight` to check training and validation manifest
paths, imports, and CUDA availability. Training writes to the YAML's
`output_dir`, which defaults to an experiment subdirectory under
`results/checkpoints/`. Evaluation uses `last.pt` in that directory by default
and accepts `--output /path/to/metrics.json`.

Use these commands for nuScenes Vehicle8 and cross-dataset classification.

```bash
bash scripts/bash/eval_nuscenes_vehicle.sh ctp_mask eval --checkpoint /path/to/last.pt

python -m main.run --config "$config" --action eval \
  --checkpoint /path/to/last.pt --eval-config configs/eval/kitti_tracking.yaml --no-retrieval
```

The Vehicle8 launcher prepares the merged manifest on first use. For Waymo,
use `configs/eval/waymo.yaml`. The evaluation YAML selects the target manifest
and vocabulary. Metrics in the output JSON are fractions. Joint mean class
accuracy is `classification.fusion.macro_accuracy`.

## Experiment configurations

| Experiment | Config under `configs/` |
| --- | --- |
| Main nuScenes and ULIP-ShapeNet runs | `main/{nuscenes,shapenet}/` |
| Full and masked scorer comparisons | `main/` and `ablations/mask_scorers/` |
| Candidate sampling (K = 128, 512, 2048, 8192) | `ablations/sampling/` |
| 100-epoch matched-candidate comparison | `ablations/pairwise_ctp_epoch100/` |
| Category-agnostic captions | `ablations/caption_qwen38_no_label/` |
| Row+Col+Diag mask | `ablations/anchor_planes/` |
| PointNet++ with input FPS | `ablations/pointnet2/` |

Use any training YAML with the commands above. The Bash launchers also run
groups of experiments.

```bash
bash scripts/bash/run_main.sh nuscenes all train
bash scripts/bash/run_main.sh shapenet ctp_mask eval
bash scripts/bash/run_mask_ablation.sh nuscenes all train
bash scripts/bash/run_sampling.sh all train
bash scripts/bash/eval_cross_dataset.sh ctp_mask all eval
```

### Experiment-specific options

- **Candidate sampling.** Evaluate the checkpoints saved every five epochs
  with the matching YAML and `--checkpoint`. The first is `epoch_004.pt`.
- **100-epoch comparison.** For both training YAMLs, pass
  `--action train --eval-config /path/to/vehicle8/eval_config.yaml` to record
  retrieval and Vehicle8 classification at epoch 0 and every five epochs.
  Get the overlay from `scripts/prepare/prepare_vehicle.py` using the standard
  nuScenes evaluation manifest. Vehicle8 metrics are written to
  `periodic_classification/` under the run's output directory.
- **Category-agnostic captions.** Provide the matching train/eval manifests
  under `$CTP_PROTOCOL_ROOT/nuscenes_ground01_sweeps10_caption_qwen38_27b_no_label_20261111/`.
  To generate captions, copy the standard manifests there and run the command
  below on each copy in a Transformers environment that supports the pinned
  27B model. Use those captions for retrieval and the standard Vehicle8 overlay
  for classification.

  ```bash
  python scripts/prepare/generate_captions.py --paper-27b --regenerate \
    --jsonl_path /path/to/copied/train.jsonl \
    --asset-root "$CTP_PROTOCOL_ROOT/nuscenes_matched_ground01_train_eval/sweeps10"
  ```

- **PointNet++.** The nuScenes configs use 1,024 points and the ShapeNet
  configs use 2,048. Pass `--num-points 1024` when a nuScenes model is evaluated
  with an overlay that sets a different budget.

## Generate triplet datasets

To generate triplets from raw data, download
[nuScenes v1.0 trainval](https://www.nuscenes.org/nuscenes#download) with camera
samples, LiDAR sweeps, and annotations, or the left color images, Velodyne point
clouds, camera calibration, and training labels from the
[KITTI Tracking benchmark](https://www.cvlibs.net/datasets/kitti/eval_tracking.php).

For nuScenes or KITTI Tracking extraction and caption generation, install the
optional dependencies in the CTP environment.

```bash
bash scripts/bash/setup_env.sh --with-data --with-caption
conda activate ctp
```

### nuScenes

Generate cropped images, object point clouds, and JSONL manifests. Use nine
historical sweeps plus the current frame for 10-sweep triplets.

```bash
for split in train val; do
  python scripts/prepare/build_triplets.py --dataset nuscenes \
    --data_path /path/to/nuscenes --save_path "$CTP_DATA_ROOT/sweeps" \
    --split "$split" --num_history_sweeps 9 --nusc_min_points 64
done
```

This writes `nuscenes_triplet_train.jsonl` and `nuscenes_triplet_val.jsonl`
under `$CTP_DATA_ROOT/sweeps/nuscenes_triplets_10sweeps/`. Use
`--num_history_sweeps 0` for single-frame triplets, which the script writes
under `nuscenes_triplets/`. To reproduce the paper runs, use the prepared
paper split manifests described in [Data](#data).

### KITTI Tracking

Generate the KITTI Tracking validation manifest.

```bash
python scripts/prepare/build_triplets.py --dataset kitti_tracking \
  --data_path /path/to/kitti_tracking --save_path "$CTP_DATA_ROOT/sweeps" --split val
```

### Waymo evaluation

Download the five components listed in [Download sources](#download-sources)
from Waymo Open Dataset Perception v2.0.1. Keep the Parquet files in
`/path/to/waymo/validation/<component>/`. Run the extractor in an environment
with the [Waymo v2 SDK](https://github.com/waymo-research/waymo-open-dataset),
NumPy, Pillow, SciPy, `tqdm`, `pyarrow`, and Open3D.

```bash
python scripts/prepare/build_waymo_triplets.py \
  --data_path /path/to/waymo --save_path "$CTP_DATA_ROOT/single/waymo_triplets" \
  --split val --segment_filter {0..49} --sample_interval 4 \
  --min_points 15 --min_ratio 0.8 --margin 5
```

With the full validation segment listing, `{0..49}` selects the first 50
segment IDs in sorted order. The reference manifest contains 34,287 triplets.
Use a fresh output directory because the extractor appends to an existing
manifest.

In the CTP environment, evaluate with the matching nuScenes-trained checkpoint.
The Waymo run reports four-class zero-shot classification using class prompts.

```bash
bash scripts/bash/eval_cross_dataset.sh ctp_mask waymo eval \
  --checkpoint /path/to/nuscenes/ctp_mask/last.pt
```

### Generate captions

Run the caption generator in the CTP environment on each manifest that needs
captions. The script updates the manifest in place.

```bash
python scripts/prepare/generate_captions.py \
  --jsonl_path "$CTP_DATA_ROOT/sweeps/nuscenes_triplets_10sweeps/nuscenes_triplet_train.jsonl"
```

Repeat with the validation manifest for caption-based retrieval. Use
`--help` on each script for additional options.

## Citation

If you find our work useful in your research, we would be grateful if you
could cite our paper using the BibTeX entry below.

```bibtex
@misc{tao2026ctp,
  title         = {Toward Unified Multimodal Representation Learning: Contrastive Alignment of Text, Image, and Point Cloud},
  author        = {Ximeng Tao and Dimitar Filev and Gaurav Pandey},
  year          = {2026},
  eprint        = {2603.07874},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2603.07874},
}
```
