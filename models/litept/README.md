# LitePT-S encoder for CTP

This adapter uses the official LitePT-S **encoder only** (`enc_mode=True`),
with XYZ input (`in_channels=3`). It does not load pretrained weights or a
segmentation decoder. The stage widths are `(36, 72, 144, 252, 504)` and depths
are `(2, 2, 2, 6, 2)`, unchanged from upstream Small.

The final encoded voxels are mean-pooled per object (optionally max-pooled).
`models.ctp.ctp.projector` maps the resulting **504-dimensional** feature to
512 dimensions. PointNet++ retains its original 1024-to-512 projector and
checkpoint keys. Checkpoints from different backbones are not interchangeable.

## Configuration

```yaml
Model:
  point_model: litept_s
  point_model_options:
    grid_size: 0.05
    pooling: mean
    drop_path: 0.3
    shuffle_orders: false
```

See `configs/default.yaml` for the current LitePT-S research configuration.
Historical experiment configurations are local-only archived files.

```bash
python -m main.run --config configs/default.yaml --action train
python -m main.run --config configs/default.yaml --action eval --checkpoint PATH/TO/CHECKPOINT
```

The legacy evaluation branch of `python -m main.run` defaults to cosine fusion. The revision work separates classification
from training loss, fixes no-mask reordering, and moves loss inside DDP forward.
See [revision experiments](../../archived/cleanup_20261001/development/experiments/README.md) for controlled configurations
and CPU regression checks. LitePT CUDA/NCCL training still needs a real GPU smoke test.

## Point preparation

- The three object datasets return `lidar_mask` alongside `[N,3]` point data.
  For zero padding the mask is constructed from the original length. FPS
  outputs, repeat padding and KNN/jitter outputs are treated as valid points.
- The training/evaluation paths pass the mask to CTP. PointNet++ ignores it;
  LitePT removes padding before any voxelization or sparse convolution.
- Direct calls use `[B,3,N]` plus a boolean `[B,N]` mask. If the mask is omitted,
  **all** points are treated as real. Never infer validity from XYZ being zero.
- Coordinates are not centered or rescaled. `grid_size` is in input coordinate
  units (0.05 means 5 cm for meter-based data). Integer grid coordinates start
  at each object's minimum coordinate, independently of the other objects.
- Points in the same voxel are averaged before sparse convolution, preventing
  duplicate sparse indices. This is a deliberate deterministic adaptation of
  upstream's scene-level GridSample preprocessing, not an exact reproduction
  of its random representative-point sampling.
- Empty objects, non-finite valid points and unsupported coordinate extents
  fail explicitly. Very sparse inputs may collapse to one final voxel; they
  are still pooled into one output per object. As with upstream BatchNorm,
  training with only one total active voxel is unsupported (use eval mode for
  single-object inference).
- Serialization shuffling is disabled by default for repeatable inference.
  The adapter applies this flag to all pooling stages as well as the root;
  upstream's constructor only forwards it to the root serialization.
  Enabling it restores upstream's stochastic order selection, including eval.

## Optional CUDA dependencies

The existing PointNet++ path does not import these packages. LitePT needs a
CUDA-capable environment with compatible `spconv`, `torch-scatter`,
`flash-attn`, `timm`, and `addict` packages, in addition to the base CTP stack.
Use the [upstream installation instructions](https://github.com/prs-eth/LitePT#preparation)
and match compiled wheels to the installed PyTorch/CUDA versions. Do not
blindly replace an existing PyTorch installation.

For reference, upstream documents PyTorch 2.4.1 / CUDA 12.4, `spconv-cu124`,
and FlashAttention. `torch-scatter` wheels are available from
[PyG](https://data.pyg.org/whl/). This checkout uses upstream's **pure PyTorch
PointROPE** implementation; building its custom PointROPE extension is not
required. FlashAttention and sparse convolution are still required for the
actual backbone. No CPU alternative backbone is silently substituted.

After installing the base CTP environment and LitePT dependencies:

```bash
python scripts/check_point_encoder.py --config configs/default.yaml --count-only
python scripts/check_point_encoder.py --config configs/default.yaml --device cuda
```

The check script prints backbone/projector parameter counts and, unless
`--count-only` is specified, runs a real variable-length, zero-padded batch
through forward/backward, including a five-point object.

## Upstream provenance

- Repository: https://github.com/prs-eth/LitePT
- Revision: `436d04801c8151faebe66a1b2d368a9711e7e6aa`
- Paper: *LitePT: Lighter Yet Stronger Point Transformer*, CVPR 2026.
- Vendored files: `litept/model.py`, `litept/serialization/*.py`, and
  `libs/pointrope/pointrope_torch.py` (renamed `vendor/pointrope.py`).
- License: upstream MIT license is retained in `vendor/LICENSE`.
- Local vendor changes: use a relative PointROPE import; defer the optional
  `colorhash` visualization import until that function is called. The backbone
  math and parameter definitions are otherwise unchanged.

The published 12.7M number describes a segmentation configuration. Use the
check script to count this XYZ encoder plus the CTP projector; do not quote
12.7M as the parameter count of the adapted encoder.
