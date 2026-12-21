# SR-TTA

**Sparsity-Resilient Online Test-Time Adaptation for Real-Time Cross-Continental Photovoltaic Array Segmentation**

Tianyu Liu, Haiyu Li, Herui Zhang
Xuzhou College of Industrial Technology

Official PyTorch evaluation code for the IEEE GRSL manuscript. Experiments start from externally supplied source checkpoints. The repository contains the evaluation pipeline and frozen source split, with data and weights supplied by the user.

## Method

SR-TTA freezes batch normalization statistics ($\eta=0$) and updates BN affine parameters and the main segmentation head bias. A dual-guard trigger selects tiles whose 99th percentile foreground probability reaches 0.25. A batch mean above 0.08 suppresses distillation while retaining the budget and source anchor on triggered updates.

The EMA teacher averages four lossless, inverse-aligned views drawn from the $D_4$ group (identity, horizontal and vertical reflections, and a 90° counterclockwise rotation). Inter-view uncertainty weights the soft binary cross-entropy and Dice losses. A windowed sparsity budget uses the first 320 unlabeled images to estimate a reference foreground rate. LH-DG interpolates the updated parameters toward the source before the EMA update. At nominal batch sizes below 16, a detached FIFO supplies the preceding images and the learning rate and pullback scale with the current batch size divided by 16. Only the single-view student prediction is scored.

## Layout

```text
configs/
  pv_splits.json           relative source image paths grouped by split
  sr_tta_grsl.json         paper defaults
scripts/
  run_eval.py              main, mixed, ablation and batch suites
sr_tta/
  data/                    image-only stream and evaluator annotations
  methods/                 SR-TTA, baselines and ablations
  metrics/                 native metrics, trajectories and paired bootstrap
  models/                  four backbones and checkpoint loading
```

## Setup

Use Python 3.10 or newer with a CUDA-enabled PyTorch installation. The reference platform used Python 3.10.20, PyTorch 2.0.0 with CUDA 11.8, NumPy 1.26.4, Pillow 12.1.1 and one NVIDIA RTX 4090 (24 GB). The runner uses FP32 with TF32 disabled. GPU kernels and software versions can affect online trajectories and throughput.

```bash
pip install -r requirements.txt
python scripts/run_eval.py --help
```

### Data and checkpoints

- **Source.** Download [PV01, PV03 and PV08](https://zenodo.org/records/5171712). Extract the three directories under one root. The seed-42 split in `configs/pv_splits.json` uses resolution and scene strata, grouping identical file hashes. It contains 2,598 training, 559 validation and 559 test images. Use the relative image names to locate their corresponding label files. Source training is outside the evaluation entry point.
- **Target.** Extract [BDAPPV](https://zenodo.org/records/7358126) with the [official folder layout](https://github.com/gabrielkasmi/bdappv). Pass the directory containing `metadata.csv`, `google/img`, `google/mask`, `ign/img` and `ign/mask`. Preserve identifiers and the original 400 × 400 tiles. The loader checks inventory counts and metadata for missing controlled annotations. Missing masks for eligible background tiles are treated as all zero.
- **Weights.** Provide the best seed-42 validation checkpoint for each source-trained two-class model under `checkpoints/` as `ddrnet23slim.pth`, `pidnet_s.pth`, `stdcseg.pth` and `unet.pth`. Use a plain PyTorch state dictionary or one nested under `model` or `state_dict`. Model keys must match `sr_tta.models.MODELS[name]()`. The loader discards only recognized training heads and requires every deployment parameter. Exact reproduction of the reference numbers requires the original frozen weights. For a single model, use `--checkpoint` to specify any trusted compatible file.

## Evaluation

Run from the repository root. Commands below assume the dataset is in `data_local/bdappv`. Each combination starts from a fresh source model. Use a new output directory for a repeat run.

```bash
# One backbone and one method
python scripts/run_eval.py --data data_local/bdappv --models pidnet_s --methods SR-TTA --output outputs/single

# Table I, all eight methods and paired 95% bootstrap intervals
python scripts/run_eval.py --data data_local/bdappv --models ddrnet23slim pidnet_s stdcseg unet --bootstrap --output outputs/main

# Three independently permuted streams, five methods
python scripts/run_eval.py --data data_local/bdappv --suite mixed --models ddrnet23slim pidnet_s --seeds 42 2026 3407 --output outputs/mixed

# Seven mechanism variants per backbone
python scripts/run_eval.py --data data_local/bdappv --suite ablation --models ddrnet23slim pidnet_s --output outputs/ablation

# Batch-size robustness and the additional single-frame DDRNet run
python scripts/run_eval.py --data data_local/bdappv --suite batch --models pidnet_s --sizes 1 4 8 16 --output outputs/batch
python scripts/run_eval.py --data data_local/bdappv --models ddrnet23slim --methods SR-TTA --sizes 1 --output outputs/batch
```

For a quick check add `--limit 512` to a command without bootstrap. The first 320 images are warm-up for SR-TTA. The continual stream visits 28,807 Google tiles then 17,325 IGN tiles without a reset. Mixed streams permute the same 46,132 tiles using NumPy PCG64. Each image is resized to 512 × 512 and normalized using ImageNet statistics. The evaluator resizes probabilities to 400 × 400 using bilinear interpolation with `align_corners=False` and thresholds at 0.50 inclusive. Only the evaluator reads ground truth after predictions.

Each run writes `summary.json`, `per_image.csv` and `trajectory.csv` (500-image windows plus a final partial window). Bootstrap resamples paired tiles 10,000 times with seed 42 against SourceOnly and SourceOnly+D4. All IoU pools confusion counts across the whole stream. Pos IoU pools positive tiles. NegPx FPR measures the fraction of predicted foreground pixels on entirely negative tiles. Streaming FPS includes synchronized online inference and updates, excluding disk I/O and metric aggregation.

EATA uses a source-parameter L2 anchor in the source-free setting. SourceOnly+D4 uses the same four aligned views with frozen source weights. The ablation suite includes SA-BN, frozen-statistics entropy, frozen-statistics sparse adaptation and equivariant distillation with the budget, anchor and pullback disabled.

## Table I · Combined BDAPPV results

Continual Google to IGN, batch size 16. Metrics are percentages except FPS. Values are rounded to three decimals from the reference runs.

| Backbone | Method | All IoU ↑ | Pos IoU ↑ | NegPx FPR ↓ | FPS ↑ |
|---|---|---:|---:|---:|---:|
| DDRNet-23-slim | SourceOnly | 15.072 | 20.292 | 0.510 | 1043.511 |
| DDRNet-23-slim | BNAdapt | 4.154 | 9.440 | 10.045 | 1018.696 |
| DDRNet-23-slim | Tent | 6.437 | 13.556 | 5.823 | 373.512 |
| DDRNet-23-slim | EATA | 4.155 | 9.440 | 10.044 | 903.841 |
| DDRNet-23-slim | SAR | 4.560 | 10.215 | 8.942 | 196.043 |
| DDRNet-23-slim | RoTTA | 3.265 | 7.665 | 13.749 | 195.950 |
| DDRNet-23-slim | SourceOnly+D4 | 16.186 | 20.822 | 0.402 | 366.374 |
| DDRNet-23-slim | SR-TTA | 20.224 | 23.065 | 0.176 | 333.719 |
| PIDNet-S | SourceOnly | 17.192 | 24.489 | 0.576 | 864.743 |
| PIDNet-S | BNAdapt | 4.252 | 10.626 | 10.034 | 838.427 |
| PIDNet-S | Tent | 7.263 | 16.192 | 5.179 | 285.207 |
| PIDNet-S | EATA | 4.252 | 10.626 | 10.033 | 754.177 |
| PIDNet-S | SAR | 5.230 | 12.631 | 7.841 | 165.616 |
| PIDNet-S | RoTTA | 3.111 | 8.089 | 14.855 | 159.207 |
| PIDNet-S | SourceOnly+D4 | 17.514 | 24.615 | 0.528 | 291.948 |
| PIDNet-S | SR-TTA | 23.473 | 27.813 | 0.230 | 264.602 |
| STDC-Seg | SourceOnly | 16.376 | 23.926 | 0.750 | 687.019 |
| STDC-Seg | BNAdapt | 4.673 | 10.504 | 8.716 | 679.695 |
| STDC-Seg | Tent | 6.129 | 13.033 | 6.240 | 251.152 |
| STDC-Seg | EATA | 4.673 | 10.504 | 8.715 | 653.958 |
| STDC-Seg | SAR | 4.908 | 10.923 | 8.216 | 142.796 |
| STDC-Seg | RoTTA | 3.053 | 7.117 | 14.405 | 176.715 |
| STDC-Seg | SourceOnly+D4 | 17.699 | 24.926 | 0.618 | 217.383 |
| STDC-Seg | SR-TTA | 22.663 | 29.315 | 0.402 | 176.312 |
| U-Net | SourceOnly | 19.664 | 25.212 | 0.347 | 93.641 |
| U-Net | BNAdapt | 2.806 | 6.254 | 14.430 | 91.039 |
| U-Net | Tent | 3.213 | 6.998 | 12.250 | 11.977 |
| U-Net | EATA | 2.806 | 6.254 | 14.430 | 85.388 |
| U-Net | SAR | 2.851 | 6.342 | 14.157 | 12.217 |
| U-Net | RoTTA | 2.013 | 4.672 | 21.196 | 12.319 |
| U-Net | SourceOnly+D4 | 19.948 | 24.995 | 0.308 | 23.451 |
| U-Net | SR-TTA | 20.649 | 24.772 | 0.243 | 55.603 |

## Citation

Provisional BibTeX entry for the manuscript.

```bibtex
@unpublished{liu_sr_tta,
  title  = {Sparsity-Resilient Online Test-Time Adaptation for Real-Time Cross-Continental Photovoltaic Array Segmentation},
  author = {Liu, Tianyu and Li, Haiyu and Zhang, Herui},
  note   = {IEEE Geoscience and Remote Sensing Letters manuscript}
}
```

## License

[MIT](LICENSE). The license includes the original MIT notices for the adapted DDRNet, PIDNet and STDC components. The bilinear U-Net uses a checkpoint-compatible implementation. Datasets and separately supplied checkpoints remain subject to their own terms.
