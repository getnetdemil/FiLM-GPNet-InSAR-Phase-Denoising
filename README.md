Learning-Assisted InSAR DEM Enhancement
========================================

**IEEE GRSS 2026 Data Fusion Contest** submission.

> **FiLM-GPNet: Geometry-Aware Pseudo-Supervised Phase Restoration with Zero-Shot Generalization for Large Temporal InSAR Stacks**

This repository implements **FiLM-GPNet**, a stack-aware, pseudo-supervised deep learning pipeline for improving Interferometric SAR (InSAR) phase quality over large, geometry-diverse Capella Space X-band SAR stacks, with downstream improvements in DEM NMAD and temporal stack consistency.

---

## Key Results

FiLM-GPNet is evaluated against Goldstein filtering across three AOIs, including one zero-shot transfer site. The headline result is a **68% reduction in SBAS temporal residual** on the primary Hawaii stack.

| Metric | Gold AOI000 | Gold AOI024 | Gold AOI008 | Film AOI000 (Δ) | Film AOI024 (Δ) | Film AOI008† (Δ) |
|--------|:-----------:|:-----------:|:-----------:|:---------------:|:---------------:|:----------------:|
| Closure (rad) ↓ | 1.018 | 0.536 | 0.769 | **0.915** (−10%) | **0.468** (−6%) | 0.771 (0%) |
| Unwrap rate ↑ | 0.256 | 0.531 | 0.256 | **0.258** (+0.2pp) | **0.608** (+7pp) | 0.248 (−0.2pp) |
| DEM NMAD (m) ↓ | 40.13 | 18.32 | 40.13 | **39.44** (−2%) | **12.64** (−31%) | **39.40** (−2%) |
| Temporal res. (rad) ↓ | 1.158 | 1.069 | 1.486 | **0.367** (−68%) | **0.361** (−66%) | **1.450** (−2%) |

† AOI008 is zero-shot: the AOI024-trained checkpoint is applied without retraining.

- **AOI000** (Hawaii): cropped SLC, primary training + evaluation
- **AOI024** (W. Australia): full-scale SLC, separate training
- **AOI008** (Los Angeles): zero-shot transfer, no retraining

---

## JSTARS Journal Extension — Loss-Component Ablation (branch `JSTARS-ablation`)

The IGARSS 2026 result is being extended into a JSTARS joint journal paper
(sources in `JSTARS_Journal_Paper/`, mirrored to Overleaf). The journal
paper's Table II is a six-variant leave-one-out loss-component ablation on
AOI_000 (Hawaii), 20 epochs each, against a **repaired** full-objective
anchor that activates `L_tmp` — dead code in the published IGARSS training
recipe (the training loop never populated `phi_stack` / `sbas_A`). The
repair uses a per-batch stochastic SBAS surrogate with ridge-regularised
least-squares (`λ = 1e-3`); full narrative and reconciliation with the
IGARSS anchor are in `JSTARS_Journal_Paper/ablation_result.md`.

| Variant | Closure ↓ | Unwrap ↑ | NMAD ↓ (m) | Temporal ↓ |
|---|---:|---:|---:|---:|
| Goldstein baseline (same tree) | 1.017 | 0.256 | 40.13 | 1.158 |
| IGARSS published FiLM-GPNet | 0.915 | 0.258 | 39.44 | 0.367 |
| **Full objective (repaired, `L_tmp` active)** | **0.651** | 0.258 | 40.07 | 0.543 |
| Full − `L_unc` | 0.866 | 0.250 | 42.25 | **0.292** |
| Full − `L_cls` | 0.976 | 0.245 | 39.93 | 1.156 |
| Full − `L_tmp` | 0.681 | 0.254 | 40.12 | 0.582 |
| Full − `L_grd` | 0.717 | 0.254 | **39.73** | 0.552 |
| No FiLM conditioning (`--zero_film`) | 1.018 | 0.236 | 40.13 | 0.369 |

Headline findings (full discussion in `ablation_result.md` §3):

- **`L_cls` is load-bearing.** Removing the triplet closure loss (and the
  triplet dataloader with it) returns the model to within 4% of Goldstein
  on closure and essentially Goldstein on temporal residual.
- **`L_unc` exposes a DEM-vs-temporal trade-off.** Dropping it is
  best-in-table on temporal (0.292 rad, −46% vs the anchor) but
  worst-in-table on Height NMAD (42.25 m) — the heteroscedastic NLL
  down-weights the fringe-discontinuity pixels on which the SBAS fit
  depends.
- **FiLM drives pair-level restoration, not stack-level consistency.**
  Zero-FiLM collapses closure to Goldstein and gives the worst unwrap
  rate, yet keeps temporal nearly identical to the published anchor —
  stack-level consistency flows through `L_cls` + `L_tmp`, not through
  the geometry metadata.

### Reproducing Table II

```bash
# Six training runs (serial on one GPU, ~5 GPU-days total)
bash scripts/run_jstars_ablations_20261113.sh

# Six-variant eval sweep (inference → SNAPHU unwrap on SLURM → M1–M5)
bash scripts/run_jstars_eval_20261119.sh
bash scripts/status_jstars_eval_20261119.sh   # progress dashboard
```

### New files added on `JSTARS-ablation`

Timestamped per the project naming rule; the published IGARSS training
script and checkpoint are left untouched so Table I remains reproducible.

- `experiments/enhanced/train_film_unet_ltmp_active_20261113.py` — forked
  training script, activates `L_tmp` via the per-batch SBAS surrogate.
- `scripts/run_jstars_ablations_20261113.sh` — six-variant training
  orchestrator with `--dry-run`, `--only <tag>`, continue-on-error.
- `scripts/build_jstars_eval_tree_20261119.py` — builds a parallel
  `JSTARS_eval_*` output tree so the IGARSS outputs are not touched.
- `eval/compute_metrics_jstars_20261119.py` — eval fork for Table II.
- `scripts/unwrap_snaphu_jstars_20261119.py` and
  `scripts/slurm_jstars_snaphu_{20261119,fast,itee,multi}_20261119.sbatch` —
  SNAPHU SLURM templates for the eval sweep.
- `scripts/run_jstars_eval_20261119.sh`, `scripts/status_jstars_eval_20261119.sh` —
  eval orchestration and dashboard.
- `SLURM_tutorial.md` — two-part practical SLURM guide written while
  running the eval sweep (Part I: fundamentals; Part II: pitfalls,
  including the silent-kill-at-TIMEOUT behaviour).

---

## Method

### FiLM-GPNet Architecture

A **FiLM-conditioned encoder-decoder** that restores complex interferograms while conditioning on per-pair acquisition geometry. The Goldstein-filtered interferogram is used as input; per-pair geometry metadata modulates every decoder scale via Feature-wise Linear Modulation (FiLM).

| Property | Value |
|----------|-------|
| Input | `(B, 2, H, W)` — Goldstein-filtered Re, Im channels |
| FiLM conditioning | `z = [Δt, θ_inc, θ_graze, B_perp, mode, look, SNR]` (7-dim, z-scored) |
| Output | `(B, 3, H, W)` — Re_restored, Im_restored, log_variance |
| Architecture | 4-scale U-Net, channels `[32, 64, 128, 256]`, 512-channel bottleneck; FiLM after each BN |
| Parameters | 7.96 M |

FiLM rescaling at each scale: `h̃ = (1 + γ(c)) ⊙ h + β(c)`, where `γ, β` are linear projections of the geometry embedding `c ∈ ℝ⁶⁴`. The residual form `(1 + γ)` initialises close to identity.

### Pseudo-Supervised Training

FiLM-GPNet is trained **without clean reference interferograms**. Each SLC is split into two independent spectral sub-looks via FFT range-direction masking. The sub-look pair `(φ⁽¹⁾, φ⁽²⁾)` shares the deterministic interferometric phase but carries uncorrelated speckle — providing pseudo-supervision for Noise2Noise training. The combined loss is:

| Component | Weight | Purpose |
|-----------|--------|---------|
| Noise2Noise L1 | 1.0 | Sub-look 1 as input, sub-look 2 as noisy pseudo-target |
| Uncertainty NLL | 0.5 | Heteroscedastic calibration of per-pixel log-variance |
| Triplet closure consistency | 0.3 | Enforces `wrap(φ̂_ab + φ̂_bc − φ̂_ac) → 0` over triplets |
| SBAS temporal residual | 0.2 | Penalises deviation from the WLS phase model across the stack |
| Gradient preservation | 0.1 | Prevents over-smoothing of phase fringes |

**Training:** AdamW (lr=1e-4, weight decay=1e-5), cosine annealing, batch size 8, 50 epochs on a single A100 (40 GB). Seed 42.

The predicted `σ²(p)` propagates downstream as diagonal weights `W = diag(1/σ̄²_p)` in SBAS stack inversion, replacing the uniform Goldstein weighting.

---

## Data

All data comes from the **public Capella Space AWS S3 bucket** — no credentials required.

| Resource | Value |
|----------|-------|
| STAC collection | `https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-ieee-data-contest/collection.json` |
| S3 bucket | `s3://capella-open-data/data/` (region: `us-west-2`) |
| Dataset | 791 X-band spotlight SLCs across 39 AOIs |

```bash
# Verify access (no authentication required):
aws s3 ls --no-sign-request s3://capella-open-data/data/ | head -5
```

---

## Environment

```bash
conda create -n insar-dem python=3.10
conda activate insar-dem
pip install torch==2.4.0 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .
pip install boto3 pystac snaphu-py==0.4.1
```

Confirmed working: Python 3.10, PyTorch 2.4.0, CUDA 12.1, rasterio 1.3.x, numpy 1.26.x.

> **Note:** If rasterio fails with a `GLIBCXX` error, prepend `export LD_LIBRARY_PATH=<your_env>/lib:$LD_LIBRARY_PATH` before running any script.

---

## Quick Start

```bash
export REPO=/path/to/Learning-Assisted-InSAR-DEM-Enhancement
export ENV=/path/to/your/conda/env
export LD_LIBRARY_PATH=$ENV/lib:$LD_LIBRARY_PATH

# 1. Build full metadata index (STAC crawl — no download)
PYTHONPATH=$REPO conda run --prefix $ENV python \
    scripts/download_subset.py --index_only \
    --out_manifest data/manifests/full_index.parquet

# 2. Build interferometric pair graph for an AOI
PYTHONPATH=$REPO conda run --prefix $ENV python \
    scripts/build_pairs_manifest.py \
    --manifest data/manifests/full_index.parquet \
    --aoi AOI_000 --no-require-same-platform \
    --out data/manifests/aoi000_pairs.parquet \
    --triplets data/manifests/aoi000_triplets.parquet

# 3. Preprocess pairs (coregistration → interferogram → coherence → Goldstein)
PYTHONPATH=$REPO conda run --prefix $ENV --no-capture-output python -u \
    scripts/preprocess_pairs_full_image.py \
    --pairs_manifest data/manifests/aoi000_pairs.parquet \
    --raw_dir data/raw/AOI_000 \
    --out-dir data/processed/aoi000_pairs \
    --batch-workers 2 --min-coherence-mean 0.3

# 4. Train FiLM-GPNet
PYTHONPATH=$REPO conda run --prefix $ENV --no-capture-output python -u \
    experiments/enhanced/train_film_unet.py \
    --data_config  configs/data/capella_aoi_selection.yaml \
    --model_config configs/model/film_unet.yaml \
    --train_config configs/train/contest.yaml \
    --triplets_manifest data/manifests/aoi000_triplets.parquet

# 5. Evaluate (all 5 contest metrics)
PYTHONPATH=$REPO conda run --prefix $ENV --no-capture-output python -u \
    eval/compute_metrics.py \
    --checkpoint experiments/enhanced/checkpoints/film_unet/<run>/<run>_final.pt \
    --pairs_dir   data/processed/aoi000_pairs \
    --triplets_manifest data/manifests/aoi000_triplets.parquet \
    --out_dir     experiments/enhanced/outputs/aoi000
```

For the complete step-by-step guide with all CLI flags, logging patterns, and multi-AOI examples, see [`How_2_run_full_SLC.md`](How_2_run_full_SLC.md).

---

## Repository Structure

```
scripts/
  download_subset.py              # STAC crawl → manifest; S3 parallel download
  build_pairs_manifest.py         # Pair-graph construction with temporal/geometric filters
  preprocess_pairs_full_image.py  # Coreg → interferogram → coherence → Goldstein (full image)
  unwrap_snaphu.py                # SNAPHU phase unwrapping (snaphu-py backend)
  sbas_dem.py                     # Weighted multi-baseline DEM inversion
  plot_confidence_map.py          # 4-panel: raw / Goldstein / FiLM-GPNet / uncertainty
  plot_coherence_confidence.py    # Coherence vs FiLM-GPNet confidence scatter plot
  download_copernicus_dem.py      # Download Copernicus GLO-30 reference DEM tiles

src/
  insar_processing/
    filters.py          # Goldstein + coherence-adaptive Goldstein
    sublook.py          # FFT sub-look splitting for Noise2Noise training
    pair_graph.py       # Q_ij scoring, B_perp from orbit state vectors
    geometry.py         # Perpendicular baseline geometry
  models/
    film_unet.py        # FiLM-conditioned U-Net (primary model)
  losses/
    physics_losses.py   # N2N, uncertainty NLL, closure, temporal, gradient losses
  evaluation/
    closure_metrics.py  # All 5 contest metrics

eval/
  compute_metrics.py    # Goldstein vs FiLM-GPNet comparison: M1–M5 + CSV + figures

experiments/enhanced/
  train_film_unet.py    # Self-supervised FiLM-GPNet training
  checkpoints/film_unet/
    raw2gold_closure_20260321_1852/   # Hawaii checkpoint (SHA-256 in REPRODUCIBILITY.md)
    aoi024_finetune_closure_20260406_1503/  # AOI024 + zero-shot AOI008 checkpoint

configs/
  data/capella_aoi024_full_image.yaml   # AOI024 data config
  model/film_unet.yaml                  # Architecture: features, embed_dim, metadata_dim=7
  train/contest.yaml                    # lr=1e-4, epochs=50, seed=42, loss weights

data/
  manifests/            # Parquet pair/triplet manifests (SHA-256 in REPRODUCIBILITY.md)
  raw/                  # Downloaded SLCs (not in git)
  processed/            # Preprocessed pair directories (not in git)
  reference/            # Copernicus GLO-30 reference DEMs (not in git)
```

---

## Reproducibility

All results are reproducible from the public Capella S3 endpoint.

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for:
- STAC collection URL and S3 bucket
- SHA-256 checksums for all manifests and model checkpoints
- Random seeds and exact environment versions
- Step-by-step commands to reproduce each AOI result

---

## Citation

If you use this work, please cite the IEEE GRSS 2026 Data Fusion Contest dataset and this repository.
