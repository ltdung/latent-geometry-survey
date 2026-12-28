# Experiments

All commands run from the repository root. Python 3.10 or newer; a CUDA GPU is assumed for training.

## Experimental setup

The same settings are given in Section S1 of the paper's supplement. The study trains deterministic autoencoders (AE) and joint-embedding (JEPA-type) models, each with MLP, CNN and Transformer encoders. No variational autoencoder was trained.

**Hardware and software.** One laptop with an NVIDIA GeForce RTX 4070 Laptop GPU (8 GB), Windows 11, Python 3.12, PyTorch 2.6.0 (CUDA 12.4), NumPy 1.26. For the joint-embedding study one model takes 2-70 s on MNIST or ETTh1 and 1-31 min on Tiny ImageNet.

### Data

| Dataset | Training / validation / test | Preparation |
|---|---|---|
| MNIST | 50,000 / 10,000 / 10,000 | Pixels / 255; validation stratified by digit (split seed 20261003); official test set |
| ETTh1 | 8,545 / 2,785 / 2,785 windows of 96 h | Records [0, 8640), [8640, 11520), [11520, 14400); seven channels standardized with training statistics; stride 1 h |
| ETTh1 forecasting | 8,449 / 2,785 / 2,785 | Next 96 oil-temperature values; history may start in the preceding period |
| Tiny ImageNet | 90,000 / 10,000 / 10,000 | 64x64; 50 images per class held out for validation (split seed 20261227); official validation images as test; encoders subtract 0.5 after / 255 |

No data augmentation or pretrained weights are used.

### Encoders

| | MNIST | ETTh1 | Tiny ImageNet |
|---|---|---|---|
| MLP | 784-84-64-d, ReLU | 672-96-64-d, ReLU | 12288-192-192-d, GELU |
| CNN | Conv2d 16, 32, 32; kernel 3, stride 2, padding 1; ReLU; 512-112-d | Conv1d 16, 32, 32; kernel 5, stride 2, padding 2; ReLU; 384-160-d | Conv2d 64, 128, 256, 256; kernel 3, stride 2, padding 1; GroupNorm(8), GELU; 4096-352-d |
| Transformer | 4x4 patches (49 tokens); width 64, 2 layers, 4 heads, feed-forward 128 | 6 h x 7 channel patches (16 tokens); width 64, 2 layers, 4 heads, feed-forward 128 | 8x8 patches (64 tokens); width 192, 8 layers, 4 heads, feed-forward 384 |

Transformers use learned position embeddings (truncated normal, std 0.02), pre-layer normalization, GELU, no dropout, a final LayerNorm, mean pooling and a linear map to d, without a class token.

**Decoders** see only the code. MNIST and ETTh1: d-128-D with ReLU (D = 784 or 672), sigmoid on MNIST. Tiny ImageNet: linear to 256x4x4, transposed convolutions (kernel 4, stride 2, padding 1) through 128, 64, 32 channels with GroupNorm(8) and GELU, a last one to 3 channels, sigmoid.

### Training

| | MNIST, ETTh1 | Tiny ImageNet |
|---|---|---|
| Code width d | 8, 32 | 32, 128 |
| Seeds | 11, 23, 37, 51, 71 | 11, 23, 37 |
| Optimizer | Adam, no weight decay | AdamW, weight decay 0.05 |
| Learning rate | 1e-3, constant | 1e-3; 3-epoch linear warm-up, cosine decay to zero |
| Batch size, epochs | 512, 30 | 512, 50 |
| Gradient norm clip | 1.0 | 1.0 |
| Precision | float32 (TF32 allowed) | bfloat16 autocast |
| Kept weights | AE: best validation epoch; JEPA: last epoch | same |
| SIGReg weight | 0.1 (MNIST), 2.5 (ETTh1) | 0.02 |
| Models | 60 AE, 60 JEPA | 18 AE, 18 JEPA |

The seed fixes the initial weights; batch order and masks come from a generator seeded with seed + 100000. Apart from the SIGReg weight, no hyperparameter was searched.

**Joint-embedding objective.** One block of each input is hidden: 24-48 consecutive hours set to zero (ETTh1), or a square with side 40-70% of the image side filled with 0 (MNIST) or 0.5 (Tiny ImageNet). A predictor, Linear(d+4, 256)-GELU-Linear(256, d), receives the code of the masked input and the block's center and size, and predicts the code of the full input. The loss is that mean squared error plus the weight times the average SIGReg value of the two codes (256 random directions redrawn each step, 17 points on [0, 3], scaled by the batch size). There is no target network and no stop-gradient.

### Fits on frozen codes

All are fitted on training codes; ridge penalties are chosen from {1e-6, 1e-3, 0.1, 1} on validation data without refitting.

- **Semantic readers:** ridge regression from standardized codes to the targets.
- **Translators:** identity, orthogonal Procrustes, ridge affine, affine on shuffled pairs, constant mean code; the joint-embedding comparison adds whitening, rotation and recoloring.
- **ETTh1 forecast heads:** d-128-96, Adam 1e-3, batch 512, at most 50 epochs, patience 8 on validation MAE.
- **Probe decoders:** the decoder above trained on each frozen encoder with Adam 1e-3, batch 512, 30 epochs (20 on Tiny ImageNet), best validation epoch.

## 1. Autoencoder study (MNIST, ETTh1)

```bash
python experiments/neural/data.py --prepare      # downloads and checks MNIST and ETTh1
cd experiments/neural && python -m unittest test_models test_training test_alignment && cd ../..
python experiments/neural/train.py               # 60 autoencoders and 30 forecast heads
python experiments/neural/report.py
python experiments/neural/validate_run.py
```

## 2. Analyses on the frozen encoders (run in this order)

```bash
python experiments/semantic_audit/audit.py
python experiments/semantic_audit/report.py
python experiments/metric_tensor/responses.py
python experiments/metric_tensor/compare.py
python experiments/metric_tensor/manuscript_figure.py
python literature/compression/check_codes.py
python experiments/consolidation/consolidate.py
python experiments/consolidation/verify.py
python experiments/reader_subspace/audit.py
python experiments/reader_subspace/figures.py
```

`semantic_audit/audit.py` refuses to overwrite an existing output folder.

## 3. Joint-embedding models and Tiny ImageNet

Needs step 1. Download Tiny ImageNet (`tiny-imagenet-200`) into `data/`, or set `TINY_IMAGENET` to its location. Run outputs go to `runs/joint_embedding/`, or to `GLS_RUNS` if set.

```bash
sh experiments/joint_embedding/run_all.sh        # several hours; finished work is skipped on rerun
```

The rule for choosing the regularization weight is in [protocol_lambda.md](joint_embedding/protocol_lambda.md).

To rebuild its tables from the saved measurements only (bash; in PowerShell set `$env:GLS_RUNS` first):

```bash
GLS_RUNS=results/joint_embedding/runs python experiments/joint_embedding/report.py
```

It still imports the model definitions in `experiments/neural/`, so PyTorch must be installed.

The Tiny ImageNet autoencoders also go through the analyses of step 2 that apply to images (code exchange, fixed readers, map comparison, reader gain and reader corrections). This reuses the trained models and takes a few minutes:

```bash
python experiments/joint_embedding/tiny_ae_analyses.py                 # needs the trained runs
python experiments/joint_embedding/tiny_ae_analyses.py --tables-only   # from the saved measurements
```

## 4. Figures and tables that include Tiny ImageNet

Needs steps 1 to 3 and `tiny_ae_analyses.py`. The MNIST images in two figures come from files your own run writes (`experiments/neural/runs/` and `experiments/reader_subspace/digit.npz`), because MNIST is not redistributed here.

```bash
python experiments/paper_figures/figures_tiny.py   # reader gain, decoded example, semantic audit
python experiments/paper_figures/tiny_extras.py    # images, heatmaps, spectra, corrections, three tables
```

Figures are written to `runs/paper_figures/`. The tables in `results/paper_tables/` get their Tiny ImageNet rows rewritten in place.

## What to expect on a rerun

The published runs used PyTorch 2.6 with CUDA 12.4 and NumPy 1.26; the reader analysis used PyTorch 2.11 and NumPy 2.0. Seeds are fixed, but bitwise agreement across hardware or library versions is not promised, so retrained numbers can differ slightly. The scripts check that their inputs are consistent with one another and stop if they are not.

## Data

MNIST, ETT (ETTh1) and Tiny ImageNet are not redistributed here. Use each under its own terms.
