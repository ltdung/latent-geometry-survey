# Experiments

All commands run from the repository root. Python 3.10 or newer; a CUDA GPU is assumed for training.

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
