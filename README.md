# Geometry of Latent Representations

Code, results and a reading list for the survey

> **Geometry of Latent Representations: A Survey of Reconstruction, Metrics, and Cross-Model Alignment**
> Manuscript in preparation for IEEE submission.

## Motivation

![Data near a manifold are mapped by an encoder to latent coordinates, and a decoder maps the coordinates back to a learned manifold](docs/figures/manifold_chart.png)

*An autoencoder learns a manifold and a coordinate chart at the same time. Good reconstruction alone does not fix which coordinates, or which distances, the latent space should have. (Schematic illustration.)*

Learned representations are reused far from the loss that produced them: a code trained to reconstruct an image is read by a classifier, a predictive embedding is used to plan actions, and the codes of one network are fed to the layers of another. Each use assumes something about the *geometry* of the latent space: that nearby codes mean similar things, that a direction has a consistent effect, or that two models arrange the same data in compatible ways.

The work that bears on this is large and fragmented. Differential geometry of generative models, geometric regularization, identifiability theory, self-supervised learning and representation similarity each use the word *geometry* for a different object, and a result in one area is easily over-read in another. A small reconstruction loss does not fix a metric, a matched metric does not fix which point means what, and a high similarity score does not supply a translator.

The survey organizes the literature around four questions that are logically distinct:

![The four questions, the families of methods that address each, and the controlled study examined against all four](docs/figures/organization.png)

*Organization of the survey. A yes to one question does not imply a yes to the next.*

| | Question | |
|---|---|---|
| Q1 | **Information** | Can the intended target be recovered from the code? |
| Q2 | **Geometry** | Which ruler assigns lengths and angles, and on which domain? |
| Q3 | **Symmetry** | Which changes of the code leave the model's behavior unchanged? |
| Q4 | **Correspondence** | What external evidence shows that two codes refer to the same thing? |

A yes to one does not imply a yes to the next.

## Findings

Each finding is conditional. Several supporting works are preprints without peer review.

| | Finding | Still open |
|---|---|---|
| F1 | Agreement between models follows from shared structure, under stated conditions. | Finite-sample guarantees for practical networks. |
| F2 | A ruler tied to data or behavior supports operations that the coordinate ruler does not. | Which ruler transfers across tasks. |
| F3 | Anti-collapse terms control statistics of the codes, not their geometry or content. | A regularizer that secures all three. |
| F4 | Factual data leave freedoms that only added structure removes. | Diagnostics for the needed assumptions. |
| F5 | Once the class of maps is restricted, few pairs can select the translator, but cannot restore lost information. | How many noisy pairs suffice. |

### From the controlled study

MLP, convolutional and Transformer encoders on MNIST, ETTh1 and Tiny ImageNet, trained as autoencoders or joint-embedding models. All experiments ran on a consumer laptop with an 8 GB GPU (NVIDIA GeForce RTX 4070 Laptop). Networks, data splits and training settings are listed under [experimental setup](experiments/README.md#experimental-setup).

- At code width 32, affine translation between autoencoders raised fixed-reader digit accuracy from 9.97% under raw code exchange to 83.83% (native 85.56%).
- On Tiny ImageNet, affine translation lowered cross-decoding error in units of the destination's native error from 3.69–8.88 to 1.07–1.15 at width 32. The fixed readers there are weak (mean native accuracy 4.69% and 6.34% at widths 32 and 128, over 200 classes).
- On ETTh1 the affine map beat orthogonal alignment on reconstruction, observed summaries and forecasts together in only 10 of 30 pairs.
- On ETTh1 at width 32, restoring every reader score still left median reconstruction error above native.
- Affine translation recovered less of native performance between joint-embedding models than between autoencoders in all six settings.

These are exploratory results on small models with a reused test split. The ETTh1 forecasters are much weaker than simple persistence, and the joint-embedding regularization weight is weakly determined on ETTh1.

## Answers to the four questions

What the controlled study answers for each question, what it cannot, and why. These are empirical observations about small models on three datasets, not general theorems.

| Question | What the experiments answer | What they cannot answer | Why not |
|---|---|---|---|
| **Q1** Information | In part. Linear readers recover MNIST digits (74.74% and 85.56%) and improve on the training mean for ETTh1 summaries, but recover little on Tiny ImageNet (4.69% and 6.34%; chance 0.5%). | Whether what a reader misses is absent from the code. | Only one reader class was tested, and its failure does not show that information is gone. |
| **Q2** Geometry | Matching a local metric need not match the readings: on ETTh1, tensor error fell by 11.7% while summary error rose by 18.3%. | Which ruler is right, and anything about geodesics or curvature. | Only ETTh1 has edits with a known correct effect, and only local responses were tested. |
| **Q3** Symmetry | Raw codes are not interchangeable. An affine map removes much of the mismatch (MNIST accuracy 9.97% to 83.83% at width 32), though not evenly on ETTh1. | The full set of code changes that leave behavior unchanged. | Only a few map classes were tested, and finite training does not meet the assumptions of the identifiability theorems. |
| **Q4** Correspondence | Paired inputs show which codes match: with shuffled pairs the reader error returns to about the constant-code level. Score distances alone cannot name the outputs. | Matching without pairs, how few pairs suffice, and causal or physical correspondence. | Every map was fitted on the full set of training pairs, and the data are recorded observations with synthetic edits. |

## Conclusions

Latent geometry is not a property that a network simply has. It is defined by a ruler, a domain and a purpose, and it transfers between models only as far as their behavior and an external reference constrain it. Reconstruction, distributional regularization, local isometry and representational similarity each remove some ambiguity and leave some. Simple maps restore much of the accessible information between architectures, yet agreement on one task, or on a local metric, does not secure agreement on others. Results become comparable when each states what is fixed, what is free and what was tested.

## What is here

| Folder | Contents |
|---|---|
| [`papers/`](papers/README.md) | Reading list by topic, its BibTeX source, and scripts to add new work |
| [`experiments/`](experiments/README.md) | Code for training, alignment, audits and figures |
| [`results/`](results/) | Saved measurements and the tables used in the paper |
| `docs/` | The overview figures above and their sources |
| `literature/compression/` | A check on information counts of the saved codes |

Datasets, trained weights and latent codes are not included; the scripts download or regenerate them.

## Quick start

```bash
pip install -r requirements.txt
```

Rebuild the joint-embedding tables and figure from the saved measurements (no GPU or data needed, but see [experiments](experiments/README.md) for the one-line setting):

```bash
GLS_RUNS=results/joint_embedding/runs python experiments/joint_embedding/report.py
```

## Keeping the reading list current

```bash
python papers/add.py 2405.07987 --topic alignment --note "Why it matters."   # arXiv id or DOI
python papers/build.py --check
```

See [papers/CONTRIBUTING.md](papers/CONTRIBUTING.md). Suggestions are welcome as issues or pull requests.

## Citation

To be added when the manuscript has a citable record.
