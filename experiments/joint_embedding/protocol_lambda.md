# Selecting the SIGReg weight, MNIST and ETTh1 (written before the multi-seed runs)

Status: fixed after the single-seed search (CNN, seed 11) and its test results had been seen,
and before any model listed here was trained. It is therefore not blind to those results.

- Grid: 0.0002, 0.001, 0.005, 0.02, 0.1, 0.5, 2.5, for both datasets.
- Models: joint-embedding MLP, CNN and Transformer, d = 32, 30 epochs, final weights.
- Pilot seeds: 101, 103, 107, 109, 113. They are not used in the evaluation (11, 23, 37, 51, 71).
- Data: fit on training codes, score on validation codes. Test data are not used.
- Admissibility: a weight is rejected as collapsed if, for any architecture, the validation
  effective rank averaged over the five seeds is below 2.
- Choice: among admissible weights, the best validation reader score averaged over the three
  architectures and five seeds (ETTh1: lowest MSE; MNIST: highest accuracy).
- Edge: if the choice is the smallest or largest grid value, extend the grid once by a factor
  of 5 on that side and apply the same rule.
- The choice is used for both widths (d = 8 and 32). Whatever it is, it is reported.
- Robustness, separate from selection: ETTh1 is evaluated on test data at every grid value.
  These results do not change the choice.

Tiny ImageNet keeps its single-seed choice; this protocol does not cover it.
