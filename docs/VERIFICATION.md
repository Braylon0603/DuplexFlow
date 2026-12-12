# Verification

The refactor was checked in the existing Python 3.11 / PyTorch 2.7.0+cu128 /
PyTorch Lightning 2.6.1 environment.

## Core Equivalence

Using the same existing K=32 epoch-159 checkpoint and fixed synthetic inputs:

- All 1,278 state tensors load with `strict=True`.
- Parameter registration order is retained for positional optimizer-state loading.
- Eight predicted output tensors match the pre-refactor implementation.
- Fifteen training-loss components match.
- All 1,044 computed parameter-gradient tensors match.
- The maximum absolute difference in each comparison is 0.0 on this check.

The test uses a fixed small synthetic batch, not a complete benchmark or proof
of identical behavior for every possible input. Constructor simplification
changes initialization order for new training runs.

## Other Checks

Unit tests cover defaults, frame composition, projection, forward output,
full-atom reconstruction, package isolation and paired-candidate selection.
CLI configuration, wheel building, GPU sampling and full-atom export are also
smoke-tested. Data, checkpoints and test molecules are not bundled.

The refolding evaluator is a smaller, standalone implementation that retains
candidate-selection, atom-selection and threshold conventions. Its ranking
logic is unit-tested; end-to-end external gRNAde/RhoFold+ inference is not
rerun in this code-only refactor. Full distributed training, a clean-environment
installation and Phenix scoring have not been revalidated.
