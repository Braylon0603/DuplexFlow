# Release Verification

Checks completed on 2026-12-12 in the existing source environment
(Python 3.11, PyTorch 2.7.0+cu128, PyTorch Lightning 2.6.1):

- All included Python files compile.
- `train.py --cfg job` and `sample.py --cfg job` resolve the flattened config.
- Six pytest checks pass: default settings, frame composition round-trip,
  finite linkage projection with fixed anchors, dual-stream forward output,
  full-atom export and isolation from the original source checkout.
- The original relative-frame K=32 epoch-159 checkpoint loads with
  `strict=True`: all 1,278 state tensors match.
- One 40-nt GPU sample runs successfully through `sample.py`, using two flow
  steps solely as a software smoke test, not a quality benchmark. Backbone PDB,
  trajectory and absolute base frames are written.
- The full-atom CLI exports an A/C/G/U sequence using those frames.
- The independent coverage CLI runs US-align and qTMclust for one sample and
  two references, verifies complete alignments and writes a summary.
- Hatchling builds the wheel successfully.

The source files are scanned for local home paths and common credential
patterns before committing. Training data, model weights, generated molecules,
raw evaluation outputs and the original Git history are excluded.

These checks use the existing installed environment, not a fresh installation.
A full training run, distributed training, end-to-end external gRNAde/RhoFold+
evaluation and the Phenix scoring command have not been rerun as part of this
code export. The release does not claim fresh reproduction of manuscript metrics.
