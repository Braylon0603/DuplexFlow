# DuplexFlow

**Projection-Guided Dual-Frame Flow Matching for RNA 3D Structure Generation**

DuplexFlow jointly generates RNA backbone and nucleobase geometry without
conditioning on nucleotide identities. Backbone-relative nucleobase frames,
dual-stream geometric message passing and projection-derived edge feedback
connect global fold organization with local nucleotide geometry.

## Core Implementation

The method is implemented directly in the `duplexflow` package, not through a
chain of experimental model subclasses:

| File | Role |
| --- | --- |
| `duplexflow/model.py` | Dual-stream equivariant denoiser |
| `duplexflow/embeddings.py` | Geometric edge embeddings and projection feedback |
| `duplexflow/message_passing.py` | Backbone, nucleobase and cross-stream aggregation |
| `duplexflow/projection.py` | Local phosphodiester-linkage correction |
| `duplexflow/flow.py` | Coupled-frame corruption and flow integration |
| `duplexflow/training.py` | Losses, training and coordinate export |
| `duplexflow/reconstruction.py` | Sequence-specific full-atom reconstruction |
| `configs/duplexflow.yaml` | Default K=32 model and launch settings |

See [Architecture](docs/ARCHITECTURE.md) for frame conventions and checkpoint
compatibility. Data, model weights, generated molecules and experimental logs
are not included.

## Installation

Use Python 3.11 and a PyTorch 2.7 build matching your CUDA environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# CUDA 12.8 example; select compatible wheels for your machine.
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torch-scatter -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
python -m pip install -e '.[test]'
python -m pytest -q
```

Default generation does not require Flash-IPA, sequence-design models or
structure predictors. Optional evaluation tools are described in
[Evaluation](docs/EVALUATION.md).

## Prepare Data and Train

Obtain RNA PDBs separately and preprocess them, including nucleobase frames:

```bash
python prepare_data.py --pdb_dir data/rnasolo --write_dir data/rnasolo_proc
CUDA_VISIBLE_DEVICES=0 python train.py \
  data_cfg.csv_path=data/rnasolo_proc/rna_metadata.csv
```

For four GPUs, add `experiment.num_devices=4` and use
`CUDA_VISIBLE_DEVICES=0,1,2,3`. The metadata's `processed_path` entries must
point to readable files. The monitoring subset is sampled from the
training pool, not a new held-out validation split.

Defaults are 200 epochs, K=32, local CSV logging and checkpoints every 20 epochs,
with all periodic checkpoints and `last.ckpt` retained. Epochs are zero-based,
including 019, 039, ..., 159, 179 and 199. Full-state resume uses
`experiment.warm_start`; use trusted checkpoint files only.

## Sample Structures

Provide a compatible trained checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 python sample.py \
  inference.ckpt_path=checkpoints/duplexflow.ckpt \
  inference.name=duplexflow-k32 \
  inference.interpolant.sampling.num_timesteps=100 \
  inference.samples.samples_per_length=20
```

This generates 20 structures at each length 40, 50, ..., 150, plus absolute
nucleobase frames in `samples/duplexflow-k32/length_*/`. Sampling options come
from the CLI; the checkpoint supplies the network configuration and weights.

Projection feedback operates inside the denoiser. The coordinate exporter
also applies linkage correction when the checkpoint's
`experiment.training.suite_projection.enabled` is true. These are separate
settings, preserved during the refactor.

## Reconstruct Full Atoms

Assign a sequence separately, then instantiate its atoms using generated poses:

```bash
python -m scripts.reconstruct_fullatom \
  --backbone samples/duplexflow-k32/length_40/na_sample_0.pdb \
  --frames samples/duplexflow-k32/length_40/na_sample_0_base_frame.pt \
  --sequence YOUR_40_NUCLEOTIDE_ACGU_SEQUENCE \
  --output fullatom/sample_0.pdb
```

Replace the sequence placeholder with an actual A/C/G/U sequence. Reconstruction
does not imply energy minimization, native-pose accuracy or experimental validation.

## Evaluation and Attribution

[Evaluation](docs/EVALUATION.md) documents self-consistency, diversity, novelty
and MolProbity commands. [Verification](docs/VERIFICATION.md) records tests and
their limits. Shared geometry and attention utilities retain their licenses and
source notices in [Third-Party Notices](THIRD_PARTY_NOTICES.md).
