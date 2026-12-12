# DuplexFlow

**Projection-Guided Dual-Frame Flow Matching for RNA 3D Structure Generation**

DuplexFlow generates RNA backbone and nucleobase geometry without conditioning
on nucleotide identities. It combines backbone-relative nucleobase frames,
dual-stream geometric message passing and projection-derived edge feedback.

This is a curated **core-code export**, not the original experiment workspace.
The default is the K=32 model. Training data, checkpoints, generated molecules,
logs, manuscripts and rebuttal files are intentionally excluded. Pretrained
weights are not bundled; provide a compatible checkpoint for sampling or train
one with the included code.

## What to Read

Start with `train.py`, `sample.py`, `configs/duplexflow.yaml` and the stable imports
in `duplexflow/`. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) maps these to the
original core implementation. Internal dependency filenames are preserved for
checkpoint compatibility; unrelated experimental variants are excluded.

## Installation

Use Python 3.11. Install a PyTorch 2.7 build matching your CUDA environment first,
then install this repository:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Example only: select the wheel index appropriate for your CUDA environment.
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torch-scatter -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
python -m pip install -e '.[test]'
python -m pytest -q
```

The source environment used PyTorch 2.7.0+cu128 and PyTorch Lightning 2.6.1.
No Flash-IPA installation is required for the default non-flash model.
See [docs/EVALUATION.md](docs/EVALUATION.md) for optional external evaluation tools.

## Data Preparation

Obtain RNASolo RNA PDBs separately, then preprocess them:

```bash
python process_rna_pdb_files.py --pdb_dir data/rnasolo --write_dir data/rnasolo_proc
```

Set `data_cfg.csv_path` to the resulting metadata CSV. Its `processed_path`
column must point to readable preprocessed files. Base-frame features are
computed by this preprocessor; `add_base_frame_to_pkls.py` is provided only for
updating older processed files and modifies those files in place.

No data or metadata are uploaded with this repository. The inherited data
loader filters lengths to 40-150 nt and samples a training-pool monitoring
subset; this release does not create a new held-out validation/test split.

## Training

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  data_cfg.csv_path=data/rnasolo_proc/rna_metadata.csv
```

Four-GPU training:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py \
  data_cfg.csv_path=data/rnasolo_proc/rna_metadata.csv \
  experiment.num_devices=4
```

Defaults: 200 epochs, K=32, local CSV logging, checkpoint every 20 epochs,
all periodic checkpoints retained, and `last.ckpt`. Epoch numbers are zero-based,
so the saved periodic epochs include 019, 039, ..., 159, 179 and 199.
Enable W&B explicitly with `experiment.log_wandb=true`.

Full-state resume uses `experiment.warm_start`; do not use an untrusted checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py \
  data_cfg.csv_path=data/rnasolo_proc/rna_metadata.csv \
  experiment.num_devices=4 \
  'experiment.warm_start=checkpoints/epoch\=059-step\=YOUR_STEP.ckpt'
```

## Sampling

```bash
CUDA_VISIBLE_DEVICES=0 python sample.py \
  inference.ckpt_path=checkpoints/duplexflow.ckpt \
  inference.name=duplexflow-k32 \
  inference.interpolant.sampling.num_timesteps=100 \
  inference.samples.samples_per_length=20
```

This generates 20 structures for each length 40, 50, ..., 150 (240 total), plus
absolute base frames at `samples/duplexflow-k32/length_*/na_sample_*_base_frame.pt`.
CLI sampling settings override any inference settings saved in the checkpoint;
network parameters/configuration still come from that checkpoint.

Projection feedback is used during inference. The inherited coordinate-export
path can also apply a final linkage correction, controlled by the checkpoint's
`experiment.training.suite_projection.enabled` setting. This behavior is
preserved, not silently disabled by the code export.

## Full-Atom Reconstruction

Design a sequence separately (for example with gRNAde), then place its base atoms
using the saved generated poses:

```bash
python -m scripts.reconstruct_fullatom \
  --backbone samples/duplexflow-k32/length_40/na_sample_0.pdb \
  --frames samples/duplexflow-k32/length_40/na_sample_0_base_frame.pt \
  --sequence YOUR_40_NUCLEOTIDE_ACGU_SEQUENCE \
  --output fullatom/sample_0.pdb
```

Replace the sequence placeholder with an actual A/C/G/U sequence of the correct
length. Reconstruction is not energy minimization or experimental validation.

## Reproducibility and Attribution

- `SOURCE_MANIFEST.json` identifies the selected source files and their hashes.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) lists release-only changes.
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) preserves upstream attribution.
- Dataset preparation, trained weights and external-tool setup remain separate
  prerequisites. This source export alone does not reproduce all manuscript tables.

Based on RNA-FrameFlow and Protein FrameFlow; retain their licenses and cite
the underlying work when using the inherited components.
