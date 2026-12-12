# Evaluation

## Self-Consistency

`duplexflow/evaluation/consistency.py` designs candidate sequences, refolds them
and compares their structures with the generated RNA. It writes per-sequence
and per-structure CSVs plus a JSON summary.

Install gRNAde and RhoFold+ adapters and their weights separately. Their module
paths are configurable under `inference.evaluation.adapters`; the expected
interfaces are `gRNAde.design_from_pdb_file`, `RhoFold`, `rhofold_config`
and `get_features`. External implementations are not bundled or relabeled as
DuplexFlow code. Set `paths.rhofold_checkpoint` and `paths.tmscore_path`.

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  inference.name=duplexflow-k32 \
  inference.evaluation.output_dir=evaluation/k32-run1 \
  inference.evaluation.paths.rhofold_checkpoint=checkpoints/rhofold.pt \
  inference.evaluation.paths.tmscore_path=/path/to/TMscore
```

Defaults are eight designed sequences per structure and design temperature 0.1.
The minimum-RMSD candidate is selected, and scTM is taken from that same
candidate, preserving the manuscript protocol. RMSD uses C3', C4' and O3';
TM-score uses the external RNA TMscore executable. Validity thresholds are
scRMSD <= 5.5 angstroms and scTM >= 0.45.

Use an empty output directory for each run. Missing or incomplete refolding
results raise an error rather than silently reducing the denominator.

## Diversity and Novelty

These metrics require alignment executables and references, not refolding models:

```bash
python -m scripts.evaluate_coverage \
  --samples samples/duplexflow-k32 \
  --reference-dir data/rnasolo \
  --reference-list metadata/novelty_references.list \
  --usalign /path/to/USalign \
  --qtmclust /path/to/qTMclust \
  --output evaluation/coverage
```

The exact reference list is part of the protocol. The script verifies complete
sample-reference comparisons and records the list hash. Novelty is
`1 - mean(max reference TM2)`; it is not the raw pdbTM score.

## Steric Quality

Activate a separately installed Phenix environment, then run:

```bash
python -m scripts.clashscore \
  --input-dir samples/duplexflow-k32 \
  --output evaluation/backbone-clashes \
  --omit-o2-prime
```

The flag omits O2' to match the manuscript backbone convention. It does not
remove nucleobases from full-atom input: use backbone-only PDBs for backbone
scores. For full-atom scores, use reconstructed full-atom PDBs without that flag.
Each scoring job uses an isolated temporary directory.

## Interpretation

Self-consistency tests computational sequence-structure compatibility; it does
not establish native-pose accuracy or biological function. Backbone and
full-atom clashscores use different atom sets. Contact geometry and contact
prevalence should also be reported separately.
