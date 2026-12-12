# Optional Evaluation Dependencies

Core generation does not require gRNAde, RhoFold+, alignment executables or
Phenix. Their implementations, model weights and binaries are not redistributed
in this small source-only repository.

`evaluate.py` preserves the existing `EvalSuite` interface. To run it, prepare
the following separately, respecting each upstream license:

1. The RNA-FrameFlow-compatible gRNAde adapter and weights at
   `rna_backbone_design/tools/grnade_api/`.
2. The RNA-FrameFlow-compatible RhoFold+ adapter and weights at
   `rna_backbone_design/tools/rhofold_api/`.
3. US-align, qTMclust and TMscore executables, configured through
   `inference.evalsuite.paths`.
4. A reference PDB directory and RNA metadata CSV, including the cluster columns
   required by the inherited evaluator.

The adapter paths refer to the integration used by RNA-FrameFlow, not a claim
that a plain upstream gRNAde/RhoFold checkout can be copied there unchanged.
See the RNA-FrameFlow repository for its integration and weight preparation:
https://github.com/rish-16/rna-backbone-design

Useful upstream projects:

- gRNAde: https://github.com/chaitjo/geometric-rna-design
- RhoFold+: https://github.com/ml4bio/RhoFold
- US-align: https://github.com/pylelab/USalign
- Phenix: https://phenix-online.org/

After installing the adapters and their dependencies, use an empty output
directory for each evaluation:

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  inference.name=duplexflow-k32 \
  inference.evalsuite.eval_save_dir=evaluation/k32-run1 \
  inference.evalsuite.paths.rnasolo_path=data/rnasolo/ \
  inference.evalsuite.paths.rnasolo_metadata_path=metadata/rna_metadata.csv
```

The evaluator requires a GPU and the external models. This curated release
does not include their weights, so end-to-end external refolding is not covered
by the lightweight smoke tests.

## Coverage Without Refolding Models

For diversity and novelty alone, no gRNAde/RhoFold installation is needed:

```bash
python -m scripts.evaluate_coverage \
  --samples samples/duplexflow-k32 \
  --reference-dir data/rnasolo \
  --reference-list metadata/novelty_references.list \
  --usalign /path/to/USalign \
  --qtmclust /path/to/qTMclust \
  --output evaluation/coverage
```

Supply the exact reference list used for the comparison. The script records
its hash and verifies that every sample was aligned against every reference.

For backbone MolProbity clashscore, activate Phenix in your shell first:

```bash
python -m scripts.clashscore \
  --input-dir samples/duplexflow-k32 \
  --output evaluation/backbone-clashes \
  --omit-o2-prime
```

The last flag matches the manuscript's backbone convention by omitting O2'.
It does not remove nucleobases from full-atom input. Use backbone-only PDBs for
backbone scores and omit the flag for full-atom scores. Each structure runs in
an isolated temporary directory to avoid Phenix output-file collisions.

## Metric Conventions

- Self-consistency validity uses scRMSD <= 5.5 angstroms or scTM >= 0.45.
- The underlying evaluator prints **pdbTM**, where lower is better. Manuscript
  novelty is **1 - pdbTM**, where higher is better.
- Always preserve the exact novelty reference list when comparing variants.
- Backbone-only and full-atom clashscores use different atom sets and must not
  be conflated. Use a separately installed Phenix/MolProbity for steric scoring.
- Full-atom reconstruction uses the generated absolute base frames and a
  separately designed sequence, not template replacement of predicted poses.
