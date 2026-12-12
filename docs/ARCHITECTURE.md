# Code Map

## Public Entry Points

| File | Purpose |
| --- | --- |
| `train.py` | Training and full-state resume, single GPU or DDP |
| `sample.py` | Flow integration, backbone PDB and absolute base-frame export |
| `evaluate.py` | Optional gRNAde/RhoFold+ self-consistency and coverage evaluation |
| `configs/duplexflow.yaml` | Flattened default K=32 configuration |
| `duplexflow/model.py` | Stable `DuplexFlow` denoiser import |
| `duplexflow/training.py` | Stable `DuplexFlowModule` import |
| `duplexflow/projection.py` | Linkage projection and reference geometry |
| `process_rna_pdb_files.py` | RNA preprocessing, including base frames |
| `scripts/reconstruct_fullatom.py` | Sequence-specific full-atom reconstruction |

## Core Implementation

All paths below are relative to `rna_backbone_design/`.

| Component | File |
| --- | --- |
| Default denoiser and within/cross-stream KNN masks | `models/nucleobase_flow_model_rel_v2_allpair_branch_cross_dual_node_predicted_feedback_directional_cross_knn.py` |
| Provisional prediction and feedback integration | `models/nucleobase_flow_model_rel_v2_allpair_branch_cross_dual_node_predicted_feedback_knn.py` |
| Projection-derived edge features | `models/edge_embedder_allpair_branch_cross_dual_node_predicted_feedback.py` |
| Local linkage correction | `models/backbone_suite_projector.py` |
| Geometric message passing | `models/nfmp_v4_branch_cross_dual_node_directional_cross_knn.py` and `models/nfmp_v4_branch_cross_dual_node_knn.py` |
| Relative-frame flow, corruption and sampling | `data/interpolant_rel_base_v2.py` |
| Backbone/base frame composition | `models/nucleobase_flow_model_rel_v2.py` |
| Losses and coordinate export | `models/nucleobase_flow_module_rel_v2_allpair_clash_noseq.py` and `models/nucleobase_flow_module_rel_v2_allpair_suiteprojected_noclash_noseq.py` |
| Full-atom reconstruction | `analysis/full_atom_utils.py` |

The long internal filenames are retained intentionally. These classes inherit
geometry, frame-update and training implementations from earlier base classes.
Their transitive dependencies are included, but unrelated experimental entry
points are not. Renaming or flattening that hierarchy would be a separate
refactor and could break old checkpoints. `SOURCE_MANIFEST.json` records the
source hashes of the copied files before release-only changes.

## Release-Only Changes

The neural-network equations, parameter names and loss implementations are
unchanged. The new entry points use one flattened configuration, local CSV
logging by default, and periodic checkpoints every 20 epochs without top-k
deletion. CLI inference options are retained when loading a training checkpoint.
The default release sampling budget is 100 steps. Flash-IPA imports are optional
when `model.use_flashipa=false`, as in the default configuration.
Trailing whitespace in inherited Python files is normalized for the release.

The implementation uses dense pair tensors with local KNN masks. This export
does not claim sparse-memory complexity.

## Projection During Inference

Projection-derived feedback is computed inside the denoiser during sampling.
Separately, the inherited prediction/export method applies linkage projection
to decoded coordinates when `experiment.training.suite_projection.enabled` is
true. This behavior is preserved rather than silently changed during packaging.
Both settings and the checkpoint configuration must be recorded when comparing
generated coordinates. Turning off feedback and turning off output projection
are different interventions.

## Evaluation Scope

Sequence identities are not conditioning inputs to the generator. Full-atom
export requires a separate designed sequence. Refolding self-consistency,
steric scores and local geometric descriptors measure different properties;
none by itself establishes native-pose accuracy or experimental functionality.

The inherited monitoring subset is sampled from the training pool; the export
does not introduce a new held-out validation split.
