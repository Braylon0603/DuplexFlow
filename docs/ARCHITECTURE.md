# DuplexFlow Architecture

## Coupled Frames

Each nucleotide has an absolute backbone frame and a nucleobase frame relative
to it. `geometry/frames.py` composes the absolute nucleobase pose for geometric
features and reconstruction. `flow.py` corrupts and integrates translations and
rotations while maintaining this parameterization.

## Projection-Guided Denoising

`model.py` directly constructs the denoiser as a PyTorch module. Separate
backbone and nucleobase states interact through `message_passing.py`.
`embeddings.py` builds geometric edge features and encodes local coordinate
changes produced by `projection.py`. The correction signal informs learned
refinement; it is not a complete energy model.

The three edge streams are backbone-backbone, nucleobase-nucleobase and
backbone-nucleobase. Spatial KNN masks and sequence-local neighbors restrict
geometric aggregation. Pair tensors remain dense; no sparse-memory claim is made.

## Training and Reconstruction

`training.py` directly implements the Lightning module, frame and geometric
losses, training procedure and coordinate export. There is no inherited chain
of baseline or experimental flow-model classes. The data module now loads RNA
frame features without unused sequence-supervision plumbing.

Sequence identities are supplied downstream for `reconstruction.py`.
Projection feedback and optional linkage correction of exported coordinates
are separate operations. Existing checkpoint settings determine both behaviors.

## Checkpoint Compatibility

State-dictionary keys, tensor shapes and optimizer parameter order are preserved. A few inactive parameter
slots and an unused sequence head remain only to load existing checkpoints
strictly; they do not condition generation on nucleotide identities. Legacy
configuration fields are accepted when loading earlier checkpoints.

Flattening constructors changes their initialization order. A newly trained
model is therefore not promised to be bitwise identical to an old training run
with the same seed. For an existing checkpoint, predictions, losses and gradients
are checked against the previous release. See `VERIFICATION.md`.

## Shared Utilities

General rotation, rigid-transform, atom-constant and point-attention utilities
remain where needed. They are not claimed as DuplexFlow-specific inventions.
Their source notices and licenses are preserved; see `THIRD_PARTY_NOTICES.md`.
