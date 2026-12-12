"""
Geometry regularizers for RNA backbone finetuning.

These helpers operate on the atom37 RNA tensor returned by `to_atom37_rna()`
and only use a local backbone-heavy-atom subset so the first geometry finetune
pass stays stable and inexpensive.
"""

from __future__ import annotations

import itertools

import torch
import torch.nn.functional as F

from rna_backbone_design.data import nucleotide_constants as nc


ATOM_INDEX = {name: i for i, name in enumerate(nc.atom_types)}
BACKBONE_HEAVY_ATOMS = (
    "P",
    "OP1",
    "OP2",
    "O5'",
    "C5'",
    "C4'",
    "O4'",
    "C3'",
    "O3'",
    "C2'",
    "O2'",
    "C1'",
)
VDW_RADII = {
    "C": 1.70,
    "O": 1.52,
    "P": 1.80,
}


def _idx(atom_name: str) -> int:
    return ATOM_INDEX[atom_name]


SAME_RES_BONDS = (
    ("P", "OP1"),
    ("P", "OP2"),
    ("P", "O5'"),
    ("O5'", "C5'"),
    ("C5'", "C4'"),
    ("C4'", "O4'"),
    ("C4'", "C3'"),
    ("C3'", "O3'"),
    ("C3'", "C2'"),
    ("C2'", "O2'"),
    ("C2'", "C1'"),
    ("C1'", "O4'"),
)

NEXT_RES_BONDS = (
    ("O3'", "P"),
)

SAME_RES_ANGLES = (
    ("OP1", "P", "OP2"),
    ("OP1", "P", "O5'"),
    ("OP2", "P", "O5'"),
    ("P", "O5'", "C5'"),
    ("O5'", "C5'", "C4'"),
    ("C5'", "C4'", "O4'"),
    ("C5'", "C4'", "C3'"),
    ("O4'", "C4'", "C3'"),
    ("C4'", "C3'", "O3'"),
    ("C4'", "C3'", "C2'"),
    ("O3'", "C3'", "C2'"),
    ("C3'", "C2'", "O2'"),
    ("C3'", "C2'", "C1'"),
    ("O2'", "C2'", "C1'"),
    ("C4'", "O4'", "C1'"),
    ("O4'", "C1'", "C2'"),
)

NEXT_RES_ANGLES = (
    ("C3'", "O3'", "P"),
    ("O3'", "P", "OP1"),
    ("O3'", "P", "OP2"),
    ("O3'", "P", "O5'"),
)


def _angle_from_triplet(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    ba = a - b
    bc = c - b
    ba = F.normalize(ba, dim=-1, eps=1e-8)
    bc = F.normalize(bc, dim=-1, eps=1e-8)
    cos_theta = torch.sum(ba * bc, dim=-1).clamp(-1.0, 1.0)
    return torch.arccos(cos_theta)


def _safe_mean(loss: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.float()
    denom = mask.sum(dim=-1).clamp(min=1.0)
    return (loss * mask).sum(dim=-1) / denom


def compute_bond_length_loss(
    pred_atom37: torch.Tensor,
    gt_atom37: torch.Tensor,
    res_mask: torch.Tensor,
) -> torch.Tensor:
    """Per-sample bond length MSE against the reconstructed ground truth."""
    losses = []
    masks = []

    for a_name, b_name in SAME_RES_BONDS:
        a_idx, b_idx = _idx(a_name), _idx(b_name)
        pred_dist = torch.linalg.norm(pred_atom37[:, :, a_idx] - pred_atom37[:, :, b_idx], dim=-1)
        gt_dist = torch.linalg.norm(gt_atom37[:, :, a_idx] - gt_atom37[:, :, b_idx], dim=-1)
        losses.append((pred_dist - gt_dist) ** 2)
        masks.append(res_mask)

    for a_name, b_name in NEXT_RES_BONDS:
        a_idx, b_idx = _idx(a_name), _idx(b_name)
        pred_dist = torch.linalg.norm(
            pred_atom37[:, :-1, a_idx] - pred_atom37[:, 1:, b_idx], dim=-1
        )
        gt_dist = torch.linalg.norm(
            gt_atom37[:, :-1, a_idx] - gt_atom37[:, 1:, b_idx], dim=-1
        )
        pair_mask = res_mask[:, :-1] * res_mask[:, 1:]
        losses.append((pred_dist - gt_dist) ** 2)
        masks.append(pair_mask)

    all_losses = torch.cat([x.reshape(x.shape[0], -1) for x in losses], dim=-1)
    all_masks = torch.cat([x.reshape(x.shape[0], -1) for x in masks], dim=-1)
    return _safe_mean(all_losses, all_masks)


def compute_bond_angle_loss(
    pred_atom37: torch.Tensor,
    gt_atom37: torch.Tensor,
    res_mask: torch.Tensor,
) -> torch.Tensor:
    """Per-sample bond angle MSE in radians^2 against ground truth."""
    losses = []
    masks = []

    for a_name, b_name, c_name in SAME_RES_ANGLES:
        a_idx, b_idx, c_idx = _idx(a_name), _idx(b_name), _idx(c_name)
        pred_angle = _angle_from_triplet(
            pred_atom37[:, :, a_idx],
            pred_atom37[:, :, b_idx],
            pred_atom37[:, :, c_idx],
        )
        gt_angle = _angle_from_triplet(
            gt_atom37[:, :, a_idx],
            gt_atom37[:, :, b_idx],
            gt_atom37[:, :, c_idx],
        )
        losses.append((pred_angle - gt_angle) ** 2)
        masks.append(res_mask)

    for a_name, b_name, c_name in NEXT_RES_ANGLES:
        a_idx, b_idx, c_idx = _idx(a_name), _idx(b_name), _idx(c_name)
        pred_angle = _angle_from_triplet(
            pred_atom37[:, :-1, a_idx],
            pred_atom37[:, :-1, b_idx] if b_name != "P" else pred_atom37[:, 1:, b_idx],
            pred_atom37[:, 1:, c_idx],
        )
        gt_angle = _angle_from_triplet(
            gt_atom37[:, :-1, a_idx],
            gt_atom37[:, :-1, b_idx] if b_name != "P" else gt_atom37[:, 1:, b_idx],
            gt_atom37[:, 1:, c_idx],
        )
        if b_name == "P":
            # (O3'_i, P_{i+1}, X_{i+1})
            pred_angle = _angle_from_triplet(
                pred_atom37[:, :-1, a_idx],
                pred_atom37[:, 1:, b_idx],
                pred_atom37[:, 1:, c_idx],
            )
            gt_angle = _angle_from_triplet(
                gt_atom37[:, :-1, a_idx],
                gt_atom37[:, 1:, b_idx],
                gt_atom37[:, 1:, c_idx],
            )
        pair_mask = res_mask[:, :-1] * res_mask[:, 1:]
        losses.append((pred_angle - gt_angle) ** 2)
        masks.append(pair_mask)

    all_losses = torch.cat([x.reshape(x.shape[0], -1) for x in losses], dim=-1)
    all_masks = torch.cat([x.reshape(x.shape[0], -1) for x in masks], dim=-1)
    return _safe_mean(all_losses, all_masks)


def _make_same_res_exclusion_pairs() -> set[tuple[str, str]]:
    exclusions: set[tuple[str, str]] = set()
    graph = {atom: set() for atom in BACKBONE_HEAVY_ATOMS}
    for a, b in SAME_RES_BONDS:
        graph[a].add(b)
        graph[b].add(a)
        exclusions.add(tuple(sorted((a, b))))
    for left, center, right in SAME_RES_ANGLES:
        exclusions.add(tuple(sorted((left, right))))
    return exclusions


_SAME_RES_EXCLUSIONS = _make_same_res_exclusion_pairs()
_SAME_RES_CANDIDATE_PAIRS = [
    (a, b)
    for a, b in itertools.combinations(BACKBONE_HEAVY_ATOMS, 2)
    if tuple(sorted((a, b))) not in _SAME_RES_EXCLUSIONS
]
_NEXT_RES_EXCLUSIONS = {
    ("O3'", "P"),
    ("O3'", "OP1"),
    ("O3'", "OP2"),
    ("O3'", "O5'"),
    ("C3'", "P"),
}
_NEXT_RES_CANDIDATE_PAIRS = [
    (a, b)
    for a, b in itertools.product(BACKBONE_HEAVY_ATOMS, BACKBONE_HEAVY_ATOMS)
    if (a, b) not in _NEXT_RES_EXCLUSIONS
]


def compute_steric_repulsion_loss(
    pred_atom37: torch.Tensor,
    res_mask: torch.Tensor,
    tolerance: float = 0.6,
) -> torch.Tensor:
    """
    Per-sample local steric repulsion on same-residue and adjacent-residue
    backbone-heavy-atom pairs.
    """
    same_losses = []
    same_masks = []
    for a_name, b_name in _SAME_RES_CANDIDATE_PAIRS:
        a_idx, b_idx = _idx(a_name), _idx(b_name)
        dist = torch.linalg.norm(pred_atom37[:, :, a_idx] - pred_atom37[:, :, b_idx], dim=-1)
        threshold = VDW_RADII[a_name[0]] + VDW_RADII[b_name[0]] - tolerance
        overlap = torch.clamp(threshold - dist, min=0.0)
        same_losses.append(overlap ** 2)
        same_masks.append(res_mask)

    next_losses = []
    next_masks = []
    for a_name, b_name in _NEXT_RES_CANDIDATE_PAIRS:
        a_idx, b_idx = _idx(a_name), _idx(b_name)
        dist = torch.linalg.norm(
            pred_atom37[:, :-1, a_idx] - pred_atom37[:, 1:, b_idx], dim=-1
        )
        threshold = VDW_RADII[a_name[0]] + VDW_RADII[b_name[0]] - tolerance
        overlap = torch.clamp(threshold - dist, min=0.0)
        next_losses.append(overlap ** 2)
        next_masks.append(res_mask[:, :-1] * res_mask[:, 1:])

    all_losses = torch.cat(
        [x.reshape(x.shape[0], -1) for x in same_losses + next_losses], dim=-1
    )
    all_masks = torch.cat(
        [x.reshape(x.shape[0], -1) for x in same_masks + next_masks], dim=-1
    )
    return _safe_mean(all_losses, all_masks)
