"""
Inference-time projection utilities for base-frame anchoring.

The current rel-base models predict an unconstrained relative base rigid frame.
These helpers softly project the predicted base translation toward a fixed
glycosidic anchor closure implied by the predicted backbone geometry and base
rotation, while leaving the model's orientation prediction untouched.
"""

from __future__ import annotations

import torch

from rna_backbone_design.data import all_atom as rna_all_atom
from rna_backbone_design.data import nucleotide_constants as nc


PURINE_RING_ATOMS = ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4")
PYRIMIDINE_RING_ATOMS = ("N1", "C2", "N3", "C4", "C5", "C6")


def _anchor_atom_name(nt_name: str) -> str:
    return "N9" if nt_name in {"A", "G"} else "N1"


def _ring_atom_names(nt_name: str) -> tuple[str, ...]:
    return PURINE_RING_ATOMS if nt_name in {"A", "G"} else PYRIMIDINE_RING_ATOMS


def _safe_normalize(vec: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return vec / torch.linalg.norm(vec).clamp(min=eps)


def _base_local_anchor(nt_name: str) -> torch.Tensor:
    nt_name = nt_name.upper()
    anchor_name = _anchor_atom_name(nt_name)
    atom_positions = {anchor_name: torch.zeros(3, dtype=torch.float32)}

    for atom_name, group_idx, atom_pos in nc.rigid_group_atom_positions[nt_name]:
        if group_idx == 10:
            atom_positions[atom_name] = torch.tensor(atom_pos, dtype=torch.float32)

    ring_coords = torch.stack([atom_positions[name] for name in _ring_atom_names(nt_name)])
    centroid = ring_coords.mean(dim=0)

    z_axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
    x_axis = atom_positions[anchor_name] - centroid
    x_axis = x_axis - torch.dot(x_axis, z_axis) * z_axis
    x_axis = _safe_normalize(x_axis)
    y_axis = _safe_normalize(torch.cross(z_axis, x_axis, dim=0))
    rot_base_to_chi = torch.stack([x_axis, y_axis, z_axis], dim=-1)
    return rot_base_to_chi.T @ (atom_positions[anchor_name] - centroid)


def _local_c1_from_anchor(nt_name: str, c1_anchor_distance: float) -> torch.Tensor:
    local_anchor = _base_local_anchor(nt_name)
    return local_anchor + torch.tensor(
        [float(c1_anchor_distance), 0.0, 0.0], dtype=torch.float32
    )


def default_local_c1(base_type: str, c1_anchor_distance: float) -> torch.Tensor:
    base_type = base_type.upper()
    if base_type == "MEAN":
        return torch.stack(
            [_local_c1_from_anchor(nt, c1_anchor_distance) for nt in ("A", "C", "G", "U")]
        ).mean(dim=0)
    if base_type not in {"A", "C", "G", "U"}:
        raise ValueError(
            "anchor_projection.base_type must be one of A/C/G/U/MEAN, "
            f"got {base_type!r}"
        )
    return _local_c1_from_anchor(base_type, c1_anchor_distance)


def project_base_translations(
    *,
    pred_trans: torch.Tensor,
    pred_rotmats: torch.Tensor,
    pred_torsions: torch.Tensor,
    pred_rel_rot: torch.Tensor,
    pred_rel_trans: torch.Tensor,
    pred_base_rot: torch.Tensor,
    pred_base_trans: torch.Tensor,
    local_c1: torch.Tensor,
    alpha: float,
    keep_mask: torch.Tensor,
    base_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """
    Softly project base translations toward a C1'-closure anchor.

    The anchor uses the predicted backbone atoms and predicted base rotation to
    enforce a canonical C1'--N9/N1 attachment. We express the raw translation
    deviation in the predicted base local frame, keep the selected subspace, and
    shrink the complement by `alpha`.
    """
    num_batch, num_res = pred_trans.shape[:2]
    all_na_mask = torch.ones(
        num_batch,
        num_res,
        dtype=torch.bool,
        device=pred_trans.device,
    )
    pred_atom37 = rna_all_atom.to_atom37_rna(
        pred_trans,
        pred_rotmats,
        all_na_mask,
        torsions=pred_torsions,
    )
    pred_c1 = pred_atom37[:, :, nc.atom_order["C1'"]]

    local_c1 = local_c1.to(device=pred_trans.device, dtype=pred_trans.dtype)
    anchor_base_trans = pred_c1 - torch.einsum(
        "...ij,j->...i",
        pred_base_rot,
        local_c1,
    )

    bb_rot_t = pred_rotmats.transpose(-1, -2)
    anchor_rel_trans = torch.einsum(
        "...ij,...j->...i",
        bb_rot_t,
        anchor_base_trans - pred_trans,
    )

    dev_rel_trans = pred_rel_trans - anchor_rel_trans
    dev_local = torch.einsum(
        "...ji,...j->...i",
        pred_rel_rot,
        dev_rel_trans,
    )

    keep_mask = keep_mask.to(device=pred_trans.device, dtype=pred_trans.dtype)
    scale_mask = keep_mask + float(alpha) * (1.0 - keep_mask)
    dev_local_proj = dev_local * scale_mask
    rel_trans_proj = anchor_rel_trans + torch.einsum(
        "...ij,...j->...i",
        pred_rel_rot,
        dev_local_proj,
    )
    base_trans_proj = pred_trans + torch.einsum(
        "...ij,...j->...i",
        pred_rotmats,
        rel_trans_proj,
    )

    base_mask = base_mask.to(dtype=pred_trans.dtype)
    rel_trans_proj = rel_trans_proj * base_mask[..., None]
    base_trans_proj = base_trans_proj * base_mask[..., None]

    return {
        "pred_rel_trans": rel_trans_proj,
        "pred_base_trans": base_trans_proj,
        "pred_c1_anchor": pred_c1 * base_mask[..., None],
        "anchor_rel_trans": anchor_rel_trans * base_mask[..., None],
    }
