"""Backbone-relative frame composition and geometric update utilities."""

import torch
from torch import nn
from duplexflow.geometry import rotations as so3_utils
from duplexflow.layers.point_attention import Linear


def se3_log_pairs(
    R_i: torch.Tensor, t_i: torch.Tensor, R_j: torch.Tensor, t_j: torch.Tensor
) -> torch.Tensor:
    """
    Compute the SE(3) log map of the relative transformation T_i^{-1} * T_j
    for all pairs (i, j).

    Uses the decoupled approximation:
        log_SE3(T_rel) ≈ [log_SO3(R_i^T R_j),  R_i^T (t_j - t_i)]

    This is SE(3)-equivariant: invariant under global rigid body transformations.

    Args:
        R_i, R_j : [B, N, 3, 3]  rotation matrices
        t_i, t_j : [B, N, 3]     translation vectors

    Returns:
        [B, N, N, 6]  (3D rotation log + 3D frame-relative translation)
    """
    B, N = R_i.shape[:2]
    R_i_exp = R_i.unsqueeze(2).expand(B, N, N, 3, 3)
    R_j_exp = R_j.unsqueeze(1).expand(B, N, N, 3, 3)
    R_rel = torch.matmul(R_i_exp.transpose(-1, -2), R_j_exp)
    so3_log = so3_utils.rotmat_to_rotvec(R_rel.reshape(-1, 3, 3)).reshape(B, N, N, 3)
    so3_log = torch.nan_to_num(so3_log, nan=0.0, posinf=0.0, neginf=0.0)
    t_i_exp = t_i.unsqueeze(2).expand(B, N, N, 3)
    t_j_exp = t_j.unsqueeze(1).expand(B, N, N, 3)
    dt = t_j_exp - t_i_exp
    t_rel = torch.einsum("...ij,...j->...i", R_i_exp.transpose(-1, -2), dt)
    t_rel = torch.nan_to_num(t_rel, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.cat([so3_log, t_rel], dim=-1)


class BaseFrameUpdate(nn.Module):
    """
    Predicts a 6D update vector for the base frame rigid body from node embed.
    The update is gated externally by g(t_base) before being composed.
    """

    def __init__(self, c_s: int):
        super().__init__()
        self.linear = Linear(c_s, 6, init="final")

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """Returns [B, N, 6] update vector."""
        return self.linear(s)


def compose_nucleobase_frame(bb_rot, bb_trans, rel_rot, rel_trans):
    base_rot = torch.matmul(bb_rot, rel_rot)
    base_trans = bb_trans + torch.einsum("...ij,...j->...i", bb_rot, rel_trans)
    return (base_rot, base_trans)


def relative_nucleobase_frame(bb_rot, bb_trans, base_rot, base_trans):
    bb_rot_t = bb_rot.transpose(-1, -2)
    rel_rot = torch.matmul(bb_rot_t, base_rot)
    rel_trans = torch.einsum("...ij,...j->...i", bb_rot_t, base_trans - bb_trans)
    return (rel_rot, rel_trans)
