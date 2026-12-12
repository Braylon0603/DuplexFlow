"""
DualFrameIPA: Invariant Point Attention operating over two frame types simultaneously.

Key design decisions:
  1. Backbone frames (T_bb) handle global fold geometry — always active.
  2. Base frames (T_base) handle nucleobase orientation — gated by
         g(t_base) = sigmoid(k * (t_base - alpha))
     so base-frame attention is suppressed when base frames are at noise.
  3. SE(3) log map features are injected as additional pair representation
     channels in DualEdgeEmbedder (called before IPA, not inside each head).
  4. Nucleotide-type pair features are also in the pair repr, so the IPA
     implicitly conditions on nt identity through z.
  5. Base frames are updated in the trunk via a separate BaseFrameUpdate,
     gated by g(t_base), in parallel with BackboneUpdate.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from rna_backbone_design.data.rigid_utils import Rigid
from rna_backbone_design.data import so3_utils
from rna_backbone_design.models.ipa_pytorch import (
    InvariantPointAttention,
    BackboneUpdate,
    Linear,
    ipa_point_weights_init_,
    permute_final_dims,
    flatten_final_dims,
)


# ---------------------------------------------------------------------------
# SE(3) log map utilities
# ---------------------------------------------------------------------------

def se3_log_pairs(R_i: torch.Tensor, t_i: torch.Tensor,
                  R_j: torch.Tensor, t_j: torch.Tensor) -> torch.Tensor:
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

    # Expand to [B, N, N, 3, 3]
    R_i_exp = R_i.unsqueeze(2).expand(B, N, N, 3, 3)   # query frames
    R_j_exp = R_j.unsqueeze(1).expand(B, N, N, 3, 3)   # key frames

    # R_rel = R_i^T * R_j
    R_rel = torch.matmul(R_i_exp.transpose(-1, -2), R_j_exp)  # [B,N,N,3,3]

    # SO(3) log map → rotation vector  [B, N, N, 3]
    so3_log = so3_utils.rotmat_to_rotvec(R_rel.reshape(-1, 3, 3)).reshape(B, N, N, 3)
    so3_log = torch.nan_to_num(so3_log, nan=0.0, posinf=0.0, neginf=0.0)

    # Frame-relative translation: R_i^T * (t_j - t_i)  [B, N, N, 3]
    t_i_exp = t_i.unsqueeze(2).expand(B, N, N, 3)
    t_j_exp = t_j.unsqueeze(1).expand(B, N, N, 3)
    dt = t_j_exp - t_i_exp                              # [B, N, N, 3]
    t_rel = torch.einsum('...ij,...j->...i',
                         R_i_exp.transpose(-1, -2), dt) # [B, N, N, 3]
    t_rel = torch.nan_to_num(t_rel, nan=0.0, posinf=0.0, neginf=0.0)

    return torch.cat([so3_log, t_rel], dim=-1)           # [B, N, N, 6]


# ---------------------------------------------------------------------------
# Dual-Frame IPA
# ---------------------------------------------------------------------------

class DualFrameIPA(nn.Module):
    """
    Extends InvariantPointAttention with a second set of query/key/value
    points transformed by base frames instead of backbone frames.

    Attention score for pair (i, j):
        a_ij = scalar_att(i,j)
             + pair_bias(z_ij)              # from pair repr (includes SE3 log map)
             + pt_att_bb(i,j)               # backbone-frame point distances
             + g(t_base) * pt_att_base(i,j) # base-frame point distances (gated)

    The gating g(t_base) ensures that base-frame geometry only influences
    attention once base frames have emerged from noise (consistent with the
    hierarchical two-timescale flow).
    """

    def __init__(self, ipa_conf, alpha: float = 0.5, sigmoid_k: float = 10.0,
                 inf: float = 1e5, eps: float = 1e-8):
        super().__init__()
        self._ipa_conf = ipa_conf
        self.alpha     = alpha
        self.sigmoid_k = sigmoid_k
        self.inf = inf
        self.eps = eps

        c_s           = ipa_conf.c_s
        c_z           = ipa_conf.c_z
        c_hidden      = ipa_conf.c_hidden
        no_heads      = ipa_conf.no_heads
        no_qk_points  = ipa_conf.no_qk_points
        no_v_points   = ipa_conf.no_v_points

        self.c_hidden     = c_hidden
        self.no_heads     = no_heads
        self.no_qk_points = no_qk_points
        self.no_v_points  = no_v_points

        hc   = c_hidden * no_heads
        hpq  = no_heads * no_qk_points * 3
        hpkv = no_heads * (no_qk_points + no_v_points) * 3

        # ── Scalar q/k/v (shared for both frames) ──────────────────────────
        self.linear_q  = Linear(c_s, hc)
        self.linear_kv = Linear(c_s, 2 * hc)

        # ── Backbone frame points ───────────────────────────────────────────
        self.linear_q_bb_pts  = Linear(c_s, hpq)
        self.linear_kv_bb_pts = Linear(c_s, hpkv)
        self.head_weights_bb  = nn.Parameter(torch.zeros(no_heads))
        ipa_point_weights_init_(self.head_weights_bb)

        # ── Base frame points (gated) ───────────────────────────────────────
        self.linear_q_base_pts  = Linear(c_s, hpq)
        self.linear_kv_base_pts = Linear(c_s, hpkv)
        self.head_weights_base  = nn.Parameter(torch.zeros(no_heads))
        ipa_point_weights_init_(self.head_weights_base)

        # ── Pair representation → attention bias ───────────────────────────
        self.linear_b  = Linear(c_z, no_heads)
        self.down_z    = Linear(c_z, c_z // 4)

        # ── Output projection ───────────────────────────────────────────────
        # Output = down_z(z) + scalar_v + bb_v_pts(norm + coords) + base_v_pts(norm + coords)
        concat_out_dim = c_z // 4 + c_hidden + no_v_points * 4 + no_v_points * 4
        self.linear_out = Linear(no_heads * concat_out_dim, c_s, init="final")

        self.softmax  = nn.Softmax(dim=-1)
        self.softplus = nn.Softplus()

    # ------------------------------------------------------------------ #

    def _apply_frame_to_pts(self, pts_flat: torch.Tensor,
                            rigid: Rigid) -> torch.Tensor:
        """
        Project linear output into 3D points in the local frame, then apply
        the rigid transformation to get global coordinates.
        """
        pts = torch.split(pts_flat, pts_flat.shape[-1] // 3, dim=-1)
        pts = torch.stack(pts, dim=-1)               # [..., n_pts, 3]
        return rigid[..., None].apply(pts)

    def forward(
        self,
        s:      torch.Tensor,      # [B, N, c_s]
        z:      torch.Tensor,      # [B, N, N, c_z]
        r_bb:   Rigid,             # [B, N] backbone frames
        r_base: Rigid,             # [B, N] base frames
        mask:   torch.Tensor,      # [B, N]
        t_base: torch.Tensor,      # [B, 1] base frame time (warped)
    ) -> torch.Tensor:
        """Returns updated node embeddings [B, N, c_s]."""

        # Time-adaptive gate for base frame attention
        g = torch.sigmoid(self.sigmoid_k * (t_base - self.alpha))  # [B, 1]

        # ── Scalar q / k / v ──────────────────────────────────────────────
        q  = self.linear_q(s).view(*s.shape[:-1], self.no_heads, self.c_hidden)
        kv = self.linear_kv(s).view(*s.shape[:-1], self.no_heads, 2 * self.c_hidden)
        k, v = torch.split(kv, self.c_hidden, dim=-1)

        # ── Backbone frame points ──────────────────────────────────────────
        q_bb_pts_flat  = self.linear_q_bb_pts(s)
        kv_bb_pts_flat = self.linear_kv_bb_pts(s)

        q_bb_pts  = self._apply_frame_to_pts(q_bb_pts_flat, r_bb)
        kv_bb_pts = self._apply_frame_to_pts(kv_bb_pts_flat, r_bb)
        q_bb_pts  = q_bb_pts.view(*s.shape[:-1],  self.no_heads, self.no_qk_points, 3)
        kv_bb_pts = kv_bb_pts.view(*s.shape[:-1], self.no_heads, self.no_qk_points + self.no_v_points, 3)
        k_bb_pts, v_bb_pts = torch.split(kv_bb_pts, [self.no_qk_points, self.no_v_points], dim=-2)

        # ── Base frame points ──────────────────────────────────────────────
        q_base_pts_flat  = self.linear_q_base_pts(s)
        kv_base_pts_flat = self.linear_kv_base_pts(s)

        q_base_pts  = self._apply_frame_to_pts(q_base_pts_flat, r_base)
        kv_base_pts = self._apply_frame_to_pts(kv_base_pts_flat, r_base)
        q_base_pts  = q_base_pts.view(*s.shape[:-1],  self.no_heads, self.no_qk_points, 3)
        kv_base_pts = kv_base_pts.view(*s.shape[:-1], self.no_heads, self.no_qk_points + self.no_v_points, 3)
        k_base_pts, v_base_pts = torch.split(kv_base_pts, [self.no_qk_points, self.no_v_points], dim=-2)

        # ── Compute attention ──────────────────────────────────────────────
        # Scalar attention
        a = torch.matmul(
            permute_final_dims(q,  (1, 0, 2)),   # [B, H, N, c]
            permute_final_dims(k,  (1, 2, 0)),   # [B, H, c, N]
        )
        a *= math.sqrt(1.0 / (3 * self.c_hidden))

        # Pair representation bias
        b = self.linear_b(z)                     # [B, N, N, H]
        a += math.sqrt(1.0 / 3) * permute_final_dims(b, (2, 0, 1))

        # Backbone point-distance attention
        pt_bb = q_bb_pts.unsqueeze(-4) - k_bb_pts.unsqueeze(-5)  # [B,N,N,H,P,3]
        pt_bb = (pt_bb ** 2).sum(-1)                              # [B,N,N,H,P]
        hw_bb = self.softplus(self.head_weights_bb).view(
            *((1,) * len(pt_bb.shape[:-2])), -1, 1)
        hw_bb = hw_bb * math.sqrt(1.0 / (3 * 2 * self.no_qk_points))
        pt_bb_att = -(hw_bb * pt_bb).sum(-1)                      # [B,N,N,H]
        a += permute_final_dims(pt_bb_att, (2, 0, 1))

        # Base frame point-distance attention (gated)
        pt_base = q_base_pts.unsqueeze(-4) - k_base_pts.unsqueeze(-5)
        pt_base = (pt_base ** 2).sum(-1)
        hw_base = self.softplus(self.head_weights_base).view(
            *((1,) * len(pt_base.shape[:-2])), -1, 1)
        hw_base = hw_base * math.sqrt(1.0 / (3 * 2 * self.no_qk_points))
        pt_base_att = -(hw_base * pt_base).sum(-1)                # [B,N,N,H]
        # Gate: g is [B, 1]; broadcast to [B, H, N, N]
        g_bcast = g.unsqueeze(-1).unsqueeze(-1)                   # [B, 1, 1, 1]
        a += g_bcast * permute_final_dims(pt_base_att, (2, 0, 1))

        # Mask padding
        mask_2d = mask.unsqueeze(1) * mask.unsqueeze(2)           # [B, N, N]
        a -= self.inf * (1 - mask_2d).unsqueeze(1)                # [B, H, N, N] - inf for padding
        a = self.softmax(a)

        # ── Aggregate values ───────────────────────────────────────────────
        # Scalar values
        o = torch.matmul(a, permute_final_dims(v, (1, 0, 2)))     # [B, H, N, c]
        o = permute_final_dims(o, (1, 0, 2))                      # [B, N, H, c]

        # Backbone value points
        o_bb_pts = torch.einsum('...hqk,...khpd->...qhpd', a, v_bb_pts)   # [B,N,H,P,3]
        o_bb_pts_norm = torch.sqrt(self.eps + (o_bb_pts ** 2).sum(-1))    # [B,N,H,P]

        # Base frame value points (gated)
        o_base_pts = torch.einsum('...hqk,...khpd->...qhpd', a, v_base_pts)
        o_base_pts_norm = torch.sqrt(self.eps + (o_base_pts ** 2).sum(-1))

        # Pair repr aggregation
        # a: [B, H, N_q, N_k]  →  a.transpose(-2,-3): [B, N_q, H, N_k]
        # down_z(z): [B, N_q, N_k, c_z//4]
        # matmul contracts N_k → [B, N_q, H, c_z//4]
        pair_z = self.down_z(z)                                   # [B, N, N, c_z//4]
        o_pair = torch.matmul(a.transpose(-2, -3), pair_z)        # [B, N, H, c_z//4]

        # Concatenate and project
        o_feat = [
            flatten_final_dims(o,             2),                          # [B, N, H*c]
            flatten_final_dims(o_pair,         2),                         # [B, N, H*c_z//4]
            flatten_final_dims(o_bb_pts_norm,  2),                         # [B, N, H*P]
            flatten_final_dims(o_bb_pts,       3),                         # [B, N, H*P*3]
            flatten_final_dims(o_base_pts_norm, 2),
            flatten_final_dims(o_base_pts,      3),
        ]
        o_feat = torch.cat(o_feat, dim=-1)
        return self.linear_out(o_feat)                             # [B, N, c_s]


# ---------------------------------------------------------------------------
# BaseFrameUpdate  (identical to BackboneUpdate, kept separate for clarity)
# ---------------------------------------------------------------------------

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
