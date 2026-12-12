"""
KNN-masked dual-node branch/cross NFMP block.

This keeps the dense [B, N, N, C] pair tensors for implementation stability,
but masks attention with stream-specific pair masks:
  - bb_pair_mask for backbone IPA,
  - base_pair_mask for base-frame attention,
  - cross_pair_mask for backbone/base cross communication.
"""

import math

import torch
import torch.nn as nn

from rna_backbone_design.models.dual_frame_ipa import se3_log_pairs
from rna_backbone_design.models.ipa_pytorch import (
    InvariantPointAttention,
    Linear,
    flatten_final_dims,
    permute_final_dims,
)


class InvariantPointAttentionKNN(InvariantPointAttention):
    def forward(
        self,
        s,
        z,
        r,
        mask,
        pair_mask=None,
        _offload_inference=False,
        _z_reference_list=None,
    ):
        if _offload_inference:
            z = _z_reference_list
        else:
            z = [z]

        q = self.linear_q(s)
        kv = self.linear_kv(s)
        q = q.view(q.shape[:-1] + (self.no_heads, -1))
        kv = kv.view(kv.shape[:-1] + (self.no_heads, -1))
        k, v = torch.split(kv, self.c_hidden, dim=-1)

        q_pts = self.linear_q_points(s)
        q_pts = torch.split(q_pts, q_pts.shape[-1] // 3, dim=-1)
        q_pts = torch.stack(q_pts, dim=-1)
        q_pts = r[..., None].apply(q_pts)
        q_pts = q_pts.view(
            q_pts.shape[:-2] + (self.no_heads, self.no_qk_points, 3)
        )

        kv_pts = self.linear_kv_points(s)
        kv_pts = torch.split(kv_pts, kv_pts.shape[-1] // 3, dim=-1)
        kv_pts = torch.stack(kv_pts, dim=-1)
        kv_pts = r[..., None].apply(kv_pts)
        kv_pts = kv_pts.view(kv_pts.shape[:-2] + (self.no_heads, -1, 3))
        k_pts, v_pts = torch.split(
            kv_pts, [self.no_qk_points, self.no_v_points], dim=-2
        )

        b = self.linear_b(z[0])
        if _offload_inference:
            z[0] = z[0].cpu()

        a = torch.matmul(
            permute_final_dims(q, (1, 0, 2)),
            permute_final_dims(k, (1, 2, 0)),
        )
        a *= math.sqrt(1.0 / (3 * self.c_hidden))
        a += math.sqrt(1.0 / 3) * permute_final_dims(b, (2, 0, 1))

        pt_displacement = q_pts.unsqueeze(-4) - k_pts.unsqueeze(-5)
        pt_att = pt_displacement**2
        pt_att = sum(torch.unbind(pt_att, dim=-1))
        head_weights = self.softplus(self.head_weights).view(
            *((1,) * len(pt_att.shape[:-2]) + (-1, 1))
        )
        head_weights = head_weights * math.sqrt(
            1.0 / (3 * (self.no_qk_points * 9.0 / 2))
        )
        pt_att = pt_att * head_weights
        pt_att = torch.sum(pt_att, dim=-1) * (-0.5)

        if pair_mask is None:
            pair_mask = mask.unsqueeze(-1) * mask.unsqueeze(-2)
        else:
            pair_mask = pair_mask * mask.unsqueeze(-1) * mask.unsqueeze(-2)
        square_mask = self.inf * (pair_mask - 1.0)

        pt_att = permute_final_dims(pt_att, (2, 0, 1))
        a = a + pt_att
        a = a + square_mask.unsqueeze(-3)
        a = self.softmax(a)

        o = torch.matmul(a, v.transpose(-2, -3)).transpose(-2, -3)
        o = flatten_final_dims(o, 2)

        o_pt = torch.sum(
            (
                a[..., None, :, :, None]
                * permute_final_dims(v_pts, (1, 3, 0, 2))[..., None, :, :]
            ),
            dim=-2,
        )
        o_pt = permute_final_dims(o_pt, (2, 0, 3, 1))
        o_pt = r[..., None, None].invert_apply(o_pt)
        o_pt_dists = torch.sqrt(torch.sum(o_pt**2, dim=-1) + self.eps)
        o_pt_norm_feats = flatten_final_dims(o_pt_dists, 2)
        o_pt = o_pt.reshape(*o_pt.shape[:-3], -1, 3)

        if _offload_inference:
            z[0] = z[0].to(o_pt.device)

        pair_z = self.down_z(z[0])
        o_pair = torch.matmul(a.transpose(-2, -3), pair_z)
        o_pair = flatten_final_dims(o_pair, 2)

        o_feats = [o, *torch.unbind(o_pt, dim=-1), o_pt_norm_feats, o_pair]
        return self.linear_out(torch.cat(o_feats, dim=-1))


class _CrossBranchAttentionKNN(nn.Module):
    def __init__(
        self,
        c_s: int,
        c_z: int,
        *,
        n_heads: int,
        qk_dim: int,
        v_dim: int,
        msg_hidden: int,
        score_hidden: int,
        inf: float,
    ):
        super().__init__()
        assert qk_dim % n_heads == 0
        assert v_dim % n_heads == 0
        assert msg_hidden % n_heads == 0
        self.n_heads = n_heads
        self.d_qk = qk_dim // n_heads
        self.d_v = v_dim // n_heads
        self.d_geo = msg_hidden // n_heads
        self.inf = inf

        self.linear_q = nn.Linear(c_s, qk_dim, bias=False)
        self.linear_k = nn.Linear(c_s, qk_dim, bias=False)
        self.linear_v = nn.Linear(c_s, v_dim, bias=False)
        self.edge_bias = nn.Sequential(
            nn.Linear(c_z, score_hidden),
            nn.ReLU(),
            nn.Linear(score_hidden, n_heads, bias=False),
        )
        self.edge_msg = nn.Sequential(
            nn.Linear(c_z, msg_hidden),
            nn.ReLU(),
            nn.Linear(msg_hidden, msg_hidden),
            nn.LayerNorm(msg_hidden),
        )
        self.out_proj = nn.Linear(n_heads * (self.d_v + self.d_geo), c_s)

    def forward(self, receiver_state, source_state, z_cross, mask, pair_mask=None):
        b, n, _ = receiver_state.shape
        q = self.linear_q(receiver_state).view(b, n, self.n_heads, self.d_qk)
        k = self.linear_k(source_state).view(b, n, self.n_heads, self.d_qk)
        score = torch.einsum("bihd,bjhd->bijh", q, k) / math.sqrt(self.d_qk)
        score = score + self.edge_bias(z_cross)

        valid_pair = mask.unsqueeze(1) * mask.unsqueeze(2)
        if pair_mask is not None:
            valid_pair = valid_pair * pair_mask
        score = score - self.inf * (1.0 - valid_pair).unsqueeze(-1)
        attn = torch.softmax(score, dim=2)

        v = self.linear_v(source_state).view(b, n, self.n_heads, self.d_v)
        out_node = torch.einsum("bijh,bjhd->bihd", attn, v)
        edge_msg = self.edge_msg(z_cross).view(b, n, n, self.n_heads, self.d_geo)
        out_geo = torch.einsum("bijh,bijhd->bihd", attn, edge_msg)

        out = torch.cat([out_node, out_geo], dim=-1)
        out = out.reshape(b, n, self.n_heads * (self.d_v + self.d_geo))
        return self.out_proj(out)


class NFMPv4BranchCrossDualNodeKNN(nn.Module):
    def __init__(
        self,
        ipa_conf,
        alpha: float = 0.5,
        sigmoid_k: float = 10.0,
        n_heads: int = 4,
        msg_hidden: int = 64,
        v_dim: int = 64,
        qk_dim: int = 64,
        score_hidden: int = 64,
        cross_strength: float = 1.0,
        inf: float = 1e5,
    ):
        super().__init__()
        self.alpha = alpha
        self.sigmoid_k = sigmoid_k
        self.inf = inf
        self.n_heads = n_heads
        self.cross_strength = cross_strength

        c_s = ipa_conf.c_s
        c_z = ipa_conf.c_z
        for name, val in (("msg_hidden", msg_hidden), ("v_dim", v_dim), ("qk_dim", qk_dim)):
            assert val % n_heads == 0, (
                f"{name} ({val}) must be divisible by n_heads ({n_heads})"
            )

        self.d_qk = qk_dim // n_heads
        self.d_v = v_dim // n_heads
        self.d_geo = msg_hidden // n_heads

        self.backbone_ipa = InvariantPointAttentionKNN(ipa_conf)

        self.base_q = nn.Linear(c_s, qk_dim, bias=False)
        self.base_k = nn.Linear(c_s, qk_dim, bias=False)
        self.base_bias = nn.Sequential(
            nn.Linear(6 + c_z, score_hidden),
            nn.ReLU(),
            nn.Linear(score_hidden, n_heads, bias=False),
        )
        self.base_v = nn.Linear(c_s, v_dim, bias=False)
        self.base_msg = nn.Sequential(
            nn.Linear(6 + c_z, msg_hidden),
            nn.ReLU(),
            nn.Linear(msg_hidden, msg_hidden),
            nn.LayerNorm(msg_hidden),
        )
        self.base_head_proj = nn.Linear(n_heads * (self.d_v + self.d_geo), c_s)

        self.base_to_bb = _CrossBranchAttentionKNN(
            c_s,
            c_z,
            n_heads=n_heads,
            qk_dim=qk_dim,
            v_dim=v_dim,
            msg_hidden=msg_hidden,
            score_hidden=score_hidden,
            inf=inf,
        )
        self.bb_to_base = _CrossBranchAttentionKNN(
            c_s,
            c_z,
            n_heads=n_heads,
            qk_dim=qk_dim,
            v_dim=v_dim,
            msg_hidden=msg_hidden,
            score_hidden=score_hidden,
            inf=inf,
        )

        self.bb_out_proj = Linear(c_s, c_s, init="final")
        self.base_out_proj = Linear(c_s, c_s, init="final")

    def _base_branch(self, s_base, z_base, base_rot, base_trans, mask, pair_mask=None):
        b, n, _ = s_base.shape
        rel6d = se3_log_pairs(base_rot, base_trans, base_rot, base_trans)
        rel_feat = torch.cat([rel6d, z_base], dim=-1)

        q = self.base_q(s_base).view(b, n, self.n_heads, self.d_qk)
        k = self.base_k(s_base).view(b, n, self.n_heads, self.d_qk)
        score = torch.einsum("bihd,bjhd->bijh", q, k) / math.sqrt(self.d_qk)
        score = score + self.base_bias(rel_feat)

        valid_pair = mask.unsqueeze(1) * mask.unsqueeze(2)
        if pair_mask is not None:
            valid_pair = valid_pair * pair_mask
        score = score - self.inf * (1.0 - valid_pair).unsqueeze(-1)
        attn = torch.softmax(score, dim=2)

        v = self.base_v(s_base).view(b, n, self.n_heads, self.d_v)
        out_node = torch.einsum("bijh,bjhd->bihd", attn, v)

        geo_msg = self.base_msg(rel_feat).view(b, n, n, self.n_heads, self.d_geo)
        out_geo = torch.einsum("bijh,bijhd->bihd", attn, geo_msg)

        out = torch.cat([out_node, out_geo], dim=-1)
        out = out.reshape(b, n, self.n_heads * (self.d_v + self.d_geo))
        return self.base_head_proj(out)

    def forward(
        self,
        s_bb,
        s_base,
        z_bb,
        z_base,
        z_cross,
        r_bb,
        base_rot,
        base_trans,
        mask,
        t_base,
        bb_pair_mask=None,
        base_pair_mask=None,
        cross_pair_mask=None,
    ):
        bb_msg = self.backbone_ipa(s_bb, z_bb, r_bb, mask, pair_mask=bb_pair_mask)
        base_msg = self._base_branch(
            s_base,
            z_base,
            base_rot,
            base_trans,
            mask,
            pair_mask=base_pair_mask,
        )

        g = t_base.clamp(0.0, 1.0).unsqueeze(-1)
        bb_state = s_bb + bb_msg
        base_state = s_base + g * base_msg

        cross_to_bb = self.base_to_bb(
            bb_state,
            base_state,
            z_cross,
            mask,
            pair_mask=cross_pair_mask,
        )
        cross_to_base = self.bb_to_base(
            base_state,
            bb_state,
            z_cross,
            mask,
            pair_mask=cross_pair_mask,
        )

        bb_update = self.bb_out_proj(bb_msg + self.cross_strength * cross_to_bb)
        base_update = self.base_out_proj(
            g * base_msg + self.cross_strength * g * cross_to_base
        )
        return bb_update, base_update
