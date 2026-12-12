"""
Dual-node branch/cross NFMP block.

Each residue maintains two node states:
  - s_bb for backbone reasoning,
  - s_base for base reasoning.

The block returns separate updates for the two states.  This is closer to a
two-branch communication architecture than the shared-node branchcross variant.
"""

import math

import torch
import torch.nn as nn

from rna_backbone_design.models.dual_frame_ipa import se3_log_pairs
from rna_backbone_design.models.ipa_pytorch import InvariantPointAttention, Linear


class _CrossBranchAttention(nn.Module):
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

    def forward(self, receiver_state, source_state, z_cross, mask):
        b, n, _ = receiver_state.shape
        q = self.linear_q(receiver_state).view(b, n, self.n_heads, self.d_qk)
        k = self.linear_k(source_state).view(b, n, self.n_heads, self.d_qk)
        score = torch.einsum("bihd,bjhd->bijh", q, k) / math.sqrt(self.d_qk)
        score = score + self.edge_bias(z_cross)

        edge_mask = mask.unsqueeze(1) * mask.unsqueeze(2)
        score = score - self.inf * (1.0 - edge_mask).unsqueeze(-1)
        attn = torch.softmax(score, dim=2)

        v = self.linear_v(source_state).view(b, n, self.n_heads, self.d_v)
        out_node = torch.einsum("bijh,bjhd->bihd", attn, v)
        edge_msg = self.edge_msg(z_cross).view(b, n, n, self.n_heads, self.d_geo)
        out_geo = torch.einsum("bijh,bijhd->bihd", attn, edge_msg)

        out = torch.cat([out_node, out_geo], dim=-1)
        out = out.reshape(b, n, self.n_heads * (self.d_v + self.d_geo))
        return self.out_proj(out)


class NFMPv4BranchCrossDualNode(nn.Module):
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

        self.backbone_ipa = InvariantPointAttention(ipa_conf)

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

        self.base_to_bb = _CrossBranchAttention(
            c_s,
            c_z,
            n_heads=n_heads,
            qk_dim=qk_dim,
            v_dim=v_dim,
            msg_hidden=msg_hidden,
            score_hidden=score_hidden,
            inf=inf,
        )
        self.bb_to_base = _CrossBranchAttention(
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

    def _base_branch(self, s_base, z_base, base_rot, base_trans, mask):
        b, n, _ = s_base.shape
        rel6d = se3_log_pairs(base_rot, base_trans, base_rot, base_trans)
        rel_feat = torch.cat([rel6d, z_base], dim=-1)

        q = self.base_q(s_base).view(b, n, self.n_heads, self.d_qk)
        k = self.base_k(s_base).view(b, n, self.n_heads, self.d_qk)
        score = torch.einsum("bihd,bjhd->bijh", q, k) / math.sqrt(self.d_qk)
        score = score + self.base_bias(rel_feat)

        edge_mask = mask.unsqueeze(1) * mask.unsqueeze(2)
        score = score - self.inf * (1.0 - edge_mask).unsqueeze(-1)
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
    ):
        bb_msg = self.backbone_ipa(s_bb, z_bb, r_bb, mask)
        base_msg = self._base_branch(s_base, z_base, base_rot, base_trans, mask)

        g = t_base.clamp(0.0, 1.0).unsqueeze(-1)
        bb_state = s_bb + bb_msg
        base_state = s_base + g * base_msg

        cross_to_bb = self.base_to_bb(bb_state, base_state, z_cross, mask)
        cross_to_base = self.bb_to_base(base_state, bb_state, z_cross, mask)

        bb_update = self.bb_out_proj(bb_msg + self.cross_strength * cross_to_bb)
        base_update = self.base_out_proj(
            g * base_msg + self.cross_strength * g * cross_to_base
        )
        return bb_update, base_update
