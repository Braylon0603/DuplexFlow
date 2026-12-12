"""
NFMPv4 — Branch 2 with bilinear Q·K score + two-stream value.

Changes vs NFMPv2:
  Score:
    v2 : score_ij^h = f_i(s_i) + f_j(s_j) + f_rel^h(se3_ij ∥ z_ij)   [additive only]
    v4 : score_ij^h = Q_i^h · K_j^h / √d_qk + bias^h(se3_ij ∥ z_ij)  [bilinear + geo bias]

    The Q·K inner product learns multiplicative compatibility between s_i and s_j
    features (e.g. "residue type X attends strongly to residue type Y").
    The geometric bias preserves the compact, complete SE(3) log-map signal.

  Value (two-stream):
    v2 : msg_ij^h  = g_geo(se3_ij ∥ z_ij)^h          [pairwise geo only — no s_j]
    v4 : out_i^h   = Σ_j attn^h_ij · v_j^h            [node stream: O(N·d) memory]
                   + Σ_j attn^h_ij · geo_ij^h          [geo stream:  O(N²·d) memory]

    The node stream V_j carries j's current semantic state into every message.
    The geo stream preserves the pairwise base-frame geometry (se3_ij).
    se3_ij is kept — it is a surjective, compact encoding of relative base-frame
    pose and is superior to learned 3-D point approximations for RNA geometry.

Dimensions (defaults):
    n_heads   = 4
    d_qk      = qk_dim  // n_heads = 16  (Q/K projection per head)
    d_v       = v_dim   // n_heads = 16  (node value per head)
    d_geo     = msg_hidden // n_heads    = 16  (geo value per head)
    head_proj : n_heads * (d_v + d_geo) = 128 → c_s
"""

import math

import torch
import torch.nn as nn

from rna_backbone_design.models.ipa_pytorch import InvariantPointAttention, Linear
from rna_backbone_design.models.dual_frame_ipa import se3_log_pairs


class NFMPv4(nn.Module):

    def __init__(
        self,
        ipa_conf,
        alpha:        float = 0.5,
        sigmoid_k:    float = 10.0,
        n_heads:      int   = 4,
        msg_hidden:   int   = 64,   # geometric message dim  (all heads, d_geo = msg_hidden // n_heads)
        v_dim:        int   = 64,   # node value dim         (all heads, d_v   = v_dim    // n_heads)
        qk_dim:       int   = 64,   # Q/K projection dim     (all heads, d_qk  = qk_dim   // n_heads)
        score_hidden: int   = 64,   # hidden dim in geometric bias MLP
        inf:          float = 1e5,
    ):
        super().__init__()
        self.alpha     = alpha
        self.sigmoid_k = sigmoid_k
        self.inf       = inf
        self.n_heads   = n_heads

        c_s = ipa_conf.c_s
        c_z = ipa_conf.c_z

        for name, val in [('msg_hidden', msg_hidden), ('v_dim', v_dim), ('qk_dim', qk_dim)]:
            assert val % n_heads == 0, \
                f"{name} ({val}) must be divisible by n_heads ({n_heads})"

        self.d_qk  = qk_dim    // n_heads   # Q / K dim per head
        self.d_v   = v_dim     // n_heads   # node value dim per head
        self.d_geo = msg_hidden // n_heads   # geometric value dim per head

        # ── Branch 1: backbone IPA (unchanged) ────────────────────────────
        self.backbone_ipa = InvariantPointAttention(ipa_conf)

        # ── Branch 2: score ───────────────────────────────────────────────

        # Bilinear Q·K (new vs v2)
        self.linear_q = nn.Linear(c_s, qk_dim, bias=False)   # s_i → Q  [B, N, H*d_qk]
        self.linear_k = nn.Linear(c_s, qk_dim, bias=False)   # s_j → K  [B, N, H*d_qk]

        # Geometric bias MLP: (se3_ij ∥ z_ij) → 1 scalar per head
        self.geo_bias_mlp = nn.Sequential(
            nn.Linear(6 + c_z, score_hidden),
            nn.ReLU(),
            nn.Linear(score_hidden, n_heads, bias=False),
        )

        # ── Branch 2: two-stream value ────────────────────────────────────

        # Node stream: V_j from s_j  [O(N·d_v) — cheap]
        self.linear_v = nn.Linear(c_s, v_dim, bias=False)

        # Geometric stream: geo_ij from (se3_ij ∥ z_ij)  [O(N²·d_geo)]
        self.geo_msg_mlp = nn.Sequential(
            nn.Linear(6 + c_z, msg_hidden),
            nn.ReLU(),
            nn.Linear(msg_hidden, msg_hidden),
            nn.LayerNorm(msg_hidden),
        )

        # Merge both streams: n_heads * (d_v + d_geo) → c_s
        self.head_proj = nn.Linear(n_heads * (self.d_v + self.d_geo), c_s)

        # Final fusion: branch1 + g * branch2 → c_s
        self.out_proj = Linear(c_s, c_s, init="final")

    # ──────────────────────────────────────────────────────────────────────

    def forward(
        self,
        s:          torch.Tensor,   # [B, N, c_s]
        z:          torch.Tensor,   # [B, N, N, c_z]
        r_bb,                       # Rigid [B, N]  backbone frames
        base_rot:   torch.Tensor,   # [B, N, 3, 3] base frame rotations
        base_trans: torch.Tensor,   # [B, N, 3]    base frame translations
        mask:       torch.Tensor,   # [B, N]
        t_base:     torch.Tensor,   # [B, 1]  warped base-frame time ∈ [0,1]
    ) -> torch.Tensor:

        B, N, _ = s.shape

        # ── Branch 1 ──────────────────────────────────────────────────────
        branch1 = self.backbone_ipa(s, z, r_bb, mask)       # [B, N, c_s]

        # ── Branch 2 ──────────────────────────────────────────────────────

        # Relative SE(3) log-map: [B, N, N, 6]
        rel6d    = se3_log_pairs(base_rot, base_trans, base_rot, base_trans)
        rel_feat = torch.cat([rel6d, z], dim=-1)             # [B, N, N, 6+c_z]

        # ── Score: Q·K bilinear + geometric bias ──────────────────────────

        # Q, K: [B, N, H, d_qk]
        q = self.linear_q(s).view(B, N, self.n_heads, self.d_qk)
        k = self.linear_k(s).view(B, N, self.n_heads, self.d_qk)

        # qk_ij^h = Q_i^h · K_j^h / √d_qk  →  [B, N, N, H]
        qk = torch.einsum('bihd,bjhd->bijh', q, k) / math.sqrt(self.d_qk)

        # geo_bias: [B, N, N, H]
        geo_bias = self.geo_bias_mlp(rel_feat)

        score = qk + geo_bias                                # [B, N, N, H]

        # Mask padding positions, softmax over j
        edge_mask = mask.unsqueeze(1) * mask.unsqueeze(2)               # [B, N, N]
        score = score - self.inf * (1.0 - edge_mask).unsqueeze(-1)      # [B, N, N, H]
        attn  = torch.softmax(score, dim=2)                             # [B, N, N, H]

        # ── Value stream 1: node value from s_j (O(N·d_v)) ────────────────

        # v_node: [B, N, H, d_v]
        v_node = self.linear_v(s).view(B, N, self.n_heads, self.d_v)

        # out_node_i^h = Σ_j attn_ij^h · v_j^h  →  [B, N, H, d_v]
        out_node = torch.einsum('bijh,bjhd->bihd', attn, v_node)

        # ── Value stream 2: geometric value from (se3_ij ∥ z_ij) ──────────

        # geo_msg: [B, N, N, H, d_geo]
        geo_msg = self.geo_msg_mlp(rel_feat)
        geo_msg = geo_msg.view(B, N, N, self.n_heads, self.d_geo)

        # out_geo_i^h = Σ_j attn_ij^h · geo_ij^h  →  [B, N, H, d_geo]
        out_geo = torch.einsum('bijh,bijhd->bihd', attn, geo_msg)

        # ── Merge and project ─────────────────────────────────────────────

        out2 = torch.cat([out_node, out_geo], dim=-1)                   # [B, N, H, d_v+d_geo]
        out2 = out2.reshape(B, N, self.n_heads * (self.d_v + self.d_geo))
        out2 = self.head_proj(out2)                                     # [B, N, c_s]

        # Linear gate: 0 at pure noise, 1 at clean base frames
        g = t_base.clamp(0.0, 1.0).unsqueeze(-1)                       # [B, 1, 1]

        fused = branch1 + g * out2
        return self.out_proj(fused)                                     # [B, N, c_s]
