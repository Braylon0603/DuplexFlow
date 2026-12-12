"""
Code adapted from
https://github.com/microsoft/protein-frame-flow/blob/main/models/edge_embedder.py
"""

import torch
from torch import nn
from rna_backbone_design.models import utils

class EdgeEmbedder(nn.Module):

    def __init__(self, module_cfg):
        super(EdgeEmbedder, self).__init__()
        self._cfg = module_cfg

        self.c_s = self._cfg.c_s
        self.c_p = self._cfg.c_p
        self.feat_dim = self._cfg.feat_dim

        self.linear_s_p = nn.Linear(self.c_s, self.feat_dim)
        self.linear_relpos = nn.Linear(self.feat_dim, self.feat_dim)

        # base geometry: num_bins (centroid dist histogram) + 2 scalars
        # (stacking cos: n_i·n_j, pairing dot: n_i·unit(c_j-c_i))
        base_geom_dim = self._cfg.num_bins + 2
        total_edge_feats = self.feat_dim * 3 + self._cfg.num_bins * 2 + base_geom_dim
        self.edge_embedder = nn.Sequential(
            nn.Linear(total_edge_feats, self.c_p),
            nn.ReLU(),
            nn.Linear(self.c_p, self.c_p),
            nn.ReLU(),
            nn.Linear(self.c_p, self.c_p),
            nn.LayerNorm(self.c_p),
        )

    def embed_relpos(self, pos):
        rel_pos = pos[:, :, None] - pos[:, None, :]
        pos_emb = utils.get_index_embedding(rel_pos, self._cfg.feat_dim, max_len=2056)
        return self.linear_relpos(pos_emb)

    def _cross_concat(self, feats_1d, num_batch, num_res):
        return torch.cat([
            torch.tile(feats_1d[:, :, None, :], (1, 1, num_res, 1)),
            torch.tile(feats_1d[:, None, :, :], (1, num_res, 1, 1)),
        ], dim=-1).float().reshape([num_batch, num_res, num_res, -1])

    def _base_geometry_feats(self, base_trans, base_normals):
        """Compute pairwise base geometry features for stacking/pairing.

        Args:
            base_trans:   [B, N, 3]  base centroid positions
            base_normals: [B, N, 3]  base plane normal vectors (unit)
        Returns:
            [B, N, N, num_bins+2]
        """
        # Pairwise centroid distance histogram
        base_dist_feats = utils.calc_distogram(
            base_trans, min_bin=1e-3, max_bin=20.0, num_bins=self._cfg.num_bins)  # [B,N,N,bins]

        # Stacking indicator: n_i · n_j  (parallel normals → stacking)
        stacking_cos = torch.sum(
            base_normals[:, :, None, :] * base_normals[:, None, :, :], dim=-1, keepdim=True
        )  # [B,N,N,1]

        # Pairing indicator: n_i · unit(c_j - c_i)
        centroid_vec = base_trans[:, None, :, :] - base_trans[:, :, None, :]  # [B,N,N,3]
        centroid_dist = torch.linalg.norm(centroid_vec, dim=-1, keepdim=True).clamp(min=1e-8)
        centroid_vec_unit = centroid_vec / centroid_dist
        pairing_dot = torch.sum(
            base_normals[:, :, None, :] * centroid_vec_unit, dim=-1, keepdim=True
        )  # [B,N,N,1]

        return torch.cat([base_dist_feats, stacking_cos, pairing_dot], dim=-1)

    def forward(self, s, t, sc_t, p_mask, base_trans=None, base_normals=None):
        num_batch, num_res, _ = s.shape
        p_i = self.linear_s_p(s)
        cross_node_feats = self._cross_concat(p_i, num_batch, num_res)
        pos = torch.arange(
            num_res, device=s.device).unsqueeze(0).repeat(num_batch, 1)
        relpos_feats = self.embed_relpos(pos)

        dist_feats = utils.calc_distogram(
            t, min_bin=1e-3, max_bin=20.0, num_bins=self._cfg.num_bins)
        sc_feats = utils.calc_distogram(
            sc_t, min_bin=1e-3, max_bin=20.0, num_bins=self._cfg.num_bins)

        # Base geometry features (zeros during inference when GT not available)
        base_geom_dim = self._cfg.num_bins + 2
        if base_trans is not None and base_normals is not None:
            base_feats = self._base_geometry_feats(base_trans, base_normals)
        else:
            base_feats = torch.zeros(
                num_batch, num_res, num_res, base_geom_dim, device=s.device)

        all_edge_feats = torch.concat(
            [cross_node_feats, relpos_feats, dist_feats, sc_feats, base_feats], dim=-1)
        edge_feats = self.edge_embedder(all_edge_feats)
        edge_feats *= p_mask.unsqueeze(-1)
        return edge_feats