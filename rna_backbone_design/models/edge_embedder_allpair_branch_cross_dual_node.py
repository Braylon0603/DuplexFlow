"""
Branch/cross edge embeddings built from separate backbone and base node states.

The residue index set is shared, but each residue carries two latent nodes:
  - s_bb[i]   for backbone-frame reasoning,
  - s_base[i] for base-frame reasoning.

The three edge streams are therefore constructed with different endpoint
node features as well as different geometry:
  - z_bb:    bb node i    <- bb node j
  - z_base:  base node i  <- base node j
  - z_cross: bb/base mixed endpoint context for branch communication
"""

import torch
from torch import nn

from rna_backbone_design.models import utils


class EdgeEmbedderAllPairBranchCrossDualNode(nn.Module):
    def __init__(self, module_cfg):
        super().__init__()
        self._cfg = module_cfg

        self.c_s = self._cfg.c_s
        self.c_p = self._cfg.c_p
        self.feat_dim = self._cfg.feat_dim
        self.num_bins = self._cfg.num_bins

        self.linear_bb_s_p = nn.Linear(self.c_s, self.feat_dim)
        self.linear_base_s_p = nn.Linear(self.c_s, self.feat_dim)
        self.linear_relpos = nn.Linear(self.feat_dim, self.feat_dim)

        common_dim = self.feat_dim * 3
        bb_geom_dim = self.num_bins * 3 + 1
        base_geom_dim = self.num_bins * 2 + 4
        cross_geom_dim = self.num_bins * 2 + 2

        self.bb_edge_embedder = self._edge_mlp(common_dim + bb_geom_dim)
        self.base_edge_embedder = self._edge_mlp(common_dim + base_geom_dim)
        # Cross edge uses [receiver bb node, source base node, relpos] plus
        # backbone/base coupling geometry. The reverse direction naturally uses
        # the corresponding directed tensor entry.
        self.cross_edge_embedder = self._edge_mlp(common_dim + cross_geom_dim)

    def _edge_mlp(self, in_dim):
        return nn.Sequential(
            nn.Linear(in_dim, self.c_p),
            nn.ReLU(),
            nn.Linear(self.c_p, self.c_p),
            nn.ReLU(),
            nn.Linear(self.c_p, self.c_p),
            nn.LayerNorm(self.c_p),
        )

    def embed_relpos(self, pos):
        rel_pos = pos[:, :, None] - pos[:, None, :]
        pos_emb = utils.get_index_embedding(rel_pos, self.feat_dim, max_len=2056)
        return self.linear_relpos(pos_emb)

    @staticmethod
    def _pair_concat(receiver_feats, source_feats, num_batch, num_res):
        return torch.cat(
            [
                torch.tile(receiver_feats[:, :, None, :], (1, 1, num_res, 1)),
                torch.tile(source_feats[:, None, :, :], (1, num_res, 1, 1)),
            ],
            dim=-1,
        ).float().reshape([num_batch, num_res, num_res, -1])

    def _distogram(self, receiver_pts, source_pts=None):
        if source_pts is None:
            return utils.calc_distogram(
                receiver_pts,
                min_bin=1e-3,
                max_bin=20.0,
                num_bins=self.num_bins,
            )
        dists = torch.linalg.norm(
            receiver_pts[:, :, None, :] - source_pts[:, None, :, :],
            dim=-1,
        )
        boundaries = torch.linspace(
            1e-3,
            20.0,
            self.num_bins - 1,
            dtype=dists.dtype,
            device=dists.device,
        )
        return torch.nn.functional.one_hot(
            torch.bucketize(dists, boundaries),
            num_classes=self.num_bins,
        ).type(dists.dtype)

    @staticmethod
    def _unit_vec(receiver_pts, source_pts):
        vec = source_pts[:, None, :, :] - receiver_pts[:, :, None, :]
        dist = torch.linalg.norm(vec, dim=-1, keepdim=True).clamp(min=1e-8)
        return vec / dist

    def _bb_geometry(self, bb_trans, trans_sc, base_trans, base_normals):
        bb_bb = self._distogram(bb_trans, bb_trans)
        bb_bb_sc = self._distogram(trans_sc, trans_sc)
        bb_base = self._distogram(bb_trans, base_trans)
        bb_to_base = self._unit_vec(bb_trans, base_trans)
        source_base_normal_to_receiver_bb = torch.sum(
            base_normals[:, None, :, :] * (-bb_to_base),
            dim=-1,
            keepdim=True,
        )
        return torch.cat([bb_bb, bb_bb_sc, bb_base, source_base_normal_to_receiver_bb], dim=-1)

    def _base_geometry(self, bb_trans, base_trans, base_normals):
        base_base = self._distogram(base_trans, base_trans)
        base_bb = self._distogram(base_trans, bb_trans)
        base_to_base = self._unit_vec(base_trans, base_trans)
        base_to_bb = self._unit_vec(base_trans, bb_trans)

        normal_agreement = torch.sum(
            base_normals[:, :, None, :] * base_normals[:, None, :, :],
            dim=-1,
            keepdim=True,
        )
        receiver_normal_to_source_base = torch.sum(
            base_normals[:, :, None, :] * base_to_base,
            dim=-1,
            keepdim=True,
        )
        source_normal_to_receiver_base = torch.sum(
            base_normals[:, None, :, :] * (-base_to_base),
            dim=-1,
            keepdim=True,
        )
        receiver_normal_to_source_bb = torch.sum(
            base_normals[:, :, None, :] * base_to_bb,
            dim=-1,
            keepdim=True,
        )
        return torch.cat(
            [
                base_base,
                base_bb,
                normal_agreement,
                receiver_normal_to_source_base,
                source_normal_to_receiver_base,
                receiver_normal_to_source_bb,
            ],
            dim=-1,
        )

    def _cross_geometry(self, bb_trans, base_trans, base_normals):
        bb_to_base_dist = self._distogram(bb_trans, base_trans)
        base_to_bb_dist = self._distogram(base_trans, bb_trans)
        bb_to_base = self._unit_vec(bb_trans, base_trans)
        base_to_bb = self._unit_vec(base_trans, bb_trans)
        source_base_normal_to_receiver_bb = torch.sum(
            base_normals[:, None, :, :] * (-bb_to_base),
            dim=-1,
            keepdim=True,
        )
        receiver_base_normal_to_source_bb = torch.sum(
            base_normals[:, :, None, :] * base_to_bb,
            dim=-1,
            keepdim=True,
        )
        return torch.cat(
            [
                bb_to_base_dist,
                base_to_bb_dist,
                source_base_normal_to_receiver_bb,
                receiver_base_normal_to_source_bb,
            ],
            dim=-1,
        )

    def forward(
        self,
        s_bb,
        s_base,
        t,
        sc_t,
        p_mask,
        base_trans=None,
        base_normals=None,
    ):
        num_batch, num_res, _ = s_bb.shape

        p_bb = self.linear_bb_s_p(s_bb)
        p_base = self.linear_base_s_p(s_base)

        pos = torch.arange(num_res, device=s_bb.device).unsqueeze(0).repeat(num_batch, 1)
        relpos_feats = self.embed_relpos(pos)

        bb_common = torch.cat(
            [self._pair_concat(p_bb, p_bb, num_batch, num_res), relpos_feats],
            dim=-1,
        )
        base_common = torch.cat(
            [self._pair_concat(p_base, p_base, num_batch, num_res), relpos_feats],
            dim=-1,
        )
        cross_common = torch.cat(
            [self._pair_concat(p_bb, p_base, num_batch, num_res), relpos_feats],
            dim=-1,
        )

        if base_trans is None or base_normals is None:
            bb_geom = torch.zeros(
                num_batch, num_res, num_res, self.num_bins * 3 + 1,
                device=s_bb.device, dtype=s_bb.dtype,
            )
            base_geom = torch.zeros(
                num_batch, num_res, num_res, self.num_bins * 2 + 4,
                device=s_bb.device, dtype=s_bb.dtype,
            )
            cross_geom = torch.zeros(
                num_batch, num_res, num_res, self.num_bins * 2 + 2,
                device=s_bb.device, dtype=s_bb.dtype,
            )
        else:
            bb_geom = self._bb_geometry(t, sc_t, base_trans, base_normals)
            base_geom = self._base_geometry(t, base_trans, base_normals)
            cross_geom = self._cross_geometry(t, base_trans, base_normals)

        z_bb = self.bb_edge_embedder(torch.cat([bb_common, bb_geom], dim=-1))
        z_base = self.base_edge_embedder(torch.cat([base_common, base_geom], dim=-1))
        z_cross = self.cross_edge_embedder(torch.cat([cross_common, cross_geom], dim=-1))

        mask = p_mask.unsqueeze(-1)
        return z_bb * mask, z_base * mask, z_cross * mask
