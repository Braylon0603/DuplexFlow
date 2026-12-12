"""
All-pair residue edge embedder for rel_base_nupa_v2 variants.

The output is still a single residue-residue edge tensor z_ij shared by IPA and
NuPA/NFMP.  Each z_ij now receives geometry from all anchor relationships:

  - backbone_i  <-> backbone_j
  - base_i      <-> base_j
  - backbone_i  <-> base_j
  - base_i      <-> backbone_j
"""

import torch
from torch import nn

from rna_backbone_design.models import utils


class EdgeEmbedderAllPair(nn.Module):

    def __init__(self, module_cfg):
        super().__init__()
        self._cfg = module_cfg

        self.c_s = self._cfg.c_s
        self.c_p = self._cfg.c_p
        self.feat_dim = self._cfg.feat_dim
        self.num_bins = self._cfg.num_bins

        self.linear_s_p = nn.Linear(self.c_s, self.feat_dim)
        self.linear_relpos = nn.Linear(self.feat_dim, self.feat_dim)

        # Geometry bins:
        #   bb-bb, self-conditioned bb-bb, base-base, bb_i-base_j, base_i-bb_j
        # Geometry scalars:
        #   base normal agreement, two base-base direction dots, two cross
        #   direction dots.  The directed cross terms keep z_ij asymmetric.
        geom_dim = self.num_bins * 5 + 5
        total_edge_feats = self.feat_dim * 3 + geom_dim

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
        pos_emb = utils.get_index_embedding(rel_pos, self.feat_dim, max_len=2056)
        return self.linear_relpos(pos_emb)

    def _cross_concat(self, feats_1d, num_batch, num_res):
        return torch.cat([
            torch.tile(feats_1d[:, :, None, :], (1, 1, num_res, 1)),
            torch.tile(feats_1d[:, None, :, :], (1, num_res, 1, 1)),
        ], dim=-1).float().reshape([num_batch, num_res, num_res, -1])

    def _distogram(self, pts_a, pts_b=None):
        if pts_b is None:
            return utils.calc_distogram(
                pts_a, min_bin=1e-3, max_bin=20.0, num_bins=self.num_bins
            )

        dists = torch.linalg.norm(pts_a[:, :, None, :] - pts_b[:, None, :, :], dim=-1)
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
    def _unit_vec(src, dst):
        vec = dst[:, None, :, :] - src[:, :, None, :]
        dist = torch.linalg.norm(vec, dim=-1, keepdim=True).clamp(min=1e-8)
        return vec / dist

    def _allpair_geometry_feats(self, bb_trans, base_trans, base_normals):
        bb_bb_feats = self._distogram(bb_trans)
        base_base_feats = self._distogram(base_trans)
        bb_i_base_j_feats = self._distogram(bb_trans, base_trans)
        base_i_bb_j_feats = self._distogram(base_trans, bb_trans)

        base_to_base_unit = self._unit_vec(base_trans, base_trans)
        bb_to_base_unit = self._unit_vec(bb_trans, base_trans)
        base_to_bb_unit = self._unit_vec(base_trans, bb_trans)

        normal_agreement = torch.sum(
            base_normals[:, :, None, :] * base_normals[:, None, :, :],
            dim=-1,
            keepdim=True,
        )
        base_src_to_tgt = torch.sum(
            base_normals[:, :, None, :] * base_to_base_unit,
            dim=-1,
            keepdim=True,
        )
        base_tgt_to_src = torch.sum(
            base_normals[:, None, :, :] * (-base_to_base_unit),
            dim=-1,
            keepdim=True,
        )
        bb_to_base_normal = torch.sum(
            base_normals[:, None, :, :] * bb_to_base_unit,
            dim=-1,
            keepdim=True,
        )
        base_to_bb_normal = torch.sum(
            base_normals[:, :, None, :] * base_to_bb_unit,
            dim=-1,
            keepdim=True,
        )

        return torch.cat(
            [
                bb_bb_feats,
                base_base_feats,
                bb_i_base_j_feats,
                base_i_bb_j_feats,
                normal_agreement,
                base_src_to_tgt,
                base_tgt_to_src,
                bb_to_base_normal,
                base_to_bb_normal,
            ],
            dim=-1,
        )

    def forward(self, s, t, sc_t, p_mask, base_trans=None, base_normals=None):
        num_batch, num_res, _ = s.shape
        p_i = self.linear_s_p(s)
        cross_node_feats = self._cross_concat(p_i, num_batch, num_res)

        pos = torch.arange(num_res, device=s.device).unsqueeze(0).repeat(num_batch, 1)
        relpos_feats = self.embed_relpos(pos)
        bb_feats = self._distogram(t)
        sc_feats = self._distogram(sc_t)

        if base_trans is not None and base_normals is not None:
            allpair_feats = self._allpair_geometry_feats(t, base_trans, base_normals)
            geom_feats = torch.cat(
                [bb_feats, sc_feats, allpair_feats[..., self.num_bins:]],
                dim=-1,
            )
        else:
            missing_base_feats = torch.zeros(
                num_batch,
                num_res,
                num_res,
                self.num_bins * 3 + 5,
                device=s.device,
                dtype=s.dtype,
            )
            geom_feats = torch.cat([bb_feats, sc_feats, missing_base_feats], dim=-1)

        all_edge_feats = torch.cat(
            [cross_node_feats, relpos_feats, geom_feats],
            dim=-1,
        )
        edge_feats = self.edge_embedder(all_edge_feats)
        edge_feats *= p_mask.unsqueeze(-1)
        return edge_feats
