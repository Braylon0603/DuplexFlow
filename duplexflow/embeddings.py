"""Geometry-aware edge embeddings with projection-residual feedback."""

from __future__ import annotations
import torch
from torch import nn
from duplexflow.layers import features as utils
from duplexflow.data import atom_reconstruction as rna_all_atom
from duplexflow.projection import ATOM_INDEX
from duplexflow.projection import project_backbone_suite_atom37


class GeometricEdgeEmbedding(nn.Module):
    _PROJ_FEAT_DIM = 22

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
        self.cross_edge_embedder = self._edge_mlp(common_dim + cross_geom_dim)
        proj_cfg = getattr(module_cfg, "projection_guidance", None)
        self._proj_enabled = (
            True if proj_cfg is None else bool(getattr(proj_cfg, "enabled", True))
        )
        self._proj_strength = (
            1.0 if proj_cfg is None else float(getattr(proj_cfg, "strength", 1.0))
        )
        self._proj_blend_prev = (
            0.5 if proj_cfg is None else float(getattr(proj_cfg, "blend_prev", 0.5))
        )
        self._proj_o5 = (
            True if proj_cfg is None else bool(getattr(proj_cfg, "project_o5", True))
        )
        self._proj_op = (
            True
            if proj_cfg is None
            else bool(getattr(proj_cfg, "project_op_atoms", True))
        )
        self._use_input_torsions = (
            False
            if proj_cfg is None
            else bool(getattr(proj_cfg, "use_input_torsions", False))
        )
        self._feat_scale = (
            1.0 if proj_cfg is None else float(getattr(proj_cfg, "feat_scale", 1.0))
        )
        self.proj_res_embedder_bb = self._projection_mlp()
        self.proj_res_embedder_base = self._projection_mlp()
        self.proj_res_embedder_cross = self._projection_mlp()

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
        return (
            torch.cat(
                [
                    torch.tile(receiver_feats[:, :, None, :], (1, 1, num_res, 1)),
                    torch.tile(source_feats[:, None, :, :], (1, num_res, 1, 1)),
                ],
                dim=-1,
            )
            .float()
            .reshape([num_batch, num_res, num_res, -1])
        )

    def _distogram(self, receiver_pts, source_pts=None):
        if source_pts is None:
            return utils.calc_distogram(
                receiver_pts, min_bin=0.001, max_bin=20.0, num_bins=self.num_bins
            )
        dists = torch.linalg.norm(
            receiver_pts[:, :, None, :] - source_pts[:, None, :, :], dim=-1
        )
        boundaries = torch.linspace(
            0.001, 20.0, self.num_bins - 1, dtype=dists.dtype, device=dists.device
        )
        return torch.nn.functional.one_hot(
            torch.bucketize(dists, boundaries), num_classes=self.num_bins
        ).type(dists.dtype)

    @staticmethod
    def _unit_vec(receiver_pts, source_pts):
        vec = source_pts[:, None, :, :] - receiver_pts[:, :, None, :]
        dist = torch.linalg.norm(vec, dim=-1, keepdim=True).clamp(min=1e-08)
        return vec / dist

    def _bb_geometry(self, bb_trans, trans_sc, base_trans, base_normals):
        bb_bb = self._distogram(bb_trans, bb_trans)
        bb_bb_sc = self._distogram(trans_sc, trans_sc)
        bb_base = self._distogram(bb_trans, base_trans)
        bb_to_base = self._unit_vec(bb_trans, base_trans)
        source_base_normal_to_receiver_bb = torch.sum(
            base_normals[:, None, :, :] * -bb_to_base, dim=-1, keepdim=True
        )
        return torch.cat(
            [bb_bb, bb_bb_sc, bb_base, source_base_normal_to_receiver_bb], dim=-1
        )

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
            base_normals[:, :, None, :] * base_to_base, dim=-1, keepdim=True
        )
        source_normal_to_receiver_base = torch.sum(
            base_normals[:, None, :, :] * -base_to_base, dim=-1, keepdim=True
        )
        receiver_normal_to_source_bb = torch.sum(
            base_normals[:, :, None, :] * base_to_bb, dim=-1, keepdim=True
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
            base_normals[:, None, :, :] * -bb_to_base, dim=-1, keepdim=True
        )
        receiver_base_normal_to_source_bb = torch.sum(
            base_normals[:, :, None, :] * base_to_bb, dim=-1, keepdim=True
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
        self, s_bb, s_base, t, sc_t, p_mask, base_trans=None, base_normals=None
    ):
        num_batch, num_res, _ = s_bb.shape
        p_bb = self.linear_bb_s_p(s_bb)
        p_base = self.linear_base_s_p(s_base)
        pos = (
            torch.arange(num_res, device=s_bb.device).unsqueeze(0).repeat(num_batch, 1)
        )
        relpos_feats = self.embed_relpos(pos)
        bb_common = torch.cat(
            [self._pair_concat(p_bb, p_bb, num_batch, num_res), relpos_feats], dim=-1
        )
        base_common = torch.cat(
            [self._pair_concat(p_base, p_base, num_batch, num_res), relpos_feats],
            dim=-1,
        )
        cross_common = torch.cat(
            [self._pair_concat(p_bb, p_base, num_batch, num_res), relpos_feats], dim=-1
        )
        if base_trans is None or base_normals is None:
            bb_geom = torch.zeros(
                num_batch,
                num_res,
                num_res,
                self.num_bins * 3 + 1,
                device=s_bb.device,
                dtype=s_bb.dtype,
            )
            base_geom = torch.zeros(
                num_batch,
                num_res,
                num_res,
                self.num_bins * 2 + 4,
                device=s_bb.device,
                dtype=s_bb.dtype,
            )
            cross_geom = torch.zeros(
                num_batch,
                num_res,
                num_res,
                self.num_bins * 2 + 2,
                device=s_bb.device,
                dtype=s_bb.dtype,
            )
        else:
            bb_geom = self._bb_geometry(t, sc_t, base_trans, base_normals)
            base_geom = self._base_geometry(t, base_trans, base_normals)
            cross_geom = self._cross_geometry(t, base_trans, base_normals)
        z_bb = self.bb_edge_embedder(torch.cat([bb_common, bb_geom], dim=-1))
        z_base = self.base_edge_embedder(torch.cat([base_common, base_geom], dim=-1))
        z_cross = self.cross_edge_embedder(
            torch.cat([cross_common, cross_geom], dim=-1)
        )
        mask = p_mask.unsqueeze(-1)
        return (z_bb * mask, z_base * mask, z_cross * mask)

    def _projection_mlp(self):
        return nn.Sequential(
            nn.Linear(self._PROJ_FEAT_DIM, self.c_p),
            nn.ReLU(),
            nn.Linear(self.c_p, self.c_p),
            nn.LayerNorm(self.c_p),
        )

    @staticmethod
    def _canonical_torsions(
        num_batch: int, num_res: int, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        torsions = torch.zeros(num_batch, num_res, 8, 2, device=device, dtype=dtype)
        torsions[..., 1] = 1.0
        return torsions.reshape(num_batch, num_res, 16)

    def _select_torsions(
        self,
        input_torsions: torch.Tensor | None,
        num_batch: int,
        num_res: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        force_input_torsions: bool = False,
    ) -> torch.Tensor:
        if (
            self._use_input_torsions or force_input_torsions
        ) and input_torsions is not None:
            torsions = input_torsions.to(device=device, dtype=dtype)
            if torsions.ndim == 4:
                return torsions[:, :, :8, :].reshape(num_batch, num_res, 16)
            if torsions.shape[-1] >= 16:
                return torsions[..., :16].reshape(num_batch, num_res, 16)
        return self._canonical_torsions(num_batch, num_res, device=device, dtype=dtype)

    @staticmethod
    def _localize(rotmats: torch.Tensor, vecs: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bnji,bnkj->bnki", rotmats, vecs)

    @staticmethod
    def _dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.linalg.norm(a - b, dim=-1)

    def _projection_pair_features(
        self,
        trans_t: torch.Tensor,
        rotmats_t: torch.Tensor,
        p_mask: torch.Tensor,
        input_torsions: torch.Tensor | None,
        *,
        force_input_torsions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_batch, num_res, _ = trans_t.shape
        pair_feats = trans_t.new_zeros(num_batch, num_res, num_res, self._PROJ_FEAT_DIM)
        pair_proj_mask = trans_t.new_zeros(num_batch, num_res, num_res)
        if num_res < 2:
            return (pair_feats, pair_proj_mask)
        node_mask = torch.diagonal(p_mask, dim1=1, dim2=2).bool()
        all_na_mask = torch.ones_like(node_mask, dtype=torch.bool)
        torsions = self._select_torsions(
            input_torsions,
            num_batch,
            num_res,
            device=trans_t.device,
            dtype=trans_t.dtype,
            force_input_torsions=force_input_torsions,
        )
        with torch.no_grad():
            raw_atom37 = rna_all_atom.to_atom37_rna(
                trans_t, rotmats_t, all_na_mask, torsions=torsions
            )
            proj_atom37 = project_backbone_suite_atom37(
                raw_atom37,
                strength=self._proj_strength,
                blend_prev=self._proj_blend_prev,
                project_o5=self._proj_o5,
                project_op_atoms=self._proj_op,
            )
            atom_ids = [
                ATOM_INDEX["O5'"],
                ATOM_INDEX["P"],
                ATOM_INDEX["OP1"],
                ATOM_INDEX["OP2"],
            ]
            delta = proj_atom37[:, 1:, atom_ids] - raw_atom37[:, 1:, atom_ids]
            shift_norm = torch.linalg.norm(delta, dim=-1)
            local_next = self._localize(rotmats_t[:, 1:], delta).reshape(
                num_batch, num_res - 1, 12
            )
            local_prev = self._localize(rotmats_t[:, :-1], delta).reshape(
                num_batch, num_res - 1, 12
            )
            c5_o5_delta = self._dist(
                proj_atom37[:, 1:, ATOM_INDEX["C5'"]],
                proj_atom37[:, 1:, ATOM_INDEX["O5'"]],
            ) - self._dist(
                raw_atom37[:, 1:, ATOM_INDEX["C5'"]],
                raw_atom37[:, 1:, ATOM_INDEX["O5'"]],
            )
            o3_p_delta = self._dist(
                proj_atom37[:, :-1, ATOM_INDEX["O3'"]],
                proj_atom37[:, 1:, ATOM_INDEX["P"]],
            ) - self._dist(
                raw_atom37[:, :-1, ATOM_INDEX["O3'"]],
                raw_atom37[:, 1:, ATOM_INDEX["P"]],
            )
            p_o5_delta = self._dist(
                proj_atom37[:, 1:, ATOM_INDEX["P"]],
                proj_atom37[:, 1:, ATOM_INDEX["O5'"]],
            ) - self._dist(
                raw_atom37[:, 1:, ATOM_INDEX["P"]], raw_atom37[:, 1:, ATOM_INDEX["O5'"]]
            )
            p_op1_delta = self._dist(
                proj_atom37[:, 1:, ATOM_INDEX["P"]],
                proj_atom37[:, 1:, ATOM_INDEX["OP1"]],
            ) - self._dist(
                raw_atom37[:, 1:, ATOM_INDEX["P"]], raw_atom37[:, 1:, ATOM_INDEX["OP1"]]
            )
            p_op2_delta = self._dist(
                proj_atom37[:, 1:, ATOM_INDEX["P"]],
                proj_atom37[:, 1:, ATOM_INDEX["OP2"]],
            ) - self._dist(
                raw_atom37[:, 1:, ATOM_INDEX["P"]], raw_atom37[:, 1:, ATOM_INDEX["OP2"]]
            )
            length_delta = torch.stack(
                [c5_o5_delta, o3_p_delta, p_o5_delta, p_op1_delta, p_op2_delta], dim=-1
            )
            scaled_shift = shift_norm * self._feat_scale
            scaled_length = length_delta * self._feat_scale
            forward = torch.cat(
                [
                    local_next * self._feat_scale,
                    scaled_shift,
                    scaled_length,
                    torch.ones_like(length_delta[..., :1]),
                ],
                dim=-1,
            )
            reverse = torch.cat(
                [
                    local_prev * self._feat_scale,
                    scaled_shift,
                    scaled_length,
                    -torch.ones_like(length_delta[..., :1]),
                ],
                dim=-1,
            )
            adjacent_valid = (node_mask[:, :-1] & node_mask[:, 1:]).to(trans_t.dtype)
        idx = torch.arange(num_res - 1, device=trans_t.device)
        pair_feats[:, idx, idx + 1] = forward.to(dtype=trans_t.dtype)
        pair_feats[:, idx + 1, idx] = reverse.to(dtype=trans_t.dtype)
        pair_proj_mask[:, idx, idx + 1] = adjacent_valid
        pair_proj_mask[:, idx + 1, idx] = adjacent_valid
        return (pair_feats, pair_proj_mask)

    def add_predicted_feedback(
        self,
        edge_bb: torch.Tensor,
        edge_base: torch.Tensor,
        edge_cross: torch.Tensor,
        *,
        pred_trans: torch.Tensor,
        pred_rotmats: torch.Tensor,
        p_mask: torch.Tensor,
        pred_torsions: torch.Tensor,
        feedback_scale: torch.Tensor | float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self._proj_enabled:
            return (edge_bb, edge_base, edge_cross)
        proj_pair_feats, proj_pair_mask = self._projection_pair_features(
            pred_trans, pred_rotmats, p_mask, pred_torsions, force_input_torsions=True
        )
        bb_update = self.proj_res_embedder_bb(proj_pair_feats)
        base_update = self.proj_res_embedder_base(proj_pair_feats)
        cross_update = self.proj_res_embedder_cross(proj_pair_feats)
        if not torch.is_tensor(feedback_scale):
            feedback_scale = edge_bb.new_tensor(float(feedback_scale))
        while feedback_scale.ndim < edge_bb.ndim:
            feedback_scale = feedback_scale.unsqueeze(-1)
        update_mask = proj_pair_mask.unsqueeze(-1)
        pair_mask = p_mask.unsqueeze(-1)
        edge_bb = edge_bb + feedback_scale * bb_update * update_mask
        edge_base = edge_base + feedback_scale * base_update * update_mask
        edge_cross = edge_cross + feedback_scale * cross_update * update_mask
        return (edge_bb * pair_mask, edge_base * pair_mask, edge_cross * pair_mask)
