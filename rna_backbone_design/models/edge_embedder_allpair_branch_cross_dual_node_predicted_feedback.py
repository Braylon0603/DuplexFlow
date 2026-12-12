"""
Dual-node branch/cross edge embedder with predicted projection feedback.

The initial edge construction is exactly the branchcrossdualnode construction:
  - z_bb for backbone-to-backbone branch reasoning,
  - z_base for base-to-base branch reasoning,
  - z_cross for explicit backbone/base communication.

After a provisional model prediction, we decode the predicted backbone into
atom37 coordinates, apply the fixed suite projector, and convert the projection
residual into directed adjacent-pair features.  Separate residual adapters are
used for the three edge streams so each branch can learn a different use of the
same physical correction signal.
"""

from __future__ import annotations

import torch
from torch import nn

from rna_backbone_design.data import all_atom as rna_all_atom
from rna_backbone_design.models.backbone_suite_projector import (
    ATOM_INDEX,
    project_backbone_suite_atom37,
)
from rna_backbone_design.models.edge_embedder_allpair_branch_cross_dual_node import (
    EdgeEmbedderAllPairBranchCrossDualNode,
)


class EdgeEmbedderAllPairBranchCrossDualNodePredictedFeedback(
    EdgeEmbedderAllPairBranchCrossDualNode
):
    """Build dual-node edges, then add predicted projection-residual feedback."""

    _PROJ_FEAT_DIM = 22

    def __init__(self, module_cfg):
        super().__init__(module_cfg)
        proj_cfg = getattr(module_cfg, "projection_guidance", None)
        self._proj_enabled = True if proj_cfg is None else bool(
            getattr(proj_cfg, "enabled", True)
        )
        self._proj_strength = 1.0 if proj_cfg is None else float(
            getattr(proj_cfg, "strength", 1.0)
        )
        self._proj_blend_prev = 0.5 if proj_cfg is None else float(
            getattr(proj_cfg, "blend_prev", 0.5)
        )
        self._proj_o5 = True if proj_cfg is None else bool(
            getattr(proj_cfg, "project_o5", True)
        )
        self._proj_op = True if proj_cfg is None else bool(
            getattr(proj_cfg, "project_op_atoms", True)
        )
        self._use_input_torsions = False if proj_cfg is None else bool(
            getattr(proj_cfg, "use_input_torsions", False)
        )
        self._feat_scale = 1.0 if proj_cfg is None else float(
            getattr(proj_cfg, "feat_scale", 1.0)
        )

        self.proj_res_embedder_bb = self._projection_mlp()
        self.proj_res_embedder_base = self._projection_mlp()
        self.proj_res_embedder_cross = self._projection_mlp()

    def _projection_mlp(self):
        return nn.Sequential(
            nn.Linear(self._PROJ_FEAT_DIM, self.c_p),
            nn.ReLU(),
            nn.Linear(self.c_p, self.c_p),
            nn.LayerNorm(self.c_p),
        )

    @staticmethod
    def _canonical_torsions(
        num_batch: int,
        num_res: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        torsions = torch.zeros(num_batch, num_res, 8, 2, device=device, dtype=dtype)
        # The data tensor is named *_sin_cos, so angle zero is [sin, cos] = [0, 1].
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
        if (self._use_input_torsions or force_input_torsions) and input_torsions is not None:
            torsions = input_torsions.to(device=device, dtype=dtype)
            if torsions.ndim == 4:
                return torsions[:, :, :8, :].reshape(num_batch, num_res, 16)
            if torsions.shape[-1] >= 16:
                return torsions[..., :16].reshape(num_batch, num_res, 16)
        return self._canonical_torsions(
            num_batch,
            num_res,
            device=device,
            dtype=dtype,
        )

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
        pair_feats = trans_t.new_zeros(
            num_batch,
            num_res,
            num_res,
            self._PROJ_FEAT_DIM,
        )
        pair_proj_mask = trans_t.new_zeros(num_batch, num_res, num_res)
        if num_res < 2:
            return pair_feats, pair_proj_mask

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
                trans_t,
                rotmats_t,
                all_na_mask,
                torsions=torsions,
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
                num_batch,
                num_res - 1,
                12,
            )
            local_prev = self._localize(rotmats_t[:, :-1], delta).reshape(
                num_batch,
                num_res - 1,
                12,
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
                raw_atom37[:, 1:, ATOM_INDEX["P"]],
                raw_atom37[:, 1:, ATOM_INDEX["O5'"]],
            )
            p_op1_delta = self._dist(
                proj_atom37[:, 1:, ATOM_INDEX["P"]],
                proj_atom37[:, 1:, ATOM_INDEX["OP1"]],
            ) - self._dist(
                raw_atom37[:, 1:, ATOM_INDEX["P"]],
                raw_atom37[:, 1:, ATOM_INDEX["OP1"]],
            )
            p_op2_delta = self._dist(
                proj_atom37[:, 1:, ATOM_INDEX["P"]],
                proj_atom37[:, 1:, ATOM_INDEX["OP2"]],
            ) - self._dist(
                raw_atom37[:, 1:, ATOM_INDEX["P"]],
                raw_atom37[:, 1:, ATOM_INDEX["OP2"]],
            )
            length_delta = torch.stack(
                [
                    c5_o5_delta,
                    o3_p_delta,
                    p_o5_delta,
                    p_op1_delta,
                    p_op2_delta,
                ],
                dim=-1,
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
        return pair_feats, pair_proj_mask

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
            return edge_bb, edge_base, edge_cross

        proj_pair_feats, proj_pair_mask = self._projection_pair_features(
            pred_trans,
            pred_rotmats,
            p_mask,
            pred_torsions,
            force_input_torsions=True,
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
        return edge_bb * pair_mask, edge_base * pair_mask, edge_cross * pair_mask
