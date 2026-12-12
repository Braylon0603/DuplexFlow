"""
KNN-masked dual-node branch/cross model with predicted projection feedback.

This combines:
  - stream-specific KNN masks for z_bb, z_base, and z_cross,
  - the two-pass predicted projection-residual feedback mechanism.
The same KNN masks are used for the provisional and final passes.
"""

from __future__ import annotations

import torch

from rna_backbone_design.data import utils as du
from rna_backbone_design.models.dual_frame_ipa import se3_log_pairs
from rna_backbone_design.models.edge_embedder_allpair_branch_cross_dual_node_predicted_feedback import (
    EdgeEmbedderAllPairBranchCrossDualNodePredictedFeedback,
)
from rna_backbone_design.models.nucleobase_flow_model_rel_v2 import (
    _compose_bb_rel,
    _decompose_to_rel,
)
from rna_backbone_design.models.nucleobase_flow_model_rel_v2_allpair_branch_cross_dual_node_knn import (
    NucleobaseFlowModelRelV2AllPairBranchCrossDualNodeKNN,
)


class NucleobaseFlowModelRelV2AllPairBranchCrossDualNodePredictedFeedbackKNN(
    NucleobaseFlowModelRelV2AllPairBranchCrossDualNodeKNN
):
    def __init__(self, model_conf):
        super().__init__(model_conf)
        self.edge_embedder = EdgeEmbedderAllPairBranchCrossDualNodePredictedFeedback(
            model_conf.edge_features
        )

        fb_cfg = getattr(model_conf, "predicted_feedback", None)
        self._feedback_enabled = True if fb_cfg is None else bool(
            getattr(fb_cfg, "enabled", True)
        )
        self._feedback_strength = 1.0 if fb_cfg is None else float(
            getattr(fb_cfg, "strength", 1.0)
        )
        self._feedback_time_power = 1.0 if fb_cfg is None else float(
            getattr(fb_cfg, "time_power", 1.0)
        )

    def _prepare_inputs(self, input_feats: dict) -> dict:
        node_mask = input_feats["res_mask"]
        t = input_feats["t"]
        t_base = input_feats.get("t_base", self._t_base(t))
        trans_t = input_feats["trans_t"]
        rotmats_t = input_feats["rotmats_t"]
        trans_sc = input_feats.get("trans_sc", torch.zeros_like(trans_t))

        base_mask = (
            input_feats.get("base_frame_mask", node_mask.float()).float()
            * node_mask.float()
        )

        rel_rot_t = input_feats.get("rel_frame_rot_t", None)
        rel_trans_t = input_feats.get("rel_frame_trans_t", None)
        if rel_rot_t is None or rel_trans_t is None:
            base_rot_t = input_feats.get("base_frame_rot_t")
            base_trans_t = input_feats.get("base_frame_trans_t")
            if base_rot_t is None or base_trans_t is None:
                raise KeyError("Expected rel_frame_* or base_frame_* inputs.")
            rel_rot_t, rel_trans_t = _decompose_to_rel(
                rotmats_t,
                trans_t,
                base_rot_t,
                base_trans_t,
            )

        identity = torch.eye(3, device=rotmats_t.device)[None, None]
        rel_rot_t = rel_rot_t * base_mask[..., None, None] + identity * (
            1.0 - base_mask[..., None, None]
        )
        rel_trans_t = rel_trans_t * base_mask[..., None]

        base_rot_abs_t, base_trans_abs_t = _compose_bb_rel(
            rotmats_t,
            trans_t,
            rel_rot_t,
            rel_trans_t,
        )
        base_normals = base_rot_abs_t[..., 2] * base_mask[..., None]

        init_node_embed = self.node_embedder(t, node_mask) * node_mask[..., None]
        node_bb = self.bb_node_init(init_node_embed) * node_mask[..., None]
        node_base = self.base_node_init(init_node_embed) * node_mask[..., None]

        edge_mask = node_mask[:, None] * node_mask[:, :, None]
        bb_pair_mask, base_pair_mask, cross_pair_mask = self._build_knn_masks(
            node_mask,
            trans_t,
            base_trans_abs_t,
        )

        edge_bb, edge_base, edge_cross = self.edge_embedder(
            node_bb,
            node_base,
            trans_t,
            trans_sc,
            edge_mask,
            base_trans=base_trans_abs_t * base_mask[..., None],
            base_normals=base_normals,
        )
        edge_bb = edge_bb * bb_pair_mask[..., None]
        edge_base = edge_base * base_pair_mask[..., None]
        edge_cross = edge_cross * cross_pair_mask[..., None]

        base_rot_sc = input_feats.get("base_rot_sc", None)
        base_trans_sc = input_feats.get("base_trans_sc", None)
        if base_rot_sc is not None and base_trans_sc is not None:
            rel6d_sc = se3_log_pairs(
                base_rot_sc,
                base_trans_sc,
                base_rot_sc,
                base_trans_sc,
            )
            sc_edge_feat = self.base_sc_edge_proj(rel6d_sc)
            edge_base = edge_base + sc_edge_feat * base_pair_mask[..., None] * t_base[
                ...,
                None,
                None,
            ]

        return {
            "node_mask": node_mask,
            "t_base": t_base,
            "trans_t": trans_t,
            "rotmats_t": rotmats_t,
            "rel_rot_t": rel_rot_t,
            "rel_trans_t": rel_trans_t,
            "base_mask": base_mask,
            "identity": identity,
            "init_node_embed": init_node_embed,
            "node_bb": node_bb,
            "node_base": node_base,
            "edge_mask": edge_mask,
            "bb_pair_mask": bb_pair_mask,
            "base_pair_mask": base_pair_mask,
            "cross_pair_mask": cross_pair_mask,
            "edge_bb": edge_bb,
            "edge_base": edge_base,
            "edge_cross": edge_cross,
        }

    def _run_trunk(
        self,
        prep: dict,
        edge_bb: torch.Tensor,
        edge_base: torch.Tensor,
        edge_cross: torch.Tensor,
    ) -> dict:
        node_mask = prep["node_mask"]
        t_base = prep["t_base"]
        trans_t = prep["trans_t"]
        rotmats_t = prep["rotmats_t"]
        rel_rot_t = prep["rel_rot_t"]
        rel_trans_t = prep["rel_trans_t"]
        base_mask = prep["base_mask"]
        identity = prep["identity"]
        init_node_embed = prep["init_node_embed"]
        bb_pair_mask = prep["bb_pair_mask"]
        base_pair_mask = prep["base_pair_mask"]
        cross_pair_mask = prep["cross_pair_mask"]

        node_bb = prep["node_bb"]
        node_base = prep["node_base"]

        curr_bb_rigids = du.create_rigid(rotmats_t, trans_t)
        curr_bb_rigids = self.rigids_ang_to_nm(curr_bb_rigids)
        curr_rel_rigids = du.create_rigid(rel_rot_t, rel_trans_t)
        curr_rel_rigids = self.rigids_ang_to_nm(curr_rel_rigids)

        g = t_base.clamp(0.0, 1.0)

        for b in range(self._ipa_conf.num_blocks):
            cur_bb_rot = curr_bb_rigids.get_rots().get_rot_mats()
            cur_bb_trans = curr_bb_rigids.get_trans()
            cur_rel_rot = curr_rel_rigids.get_rots().get_rot_mats()
            cur_rel_trans = curr_rel_rigids.get_trans()
            cur_base_rot, cur_base_trans = _compose_bb_rel(
                cur_bb_rot,
                cur_bb_trans,
                cur_rel_rot,
                cur_rel_trans,
            )

            bb_msg, base_msg = self.trunk[f"nfmp_{b}"](
                node_bb,
                node_base,
                edge_bb,
                edge_base,
                edge_cross,
                curr_bb_rigids,
                cur_base_rot,
                cur_base_trans,
                node_mask,
                t_base,
                bb_pair_mask=bb_pair_mask,
                base_pair_mask=base_pair_mask,
                cross_pair_mask=cross_pair_mask,
            )

            bb_msg = bb_msg * node_mask[..., None]
            base_msg = base_msg * node_mask[..., None]
            node_bb = self.trunk[f"bb_nfmp_ln_{b}"](node_bb + bb_msg)
            node_base = self.trunk[f"base_nfmp_ln_{b}"](node_base + base_msg)

            bb_seq = self.trunk[f"bb_seq_tfmr_{b}"](
                node_bb,
                src_key_padding_mask=(1 - node_mask).bool(),
            )
            base_seq = self.trunk[f"base_seq_tfmr_{b}"](
                node_base,
                src_key_padding_mask=(1 - node_mask).bool(),
            )
            node_bb = node_bb + self.trunk[f"bb_post_tfmr_{b}"](bb_seq)
            node_base = node_base + self.trunk[f"base_post_tfmr_{b}"](base_seq)
            node_bb = self.trunk[f"bb_node_transition_{b}"](node_bb)
            node_base = self.trunk[f"base_node_transition_{b}"](node_base)
            node_bb = node_bb * node_mask[..., None]
            node_base = node_base * node_mask[..., None]

            bb_upd = self.trunk[f"bb_update_{b}"](node_bb * node_mask[..., None])
            curr_bb_rigids = curr_bb_rigids.compose_q_update_vec(
                bb_upd,
                node_mask[..., None],
            )

            rel_upd = self.trunk[f"rel_update_{b}"](node_base * node_mask[..., None])
            rel_upd = rel_upd * g.unsqueeze(-1) * base_mask.unsqueeze(-1)
            curr_rel_rigids = curr_rel_rigids.compose_q_update_vec(
                rel_upd,
                node_mask[..., None],
            )

            if b < self._ipa_conf.num_blocks - 1:
                edge_bb = self.trunk[f"edge_transition_bb_{b}"](node_bb, edge_bb)
                edge_base = self.trunk[f"edge_transition_base_{b}"](
                    node_base,
                    edge_base,
                )
                edge_cross = self._cross_edge_transition(
                    b,
                    node_bb,
                    node_base,
                    edge_cross,
                )
                edge_bb = edge_bb * bb_pair_mask[..., None]
                edge_base = edge_base * base_pair_mask[..., None]
                edge_cross = edge_cross * cross_pair_mask[..., None]

        curr_bb_rigids = self.rigids_nm_to_ang(curr_bb_rigids)
        curr_rel_rigids = self.rigids_nm_to_ang(curr_rel_rigids)

        pred_trans = curr_bb_rigids.get_trans()
        pred_rotmats = curr_bb_rigids.get_rots().get_rot_mats()
        pred_rel_rot = curr_rel_rigids.get_rots().get_rot_mats()
        pred_rel_trans = curr_rel_rigids.get_trans()
        pred_rel_rot = pred_rel_rot * base_mask[..., None, None] + identity * (
            1.0 - base_mask[..., None, None]
        )
        pred_rel_trans = pred_rel_trans * base_mask[..., None]

        pred_base_rot, pred_base_trans = _compose_bb_rel(
            pred_rotmats,
            pred_trans,
            pred_rel_rot,
            pred_rel_trans,
        )

        merged_node = self.final_node_merge(torch.cat([node_bb, node_base], dim=-1))
        _, pred_torsions = self.angle_pred_net(node_base, init_node_embed)
        pred_seq_logits = self.seq_head(merged_node)

        return {
            "pred_torsions": pred_torsions,
            "pred_trans": pred_trans,
            "pred_rotmats": pred_rotmats,
            "pred_rel_rot": pred_rel_rot,
            "pred_rel_trans": pred_rel_trans,
            "pred_base_rot": pred_base_rot,
            "pred_base_trans": pred_base_trans,
            "pred_seq_logits": pred_seq_logits,
        }

    def forward(self, input_feats: dict) -> dict:
        prep = self._prepare_inputs(input_feats)
        edge_bb = prep["edge_bb"]
        edge_base = prep["edge_base"]
        edge_cross = prep["edge_cross"]

        if not self._feedback_enabled:
            return self._run_trunk(prep, edge_bb, edge_base, edge_cross)

        with torch.no_grad():
            provisional = self._run_trunk(prep, edge_bb, edge_base, edge_cross)

        t_base = prep["t_base"].clamp(0.0, 1.0)
        feedback_scale = self._feedback_strength * torch.pow(
            t_base,
            self._feedback_time_power,
        )
        edge_bb, edge_base, edge_cross = self.edge_embedder.add_predicted_feedback(
            edge_bb,
            edge_base,
            edge_cross,
            pred_trans=provisional["pred_trans"].detach(),
            pred_rotmats=provisional["pred_rotmats"].detach(),
            p_mask=prep["edge_mask"],
            pred_torsions=provisional["pred_torsions"].detach(),
            feedback_scale=feedback_scale,
        )
        edge_bb = edge_bb * prep["bb_pair_mask"][..., None]
        edge_base = edge_base * prep["base_pair_mask"][..., None]
        edge_cross = edge_cross * prep["cross_pair_mask"][..., None]
        return self._run_trunk(prep, edge_bb, edge_base, edge_cross)
