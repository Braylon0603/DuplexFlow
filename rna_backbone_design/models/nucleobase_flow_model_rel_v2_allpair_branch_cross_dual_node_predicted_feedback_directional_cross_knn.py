"""
Predicted-feedback branch/cross dual-node model with directional cross KNN.

Compared with branchcrossdualnode_predfeedback_knn, this keeps bb/base self
KNN unchanged but makes cross communication receiver-specific:
  - base -> backbone uses nearest bases for each backbone receiver.
  - backbone -> base uses nearest backbones for each base receiver.
"""

from __future__ import annotations

import torch

from rna_backbone_design.data import utils as du
from rna_backbone_design.models.dual_frame_ipa import se3_log_pairs
from rna_backbone_design.models.edge_embedder_allpair_branch_cross_dual_node_predicted_feedback import (
    EdgeEmbedderAllPairBranchCrossDualNodePredictedFeedback,
)
from rna_backbone_design.models.nfmp_v4_branch_cross_dual_node_directional_cross_knn import (
    NFMPv4BranchCrossDualNodeDirectionalCrossKNN,
)
from rna_backbone_design.models.nucleobase_flow_model_rel_v2 import (
    _compose_bb_rel,
    _decompose_to_rel,
)
from rna_backbone_design.models.nucleobase_flow_model_rel_v2_allpair_branch_cross_dual_node_predicted_feedback_knn import (
    NucleobaseFlowModelRelV2AllPairBranchCrossDualNodePredictedFeedbackKNN,
)


class NucleobaseFlowModelRelV2AllPairBranchCrossDualNodePredictedFeedbackDirectionalCrossKNN(
    NucleobaseFlowModelRelV2AllPairBranchCrossDualNodePredictedFeedbackKNN
):
    def __init__(self, model_conf):
        super().__init__(model_conf)
        self.edge_embedder = EdgeEmbedderAllPairBranchCrossDualNodePredictedFeedback(
            model_conf.edge_features
        )

        nfmp_cfg = getattr(model_conf, "nfmp", None)
        msg_hidden = getattr(nfmp_cfg, "msg_hidden", 64) if nfmp_cfg else 64
        score_hidden = getattr(nfmp_cfg, "score_hidden", 64) if nfmp_cfg else 64
        n_heads = getattr(nfmp_cfg, "n_heads", 4) if nfmp_cfg else 4
        qk_dim = getattr(nfmp_cfg, "qk_dim", 64) if nfmp_cfg else 64
        v_dim = getattr(nfmp_cfg, "v_dim", 64) if nfmp_cfg else 64
        cross_strength = (
            float(getattr(nfmp_cfg, "cross_strength", 1.0)) if nfmp_cfg else 1.0
        )

        for b in range(self._ipa_conf.num_blocks):
            self.trunk[f"nfmp_{b}"] = NFMPv4BranchCrossDualNodeDirectionalCrossKNN(
                self._ipa_conf,
                alpha=0.0,
                sigmoid_k=1.0,
                n_heads=n_heads,
                msg_hidden=msg_hidden,
                v_dim=v_dim,
                qk_dim=qk_dim,
                score_hidden=score_hidden,
                cross_strength=cross_strength,
            )

    def _build_knn_masks(self, node_mask, bb_trans, base_trans):
        valid_pair = node_mask[:, :, None] * node_mask[:, None, :]
        if not self._knn_enabled:
            return valid_pair, valid_pair, valid_pair, valid_pair, valid_pair

        bb_dist = self._pairwise_dist(bb_trans, bb_trans)
        base_dist = self._pairwise_dist(base_trans, base_trans)

        # receiver i, source j:
        #   base_to_bb_dist[i,j] = || bb_i - base_j ||
        #   bb_to_base_dist[i,j] = || base_i - bb_j ||
        base_to_bb_dist = self._pairwise_dist(bb_trans, base_trans)
        bb_to_base_dist = self._pairwise_dist(base_trans, bb_trans)

        bb_mask = self._knn_from_dist(bb_dist, valid_pair, node_mask, self._k_bb)
        base_mask = self._knn_from_dist(
            base_dist,
            valid_pair,
            node_mask,
            self._k_base,
        )
        base_to_bb_mask = self._knn_from_dist(
            base_to_bb_dist,
            valid_pair,
            node_mask,
            self._k_cross,
        )
        bb_to_base_mask = self._knn_from_dist(
            bb_to_base_dist,
            valid_pair,
            node_mask,
            self._k_cross,
        )
        cross_union_mask = torch.maximum(base_to_bb_mask, bb_to_base_mask)
        return bb_mask, base_mask, cross_union_mask, base_to_bb_mask, bb_to_base_mask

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
        (
            bb_pair_mask,
            base_pair_mask,
            cross_pair_mask,
            base_to_bb_pair_mask,
            bb_to_base_pair_mask,
        ) = self._build_knn_masks(node_mask, trans_t, base_trans_abs_t)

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
            "base_to_bb_pair_mask": base_to_bb_pair_mask,
            "bb_to_base_pair_mask": bb_to_base_pair_mask,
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
        base_to_bb_pair_mask = prep["base_to_bb_pair_mask"]
        bb_to_base_pair_mask = prep["bb_to_base_pair_mask"]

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
                base_to_bb_pair_mask=base_to_bb_pair_mask,
                bb_to_base_pair_mask=bb_to_base_pair_mask,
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
