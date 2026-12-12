"""
Dual-node branch/cross model with KNN-masked edge communication.

The edge tensors remain dense for compatibility, but each stream uses a
stream-specific KNN mask during message passing:
  - z_bb is masked by backbone-origin KNN,
  - z_base is masked by base-origin KNN,
  - z_cross is masked by a backbone/base cross-distance KNN.
Sequential neighbors are always retained.
"""

import torch

from rna_backbone_design.data import utils as du
from rna_backbone_design.models.dual_frame_ipa import se3_log_pairs
from rna_backbone_design.models.nfmp_v4_branch_cross_dual_node_knn import (
    NFMPv4BranchCrossDualNodeKNN,
)
from rna_backbone_design.models.nucleobase_flow_model_rel_v2 import (
    _compose_bb_rel,
    _decompose_to_rel,
)
from rna_backbone_design.models.nucleobase_flow_model_rel_v2_allpair_branch_cross_dual_node import (
    NucleobaseFlowModelRelV2AllPairBranchCrossDualNode,
)


class NucleobaseFlowModelRelV2AllPairBranchCrossDualNodeKNN(
    NucleobaseFlowModelRelV2AllPairBranchCrossDualNode
):
    def __init__(self, model_conf):
        super().__init__(model_conf)

        knn_cfg = getattr(model_conf, "knn_edges", None)
        self._knn_enabled = True if knn_cfg is None else bool(
            getattr(knn_cfg, "enabled", True)
        )
        self._k_bb = 32 if knn_cfg is None else int(getattr(knn_cfg, "k_bb", 32))
        self._k_base = 32 if knn_cfg is None else int(getattr(knn_cfg, "k_base", 32))
        self._k_cross = 32 if knn_cfg is None else int(getattr(knn_cfg, "k_cross", 32))
        self._seq_window = 4 if knn_cfg is None else int(
            getattr(knn_cfg, "seq_window", 4)
        )
        self._include_self = True if knn_cfg is None else bool(
            getattr(knn_cfg, "include_self", True)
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
            self.trunk[f"nfmp_{b}"] = NFMPv4BranchCrossDualNodeKNN(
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

    @staticmethod
    def _pairwise_dist(receiver_pts, source_pts):
        return torch.linalg.norm(
            receiver_pts[:, :, None, :] - source_pts[:, None, :, :],
            dim=-1,
        )

    def _seq_mask(self, node_mask):
        num_batch, num_res = node_mask.shape
        idx = torch.arange(num_res, device=node_mask.device)
        seq_mask = (torch.abs(idx[:, None] - idx[None, :]) <= self._seq_window)
        seq_mask = seq_mask.unsqueeze(0).expand(num_batch, -1, -1)
        if not self._include_self:
            seq_mask = seq_mask & (idx[:, None] != idx[None, :]).unsqueeze(0)
        return seq_mask

    def _knn_from_dist(self, dist, valid_pair, node_mask, k):
        if not self._knn_enabled:
            return valid_pair.to(dtype=dist.dtype)

        valid_bool = valid_pair.bool()
        masked_dist = dist.masked_fill(~valid_bool, torch.inf)
        if not self._include_self:
            num_res = dist.shape[1]
            diag = torch.eye(num_res, device=dist.device, dtype=torch.bool)[None]
            masked_dist = masked_dist.masked_fill(diag, torch.inf)

        k_eff = min(max(int(k), 0), dist.shape[-1])
        knn_mask = torch.zeros_like(valid_bool)
        if k_eff > 0:
            nn_idx = torch.topk(masked_dist, k=k_eff, dim=-1, largest=False).indices
            knn_mask.scatter_(dim=-1, index=nn_idx, value=True)

        seq_mask = self._seq_mask(node_mask)
        full_mask = (knn_mask | seq_mask) & valid_bool
        return full_mask.to(dtype=dist.dtype)

    def _build_knn_masks(self, node_mask, bb_trans, base_trans):
        valid_pair = node_mask[:, :, None] * node_mask[:, None, :]
        if not self._knn_enabled:
            return valid_pair, valid_pair, valid_pair

        bb_dist = self._pairwise_dist(bb_trans, bb_trans)
        base_dist = self._pairwise_dist(base_trans, base_trans)
        bb_to_base = self._pairwise_dist(bb_trans, base_trans)
        base_to_bb = self._pairwise_dist(base_trans, bb_trans)
        cross_dist = torch.minimum(bb_to_base, base_to_bb)

        bb_mask = self._knn_from_dist(bb_dist, valid_pair, node_mask, self._k_bb)
        base_mask = self._knn_from_dist(
            base_dist,
            valid_pair,
            node_mask,
            self._k_base,
        )
        cross_mask = self._knn_from_dist(
            cross_dist,
            valid_pair,
            node_mask,
            self._k_cross,
        )
        return bb_mask, base_mask, cross_mask

    def forward(self, input_feats: dict) -> dict:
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

        base_rot_sc = input_feats.get("base_rot_sc", None)
        base_trans_sc = input_feats.get("base_trans_sc", None)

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
