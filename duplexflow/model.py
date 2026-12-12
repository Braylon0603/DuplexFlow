"""DuplexFlow dual-stream SE(3)-equivariant RNA denoiser."""

import torch
from torch import nn
from duplexflow.data import tensor_utils as du
from duplexflow.layers.node_embedding import NodeEmbedding
from duplexflow.layers import torsions as torsion_net
from duplexflow.layers.point_attention import Linear
from duplexflow.layers.point_attention import StructureModuleTransition
from duplexflow.layers.point_attention import BackboneUpdate
from duplexflow.layers.point_attention import EdgeTransition
from duplexflow.geometry.frames import BaseFrameUpdate
from duplexflow.geometry.frames import se3_log_pairs
from duplexflow.geometry.frames import compose_nucleobase_frame
from duplexflow.geometry.frames import relative_nucleobase_frame
from duplexflow.embeddings import GeometricEdgeEmbedding
from duplexflow.message_passing import DualStreamMessagePassing


class DuplexFlow(nn.Module):
    def __init__(self, model_conf):
        super().__init__()
        self._model_conf = model_conf
        self._ipa_conf = model_conf.ipa
        self._use_two_timestep = getattr(model_conf, "use_two_timestep", False)
        self._alpha = getattr(model_conf, "alpha", 0.5)
        self.rigids_ang_to_nm = lambda x: x.apply_trans_fn(
            lambda t: t * du.ANG_TO_NM_SCALE
        )
        self.rigids_nm_to_ang = lambda x: x.apply_trans_fn(
            lambda t: t * du.NM_TO_ANG_SCALE
        )
        c_s = self._ipa_conf.c_s
        c_edge = model_conf.edge_embed_size
        self.node_embedder = NodeEmbedding(model_conf.node_features)
        self.edge_embedder = GeometricEdgeEmbedding(model_conf.edge_features)
        self.base_sc_edge_proj = nn.Sequential(
            nn.Linear(6, c_edge),
            nn.ReLU(),
            nn.Linear(c_edge, c_edge),
            nn.LayerNorm(c_edge),
        )
        self.bb_node_init = nn.Sequential(nn.Linear(c_s, c_s), nn.LayerNorm(c_s))
        self.base_node_init = nn.Sequential(nn.Linear(c_s, c_s), nn.LayerNorm(c_s))
        self.final_node_merge = nn.Sequential(
            nn.Linear(2 * c_s, c_s), nn.ReLU(), nn.Linear(c_s, c_s), nn.LayerNorm(c_s)
        )
        nfmp = getattr(model_conf, "message_passing", getattr(model_conf, "nfmp", {}))
        options = {
            name: getattr(nfmp, name, default)
            for name, default in [
                ("n_heads", 4),
                ("msg_hidden", 64),
                ("v_dim", 64),
                ("qk_dim", 64),
                ("score_hidden", 64),
                ("cross_strength", 1.0),
            ]
        }
        self.trunk = nn.ModuleDict()
        for b in range(self._ipa_conf.num_blocks):
            self.trunk[f"nfmp_{b}"] = DualStreamMessagePassing(
                self._ipa_conf, alpha=0.0, sigmoid_k=1.0, **options
            )
            self.trunk[f"bb_update_{b}"] = BackboneUpdate(c_s, use_rot_updates=True)
            self.trunk[f"rel_update_{b}"] = BaseFrameUpdate(c_s)
            for stream in ["bb", "base"]:
                self.trunk[f"{stream}_nfmp_ln_{b}"] = nn.LayerNorm(c_s)
                layer = nn.TransformerEncoderLayer(
                    d_model=c_s,
                    nhead=self._ipa_conf.seq_tfmr_num_heads,
                    dim_feedforward=c_s,
                    batch_first=True,
                    dropout=0.0,
                    norm_first=True,
                )
                self.trunk[f"{stream}_seq_tfmr_{b}"] = nn.TransformerEncoder(
                    layer,
                    self._ipa_conf.seq_tfmr_num_layers,
                    enable_nested_tensor=False,
                )
                self.trunk[f"{stream}_post_tfmr_{b}"] = Linear(c_s, c_s, init="final")
                self.trunk[f"{stream}_node_transition_{b}"] = StructureModuleTransition(
                    c=c_s
                )
            if b < self._ipa_conf.num_blocks - 1:
                for stream in ["bb", "base", "cross"]:
                    self.trunk[f"edge_transition_{stream}_{b}"] = EdgeTransition(
                        node_embed_size=c_s, edge_embed_in=c_edge, edge_embed_out=c_edge
                    )
            self.trunk[f"nfmp_ln_{b}"] = nn.LayerNorm(c_s)
            layer = nn.TransformerEncoderLayer(
                d_model=c_s,
                nhead=self._ipa_conf.seq_tfmr_num_heads,
                dim_feedforward=c_s,
                batch_first=True,
                dropout=0.0,
                norm_first=False,
            )
            self.trunk[f"seq_tfmr_{b}"] = nn.TransformerEncoder(
                layer, self._ipa_conf.seq_tfmr_num_layers, enable_nested_tensor=False
            )
            self.trunk[f"post_tfmr_{b}"] = Linear(c_s, c_s, init="final")
            self.trunk[f"node_transition_{b}"] = StructureModuleTransition(c=c_s)
        self.angle_pred_net = torsion_net.TorsionAngleHead(
            c_in=c_s, c_hidden=128, no_blocks=2, no_angles=8, epsilon=1e-12
        )
        self.seq_head = nn.Sequential(
            nn.Linear(c_s, c_s), nn.ReLU(), nn.LayerNorm(c_s), nn.Linear(c_s, 4)
        )
        knn = getattr(model_conf, "knn_edges", {})
        self._knn_enabled = bool(getattr(knn, "enabled", True))
        self._k_bb = int(getattr(knn, "k_bb", 32))
        self._k_base = int(getattr(knn, "k_base", 32))
        self._k_cross = int(getattr(knn, "k_cross", 32))
        self._seq_window = int(getattr(knn, "seq_window", 4))
        self._include_self = bool(getattr(knn, "include_self", True))
        feedback = getattr(model_conf, "predicted_feedback", {})
        self._feedback_enabled = bool(getattr(feedback, "enabled", True))
        self._feedback_strength = float(getattr(feedback, "strength", 1.0))
        self._feedback_time_power = float(getattr(feedback, "time_power", 1.0))
        self._preserve_checkpoint_parameter_order()

    def _preserve_checkpoint_parameter_order(self):
        # Optimizer state is positional: preserve registration order as well as keys.
        module_order = [
            "node_embedder",
            "edge_embedder",
            "base_sc_edge_proj",
            "trunk",
            "angle_pred_net",
            "seq_head",
            "bb_node_init",
            "base_node_init",
            "final_node_merge",
        ]
        self._modules = {name: self._modules[name] for name in module_order}
        trunk_order = []
        for block in range(self._ipa_conf.num_blocks):
            trunk_order.extend(
                f"{name}_{block}"
                for name in [
                    "nfmp",
                    "nfmp_ln",
                    "seq_tfmr",
                    "post_tfmr",
                    "node_transition",
                    "bb_update",
                    "rel_update",
                ]
            )
        for block in range(self._ipa_conf.num_blocks):
            trunk_order.extend(
                f"{name}_{block}"
                for name in [
                    "bb_nfmp_ln",
                    "base_nfmp_ln",
                    "bb_seq_tfmr",
                    "base_seq_tfmr",
                    "bb_post_tfmr",
                    "base_post_tfmr",
                    "bb_node_transition",
                    "base_node_transition",
                ]
            )
            if block < self._ipa_conf.num_blocks - 1:
                trunk_order.extend(
                    f"edge_transition_{stream}_{block}"
                    for stream in ["bb", "base", "cross"]
                )
        self.trunk._modules = {name: self.trunk._modules[name] for name in trunk_order}

    def _t_base(self, t: torch.Tensor) -> torch.Tensor:
        if not self._use_two_timestep:
            return t
        t_base = (t - self._alpha) / (1.0 - self._alpha)
        return torch.clamp(t_base, 0.0, 1.0)

    def _cross_edge_transition(self, b, node_bb, node_base, edge_cross):
        mixed_node = 0.5 * (node_bb + node_base)
        return self.trunk[f"edge_transition_cross_{b}"](mixed_node, edge_cross)

    @staticmethod
    def _pairwise_dist(receiver_pts, source_pts):
        return torch.linalg.norm(
            receiver_pts[:, :, None, :] - source_pts[:, None, :, :], dim=-1
        )

    def _seq_mask(self, node_mask):
        num_batch, num_res = node_mask.shape
        idx = torch.arange(num_res, device=node_mask.device)
        seq_mask = torch.abs(idx[:, None] - idx[None, :]) <= self._seq_window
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
            t_base, self._feedback_time_power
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

    def _build_knn_masks(self, node_mask, bb_trans, base_trans):
        valid_pair = node_mask[:, :, None] * node_mask[:, None, :]
        if not self._knn_enabled:
            return (valid_pair, valid_pair, valid_pair, valid_pair, valid_pair)
        bb_dist = self._pairwise_dist(bb_trans, bb_trans)
        base_dist = self._pairwise_dist(base_trans, base_trans)
        base_to_bb_dist = self._pairwise_dist(bb_trans, base_trans)
        bb_to_base_dist = self._pairwise_dist(base_trans, bb_trans)
        bb_mask = self._knn_from_dist(bb_dist, valid_pair, node_mask, self._k_bb)
        base_mask = self._knn_from_dist(base_dist, valid_pair, node_mask, self._k_base)
        base_to_bb_mask = self._knn_from_dist(
            base_to_bb_dist, valid_pair, node_mask, self._k_cross
        )
        bb_to_base_mask = self._knn_from_dist(
            bb_to_base_dist, valid_pair, node_mask, self._k_cross
        )
        cross_union_mask = torch.maximum(base_to_bb_mask, bb_to_base_mask)
        return (bb_mask, base_mask, cross_union_mask, base_to_bb_mask, bb_to_base_mask)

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
            rel_rot_t, rel_trans_t = relative_nucleobase_frame(
                rotmats_t, trans_t, base_rot_t, base_trans_t
            )
        identity = torch.eye(3, device=rotmats_t.device)[None, None]
        rel_rot_t = rel_rot_t * base_mask[..., None, None] + identity * (
            1.0 - base_mask[..., None, None]
        )
        rel_trans_t = rel_trans_t * base_mask[..., None]
        base_rot_abs_t, base_trans_abs_t = compose_nucleobase_frame(
            rotmats_t, trans_t, rel_rot_t, rel_trans_t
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
                base_rot_sc, base_trans_sc, base_rot_sc, base_trans_sc
            )
            sc_edge_feat = self.base_sc_edge_proj(rel6d_sc)
            edge_base = (
                edge_base
                + sc_edge_feat * base_pair_mask[..., None] * t_base[..., None, None]
            )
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
            cur_base_rot, cur_base_trans = compose_nucleobase_frame(
                cur_bb_rot, cur_bb_trans, cur_rel_rot, cur_rel_trans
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
                node_bb, src_key_padding_mask=(1 - node_mask).bool()
            )
            base_seq = self.trunk[f"base_seq_tfmr_{b}"](
                node_base, src_key_padding_mask=(1 - node_mask).bool()
            )
            node_bb = node_bb + self.trunk[f"bb_post_tfmr_{b}"](bb_seq)
            node_base = node_base + self.trunk[f"base_post_tfmr_{b}"](base_seq)
            node_bb = self.trunk[f"bb_node_transition_{b}"](node_bb)
            node_base = self.trunk[f"base_node_transition_{b}"](node_base)
            node_bb = node_bb * node_mask[..., None]
            node_base = node_base * node_mask[..., None]
            bb_upd = self.trunk[f"bb_update_{b}"](node_bb * node_mask[..., None])
            curr_bb_rigids = curr_bb_rigids.compose_q_update_vec(
                bb_upd, node_mask[..., None]
            )
            rel_upd = self.trunk[f"rel_update_{b}"](node_base * node_mask[..., None])
            rel_upd = rel_upd * g.unsqueeze(-1) * base_mask.unsqueeze(-1)
            curr_rel_rigids = curr_rel_rigids.compose_q_update_vec(
                rel_upd, node_mask[..., None]
            )
            if b < self._ipa_conf.num_blocks - 1:
                edge_bb = self.trunk[f"edge_transition_bb_{b}"](node_bb, edge_bb)
                edge_base = self.trunk[f"edge_transition_base_{b}"](
                    node_base, edge_base
                )
                edge_cross = self._cross_edge_transition(
                    b, node_bb, node_base, edge_cross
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
        pred_base_rot, pred_base_trans = compose_nucleobase_frame(
            pred_rotmats, pred_trans, pred_rel_rot, pred_rel_trans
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
