"""
NucleobaseFlowModelRelV2: consistent relative-base NuPA model.

Fixes over NucleobaseFlowModelRel:
  1. The trunk state is the relative base frame itself (`curr_rel_rigids`).
  2. Outputs are derived directly from that state, not from a separate
     absolute-frame prediction head.
  3. Absolute base frames are reconstructed only when needed for NuPA edge
     features, NFMP branch-2 geometry, and self-conditioning.
"""

import torch
import torch.nn as nn

from rna_backbone_design.models.node_embedder import NodeEmbedder
from rna_backbone_design.models.edge_embedder import EdgeEmbedder
from rna_backbone_design.models.nfmp_v4 import NFMPv4
from rna_backbone_design.models.dual_frame_ipa import BaseFrameUpdate, se3_log_pairs
from rna_backbone_design.models import torsion_net
from rna_backbone_design.models.ipa_pytorch import (
    StructureModuleTransition,
    BackboneUpdate,
    EdgeTransition,
    Linear,
)
from rna_backbone_design.data import utils as du


def _compose_bb_rel(bb_rot, bb_trans, rel_rot, rel_trans):
    base_rot = torch.matmul(bb_rot, rel_rot)
    base_trans = bb_trans + torch.einsum('...ij,...j->...i', bb_rot, rel_trans)
    return base_rot, base_trans


def _decompose_to_rel(bb_rot, bb_trans, base_rot, base_trans):
    bb_rot_t = bb_rot.transpose(-1, -2)
    rel_rot = torch.matmul(bb_rot_t, base_rot)
    rel_trans = torch.einsum('...ij,...j->...i', bb_rot_t, base_trans - bb_trans)
    return rel_rot, rel_trans


class NucleobaseFlowModelRelV2(nn.Module):

    def __init__(self, model_conf):
        super().__init__()
        self._model_conf = model_conf
        self._ipa_conf = model_conf.ipa
        self._use_two_timestep = getattr(model_conf, 'use_two_timestep', False)
        self._alpha = getattr(model_conf, 'alpha', 0.5)

        self.rigids_ang_to_nm = lambda x: x.apply_trans_fn(lambda t: t * du.ANG_TO_NM_SCALE)
        self.rigids_nm_to_ang = lambda x: x.apply_trans_fn(lambda t: t * du.NM_TO_ANG_SCALE)

        c_s = self._ipa_conf.c_s
        c_edge = model_conf.edge_embed_size

        self.node_embedder = NodeEmbedder(model_conf.node_features)
        self.edge_embedder = EdgeEmbedder(model_conf.edge_features)

        self.base_sc_edge_proj = nn.Sequential(
            nn.Linear(6, c_edge),
            nn.ReLU(),
            nn.Linear(c_edge, c_edge),
            nn.LayerNorm(c_edge),
        )

        nfmp_cfg = getattr(model_conf, 'nfmp', None)
        msg_hidden = getattr(nfmp_cfg, 'msg_hidden', 64) if nfmp_cfg else 64
        score_hidden = getattr(nfmp_cfg, 'score_hidden', 64) if nfmp_cfg else 64
        n_heads = getattr(nfmp_cfg, 'n_heads', 4) if nfmp_cfg else 4
        qk_dim = getattr(nfmp_cfg, 'qk_dim', 64) if nfmp_cfg else 64
        v_dim = getattr(nfmp_cfg, 'v_dim', 64) if nfmp_cfg else 64

        self.trunk = nn.ModuleDict()
        for b in range(self._ipa_conf.num_blocks):
            self.trunk[f'nfmp_{b}'] = NFMPv4(
                self._ipa_conf,
                alpha=0.0,
                sigmoid_k=1.0,
                n_heads=n_heads,
                msg_hidden=msg_hidden,
                v_dim=v_dim,
                qk_dim=qk_dim,
                score_hidden=score_hidden,
            )
            self.trunk[f'nfmp_ln_{b}'] = nn.LayerNorm(c_s)
            tfmr_layer = torch.nn.TransformerEncoderLayer(
                d_model=c_s,
                nhead=self._ipa_conf.seq_tfmr_num_heads,
                dim_feedforward=c_s,
                batch_first=True,
                dropout=0.0,
                norm_first=False,
            )
            self.trunk[f'seq_tfmr_{b}'] = torch.nn.TransformerEncoder(
                tfmr_layer, self._ipa_conf.seq_tfmr_num_layers, enable_nested_tensor=False
            )
            self.trunk[f'post_tfmr_{b}'] = Linear(c_s, c_s, init="final")
            self.trunk[f'node_transition_{b}'] = StructureModuleTransition(c=c_s)
            self.trunk[f'bb_update_{b}'] = BackboneUpdate(c_s, use_rot_updates=True)
            self.trunk[f'rel_update_{b}'] = BaseFrameUpdate(c_s)

            if b < self._ipa_conf.num_blocks - 1:
                self.trunk[f'edge_transition_{b}'] = EdgeTransition(
                    node_embed_size=c_s,
                    edge_embed_in=c_edge,
                    edge_embed_out=c_edge,
                )

        self.angle_pred_net = torsion_net.TorsionAngleHead(
            c_in=c_s, c_hidden=128, no_blocks=2, no_angles=8, epsilon=1e-12
        )
        self.seq_head = nn.Sequential(
            nn.Linear(c_s, c_s),
            nn.ReLU(),
            nn.LayerNorm(c_s),
            nn.Linear(c_s, 4),
        )

    def _t_base(self, t: torch.Tensor) -> torch.Tensor:
        if not self._use_two_timestep:
            return t
        t_base = (t - self._alpha) / (1.0 - self._alpha)
        return torch.clamp(t_base, 0.0, 1.0)

    def forward(self, input_feats: dict) -> dict:
        node_mask = input_feats['res_mask']
        t = input_feats['t']
        t_base = input_feats.get('t_base', self._t_base(t))
        trans_t = input_feats['trans_t']
        rotmats_t = input_feats['rotmats_t']
        trans_sc = input_feats.get('trans_sc', torch.zeros_like(trans_t))

        base_mask = input_feats.get('base_frame_mask', node_mask.float()).float() * node_mask.float()

        rel_rot_t = input_feats.get('rel_frame_rot_t', None)
        rel_trans_t = input_feats.get('rel_frame_trans_t', None)
        if rel_rot_t is None or rel_trans_t is None:
            base_rot_t = input_feats.get('base_frame_rot_t')
            base_trans_t = input_feats.get('base_frame_trans_t')
            if base_rot_t is None or base_trans_t is None:
                raise KeyError('Expected rel_frame_* or base_frame_* inputs.')
            rel_rot_t, rel_trans_t = _decompose_to_rel(
                rotmats_t, trans_t, base_rot_t, base_trans_t
            )

        identity = torch.eye(3, device=rotmats_t.device)[None, None]
        rel_rot_t = rel_rot_t * base_mask[..., None, None] + identity * (
            1.0 - base_mask[..., None, None]
        )
        rel_trans_t = rel_trans_t * base_mask[..., None]

        base_rot_abs_t, base_trans_abs_t = _compose_bb_rel(
            rotmats_t, trans_t, rel_rot_t, rel_trans_t
        )
        base_normals = base_rot_abs_t[..., 2] * base_mask[..., None]

        base_rot_sc = input_feats.get('base_rot_sc', None)
        base_trans_sc = input_feats.get('base_trans_sc', None)

        init_node_embed = self.node_embedder(t, node_mask) * node_mask[..., None]
        node_embed = init_node_embed

        edge_mask = node_mask[:, None] * node_mask[:, :, None]
        edge_embed = self.edge_embedder(
            init_node_embed,
            trans_t,
            trans_sc,
            edge_mask,
            base_trans=base_trans_abs_t * base_mask[..., None],
            base_normals=base_normals,
        )

        if base_rot_sc is not None and base_trans_sc is not None:
            rel6d_sc = se3_log_pairs(
                base_rot_sc, base_trans_sc, base_rot_sc, base_trans_sc
            )
            sc_edge_feat = self.base_sc_edge_proj(rel6d_sc)
            # t_base is [B, 1]; expand to [B, 1, 1, 1] so the edge tensor stays 4-D.
            edge_embed = edge_embed + sc_edge_feat * edge_mask[..., None] * t_base[..., None, None]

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
                cur_bb_rot, cur_bb_trans, cur_rel_rot, cur_rel_trans
            )

            nfmp_embed = self.trunk[f'nfmp_{b}'](
                node_embed,
                edge_embed,
                curr_bb_rigids,
                cur_base_rot,
                cur_base_trans,
                node_mask,
                t_base,
            )

            nfmp_embed *= node_mask[..., None]
            node_embed = self.trunk[f'nfmp_ln_{b}'](node_embed + nfmp_embed)

            seq_out = self.trunk[f'seq_tfmr_{b}'](
                node_embed, src_key_padding_mask=(1 - node_mask).bool()
            )
            node_embed = node_embed + self.trunk[f'post_tfmr_{b}'](seq_out)
            node_embed = self.trunk[f'node_transition_{b}'](node_embed)
            node_embed = node_embed * node_mask[..., None]

            bb_upd = self.trunk[f'bb_update_{b}'](node_embed * node_mask[..., None])
            curr_bb_rigids = curr_bb_rigids.compose_q_update_vec(bb_upd, node_mask[..., None])

            rel_upd = self.trunk[f'rel_update_{b}'](node_embed * node_mask[..., None])
            rel_upd = rel_upd * g.unsqueeze(-1) * base_mask.unsqueeze(-1)
            curr_rel_rigids = curr_rel_rigids.compose_q_update_vec(rel_upd, node_mask[..., None])

            if b < self._ipa_conf.num_blocks - 1:
                edge_embed = self.trunk[f'edge_transition_{b}'](node_embed, edge_embed)
                edge_embed *= edge_mask[..., None]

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
            pred_rotmats, pred_trans, pred_rel_rot, pred_rel_trans
        )

        _, pred_torsions = self.angle_pred_net(node_embed, init_node_embed)
        pred_seq_logits = self.seq_head(node_embed)

        return {
            'pred_torsions': pred_torsions,
            'pred_trans': pred_trans,
            'pred_rotmats': pred_rotmats,
            'pred_rel_rot': pred_rel_rot,
            'pred_rel_trans': pred_rel_trans,
            'pred_base_rot': pred_base_rot,
            'pred_base_trans': pred_base_trans,
            'pred_seq_logits': pred_seq_logits,
        }
