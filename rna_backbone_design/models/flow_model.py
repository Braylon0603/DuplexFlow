"""
Neural network architecture for the flow model.

Code adapted from
https://github.com/microsoft/protein-frame-flow/blob/main/models/flow_model.py
"""

import torch
import torch.nn.functional as F
from torch import nn

from rna_backbone_design.models.node_embedder import NodeEmbedder
from rna_backbone_design.models import torsion_net
from rna_backbone_design.data import utils as du
from rna_backbone_design.models.ipa_pytorch import InvariantPointAttention, StructureModuleTransition, BackboneUpdate, EdgeTransition, Linear
from rna_backbone_design.models.edge_embedder import EdgeEmbedder


class BaseFrameHead(nn.Module):
    """Predicts the base (nucleobase) rigid frame relative to the backbone frame.

    Given the final node embeddings and the predicted backbone frames, outputs
    an absolute base frame (rotation + centroid translation) per residue.
    The MLP predicts a 6D rotation representation + 3D relative translation,
    which are composed with the backbone frame to get absolute base frames.
    """

    def __init__(self, c_s: int, c_hidden: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(c_s, c_hidden),
            nn.ReLU(),
            nn.Linear(c_hidden, c_hidden),
            nn.ReLU(),
            nn.Linear(c_hidden, 9),  # 6D rotation + 3D relative translation
        )

    @staticmethod
    def _6d_to_rotmat(x):
        """Gram-Schmidt: map 6D vector [..., 6] to rotation matrix [..., 3, 3]."""
        a1, a2 = x[..., :3], x[..., 3:6]
        b1 = F.normalize(a1, dim=-1)
        b2 = F.normalize(a2 - (a2 * b1).sum(-1, keepdim=True) * b1, dim=-1)
        b3 = torch.cross(b1, b2, dim=-1)
        return torch.stack([b1, b2, b3], dim=-1)  # columns are basis vectors

    def forward(self, node_embed, pred_rotmats, pred_trans):
        """
        Args:
            node_embed:  [B, N, c_s]
            pred_rotmats: [B, N, 3, 3]  predicted backbone rotation matrices
            pred_trans:   [B, N, 3]     predicted backbone translations

        Returns:
            pred_base_rot:   [B, N, 3, 3]  absolute base frame rotations
            pred_base_trans: [B, N, 3]     absolute base centroid positions
        """
        out = self.mlp(node_embed)              # [B, N, 9]
        delta_rot = self._6d_to_rotmat(out[..., :6])   # [B, N, 3, 3]
        trans_rel = out[..., 6:]                        # [B, N, 3] in backbone frame

        # Compose with backbone frame to get absolute base frame
        pred_base_rot = torch.einsum('...ij,...jk->...ik', pred_rotmats, delta_rot)
        pred_base_trans = pred_trans + torch.einsum('...ij,...j->...i', pred_rotmats, trans_rel)
        return pred_base_rot, pred_base_trans

try:
    from flash_ipa.utils import check_config_ipa
    from flash_ipa.edge_embedder import EdgeEmbedder as FlashEdgeEmbedder
    from flash_ipa.ipa import InvariantPointAttention as FlashInvariantPointAttention, StructureModuleTransition as FlashStructureModuleTransition, BackboneUpdate as FlashBackboneUpdate, EdgeTransition as FlashEdgeTransition
    from flash_ipa.linear import Linear as FlashLinear
except ImportError:
    check_config_ipa = None

class FlowModel(nn.Module):

    def __init__(self, model_conf):
        super(FlowModel, self).__init__()
        self._model_conf = model_conf
        self._ipa_conf = model_conf.ipa
        self.rigids_ang_to_nm = lambda x: x.apply_trans_fn(lambda x: x * du.ANG_TO_NM_SCALE)
        self.rigids_nm_to_ang = lambda x: x.apply_trans_fn(lambda x: x * du.NM_TO_ANG_SCALE)
        self.node_embedder = NodeEmbedder(model_conf.node_features)

        self.use_flashipa = model_conf.use_flashipa
        if self.use_flashipa:
            if check_config_ipa is None:
                raise ImportError("flash_ipa is required only when model.use_flashipa=true.")
        # Check variables are consistent for experiment.
            check_config_ipa(model_conf.ipa, model_conf.mode)
            self.mode = model_conf.mode
            self.edge_embedder = FlashEdgeEmbedder(model_conf.edge_features)
        else:
            self.edge_embedder = EdgeEmbedder(model_conf.edge_features)

        # Attention trunk
        self.trunk = nn.ModuleDict()
        for b in range(self._ipa_conf.num_blocks):
            if self.use_flashipa:
                self.trunk[f'ipa_{b}'] = FlashInvariantPointAttention(self._ipa_conf)
            else:
                self.trunk[f'ipa_{b}'] = InvariantPointAttention(self._ipa_conf)
            self.trunk[f'ipa_ln_{b}'] = nn.LayerNorm(self._ipa_conf.c_s)
            tfmr_in = self._ipa_conf.c_s
            tfmr_layer = torch.nn.TransformerEncoderLayer(
                d_model=tfmr_in,
                nhead=self._ipa_conf.seq_tfmr_num_heads,
                dim_feedforward=tfmr_in,
                batch_first=True,
                dropout=0.0,
                norm_first=False
            )
            self.trunk[f'seq_tfmr_{b}'] = torch.nn.TransformerEncoder(
                tfmr_layer, self._ipa_conf.seq_tfmr_num_layers, enable_nested_tensor=False)
            if self.use_flashipa:
                self.trunk[f'post_tfmr_{b}'] = FlashLinear(
                    tfmr_in, self._ipa_conf.c_s, init="final")
                self.trunk[f'node_transition_{b}'] = FlashStructureModuleTransition(
                    c=self._ipa_conf.c_s)
                self.trunk[f'bb_update_{b}'] = FlashBackboneUpdate(
                    self._ipa_conf.c_s, use_rot_updates=True)
            else:
                self.trunk[f'post_tfmr_{b}'] = Linear(
                    tfmr_in, self._ipa_conf.c_s, init="final")
                self.trunk[f'node_transition_{b}'] = StructureModuleTransition(
                    c=self._ipa_conf.c_s)
                self.trunk[f'bb_update_{b}'] = BackboneUpdate(
                    self._ipa_conf.c_s, use_rot_updates=True)

            if b < self._ipa_conf.num_blocks-1:
                # No edge update on the last block.
                edge_in = self._model_conf.edge_embed_size
                if self.use_flashipa:
                    self.trunk[f'edge_transition_{b}'] = FlashEdgeTransition(
                        mode="2d" if self.mode == "orig_2d_bias" else "1d",
                        node_embed_size=self._ipa_conf.c_s,
                        edge_embed_in=edge_in,
                        edge_embed_out=self._model_conf.edge_embed_size,
                        z_factor_rank=self._ipa_conf.z_factor_rank,
                    )
                else:
                    self.trunk[f'edge_transition_{b}'] = EdgeTransition(
                        node_embed_size=self._ipa_conf.c_s,
                        edge_embed_in=edge_in,
                        edge_embed_out=self._model_conf.edge_embed_size,
                    )

        # hparams taken from OpenFold's config.py
        self.angle_pred_net = torsion_net.TorsionAngleHead(c_in=self._ipa_conf.c_s, c_hidden=128, no_blocks=2, no_angles=8, epsilon=1e-12)

        # Base frame prediction head
        self.base_frame_head = BaseFrameHead(c_s=self._ipa_conf.c_s, c_hidden=128)

    def forward(self, input_feats):
        node_mask = input_feats['res_mask']
        continuous_t = input_feats['t']
        trans_t = input_feats['trans_t']
        rotmats_t = input_feats['rotmats_t']
        if 'trans_sc' not in input_feats:
            trans_sc = torch.zeros_like(trans_t)
        else:
            trans_sc = input_feats['trans_sc']

        # Base frame features from noisy frames (available both at training and inference).
        # No train-inference gap: training uses corrupted base frames, inference uses ODE-integrated frames.
        base_trans = input_feats.get('base_frame_trans_t', None)
        base_normals = None
        if 'base_frame_rot_t' in input_feats:
            # Normal = 3rd column of rotation matrix (z-axis of base frame)
            base_normals = input_feats['base_frame_rot_t'][..., 2]  # [B, N, 3]

        # Initialize node and edge embeddings
        init_node_embed = self.node_embedder(continuous_t, node_mask)
        init_node_embed = init_node_embed * node_mask[..., None]
        node_embed = init_node_embed * node_mask[..., None]

        # Compute edge embeddings from node embeddings and translations
        if self.use_flashipa:
            edge_embed, z_factor_1, z_factor_2, edge_mask = self.edge_embedder(init_node_embed, trans_t, trans_sc, node_mask)
        else:
            edge_mask = node_mask[:, None] * node_mask[:, :, None]
            edge_embed = self.edge_embedder(init_node_embed, trans_t, trans_sc, edge_mask,
                                            base_trans=base_trans, base_normals=base_normals)

        # Initial rigids
        curr_rigids = du.create_rigid(rotmats_t, trans_t,)
        curr_rigids = self.rigids_ang_to_nm(curr_rigids)

        # Main trunk
        for b in range(self._ipa_conf.num_blocks):
            if self.use_flashipa:
                ipa_embed = self.trunk[f'ipa_{b}'](
                    node_embed,
                    edge_embed, # Should be None for flash attn mode
                    z_factor_1, # Should be None for not flash attn mode
                    z_factor_2, # Should be None for not flash attn mode
                    curr_rigids,
                    node_mask,
                )
            else:
                ipa_embed = self.trunk[f'ipa_{b}'](
                    node_embed,
                    edge_embed,
                    curr_rigids,
                    node_mask,
                )

            ipa_embed *= node_mask[..., None]
            node_embed = self.trunk[f'ipa_ln_{b}'](node_embed + ipa_embed)
            seq_tfmr_out = self.trunk[f'seq_tfmr_{b}'](node_embed, src_key_padding_mask=(1 - node_mask).bool())
            node_embed = node_embed + self.trunk[f'post_tfmr_{b}'](seq_tfmr_out)
            node_embed = self.trunk[f'node_transition_{b}'](node_embed)
            node_embed = node_embed * node_mask[..., None]
            rigid_update = self.trunk[f'bb_update_{b}'](node_embed * node_mask[..., None])
            curr_rigids = curr_rigids.compose_q_update_vec(rigid_update, node_mask[..., None])

            if b < self._ipa_conf.num_blocks-1:
                if not self.use_flashipa or self.mode == "orig_2d_bias":
                    edge_embed = self.trunk[f'edge_transition_{b}'](node_embed, edge_embed)  # edge_embed is B,L,L,D
                    edge_embed *= edge_mask[..., None]
                elif self.mode == "flash_1d_bias" or self.mode == "flash_2d_factorize_bias":
                    z_factor_1, z_factor_2 = self.trunk[f"edge_transition_{b}"](node_embed, None, z_factor_1, z_factor_2)
                    z_factor_1 *= node_mask[:, :, None, None]
                    z_factor_2 *= node_mask[:, :, None, None]
                else:
                    # no bias
                    continue

        # predict 8 torsions
        _, pred_torsions = self.angle_pred_net(node_embed, init_node_embed)

        curr_rigids = self.rigids_nm_to_ang(curr_rigids)
        pred_trans = curr_rigids.get_trans()
        pred_rotmats = curr_rigids.get_rots().get_rot_mats()

        # predict base frame (rotation + centroid) relative to backbone frame
        pred_base_rot, pred_base_trans = self.base_frame_head(node_embed, pred_rotmats, pred_trans)

        return {
            'pred_torsions': pred_torsions,
            'pred_trans': pred_trans,
            'pred_rotmats': pred_rotmats,
            'pred_base_rot': pred_base_rot,
            'pred_base_trans': pred_base_trans,
        }
