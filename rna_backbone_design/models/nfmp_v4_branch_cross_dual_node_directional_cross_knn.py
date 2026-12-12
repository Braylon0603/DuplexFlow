"""
KNN-masked dual-node branch/cross NFMP block with directed cross masks.

The backbone and base self-branches are unchanged from the regular KNN block.
Only the cross communication is split into two receiver-specific masks:
  - base_to_bb_pair_mask: base sources selected for each backbone receiver.
  - bb_to_base_pair_mask: backbone sources selected for each base receiver.
"""

from __future__ import annotations

from rna_backbone_design.models.nfmp_v4_branch_cross_dual_node_knn import (
    NFMPv4BranchCrossDualNodeKNN,
)


class NFMPv4BranchCrossDualNodeDirectionalCrossKNN(NFMPv4BranchCrossDualNodeKNN):
    def forward(
        self,
        s_bb,
        s_base,
        z_bb,
        z_base,
        z_cross,
        r_bb,
        base_rot,
        base_trans,
        mask,
        t_base,
        bb_pair_mask=None,
        base_pair_mask=None,
        cross_pair_mask=None,
        base_to_bb_pair_mask=None,
        bb_to_base_pair_mask=None,
    ):
        bb_msg = self.backbone_ipa(s_bb, z_bb, r_bb, mask, pair_mask=bb_pair_mask)
        base_msg = self._base_branch(
            s_base,
            z_base,
            base_rot,
            base_trans,
            mask,
            pair_mask=base_pair_mask,
        )

        if base_to_bb_pair_mask is None:
            base_to_bb_pair_mask = cross_pair_mask
        if bb_to_base_pair_mask is None:
            bb_to_base_pair_mask = cross_pair_mask

        g = t_base.clamp(0.0, 1.0).unsqueeze(-1)
        bb_state = s_bb + bb_msg
        base_state = s_base + g * base_msg

        cross_to_bb = self.base_to_bb(
            bb_state,
            base_state,
            z_cross,
            mask,
            pair_mask=base_to_bb_pair_mask,
        )
        cross_to_base = self.bb_to_base(
            base_state,
            bb_state,
            z_cross,
            mask,
            pair_mask=bb_to_base_pair_mask,
        )

        bb_update = self.bb_out_proj(bb_msg + self.cross_strength * cross_to_bb)
        base_update = self.base_out_proj(
            g * base_msg + self.cross_strength * g * cross_to_base
        )
        return bb_update, base_update
