"""
All-pair no-clash / no-seq variant with a suite-level backbone projector.

This keeps the trunk unchanged and upgrades the atom37 post-decoder projection
from a phosphate-only correction to a broader sugar-phosphate-sugar suite
projection over `O3'-P-O5'-C5'` together with `OP1/OP2`.
"""

import os

import torch

from rna_backbone_design.analysis import utils as au
from rna_backbone_design.data import utils as du
from rna_backbone_design.data.interpolant_rel_base_v2 import InterpolantRelBaseV2
from rna_backbone_design.models.backbone_suite_projector import (
    project_backbone_suite_atom37,
)
from rna_backbone_design.models.nucleobase_flow_module_rel_v2_allpair_noclash_noseq import (
    NucleobaseFlowModuleRelV2AllPairNoClashNoSeq,
)


class NucleobaseFlowModuleRelV2AllPairSuiteProjectedNoClashNoSeq(
    NucleobaseFlowModuleRelV2AllPairNoClashNoSeq
):
    def _suite_cfg(self):
        return getattr(self._exp_cfg.training, "suite_projection", None)

    def project_pred_atom37(
        self,
        pred_atom37,
        *,
        loss_mask_f,
        noisy_batch,
        model_output,
    ):
        suite_cfg = self._suite_cfg()
        if suite_cfg is None or not getattr(suite_cfg, "enabled", True):
            return pred_atom37
        return project_backbone_suite_atom37(
            pred_atom37,
            strength=float(getattr(suite_cfg, "strength", 1.0)),
            blend_prev=float(getattr(suite_cfg, "blend_prev", 0.5)),
            project_o5=bool(getattr(suite_cfg, "project_o5", True)),
            project_op_atoms=bool(getattr(suite_cfg, "project_op_atoms", True)),
        )

    def predict_step(self, batch):
        device = f"cuda:{torch.cuda.current_device()}"
        intp = InterpolantRelBaseV2(self._infer_cfg.interpolant)
        intp.set_device(device)

        sample_length = batch["num_res"].item()
        diffuse_mask = torch.ones(1, sample_length).long().unsqueeze(0)
        sample_id = batch["sample_id"].item()
        sample_dir = os.path.join(self._output_dir, f"length_{sample_length}")
        os.makedirs(sample_dir, exist_ok=True)

        atom37_traj, _, _, base_frame_out, _ = intp.sample(1, sample_length, self.model)
        proj_traj = []
        for atom37 in atom37_traj:
            proj_atom37 = self.project_pred_atom37(
                atom37,
                loss_mask_f=torch.ones(
                    atom37.shape[:2], device=atom37.device, dtype=atom37.dtype
                ),
                noisy_batch=None,
                model_output=None,
            )
            proj_traj.append(proj_atom37)

        bb_traj = du.to_numpy(torch.concat(proj_traj, dim=0))
        sample = bb_traj[-1]

        au.write_complex_to_pdbs(
            sample,
            os.path.join(sample_dir, f"sample_{sample_id}"),
            is_na_residue_mask=diffuse_mask.detach().cpu(),
        )
        au.write_complex_to_pdbs(
            bb_traj,
            os.path.join(sample_dir, f"sample_{sample_id}"),
            is_na_residue_mask=diffuse_mask.detach().cpu(),
        )

        if base_frame_out is not None and getattr(self._infer_cfg, "save_base_frames", False):
            base_rot, base_trans = base_frame_out
            torch.save(
                {
                    "base_rot": base_rot[0].detach().cpu(),
                    "base_trans": base_trans[0].detach().cpu(),
                    "sample_id": sample_id,
                    "sample_length": sample_length,
                },
                os.path.join(sample_dir, f"na_sample_{sample_id}_base_frame.pt"),
            )
