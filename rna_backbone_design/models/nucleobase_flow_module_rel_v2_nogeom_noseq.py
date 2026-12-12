"""
NucleobaseFlowModuleRelV2NoGeomNoSeq: rel_base_nupa_v2 without pairwise base
geometry loss and without sequence loss optimization.

This variant is intended as a clean structure-generation ablation:
  - keeps SE(3), auxiliary, and relative-frame objectives
  - removes base-pair geometry loss
  - removes sequence CE loss from optimization and logging
"""

import os
import time
import random
import numpy as np
import torch
import logging
from omegaconf import OmegaConf

from rna_backbone_design.models.flow_module import FlowModule
from rna_backbone_design.models.nucleobase_flow_model_rel_v2 import (
    NucleobaseFlowModelRelV2,
)
from rna_backbone_design.data.interpolant_rel_base_v2 import InterpolantRelBaseV2
from rna_backbone_design.models import utils as mu
from rna_backbone_design.analysis import utils as au
from rna_backbone_design.data import utils as du
from rna_backbone_design.data import so3_utils
from rna_backbone_design.data import all_atom as rna_all_atom


class NucleobaseFlowModuleRelV2NoGeomNoSeq(FlowModule):

    def __init__(self, cfg, folding_cfg=None):
        super().__init__(cfg, folding_cfg)
        OmegaConf.set_struct(cfg.model, False)
        cfg.model.use_two_timestep = getattr(cfg.interpolant, 'use_two_timestep', False)
        cfg.model.alpha = getattr(cfg.interpolant, 'alpha', 0.5)
        OmegaConf.set_struct(cfg.model, True)
        self.model = NucleobaseFlowModelRelV2(cfg.model)
        self.interpolant = InterpolantRelBaseV2(cfg.interpolant)

    def model_step(self, noisy_batch):
        training_cfg = self._exp_cfg.training
        loss_mask = noisy_batch['res_mask']

        if training_cfg.min_plddt_mask is not None:
            plddt_mask = noisy_batch['res_plddt'] > training_cfg.min_plddt_mask
            loss_mask = loss_mask * plddt_mask

        num_batch, num_res = loss_mask.shape

        tors_start, tors_end = 0, 8
        num_torsions = tors_end - tors_start

        if training_cfg.num_non_frame_atoms == 3:
            bb_idx = [2, 3, 6, 0, 7, 9]
        elif training_cfg.num_non_frame_atoms == 7:
            bb_idx = [2, 3, 6, 0, 4, 7, 9, 10, 11, 12]
        else:
            bb_idx = [2, 3, 6]
        n_bb = len(bb_idx)

        gt_trans_1 = noisy_batch['trans_1']
        gt_rotmats_1 = noisy_batch['rotmats_1']
        gt_torsions_1 = (
            noisy_batch['torsion_angles_sin_cos'][:, :, tors_start:tors_end, :]
            .reshape(num_batch, num_res, num_torsions * 2)
        )
        rotmats_t = noisy_batch['rotmats_t']
        gt_rot_vf = so3_utils.calc_rot_vf(rotmats_t, gt_rotmats_1.float())

        all_na_mask = torch.ones(
            num_batch, num_res, dtype=torch.bool, device=loss_mask.device
        )
        gt_bb_atoms = rna_all_atom.to_atom37_rna(
            gt_trans_1, gt_rotmats_1, all_na_mask, torsions=gt_torsions_1
        )[:, :, bb_idx]

        t = noisy_batch['t']
        norm_scale = 1 - torch.min(
            t[..., None],
            torch.tensor(training_cfg.t_normalize_clip, device=t.device),
        )

        model_output = self.model(noisy_batch)
        pred_trans_1 = model_output['pred_trans']
        pred_rotmats_1 = model_output['pred_rotmats']
        pred_torsions_1 = model_output['pred_torsions'].reshape(
            num_batch, num_res, num_torsions * 2
        )
        pred_rots_vf = so3_utils.calc_rot_vf(rotmats_t, pred_rotmats_1)

        pred_bb_atoms = rna_all_atom.to_atom37_rna(
            pred_trans_1, pred_rotmats_1, all_na_mask, torsions=pred_torsions_1
        )[:, :, bb_idx]

        scale = training_cfg.bb_atom_scale / norm_scale[..., None]
        gt_bb_atoms_s = gt_bb_atoms * scale
        pred_bb_atoms_s = pred_bb_atoms * scale
        denom_bb = torch.sum(loss_mask, dim=-1).clamp(min=1.0) * n_bb
        bb_atom_loss = torch.sum(
            (gt_bb_atoms_s - pred_bb_atoms_s) ** 2 * loss_mask[..., None, None],
            dim=(-1, -2, -3),
        ) / denom_bb

        trans_err = (gt_trans_1 - pred_trans_1) / norm_scale * training_cfg.trans_scale
        denom_vf = torch.sum(loss_mask, dim=-1).clamp(min=1.0) * 3
        trans_loss = training_cfg.translation_loss_weight * torch.sum(
            trans_err ** 2 * loss_mask[..., None], dim=(-1, -2)
        ) / denom_vf

        rots_vf_err = (gt_rot_vf - pred_rots_vf) / norm_scale
        rots_vf_loss = training_cfg.rotation_loss_weights * torch.sum(
            rots_vf_err ** 2 * loss_mask[..., None], dim=(-1, -2)
        ) / denom_vf

        flat_mask = torch.tile(loss_mask[:, :, None], (1, 1, n_bb)).reshape(
            num_batch, num_res * n_bb
        )
        pair_mask = flat_mask[..., None] * flat_mask[:, None, :]
        gt_flat = gt_bb_atoms_s.reshape(num_batch, num_res * n_bb, 3)
        pred_flat = pred_bb_atoms_s.reshape(num_batch, num_res * n_bb, 3)
        gt_dists = torch.linalg.norm(gt_flat[:, :, None] - gt_flat[:, None], dim=-1)
        pred_dists = torch.linalg.norm(pred_flat[:, :, None] - pred_flat[:, None], dim=-1)
        dist_mat_loss = torch.sum(
            (gt_dists - pred_dists) ** 2 * pair_mask, dim=(1, 2)
        ) / (torch.sum(pair_mask, dim=(1, 2)) - num_res).clamp(min=1.0)

        pred_tors = pred_torsions_1.reshape(num_batch, num_res, num_torsions, 2)
        gt_tors = gt_torsions_1.reshape(num_batch, num_res, num_torsions, 2)
        denom_tors = torch.sum(loss_mask, dim=-1).clamp(min=1.0) * num_torsions
        torsion_loss = training_cfg.tors_loss_scale * torch.sum(
            torch.linalg.norm(pred_tors - gt_tors, dim=-1) ** 2 * loss_mask[..., None],
            dim=(-1, -2),
        ) / denom_tors

        if (
            'rel_frame_rot_1' in noisy_batch
            and 'rel_frame_rot_t' in noisy_batch
            and model_output.get('pred_rel_rot') is not None
        ):
            gt_rel_rot_1 = noisy_batch['rel_frame_rot_1']
            gt_rel_trans_1 = noisy_batch['rel_frame_trans_1']
            rel_rot_t = noisy_batch['rel_frame_rot_t']
            pred_rel_rot = model_output['pred_rel_rot']
            pred_rel_trans = model_output['pred_rel_trans']

            base_mask = noisy_batch.get('base_frame_mask', loss_mask.float())
            valid_mask = loss_mask.float() * base_mask.float()

            gt_rel_rot_vf = so3_utils.calc_rot_vf(rel_rot_t, gt_rel_rot_1.float())
            pred_rel_rot_vf = so3_utils.calc_rot_vf(rel_rot_t, pred_rel_rot)
            rel_rot_vf_err = (gt_rel_rot_vf - pred_rel_rot_vf) / norm_scale
            rel_trans_err = (
                (gt_rel_trans_1 - pred_rel_trans) / norm_scale * training_cfg.trans_scale
            )

            denom_rel = torch.sum(valid_mask, dim=-1).clamp(min=1.0) * 3
            rel_rot_vf_loss = torch.sum(
                rel_rot_vf_err ** 2 * valid_mask[..., None], dim=(-1, -2)
            ) / denom_rel
            rel_trans_vf_loss = torch.sum(
                rel_trans_err ** 2 * valid_mask[..., None], dim=(-1, -2)
            ) / denom_rel

            rel_weight = getattr(
                training_cfg,
                'rel_frame_loss_weight',
                getattr(training_cfg, 'base_frame_loss_weight', 1.0),
            )
            rel_frame_loss = rel_weight * (rel_rot_vf_loss + rel_trans_vf_loss)
            if getattr(self._interpolant_cfg, 'use_two_timestep', False):
                rel_frame_loss = rel_frame_loss * noisy_batch['t_base'].squeeze(-1)
        else:
            rel_frame_loss = torch.zeros(num_batch, device=loss_mask.device)

        se3_vf_loss = trans_loss + rots_vf_loss

        t_pass = t[:, 0] > training_cfg.aux_loss_t_pass
        auxiliary_loss = (
            bb_atom_loss + dist_mat_loss + torsion_loss
        ) * t_pass * training_cfg.aux_loss_weight

        if torch.isnan(auxiliary_loss).any():
            logging.getLogger(__name__).warning('NaN in auxiliary_loss; zeroing.')
            auxiliary_loss = torch.zeros_like(auxiliary_loss)

        if torch.isnan(se3_vf_loss).any():
            logging.getLogger(__name__).warning('NaN in se3_vf_loss; zeroing.')
            se3_vf_loss = torch.zeros_like(se3_vf_loss)

        if torch.isnan(rel_frame_loss).any():
            logging.getLogger(__name__).warning('NaN in rel_frame_loss; zeroing.')
            rel_frame_loss = torch.zeros_like(rel_frame_loss)

        return {
            'bb_atom_loss': bb_atom_loss,
            'trans_loss': trans_loss,
            'dist_mat_loss': dist_mat_loss,
            'rots_vf_loss': rots_vf_loss,
            'se3_vf_loss': se3_vf_loss,
            'torsion_loss': torsion_loss,
            'rel_frame_loss': rel_frame_loss,
            'auxiliary_loss': auxiliary_loss,
        }

    def training_step(self, batch, stage):
        step_start_time = time.time()
        self.interpolant.set_device(batch['res_mask'].device)
        noisy_batch = self.interpolant.corrupt_batch(batch)

        if self._interpolant_cfg.self_condition and random.random() > 0.5:
            with torch.no_grad():
                sc_out = self.model(noisy_batch)
                noisy_batch['trans_sc'] = sc_out['pred_trans']
                noisy_batch['base_rot_sc'] = sc_out['pred_base_rot']
                noisy_batch['base_trans_sc'] = sc_out['pred_base_trans']

        batch_losses = self.model_step(noisy_batch)
        num_batch = batch_losses['bb_atom_loss'].shape[0]
        total_losses = {k: torch.mean(v) for k, v in batch_losses.items()}

        for k, v in total_losses.items():
            self._log_scalar(f'train/{k}', v, prog_bar=False, batch_size=num_batch)

        t = torch.squeeze(noisy_batch['t'])
        self._log_scalar('train/t', np.mean(du.to_numpy(t)), prog_bar=False, batch_size=num_batch)
        for loss_name, loss_dict in batch_losses.items():
            stratified = mu.t_stratified_loss(t, loss_dict, loss_name=loss_name)
            for k, v in stratified.items():
                self._log_scalar(f'train/{k}', v, prog_bar=False, batch_size=num_batch)

        self._log_scalar('train/length', batch['res_mask'].shape[1], prog_bar=False, batch_size=num_batch)
        self._log_scalar('train/batch_size', num_batch, prog_bar=False)
        self._log_scalar('train/eps', num_batch / (time.time() - step_start_time))

        train_loss = (
            total_losses[self._exp_cfg.training.loss]
            + total_losses['auxiliary_loss']
            + total_losses['rel_frame_loss']
        )
        self._log_scalar('train/loss', train_loss, batch_size=num_batch)
        return train_loss

    def predict_step(self, batch):
        device = f'cuda:{torch.cuda.current_device()}'
        intp = InterpolantRelBaseV2(self._infer_cfg.interpolant)
        intp.set_device(device)

        sample_length = batch['num_res'].item()
        diffuse_mask = torch.ones(1, sample_length).long().unsqueeze(0)
        sample_id = batch['sample_id'].item()
        sample_dir = os.path.join(self._output_dir, f'length_{sample_length}')
        os.makedirs(sample_dir, exist_ok=True)

        atom37_traj, _, _, base_frame_out, _ = intp.sample(1, sample_length, self.model)
        bb_traj = du.to_numpy(torch.concat(atom37_traj, dim=0))
        sample = bb_traj[-1]

        au.write_complex_to_pdbs(
            sample,
            os.path.join(sample_dir, f'sample_{sample_id}'),
            is_na_residue_mask=diffuse_mask.detach().cpu(),
        )
        au.write_complex_to_pdbs(
            bb_traj,
            os.path.join(sample_dir, f'sample_{sample_id}'),
            is_na_residue_mask=diffuse_mask.detach().cpu(),
        )

        if base_frame_out is not None and getattr(self._infer_cfg, 'save_base_frames', False):
            base_rot, base_trans = base_frame_out
            torch.save(
                {
                    'base_rot': base_rot[0].detach().cpu(),
                    'base_trans': base_trans[0].detach().cpu(),
                    'sample_id': sample_id,
                    'sample_length': sample_length,
                },
                os.path.join(sample_dir, f'na_sample_{sample_id}_base_frame.pt'),
            )
