"""DuplexFlow losses, training procedure, monitoring and coordinate export."""

import logging
import os
import random
import time
import numpy as np
import pandas as pd
import torch
import wandb
from omegaconf import OmegaConf
from pytorch_lightning import LightningModule
from pytorch_lightning.loggers.wandb import WandbLogger
from duplexflow.model import DuplexFlow
from duplexflow.flow import DualFrameFlow
from duplexflow.evaluation import geometry as metrics
from duplexflow.data import pdb_io as au
from duplexflow.data import tensor_utils as du
from duplexflow.data import nucleotide_constants
from duplexflow.geometry import rotations as so3_utils
from duplexflow.data import atom_reconstruction as rna_all_atom
from duplexflow.layers import features as mu
from duplexflow.losses import compute_steric_repulsion_loss
from duplexflow.projection import project_backbone_suite_atom37


def _residue_ids(num_res: int, repeats: int, device: torch.device) -> torch.Tensor:
    return torch.arange(num_res, device=device).repeat_interleave(repeats)


def _pair_mask(mask_a, mask_b, res_ids_a=None, res_ids_b=None, exclude_same_res=False):
    mask = mask_a.float()[:, :, None] * mask_b.float()[:, None, :]
    if exclude_same_res:
        if res_ids_a is None or res_ids_b is None:
            raise ValueError("residue ids are required when exclude_same_res=True")
        keep = (res_ids_a[:, None] != res_ids_b[None, :]).to(mask.dtype)
        mask = mask * keep[None]
    return mask


def _masked_pair_dist_mse(
    pred_a,
    pred_b,
    gt_a,
    gt_b,
    mask_a,
    mask_b,
    res_ids_a=None,
    res_ids_b=None,
    exclude_same_res=False,
):
    pair_mask = _pair_mask(mask_a, mask_b, res_ids_a, res_ids_b, exclude_same_res)
    pred_dist = torch.linalg.norm(pred_a[:, :, None, :] - pred_b[:, None, :, :], dim=-1)
    gt_dist = torch.linalg.norm(gt_a[:, :, None, :] - gt_b[:, None, :, :], dim=-1)
    denom = pair_mask.sum(dim=(1, 2)).clamp(min=1.0)
    return ((pred_dist - gt_dist) ** 2 * pair_mask).sum(dim=(1, 2)) / denom


def _masked_repulsion(
    pts_a,
    pts_b,
    mask_a,
    mask_b,
    min_distance,
    res_ids_a=None,
    res_ids_b=None,
    exclude_same_res=False,
):
    pair_mask = _pair_mask(mask_a, mask_b, res_ids_a, res_ids_b, exclude_same_res)
    dist = torch.linalg.norm(pts_a[:, :, None, :] - pts_b[:, None, :, :], dim=-1)
    overlap = torch.clamp(float(min_distance) - dist, min=0.0) ** 2
    denom = pair_mask.sum(dim=(1, 2)).clamp(min=1.0)
    return (overlap * pair_mask).sum(dim=(1, 2)) / denom


class DuplexFlowModule(LightningModule):
    def __init__(self, cfg, folding_cfg=None):
        super().__init__()
        self._print_logger = logging.getLogger(__name__)
        self._exp_cfg = cfg.experiment
        self._model_cfg = cfg.model
        self._interpolant_cfg = cfg.interpolant
        OmegaConf.set_struct(cfg.model, False)
        cfg.model.use_two_timestep = getattr(cfg.interpolant, "use_two_timestep", False)
        cfg.model.alpha = getattr(cfg.interpolant, "alpha", 0.5)
        OmegaConf.set_struct(cfg.model, True)
        self.model = DuplexFlow(cfg.model)
        self.interpolant = DualFrameFlow(cfg.interpolant)
        self._sample_write_dir = self._exp_cfg.checkpointer.dirpath
        os.makedirs(self._sample_write_dir, exist_ok=True)
        self.validation_epoch_metrics = []
        self.validation_epoch_samples = []
        self.save_hyperparameters()

    def on_train_start(self):
        self._epoch_start_time = time.time()

    def on_train_epoch_end(self):
        epoch_time = (time.time() - self._epoch_start_time) / 60.0
        self.log(
            "train/epoch_time_minutes",
            epoch_time,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
        )
        self._epoch_start_time = time.time()

    def validation_step(self, batch, batch_idx):
        """
        Generates samples and computes (average) local structural metrics
        such as C4'-C4' distances, steric clashes, gyration radius.
        """
        res_mask = batch["res_mask"]
        is_na_residue_mask = batch["is_na_residue_mask"].bool()
        self.interpolant.set_device(res_mask.device)
        num_batch = res_mask.shape[0]
        num_res = is_na_residue_mask.sum(dim=-1).max().item()
        samples = self.interpolant.sample(num_batch, num_res, self.model)[0][-1].numpy()
        batch_metrics = []
        for i in range(num_batch):
            final_pos = samples[i]
            saved_rna_path = au.write_complex_to_pdbs(
                final_pos,
                os.path.join(
                    self._sample_write_dir,
                    f"sample_{i}_idx_{batch_idx}_len_{num_res}.pdb",
                ),
                is_na_residue_mask=is_na_residue_mask.detach().cpu().numpy()[i],
            )
            if isinstance(self.logger, WandbLogger):
                self.validation_epoch_samples.append(
                    [saved_rna_path, self.global_step, wandb.Molecule(saved_rna_path)]
                )
            c4_idx = nucleotide_constants.atom_order["C4'"]
            rna_c4_c4_matrics = metrics.calc_rna_c4_c4_metrics(final_pos[:, c4_idx])
            batch_metrics.append(rna_c4_c4_matrics)
        batch_metrics = pd.DataFrame(batch_metrics)
        self.validation_epoch_metrics.append(batch_metrics)

    def on_validation_epoch_end(self):
        if len(self.validation_epoch_samples) > 0:
            self.logger.log_table(
                key="valid/samples",
                columns=["sample_path", "global_step", "RNA"],
                data=self.validation_epoch_samples,
            )
            self.validation_epoch_samples.clear()
        val_epoch_metrics = pd.concat(self.validation_epoch_metrics)
        for metric_name, metric_val in val_epoch_metrics.mean().to_dict().items():
            self._log_scalar(
                f"valid/{metric_name}",
                metric_val,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                batch_size=len(val_epoch_metrics),
            )
        self.validation_epoch_metrics.clear()

    def _log_scalar(
        self,
        key,
        value,
        on_step=True,
        on_epoch=False,
        prog_bar=True,
        batch_size=None,
        sync_dist=False,
        rank_zero_only=True,
    ):
        if sync_dist and rank_zero_only:
            raise ValueError("Unable to sync dist when rank_zero_only=True")
        self.log(
            key,
            value,
            on_step=on_step,
            on_epoch=on_epoch,
            prog_bar=prog_bar,
            batch_size=batch_size,
            sync_dist=sync_dist,
            rank_zero_only=rank_zero_only,
        )

    def configure_optimizers(self):
        return torch.optim.AdamW(
            params=self.model.parameters(), **self._exp_cfg.optimizer
        )

    def extra_geometry_losses(
        self,
        *,
        training_cfg,
        noisy_batch,
        model_output,
        pred_atom37,
        gt_atom37,
        loss_mask_f,
        norm_scale,
    ):
        """Optional extension point for variants with additional geometry losses."""
        return {}

    def model_step(self, noisy_batch):
        training_cfg = self._exp_cfg.training
        loss_mask = noisy_batch["res_mask"]
        if training_cfg.min_plddt_mask is not None:
            plddt_mask = noisy_batch["res_plddt"] > training_cfg.min_plddt_mask
            loss_mask = loss_mask * plddt_mask
        num_batch, num_res = loss_mask.shape
        loss_mask_f = loss_mask.float()
        tors_start, tors_end = (0, 8)
        num_torsions = tors_end - tors_start
        if training_cfg.num_non_frame_atoms == 3:
            bb_idx = [2, 3, 6, 0, 7, 9]
        elif training_cfg.num_non_frame_atoms == 7:
            bb_idx = [2, 3, 6, 0, 4, 7, 9, 10, 11, 12]
        else:
            bb_idx = [2, 3, 6]
        n_bb = len(bb_idx)
        gt_trans_1 = noisy_batch["trans_1"]
        gt_rotmats_1 = noisy_batch["rotmats_1"]
        gt_torsions_1 = noisy_batch["torsion_angles_sin_cos"][
            :, :, tors_start:tors_end, :
        ].reshape(num_batch, num_res, num_torsions * 2)
        rotmats_t = noisy_batch["rotmats_t"]
        gt_rot_vf = so3_utils.calc_rot_vf(rotmats_t, gt_rotmats_1.float())
        all_na_mask = torch.ones(
            num_batch, num_res, dtype=torch.bool, device=loss_mask.device
        )
        gt_atom37 = rna_all_atom.to_atom37_rna(
            gt_trans_1, gt_rotmats_1, all_na_mask, torsions=gt_torsions_1
        )
        gt_bb_atoms = gt_atom37[:, :, bb_idx]
        t = noisy_batch["t"]
        norm_scale = 1 - torch.min(
            t[..., None], torch.tensor(training_cfg.t_normalize_clip, device=t.device)
        )
        model_output = self.model(noisy_batch)
        pred_trans_1 = model_output["pred_trans"]
        pred_rotmats_1 = model_output["pred_rotmats"]
        pred_torsions_1 = model_output["pred_torsions"].reshape(
            num_batch, num_res, num_torsions * 2
        )
        pred_rots_vf = so3_utils.calc_rot_vf(rotmats_t, pred_rotmats_1)
        pred_atom37 = rna_all_atom.to_atom37_rna(
            pred_trans_1, pred_rotmats_1, all_na_mask, torsions=pred_torsions_1
        )
        pred_atom37 = self.project_pred_atom37(
            pred_atom37,
            loss_mask_f=loss_mask_f,
            noisy_batch=noisy_batch,
            model_output=model_output,
        )
        pred_bb_atoms = pred_atom37[:, :, bb_idx]
        scale = training_cfg.bb_atom_scale / norm_scale[..., None]
        gt_bb_atoms_s = gt_bb_atoms * scale
        pred_bb_atoms_s = pred_bb_atoms * scale
        denom_bb = loss_mask_f.sum(dim=-1).clamp(min=1.0) * n_bb
        bb_atom_loss = (
            torch.sum(
                (gt_bb_atoms_s - pred_bb_atoms_s) ** 2 * loss_mask_f[..., None, None],
                dim=(-1, -2, -3),
            )
            / denom_bb
        )
        trans_err = (gt_trans_1 - pred_trans_1) / norm_scale * training_cfg.trans_scale
        denom_vf = loss_mask_f.sum(dim=-1).clamp(min=1.0) * 3
        trans_loss = (
            training_cfg.translation_loss_weight
            * torch.sum(trans_err**2 * loss_mask_f[..., None], dim=(-1, -2))
            / denom_vf
        )
        rots_vf_err = (gt_rot_vf - pred_rots_vf) / norm_scale
        rots_vf_loss = (
            training_cfg.rotation_loss_weights
            * torch.sum(rots_vf_err**2 * loss_mask_f[..., None], dim=(-1, -2))
            / denom_vf
        )
        flat_mask = torch.tile(loss_mask_f[:, :, None], (1, 1, n_bb)).reshape(
            num_batch, num_res * n_bb
        )
        pair_mask = flat_mask[..., None] * flat_mask[:, None, :]
        exact_self = torch.eye(
            num_res * n_bb, device=loss_mask.device, dtype=pair_mask.dtype
        )[None]
        pair_mask = pair_mask * (1.0 - exact_self)
        gt_flat = gt_bb_atoms_s.reshape(num_batch, num_res * n_bb, 3)
        pred_flat = pred_bb_atoms_s.reshape(num_batch, num_res * n_bb, 3)
        gt_dists = torch.linalg.norm(gt_flat[:, :, None] - gt_flat[:, None], dim=-1)
        pred_dists = torch.linalg.norm(
            pred_flat[:, :, None] - pred_flat[:, None], dim=-1
        )
        dist_mat_loss = torch.sum(
            (gt_dists - pred_dists) ** 2 * pair_mask, dim=(1, 2)
        ) / torch.sum(pair_mask, dim=(1, 2)).clamp(min=1.0)
        pred_tors = pred_torsions_1.reshape(num_batch, num_res, num_torsions, 2)
        gt_tors = gt_torsions_1.reshape(num_batch, num_res, num_torsions, 2)
        denom_tors = loss_mask_f.sum(dim=-1).clamp(min=1.0) * num_torsions
        torsion_loss = (
            training_cfg.tors_loss_scale
            * torch.sum(
                torch.linalg.norm(pred_tors - gt_tors, dim=-1) ** 2
                * loss_mask_f[..., None],
                dim=(-1, -2),
            )
            / denom_tors
        )
        if (
            "rel_frame_rot_1" in noisy_batch
            and "rel_frame_rot_t" in noisy_batch
            and (model_output.get("pred_rel_rot") is not None)
        ):
            gt_rel_rot_1 = noisy_batch["rel_frame_rot_1"]
            gt_rel_trans_1 = noisy_batch["rel_frame_trans_1"]
            rel_rot_t = noisy_batch["rel_frame_rot_t"]
            pred_rel_rot = model_output["pred_rel_rot"]
            pred_rel_trans = model_output["pred_rel_trans"]
            base_mask = noisy_batch.get("base_frame_mask", loss_mask_f).float()
            valid_mask = loss_mask_f * base_mask
            gt_rel_rot_vf = so3_utils.calc_rot_vf(rel_rot_t, gt_rel_rot_1.float())
            pred_rel_rot_vf = so3_utils.calc_rot_vf(rel_rot_t, pred_rel_rot)
            rel_rot_vf_err = (gt_rel_rot_vf - pred_rel_rot_vf) / norm_scale
            rel_trans_err = (
                (gt_rel_trans_1 - pred_rel_trans)
                / norm_scale
                * training_cfg.trans_scale
            )
            denom_rel = valid_mask.sum(dim=-1).clamp(min=1.0) * 3
            rel_rot_vf_loss = (
                torch.sum(rel_rot_vf_err**2 * valid_mask[..., None], dim=(-1, -2))
                / denom_rel
            )
            rel_trans_vf_loss = (
                torch.sum(rel_trans_err**2 * valid_mask[..., None], dim=(-1, -2))
                / denom_rel
            )
            rel_weight = getattr(
                training_cfg,
                "rel_frame_loss_weight",
                getattr(training_cfg, "base_frame_loss_weight", 1.0),
            )
            rel_frame_loss = rel_weight * (rel_rot_vf_loss + rel_trans_vf_loss)
            if getattr(self._interpolant_cfg, "use_two_timestep", False):
                rel_frame_loss = rel_frame_loss * noisy_batch["t_base"].squeeze(-1)
        else:
            base_mask = noisy_batch.get("base_frame_mask", loss_mask_f).float()
            valid_mask = loss_mask_f * base_mask
            rel_frame_loss = torch.zeros(num_batch, device=loss_mask.device)
        se3_vf_loss = trans_loss + rots_vf_loss
        t_pass = (t[:, 0] > training_cfg.aux_loss_t_pass).float()
        auxiliary_loss = (
            (bb_atom_loss + dist_mat_loss + torsion_loss)
            * t_pass
            * training_cfg.aux_loss_weight
        )
        base_pair_dist_loss = torch.zeros(num_batch, device=loss_mask.device)
        cross_pair_dist_loss = torch.zeros(num_batch, device=loss_mask.device)
        bb_anchor_repulsion_loss = torch.zeros(num_batch, device=loss_mask.device)
        base_anchor_repulsion_loss = torch.zeros(num_batch, device=loss_mask.device)
        cross_anchor_repulsion_loss = torch.zeros(num_batch, device=loss_mask.device)
        geom_steric_loss = torch.zeros(num_batch, device=loss_mask.device)
        if (
            "base_frame_trans_1" in noisy_batch
            and model_output.get("pred_base_trans") is not None
        ):
            gt_base_trans_1 = noisy_batch["base_frame_trans_1"]
            pred_base_trans = model_output["pred_base_trans"]
            pair_scale = getattr(
                training_cfg, "allpair_dist_scale", training_cfg.bb_atom_scale
            )
            point_scale = pair_scale / norm_scale
            atom_scale = pair_scale / norm_scale[..., None]
            gt_base_s = gt_base_trans_1 * point_scale
            pred_base_s = pred_base_trans * point_scale
            gt_bb_flat_s = (gt_bb_atoms * atom_scale).reshape(
                num_batch, num_res * n_bb, 3
            )
            pred_bb_flat_s = (pred_bb_atoms * atom_scale).reshape(
                num_batch, num_res * n_bb, 3
            )
            res_ids = torch.arange(num_res, device=loss_mask.device)
            bb_res_ids = _residue_ids(num_res, n_bb, loss_mask.device)
            bb_repulsion_weight = getattr(
                training_cfg, "allpair_bb_repulsion_loss_weight", 0.1
            )
            base_repulsion_weight = getattr(
                training_cfg, "allpair_base_repulsion_loss_weight", 0.1
            )
            cross_repulsion_weight = getattr(
                training_cfg, "allpair_cross_repulsion_loss_weight", 0.1
            )
            base_pair_dist_loss = _masked_pair_dist_mse(
                pred_base_s,
                pred_base_s,
                gt_base_s,
                gt_base_s,
                valid_mask,
                valid_mask,
                res_ids,
                res_ids,
                exclude_same_res=True,
            ) * getattr(training_cfg, "allpair_base_dist_loss_weight", 1.0)
            cross_pair_dist_loss = _masked_pair_dist_mse(
                pred_bb_flat_s,
                pred_base_s,
                gt_bb_flat_s,
                gt_base_s,
                flat_mask,
                valid_mask,
                bb_res_ids,
                res_ids,
                exclude_same_res=False,
            ) * getattr(training_cfg, "allpair_cross_dist_loss_weight", 1.0)
            if bb_repulsion_weight > 0.0:
                bb_anchor_repulsion_loss = (
                    _masked_repulsion(
                        pred_trans_1,
                        pred_trans_1,
                        loss_mask_f,
                        loss_mask_f,
                        getattr(training_cfg, "allpair_bb_min_distance", 3.0),
                        res_ids,
                        res_ids,
                        exclude_same_res=True,
                    )
                    * bb_repulsion_weight
                )
            if base_repulsion_weight > 0.0:
                base_anchor_repulsion_loss = (
                    _masked_repulsion(
                        pred_base_trans,
                        pred_base_trans,
                        valid_mask,
                        valid_mask,
                        getattr(training_cfg, "allpair_base_min_distance", 3.0),
                        res_ids,
                        res_ids,
                        exclude_same_res=True,
                    )
                    * base_repulsion_weight
                )
            if cross_repulsion_weight > 0.0:
                cross_anchor_repulsion_loss = (
                    _masked_repulsion(
                        pred_bb_atoms.reshape(num_batch, num_res * n_bb, 3),
                        pred_base_trans,
                        flat_mask,
                        valid_mask,
                        getattr(training_cfg, "allpair_cross_min_distance", 2.5),
                        bb_res_ids,
                        res_ids,
                        exclude_same_res=True,
                    )
                    * cross_repulsion_weight
                )
        if getattr(training_cfg, "steric_repulsion_loss_weight", 0.0) > 0.0:
            geom_steric_loss = (
                compute_steric_repulsion_loss(
                    pred_atom37,
                    loss_mask_f,
                    tolerance=getattr(training_cfg, "steric_tolerance", 0.6),
                )
                * training_cfg.steric_repulsion_loss_weight
            )
        extra_geometry_losses = self.extra_geometry_losses(
            training_cfg=training_cfg,
            noisy_batch=noisy_batch,
            model_output=model_output,
            pred_atom37=pred_atom37,
            gt_atom37=gt_atom37,
            loss_mask_f=loss_mask_f,
            norm_scale=norm_scale,
        )
        allpair_geometry_loss = (
            base_pair_dist_loss
            + cross_pair_dist_loss
            + bb_anchor_repulsion_loss
            + base_anchor_repulsion_loss
            + cross_anchor_repulsion_loss
            + geom_steric_loss
            + sum(
                extra_geometry_losses.values(),
                torch.zeros(num_batch, device=loss_mask.device),
            )
        ) * t_pass
        losses = {
            "bb_atom_loss": bb_atom_loss,
            "trans_loss": trans_loss,
            "dist_mat_loss": dist_mat_loss,
            "rots_vf_loss": rots_vf_loss,
            "se3_vf_loss": se3_vf_loss,
            "torsion_loss": torsion_loss,
            "rel_frame_loss": rel_frame_loss,
            "base_pair_dist_loss": base_pair_dist_loss * t_pass,
            "cross_pair_dist_loss": cross_pair_dist_loss * t_pass,
            "bb_anchor_repulsion_loss": bb_anchor_repulsion_loss * t_pass,
            "base_anchor_repulsion_loss": base_anchor_repulsion_loss * t_pass,
            "cross_anchor_repulsion_loss": cross_anchor_repulsion_loss * t_pass,
            "geom_steric_loss": geom_steric_loss * t_pass,
            "allpair_geometry_loss": allpair_geometry_loss,
            "auxiliary_loss": auxiliary_loss,
        }
        for name, value in extra_geometry_losses.items():
            losses[name] = value * t_pass
        for name, value in list(losses.items()):
            if torch.isnan(value).any():
                logging.getLogger(__name__).warning("NaN in %s; zeroing.", name)
                losses[name] = torch.zeros_like(value)
        return losses

    def training_step(self, batch, stage):
        step_start_time = time.time()
        self.interpolant.set_device(batch["res_mask"].device)
        noisy_batch = self.interpolant.corrupt_batch(batch)
        if self._interpolant_cfg.self_condition and random.random() > 0.5:
            with torch.no_grad():
                sc_out = self.model(noisy_batch)
                noisy_batch["trans_sc"] = sc_out["pred_trans"]
                noisy_batch["base_rot_sc"] = sc_out["pred_base_rot"]
                noisy_batch["base_trans_sc"] = sc_out["pred_base_trans"]
        batch_losses = self.model_step(noisy_batch)
        num_batch = batch_losses["bb_atom_loss"].shape[0]
        total_losses = {k: torch.mean(v) for k, v in batch_losses.items()}
        for k, v in total_losses.items():
            self._log_scalar(f"train/{k}", v, prog_bar=False, batch_size=num_batch)
        t = torch.squeeze(noisy_batch["t"])
        self._log_scalar(
            "train/t", np.mean(du.to_numpy(t)), prog_bar=False, batch_size=num_batch
        )
        for loss_name, loss_dict in batch_losses.items():
            stratified = mu.t_stratified_loss(t, loss_dict, loss_name=loss_name)
            for k, v in stratified.items():
                self._log_scalar(f"train/{k}", v, prog_bar=False, batch_size=num_batch)
        self._log_scalar(
            "train/length",
            batch["res_mask"].shape[1],
            prog_bar=False,
            batch_size=num_batch,
        )
        self._log_scalar("train/batch_size", num_batch, prog_bar=False)
        self._log_scalar("train/eps", num_batch / (time.time() - step_start_time))
        train_loss = (
            total_losses[self._exp_cfg.training.loss]
            + total_losses["auxiliary_loss"]
            + total_losses["rel_frame_loss"]
            + total_losses["allpair_geometry_loss"]
        )
        self._log_scalar("train/loss", train_loss, batch_size=num_batch)
        return train_loss

    def _suite_cfg(self):
        return getattr(self._exp_cfg.training, "suite_projection", None)

    def project_pred_atom37(
        self, pred_atom37, *, loss_mask_f, noisy_batch, model_output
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
        intp = DualFrameFlow(self._infer_cfg.interpolant)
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
        if base_frame_out is not None and getattr(
            self._infer_cfg, "save_base_frames", False
        ):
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
