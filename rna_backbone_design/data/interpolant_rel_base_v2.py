"""
InterpolantRelBaseV2: consistent relative-base flow matching for RNA co-design.

Fixes over InterpolantRelBase:
  1. The latent state that is corrupted, predicted, and ODE-integrated is
     always the relative base frame T_rel = T_bb^{-1} * T_base.
  2. Relative-frame translation corruption uses OT, matching the backbone
     translation corruption path.
  3. Base-frame self-conditioning is used consistently in both training and
     sampling via absolute base-frame reconstructions from the relative state.
"""

import copy
import torch

from rna_backbone_design.data.interpolant import (
    Interpolant,
    _centered_gaussian,
    _uniform_so3,
)
from rna_backbone_design.data import utils as du
from rna_backbone_design.data import all_atom as rna_all_atom
from rna_backbone_design.models.base_anchor_projection import (
    default_local_c1,
    project_base_translations,
)


def _compose_bb_rel(bb_rot, bb_trans, rel_rot, rel_trans):
    """Compose absolute base frame from backbone and relative frame."""
    base_rot = torch.matmul(bb_rot, rel_rot)
    base_trans = bb_trans + torch.einsum('...ij,...j->...i', bb_rot, rel_trans)
    return base_rot, base_trans


def _decompose_to_rel(bb_rot, bb_trans, base_rot, base_trans):
    """Convert absolute backbone/base frames to relative base frame."""
    bb_rot_t = bb_rot.transpose(-1, -2)
    rel_rot = torch.matmul(bb_rot_t, base_rot)
    rel_trans = torch.einsum('...ij,...j->...i', bb_rot_t, base_trans - bb_trans)
    return rel_rot, rel_trans


class InterpolantRelBaseV2(Interpolant):
    """
    Single-timescale flow on:
      - backbone absolute frame T_bb
      - relative base frame T_rel
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self._use_two_timestep = getattr(cfg, 'use_two_timestep', False)
        self._alpha = getattr(cfg, 'alpha', 0.5)
        self._anchor_proj_cfg = getattr(cfg, 'anchor_projection', None)
        self._anchor_local_c1 = None

    def _anchor_projection_enabled(self) -> bool:
        return bool(
            self._anchor_proj_cfg is not None
            and getattr(self._anchor_proj_cfg, "enabled", False)
        )

    def _anchor_keep_mask(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self._anchor_proj_cfg is None:
            keep_axes = [0.0, 0.0, 0.0]
        else:
            keep_axes = getattr(
                self._anchor_proj_cfg,
                "keep_translation_axes",
                [0.0, 0.0, 0.0],
            )
        keep_tensor = torch.tensor(keep_axes, device=device, dtype=dtype)
        if keep_tensor.shape != (3,):
            raise ValueError(
                "anchor_projection.keep_translation_axes must be length-3, "
                f"got shape {tuple(keep_tensor.shape)}"
            )
        return keep_tensor

    def _anchor_local_c1_tensor(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self._anchor_local_c1 is None:
            base_type = getattr(self._anchor_proj_cfg, "base_type", "MEAN")
            c1_anchor_distance = float(
                getattr(self._anchor_proj_cfg, "c1_anchor_distance", 1.472)
            )
            self._anchor_local_c1 = default_local_c1(base_type, c1_anchor_distance)
        return self._anchor_local_c1.to(device=device, dtype=dtype)

    def _maybe_project_model_out(self, batch: dict, model_out: dict) -> dict:
        if not self._anchor_projection_enabled():
            return model_out
        required_keys = [
            "pred_trans",
            "pred_rotmats",
            "pred_torsions",
            "pred_rel_rot",
            "pred_rel_trans",
            "pred_base_rot",
            "pred_base_trans",
        ]
        if any(key not in model_out for key in required_keys):
            return model_out

        base_mask = batch.get("base_frame_mask", batch["res_mask"]).float() * batch["res_mask"].float()
        projected = project_base_translations(
            pred_trans=model_out["pred_trans"],
            pred_rotmats=model_out["pred_rotmats"],
            pred_torsions=model_out["pred_torsions"],
            pred_rel_rot=model_out["pred_rel_rot"],
            pred_rel_trans=model_out["pred_rel_trans"],
            pred_base_rot=model_out["pred_base_rot"],
            pred_base_trans=model_out["pred_base_trans"],
            local_c1=self._anchor_local_c1_tensor(
                model_out["pred_trans"].device,
                model_out["pred_trans"].dtype,
            ),
            alpha=float(getattr(self._anchor_proj_cfg, "alpha", 0.0)),
            keep_mask=self._anchor_keep_mask(
                model_out["pred_trans"].device,
                model_out["pred_trans"].dtype,
            ),
            base_mask=base_mask,
        )
        model_out = dict(model_out)
        model_out.update(projected)
        return model_out

    def _step_noise(self, num_batch, num_res, scale, d_t):
        """Sample zero-mean Gaussian translation noise for stochastic Euler steps."""
        if scale <= 0.0 or d_t <= 0.0:
            return None
        return _centered_gaussian(num_batch, num_res, self._device) * du.NM_TO_ANG_SCALE * scale * (d_t ** 0.5)

    def _base_t(self, t):
        """Backbone time -> relative-base time."""
        if not self._use_two_timestep:
            return t
        t_base = (t - self._alpha) / (1.0 - self._alpha)
        return torch.clamp(t_base, 0.0, 1.0)

    def _frame_mask(self, batch, res_mask):
        base_mask = batch.get('base_frame_mask', None)
        if base_mask is None:
            return res_mask.float()
        return res_mask.float() * base_mask.float()

    def _safe_batch_ot_rel_trans(self, rel_trans_0, rel_trans_1, frame_mask):
        """
        Apply OT only to samples that have at least one valid relative-base entry.

        The base-frame mask can occasionally be all zeros for a sample. In that case
        the inherited `_batch_ot` would build an infeasible cost matrix because the
        per-pair denominator becomes zero. Those samples do not carry usable
        relative-frame supervision anyway, so we simply skip OT for them and keep
        their Gaussian noise.
        """
        valid = frame_mask.sum(dim=-1) > 0
        if valid.all():
            return self._batch_ot(rel_trans_0, rel_trans_1, frame_mask)

        rel_trans_0_out = rel_trans_0.clone()
        if valid.any():
            rel_trans_0_out[valid] = self._batch_ot(
                rel_trans_0[valid],
                rel_trans_1[valid],
                frame_mask[valid],
            )
        return rel_trans_0_out

    def corrupt_batch(self, batch):
        noisy_batch = copy.deepcopy(batch)

        trans_1 = batch['trans_1']
        rotmats_1 = batch['rotmats_1']
        res_mask = batch['res_mask']
        num_batch, num_res = res_mask.shape

        t = self.sample_t(num_batch)[:, None]
        t_base = self._base_t(t)
        noisy_batch['t'] = t
        noisy_batch['t_base'] = t_base

        trans_t = self._corrupt_trans(trans_1, t, res_mask)
        rotmats_t = self._corrupt_rotmats(rotmats_1, t, res_mask)
        noisy_batch['trans_t'] = trans_t
        noisy_batch['rotmats_t'] = rotmats_t

        if 'base_frame_rot_1' in batch and 'base_frame_trans_1' in batch:
            base_rot_1 = batch['base_frame_rot_1']
            base_trans_1 = batch['base_frame_trans_1']
            frame_mask = self._frame_mask(batch, res_mask)

            rel_rot_1, rel_trans_1 = _decompose_to_rel(
                rotmats_1, trans_1, base_rot_1, base_trans_1
            )

            rel_rot_1 = rel_rot_1 * frame_mask[..., None, None] + (
                torch.eye(3, device=self._device)[None, None]
                * (1.0 - frame_mask[..., None, None])
            )
            rel_trans_1 = rel_trans_1 * frame_mask[..., None]

            rel_trans_0 = _centered_gaussian(num_batch, num_res, self._device) * du.NM_TO_ANG_SCALE
            rel_trans_0 = self._safe_batch_ot_rel_trans(rel_trans_0, rel_trans_1, frame_mask)
            rel_trans_t = (1.0 - t_base[..., None]) * rel_trans_0 + t_base[..., None] * rel_trans_1
            rel_trans_t = rel_trans_t * frame_mask[..., None]

            rel_rot_t = self._corrupt_rotmats(rel_rot_1, t_base, frame_mask)
            base_rot_t, base_trans_t = _compose_bb_rel(
                rotmats_t, trans_t, rel_rot_t, rel_trans_t
            )

            noisy_batch['rel_frame_rot_t'] = rel_rot_t
            noisy_batch['rel_frame_trans_t'] = rel_trans_t
            noisy_batch['rel_frame_rot_1'] = rel_rot_1
            noisy_batch['rel_frame_trans_1'] = rel_trans_1
            noisy_batch['base_frame_rot_t'] = base_rot_t
            noisy_batch['base_frame_trans_t'] = base_trans_t
            noisy_batch['base_frame_rot_1'] = base_rot_1
            noisy_batch['base_frame_trans_1'] = base_trans_1
            if 'base_frame_mask' in batch:
                noisy_batch['base_frame_mask'] = batch['base_frame_mask']

        if 'seq_1' in batch:
            noisy_batch['seq_1'] = batch['seq_1']

        return noisy_batch

    def sample(self, num_batch, num_res, model):
        device = self._device
        res_mask = torch.ones(num_batch, num_res, device=device)
        trans_step_noise_scale = float(
            getattr(self._sample_cfg, 'trans_step_noise_scale', 0.0)
        )
        rel_trans_step_noise_scale = float(
            getattr(self._sample_cfg, 'rel_trans_step_noise_scale', 0.0)
        )

        trans_0 = _centered_gaussian(num_batch, num_res, device) * du.NM_TO_ANG_SCALE
        rotmats_0 = _uniform_so3(num_batch, num_res, device)
        rel_rot_0 = _uniform_so3(num_batch, num_res, device)
        rel_trans_0 = _centered_gaussian(num_batch, num_res, device) * du.NM_TO_ANG_SCALE

        batch = {'res_mask': res_mask}

        ts = torch.linspace(self._cfg.min_t, 1.0, self._sample_cfg.num_timesteps)
        t_1 = ts[0]

        prot_traj = [(trans_0, rotmats_0)]
        rel_frame_traj = [(rel_trans_0, rel_rot_0)]
        clean_traj = []

        for t_2 in ts[1:]:
            trans_t_1, rotmats_t_1 = prot_traj[-1]
            rel_trans_t_1, rel_rot_t_1 = rel_frame_traj[-1]
            t_base_1 = float(self._base_t(torch.tensor(float(t_1))).item())
            t_base_2 = float(self._base_t(torch.tensor(float(t_2))).item())
            d_t_base = t_base_2 - t_base_1

            base_rot_abs, base_trans_abs = _compose_bb_rel(
                rotmats_t_1, trans_t_1, rel_rot_t_1, rel_trans_t_1
            )

            batch['trans_t'] = trans_t_1
            batch['rotmats_t'] = rotmats_t_1
            batch['rel_frame_rot_t'] = rel_rot_t_1
            batch['rel_frame_trans_t'] = rel_trans_t_1
            batch['base_frame_rot_t'] = base_rot_abs
            batch['base_frame_trans_t'] = base_trans_abs
            batch['t'] = torch.full((num_batch, 1), t_1, device=device)
            batch['t_base'] = torch.full((num_batch, 1), t_base_1, device=device)

            with torch.no_grad():
                model_out = model(batch)
            if getattr(self._anchor_proj_cfg, "apply_every_step", True):
                model_out = self._maybe_project_model_out(batch, model_out)

            pred_trans_1 = model_out['pred_trans']
            pred_rotmats_1 = model_out['pred_rotmats']
            pred_rel_rot_1 = model_out['pred_rel_rot']
            pred_rel_trans_1 = model_out['pred_rel_trans']
            pred_base_rot_1 = model_out['pred_base_rot']
            pred_base_trans_1 = model_out['pred_base_trans']

            clean_traj.append((pred_trans_1.detach().cpu(), pred_rotmats_1.detach().cpu()))

            if self._cfg.self_condition:
                batch['trans_sc'] = pred_trans_1
                if d_t_base > 1e-8:
                    batch['base_rot_sc'] = pred_base_rot_1
                    batch['base_trans_sc'] = pred_base_trans_1
                else:
                    batch.pop('base_rot_sc', None)
                    batch.pop('base_trans_sc', None)

            d_t = t_2 - t_1

            trans_t_2 = self._trans_euler_step(d_t, t_1, pred_trans_1, trans_t_1)
            trans_noise = self._step_noise(
                num_batch, num_res, trans_step_noise_scale, float(d_t)
            )
            if trans_noise is not None:
                trans_t_2 = trans_t_2 + trans_noise
            rotmats_t_2 = self._rots_euler_step(d_t, t_1, pred_rotmats_1, rotmats_t_1)
            prot_traj.append((trans_t_2, rotmats_t_2))

            if d_t_base > 1e-8:
                rel_trans_t_2 = self._trans_euler_step(
                    d_t_base, t_base_1, pred_rel_trans_1, rel_trans_t_1
                )
                rel_trans_noise = self._step_noise(
                    num_batch, num_res, rel_trans_step_noise_scale, d_t_base
                )
                if rel_trans_noise is not None:
                    rel_trans_t_2 = rel_trans_t_2 + rel_trans_noise
                rel_rot_t_2 = self._rots_euler_step(
                    d_t_base, t_base_1, pred_rel_rot_1, rel_rot_t_1
                )
            else:
                rel_trans_t_2 = rel_trans_t_1
                rel_rot_t_2 = rel_rot_t_1
            rel_frame_traj.append((rel_trans_t_2, rel_rot_t_2))

            t_1 = t_2

        trans_t_1, rotmats_t_1 = prot_traj[-1]
        rel_trans_t_1, rel_rot_t_1 = rel_frame_traj[-1]
        base_rot_abs, base_trans_abs = _compose_bb_rel(
            rotmats_t_1, trans_t_1, rel_rot_t_1, rel_trans_t_1
        )

        batch['trans_t'] = trans_t_1
        batch['rotmats_t'] = rotmats_t_1
        batch['rel_frame_rot_t'] = rel_rot_t_1
        batch['rel_frame_trans_t'] = rel_trans_t_1
        batch['base_frame_rot_t'] = base_rot_abs
        batch['base_frame_trans_t'] = base_trans_abs
        batch['t'] = torch.ones((num_batch, 1), device=device)
        batch['t_base'] = self._base_t(batch['t'])

        with torch.no_grad():
            model_out = model(batch)
        if getattr(self._anchor_proj_cfg, "apply_final_output", True):
            model_out = self._maybe_project_model_out(batch, model_out)

        pred_trans_1 = model_out['pred_trans']
        pred_rotmats_1 = model_out['pred_rotmats']
        pred_torsions_1 = model_out['pred_torsions']
        pred_base_rot_1 = model_out.get('pred_base_rot', None)
        pred_base_trans_1 = model_out.get('pred_base_trans', None)
        pred_seq_logits = model_out.get('pred_seq_logits', None)

        clean_traj.append((pred_trans_1.detach().cpu(), pred_rotmats_1.detach().cpu()))
        prot_traj.append((pred_trans_1, pred_rotmats_1))

        is_na_mask = torch.ones(num_batch, num_res, device=device).bool()
        atom37_traj_rna = rna_all_atom.transrot_to_atom37_rna(
            prot_traj, is_na_mask, pred_torsions_1
        )
        clean_atom37_traj_rna = rna_all_atom.transrot_to_atom37_rna(
            prot_traj, is_na_mask, pred_torsions_1
        )

        base_frame_out = None
        if pred_base_rot_1 is not None and pred_base_trans_1 is not None:
            base_frame_out = (
                pred_base_rot_1.detach().cpu(),
                pred_base_trans_1.detach().cpu(),
            )

        return atom37_traj_rna, clean_atom37_traj_rna, clean_traj, base_frame_out, pred_seq_logits
