from __future__ import annotations
from dataclasses import dataclass
import torch

ATOM_INDEX = {
    "C1'": 0,
    "C2'": 1,
    "C3'": 2,
    "C4'": 3,
    "C5'": 4,
    "O5'": 5,
    "O4'": 6,
    "O3'": 7,
    "O2'": 8,
    "P": 9,
    "OP1": 10,
    "OP2": 11,
}


@dataclass(frozen=True)
class BackboneSuiteTargets:
    d_c5_o5: float = 1.424
    d_o3_p: float = 1.6061411039830418
    d_p_o5: float = 1.5925235388530503
    d_p_op: float = 1.485
    a_c4_c5_o5_deg: float = 111.5
    a_c3_o3_p_deg: float = 120.04175725146243
    a_c5_o5_p_deg: float = 120.80301719581956


def _safe_normalize(x: torch.Tensor, eps: float = 1e-08) -> torch.Tensor:
    return x / torch.linalg.norm(x, dim=-1, keepdim=True).clamp(min=eps)


def _fallback_perpendicular(axis: torch.Tensor) -> torch.Tensor:
    ex = torch.zeros_like(axis)
    ex[..., 0] = 1.0
    ey = torch.zeros_like(axis)
    ey[..., 1] = 1.0
    use_ex = (axis[..., 0].abs() < 0.9).unsqueeze(-1)
    ref = torch.where(use_ex, ex, ey)
    perp = torch.cross(axis, ref, dim=-1)
    return _safe_normalize(perp)


def _cone_project_direction(
    current_dir: torch.Tensor, axis_dir: torch.Tensor, angle_rad: torch.Tensor
) -> torch.Tensor:
    axis_dir = _safe_normalize(axis_dir)
    current_dir = _safe_normalize(current_dir)
    parallel = torch.sum(current_dir * axis_dir, dim=-1, keepdim=True) * axis_dir
    perp = current_dir - parallel
    perp_norm = torch.linalg.norm(perp, dim=-1, keepdim=True)
    perp_hat = torch.where(
        perp_norm > 1e-06,
        perp / perp_norm.clamp(min=1e-08),
        _fallback_perpendicular(axis_dir),
    )
    return torch.cos(angle_rad) * axis_dir + torch.sin(angle_rad) * perp_hat


def _build_frame(primary: torch.Tensor, secondary: torch.Tensor) -> torch.Tensor:
    e1 = _safe_normalize(primary)
    secondary_ortho = secondary - torch.sum(secondary * e1, dim=-1, keepdim=True) * e1
    secondary_norm = torch.linalg.norm(secondary_ortho, dim=-1, keepdim=True)
    e2 = torch.where(
        secondary_norm > 1e-06,
        secondary_ortho / secondary_norm.clamp(min=1e-08),
        _fallback_perpendicular(e1),
    )
    e3 = _safe_normalize(torch.cross(e1, e2, dim=-1))
    e2 = _safe_normalize(torch.cross(e3, e1, dim=-1))
    return torch.stack([e1, e2, e3], dim=-1)


def _transport_offsets(
    offsets: torch.Tensor, src_frame: torch.Tensor, dst_frame: torch.Tensor
) -> torch.Tensor:
    local = torch.einsum("...ji,...kj->...ki", src_frame, offsets)
    return torch.einsum("...ij,...kj->...ki", dst_frame, local)


def project_backbone_suite_atom37(
    atom37: torch.Tensor,
    *,
    strength: float = 1.0,
    blend_prev: float = 0.5,
    project_o5: bool = True,
    project_op_atoms: bool = True,
    targets: BackboneSuiteTargets | None = None,
    return_diagnostics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """
    Project each adjacent RNA backbone suite onto a broader local manifold.

    This is intentionally more comprehensive than the earlier phosphodiester
    projector:
      - first regularize `C4'-C5'-O5'`,
      - then project `O3'-P-O5'`,
      - finally rotate / rescale `OP1/OP2` with the projected phosphate frame.

    The projection preserves torsion-like azimuthal choices from the raw model,
    but pulls the local sugar-phosphate-sugar geometry back toward chemically
    plausible bond lengths / bond angles.
    """
    if targets is None:
        targets = BackboneSuiteTargets()
    squeeze = False
    if atom37.ndim == 3:
        atom37 = atom37.unsqueeze(0)
        squeeze = True
    if atom37.ndim != 4 or atom37.shape[-1] != 3:
        raise ValueError(f"Expected [B, N, A, 3] or [N, A, 3], got {atom37.shape}")
    out = atom37.clone()
    if out.shape[1] < 2:
        if squeeze:
            out = out.squeeze(0)
        if return_diagnostics:
            return (
                out,
                {
                    "num_projected_pairs": 0.0,
                    "mean_o5_shift": 0.0,
                    "mean_p_shift": 0.0,
                    "mean_op_shift": 0.0,
                },
            )
        return out
    strength_t = torch.as_tensor(float(strength), dtype=out.dtype, device=out.device)
    blend_prev_t = torch.as_tensor(
        float(blend_prev), dtype=out.dtype, device=out.device
    )
    angle_c4_c5_o5 = torch.deg2rad(out.new_tensor(targets.a_c4_c5_o5_deg))
    angle_c3_o3_p = torch.deg2rad(out.new_tensor(targets.a_c3_o3_p_deg))
    angle_c5_o5_p = torch.deg2rad(out.new_tensor(targets.a_c5_o5_p_deg))
    c3_prev = out[:, :-1, ATOM_INDEX["C3'"]]
    o3_prev = out[:, :-1, ATOM_INDEX["O3'"]]
    c4_next = out[:, 1:, ATOM_INDEX["C4'"]]
    c5_next = out[:, 1:, ATOM_INDEX["C5'"]]
    o5_raw = out[:, 1:, ATOM_INDEX["O5'"]]
    p_raw = out[:, 1:, ATOM_INDEX["P"]]
    op1_raw = out[:, 1:, ATOM_INDEX["OP1"]]
    op2_raw = out[:, 1:, ATOM_INDEX["OP2"]]
    valid_suite = (
        (torch.linalg.norm(c3_prev, dim=-1) > 1e-06)
        & (torch.linalg.norm(o3_prev, dim=-1) > 1e-06)
        & (torch.linalg.norm(c4_next, dim=-1) > 1e-06)
        & (torch.linalg.norm(c5_next, dim=-1) > 1e-06)
        & (torch.linalg.norm(o5_raw, dim=-1) > 1e-06)
        & (torch.linalg.norm(p_raw, dim=-1) > 1e-06)
    )
    c5_axis = _safe_normalize(c4_next - c5_next)
    o5_dir_raw = _safe_normalize(o5_raw - c5_next)
    o5_dir_proj = _cone_project_direction(o5_dir_raw, c5_axis, angle_c4_c5_o5)
    o5_target = c5_next + targets.d_c5_o5 * o5_dir_proj
    o5_mask = (
        valid_suite if project_o5 else torch.zeros_like(valid_suite, dtype=torch.bool)
    )
    o5_new = torch.where(
        o5_mask.unsqueeze(-1),
        (1.0 - strength_t) * o5_raw + strength_t * o5_target,
        o5_raw,
    )
    prev_axis = _safe_normalize(c3_prev - o3_prev)
    next_axis = _safe_normalize(c5_next - o5_new)
    prev_dir_raw = _safe_normalize(p_raw - o3_prev)
    next_dir_raw = _safe_normalize(p_raw - o5_raw)
    prev_dir_proj = _cone_project_direction(prev_dir_raw, prev_axis, angle_c3_o3_p)
    next_dir_proj = _cone_project_direction(next_dir_raw, next_axis, angle_c5_o5_p)
    p_from_prev = o3_prev + targets.d_o3_p * prev_dir_proj
    p_from_next = o5_new + targets.d_p_o5 * next_dir_proj
    p_target = blend_prev_t * p_from_prev + (1.0 - blend_prev_t) * p_from_next
    p_new = torch.where(
        valid_suite.unsqueeze(-1),
        (1.0 - strength_t) * p_raw + strength_t * p_target,
        p_raw,
    )
    out[:, 1:, ATOM_INDEX["O5'"]] = o5_new
    out[:, 1:, ATOM_INDEX["P"]] = p_new
    op_shift = torch.zeros_like(valid_suite, dtype=out.dtype)
    if project_op_atoms:
        src_frame = _build_frame(o3_prev - p_raw, o5_raw - p_raw)
        dst_frame = _build_frame(o3_prev - p_new, o5_new - p_new)
        raw_offsets = torch.stack([op1_raw - p_raw, op2_raw - p_raw], dim=-2)
        moved_offsets = _transport_offsets(raw_offsets, src_frame, dst_frame)
        moved_offsets = _safe_normalize(moved_offsets) * targets.d_p_op
        op_valid = (
            valid_suite
            & (torch.linalg.norm(op1_raw, dim=-1) > 1e-06)
            & (torch.linalg.norm(op2_raw, dim=-1) > 1e-06)
        )
        op_target = p_new.unsqueeze(-2) + moved_offsets
        op_current = torch.stack([op1_raw, op2_raw], dim=-2)
        op_new = torch.where(
            op_valid.unsqueeze(-1).unsqueeze(-1),
            (1.0 - strength_t) * op_current + strength_t * op_target,
            op_current,
        )
        out[:, 1:, ATOM_INDEX["OP1"]] = op_new[..., 0, :]
        out[:, 1:, ATOM_INDEX["OP2"]] = op_new[..., 1, :]
        op_shift = torch.linalg.norm(op_new - op_current, dim=-1).mean(dim=-1)
    if squeeze:
        out = out.squeeze(0)
    if not return_diagnostics:
        return out
    num = valid_suite.sum().item()
    diagnostics = {
        "num_projected_pairs": float(num),
        "mean_o5_shift": float(
            (torch.linalg.norm(o5_new - o5_raw, dim=-1) * valid_suite).sum().item()
            / max(num, 1)
        ),
        "mean_p_shift": float(
            (torch.linalg.norm(p_new - p_raw, dim=-1) * valid_suite).sum().item()
            / max(num, 1)
        ),
        "mean_op_shift": float((op_shift * valid_suite).sum().item() / max(num, 1)),
    }
    return (out, diagnostics)
