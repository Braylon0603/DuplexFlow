from collections import namedtuple
from typing import Optional
import numpy as np
import torch
from einops import einsum
from einops import rearrange
from einops import reduce
from jaxtyping import Float
from loguru import logger
from torch import Tensor
from duplexflow.data import nucleotide_constants as nucleotide_constants


def exists(x: object) -> bool:
    return x is not None


def safe_divide(a: Tensor, b: Tensor, eps: float = 1e-10) -> Tensor:
    return a / (b + eps)


def safe_sqrt(x: Tensor, eps: float = 1e-10) -> Tensor:
    return torch.sqrt(x + eps)


def masked_mean(
    x: Tensor, mask: Tensor, dim: int = None, keepdim: bool = False
) -> Tensor:
    assert x.shape == mask.shape
    x_masked = x * mask
    num_valid = mask.sum(dim=dim, keepdim=keepdim)
    return safe_divide(x_masked.sum(dim=dim, keepdim=keepdim), num_valid)


def rmsd(
    x: Tensor, y: Tensor, mask: Optional[Tensor] = None, eps: float = 1e-10
) -> Tensor:
    """Compute RMSD (root mean square distance) between two sets of coordinates, with optional masking"""
    if not exists(mask):
        mask = torch.ones_like(x[..., 0])
    sq_dist = (x - y).pow(2).sum(dim=-1) * mask
    mean_sq_dist = sq_dist.sum(dim=-1) / (mask.sum(dim=-1) + eps)
    return mean_sq_dist.sqrt()


def angle_from_points(
    a: Float[Tensor, "B 3"], b: Float[Tensor, "B 3"], c: Float[Tensor, "B 3"]
) -> Float[Tensor, "B"]:
    return angle_from_vectors(b - a, b - c)


def angle_from_vectors(
    v1: Float[Tensor, "B 3"], v2: Float[Tensor, "B 3"]
) -> Float[Tensor, "B"]:
    cos_angle = torch.nn.functional.cosine_similarity(v1, v2, dim=-1)
    return torch.acos(cos_angle)


def dihedral_from_points(
    a: Float[Tensor, "B 3"],
    b: Float[Tensor, "B 3"],
    c: Float[Tensor, "B 3"],
    d: Float[Tensor, "B 3"],
) -> Float[Tensor, "B"]:
    return dihedral_from_vectors(b - a, c - b, d - c)


def dihedral_from_vectors(
    v1: Float[Tensor, "B 3"], v2: Float[Tensor, "B 3"], v3: Float[Tensor, "B 3"]
) -> Float[Tensor, "B"]:
    normalize = lambda v: torch.nn.functional.normalize(v, dim=-1)
    vector_dot = lambda v1, v2: torch.sum(v1 * v2, dim=-1)
    v1 = normalize(v1)
    v2 = normalize(v2)
    v3 = normalize(v3)
    n1 = torch.cross(v1, v2, dim=-1)
    n2 = torch.cross(v2, v3, dim=-1)
    x = vector_dot(n1, n2)
    y = vector_dot(torch.cross(n1, n2, dim=-1), v2)
    return torch.atan2(y, x)


def center_of_mass(
    x: Tensor, mask: Optional[Tensor] = None, keepdim: bool = True
) -> Float[Tensor, "B 1 3"]:
    if not exists(mask):
        mask = torch.ones_like(x[..., 0], dtype=torch.bool)
    x_masked = x * rearrange(mask, "B N -> B N 1")
    x_mean = reduce(x_masked, "B N C -> B 1 C", "sum") / reduce(
        mask, "B N -> B 1 1", "sum"
    )
    return x_mean if keepdim else x_mean.squeeze(1)


def to_zero_mean(x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    """Subtract center of mass from coordinates, optionally using a mask to ignore certain atoms."""
    return x - center_of_mass(x, mask)


def masked_cov(
    x: Tensor, y: Tensor, mask: Optional[Tensor] = None
) -> Float[Tensor, "B 3 3"]:
    if not exists(mask):
        mask = torch.ones_like(x[..., 0], dtype=torch.bool)
    x_masked = x * rearrange(mask, "B N -> B N 1")
    y_masked = y * rearrange(mask, "B N -> B N 1")
    cov = einsum(x_masked, y_masked, "B N i, B N j -> B i j")
    return cov


def kabsch(
    fixed: Tensor, mobile: Tensor, mask: Optional[Tensor] = None, max_iter: int = 10
) -> tuple[Float[Tensor, "B 3 3"], Float[Tensor, "B 3"]]:
    """
    Applies the differentiable Kabsch algorithm to align two batches (possibly with masks) of 3D point clouds.

    Args:
        fixed (Tensor): A tensor of shape (B, N, 3) representing the first set of points.
        mobile (Tensor): A tensor of shape (B, N, 3) representing the second set of points.
        mask (Tensor): A tensor of shape (B, N) representing the mask of valid points.
        max_iter (int): Maximum number of iterations to perform if SVD is numerically unstable.

    Returns:
        A tuple containing two tensors:
        - rot_mats (Float[Tensor, "B 3 3"]): A tensor of shape (B, 3, 3) representing the rotation matrices that
            align `mobile` with `fixed`.
        - trans_vecs (Float[Tensor, "B 3"]): A tensor of shape (B, 3) representing the translation vectors that
            align `mobile` with `fixed`.
    """
    B, N, _ = fixed.shape
    device = fixed.device
    assert fixed.shape == mobile.shape
    if not exists(mask):
        mask = torch.ones_like(fixed[..., 0], dtype=torch.bool)
    assert torch.all(mask.sum(dim=1) >= 3), (
        "At least 3 points are required to compute the Kabsch algorithm."
    )
    fixed_com = center_of_mass(fixed, mask)
    mobile_com = center_of_mass(mobile, mask)
    cov = masked_cov(fixed - fixed_com, mobile - mobile_com, mask)
    assert not torch.isnan(cov).any(), "Covariance matrix contains NaN values."
    U, S, Vt = torch.linalg.svd(cov, full_matrices=True)
    _has_zero_singular_value = lambda S: S.min(dim=1).values < 0.001
    _has_degenerate_singular_values = lambda S: (
        reduce(
            (
                S.pow(2)[:, :, None]
                - S.pow(2)[:, None, :]
                + torch.eye(3, device=device)[None, ...]
            ).abs(),
            "B 3 3 -> B",
            "min",
        )
        < 0.01
    )
    _is_problematic = lambda S: (
        _has_zero_singular_value(S) | _has_degenerate_singular_values(S)
    )
    num_it = 0
    S_is_problematic = _is_problematic(S)
    while torch.any(S_is_problematic):
        noise_scale = cov[S_is_problematic].abs().max(dim=1).values * 0.05
        cov[S_is_problematic] = (
            cov[S_is_problematic] + (torch.rand(3, device=device) * noise_scale).diag()
        )
        U, S, Vt = torch.linalg.svd(cov, full_matrices=True)
        num_it += 1
        S_is_problematic = _is_problematic(S)
        if num_it > max_iter:
            raise RuntimeError(
                f"SVD is consistently numerically unstable: {torch.where(S_is_problematic)}"
            )
    if num_it > 0:
        logger.warning(f"Kabsch: SVD was numerically unstable for {num_it} iterations.")
    flip_mat = torch.eye(3, device=device).repeat(B, 1, 1)
    flip_mat[:, -1, -1] = cov.det().sign()
    rot_mats = U @ flip_mat @ Vt
    trans_vecs = fixed_com.squeeze(1) - einsum(
        rot_mats, mobile_com.squeeze(1), "B i j, B j -> B i"
    )
    return namedtuple("KabschResult", ["rot_mats", "trans_vecs"])(rot_mats, trans_vecs)


def rototranslate(
    p: Tensor,
    rot_mat: Float[Tensor, "*B 3 3"],
    trans_vec: Float[Tensor, "*B 3"],
    inverse: bool = False,
    validate: bool = False,
) -> torch.Tensor:
    """
    Apply batched rototranslation to a batch of 3D point clouds.
        p' = R @ p + t
    (First rotate, then translate.)

    Args:
        p (Tensor): A tensor of shape (B, N, 3) representing the batch of point clouds.
        rot_mat (Tensor): A tensor of shape (B, 3, 3) representing the rotation matrices.
        trans_vec (Tensor): A tensor of shape (B, 3) representing the translation vectors.
        validate (bool): Whether to validate the input.

    Returns:
        A tensor of shape (B, N, 3) representing the set of points after rototranslation.
    """
    if validate:
        p.device
        B, N, C = p.shape
        assert rot_mat.shape == (B, C, C)
        assert trans_vec.shape == (B, C)
    trans_vec = rearrange(trans_vec, "B i -> B 1 i")
    if inverse:
        return einsum(p - trans_vec, rot_mat, "B N i, B i j -> B N j")
    return einsum(p, rot_mat, "B N i, B j i -> B N j") + trans_vec


def superimpose(fixed: Tensor, mobile: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    """
    Superimpose two sets of coordinates using the Kabsch algorithm.

    Args:
        fixed (Tensor): A tensor of shape (B, N, 3) representing the fixed set of points.
        mobile (Tensor): A tensor of shape (B, N, 3) representing the mobile set of points.
        mask (Tensor): A tensor of shape (B, N) representing the mask of valid points.

    Returns:
        A tensor of shape (B, N, 3) representing the mobile set of points after superimposition.
    """
    rots, trans = kabsch(fixed, mobile, mask)
    return rototranslate(mobile, rots, trans)


def gyration_radius(
    x: Tensor, mask: Optional[Tensor] = None, masses: Optional[Tensor] = None
):
    if not exists(mask):
        mask = torch.ones_like(x[..., 0], dtype=torch.bool)
    if not exists(masses):
        masses = torch.ones_like(mask, dtype=torch.float32)
    x_com = center_of_mass(x, mask)
    dists_sq = ((x - x_com) * rearrange(mask, "B N -> B N 1")).pow(2).sum(dim=-1)
    inertia_moments = (masses * dists_sq).sum(dim=-1)
    protein_masses = (masses * mask).sum(dim=-1)
    return torch.sqrt(inertia_moments / protein_masses)


def tm_score(
    x: Tensor, y: Tensor, mask: Optional[Tensor] = None, apply_superimpose: bool = True
) -> Tensor:
    """
    Calculate TM-score between batched x and y

    Reference:
     - https://en.wikipedia.org/wiki/Template_modeling_score
    """
    if not exists(mask):
        mask = torch.ones_like(x[..., 0], dtype=torch.bool)
    if apply_superimpose:
        y = superimpose(x, y, mask)
    d0 = 1.24 * torch.pow(mask.sum(dim=-1, keepdim=True) - 15.0, 1.0 / 3) - 1.8
    d = (x - y).pow(2).sum(dim=-1).sqrt()
    score = masked_mean(1 / (1 + (d / d0).pow(2)), mask, dim=-1)
    return score


def gdt_score(
    x: Tensor,
    y: Tensor,
    mask: Optional[Tensor] = None,
    thresholds: list[float] = [1.0, 2.0, 4.0, 8.0],
    apply_superimpose: bool = True,
) -> Tensor:
    """
    Calculate GDT score between batched x and y coordinates.

    Reference:
     - https://en.wikipedia.org/wiki/Global_distance_test
    """
    if mask is None:
        mask = torch.ones_like(x[..., 0], dtype=torch.bool)
    if apply_superimpose:
        y = superimpose(x, y, mask)
    squared_distances = (x - y).pow(2).sum(dim=-1)
    scores = []
    for threshold in thresholds:
        within_threshold = (squared_distances <= threshold**2).float()
        score = masked_mean(within_threshold, mask, dim=-1)
        scores.append(score)
    scores = torch.stack(scores, dim=-1)
    return scores.mean(dim=-1)


def calc_rna_c4_c4_metrics(c4_pos, bond_tol=0.1, clash_tol=1.0):
    """
    Compute the following metrics:
        - bond length deviation
        - valid bonds
        - clashes
        - radgyr
    """
    c4_bond_dists = np.linalg.norm(c4_pos - np.roll(c4_pos, 1, axis=0), axis=-1)[1:]
    avg_c4_bond_dist = np.linalg.norm(c4_pos - np.roll(c4_pos, 1, axis=0), axis=-1)[
        1:
    ].mean()
    c4_c4_dev = np.mean(np.abs(c4_bond_dists - nucleotide_constants.c4_c4))
    c4_c4_valid = np.mean(c4_bond_dists < nucleotide_constants.c4_c4 + bond_tol)
    c4_c4_dists2d = np.linalg.norm(c4_pos[:, None, :] - c4_pos[None, :, :], axis=-1)
    inter_dists = c4_c4_dists2d[np.where(np.triu(c4_c4_dists2d, k=0) > 0)]
    clashes = inter_dists < clash_tol
    c4_pos = torch.from_numpy(c4_pos).unsqueeze(0)
    rad_gyr = gyration_radius(
        x=c4_pos, masses=12.011 * torch.ones_like(c4_pos[..., 0], dtype=torch.float32)
    ).numpy()[0]
    return {
        "avg_c4_bond_dists": avg_c4_bond_dist,
        "c4_c4_deviation": c4_c4_dev,
        "c4_c4_valid_percent": c4_c4_valid,
        "num_c4_c4_clashes": np.sum(clashes),
        "radius_of_gyration": rad_gyr,
    }
