"""
Helper functions to create all-atom RNA structures and read them from .pkl files.

Code adapted from
https://github.com/Profluent-Internships/MMDiff/blob/main/src/data/components/pdb/data_utils.py
"""

from typing import List
from typing import Dict
from typing import Any
import numpy as np
import collections
import string
import pickle
import io
import os
import torch.nn.functional as F
import torch
from torch_scatter import scatter_add
from torch_scatter import scatter
from Bio import PDB
from duplexflow.data import protein_constants as protein_constants
from duplexflow.data import nucleotide_constants as nucleotide_constants
from duplexflow.geometry import rigid as ru

Rigid = ru.Rigid
ALPHANUMERIC = string.ascii_letters + string.digits + " "
CHAIN_TO_INT = {chain_char: i for i, chain_char in enumerate(ALPHANUMERIC)}
INT_TO_CHAIN = {i: chain_char for i, chain_char in enumerate(ALPHANUMERIC)}
NM_TO_ANG_SCALE = 10.0
ANG_TO_NM_SCALE = 1 / NM_TO_ANG_SCALE
CHAIN_FEATS = [
    "atom_positions",
    "aatype",
    "atom_mask",
    "residue_index",
    "b_factors",
    "asym_id",
    "sym_id",
    "entity_id",
]
UNPADDED_FEATS = ["t", "rot_score_scaling", "trans_score_scaling", "t_seq", "t_struct"]
RIGID_FEATS = ["rigids_0", "rigids_t"]
PAIR_FEATS = ["rel_rots"]
MAX_NUM_ATOMS_PER_RESIDUE = 23
RESIDUE_ATOM_FEATURES_AXIS_MAPPING = {
    "atom_positions": -2,
    "atom_mask": -1,
    "atom_b_factors": -1,
}
COMPLEX_FEATURE_CONCAT_MAP = {
    ("all_atom_positions", "all_atom_positions", "all_atom_positions", 1): 37,
    ("all_atom_mask", "all_atom_mask", "all_atom_mask", 1): 37,
    ("atom_deoxy", "atom_deoxy", "atom_deoxy", 0): 0,
    (
        "residx_atom14_to_atom37",
        "residx_atom23_to_atom27",
        "residx_atom23_to_atom37",
        1,
    ): 23,
    ("atom14_gt_positions", "atom23_gt_positions", "atom23_gt_positions", 1): 23,
    ("rigidgroups_gt_frames", "rigidgroups_gt_frames", "rigidgroups_gt_frames", 1): 11,
    (
        "torsion_angles_sin_cos",
        "torsion_angles_sin_cos",
        "torsion_angles_sin_cos",
        1,
    ): 10,
}
to_numpy = lambda x: x.detach().cpu().numpy()
aatype_to_seq = lambda aatype: "".join(
    [protein_constants.restypes_with_x[x] for x in aatype]
)


def pad(x: np.ndarray, max_len: int, pad_idx=0, use_torch=False, reverse=False):
    """Right pads dimension of numpy array.

    Args:
        x: numpy like array to pad.
        max_len: desired length after padding
        pad_idx: dimension to pad.
        use_torch: use torch padding method instead of numpy.

    Returns:
        x with its pad_idx dimension padded to max_len
    """
    seq_len = x.shape[pad_idx]
    pad_amt = max_len - seq_len
    pad_widths = [(0, 0)] * x.ndim
    if pad_amt < 0:
        raise ValueError(f"Invalid pad amount {pad_amt}")
    if reverse:
        pad_widths[pad_idx] = (pad_amt, 0)
    else:
        pad_widths[pad_idx] = (0, pad_amt)
    if use_torch:
        return torch.pad(x, pad_widths)
    return np.pad(x, pad_widths)


def pad_feats(raw_feats, max_len, use_torch=False):
    padded_feats = {
        feat_name: pad(feat, max_len, use_torch=use_torch)
        for feat_name, feat in raw_feats.items()
        if feat_name not in UNPADDED_FEATS + RIGID_FEATS
    }
    for feat_name in PAIR_FEATS:
        if feat_name in padded_feats:
            padded_feats[feat_name] = pad(padded_feats[feat_name], max_len, pad_idx=1)
    for feat_name in UNPADDED_FEATS:
        if feat_name in raw_feats:
            padded_feats[feat_name] = raw_feats[feat_name]
    for feat_name in RIGID_FEATS:
        if feat_name in raw_feats:
            raise ValueError(
                "Serialized rigid tensors are not supported by the RNA frame-feature loader."
            )
    return padded_feats


class CPU_Unpickler(pickle.Unpickler):
    """Pytorch pickle loading workaround.

    https://github.com/pytorch/pytorch/issues/16797
    """

    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu")
        else:
            return super().find_class(module, name)


def create_rigid(rots, trans):
    rots = ru.Rotation(rot_mats=rots)
    return Rigid(rots=rots, trans=trans)


def batch_align_structures(pos_1, pos_2, mask=None):
    if pos_1.shape != pos_2.shape:
        raise ValueError("pos_1 and pos_2 must have the same shape.")
    if pos_1.ndim != 3:
        raise ValueError(f"Expected inputs to have shape [B, N, 3]")
    num_batch = pos_1.shape[0]
    device = pos_1.device
    batch_indices = (
        torch.ones(*pos_1.shape[:2], device=device, dtype=torch.int64)
        * torch.arange(num_batch, device=device)[:, None]
    )
    flat_pos_1 = pos_1.reshape(-1, 3)
    flat_pos_2 = pos_2.reshape(-1, 3)
    flat_batch_indices = batch_indices.reshape(-1)
    if mask is None:
        aligned_pos_1, aligned_pos_2, align_rots = align_structures(
            flat_pos_1, flat_batch_indices, flat_pos_2
        )
        aligned_pos_1 = aligned_pos_1.reshape(num_batch, -1, 3)
        aligned_pos_2 = aligned_pos_2.reshape(num_batch, -1, 3)
        return (aligned_pos_1, aligned_pos_2, align_rots)
    flat_mask = mask.reshape(-1).bool()
    _, _, align_rots = align_structures(
        flat_pos_1[flat_mask], flat_batch_indices[flat_mask], flat_pos_2[flat_mask]
    )
    aligned_pos_1 = torch.bmm(pos_1, align_rots)
    return (aligned_pos_1, pos_2, align_rots)


def adjust_oxygen_pos(atom_37: torch.Tensor, pos_is_known=None) -> torch.Tensor:
    """
    Imputes the position of the oxygen atom on the backbone by using adjacent frame information.
    Specifically, we say that the oxygen atom is in the plane created by the Calpha and C from the
    current frame and the nitrogen of the next frame. The oxygen is then placed c_o_bond_length Angstrom
    away from the C in the current frame in the direction away from the Ca-C-N triangle.

    For cases where the next frame is not available, for example we are at the C-terminus or the
    next frame is not available in the data then we place the oxygen in the same plane as the
    N-Ca-C of the current frame and pointing in the same direction as the average of the
    Ca->C and Ca->N vectors.

    Args:
        atom_37 (torch.Tensor): (N, 37, 3) tensor of positions of the backbone atoms in atom_37 ordering
                                which is ['N', 'CA', 'C', 'CB', 'O', ...]
        pos_is_known (torch.Tensor): (N,) mask for known residues.
    """
    N = atom_37.shape[0]
    assert atom_37.shape == (N, 37, 3)
    calpha_to_carbonyl: torch.Tensor = (atom_37[:-1, 2, :] - atom_37[:-1, 1, :]) / (
        torch.norm(atom_37[:-1, 2, :] - atom_37[:-1, 1, :], keepdim=True, dim=1) + 1e-07
    )
    nitrogen_to_carbonyl: torch.Tensor = (atom_37[:-1, 2, :] - atom_37[1:, 0, :]) / (
        torch.norm(atom_37[:-1, 2, :] - atom_37[1:, 0, :], keepdim=True, dim=1) + 1e-07
    )
    carbonyl_to_oxygen: torch.Tensor = calpha_to_carbonyl + nitrogen_to_carbonyl
    carbonyl_to_oxygen = carbonyl_to_oxygen / (
        torch.norm(carbonyl_to_oxygen, dim=1, keepdim=True) + 1e-07
    )
    atom_37[:-1, 4, :] = atom_37[:-1, 2, :] + carbonyl_to_oxygen * 1.23
    calpha_to_carbonyl_term: torch.Tensor = (atom_37[:, 2, :] - atom_37[:, 1, :]) / (
        torch.norm(atom_37[:, 2, :] - atom_37[:, 1, :], keepdim=True, dim=1) + 1e-07
    )
    calpha_to_nitrogen_term: torch.Tensor = (atom_37[:, 0, :] - atom_37[:, 1, :]) / (
        torch.norm(atom_37[:, 0, :] - atom_37[:, 1, :], keepdim=True, dim=1) + 1e-07
    )
    carbonyl_to_oxygen_term: torch.Tensor = (
        calpha_to_carbonyl_term + calpha_to_nitrogen_term
    )
    carbonyl_to_oxygen_term = carbonyl_to_oxygen_term / (
        torch.norm(carbonyl_to_oxygen_term, dim=1, keepdim=True) + 1e-07
    )
    if pos_is_known is None:
        pos_is_known = torch.ones(
            (atom_37.shape[0],), dtype=torch.int64, device=atom_37.device
        )
    next_res_gone: torch.Tensor = ~pos_is_known.bool()
    next_res_gone = torch.cat(
        [next_res_gone, torch.ones((1,), device=pos_is_known.device).bool()], dim=0
    )
    next_res_gone = next_res_gone[1:]
    atom_37[next_res_gone, 4, :] = (
        atom_37[next_res_gone, 2, :] + carbonyl_to_oxygen_term[next_res_gone, :] * 1.23
    )
    return atom_37


def write_pkl(save_path: str, pkl_data: Any, create_dir: bool = False, use_torch=False):
    """Serialize data into a pickle file."""
    if create_dir:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if use_torch:
        torch.save(pkl_data, save_path, pickle_protocol=pickle.HIGHEST_PROTOCOL)
    else:
        with open(save_path, "wb") as handle:
            pickle.dump(pkl_data, handle, protocol=pickle.HIGHEST_PROTOCOL)


def read_pkl(read_path: str, verbose=True, use_torch=False, map_location=None):
    """Read data from a pickle file."""
    try:
        if use_torch:
            return torch.load(read_path, map_location=map_location)
        else:
            with open(read_path, "rb") as handle:
                return pickle.load(handle)
    except Exception as e:
        try:
            with open(read_path, "rb") as handle:
                return CPU_Unpickler(handle).load()
        except Exception as e2:
            if verbose:
                print(
                    f"Failed to read {read_path}. First error: {e}\n Second error: {e2}"
                )
            raise e


def int_id_to_str_id(num: int) -> str:
    """Encodes a number as a string, using reverse spreadsheet style naming.

    Args:
      num: A positive integer.

    Returns:
      A string that encodes the positive integer using reverse spreadsheet style,
      naming e.g. 1 = A, 2 = B, ..., 27 = AA, 28 = BA, 29 = CA, ... This is the
      usual way to encode chain IDs in mmCIF files.
    """
    if num <= 0:
        raise ValueError(f"Only positive integers allowed, got {num}.")
    num = num - 1
    output = []
    while num >= 0:
        output.append(chr(num % 26 + ord("A")))
        num = num // 26 - 1
    return "".join(output)


def chain_str_to_int(chain_str: str):
    chain_int = 0
    if len(chain_str) == 1:
        return CHAIN_TO_INT[chain_str]
    for i, chain_char in enumerate(chain_str):
        chain_int += CHAIN_TO_INT[chain_char] + i * len(ALPHANUMERIC)
    return chain_int


def parse_chain_feats(chain_feats, scale_factor=1.0):
    ca_idx = protein_constants.atom_order["C4'"]
    chain_feats["bb_mask"] = chain_feats["atom_mask"][:, ca_idx]
    bb_pos = chain_feats["atom_positions"][:, ca_idx]
    bb_center = np.sum(bb_pos, axis=0) / (np.sum(chain_feats["bb_mask"]) + 1e-05)
    centered_pos = chain_feats["atom_positions"] - bb_center[None, None, :]
    scaled_pos = centered_pos / scale_factor
    chain_feats["atom_positions"] = scaled_pos * chain_feats["atom_mask"][..., None]
    chain_feats["bb_positions"] = chain_feats["atom_positions"][:, ca_idx]
    return chain_feats


def parse_chain_feats_pdb(
    chain_feats, molecule_constants, molecule_backbone_atom_name, scale_factor=1.0
):
    core_atom_idx = molecule_constants.atom_order[molecule_backbone_atom_name]
    chain_feats["bb_mask"] = chain_feats["atom_mask"][:, core_atom_idx]
    bb_pos = chain_feats["atom_positions"][:, core_atom_idx]
    bb_center = np.sum(bb_pos, axis=0) / (np.sum(chain_feats["bb_mask"]) + 1e-05)
    centered_pos = chain_feats["atom_positions"] - bb_center[None, None, :]
    scaled_pos = centered_pos / scale_factor
    chain_feats["atom_positions"] = scaled_pos * chain_feats["atom_mask"][..., None]
    chain_feats["bb_positions"] = chain_feats["atom_positions"][:, core_atom_idx]
    return chain_feats


def get_complex_is_ca_mask(complex_feats):
    is_protein_residue_mask = complex_feats["molecule_type_encoding"][:, 0] == 1
    is_na_residue_mask = (complex_feats["molecule_type_encoding"][:, 1] == 1) | (
        complex_feats["molecule_type_encoding"][:, 2] == 1
    )
    complex_is_ca_mask = np.zeros_like(complex_feats["atom_mask"], dtype=np.bool_)
    complex_is_ca_mask[is_protein_residue_mask, protein_constants.atom_order["CA"]] = (
        True
    )
    complex_is_ca_mask[is_na_residue_mask, nucleotide_constants.atom_order["C4'"]] = (
        True
    )
    return complex_is_ca_mask


def parse_complex_feats(complex_feats, scale_factor=1.0):
    complex_is_ca_mask = get_complex_is_ca_mask(complex_feats)
    complex_feats["bb_mask"] = complex_feats["atom_mask"][complex_is_ca_mask]
    bb_pos = complex_feats["atom_positions"][complex_is_ca_mask]
    bb_center = np.sum(bb_pos, axis=0) / (np.sum(complex_feats["bb_mask"]) + 1e-05)
    centered_pos = complex_feats["atom_positions"] - bb_center[None, None, :]
    scaled_pos = centered_pos / scale_factor
    complex_feats["atom_positions"] = scaled_pos * complex_feats["atom_mask"][..., None]
    complex_feats["bb_positions"] = complex_feats["atom_positions"][complex_is_ca_mask]
    if "base_frame_trans" in complex_feats:
        complex_feats["base_frame_trans"] = (
            complex_feats["base_frame_trans"] - bb_center
        ) / scale_factor
    return complex_feats


def concat_np_features(np_dicts: List[Dict[str, np.ndarray]], add_batch_dim: bool):
    """Performs a nested concatenation of feature dicts.

    Args:
        np_dicts: list of dicts with the same structure.
            Each dict must have the same keys and numpy arrays as the values.
        add_batch_dim: whether to add a batch dimension to each feature.

    Returns:
        A single dict with all the features concatenated.
    """
    combined_dict = collections.defaultdict(list)
    for chain_dict in np_dicts:
        for feat_name, feat_val in chain_dict.items():
            if add_batch_dim:
                feat_val = feat_val[None]
            combined_dict[feat_name].append(feat_val)
    for feat_name, feat_vals in combined_dict.items():
        combined_dict[feat_name] = np.concatenate(feat_vals, axis=0)
    return combined_dict


def center_zero(pos: torch.Tensor, batch_indexes: torch.LongTensor) -> torch.Tensor:
    """
    Move the molecule center to zero for sparse position tensors.

    Args:
        pos: [N, 3] batch positions of atoms in the molecule in sparse batch format.
        batch_indexes: [N] batch index for each atom in sparse batch format.

    Returns:
        pos: [N, 3] zero-centered batch positions of atoms in the molecule in sparse batch format.
    """
    assert len(pos.shape) == 2 and pos.shape[-1] == 3, "pos must have shape [N, 3]"
    means = scatter(pos, batch_indexes, dim=0, reduce="mean")
    return pos - means[batch_indexes]


@torch.no_grad()
def align_structures(
    batch_positions: torch.Tensor,
    batch_indices: torch.Tensor,
    reference_positions: torch.Tensor,
    broadcast_reference: bool = False,
):
    """
    Align structures in a ChemGraph batch to a reference, e.g. for RMSD computation. This uses the
    sparse formulation of pytorch geometric. If the ChemGraph is composed of a single system, then
    the reference can be given as a single structure and broadcasted. Returns the structure
    coordinates shifted to the geometric center and the batch structures rotated to match the
    reference structures. Uses the Kabsch algorithm (see e.g. [kabsch_align1]_). No permutation of
    atoms is carried out.

    Args:
        batch_positions (Tensor): Batch of structures (e.g. from ChemGraph) which should be aligned
          to a reference.
        batch_indices (Tensor): Index tensor mapping each node / atom in batch to the respective
          system (e.g. batch attribute of ChemGraph batch).
        reference_positions (Tensor): Reference structure. Can either be a batch of structures or a
          single structure. In the second case, broadcasting is possible if the input batch is
          composed exclusively of this structure.
        broadcast_reference (bool, optional): If reference batch contains only a single structure,
          broadcast this structure to match the ChemGraph batch. Defaults to False.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Tensors containing the centered positions of batch
          structures rotated into the reference and the centered reference batch.

    References
    ----------
    .. [kabsch_align1] Lawrence, Bernal, Witzgall:
       A purely algebraic justification of the Kabsch-Umeyama algorithm.
       Journal of research of the National Institute of Standards and Technology, 124, 1. 2019.
    """
    if batch_positions.shape[0] != reference_positions.shape[0]:
        if broadcast_reference:
            num_molecules = int(torch.max(batch_indices) + 1)
            reference_positions = reference_positions.repeat(num_molecules, 1)
        else:
            raise ValueError("Mismatch in batch dimensions.")
    batch_positions = center_zero(batch_positions, batch_indices)
    reference_positions = center_zero(reference_positions, batch_indices)
    cov = scatter_add(
        batch_positions[:, None, :] * reference_positions[:, :, None],
        batch_indices,
        dim=0,
    )
    u, _, v_t = torch.linalg.svd(cov)
    u_t = u.transpose(1, 2)
    v = v_t.transpose(1, 2)
    sign_correction = torch.sign(torch.linalg.det(torch.bmm(v, u_t)))
    u_t[:, 2, :] = u_t[:, 2, :] * sign_correction[:, None]
    rotation_matrices = torch.bmm(v, u_t)
    batch_positions_rotated = torch.bmm(
        batch_positions[:, None, :], rotation_matrices[batch_indices]
    ).squeeze(1)
    return (batch_positions_rotated, reference_positions, rotation_matrices)


def add_padding_to_tensor_dim(
    tensor: torch.Tensor,
    dim: int,
    max_dim_size: int,
    pad_front: bool = False,
    pad_mode: str = "constant",
    pad_value: Any = 0,
) -> torch.Tensor:
    assert dim < tensor.ndim, (
        "Requested dimension for padding must be in range for number of tensor dimensions."
    )
    pad_dims = [(0, 0)] * tensor.ndim
    pad_length = max(max_dim_size - tensor.shape[dim], 0)
    dim_padding = (pad_length, 0) if pad_front else (0, pad_length)
    dim_to_pad = tensor.ndim - 1 - dim if tensor.ndim % 2 == 0 else dim
    pad_dims[dim_to_pad] = dim_padding
    pad_dims = tuple((entry for dim_pad in pad_dims for entry in dim_pad))
    return F.pad(tensor, pad=pad_dims, mode=pad_mode, value=pad_value)


def concat_complex_torch_features(
    complex_torch_dict,
    protein_torch_dict,
    na_torch_dict,
    feature_concat_map,
    add_batch_dim,
):
    """Performs a concatenation of complex feature dicts.

    Args:
        complex_torch_dict: dict in which to store concatenated complex features.
        protein_torch_dict: dict in which to find available protein features.
        na_torch_dict: dict in which to find available nucleic acid (NA) features.
        add_batch_dim: whether to add a batch dimension to each complex feature.

    Returns:
        A single dict with all the complex features concatenated.
    """
    for (
        protein_feature,
        na_feature,
        complex_feature,
        padding_dim,
    ), max_feature_dim_size in feature_concat_map.items():
        protein_feature_tensor, na_feature_tensor = (None, None)
        if protein_feature in protein_torch_dict:
            protein_feature_tensor = protein_torch_dict[protein_feature]
        if na_feature in na_torch_dict:
            na_feature_tensor = na_torch_dict[na_feature]
        if add_batch_dim:
            protein_feature_tensor = (
                protein_feature_tensor[None]
                if protein_feature_tensor is not None
                else protein_feature_tensor
            )
            na_feature_tensor = (
                na_feature_tensor[None]
                if na_feature_tensor is not None
                else na_feature_tensor
            )
        padded_protein_feat_val = (
            add_padding_to_tensor_dim(
                tensor=protein_feature_tensor,
                dim=padding_dim,
                max_dim_size=max_feature_dim_size,
                pad_value=0,
            )
            if protein_feature_tensor is not None
            else protein_feature_tensor
        )
        padded_na_feat_val = (
            add_padding_to_tensor_dim(
                tensor=na_feature_tensor,
                dim=padding_dim,
                max_dim_size=max_feature_dim_size,
                pad_value=0,
            )
            if na_feature_tensor is not None
            else na_feature_tensor
        )
        if padded_protein_feat_val is not None and padded_na_feat_val is not None:
            concat_padded_feat_val = torch.concatenate(
                (padded_protein_feat_val, padded_na_feat_val),
                dim=1 if add_batch_dim else 0,
            )
        elif padded_protein_feat_val is not None:
            concat_padded_feat_val = padded_protein_feat_val
        elif padded_na_feat_val is not None:
            concat_padded_feat_val = padded_na_feat_val
        else:
            raise Exception(
                "Features for at least one type of molecule must be provided."
            )
        complex_torch_dict[complex_feature] = concat_padded_feat_val
    return complex_torch_dict
