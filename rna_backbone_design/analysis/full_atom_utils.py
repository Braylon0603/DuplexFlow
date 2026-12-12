"""
Utilities for sequence-conditioned RNA full-atom export and base-frame analysis.
"""

from __future__ import annotations

import os
from typing import Optional

import MDAnalysis as mda
import numpy as np

from rna_backbone_design.data import nucleotide_constants as nc

PURINES = {"A", "G", "DA", "DG"}
PYRIMIDINES = {"C", "U", "DC", "DT", "DU"}
PURINE_RING_ATOMS = ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4")
PYRIMIDINE_RING_ATOMS = ("N1", "C2", "N3", "C4", "C5", "C6")
ATOM_NAMES = nc.atom_types
ATOM_INDEX = {name: i for i, name in enumerate(ATOM_NAMES)}

_RING_LOCAL_POSITIONS = None


def _safe_normalize(vec: np.ndarray, eps: float = 1e-8) -> Optional[np.ndarray]:
    norm = np.linalg.norm(vec)
    if not np.isfinite(norm) or norm < eps:
        return None
    return vec / norm


def canonical_rna_letter(resname: str) -> str:
    resname = resname.upper().strip()
    if resname in {"A", "DA"}:
        return "A"
    if resname in {"C", "DC"}:
        return "C"
    if resname in {"G", "DG"}:
        return "G"
    if resname in {"U", "DT", "DU"}:
        return "U"
    raise ValueError(f"Unsupported residue name: {resname}")


def get_ring_atom_names(resname: str) -> tuple[str, ...]:
    return PURINE_RING_ATOMS if canonical_rna_letter(resname) in {"A", "G"} else PYRIMIDINE_RING_ATOMS


def get_anchor_atom_name(resname: str) -> str:
    return "N9" if canonical_rna_letter(resname) in {"A", "G"} else "N1"


def get_ring_local_positions():
    global _RING_LOCAL_POSITIONS
    if _RING_LOCAL_POSITIONS is not None:
        return _RING_LOCAL_POSITIONS

    result = {}
    for nt_name in ["A", "C", "G", "U"]:
        atom_positions = {
            get_anchor_atom_name(nt_name): np.zeros(3, dtype=np.float64),
        }
        for name, gidx, pos in nc.rigid_group_atom_positions.get(nt_name, []):
            if gidx == 10:
                atom_positions[name] = np.asarray(pos, dtype=np.float64)

        # Match extract_base_frames_from_pdb/process_rna_pdb_files.py exactly:
        # the base-frame origin is the centroid of the ring atoms only, not the
        # centroid of all group-10 atoms including exocyclic substituents.
        ring_coords = np.stack([atom_positions[name] for name in get_ring_atom_names(nt_name)])
        centroid = ring_coords.mean(axis=0)

        glyco_n = get_anchor_atom_name(nt_name)
        anchor_centered = atom_positions[glyco_n] - centroid
        x_axis = _safe_normalize(anchor_centered)
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_axis = x_axis - np.dot(x_axis, z_axis) * z_axis
        x_axis = _safe_normalize(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        y_axis = _safe_normalize(y_axis)
        r_base_to_chi = np.stack([x_axis, y_axis, z_axis], axis=-1)

        local_positions = {}
        for name, coord in atom_positions.items():
            local_positions[name] = r_base_to_chi.T @ (coord - centroid)
        result[nt_name] = local_positions

    _RING_LOCAL_POSITIONS = result
    return result


def load_atom_tensor_from_pdb(pdb_path: str) -> np.ndarray:
    """Load a sparse atom tensor with shape [N, num_atom_types, 3] from a PDB."""
    uni = mda.Universe(pdb_path, format="PDB")
    residues = list(uni.residues)
    atom_tensor = np.zeros((len(residues), len(ATOM_NAMES), 3), dtype=np.float32)
    for res_idx, residue in enumerate(residues):
        for atom in residue.atoms:
            atom_name = atom.name.strip()
            atom_idx = ATOM_INDEX.get(atom_name)
            if atom_idx is None:
                continue
            atom_tensor[res_idx, atom_idx] = atom.position.astype(np.float32)
    return atom_tensor


def write_full_atom_pdb(
    path: str,
    backbone_atom_tensor: np.ndarray,
    base_rot: np.ndarray,
    base_trans: np.ndarray,
    sequence: str,
) -> None:
    """Write sequence-conditioned full-atom PDB from backbone atoms + predicted base frames."""
    ring_local = get_ring_local_positions()
    atom_records = []
    serial = 1

    if backbone_atom_tensor.shape[0] != len(sequence):
        raise ValueError(
            f"Sequence length {len(sequence)} does not match atom tensor length {backbone_atom_tensor.shape[0]}"
        )

    for res_idx, nt_name in enumerate(sequence):
        nt_name = canonical_rna_letter(nt_name)

        for atom_name in ATOM_NAMES:
            atom_pos = backbone_atom_tensor[res_idx, ATOM_INDEX[atom_name]]
            if np.allclose(atom_pos, 0.0):
                continue
            elem = atom_name.lstrip("0123456789")[0]
            atom_records.append((serial, atom_name, nt_name, res_idx + 1, atom_pos, elem))
            serial += 1

        r = base_rot[res_idx]
        t = base_trans[res_idx]
        for atom_name, local_pos in ring_local[nt_name].items():
            atom_idx = ATOM_INDEX.get(atom_name)
            if atom_idx is not None and not np.allclose(backbone_atom_tensor[res_idx, atom_idx], 0.0):
                continue
            world_pos = r @ local_pos + t
            elem = atom_name.lstrip("0123456789")[0]
            atom_records.append((serial, atom_name, nt_name, res_idx + 1, world_pos, elem))
            serial += 1

    with open(path, "w") as handle:
        handle.write("MODEL     1\n")
        for serial, atom_name, resname, resid, pos, elem in atom_records:
            pdb_atom_name = f" {atom_name:<3s}"
            handle.write(
                f"ATOM  {serial:5d} {pdb_atom_name} {resname:>3s} A{resid:4d}    "
                f"{pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}"
                f"  1.00  0.00          {elem:>2s}\n"
            )
        handle.write("ENDMDL\nEND\n")


def extract_base_frames_from_pdb(pdb_path: str) -> dict[str, np.ndarray]:
    """
    Extract per-residue base frames from a full-atom PDB using the same geometry
    convention as preprocessing.
    """
    uni = mda.Universe(pdb_path, format="PDB")
    residues = list(uni.residues)
    n = len(residues)

    base_rot = np.zeros((n, 3, 3), dtype=np.float32)
    base_trans = np.zeros((n, 3), dtype=np.float32)
    base_mask = np.zeros((n,), dtype=bool)
    base_normal = np.zeros((n, 3), dtype=np.float32)
    sequence = []

    for res_idx, residue in enumerate(residues):
        try:
            nt_name = canonical_rna_letter(residue.resname)
        except ValueError:
            sequence.append("N")
            continue
        sequence.append(nt_name)

        atom_dict = {atom.name.strip(): atom.position.astype(np.float32) for atom in residue.atoms}
        ring_names = get_ring_atom_names(nt_name)
        anchor_name = get_anchor_atom_name(nt_name)

        ring_coords = [atom_dict[name] for name in ring_names if name in atom_dict]
        if len(ring_coords) < 3:
            continue

        ring_coords = np.asarray(ring_coords, dtype=np.float32)
        centroid = np.mean(ring_coords, axis=0)
        centered_ring = ring_coords - centroid[None, :]

        try:
            _, _, vh = np.linalg.svd(centered_ring, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        if vh.shape[0] < 3:
            continue

        normal = _safe_normalize(vh[-1])
        if normal is None:
            continue

        sugar = atom_dict.get("C1'")
        if sugar is not None:
            sugar_vec = _safe_normalize(sugar - centroid)
            if sugar_vec is not None and float(np.dot(normal, sugar_vec)) < 0.0:
                normal = -normal

        x_axis = None
        anchor = atom_dict.get(anchor_name)
        if anchor is not None:
            anchor_vec = anchor - centroid
            anchor_vec = anchor_vec - np.dot(anchor_vec, normal) * normal
            x_axis = _safe_normalize(anchor_vec)
        if x_axis is None:
            in_plane = vh[0] - np.dot(vh[0], normal) * normal
            x_axis = _safe_normalize(in_plane)
        if x_axis is None:
            continue

        y_axis = _safe_normalize(np.cross(normal, x_axis))
        if y_axis is None:
            continue
        x_axis = _safe_normalize(np.cross(y_axis, normal))
        if x_axis is None:
            continue

        base_rot[res_idx] = np.stack([x_axis, y_axis, normal], axis=-1).astype(np.float32, copy=False)
        base_trans[res_idx] = centroid.astype(np.float32, copy=False)
        base_normal[res_idx] = normal.astype(np.float32, copy=False)
        base_mask[res_idx] = True

    return {
        "sequence": "".join(sequence),
        "base_frame_rot": base_rot,
        "base_frame_trans": base_trans,
        "base_frame_mask": base_mask,
        "base_plane_normal": base_normal,
    }


def compute_base_frame_consistency(
    pred_base_rot: np.ndarray,
    pred_base_trans: np.ndarray,
    target_base_rot: np.ndarray,
    target_base_trans: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    """Compare predicted and extracted base frames on valid residues."""
    if mask.dtype != bool:
        mask = mask.astype(bool)
    if mask.sum() == 0:
        return {
            "valid_residues": 0,
            "centroid_mae": float("nan"),
            "centroid_rmsd": float("nan"),
            "normal_angle_deg": float("nan"),
            "x_axis_angle_deg": float("nan"),
        }

    pred_trans = pred_base_trans[mask]
    target_trans = target_base_trans[mask]
    pred_rot = pred_base_rot[mask]
    target_rot = target_base_rot[mask]

    trans_err = pred_trans - target_trans
    centroid_mae = float(np.linalg.norm(trans_err, axis=-1).mean())
    centroid_rmsd = float(np.sqrt(np.mean(np.sum(trans_err ** 2, axis=-1))))

    pred_normal = pred_rot[..., 2]
    target_normal = target_rot[..., 2]
    pred_x = pred_rot[..., 0]
    target_x = target_rot[..., 0]

    normal_cos = np.clip(np.sum(pred_normal * target_normal, axis=-1), -1.0, 1.0)
    x_cos = np.clip(np.sum(pred_x * target_x, axis=-1), -1.0, 1.0)

    return {
        "valid_residues": int(mask.sum()),
        "centroid_mae": centroid_mae,
        "centroid_rmsd": centroid_rmsd,
        "normal_angle_deg": float(np.degrees(np.arccos(normal_cos)).mean()),
        "x_axis_angle_deg": float(np.degrees(np.arccos(x_cos)).mean()),
    }
