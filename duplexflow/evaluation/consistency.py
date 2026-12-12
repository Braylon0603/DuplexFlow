"""Sequence design and refolding checks for generated RNA structures."""

import csv
import importlib
import io
import json
import math
import subprocess
from pathlib import Path

import MDAnalysis as mda
import torch
from Bio import SeqIO
from MDAnalysis.analysis.rms import rmsd


def select_best_candidate(candidates):
    """Keep TM and RMSD from the same minimum-RMSD candidate."""
    valid = [
        row
        for row in candidates
        if math.isfinite(row["scRMSD"]) and math.isfinite(row["scTM"])
    ]
    if not valid:
        raise ValueError("No complete, finite refolding result for this structure.")
    return min(valid, key=lambda row: row["scRMSD"])


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class RefoldingEvaluator:
    """Use separately installed gRNAde and RhoFold+ adapters, not generation heads."""

    def __init__(self, options):
        self.options = options
        adapters = options.adapters
        grnade_api = importlib.import_module(adapters.grnade)
        rhofold_api = importlib.import_module(adapters.rhofold)
        rhofold_config = importlib.import_module(adapters.rhofold_config)
        features_api = importlib.import_module(adapters.features)
        self.designer = grnade_api.gRNAde(
            split="all", max_num_conformers=1, gpu_id=options.gpu_id1
        )
        self.folder = rhofold_api.RhoFold(rhofold_config.rhofold_config)
        checkpoint = torch.load(
            options.paths.rhofold_checkpoint, map_location="cpu", weights_only=False
        )
        self.folder.load_state_dict(checkpoint["model"], strict=True)
        self.device = f"cuda:{options.gpu_id2}"
        self.folder.to(self.device).eval()
        self.get_features = features_api.get_features

    @torch.no_grad()
    def refold(self, fasta, output):
        features = self.get_features(str(fasta), str(fasta))
        result = self.folder(
            tokens=features["tokens"].to(self.device),
            rna_fm_tokens=features["rna_fm_tokens"].to(self.device),
            seq=features["seq"],
        )[-1]
        coordinates = result["cord_tns_pred"][-1].squeeze(0).detach().cpu().numpy()
        confidence = result["plddt"][0].detach().cpu().numpy()
        self.folder.structure_module.converter.export_pdb_file(
            features["seq"],
            coordinates,
            path=str(output),
            chain_id=None,
            confidence=confidence,
            logger=None,
        )

    def compare(self, generated, refolded):
        selection = "name C4' or name O3' or name C3'"
        generated_atoms = mda.Universe(str(generated), format="PDB").select_atoms(
            selection
        )
        refolded_atoms = mda.Universe(str(refolded), format="PDB").select_atoms(
            selection
        )
        if not len(generated_atoms) or len(generated_atoms) != len(refolded_atoms):
            raise ValueError(f"Backbone atom count mismatch for {refolded}")
        result = subprocess.run(
            [
                self.options.paths.tmscore_path,
                str(generated),
                str(refolded),
                "-outfmt",
                "2",
            ],
            check=True,
            text=True,
            capture_output=True,
        )
        tm = next(csv.DictReader(io.StringIO(result.stdout), delimiter="\t"))
        return {
            "scRMSD": float(
                rmsd(
                    generated_atoms.positions,
                    refolded_atoms.positions,
                    center=True,
                    superposition=True,
                )
            ),
            "scTM": float(tm["TM2"]),
        }

    @torch.no_grad()
    def run(self, samples, output):
        paths = sorted(
            path
            for path in samples.glob("length_*/na_sample_*.pdb")
            if not path.stem.endswith("_traj")
        )
        if not paths:
            raise ValueError("No length_*/na_sample_*.pdb structures found.")
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("Choose an empty evaluation output directory.")
        sequences = output / "sequences"
        refolded = output / "refolded"
        sequences.mkdir(parents=True)
        refolded.mkdir()
        sequence_rows, structure_rows = [], []
        count = int(self.options.n_sequences)
        if count < 1:
            raise ValueError("n_sequences must be positive.")
        for source in paths:
            name = source.parent.name.removeprefix("length_") + "_" + source.stem
            records, _, _, _ = self.designer.design_from_pdb_file(
                pdb_filepath=str(source),
                output_filepath=None,
                n_samples=count,
                temperature=float(self.options.temperature),
            )
            if len(records) != count:
                raise ValueError(f"Expected {count} designed sequences for {name}.")
            candidates = []
            for index, record in enumerate(records):
                fasta = sequences / f"{name}_{index}.fasta"
                prediction = refolded / f"{name}_{index}.pdb"
                SeqIO.write([record], str(fasta), "fasta")
                self.refold(fasta, prediction)
                candidates.append(
                    {
                        "sample": name,
                        "sequence_index": index,
                        **self.compare(source, prediction),
                    }
                )
            sequence_rows.extend(candidates)
            structure_rows.append(select_best_candidate(candidates))
        rmsd_count = sum(
            row["scRMSD"] <= self.options.rmsd_thresh for row in structure_rows
        )
        tm_count = sum(row["scTM"] >= self.options.tm_thresh for row in structure_rows)
        summary = {
            "n_structures": len(structure_rows),
            "n_sequences_per_structure": count,
            "scRMSD_valid_count": rmsd_count,
            "scTM_valid_count": tm_count,
            "scRMSD_valid": rmsd_count / len(structure_rows),
            "scTM_valid": tm_count / len(structure_rows),
            "candidate_selection": "minimum scRMSD; scTM taken from the same candidate",
            "rmsd_atoms": "C3', C4', O3'",
            "rmsd_thresh": float(self.options.rmsd_thresh),
            "tm_thresh": float(self.options.tm_thresh),
        }
        write_rows(output / "per_sequence.csv", sequence_rows)
        write_rows(output / "per_structure.csv", structure_rows)
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
