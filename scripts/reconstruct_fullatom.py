"""Place sequence-specific nucleobase atoms using generated absolute frames."""

import argparse
from pathlib import Path
import torch
from duplexflow.reconstruction import load_atom_tensor_from_pdb
from duplexflow.reconstruction import write_full_atom_pdb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument(
        "--sequence", required=True, help="A/C/G/U sequence, e.g. from gRNAde"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sequence = args.sequence.strip().upper()
    if not sequence or set(sequence) - set("ACGU"):
        parser.error("Sequence must contain only A, C, G and U.")
    frames = torch.load(args.frames, map_location="cpu", weights_only=True)
    backbone = load_atom_tensor_from_pdb(str(args.backbone))
    if frames["base_rot"].shape != (len(sequence), 3, 3) or frames[
        "base_trans"
    ].shape != (len(sequence), 3):
        parser.error("Sequence length must match the generated frame arrays.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_full_atom_pdb(
        str(args.output),
        backbone,
        frames["base_rot"].numpy(),
        frames["base_trans"].numpy(),
        sequence,
    )


if __name__ == "__main__":
    main()
