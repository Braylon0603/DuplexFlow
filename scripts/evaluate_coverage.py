"""Evaluate diversity and novelty using explicit alignment binaries/references."""

import argparse
import csv
import hashlib
import json
import shutil
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--reference-list", type=Path, required=True)
    parser.add_argument("--usalign", required=True)
    parser.add_argument("--qtmclust", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tm-cutoff", type=float, default=0.45)
    args = parser.parse_args()
    samples = sorted(
        p
        for p in args.samples.glob("length_*/na_sample_*.pdb")
        if not p.stem.endswith("_traj")
    )
    if not samples:
        parser.error("Expected nested length_*/na_sample_*.pdb samples.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use an empty output directory.")
    references = args.reference_list.read_text().splitlines()
    if not references or len(references) != len(set(references)):
        parser.error(
            "Reference list must be nonempty and contain unique PDB filenames."
        )
    if any(not (args.reference_dir / name).is_file() for name in references):
        parser.error("Some listed reference files are missing.")
    flat = args.output / "flat"
    flat.mkdir(parents=True)
    names = []
    for sample in samples:
        name = sample.parent.name.removeprefix("length_") + "_" + sample.name
        names.append(name)
        shutil.copy2(sample, flat / name)
    generated_list = args.output / "gen_list.list"
    generated_list.write_text("\n".join(names) + "\n")
    reference_list = args.output / "gt_list.list"
    shutil.copy2(args.reference_list, reference_list)
    cluster_file = args.output / "clusters.tsv"
    with (args.output / "qtmclust.log").open("w") as log:
        subprocess.run(
            [
                args.qtmclust,
                "-dir",
                str(flat) + "/",
                str(generated_list),
                "-TMcut",
                str(args.tm_cutoff),
                "-o",
                str(cluster_file),
            ],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    align_file = args.output / "alignments.tsv"
    with align_file.open("w") as out, (args.output / "usalign.log").open("w") as err:
        subprocess.run(
            [
                args.usalign,
                "-dir1",
                str(flat) + "/",
                str(generated_list),
                "-dir2",
                str(args.reference_dir) + "/",
                str(reference_list),
                "-outfmt",
                "2",
            ],
            check=True,
            stdout=out,
            stderr=err,
        )
    nearest = defaultdict(dict)
    with align_file.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            sample = Path(row["#PDBchain1"].split(":")[0]).name
            reference = Path(row["PDBchain2"].split(":")[0]).name
            if reference in nearest[sample]:
                raise ValueError(
                    "Expected one-chain samples/references, found repeated alignment pairs."
                )
            nearest[sample][reference] = float(row["TM2"])
    if set(nearest) != set(names) or any(
        set(values) != set(references) for values in nearest.values()
    ):
        raise ValueError("Incomplete alignments: do not report partial novelty.")
    pdbtm = statistics.fmean(max(values.values()) for values in nearest.values())
    summary = {
        "n_structures": len(samples),
        "n_references": len(references),
        "diversity": len(cluster_file.read_text().splitlines()) / len(samples),
        "novelty_1_minus_pdbtm": 1.0 - pdbtm,
        "mean_max_reference_TM2": pdbtm,
        "reference_list_sha256": hashlib.sha256(
            reference_list.read_bytes()
        ).hexdigest(),
        "TM_normalization": "reference length (TM2), matching the original evaluation",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
