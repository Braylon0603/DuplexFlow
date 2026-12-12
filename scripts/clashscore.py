"""Run an installed Phenix/MolProbity without machine-specific shell paths."""

import argparse
import csv
import json
import re
import statistics
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def score_one(path, executable, logs, omit_o2):
    with tempfile.TemporaryDirectory(prefix="duplexflow-molprobity-") as directory:
        pdb = Path(directory) / "input.pdb"
        lines = path.read_text().splitlines(keepends=True)
        pdb.write_text(
            "".join(
                line
                for line in lines
                if not (
                    omit_o2
                    and line.startswith(("ATOM  ", "HETATM"))
                    and line[12:16].strip() == "O2'"
                )
            )
        )
        result = subprocess.run(
            [executable, str(pdb)], cwd=directory, text=True, capture_output=True
        )
    text = result.stdout + result.stderr
    log = logs / (path.parent.name + "__" + path.stem + ".log")
    log.write_text(text)
    match = re.search(r"Clashscore\s*=\s*([0-9.]+)", text)
    if result.returncode or match is None:
        raise RuntimeError(f"MolProbity failed for {path}; see {log}")
    return {"pdb": str(path), "clashscore": float(match.group(1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--executable", default="phenix.molprobity")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument(
        "--omit-o2-prime",
        action="store_true",
        help="Use the manuscript backbone convention only on backbone-only input PDBs",
    )
    args = parser.parse_args()
    paths = sorted(
        path.resolve()
        for path in args.input_dir.rglob("*.pdb")
        if not path.stem.endswith("_traj")
    )
    if not paths:
        parser.error("No PDB structures found.")
    if args.jobs < 1:
        parser.error("--jobs must be positive.")
    logs = args.output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(
            pool.map(
                lambda p: score_one(p, args.executable, logs, args.omit_o2_prime), paths
            )
        )
    with (args.output / "clashscores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pdb", "clashscore"])
        writer.writeheader()
        writer.writerows(rows)
    values = [row["clashscore"] for row in rows]
    summary = {
        "n": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "omit_o2_prime": args.omit_o2_prime,
        "executable": args.executable,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
