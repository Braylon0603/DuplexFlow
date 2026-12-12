"""
Patch existing processed pkl files to add base frame features.

Instead of reprocessing all PDB files from scratch, this script loads
each existing pkl, computes base frame features from the already-parsed
atom_positions / atom_mask / aatype / atom_deoxy fields, and writes the
updated pkl back in-place.

Added keys per pkl:
  - base_frame_rot    [N, 3, 3]  right-handed local frame (x, y, z as columns)
  - base_frame_trans  [N, 3]     base ring centroid positions
  - base_frame_mask   [N]        bool, True where a valid frame was computed
  - base_centroid     [N, 3]     alias of base_frame_trans
  - base_plane_normal [N, 3]     fitted base-plane normal vectors

Usage:
    # Dry run (print stats, don't write)
    python -m scripts.upgrade_features --dry_run

    # Patch all pkls (in-place), 16 workers
    python -m scripts.upgrade_features --num_processes 16

    # Patch all pkls, skip already-patched ones
    python -m scripts.upgrade_features --num_processes 16 --skip_existing

    # Debug: process 5 files serially
    python -m scripts.upgrade_features --debug --num_processes 1
"""

import argparse
import functools as fn
import multiprocessing as mp
import os
import pickle
import time
from typing import Optional
import numpy as np
import pandas as pd
from tqdm import tqdm
from prepare_data import add_base_frame_feats
from duplexflow.data import vocabulary as vocabulary
from duplexflow.data import nucleotide_constants as nucleotide_constants

parser = argparse.ArgumentParser()
parser.add_argument("--metadata_csv", default="metadata/rna_metadata.csv")
parser.add_argument("--num_processes", type=int, default=16)
parser.add_argument(
    "--skip_existing",
    action="store_true",
    help="Skip pkls that already have base_frame_rot.",
)
parser.add_argument(
    "--dry_run", action="store_true", help="Load and compute but do not write."
)
parser.add_argument("--debug", action="store_true", help="Process first 5 files only.")


def patch_pkl(
    pkl_path: str,
    skip_existing: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
) -> Optional[str]:
    """Load pkl, add base frame features, write back. Returns pkl_path on success."""
    try:
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        if skip_existing and "base_frame_rot" in data:
            return None
        if "atom_positions" not in data or "atom_mask" not in data:
            return None
        data = add_base_frame_feats(data)
        n_valid = int(data["base_frame_mask"].sum())
        n_total = len(data["base_frame_mask"])
        if not dry_run:
            with open(pkl_path, "wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        if verbose:
            print(
                f"  {os.path.basename(pkl_path)}: {n_valid}/{n_total} valid base frames"
            )
        return pkl_path
    except Exception as e:
        print(f"ERROR {pkl_path}: {e}")
        return None


def patch_fn(pkl_path, skip_existing=False, dry_run=False):
    return patch_pkl(pkl_path, skip_existing=skip_existing, dry_run=dry_run)


def main(args):
    df = pd.read_csv(args.metadata_csv)
    all_paths = df["processed_path"].tolist()
    if args.debug:
        all_paths = all_paths[:5]
        args.num_processes = 1
    total = len(all_paths)
    print(
        f"Patching {total} pkl files (skip_existing={args.skip_existing}, dry_run={args.dry_run}, workers={args.num_processes})"
    )
    t0 = time.time()
    if args.num_processes == 1 or args.debug:
        results = []
        for p in tqdm(all_paths):
            r = patch_pkl(
                p,
                skip_existing=args.skip_existing,
                dry_run=args.dry_run,
                verbose=args.debug,
            )
            results.append(r)
    else:
        _fn = fn.partial(
            patch_fn, skip_existing=args.skip_existing, dry_run=args.dry_run
        )
        with mp.Pool(processes=args.num_processes) as pool:
            results = list(tqdm(pool.imap(_fn, all_paths), total=total))
    succeeded = sum((1 for r in results if r is not None))
    skipped = total - succeeded
    elapsed = time.time() - t0
    print(f"\nDone. {succeeded} patched, {skipped} skipped/failed in {elapsed:.1f}s")


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    args = parser.parse_args()
    main(args)
