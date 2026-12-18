"""Recreate the 150,000 calibrated Outdoor snapshots in deterministic chunks."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

# One BLAS thread per subprocess or rendering worker.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.io import loadmat

REV = "d97580cb5d6760df109bd375ab7d88a1d500ac99"
ROOT = Path(__file__).resolve().parent


def simulate(first):
    output = Path(f"build/paths-{first:05d}.mat")
    if not output.exists():
        subprocess.run(
            [os.environ.get("OCT", "octave-cli"), "-qf", "--eval",
             f"addpath('octave'); simulate({first},100)"],
            check=True,
        )
    data = loadmat(output, variable_names=["seeds", "pos", "sizes"])
    expected = 96040000 + np.arange(first, first + 100)
    if not np.array_equal(data["seeds"].ravel(), expected) or data["pos"].shape != (100, 3):
        raise ValueError(f"Invalid cached paths in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1),
                        help="Concurrent Octave workers (default up to 8)")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    os.chdir(ROOT)
    if Path("generated").exists():
        parser.error("generated/ already exists. Use a fresh directory to regenerate.")
    git = ["git", "-C", "upstream"]
    commit = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    if commit != REV or subprocess.check_output(git + ["status", "--porcelain", "--", "matlab"]):
        parser.error(f"Check out a clean copy of COST2100 at {REV} in upstream/")
    Path("build").mkdir(exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, _ in enumerate(pool.map(simulate, range(1, 150001, 100)), 1):
            if i % 50 == 0:
                print(f"Simulated {100*i:,} / 150,000", flush=True)

    from render import export
    export(min(args.jobs, 10))


if __name__ == "__main__":
    main()
