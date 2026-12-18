"""Check the calibrated Outdoor archive and optionally compare a legacy copy."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

META = Path(__file__).resolve().parent / "metadata"
INFO = json.loads((META / "manifest.json").read_text())


def check_files(folder, sums):
    for line in sums.read_text().splitlines():
        expected, name = line.split()
        with (folder / name).open("rb") as fh:
            actual = hashlib.file_digest(fh, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
        print(f"{name}  OK", flush=True)


def hashes(path, count):
    ht = loadmat(path, variable_names=["HT"])["HT"]
    if ht.shape != (count, 2048) or ht.dtype != np.float64:
        raise ValueError(f"Unexpected HT shape or dtype in {path}")
    result = []
    for i in range(0, count, 1000):
        batch = np.ascontiguousarray(ht[i:i+1000], dtype="<f4")
        if not (np.isfinite(batch).all() and 0 <= batch.min() <= batch.max() <= 1):
            raise ValueError(f"Nonfinite or out-of-range value in {path}")
        result.extend(hashlib.sha256(row).digest() for row in batch)
    return result


def check_metadata(folder, split, positions, seeds):
    first, last = INFO["seed"][split]
    with (folder / f"{split}_samples.csv").open(newline="") as f:
        rows = csv.DictReader(f)
        for i, (seed, row) in enumerate(zip(range(first, last + 1), rows, strict=True)):
            xy = float(row["x_m"]), float(row["y_m"])
            if (int(row["index0"]) != i or int(row["seed"]) != seed or
                    float(row["z_m"]) != 0 or not all(80 <= abs(x) <= 200 for x in xy) or
                    not 0 < float(row["fraction_energy_kept"]) <= 1):
                raise ValueError(f"Invalid metadata in {split} at row {i}")
            if xy in positions or seed in seeds:
                raise ValueError(f"Reused position or seed in {split} at row {i}")
            positions.add(xy)
            seeds.add(seed)


def audit(folder, original=None):
    positions, seeds, unique = set(), set(), {}
    for name, count in INFO["counts"].items():
        check_metadata(folder, name, positions, seeds)
        unique[name] = set(hashes(folder / f"DATA_H{name}out.mat", count))
        print(f"{name:5}  {len(unique[name]):,} unique inputs / {count:,} rows", flush=True)
        if len(unique[name]) != count:
            raise ValueError(f"Duplicates within {name}")
    for a, b in itertools.combinations(unique, 2):
        if unique[a] & unique[b]:
            raise ValueError(f"Overlap between {a} and {b}")
    print(f"Disjoint splits, {len(seeds):,} distinct seeds and {len(positions):,} positions")
    hf = loadmat(folder / "DATA_HtestFout_all.mat", variable_names=["HF_all"])["HF_all"]
    if hf.shape != (20000, 4000) or hf.dtype != np.complex128 or not np.isfinite(hf).all():
        raise ValueError("Invalid frequency reference")
    del hf
    if original:
        new = set.union(*unique.values())
        old_train = set()
        for name, count in INFO["counts"].items():
            rows = hashes(original / f"DATA_H{name}out.mat", count)
            ids = set(rows)
            if name == "train":
                old_train = ids
            seen = sum(x in old_train for x in rows)
            shared = len(ids & new)
            print(f"Original {name:5}  unique {len(ids):,}  rows in original train {seen:,}"
                  f"  unique inputs shared with release {shared:,}")
            if shared:
                raise ValueError(f"Overlap with provided original {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory containing the four released MAT files")
    parser.add_argument("--original", type=Path, help="Optional directory with legacy Outdoor HT files")
    parser.add_argument("--regenerated", action="store_true",
                        help="Audit a local simulation without requiring byte equality to the release")
    args = parser.parse_args()
    if not args.regenerated:
        check_files(args.data, META / "SHA256SUMS")
    else:
        print("Local simulation mode. Skipping release SHA-256 comparison.")
    audit(args.data, args.original)


if __name__ == "__main__":
    main()
