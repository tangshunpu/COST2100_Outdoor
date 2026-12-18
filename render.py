"""Export COST2100 rays as C-order CSI arrays compatible with Outdoor loaders."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.io import loadmat, savemat

FREQUENCIES = 275e6 + 78125.0 * np.arange(257)
COLUMNS = ["index0", "seed", "x_m", "y_m", "z_m", "n_rays", "peak", "fraction_energy_kept"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def response(rays, test):
    # Columns are departure azimuth, arrival azimuth, delay, real gain, imaginary gain.
    gains = rays[:, 3] + 1j * rays[:, 4]
    steering = np.exp(-1j * np.pi * np.outer(np.arange(32), np.cos(rays[:, 1])))
    delay = rays[:, 2]
    if test:
        phase = np.exp(-2j * np.pi * np.outer(delay, FREQUENCIES))
    else:
        # Reproduce the factorized phase computation used for train and validation.
        block = np.exp(-2j * np.pi * np.outer(delay, FREQUENCIES[::16]))
        offset = np.exp(-2j * np.pi * np.outer(delay, FREQUENCIES[:16] - FREQUENCIES[0]))
        phase = (block[:, :, None] * offset[:, None, :]).reshape(len(delay), -1)[:, :257]
    return (steering * gains) @ phase


def render(first):
    test = first <= 20000
    raw = loadmat(f"build/paths-{first:05d}.mat")
    sizes = raw["sizes"].ravel().astype(int)
    if sizes.sum() != len(raw["rays"]) or len(sizes) != 100:
        raise ValueError(f"Invalid ray counts at row {first}")
    h = np.empty((100, 32, 257), np.complex128)
    for j, paths in enumerate(np.split(raw["rays"], sizes.cumsum()[:-1])):
        h[j] = response(paths, test)
    beam = np.fft.fftshift(np.fft.fft(h, axis=1, norm="ortho"), axes=1)
    delay = np.fft.ifft(beam, axis=2)
    energy = (np.abs(delay) ** 2).sum(axis=1)
    peak = np.abs(delay).max(axis=(1, 2))
    keep = energy[:, :32].sum(axis=1) / energy.sum(axis=1)
    z = delay[:, :, :32] / (2 * peak[:, None, None])
    ht = np.stack((z.real, z.imag), axis=1).reshape(100, 2048) + 0.5
    if not (np.isfinite(ht).all() and 0 <= ht.min() <= ht.max() <= 1):
        raise ValueError(f"Invalid normalized CSI at row {first}")
    hf = None
    if test:
        tones = beam[:, :, :125]
        scale = 2 * peak / np.sum(np.abs(tones) ** 2, axis=(1, 2))
        hf = (tones * scale[:, None, None]).reshape(100, 4000)
    rows = [(int(raw["seeds"][i, 0]), *raw["pos"][i], int(sizes[i]), peak[i], keep[i])
            for i in range(100)]
    return ht, hf, rows


def write_mat(path, key, value, label):
    savemat(path, {key: value}, do_compression=False)
    # The archive uses deterministic descriptive headers in place of MAT timestamps.
    with path.open("r+b") as f:
        f.write(f"MATLAB 5.0 MAT-file, COST2100 {label}".encode().ljust(116, b" "))


def export_split(out, name, first, n, jobs):
    ht = np.empty((n, 2048), np.float64)
    test = name == "test"
    hf = np.empty((n, 4000), np.complex128) if test else None
    rows = []
    with ThreadPoolExecutor(jobs) as pool:
        for i, (x, y, meta) in enumerate(pool.map(render, range(first, first + n, 100))):
            ht[100*i:100*i+100] = x
            if test:
                hf[100*i:100*i+100] = y
            rows.extend(meta)
    with (out / f"{name}_samples.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows((i, *row) for i, row in enumerate(rows))
    label = "independent Outdoor 20k test" if test else f"Outdoor calibrated {name} {n}"
    write_mat(out / f"DATA_H{name}out.mat", "HT", ht, label)
    if test:
        write_mat(out / "DATA_HtestFout_all.mat", "HF_all", hf, label)
    return float(np.mean([r[-1] for r in rows]))


def export(jobs):
    info = json.loads(Path("metadata/manifest.json").read_text())
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        out = Path(tmp) / "data"
        out.mkdir()
        for name in ("test", "train", "val"):
            start = info["seed"][name][0] - 96040000
            retained = export_split(out, name, start, info["counts"][name], jobs)
            if name == "test":
                info["test_mean_energy_retained"] = retained
            else:
                item = next(r for r in info["files"] if r["file"] == f"DATA_H{name}out.mat")
                item["mean_energy_retained"] = retained
            print(f"{name} mean energy retained {retained:.6f}", flush=True)
        checks = {p.name: digest(p) for p in out.iterdir()}
        for rec in info["files"]:
            rec["sha256"] = checks[rec["file"]]
        manifest = out / "manifest.json"
        manifest.write_text(json.dumps(info, indent=2) + "\n")
        checks[manifest.name] = digest(manifest)
        (out / "SHA256SUMS").write_text("".join(f"{checks[f]}  {f}\n" for f in sorted(checks)))
        out.rename("generated")
    print("Export complete in generated/")
