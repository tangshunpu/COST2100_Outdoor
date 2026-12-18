# COST2100 Outdoor · 150,000 disjoint CSI samples

[**Download the dataset from Google Drive**](https://drive.google.com/file/d/1JCrCiAH7ynsc8ptr9XhnPHoBqo-D3LTo/view?usp=drivesdk) · [Test NMSE](#test-nmse) · [中文说明](README.zh-CN.md) · [File hashes](metadata/SHA256SUMS) · [Simulation settings](metadata/manifest.json)

This dataset supports CSI feedback experiments with **100,000 training, 30,000 validation and 20,000 test samples**. We simulated a fresh channel for every row using COST2100 and calibrated the simulation against statistics of the legacy Outdoor training set. The four MATLAB files use the familiar Outdoor filenames, keys and dimensions.

## Why regenerate the splits?

In our copy of the [legacy CsiNet Outdoor dataset](https://github.com/sydney222/Python_CsiNet#step2-data-preparation), every validation and test input also appeared in training. Removing those rows would leave no held-out examples. We generated all three splits with distinct seeds, user locations and channel realizations.

| Split | Rows | Unique legacy inputs | Unique released inputs | Released rows also in another split |
|---|---:|---:|---:|---:|
| Training | 100,000 | 20,009 | 100,000 | 0 |
| Validation | 30,000 | 10,003 | 30,000 | 0 |
| Test | 20,000 | 10,000 | 20,000 | 0 |

We hashed each row of `HT` after conversion to contiguous little-endian float32, the precision used by the models. None of the 150,000 rows matched an input in any of the three legacy splits. The largest absolute normalized complex inner product between a released train and test sample was 0.84481. See the [split audit](metadata/audit.json) and [legacy overlap check](metadata/overlap_original.json).

![Mean power by delay tap and angular bin for the 20,009 unique legacy training inputs and 20,000 new test inputs](metadata/profiles.png)

Each curve averages per-sample power normalized over the retained 32 × 32 complex coefficients. The profiles agree closely. These two averages cannot establish equality of the full channel distributions.

## Download and check

Download [COST2100-Calibrated-Outdoor-150k.zip](https://drive.google.com/file/d/1JCrCiAH7ynsc8ptr9XhnPHoBqo-D3LTo/view?usp=drivesdk) (3,752,989,786 bytes) into this repository. The ZIP contains the four matrices, per-sample CSVs, the manifest, checksums and an audit. Keep the extracted files separate from legacy files with the same names.

With Python 3.11 or later, run the following from this directory.

```bash
python -m pip install -r requirements.txt
sha256sum -c metadata/COST2100-Calibrated-Outdoor-150k.zip.sha256
unzip COST2100-Calibrated-Outdoor-150k.zip
python verify.py cost2100-calibrated-ft/data
```

The verifier checks the release hashes, MATLAB keys, shapes, ranges, unique seeds and locations, and duplicate rows within and across splits. To compare your own legacy Outdoor files, append `--original /path/to/legacy/COST2100`. The comparison reads the three legacy `HT` files.

## Load the data

| File | MATLAB key | Shape | Stored type |
|---|---|---:|---|
| `DATA_Htrainout.mat` | `HT` | 100,000 × 2,048 | float64 |
| `DATA_Hvalout.mat` | `HT` | 30,000 × 2,048 | float64 |
| `DATA_Htestout.mat` | `HT` | 20,000 × 2,048 | float64 |
| `DATA_HtestFout_all.mat` | `HF_all` | 20,000 × 4,000 | complex128 |

```python
from pathlib import Path
import numpy as np
from scipy.io import loadmat

data = Path("cost2100-calibrated-ft/data")
ht = loadmat(data / "DATA_Htestout.mat")["HT"]
x = ht.astype(np.float32).reshape(-1, 2, 32, 32, order="C")
h = (x[:, 0] - 0.5) + 1j * (x[:, 1] - 0.5)
hf = loadmat(data / "DATA_HtestFout_all.mat")["HF_all"].reshape(-1, 32, 125)
print(x.shape, h.shape, hf.shape)
```

Use `x` for a model expecting normalized real and imaginary components. Use `h` for complex-domain NMSE. The spatial axis comes before the delay axis. The rows of `hf` match the test rows and provide a reference for frequency-domain correlation (ρ). Each reference has a positive sample-specific scale, so it cannot recover absolute path loss. The zero-based rows of each `*_samples.csv` record the seed, position, ray count, peak magnitude and fraction of energy retained.

## Test NMSE

Test NMSE in dB on the 20,000 released test samples. Lower is better. **Bold** marks the best result in each column.

| Model | 1/4 Zero-shot | 1/4 FT100 | 1/16 Zero-shot | 1/16 FT100 |
|---|---:|---:|---:|---:|
| LRP (r16-d512) | −6.813 | −8.176 | −3.600 | −3.926 |
| CsiNet | −4.999 | −7.944 | −2.030 | −3.961 |
| DCRNetV2-unified | −5.671 | −9.220 | −1.798 | −4.369 |
| DCRNetV2-large-O | −5.898 | −9.265 | −1.826 | −4.375 |
| DCRNetV2-3350m | — | — | −3.275 | −5.416 |
| CSI-StripeFormer | −4.470 | **−12.209** | −2.258 | −5.128 |
| TransNet (`batch_first=True`) | **−7.372** | −12.063 | **−6.327** | **−7.372** |

- **Zero-shot** uses the pretrained Outdoor weights directly. For **FT100**, we fine-tuned each candidate for 100 epochs on the released training split and selected the learning rate and checkpoint with the lowest validation NMSE. DCRNetV2-3350m was evaluated only at 1/16.
- **TransNet** uses `batch_first=True` throughout, so attention stays within each CSI sample. Its zero-shot results use the original pretrained weights with this setting enabled.
- **Aggregation** follows the test file order. We averaged per-sample linear NMSE within each group of 200, converted each mean to dB, then averaged the 100 group scores.

## Simulation and scope

This is an independent, statistically calibrated reconstruction of Outdoor. The original data-generation script was unavailable. The overlap findings apply to the files identified by the [legacy SHA-256 checksums](metadata/original.sha256).

| Setting | Value used in this release |
|---|---|
| Channel model | COST2100 v2.3.5, `SemiUrban_300MHz`, LOS, static single link |
| Frequency grid | 275–295 MHz including both endpoints, 285 MHz center, 257 tones spaced by 78,125 Hz |
| Array | 32 half-wavelength-spaced elements, steering from mobile-side arrival azimuth |
| Geometry | BS at origin, mobile height 0 m, independent absolute x and y coordinates uniform on [80, 200] m, random signs |
| Preprocessing | Centered orthonormal spatial FFT, 257-point delay IFFT, first 32 taps |
| Normalization | Divide by twice the peak magnitude over the full angle-delay matrix, then add 0.5 to each real and imaginary component |
| Training seeds | 96,060,001–96,160,000 |
| Validation seeds | 96,160,001–96,190,000 |
| Test seeds | 96,040,001–96,060,000 |

The mobile-side angle convention and four corner regions are empirical calibration choices. Please report the **285 MHz, 257-tone** configuration when using these data. The scenario name alone does not specify the actual frequency grid. For transfer experiments, distinguish evaluation with frozen legacy weights from fine-tuning on these new splits. Select checkpoints using validation data only.

## Reproduce the simulation

You can regenerate the data without downloading any legacy CSI. Install GNU Octave, Git and the Python requirements, then run the following in a fresh checkout.

```bash
git clone --no-checkout https://github.com/cost2100/cost2100.git upstream
git -C upstream checkout --detach d97580cb5d6760df109bd375ab7d88a1d500ac99
python generate.py --jobs 8
python verify.py generated
```

The generator uses `octave-cli` by default. Set `OCT` to its executable path if needed. The `--jobs` option controls concurrent Octave processes. The script caches 100-sample path blocks in `build/` and writes the matrices and metadata to `generated/`. An interrupted run can reuse complete blocks. Start in a fresh checkout if changing the simulation code. Allow about 10 GB of free space for generation.

The release environment used GNU Octave 8.4.0, Python 3.12, NumPy 1.26.4 and SciPy 1.17.1. Numerical libraries can affect exact bytes. If a local regeneration differs, `python verify.py generated --regenerated` checks structure and disjointness without comparing release hashes. For the downloaded archive, always use the default hash check.

The test split uses the upstream channel calculation and direct frequency response. Training and validation use a vectorized single-link calculation and factorized phase terms. The generator compares the vectorized result against the upstream implementation for the first five seeds of each of those splits.

To recreate the profile plot, install Matplotlib and run `python profiles.py cost2100-calibrated-ft/data --original /path/to/legacy/COST2100 --output profiles.png`.

## Attribution

The generator uses the [COST2100 channel model](https://github.com/cost2100/cost2100/tree/d97580cb5d6760df109bd375ab7d88a1d500ac99/matlab). The adapted single-link calculation in [one_link.m](octave/one_link.m) credits the upstream authors and carries the [GNU GPL v3 or later](octave/COPYING).

When using the channel model, please cite L. Liu et al., “The COST 2100 MIMO channel model,” *IEEE Wireless Communications*, 19(6), 92–99, 2012. Identify the dataset by its repository URL and [archive SHA-256](metadata/COST2100-Calibrated-Outdoor-150k.zip.sha256) to distinguish the splits.
