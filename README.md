# COST2100 Outdoor · 150,000 disjoint CSI samples

[**Download the dataset from Google Drive**](https://drive.google.com/file/d/1JCrCiAH7ynsc8ptr9XhnPHoBqo-D3LTo/view?usp=drivesdk) · [Test NMSE](#test-nmse) · [中文说明](README.zh-CN.md) · [File hashes](metadata/SHA256SUMS) · [Simulation settings](metadata/manifest.json)

COST2100 Outdoor provides **150,000 unique CSI samples** for CSI feedback experiments. The four MATLAB files use the same filenames, variables and shapes as CsiNet.

## Why regenerate the splits?

In the [original CsiNet Outdoor dataset](https://github.com/sydney222/Python_CsiNet#step2-data-preparation), all 30,000 validation samples and all 20,000 test samples also appear in the training set.

To evaluate models on unseen channels, we regenerated all three sets using a different random seed and user location for each sample. The new sets have **no overlap**.

| Split | Samples | Unique in CsiNet | Unique in this dataset |
|---|---:|---:|---:|
| Training | 100,000 | 20,009 | 100,000 |
| Validation | 30,000 | 10,003 | 30,000 |
| Test | 20,000 | 10,000 | 20,000 |

We converted each `HT` row to float32 and compared SHA-256 hashes. None of the new samples matched an original sample.

[Original file hashes](metadata/original.sha256) · [Split checks](metadata/audit.json) · [Comparison with CsiNet](metadata/overlap_original.json)

## Power profiles

We calibrated the simulation using the original training set. The plot compares the average power by delay tap and angular bin in the original training set and the new test set.

![Mean normalized power of 20,009 unique CsiNet training samples and 20,000 new test samples](metadata/profiles.png)

## Download and check

Save [COST2100-Calibrated-Outdoor-150k.zip](https://drive.google.com/file/d/1JCrCiAH7ynsc8ptr9XhnPHoBqo-D3LTo/view?usp=drivesdk) (3.75 GB) in the repository root. Run these commands with Python 3.11 or later.

```bash
python -m pip install -r requirements.txt
sha256sum -c metadata/COST2100-Calibrated-Outdoor-150k.zip.sha256
unzip COST2100-Calibrated-Outdoor-150k.zip
python verify.py cost2100-calibrated-ft/data
```

`verify.py` checks file hashes, array shapes, value ranges, seeds, locations and duplicate samples. To compare against CsiNet, add `--original /path/to/legacy/COST2100` to the last command.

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

- `x` is the model input. Its axes are sample, real or imaginary component, angle and delay.
- `h` is the complex channel used to compute NMSE.
- `hf` is the frequency reference for correlation (ρ). Per-sample normalization removes absolute path loss.

Each `*_samples.csv` lists the seed, user position, ray count, peak magnitude and retained energy fraction for each row.

## Test NMSE

We evaluated all models on the same 20,000 test samples. Lower NMSE (dB) is better. **Bold** marks the best score in each column.

| Model | 1/4 Zero-shot | 1/4 FT100 | 1/16 Zero-shot | 1/16 FT100 |
|---|---:|---:|---:|---:|
| LRP (r16-d512) | −6.813 | −8.176 | −3.600 | −3.926 |
| CsiNet | −4.999 | −7.944 | −2.030 | −3.961 |
| DCRNetV2-unified | −5.671 | −9.220 | −1.798 | −4.369 |
| DCRNetV2-large-O | −5.898 | −9.265 | −1.826 | −4.375 |
| DCRNetV2-XL | — | — | −3.275 | −5.416 |
| CSI-StripeFormer | −4.470 | **−12.209** | −2.258 | −5.128 |
| TransNet (`batch_first=True`) | **−7.372** | −12.063 | **−6.327** | **−7.372** |

- **Zero-shot** evaluates the original Outdoor weights directly.
- For **FT100**, we fine-tuned each model for 100 epochs per learning rate. We selected the learning rate and checkpoint with the lowest validation NMSE.
- **TransNet** uses `batch_first=True` so attention stays within each sample.
- **DCRNetV2-XL** was evaluated at 1/16 only.

We average linear NMSE over each group of 200 consecutive samples, convert each mean to dB and average the 100 group scores.

## Simulation settings

| Setting | Value |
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

## Reproduce the simulation

Install Git, GNU Octave and the Python dependencies above. Allow about 10 GB of free space.

```bash
git clone --no-checkout https://github.com/cost2100/cost2100.git upstream
git -C upstream checkout --detach d97580cb5d6760df109bd375ab7d88a1d500ac99
python generate.py --jobs 8
python verify.py generated
```

The generator caches blocks of 100 samples in `build/` and saves the dataset in `generated/`. Rerun the same command to resume. Use a fresh checkout after changing the simulation.

- `--jobs` sets the number of parallel Octave processes.
- `OCT` sets the Octave executable. The default is `octave-cli`.
- `python verify.py generated --regenerated` checks the generated data for format errors and duplicates without comparing file hashes.

We used GNU Octave 8.4.0, Python 3.12, NumPy 1.26.4 and SciPy 1.17.1.

To reproduce the plot, install Matplotlib and run `python profiles.py cost2100-calibrated-ft/data --original /path/to/legacy/COST2100 --output profiles.png`.

## Attribution

The generator uses the [COST2100 channel model](https://github.com/cost2100/cost2100/tree/d97580cb5d6760df109bd375ab7d88a1d500ac99/matlab). The adapted single-link calculation in [one_link.m](octave/one_link.m) credits the upstream authors and carries the [GNU GPL v3 or later](octave/COPYING).

L. Liu et al., “The COST 2100 MIMO channel model,” *IEEE Wireless Communications*, 19(6), 92–99, 2012.

[Dataset SHA-256](metadata/COST2100-Calibrated-Outdoor-150k.zip.sha256)
