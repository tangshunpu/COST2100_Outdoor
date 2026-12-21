# COST2100 Outdoor

[![Original code and docs: MITNC-1.0](https://img.shields.io/badge/Original%20code%20%26%20docs-MITNC--1.0-blue)](LICENSE) [![Upstream-derived one_link.m: GPL-3.0-or-later](https://img.shields.io/badge/one__link.m-GPL--3.0--or--later-orange)](octave/COPYING)

[Test NMSE](#test-nmse) · [中文说明](README.zh-CN.md) · [Outdoor simulation settings](metadata/manifest.json)

## Downloads

| Google Drive | Contents | Size | SHA-256 |
|---|---|---:|---|
| [**COST2100 Fixed**](https://drive.google.com/file/d/17stcH0vjgPLL_pA8pAyf62qOwK1UpsmU/view?usp=drivesdk) | Original Indoor + corrected Outdoor | 7.12 GB | [ZIP](metadata/COST2100-Fixed.zip.sha256) · [Files](metadata/fixed.sha256) |
| [Outdoor only](https://drive.google.com/file/d/1JCrCiAH7ynsc8ptr9XhnPHoBqo-D3LTo/view?usp=drivesdk) | Corrected Outdoor | 3.75 GB | [ZIP](metadata/COST2100-Calibrated-Outdoor-150k.zip.sha256) · [Files](metadata/SHA256SUMS) |

Both downloads contain the same 150,000 Outdoor samples in CsiNet format. **COST2100 Fixed** also includes the four original [CsiNet Indoor files](https://github.com/sydney222/Python_CsiNet#step2-data-preparation), unchanged. Each scenario has 100,000 training, 30,000 validation and 20,000 test samples. All 300,000 inputs are unique.

## Why regenerate Outdoor?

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

Save one ZIP from [Downloads](#downloads) in the repository root. Run the commands for that ZIP.

**COST2100 Fixed** extracts all eight MATLAB files into `COST2100-Fixed/`.

```bash
sha256sum -c metadata/COST2100-Fixed.zip.sha256
unzip COST2100-Fixed.zip
(cd COST2100-Fixed && sha256sum -c SHA256SUMS)
```

**Outdoor only** extracts the four Outdoor MATLAB files into `cost2100-calibrated-ft/data/`.

```bash
sha256sum -c metadata/COST2100-Calibrated-Outdoor-150k.zip.sha256
unzip COST2100-Calibrated-Outdoor-150k.zip
(cd cost2100-calibrated-ft/data && sha256sum -c SHA256SUMS)
```

To check the Outdoor splits for duplicates, use Python 3.11 or later. For the Outdoor-only ZIP, replace `COST2100-Fixed` with `cost2100-calibrated-ft/data`.

```bash
python -m pip install -r requirements.txt
python verify.py COST2100-Fixed
```

Add `--original /path/to/legacy/COST2100` to compare against the original Outdoor files.

## Load the data

The table lists the Outdoor files. In the full ZIP, set `scenario = "in"` in the example to load Indoor.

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

data = Path("COST2100-Fixed")  # Outdoor only: Path("cost2100-calibrated-ft/data")
scenario = "out"
ht = loadmat(data / f"DATA_Htest{scenario}.mat")["HT"]
x = ht.astype(np.float32).reshape(-1, 2, 32, 32, order="C")
h = (x[:, 0] - 0.5) + 1j * (x[:, 1] - 0.5)
hf = loadmat(data / f"DATA_HtestF{scenario}_all.mat")["HF_all"].reshape(-1, 32, 125)
print(x.shape, h.shape, hf.shape)
```

- `x` is the model input. Its axes are sample, real or imaginary component, angle and delay.
- `h` is the complex channel used to compute NMSE.
- `hf` is the frequency reference for correlation (ρ). Per-sample normalization removes absolute path loss.

For Outdoor, each `*_samples.csv` lists the seed, user position, ray count, peak magnitude and retained energy fraction for each row.

## Test NMSE

Both Outdoor test sets contain 20,000 samples. Lower NMSE (dB) is better. The change in parentheses is **Δ = corrected NMSE − original NMSE**. A positive value means higher error. Bold marks the lowest FLOPs and the lowest corrected NMSE in each column.

| Model | 1/4 FLOPs | 1/4 Original | 1/4 ZT (Δ) | 1/4 FT100 (Δ) | 1/16 FLOPs | 1/16 Original | 1/16 ZT (Δ) | 1/16 FT100 (Δ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRP (r16-d512) | **2.72M** | −9.038 | −6.813 (+2.225) | −8.176 (+0.861) | **1.54M** | −4.190 | −3.600 (+0.590) | −3.926 (+0.264) |
| CsiNet | 5.41M | −8.754 | −4.999 (+3.755) | −7.944 (+0.810) | 3.84M | −4.510 | −2.030 (+2.480) | −3.961 (+0.549) |
| DCRNetV2-unified | 6.59M | −12.987 | −5.671 (+7.316) | −9.220 (+3.767) | 3.66M | −5.846 | −1.798 (+4.048) | −4.369 (+1.476) |
| DCRNetV2-large-O | 8.25M | −13.354 | −5.898 (+7.456) | −9.265 (+4.089) | 3.93M | −5.914 | −1.826 (+4.088) | −4.375 (+1.539) |
| DCRNetV2-XL | 3.351G | — | — | — | 3.345G | −17.183 | −3.275 (+13.908) | −5.416 (+11.767) |
| CSI-StripeFormer | 3.354G | −23.084 | −4.470 (+18.615) | **−12.209** (+10.875) | 3.352G | −20.318 | −2.258 (+18.060) | −5.128 (+15.190) |
| TransNet | 35.72M | −14.048 | **−7.372** (+6.676) | −12.063 (+1.985) | 34.14M | −7.567 | **−6.327** (+1.241) | **−7.372** (+0.195) |

- **Original and zero-shot (ZT)** use the same pretrained weights on the original and corrected test sets, respectively.
- **FT100** starts from those weights. We fine-tuned for 100 epochs per learning rate on the corrected training set and selected the checkpoint with the lowest validation NMSE.

We profiled DCRNetV2-XL and CSI-StripeFormer on one `2 × 32 × 32` input, counting one multiply–accumulate as one operation. All other FLOPs come from the paper.

We average linear NMSE over each group of 200 consecutive samples, convert each mean to dB and average the 100 group scores. We calculate changes before rounding. [Download the scores, selected epochs and checkpoint hashes](metadata/outdoor-matched.csv) · [LaTeX table](metadata/outdoor-matched.tex)

### Model scaling and overfitting

At 1/16, scaling DCRNetV2 from unified to XL reduced NMSE by **11.34 dB** on the original test set but only **1.48 dB** on the corrected test set in zero-shot evaluation. CSI-StripeFormer uses about as many FLOPs as XL. Its advantage over DCRNetV2-unified fell from **14.47 dB** to **0.46 dB**.

Every original test sample also appeared in training. Both large models gained far more on these repeated samples than on unseen channels, a sign of overfitting. **The original test set overstated the generalization gains from scaling.**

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

To reproduce the plot, install Matplotlib and run `python profiles.py COST2100-Fixed --original /path/to/legacy/COST2100 --output profiles.png`.

## License

The original portions of this documentation and the standalone Python utilities use the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). The `octave/` directory, upstream model, linked datasets, and other third-party material are not relicensed. The GPL terms on [`octave/one_link.m`](octave/one_link.m) are unchanged.

## Attribution

The generator uses the [COST2100 channel model](https://github.com/cost2100/cost2100/tree/d97580cb5d6760df109bd375ab7d88a1d500ac99/matlab). The adapted single-link calculation in [one_link.m](octave/one_link.m) credits the upstream authors and carries the [GNU GPL v3 or later](octave/COPYING).

L. Liu et al., “The COST 2100 MIMO channel model,” *IEEE Wireless Communications*, 19(6), 92–99, 2012.
