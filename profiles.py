"""Plot average normalized power for unique legacy train rows and new test rows."""
import argparse
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from matplotlib.ticker import PercentFormatter


def profile(path, deduplicate):
    ht = loadmat(path, variable_names=["HT"])["HT"]
    if deduplicate:
        seen = set()
        unique = []
        for i, row in enumerate(ht):
            key = hashlib.sha256(np.ascontiguousarray(row, dtype="<f4")).digest()
            if key not in seen:
                seen.add(key)
                unique.append(i)
        ht = ht[unique]
    x = ht.reshape(-1, 2, 32, 32) - 0.5
    power = (x ** 2).sum(axis=1)
    power /= power.sum(axis=(1, 2), keepdims=True)
    return len(x), power.sum(axis=1).mean(axis=0), power.sum(axis=2).mean(axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("profiles.png"))
    args = parser.parse_args()
    old = profile(args.original / "DATA_Htrainout.mat", True)
    new = profile(args.data / "DATA_Htestout.mat", False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.15))
    fig.subplots_adjust(top=0.77, bottom=0.17, left=0.075, right=0.97, wspace=0.22)
    for i, (ax, label) in enumerate(zip(axes, ["Delay tap", "Angular bin"]), 1):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e9ee")
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#bccad7")
        ax.tick_params(length=0, pad=7, colors="#425971")
        ax.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 31])
        ax.set_xlim(-0.35, 31.35)
        ax.set_ylim(bottom=0, top=max(old[i].max(), new[i].max()) * 1.1)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_xlabel(label, labelpad=8, color="#203144", fontsize=11)
        ax.plot(old[i], color="#244a78", lw=2.5, label=f"Legacy train · {old[0]:,} unique")
        ax.plot(new[i], color="#d56525", lw=1.6, linestyle="--", marker="o", ms=4,
                mfc="white", mew=1.3, label=f"Calibrated test · {new[0]:,}")
    fig.text(0.052, 0.89, "Mean normalized power", fontsize=16, weight="bold", color="#203144")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(0.985, 0.97), fontsize=10.5, labelcolor="#203144")
    fig.savefig(args.output, dpi=175, facecolor="white")


if __name__ == "__main__":
    main()
