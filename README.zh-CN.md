# COST2100 Outdoor 校准版数据集

[测试集 NMSE](#测试集-nmse) · [English](README.md) · [Outdoor 仿真参数](metadata/manifest.json)

## 数据下载

| Google Drive | 内容 | 大小 | SHA-256 |
|---|---|---:|---|
| [**COST2100 Fixed 完整版**](https://drive.google.com/file/d/17stcH0vjgPLL_pA8pAyf62qOwK1UpsmU/view?usp=drivesdk) | 原版 Indoor + 修正版 Outdoor | 7.12 GB | [压缩包](metadata/COST2100-Fixed.zip.sha256) · [文件](metadata/fixed.sha256) |
| [仅 Outdoor](https://drive.google.com/file/d/1JCrCiAH7ynsc8ptr9XhnPHoBqo-D3LTo/view?usp=drivesdk) | 修正版 Outdoor | 3.75 GB | [压缩包](metadata/COST2100-Calibrated-Outdoor-150k.zip.sha256) · [文件](metadata/SHA256SUMS) |

两个压缩包中的 15 万条 Outdoor 样本完全相同，均沿用 CsiNet 的文件格式。**COST2100 Fixed 完整版**还包含 [CsiNet 原版 Indoor](https://github.com/sydney222/Python_CsiNet#step2-data-preparation) 的 4 个文件，内容保持不变。每个场景各有 10 万条训练样本、3 万条验证样本和 2 万条测试样本，合计 30 万条，互不重复。

## 为什么重新生成 Outdoor

[原版 CsiNet Outdoor 数据集](https://github.com/sydney222/Python_CsiNet#step2-data-preparation)的 3 万条验证样本和 2 万条测试样本全部出现在训练集中。

为了测试模型对新信道的泛化能力，我们重新生成了训练集、验证集和测试集。每条样本使用不同的随机种子和用户位置，三个集合之间**没有重复样本**。

| 划分 | 样本总数 | 原版去重后 | 新版去重后 |
|---|---:|---:|---:|
| 训练集 | 100,000 | 20,009 | 100,000 |
| 验证集 | 30,000 | 10,003 | 30,000 |
| 测试集 | 20,000 | 10,000 | 20,000 |

我们将 `HT` 转为 float32，逐行计算 SHA-256。新版的 15 万条样本与原版数据也没有重复。

[原版文件校验值](metadata/original.sha256) · [新版查重结果](metadata/audit.json) · [新旧数据交叉查重](metadata/overlap_original.json)

## 新旧数据的功率分布

我们用原版训练集的统计特征校准仿真参数。下图显示，新版测试集与原版训练集的平均时延功率分布和角度功率分布接近。

![原版训练集去重后的 20,009 条样本与新版测试集 20,000 条样本的平均归一化功率](metadata/profiles.png)

## 下载与校验

从[数据下载](#数据下载)中任选一个压缩包，放到仓库根目录，执行对应命令。

**COST2100 Fixed 完整版**解压后，8 个 MATLAB 文件都在 `COST2100-Fixed/` 中。

```bash
sha256sum -c metadata/COST2100-Fixed.zip.sha256
unzip COST2100-Fixed.zip
(cd COST2100-Fixed && sha256sum -c SHA256SUMS)
```

**仅 Outdoor** 解压后，4 个 MATLAB 文件都在 `cost2100-calibrated-ft/data/` 中。

```bash
sha256sum -c metadata/COST2100-Calibrated-Outdoor-150k.zip.sha256
unzip COST2100-Calibrated-Outdoor-150k.zip
(cd cost2100-calibrated-ft/data && sha256sum -c SHA256SUMS)
```

使用 Python 3.11 或更高版本检查 Outdoor 的重复样本。如果只下载了 Outdoor，将下方的 `COST2100-Fixed` 换成 `cost2100-calibrated-ft/data`。

```bash
python -m pip install -r requirements.txt
python verify.py COST2100-Fixed
```

在最后一条命令后加上 `--original /path/to/legacy/COST2100`，即可与原版 Outdoor 交叉查重。

## 数据格式

下表列出 Outdoor 文件。下载完整包后，把示例中的 `scenario` 改为 `"in"` 就能读取 Indoor。

| 文件名 | MATLAB 变量 | 形状 | 类型 |
|---|---|---:|---|
| `DATA_Htrainout.mat` | `HT` | 100,000 × 2,048 | float64 |
| `DATA_Hvalout.mat` | `HT` | 30,000 × 2,048 | float64 |
| `DATA_Htestout.mat` | `HT` | 20,000 × 2,048 | float64 |
| `DATA_HtestFout_all.mat` | `HF_all` | 20,000 × 4,000 | complex128 |

```python
from pathlib import Path
import numpy as np
from scipy.io import loadmat

data = Path("COST2100-Fixed")  # 仅 Outdoor 时改用 Path("cost2100-calibrated-ft/data")
scenario = "out"
ht = loadmat(data / f"DATA_Htest{scenario}.mat")["HT"]
x = ht.astype(np.float32).reshape(-1, 2, 32, 32, order="C")
h = (x[:, 0] - 0.5) + 1j * (x[:, 1] - 0.5)
hf = loadmat(data / f"DATA_HtestF{scenario}_all.mat")["HF_all"].reshape(-1, 32, 125)
print(x.shape, h.shape, hf.shape)
```

- `x` 是模型输入，维度依次为样本、实虚部、角度、时延。
- `h` 是计算 NMSE 使用的复数信道。
- `hf` 是计算频域相关系数 ρ 的参考信道。逐样本归一化去除了绝对路径损耗信息。

Outdoor 的 `*_samples.csv` 文件逐行记录随机种子、用户位置、路径数、峰值和保留能量比例。

## 测试集 NMSE

所有模型使用相同的 2 万条 Outdoor 测试样本。NMSE 单位为 dB，越低越好。**粗体**表示该列最优。

| 模型 | 1/4 Zero-shot | 1/4 FT100 | 1/16 Zero-shot | 1/16 FT100 |
|---|---:|---:|---:|---:|
| LRP (r16-d512) | −6.813 | −8.176 | −3.600 | −3.926 |
| CsiNet | −4.999 | −7.944 | −2.030 | −3.961 |
| DCRNetV2-unified | −5.671 | −9.220 | −1.798 | −4.369 |
| DCRNetV2-large-O | −5.898 | −9.265 | −1.826 | −4.375 |
| DCRNetV2-XL | — | — | −3.275 | −5.416 |
| CSI-StripeFormer | −4.470 | **−12.209** | −2.258 | −5.128 |
| TransNet (`batch_first=True`) | **−7.372** | −12.063 | **−6.327** | **−7.372** |

- **Zero-shot** 直接测试原版 Outdoor 预训练权重。
- **FT100** 在新训练集上按每个候选学习率分别微调 100 轮，选用验证集 NMSE 最低的那组权重。
- **TransNet** 启用 `batch_first=True`，仅在单条样本内计算注意力。
- **DCRNetV2-XL** 只测试了 1/16。

按测试集顺序，每 200 条样本先求线性 NMSE 的均值，再转为 dB，最后对 100 组结果取平均。

## 仿真设置

| 参数 | 设置 |
|---|---|
| 信道模型 | COST2100 v2.3.5，`SemiUrban_300MHz`，LOS，单链路静态快照 |
| 频率 | 275–295 MHz，含两个端点，中心 285 MHz，共 257 个频点，间隔 78,125 Hz |
| 阵列 | 32 阵元半波长间距 ULA，使用移动端到达方位角 |
| 位置 | 基站在原点，移动端高度为 0，横纵坐标绝对值分别在 80–200 米内独立均匀采样，符号各自随机 |
| 处理 | 空间维正交归一化 FFT 并居中，频率维做 257 点 IFFT，保留前 32 个时延抽头 |
| 归一化 | 除以完整角度时延矩阵峰值幅度的两倍，实部和虚部分别加 0.5 |
| 训练种子 | 96,060,001–96,160,000 |
| 验证种子 | 96,160,001–96,190,000 |
| 测试种子 | 96,040,001–96,060,000 |

## 复现

安装 Git、GNU Octave 和上面的 Python 依赖，预留约 10 GB 空间。

```bash
git clone --no-checkout https://github.com/cost2100/cost2100.git upstream
git -C upstream checkout --detach d97580cb5d6760df109bd375ab7d88a1d500ac99
python generate.py --jobs 8
python verify.py generated
```

生成程序每 100 条样本在 `build/` 中缓存一组路径，最终数据保存在 `generated/`。中断后可用相同命令继续生成。修改仿真代码后请在新目录中运行。

- `--jobs` 设置并行运行的 Octave 进程数。
- 环境变量 `OCT` 指定 Octave 可执行文件，默认为 `octave-cli`。
- `python verify.py generated --regenerated` 检查生成数据的格式和重复情况，跳过文件哈希比对。

生成环境为 GNU Octave 8.4.0、Python 3.12、NumPy 1.26.4 和 SciPy 1.17.1。

安装 Matplotlib 后，运行 `python profiles.py COST2100-Fixed --original /path/to/legacy/COST2100 --output profiles.png` 可复现功率分布图。

## 来源

仿真使用 [COST2100 信道模型](https://github.com/cost2100/cost2100/tree/d97580cb5d6760df109bd375ab7d88a1d500ac99/matlab)。[单链路计算实现](octave/one_link.m)保留了上游作者信息，适用 [GNU GPL v3 或后续版本](octave/COPYING)。

L. Liu 等，“The COST 2100 MIMO channel model,” *IEEE Wireless Communications*, 19(6), 92–99, 2012。
