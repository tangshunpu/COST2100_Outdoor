# COST2100 Outdoor 校准版数据集

[**从 Google Drive 下载**](https://drive.google.com/file/d/1JCrCiAH7ynsc8ptr9XhnPHoBqo-D3LTo/view?usp=drivesdk) · [测试集 NMSE](#测试集-nmse) · [English](README.md) · [文件校验值](metadata/SHA256SUMS) · [仿真参数](metadata/manifest.json)

本数据集用于 CSI 反馈实验，共 **150,000 条独立生成的信道样本**。我们根据旧版 Outdoor 训练集的统计特征校准了 COST2100 仿真参数，为每条样本重新生成用户位置和散射环境，沿用常见的四个 MATLAB 文件名、变量名及维度。

## 为什么重新生成

在我们核对的[旧版 CsiNet Outdoor 数据集](https://github.com/sydney222/Python_CsiNet#step2-data-preparation)中，验证和测试集的每一行都能在训练集中找到完全相同的输入。直接删除这些行后，验证和测试集都会变为空集。因此我们重新生成了三个集合。

| 划分 | 总行数 | 旧版不同输入数 | 新版不同输入数 | 新版与其他集合重合的行数 |
|---|---:|---:|---:|---:|
| 训练集 | 100,000 | 20,009 | 100,000 | 0 |
| 验证集 | 30,000 | 10,003 | 30,000 | 0 |
| 测试集 | 20,000 | 10,000 | 20,000 | 0 |

我们将每行 `HT` 转为模型使用的 float32，按 C 顺序计算 SHA-256。新数据与旧版 Outdoor 三个集合之间也没有完全相同的输入。对去掉 0.5 偏置的复数信道展平并归一化后，新训练集与测试集之间的最大复内积绝对值为 0.84481。详见[集合查重](metadata/audit.json)和[新旧数据交叉核验](metadata/overlap_original.json)。

![旧版训练集去重后与新版测试集的平均时延和角度功率分布](metadata/profiles.png)

上图先对每条样本的 32 × 32 个复数系数按总功率归一化，再分别计算时延和角度功率分布的平均值。两组曲线接近，这两项统计量不足以证明完整联合分布相同。

## 下载与校验

将 [COST2100-Calibrated-Outdoor-150k.zip](https://drive.google.com/file/d/1JCrCiAH7ynsc8ptr9XhnPHoBqo-D3LTo/view?usp=drivesdk)（3,752,989,786 字节）放在仓库根目录，使用 Python 3.11 或更高版本执行以下命令。请将新旧数据放在不同目录，防止同名文件混用。

```bash
python -m pip install -r requirements.txt
sha256sum -c metadata/COST2100-Calibrated-Outdoor-150k.zip.sha256
unzip COST2100-Calibrated-Outdoor-150k.zip
python verify.py cost2100-calibrated-ft/data
```

校验脚本检查各文件的 SHA-256、矩阵形状、取值范围、位置和种子的唯一性，以及各集合内部和相互之间的精确重复。在最后一条命令后加上 `--original /path/to/legacy/COST2100`，还可以核对自己保存的旧版 Outdoor 三个 `HT` 文件。

## 数据格式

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

data = Path("cost2100-calibrated-ft/data")
ht = loadmat(data / "DATA_Htestout.mat")["HT"]
x = ht.astype(np.float32).reshape(-1, 2, 32, 32, order="C")
h = (x[:, 0] - 0.5) + 1j * (x[:, 1] - 0.5)
hf = loadmat(data / "DATA_HtestFout_all.mat")["HF_all"].reshape(-1, 32, 125)
print(x.shape, h.shape, hf.shape)
```

模型输入 `x` 的维度依次为样本、实虚部、角度、时延。计算复数 NMSE 时使用去偏置后的 `h`。与测试集逐行对应的 `hf` 可用于计算频域相关系数 ρ。每条参考信道经过单独的正比例缩放，无法用于恢复绝对路径损耗。各划分的 `*_samples.csv` 按从零开始的行号记录种子、位置、路径数、峰值和保留能量比例。

## 测试集 NMSE

以下结果均来自本次发布的 20,000 条测试样本，单位为 dB。数值越低越好，**粗体**表示该列最优。

| 模型 | 1/4 Zero-shot | 1/4 FT100 | 1/16 Zero-shot | 1/16 FT100 |
|---|---:|---:|---:|---:|
| LRP (r16-d512) | −6.813 | −8.176 | −3.600 | −3.926 |
| CsiNet | −4.999 | −7.944 | −2.030 | −3.961 |
| DCRNetV2-unified | −5.671 | −9.220 | −1.798 | −4.369 |
| DCRNetV2-large-O | −5.898 | −9.265 | −1.826 | −4.375 |
| DCRNetV2-3350m | — | — | −3.275 | −5.416 |
| CSI-StripeFormer | −4.470 | **−12.209** | −2.258 | −5.128 |
| TransNet (`batch_first=True`) | **−7.372** | −12.063 | **−6.327** | **−7.372** |

- **Zero-shot** 直接评估旧版 Outdoor 预训练权重。**FT100** 在新训练集上对每档候选学习率微调 100 轮，按验证集最低 NMSE 选择学习率和检查点。DCRNetV2-3350m 仅测试了 1/16。
- **TransNet** 全程启用 `batch_first=True`，注意力仅在单条 CSI 内计算。Zero-shot 在切换该设置后直接加载原预训练权重进行测试。
- **统计方式**按测试文件原顺序，每 200 条样本先求线性 NMSE 的均值，再转为 dB，最后对 100 组结果取平均。

## 仿真设置与适用范围

我们没有取得旧版数据的原始生成脚本。这是独立生成的统计校准版，旧版重复情况的结论仅适用于[旧版 SHA-256 校验清单](metadata/original.sha256)中列出的文件。

| 参数 | 本次使用的设置 |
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

移动端到达角和四角区域的位置分布是仿真校准时采用的假设。引用时请注明实际配置为 **285 MHz、257 个频点**。使用旧版权重进行迁移实验时，请分别报告直接测试和在新训练集上微调的结果，使用验证集选取权重。

## 复现

安装 Git、GNU Octave 和上面的 Python 依赖后，可以在新的仓库目录中独立生成全部数据，无需旧版样本。

```bash
git clone --no-checkout https://github.com/cost2100/cost2100.git upstream
git -C upstream checkout --detach d97580cb5d6760df109bd375ab7d88a1d500ac99
python generate.py --jobs 8
python verify.py generated
```

默认调用 `octave-cli`，也可用环境变量 `OCT` 指定可执行文件路径。`--jobs` 控制并发 Octave 进程数。程序在 `build/` 中按每 100 条缓存路径，在 `generated/` 中输出数据。中断后可复用已完成的路径块。修改仿真代码后请在新目录中重新生成。建议预留约 10 GB 空间。

发布环境使用 GNU Octave 8.4.0、Python 3.12、NumPy 1.26.4 和 SciPy 1.17.1。不同数值库可能造成字节差异。自行仿真时可用 `python verify.py generated --regenerated` 单独检查结构和重复情况。下载的发布包应使用默认的哈希校验。

生成测试集时直接调用上游信道函数并计算频响。训练集和验证集使用单链路向量化计算与分解后的相位项。程序对这两个集合各自的前五个种子与上游信道函数进行数值核对。

安装 Matplotlib 后，可用 `python profiles.py cost2100-calibrated-ft/data --original /path/to/legacy/COST2100 --output profiles.png` 复现功率分布图。

## 来源

仿真使用 [COST2100 信道模型](https://github.com/cost2100/cost2100/tree/d97580cb5d6760df109bd375ab7d88a1d500ac99/matlab)。[单链路计算实现](octave/one_link.m)保留了上游作者信息，适用 [GNU GPL v3 或后续版本](octave/COPYING)。

使用信道模型时请引用 L. Liu 等人的论文 “The COST 2100 MIMO channel model,” *IEEE Wireless Communications*, 19(6), 92–99, 2012。建议同时给出本仓库地址和[压缩包 SHA-256](metadata/COST2100-Calibrated-Outdoor-150k.zip.sha256)，方便核对数据版本。
