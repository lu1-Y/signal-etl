# signal-etl

> **English TL;DR** — `signal-etl` is a configurable, reproducible batch pipeline that turns messy
> sampled-waveform exports (ragged CSV/TSV dumps from vibration loggers) into clean, denoised,
> feature-rich tidy tables. One command processes a whole directory: schema sniffing, gap/outlier
> repair, resampling, a zero-phase denoising chain, spectral features, SNR metrics and Markdown /
> JSON / Excel reports. Ships with a synthetic 12-scenario dataset, ground-truth evaluation and
> ~240 unit tests.

一个把"课程设计 / 现场采集回来的脏波形文件"变成"干净、可分析、可复现的结构化结果"的批处理工具。
一条命令处理整个目录：自动识别表头和分隔符 → 补缺失、修离群、重采样 → 零相位去噪链 →
时域/频域特征 → SNR 指标 → Markdown / JSON / Excel 报表。

![batch summary](docs/images/batch_summary.png)

## 这个项目解决什么问题

振动 / 声学 / 电信号类的原始导出文件几乎从来不是"开箱即用"的：

- 丢包造成的**缺失行**、日志重复 flush 造成的**重复时间戳**、晶振漂移造成的**非均匀采样**；
- **50 Hz 工频干扰**、轴承 click 类的**冲击脉冲**、宽带白噪声；
- 不同设备导出格式不统一：逗号 / 分号 / Tab 分隔、有无表头、秒或**毫秒 epoch 时间戳**、GBK 编码；
- 个别文件根本就是坏的（仪器错误日志被改名成 `.csv`），需要**响亮地失败**而不是静默产出垃圾。

手工用 Excel / MATLAB 逐个文件处理既慢又不可复现。`signal-etl` 把整条链路固化成
**声明式配置 + 可并行批处理 + 自动报表**，同一份配置跑出的结果逐字节可复现（固定随机种子）。

## 输入 / 输出

**输入**：一个目录或单个文件。支持 `.csv` / `.tsv` / `.txt` / `.dat`；自动嗅探分隔符
（`,` `;` Tab `|`）、编码（`utf-8-sig` / `gbk` / `latin-1`）、表头有无、时间列（含 Unix 毫秒
epoch），多通道文件逐通道处理。

**输出**（写入 `--output` 目录）：

| 产物 | 内容 |
| --- | --- |
| `manifest.csv` | 每个输入文件一行的总表：状态、行数变化、采样率、SNR 前后、修复统计 |
| `features.csv` | 每通道一行的 tidy 特征表：时域（RMS/峰值/峭度…）+ 频域（主频/谐波/THD…），`raw__` / `denoised__` 前缀对照 |
| `filter_stages.csv` | 去噪链每一级的能量账本：进/出 RMS、本级移除能量 (dB) |
| `report.md` / `report.json` | 人读 / 机读的整批报告，含配置快照与告警 |
| `summary.xlsx` | 可选（`--excel`），manifest / features / stages / summary 四个 sheet |
| `series/<file>.csv` | 每文件清洗+去噪后的时间序列，供下游分析或画图 |
| `plots/*.png` | 可选（`--plots`），逐文件诊断图 + 整批 SNR/能量汇总图 |
| `evaluation.csv` | 仅 `demo`：与合成真值逐通道对比的评分表 |

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 零数据上手：生成合成数据集 → 跑批 → 对照真值评分 → 出图
python -m signal_etl demo --workdir demo-out

# 处理自己的数据
python -m signal_etl run -i data/raw -o out --jobs 4 --plots

# 看看当前生效的配置 / 可用的滤波级
python -m signal_etl show-config
python -m signal_etl filters
```

也可以当库用：

```python
from signal_etl import PipelineConfig, run_directory

batch = run_directory("data/raw", PipelineConfig(jobs=4), jobs=4)
print(batch.manifest[["file", "status", "snr_raw_db", "snr_denoised_db", "snr_gain_db"]])
```

## 实测效果

`demo`（seed `20260130`，每条记录 2 s，12 个场景）在普通笔记本上的结果：

| 指标 | 数值 |
| --- | --- |
| 文件 | 12 个，10 成功 / 2 按设计失败（坏文件 + 采样率与配置冲突），0 状态误判 |
| 行数 | 38060 → 38001；填充 211 个缺失、修复 15 个离群点、1 个文件重采样到均匀网格 |
| SNR 估计 | 平均 **8.82 dB → 23.91 dB**（增益 **+15.09 dB**），平均移除能量 −9.73 dB |
| 对照真值 RMSE | 平均 **0.3042 → 0.1381**（**−54.4%**，最差场景 −19.8%） |
| 去噪后与真值相关系数 | 平均 **0.9821** |
| 吞吐 | 0.16 s 跑完全批（约 74 files/s，串行） |

两个"失败"是**故意设计**的回归用例：`vib_11_corrupt_log` 是改名成 `.csv` 的仪器错误日志，
`vib_12_low_sample_rate` 的 200 Hz 采样率让 150 Hz 低通落在 Nyquist 之外。流水线必须对它们
给出明确的错误而不是静默产出错误结果——`demo` 的 self-check 会校验失败集合与预期完全一致。

> 说明：输出端 SNR 估计偏乐观（估计器假设白噪声，而低通后的残差是带限的），
> 因此把 `snr_denoised_db` 当作上界、把 RMSE 下降当作实测结论。这一点在报表里也写明了。

## 处理流程

```
loader      嗅探分隔符/编码/表头/时间列 → 统一成 (time, channel...) 的 DataFrame
   ↓
cleaning    去重复时间戳 → MAD 离群修复 → 按时间感知插值补缺失 → 非均匀则重采样 → 可选去趋势
   ↓
filters     零相位去噪链（默认 median → notch → butter_lowpass → savgol），逐级记录能量账本
   ↓
features    时域 (RMS/peak/crest/kurtosis/skew) + 频域 (Welch 主频/带宽/谐波/THD/谱熵)
   ↓
metrics     SNR 估计、移除能量、与真值的 RMSE/相关系数
   ↓
report      manifest / features / filter_stages 三张 tidy 表 + md/json/xlsx + series + plots
```

**默认去噪链**（顺序有讲究：先除冲击以免它在 IIR 级里 smear，再陷波工频，再宽带低通做主力，
最后轻量 Savitzky-Golay 收尾而不压平峰值）：

```
median(window=5) → notch(50 Hz, Q=30) → butter_lowpass(150 Hz, order=4) → savgol(window=15, polyorder=3)
```

共内置 10 个滤波级可自由组合：`moving_average`、`median`、`savgol`、`gaussian`、`ewm`、
`butter_lowpass`、`butter_highpass`、`butter_bandpass`、`butter_bandstop`、`notch`
（全部零相位 / 因果可选，参数越界会直接报错而不是悄悄失效）。

## 配置

整批任务由一份 `PipelineConfig` 完整描述，可从 JSON / TOML / YAML 加载（TOML 需 Python ≥ 3.11，
YAML 需装 `pyyaml`），便于进版本库评审；CLI 参数在其上做覆盖。示例见
[`examples/vibration_config.json`](examples/vibration_config.json)：

```bash
python -m signal_etl run -i data/raw -o out --config examples/vibration_config.json
```

常用覆盖项：`--jobs`（并行度）、`--lowpass-hz` / `--notch-hz`（`0` 关闭工频级）、
`--time-column` / `--value-columns` / `--sample-rate`、`--formats csv,markdown,json,excel`、
`--no-series`、`--plots`、`--strict`（有失败即非零退出，方便接 CI / cron）。

## 依赖与 Pandas 的角色

- **pandas** 是贯穿全链路的数据结构：清洗（`interpolate` / `ffill` / MAD 离群 / `duplicated`
  去重 / 均匀网格重采样）在 DataFrame 上完成，三张产物表都是 tidy 的 DataFrame 直接
  `to_csv`，下游用 `read_csv` 即可接任何分析或入库流程。
- **numpy / scipy** 承担数值与滤波：`scipy.signal` 的 butter / notch / savgol / medfilt
  （零相位 `sosfiltfilt`）、Welch 功率谱估计。
- **matplotlib**（可选）画诊断图，**openpyxl**（可选）写 Excel 汇总，**pyyaml**（可选）读 YAML 配置。

## 测试与 CI

```bash
pytest            # 244 passed, 1 skipped
ruff check .      # line-length 110, rules E,F,W,B,I
```

测试覆盖 loader 嗅探、cleaning 各策略、每个滤波级的数值性质、特征闭式解（如纯正弦的
crest factor = √2）、metrics 边界、报表落盘、CLI 退出码，以及 `demo` 的端到端 self-check。
GitHub Actions 在每次 push / PR 上跑 `ruff + pytest + demo`（见
[`.github/workflows/ci.yml`](.github/workflows/ci.yml)）。

## 项目结构

```
signal_etl/
  loader.py      格式嗅探与读取
  cleaning.py    缺失/离群/重采样/去趋势
  filters.py     10 个可注册滤波级 + 链式应用
  features.py    时域/频域特征
  metrics.py     SNR / RMSE / 相关系数
  pipeline.py    单文件与整批编排（可并行）
  report.py      tidy 表 + md/json/xlsx + series
  plotting.py    诊断图（可选依赖）
  sample_data.py 12 场景合成数据集 + 真值
  evaluate.py    与真值对照评分
  config.py      声明式配置（JSON/TOML/YAML）
  cli.py         run / demo / evaluate / show-config / filters
tests/           pytest 套件
examples/        配置与库用法示例
```

## License

MIT，见 [LICENSE](LICENSE)。
