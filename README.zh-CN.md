# 一维元胞自动机 · 整行自回归续写

[English](README.md) · [实验报告](results/README.md)

给定 X0、X1，GPT 从 X2[0] 开始逐格生成后续轨迹。研究重点是当上下文超出训练范围后，模型何时开始出错、能否继续执行局部规则，以及注意力如何分布。

**[阅读当前实验报告](results/README.md)**　·　[累计错误曲线](results/figures/cumulative.png)　·　[首次出错分布](results/figures/first_error.png)　·　[统计表](results/tables/)

正式四象限共 200 条。256 行时 195 条全对，1024 行时 15 条全对，整段自由生成格准确率 78.49%。未见规则样本仅覆盖 5 条测试规则。报告列出抽样限制和注意力样本量。

## 当前任务

- 宽度 64，周期边界。X0 的 64 个周期三格窗口覆盖全部 8 种邻域。
- 有效词表为 0、1、BOS（ID 2）。输入顺序为 `BOS X0[0] … X0[63] X1[0] … X1[63]`。提示共 129 个 token，不给规则编号、分隔符或未来行。
- 训练采用教师强制，交叉熵只计算 X2 及之后的目标。评估逐格贪心生成，保留完整 KV 缓存。时间长度 T 含两个提示行，预测 64 × (T − 2) 格。
- GPT 使用 nanochat 的 6 层、384 维、6 头配置和 RoPE。模型代码基于 [karpathy/nanochat](https://github.com/karpathy/nanochat) 的 92d63d4，保留[原许可证](LICENSE)。

## 目录

| 路径 | 内容 |
|---|---|
| [ca/](ca/) | CA 演化、整行编码与采样、缓存、训练辅助、预测压缩 |
| [nanochat/](nanochat/) | GPT 所需的模型、注意力、优化器和公共模块 |
| [configs/](configs/) | 唯一训练配置 |
| [data/](data/) | 原始规则划分、固定验证和测试初态、正式 200 条样本计划 |
| [scripts/](scripts/) | 训练、评估、注意力提取与离线汇总 |
| [runs/](runs/) | Linux 启动脚本，使用当前 Python 环境或 PYTHON 指定的解释器 |
| [tests/](tests/) | 规则、训练、续写、评估和结果统计测试 |
| [results/](results/README.md) | 报告、插图、CSV，独立于模型权重可直接阅读 |
| `artifacts/` | 本地权重、日志、压缩预测和注意力矩阵，Git 忽略 |
| `_archive/` | 整理前的代码快照、原 nanochat 工具、旧 E/H 实验及其原始产物，Git 忽略 |

## 本地复算

在仓库根目录使用 Python 3.12。离线汇总只需要 NumPy 和 Matplotlib，中文图使用微软雅黑。完整开发环境可按原 uv 锁文件安装，例如 `uv sync --extra cpu --group dev`。训练配置读取使用 Python 3.11 起内置的 tomllib。

```bash
python -m scripts.ca_fullrow_summary
python -m pytest -q
```

第一条命令读取本地备份中的正式预测，重算四象限、逐行累计曲线和首错位置，与原有六个长度的汇总交叉核对。它还整理已有注意力记录和图表到 results/。报告正文是对本轮数据的解读，不会被该命令覆盖。单独从原始矩阵复算 L6H2 频率对照可先运行 `python -m scripts.ca_fullrow_pattern_frequency`。这些离线命令不加载模型。

本地备份根目录为 `artifacts/fullrow_20261206_001/`。

- `fullrow_baseline/best.pt` 和 `latest.pt` 为最佳和最后权重。相邻的 metrics.jsonl 保存训练记录。
- `fullrow_baseline/eval_quadrants_200/` 为正式样本。每组的 predictions.jsonl 保存真值、自由生成及教师强制预测。eval/ 和 eval_quadrants/ 是同次实验早期的部分输出，不并入统计。
- `attention_x2/` 保存首个生成行的 4 份注意力矩阵。`first_error_analysis/` 保存 185 条重放摘要和 8 份完整首错矩阵。`result_overview/` 保存首行图表。
- 仅有源码和 results/ 时可直接查看报告。重算需要上述本地备份。旧实验在 `_archive/artifacts/`，保留其原相对目录。归档与当前备份都只在本地，清理 Git 忽略文件时要保留这两处。

## 训练与评估入口

在配置好 CUDA 的环境中使用新的输出目录。训练和评估脚本会向已存在的日志追加记录。

```bash
python -m scripts.ca_fullrow_train --manifest data/manifests/split_fullrow_baseline.json --run-dir artifacts/new_run
python -m scripts.ca_fullrow_eval artifacts/new_run/best.pt --manifest data/manifests/split_fullrow_baseline.json --output-dir artifacts/new_run/eval
```

默认评估使用 28 条测试规则各 32 个初态。复用本次四象限设计时，为每组分别指定 `--sample-plan data/quadrants_200/<组名>.plan.json --quadrant <组名>` 和独立输出目录。已见初态的定义绑定本次最佳权重之前的训练流，改变采样种子或训练步数后需重新核对。固定计划见 [design.json](data/quadrants_200/design.json)。

[训练与验证](scripts/ca_fullrow_train.py) · [整行编码和生成](ca/fullrow.py) · [评估](scripts/ca_fullrow_eval.py) · [首次错误注意力](scripts/ca_fullrow_first_error_attention.py) · [离线汇总](scripts/ca_fullrow_summary.py)
