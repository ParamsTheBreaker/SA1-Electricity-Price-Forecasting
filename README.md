# 南澳（SA1）5 分钟电价一步预测：线性 / 树 / 神经网络基线复现与评测

对澳大利亚国家电力市场（NEM）南澳区域 SA1 的 5 分钟出清价 `RRP` 做**一步（5 min）点预测**，在同一数据划分、同一信息集、同一 MAE 口径下横向比较 6 个模型，并额外给出分位数任务头与非对称成本评估。

- 任务：用 `t` 时刻及之前的信息预测 `RRP_{t+1}`
- 划分：train = 2022–2023，val = 2024，test = 2025
- 指标：MAE、rMAE（相对 persistence）、Diebold–Mariano 检验（HAC，lag = 12）
- 所有模型评分行集完全对齐，n = **105096**，persistence MAE = **23.233**

---

## 1. 数据集来源

| 项 | 内容 |
|---|---|
| 来源 | AEMO（澳大利亚能源市场运营中心）NEM「Aggregated price and demand data」聚合价格与需求数据，5 分钟调度区间，区域 `SA1`（South Australia） |
| 官方入口 | <https://www.aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data> |
| 本地文件 | `data/SA1_5min.csv` |
| 时间范围 | 2022-01-01 00:00 — 2025-12-31 23:55（AEST） |
| 规模 | 420768 行，5 分钟等间隔，无缺失区间、无重复时间戳 |
| 字段 | `interval_start_AEST`（区间起始时刻，AEST）、`RRP`（区域参考价，AUD/MWh）、`TOTALDEMAND`（区域总需求，MW） |
| 价格范围 | −1000.0 ~ 20299.99（−1000 为市场地板价） |
| 需求范围 | −311.1 ~ 3326.91 |
| 关键特征 | 价格无上界、双尾极端：全样本**负电价占 24.7%**（2025 测试集 30.4%），尖峰（`RRP ≥ 1000`）占 0.31%；测试集上这 0.3% 的尖峰贡献了约 **26%** 的总 MAE |

数据划分（`data/splits/time_splits.json`）：

| split | 区间 | 行数 |
|---|---|---|
| train | 2022-01-01 – 2023-12-31 | 207200 |
| val | 2024-01-01 – 2024-12-31 | 105408 |
| test | 2025-01-01 – 2025-12-31 | 105120 |

特征共 **22 个**：`lag_{0,1,12,288,2016}`、`roll_{mean,std,max,min}_{12,288}`、`diff_288`、`ratio_288`、以及 7 个日历编码（`hour/weekday/month` 的 sin/cos + `is_weekend`）。

评测子集（按 `y_true` 互斥划分）：`normal`（0 ≤ y < 1000，69.3%）、`negative`（y < 0，30.4%）、`spike`（y ≥ 1000，0.3%）。

---

## 2. 工作区文件结构

```
.
├── data/
│   ├── SA1_5min.csv                     原始 5 分钟电价与需求
│   ├── splits/time_splits.json          按年份的划分定义
│   └── processed/                       运行 processed.py 后生成的特征表与 scaler
│       ├── sa1_with_features.parquet    全量 + 22 特征（未标准化，供 DL 侧使用）
│       ├── train/val/test_features.parquet  按 split 切片、已标准化（供线性/树模型）
│       └── feature_scaler.pkl           StandardScaler（对 train 拟合）
├── src/
│   ├── data/
│   │   ├── processed.py                 特征工程 + 划分 + 标准化（数据管线入口）
│   │   ├── loader.py                    读取 split 表、返回特征列
│   │   └── dataset.py                   PriceWindowDataset（滑动窗口、协变量、残差目标）
│   ├── models/
│   │   ├── base.py                      点预测模型基类
│   │   ├── naive.py                     季节朴素（lag_288）
│   │   ├── ridge.py                     L1 损失的线性回归（IRLS 求解 LAD，alpha 在 val 上选）
│   │   ├── lightgbm.py                  LightGBM（objective=mae）
│   │   ├── deep_base.py                 神经网络基类（残差参数化、IQR 缩放、早停、分位数头）
│   │   ├── dlinear.py                   DLinear
│   │   ├── tide.py                      TiDE
│   │   ├── tsmixer.py                   TSMixer
│   │   ├── timesnet.py / timesnet_backbone.py  TimesNet
│   │   └── heads.py                     LinearHead / QuantileHead
│   ├── trainer/seq_trainer.py           训练循环 + 早停
│   ├── losses/{point.py, quantile.py}   MAE / Huber / MSE / pinball
│   ├── metrics/
│   │   ├── point_metrics.py             MAE、rMAE、分 subset 评测
│   │   └── dm.py                        Diebold–Mariano（Newey–West）检验
│   └── utils/{io.py, plotting.py}       JSON 落盘、绘图样式
├── scripts/
│   ├── run_point_baseline.py            基线：seasonal_naive / ridge / lightgbm
│   ├── run_dl_model.py                  深度模型：dlinear / tide / tsmixer / timesnet
│   ├── merge_preds.py                   合并逐点预测为宽表，并与 JSON 交叉校验
│   └── predict_from_ckpt.py             从 models/*.pt 加载权重直接推理
├── notebooks/
│   ├── EDA.py                           描述统计、平稳性、ACF/PACF、MSTL、分布图
│   ├── pred_viz.py                      预测对比图 + results/pred_metrics.csv
│   └── cost_eval.py                     非对称成本评估 + results/cost_ranking.csv
├── results/
│   ├── *_point.json                     各模型指标（8 个：6 点预测 + 2 分位数头）
│   ├── pred_metrics.csv                 4 个模型的指标汇总
│   ├── cost_ranking.csv                 5 种成本比下的成本排名
│   ├── summary_by_year.csv / stationarity_by_year.csv
│   └── predictions/                     逐点预测
│       ├── {seasonal_naive,ridge,lightgbm,dlinear,tide,tsmixer}.csv
│       ├── {tide,tsmixer}_quantile.csv  分位数头，附 pred_q10/q50/q90
│       └── preds_all.csv                合并宽表：6 模型预测 + 真值 + persistence
├── models/                              已训练模型，可直接加载推理，无需重训
│   ├── ridge                            基线 Ridge 的 joblib 序列化
│   ├── lightgbm.txt                     LightGBM booster（文本格式）
│   ├── dlinear.pt                       DLinear 权重 + 归一化参数 + 训练配置
│   ├── tide.pt                          TiDE（同上）
│   └── tsmixer.pt                       TSMixer（同上）
└── figs/                                14 张图（EDA 8、预测对比 4、成本 1、分时误差 1）
```

`results/` 下的文件名遵循 `{model}_{head}_{loss}_{exog}_{res|lvl}_s{seq_len}_p{pred_len}_st{train_stride}_e{epochs}_point.json`，例如 `tsmixer_linear_mae_full_res_s24_p1_st1_e100_point.json`。

---

## 3. 模型数据排名

测试集 2025，n = 105096（同一批点），persistence MAE = 23.233。DM 统计量为负表示优于 persistence。

### 表 1 总排名（按 MAE）

| 排名 | 模型 | head | MAE | rMAE | DM 统计量 | DM p 值 |
|---:|---|---|---:|---:|---:|---:|
| 1 | **TSMixer** | linear | **22.402** | **0.9643** | −2.31 | 0.021 |
| 2 | TiDE | linear | 22.948 | 0.9877 | −3.63 | 0.00028 |
| 3 | TiDE | quantile | 23.008 | 0.9903 | −2.82 | 0.005 |
| 4 | Ridge（L1 线性） | linear | 23.016 | 0.9907 | −2.27 | 0.023 |
| 5 | DLinear | linear | 23.090 | 0.9938 | −1.21 | 0.227 |
| 6 | TSMixer | quantile | 23.232 | 1.0000 | −0.00 | 0.998 |
| 7 | LightGBM | linear | 26.107 | 1.1237 | +2.17 | 0.030 |
| 8 | 季节朴素（lag_288） | — | 97.180 | 4.1829 | +16.13 | 1.5e−58 |
| — | persistence（基准） | — | 23.233 | 1.0000 | — | — |

> 表中 `head = quantile` 的两行优化目标是 pinball loss（q10/q50/q90），其 MAE 并非在该目标下的最优结果，排序仅供参考；与点预测头公平比较请用表 3 的成本口径。

### 表 2 分区间表现（MAE，括号内为 rMAE）

| 模型 | normal（69.3%） | negative（30.4%） | spike（0.3%） |
|---|---:|---:|---:|
| persistence | 20.762 (1.000) | 9.187 (1.000) | 1993.8 (1.000) |
| TSMixer-linear | **18.590 (0.895)** | **9.176 (0.999)** | 2217.4 (1.112) |
| TiDE-linear | 20.379 (0.982) | 9.180 (0.999) | **1988.1 (0.997)** |
| TiDE-quantile | 20.452 (0.985) | 9.239 (1.006) | 1985.4 (0.996) |
| Ridge | 20.256 (0.976) | 9.528 (1.037) | 2003.8 (1.005) |
| DLinear | 20.253 (0.976) | 9.201 (1.002) | 2061.5 (1.034) |
| TSMixer-quantile | 19.144 (0.922) | 9.363 (1.019) | 2345.3 (1.176) |
| LightGBM | 17.905 (0.862) | 10.135 (1.103) | 3497.9 (1.754) |

### 表 3 非对称成本排名（`results/cost_ranking.csv`）

成本函数 `C = mean(c_u·max(y−ŷ,0) + c_o·max(ŷ−y,0))`，表中数值为**相对 persistence 的归一化成本**，`a:b` 表示 `c_u:c_o`（低估 vs 高估的惩罚权重）。`a:b` 越大代表"预测偏低"越受惩罚（储能/供电场景），分位数头会自适应选取 `q = c_u/(c_u+c_o)` 分位。

| 配置 | 1:9 | 1:3 | 1:1 | 3:1 | 9:1 |
|---|---:|---:|---:|---:|---:|
| TSMixer-linear | 0.835 | 0.883 | **0.964** | 1.045 | 1.094 |
| TSMixer-quantile | **0.473** | **0.797** | 1.000 | **0.940** | **0.677** |
| TiDE-linear | 0.978 | 0.982 | 0.988 | 0.994 | 0.998 |
| TiDE-quantile | 0.478 | 0.863 | 0.990 | 1.006 | 0.718 |

结论要点：

1. 对称 MAE 下 TSMixer 最好（22.402，比 persistence 好 3.6%，比 Ridge 好 2.7%）；Ridge 与 DLinear 几乎打平（23.016 vs 23.090，差 0.3%）。
2. LightGBM 在 `normal` 段最好（rMAE 0.862），但在 `spike` 段是 1.754（无法外推），总 MAE 被 0.3% 的尖峰拖到 26.107——**只报总 MAE 会得出错误结论**。
3. 一旦成本不对称，分位数头明显优于点预测（9:1 下 TSMixer 0.677 vs 1.094），因为点预测头只能给条件中位数，无法随成本比移动。

---

## 4. 如何运行（需要的库和配置）

### 4.1 环境

在 `Python 3.12.7`（Anaconda）上验证通过，实测版本：

| 库 | 版本 | 用途 |
|---|---|---|
| numpy | 1.26.4 | 数值计算 |
| pandas | 2.2.2 | 数据处理 |
| pyarrow | 16.1.0 | parquet 读写 |
| scipy | 1.13.1 | DM 检验（正态分布） |
| scikit-learn | 1.8.0 | StandardScaler、Ridge 对照 |
| lightgbm | 4.7.0 | 树模型基线 |
| torch | 2.13.0+cu126 | DLinear / TiDE / TSMixer（CPU 亦可，GPU 快 5–10 倍） |
| matplotlib | 3.9.2 | 作图 |
| statsmodels | 0.14.2 | EDA（ADF/KPSS/ACF/MSTL） |
| joblib | 1.4.2 | 模型序列化 |

安装：

```bash
pip install numpy pandas pyarrow scipy scikit-learn lightgbm matplotlib statsmodels joblib
# 按 CUDA 版本选择，例如：
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

### 4.2 配置要点

- **工作目录必须是项目根目录**：所有脚本都用相对路径 `data/...`、`results/...`。
- **Windows 控制台编码**：脚本输出为英文，若终端为 GBK 仍建议设置 `$env:PYTHONIOENCODING="utf-8"`。
- **管线顺序**：`src/data/processed.py` → 基线 / 深度模型 → `merge_preds.py` → `pred_viz.py` / `cost_eval.py`。`processed.py` 不依赖包内相对导入，`& $py -m src.data.processed` 与 `& $py src\data\processed.py` 均可。
- **统一评测协议（默认值，勿随意改）**：`seq_len=24`、`pred_len=1`、`train_stride=1`、`val_stride=4`、`loss=mae`、`exog=full`、`lr=1e-3`、`batch_size=256`、`weight_decay=1e-4`、`epochs=100`、`patience=15`、`seed=2024111609`。
- **行集对齐**：窗口模型需要 `seq_len` 步历史，只能从测试集第 `seq_len` 点起评；基线脚本必须加 `--drop_head 23`（= `seq_len − 1`），否则 n 会变成 105119 而与其他模型不可比。改动 `seq_len` 时该值要同步改。
- **可复现**：固定 `seed=2024111609`；注意 `run_point_baseline.py` 每次运行都会覆盖 `models/ridge` 与 `models/lightgbm.txt`。

### 4.3 目录与产物

脚本运行后会写入 `results/`、`models/`、`figs/`；`--no_save` 只跑不落盘，`--save_preds DIR` 额外导出逐点 CSV。同名配置会覆盖旧文件，换配置时文件名中的 `seq_len / stride / exog / epochs` 会自动区分。

---

## 5. 运行示例

以下命令均在项目根目录执行（PowerShell）。`$py` 指向解释器。

```powershell
$py = "D:\ Users\22902\anaconda3\python.exe"
$env:PYTHONIOENCODING = "utf-8"
```

### 5.1 重建数据管线（特征 + 划分 + 标准化）

```powershell
& $py -m src.data.processed
```

产出 `data/processed/*.parquet`、`data/processed/feature_scaler.pkl`、`data/splits/time_splits.json`。

> ⚠️ 该步骤会**覆盖** `data/processed/` 下的全部文件。现有基线结果是在当前 parquet 上得到的，一旦重跑本步骤，后续所有模型都需要重新训练才能与旧结果比较。

### 5.2 基线模型（含逐点预测导出）

```powershell
& $py scripts\run_point_baseline.py --model seasonal_naive --drop_head 23 --save_preds results\predictions
& $py scripts\run_point_baseline.py --model ridge          --drop_head 23 --save_preds results\predictions
& $py scripts\run_point_baseline.py --model lightgbm       --drop_head 23 --save_preds results\predictions
```

### 5.3 神经网络模型

```powershell
& $py scripts\run_dl_model.py --model dlinear --save_preds results\predictions
& $py scripts\run_dl_model.py --model tide    --save_preds results\predictions
& $py scripts\run_dl_model.py --model tsmixer --save_preds results\predictions
```

分位数任务头（每 5 分钟输出 q10/q50/q90，`y_pred` 取 q50，CSV 追加 `pred_q10/q50/q90` 列）：

```powershell
& $py scripts\run_dl_model.py --model tsmixer --head quantile --save_preds results\predictions
& $py scripts\run_dl_model.py --model tide    --head quantile --save_preds results\predictions

# 自定义分位点（默认 0.1,0.5,0.9；若列表不含 0.5，y_pred 取中间那一位分位）
& $py scripts\run_dl_model.py --model tide --head quantile --quantiles 0.05,0.5,0.95
```

### 5.4 直接加载已训练权重推理（无需重训）

`models/*.pt` 内含网络权重、`center/scale` 归一化参数与完整训练配置，可原样重建模型。需先执行 5.1 生成 `data/processed/`。

```powershell
& $py scripts\predict_from_ckpt.py                                     # 逐个加载 models/*.pt 并输出指标
& $py scripts\predict_from_ckpt.py --ckpt models\dlinear.pt            # 指定单个
& $py scripts\predict_from_ckpt.py --save_preds results\predictions    # 同时导出逐点预测
& $py scripts\run_dl_model.py --model tide --load_ckpt models\tide.pt  # 复用同一入口加载
```

加载后的结果与仓库 README 表 1 完全一致（dlinear 23.089755 / tide 22.948065 / tsmixer 22.402380）。

### 5.5 合并预测、生成图表与成本评估

```powershell
& $py scripts\merge_preds.py          # -> results/predictions/preds_all.csv（含与 JSON 的 MAE 交叉校验）
& $py notebooks\pred_viz.py           # -> results/pred_metrics.csv + figs/pred_*.png
& $py notebooks\cost_eval.py          # -> results/cost_ranking.csv + figs/cost_ranking.png
```

### 5.6 常用附加选项

```powershell
# 冒烟测试：2 个 epoch，不落盘
& $py scripts\run_dl_model.py --model dlinear --epochs 2 --patience 2 --no_save

# 消融实验：只给日历特征 / 放大窗口 / 退回 stride=4 / 换 MSE
& $py scripts\run_dl_model.py --model dlinear --exog cal
& $py scripts\run_dl_model.py --model dlinear --seq_len 288
& $py scripts\run_dl_model.py --model dlinear --train_stride 4
& $py scripts\run_dl_model.py --model dlinear --loss mse

# 只用价格序列（无协变量）
& $py scripts\run_dl_model.py --model tide --exog none
```

查看全部参数：

```powershell
& $py scripts\run_dl_model.py --help
& $py scripts\run_point_baseline.py --help
```

### 5.7 预期耗时（RTX 4070 Laptop，GPU）

| 步骤 | 耗时 |
|---|---|
| `processed.py` | ~30 s |
| seasonal_naive / ridge | < 10 s |
| lightgbm（938 轮，早停） | ~7 min |
| dlinear（早停于 ~16 epoch） | ~3 min |
| tsmixer（~39 epoch） | ~8 min |
| tide（~38 epoch） | ~12 min |
| merge_preds / pred_viz / cost_eval | 各 < 1 min |

### 5.8 读取逐点结果做后续分析

```python
import pandas as pd

df = pd.read_csv("results/predictions/preds_all.csv", parse_dates=["target_time"])
# 列：target_time, y_true, persistence, subset,
#     dlinear, lightgbm, ridge, seasonal_naive, tide, tsmixer, abs_err_persistence

df["hour"] = df["target_time"].dt.hour
df.groupby("hour").apply(lambda d: (d["y_true"] - d["tsmixer"]).abs().mean())
df[df.subset == "spike"][["target_time", "y_true", "persistence", "tsmixer", "lightgbm"]]
```

> 注意：join 各模型请用 `target_time` 作主键，不要用 `y_true`——神经网络侧的 `y_true` 经 float32 张量回传，在万元级尖峰上与基线存在约 2e-3 的精度差（对 MAE 影响 < 1e-5）。
