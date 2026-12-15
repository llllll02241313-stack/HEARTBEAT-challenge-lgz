# HEARTBEAT Challenge 2027 · Track I Offline · 期末大作业

**课程**：具身智能与空间感知 | **截止**：2026-12-14 | **汇报**：2026-12-17

## 任务

输入一段对话音频前缀，输出四类动作之一：

| 标签 | 动作 | 含义 |
|------|------|------|
| A | WAIT | 等待 |
| B | RESPOND | 回应 |
| C | CONTINUE | 继续说话 |
| D | YIELD | 让出话语权 |

评测指标：Top-1 Accuracy（官方 dev 集纯净 HEARTBEAT 子集 500 条）

## 官方资源

- Baseline 仓库：https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline
- 挑战赛介绍：https://mp.weixin.qq.com/s/QQJZjSx-G--fUXGcoyjjLw

## 环境配置

```bash
# Windows PowerShell
cd HEARTBEAT_challenge_baseline
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 数据获取

原始数据来自官方 Baseline 仓库（Parquet 格式）。两种方式获取：

**方式一：用官方仓库脚本（需要 bash，推荐 Linux/Mac/WSL）**
```bash
bash data.sh --track 1 --task 1 --split dev  --format parquet --output-dir downloads/track1/task1
bash data.sh --track 1 --task 1 --split train --format parquet --output-dir downloads/track1/task1
```

**方式二：直接 git clone 官方仓库后跑 data.sh（Windows 推荐）**
```bash
git clone https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline.git 官方仓库
cd 官方仓库
# Windows 用户可以用 Git Bash 或 WSL 执行：
bash data.sh --track 1 --task 1 --split dev  --format parquet --output-dir ..\downloads\track1\task1
bash data.sh --track 1 --task 1 --split train --format parquet --output-dir ..\downloads\track1\task1
```

下载后目录结构（必须跟 config.py 里 PARQUET_DIR 对得上）：
```
downloads/track1/task1/export/parquet/track1/task1/
├── dev/00000/data.parquet
└── train/00000~00009/data.parquet
```

## 完整运行流程

所有脚本从项目根目录运行，`-m baseline.xxx` 会自动找到 `src/baseline/`。

### Step 1 — 特征提取

```bash
# 冠军模型：last 截断 + HEARTBEAT 纯净子集（dev 500 + train 8000）
# 输出：outputs/features/dev_hb_only.npz + train_hb_only.npz
python -m baseline.extract_hb_only
```

可选参数：
```bash
python -m baseline.extract_hb_only --strat center           # 居中截断（消融用）
python -m baseline.extract_hb_only --strat first            # 前部截断（消融用）
python -m baseline.extract_hb_only --strat center --prefix hb_center   # 自定义输出前缀
python -m baseline.extract_hb_only --no-heartbeat           # 完整 1000 dev / 18000 train（不做 HEARTBEAT 过滤）
```

### Step 2 — 训练

**冠军模型（复现 70.2%）：**
```bash
# --weighted = 启用 sqrt inverse-frequency 类别加权
# --cache-prefix = 读取 outputs/features/train_hb_only.npz
python -m baseline.train --output-dir outputs/hb_only_weighted --weighted --cache-prefix train_hb_only
```

**其他实验：**
```bash
# 基线：无加权
python -m baseline.train --output-dir outputs/hb_only_baseline --cache-prefix train_hb_only

# 截断消融：center
python -m baseline.train --output-dir outputs/hb_center --weighted --cache-prefix train_hb_center

# 截断消融：first
python -m baseline.train --output-dir outputs/hb_first --weighted --cache-prefix train_hb_first
```

训练日志自动保存到 `outputs/<exp_name>/history.json`，最优权重到 `best.pt`。

固定超参（见 `src/baseline/config.py`）：
- seed = 42（所有脚本固定）
- AdamW lr = 3e-4, weight_decay = 1e-4
- batch_size = 64
- epochs = 30, early_stop = 6
- label_smoothing = 0.1
- CosineAnnealingLR

### Step 3 — dev 评估

```bash
# 评估冠军模型
# --ckpt-dir = 指定 checkpoint 目录（会找里面的 best.pt）
# --cache-prefix = 读 outputs/features/dev_hb_only.npz
python -m baseline.eval --ckpt-dir outputs/hb_only_weighted --cache-prefix dev_hb_only
```

输出：
- `outputs/hb_only_weighted/dev_eval.json`（Top-1、每类 recall、混淆矩阵）
- `outputs/hb_only_weighted/dev_predictions.json`（逐样本预测，可提交排行榜）

### Step 4 — 最终融合验证（dev Top-1 84.60%）

本作业最终提交物包含 8 个异构模型的 CONT×2.0 贪心融合结果 + Trick 3 后处理（温度 T=1.60 + WAIT/RESPOND 阈值 0.44）。考官可直接运行以下命令验证，无需重新训练任何模型：

```bash
# 直接验证最终 dev Top-1 = 84.60%
python src/baseline/evaluate_final.py
# ✅ 输出: dev Top-1 Accuracy: 0.8460 (84.60%), 错误数 77 / 500
# ✅ 自动生成 predictions.json 可提交排行榜
```

### 快速复现（冠军模型三步走）

```bash
cd HEARTBEAT_challenge_baseline
# 确保 downloads/track1/task1/export/parquet/track1/task1/ 下有 dev + train parquet

python -m baseline.extract_hb_only                            # Step 1: 特征提取（约 30 min CPU）
python -m baseline.train --output-dir outputs/hb_only_weighted --weighted --cache-prefix train_hb_only   # Step 2: 训练（约 10 min GPU / 30 min CPU）
python -m baseline.eval --ckpt-dir outputs/hb_only_weighted --cache-prefix dev_hb_only                    # Step 3: 评估（秒级）

# 查看结果：
type outputs\hb_only_weighted\dev_eval.json
```

## 我们的结果

| 实验 | Top-1 | Macro-F1 | 说明 |
|------|-------|----------|------|
| **hb_only_weighted** | **70.2%** | **66.2%** | 冠军，sqrt 逆频次加权 |
| hb_only_baseline | 69.8% | 65.6% | 无加权，last 截断 |
| hb_TF2048 | 65.4% | 61.9% | 长窗消融（20.5s） |
| hb_center | 61.4% | 54.9% | 居中截断消融 |
| hb_first | 44.4% | 31.8% | 前截断消融 |

关键发现：
1. **数据清洗**贡献最大：官方 dev 1000 条混了两个 prompt 模板，HEARTBEAT 纯净子集 500 条 Top-1 从 45.9% → 69.8%（+23.9pp）
2. **截断策略**最敏感：last (69.8%) > center (61.4%) > first (44.4%)，差 25.4pp
3. **时间窗**越长不一定好：TF2048 (65.4%) < TF1280 (69.8%)
4. 类别加权在纯净数据上首次正向但有限：Top-1 +0.4%，Macro-F1 +0.6%
5. 最难类 D YIELD（无加权 recall 48.8%），C vs D 语义边界模糊

## 目录结构

```
HEARTBEAT_challenge_baseline-main/
├── src/baseline/
│   ├── config.py                    # 全局超参数（路径/特征/训练/模型）
│   ├── extract.py                   # 底层特征工具（parquet→解码→log-Mel）
│   ├── extract_hb_only.py           # 入口：HEARTBEAT 过滤 + 特征缓存（支持 --strat / --prefix）
│   ├── model.py                     # AudioCNN（4 层卷积 + GAP + MLP，493K params）
│   ├── train.py                     # 训练入口（固定 seed、CosAnneal、label_smooth、--weighted --cache-prefix）
│   ├── eval.py                      # dev 评估 + JSON 预测导出（--ckpt-dir --cache-prefix）
│   └── ablation_trunc.py            # 截断消融批量运行（额外生成 train_last/dev_last 等）
├── outputs/
│   ├── hb_only_weighted/            # 冠军 best.pt + dev_eval.json + dev_predictions.json + history.json
│   ├── hb_only_baseline/            # 基线
│   ├── hb_center/ hb_first/ hb_TF2048/  # 消融
│   ├── figures/                     # 6 张 PNG 图表
│   └── features/                    # .npz 特征缓存（可复现可跳过，gitignore 忽略）
├── requirements.txt
└── README.md
```

## 模型结构

```
AudioCNN:
  Conv2d(1→32, 3×3) + BN + ReLU + MaxPool(2×2)
  Conv2d(32→64, 3×3) + BN + ReLU + MaxPool(2×2)
  Conv2d(64→128, 3×3) + BN + ReLU + MaxPool(2×2)
  Conv2d(128→128, 3×3) + BN + ReLU
  GAP (Global Average Pooling)
  Dropout(0.3)
  Linear(128→4)
参数量：493K
```

## 提交物清单（考核方案第六节）

| 要求 | 位置 |
|---|---|
| 1. 代码（数据获取命令 + 训练/评估脚本 + requirements + 固定种子 + 运行命令） | GitHub 仓库（当前仓库） |
| 2. 模型检查点 | `outputs/hb_only_weighted/best.pt` |
| 3. 报告（4–6 页） | `交付物/HEARTBEAT_大作业报告.docx` |
| 4. 汇报 PPT | `交付物/HEARTBEAT_大作业汇报.pptx` |

## 已知局限

- 纯 CNN + log-Mel，未用预训练音频编码器
- 离线设定（完整前缀后决策），未适配 Online 流式
- HEARTBEAT 过滤只按 prompt 模板判断，未考虑数据质量
