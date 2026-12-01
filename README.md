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

评测指标：Top-1 Accuracy（官方 dev 集 1,000 条，其中 HEARTBEAT 纯净子集 500 条）

## 官方资源

- Baseline 仓库：https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline
- 挑战赛介绍：https://mp.weixin.qq.com/s/QQJZjSx-G--fUXGcoyjjLw

## 环境配置

```bash
cd HEARTBEAT_challenge_baseline
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## 数据获取

```bash
# 官方脚本（仓库自带），导出 Parquet 格式
bash data.sh --track 1 --task 1 --split dev  --format parquet --output-dir downloads/track1/task1
bash data.sh --track 1 --task 1 --split train --format parquet --output-dir downloads/track1/task1
```

下载后目录结构：
```
downloads/track1/task1/export/parquet/track1/task1/
├── dev/00000/data.parquet
└── train/00000~00009/data.parquet
```

## 完整运行流程

### Step 1 — 特征提取

```bash
cd HEARTBEAT_challenge_baseline
# 从项目根目录运行，-m baseline.xxx 会自动用 src/ 路径
python -m baseline.extract_hb_only
```

这会做三件事：
1. 读 parquet 里的 FLAC 字节 → 解码 → 重采样到 16 kHz
2. 只保留 prompt 同时含 "WAIT" 和 "RESPOND" 的样本（HEARTBEAT 纯净子集）
3. 计算 log-Mel 频谱（64 mels × 1280 frames ≈ 12.8 s，截断策略 last = 取最后 12.8s）
4. 缓存到 `outputs/features/`（dev 500 条 + train 8000 条）

可选参数：
```bash
python -m baseline.extract_hb_only --strat center    # 居中截断
python -m baseline.extract_hb_only --strat first    # 前部截断
python -m baseline.extract_hb_only --no-heartbeat   # 不做 HEARTBEAT 过滤（全 1000 dev / 18000 train）
```

### Step 2 — 训练

```bash
# 冠军模型：类别加权 + sqrt 逆频次
python -m baseline.train --output-dir outputs/hb_only_weighted --class-weight sqrt

# 基线模型：无加权 + last 截断
python -m baseline.train --output-dir outputs/hb_only_baseline

# 截断消融：取前 12.8s
python -m baseline.train --output-dir outputs/hb_first --train-cache outputs/features/train_hb_first.npz --dev-cache outputs/features/dev_hb_first.npz --class-weight sqrt

# 时间窗消融：20.5s（time_frames=2048）
python -m baseline.train --output-dir outputs/hb_TF2048 --train-cache outputs/features/train_hb_only_TF2048.npz --dev-cache outputs/features/dev_hb_only_TF2048.npz --class-weight sqrt
```

训练日志会自动保存到 `outputs/<exp_name>/history.json`，最优权重到 `best.pt`。

固定超参（见 `src/baseline/config.py`）：
- seed = 42
- AdamW lr = 3e-4, weight_decay = 1e-4
- batch_size = 64
- epochs = 30, early_stop = 6
- label_smoothing = 0.1
- CosineAnnealingLR

### Step 3 — dev 评估

```bash
python -m baseline.eval --model-path outputs/hb_only_weighted/best.pt --dev-cache outputs/features/dev_hb_only.npz
```

输出：
- `outputs/hb_only_weighted/dev_eval.json`（Top-1、每类 recall、混淆矩阵）
- `outputs/hb_only_weighted/dev_predictions.json`（逐样本预测结果，可直接提交排行榜）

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
├── src/baseline/                    # 我们的代码
│   ├── config.py                    # 全局超参数（路径/特征/训练/模型）
│   ├── extract.py                   # 底层特征工具（parquet→解码→log-Mel）
│   ├── extract_hb_only.py           # 入口：HEARTBEAT 过滤 + 特征缓存
│   ├── model.py                     # AudioCNN（4 层卷积 + GAP + MLP，493K params）
│   ├── train.py                     # 训练入口（固定 seed、CosAnneal、label_smooth）
│   ├── eval.py                      # dev 评估 + JSON 预测导出
│   └── ablation_trunc.py            # 截断消融批量运行脚本
├── outputs/
│   ├── hb_only_weighted/            # 冠军模型 best.pt + dev_eval.json + dev_predictions.json
│   ├── hb_only_baseline/            # 基线
│   ├── hb_center/ hb_first/ hb_TF2048/  # 消融
│   ├── features/                    # 16 个 .npz 特征缓存（评审复现可复用）
│   └── figures/                     # 6 张 PNG 图表（报告/PPT 引用）
├── requirements.txt
├── README.md（本文件）
└── （交付物：在 D:\具身大作业\交付物\ 子目录下）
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

## 提交物清单

- 代码：`src/baseline/` + 本 README
- 模型：`outputs/hb_only_weighted/best.pt`（冠军，70.2%）
- 特征缓存：`outputs/features/*.npz`（评审复现特征提取可跳过）
- 报告：`D:\具身大作业\交付物\HEARTBEAT_大作业报告.docx`
- PPT：`D:\具身大作业\交付物\HEARTBEAT_大作业汇报.pptx`

## 已知局限

- 纯 CNN + log-Mel，未用预训练音频编码器
- 离线设定（完整前缀后决策），未适配 Online 流式
- HEARTBEAT 过滤只按 prompt 模板判断，未考虑数据质量
```
