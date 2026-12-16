# HEARTBEAT Challenge 2027 · Track I Offline · 期末大作业

**课程**：具身智能与空间感知 | **组员**：李米宜 (02241313)、郭礼安 (12240315)、庄伟恒 (20240826) | **组名**：必胜

## 两条路线 · 最终结果

| 路线 | 数据范围 | Dev Top-1 | 训练代价 | 说明 |
|---|---|---|---|---|
| **AudioCNN + 8 模型融合 + Trick 3 后处理** | dev 500 HB 纯净子集 | **84.60%** ✅ | GPU 3–4h | 专项 HB 高精度，课程考核后路 |
| **Realtime-Venus-Audio + LoRA fine-tune** | dev 1000 全量（HB 500 + MC 500） | **73.1%** ✅ | GPU 106 min | 完整覆盖，官方排行榜主提交 |
| Zero-shot Venus 基座 | dev 1000 | 42.3% | — | 微调前基线 |

**Codabench 提交 ID #1112700**（Venus LoRA 73.1%）

---

## 任务定义

输入一段对话音频前缀，输出四类动作之一：

| 标签 | 动作 | 含义 |
|------|------|------|
| A | WAIT | 等待，暂不回应 |
| B | RESPOND | 现在开始/恢复回应 |
| C | CONTINUE | 维持当前发言 |
| D | YIELD | 让出话语权 |

Track I dev 1000 条实际包含两个任务：
- **HB（HEARTBEAT）500 条**：prompt 含 WAIT/RESPOND 语义定义，动作决策
- **MC（MULTICHOICE）500 条**：prompt 含"语音助手情境" + A/B/C/D 文本选项，内容选择

---

## 环境配置

```powershell
# 路线 1: AudioCNN (venv 已就位)
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# 路线 2: Venus LoRA (需要单独 venv + GPU 显存 ≥8GB)
python -m venv .venv_venus
.venv_venus\Scripts\pip install -r requirements-venus.txt
```

---

## 数据说明

数据来自官方 packed zarr 格式（HuggingFace 私有仓库，HTTP 401）。本仓库附带了通过 `blosc + zstd` 解压后自行恢复的：

```
downloads/packed/.../track1/task1/
├── dev/part-00000.bin              # 0.55 GB
├── train/part-00000.bin            # 9.3 GB
├── train/part-00001.bin            # 1.1 GB
├── config_dev_local.json           # dev 的 byte offsets
└── config.json                     # train 的 byte offsets

outputs/dev_cache/                   # 自行构建的 DevReader
├── meta.json                        # num_rows=1000, offsets
├── records_data.bin + records_offsets.bin
└── media_data.bin + media_offsets.bin

outputs/metadata/
├── dev_metadata.jsonl               # 1000 条 prompt + options（路由用）
└── dev_ground_truth.jsonl           # 1000 条 GT answer + task_type（评测用）

outputs/features/                   # AudioCNN 路线特征
├── dev_hb_only.npz                  # 500 条 HB dev，X/y/ids/labels
├── train_hb_only.npz                # 8000 条 HB train
└── dev_mc_only.npz / train_mc_only.npz  # MC 子集（AudioCNN 路线未深入）

outputs/venus_zeroshot/              # Venus LoRA 路线数据
├── train256.npz                     # train1 用
├── train1024.npz + train1024val.npz # train2/train3 用
├── qlora_train3/                    # ← 最终训练产物
│   ├── best_adapter_s512/           # LoRA adapter (7.01 MB)
│   ├── final_report.json            # Full=0.731, HB=0.742, MC=0.720
│   ├── dev_summary.json
│   └── dev_predictions.jsonl        # 1000 条逐条预测
└── ...
```

**基座模型（需自行获取）**：`E:\models\venus-bin-clean\`（Realtime-Venus-Audio，HuggingFace 私有 `inclusionAI/Realtime-Venus`）

---

## 路线 1：AudioCNN + 8 模型融合（dev HB 500 → Top-1 84.60%）

### 考官一键复现

```powershell
python src/baseline/evaluate_final.py
# ✅ dev Top-1 = 84.60% (423/500, 77 条错误)
```

### 从头复现（可选，已附带融合结果）

```powershell
# Step 1: 特征提取
python -m baseline.extract_hb_only

# Step 2: 8 个异构模型训练（详见 src/baseline/train.py 参数）
#   - ResNet18/34/50 backbone (torchvision ImageNet 预训练)
#   - Mixup α=0.2 / Mild 增强 / 时间窗 5s vs 12.8s / class-weighted
#   - 固定 seed=42

# Step 3: 贪心融合 (CONT×2.0 加权) + Trick 3 后处理
#   - 温度缩放 T=1.60 搜索
#   - WAIT↔RESPOND 混淆阈值 WR_th=0.44
# 融合结果已保存在 outputs/_FINAL_85/probs_final.npz
```

### 混淆矩阵（Top-1 84.60%）

```
GT\Pred      A(WAIT)  B(RESPOND)  C(CONTINUE)  D(YIELD)  Total  Recall
A WAIT         138       28          0            0        166   0.831
B RESPOND       16      176          0            0        192   0.917
C CONTINUE       0        0         47            9         56   0.839
D YIELD          0        0         24           62         86   0.721
Sum            154      204         71           71        500
```

### 训练配置

```
固定 seed = 42, AdamW lr=3e-4, weight_decay=1e-4
batch_size=64, epochs=30, early_stop=6, label_smoothing=0.1
CosineAnnealingLR
```

---

## 路线 2：Realtime-Venus-Audio + LoRA（dev 1000 全量 → Top-1 73.1%）

### 评测已训练好的 adapter

```powershell
& E:\venvs\.venv_venus\Scripts\python.exe venus_qlora_eval.py `
    --src dev `
    --adapter "outputs\venus_zeroshot\qlora_train3\best_adapter_s512" `
    --out outputs\venus_zeroshot\eval.jsonl
```

### 从头训练（三阶段递进）

```powershell
# 需要先装好基座模型到 E:\models\venus-bin-clean\
# 然后用 venus_build_sets.py 从 packed 生成 train*.npz（已附带）

# train1: 256 条, rank4, 32 opt steps
& E:\venvs\.venv_venus\Scripts\python.exe venus_qlora_train.py `
    --data outputs\venus_zeroshot\train256.npz `
    --out outputs\venus_zeroshot\qlora_train1 `
    --rank 4 --alpha 8 --layers 8 --lr 5e-5 --accum 8 --epochs 1

# train2: 1024 条, rank8, ckpt-50 后停
& E:\venvs\.venv_venus\Scripts\python.exe venus_qlora_train2.py `
    --data outputs\venus_zeroshot\train1024.npz `
    --val outputs\venus_zeroshot\train1024val.npz `
    --out outputs\venus_zeroshot\qlora_train2 `
    --rank 8 --alpha 16 --layers 16 --lr 5e-5 --accum 4 --ckpt-every 50

# train3 (最终): 从 train2/ckpt-50 恢复, rank8, 512 opt steps, 自动评测 dev1000
& E:\venvs\.venv_venus\Scripts\python.exe venus_qlora_train3.py `
    --data outputs\venus_zeroshot\train1024.npz `
    --val outputs\venus_zeroshot\train1024val.npz `
    --out outputs\venus_zeroshot\qlora_train3 `
    --rank 8 --alpha 16 --layers 16 --lr 5e-5 --accum 4 --epochs 2
```

### 基座与 LoRA 配置

```
基座: Realtime-Venus-Audio (MiniCPM-o 4.5 9B, 8.52B params)
      Whisper-v3 encoder + Mistral-Small 3.1 LLM
LoRA: rank=8, alpha=16, dropout=0.05
      target_modules = q_proj / v_proj  (末16层 20-35)
      可训练: 1.835M params (0.0215%)
train batch_size=1, accum=4, fp16, gradient checkpointing
峰值显存: alloc 7.89 GB / reserved 9.03 GB
训练耗时: 105.6 min, Dev1000 评测 36 min
```

### 混淆矩阵（dev 1000 全量，Top-1 73.1%）

```
GT\Pred      A(WAIT)  B(RESPOND)  C(CONTINUE)  D(YIELD)  Total  Recall
A WAIT         210       38          15           17        280   0.750
B RESPOND       48      255          13           18        334   0.763
C CONTINUE       9       22         113           33        177   0.638
D YIELD         14        8          34          153        209   0.732
Sum            281      323         175          221       1000
```

分任务：HB 500 (74.2%) / MC 500 (72.0%)

### 生成 Codabench submission

```powershell
& E:\venvs\.venv_venus\Scripts\python.exe venus_make_submission.py
# 输入: outputs\venus_zeroshot\qlora_train3\dev_predictions.jsonl
# 输出: 交付物\track1_task1_submission\predictions.zip
```

---

## 目录结构

```
HEARTBEAT_challenge_baseline-main/
├── src/baseline/                  # AudioCNN 路线
│   ├── config.py
│   ├── extract_hb_only.py
│   ├── train.py
│   ├── eval.py
│   └── evaluate_final.py          # 考官一键 → 84.60%
├── venus_*.py                     # Venus LoRA 路线（根目录）
│   ├── venus_zeroshot.py          # 基座加载 + DevReader + forward-only
│   ├── venus_qlora_smoke.py       # 共用模块 (setup_lora / build_batch)
│   ├── venus_qlora_train.py       # train1
│   ├── venus_qlora_train2.py      # train2
│   ├── venus_qlora_train3.py      # train3 最终（内置 dev1000 评测）
│   ├── venus_qlora_eval.py        # 独立 adapter 评测
│   ├── venus_build_sets.py        # packed → train*.npz
│   └── venus_make_submission.py   # 生成 predictions.zip
├── outputs/
│   ├── features/                  # AudioCNN 特征 .npz
│   ├── _FINAL_85/probs_final.npz  # 融合后 probabilities + predictions (84.60%)
│   ├── venus_zeroshot/
│   │   ├── qlora_train3/best_adapter_s512/   # LoRA adapter (7MB)
│   │   └── qlora_train3/final_report.json    # Full=0.731
│   ├── dev_cache/                 # DevReader
│   └── metadata/                  # dev_ground_truth.jsonl
├── HEARTBEAT_大作业报告.docx      # 带组员信息 + §8 Venus + 附录
├── requirements.txt               # AudioCNN venv
├── requirements-venus.txt         # Venus venv
└── README.md
```

---

## 预训练模型声明（课程方案第九节）

| 模型 | 来源 | 参数量 | 使用方式 |
|---|---|---|---|
| ResNet18/34/50 | torchvision ImageNet-1k 预训练 | 11.7M / 21.8M / 25.6M | backbone 初始化 + 全模型 finetune |
| **Realtime-Venus-Audio** | inclusionAI/Realtime-Venus (HuggingFace 私有) | **8.52B** | 全冻结 + LoRA rank=8 q_proj/v_proj fine-tune |
| chinese-roberta-wwm-ext | huggingface.co/hfl/chinese-roberta-wwm-ext | 102M | CLS 提取文本向量，不 fine-tune |

---

## 两份提交说明

- **课程内部**（AudioCNN，commit bd3b504）：`python src/baseline/evaluate_final.py` → dev HB 500 Top-1 = 84.60%
- **官方排行榜**（Venus LoRA）：完整 dev 1000 Top-1 = 73.1%，Codabench #1112700

课程版本与官方版本不同（专项 vs 全量），两者独立提交。

---

## 混淆矩阵导出

`outputs/confusion_matrices/` 下有 5 个 CSV + 1 个 JSON：
- `audiocnn_hb500_cm.csv` — 路线 1 的 HB 500 混淆矩阵
- `venus_dev1000_{ALL,HB,MC}_cm.csv` — 路线 2 的三套混淆矩阵
- `confusion_matrices_summary.json` — 全量数字字典

## 组内分工（附录 B）

- **李米宜 (02241313)**：数据/特征管线、AudioCNN 主线、报告 §1–§6
- **郭礼安 (12240315)**：融合/后处理、Venus LoRA 训练/调参、报告 §7 + §8.1
- **庄伟恒 (20240826)**：HB/MC 路由发现、MC 多模态尝试、仓库/交付/提交

---

## 注意事项

- 基座模型路径硬编码为 `E:\models\venus-bin-clean`，新机器需提前放置
- `.gitignore` 默认忽略 .npz 和 adapter .safetensors（大文件），用 `git add -f` 强制
- 所有脚本固定 `np.random.seed(42)` + `torch.manual_seed(42)` + `random.seed(42)`
