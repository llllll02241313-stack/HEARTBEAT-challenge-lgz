"""
dev 集评估：加载 best.pt → 跑 dev → Top-1 Acc + 混淆矩阵 + JSON 预测。

运行：
  python -m baseline.eval           # 默认评估 dev
  python -m baseline.eval --split train   # 也可评估 train（看拟合程度）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from baseline.config import (
    MODEL, OUTPUT_DIR, CACHE_DIR, IDX_TO_LABEL, ensure_dirs,
)
from baseline.model import AudioCNN


LABELS = ["A", "B", "C", "D"]


def load_cache(path: Path) -> dict:
    d = np.load(str(path), allow_pickle=True)
    return {k: d[k] for k in d.files}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev", choices=["dev", "train"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ckpt-dir", default=None)   # 指定 checkpoint 目录
    parser.add_argument("--cache-prefix", default=None,
                        help="dev cache 前缀 (如 dev_last), 默认 dev.npz")
    args = parser.parse_args()

    ckpt_path = (Path(args.ckpt_dir) if args.ckpt_dir else OUTPUT_DIR) / "best.pt"
    assert ckpt_path.exists(), f"未找到 {ckpt_path}，请先运行 train.py"

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    dev = args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    print(f"🖥  device = {dev}")

    # ── 加载数据 ─────────────────────────────────────────
    cache_name = f"{args.cache_prefix}.npz" if args.cache_prefix else f"{args.split}.npz"
    cache = load_cache(CACHE_DIR / cache_name)
    X, y, ids, labels_arr = cache["X"], cache["y"], cache["ids"], cache["labels"]
    if X.dtype != np.float32:
        X = X.astype(np.float32)
    print(f"📂 {cache_name}: X={X.shape}  labels={dict(zip(*np.unique(labels_arr, return_counts=True)))}")

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
        batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=(dev == "cuda"),
    )

    # ── 模型 ──────────────────────────────────────────────
    model = AudioCNN(
        in_ch=MODEL.in_channels, n_classes=MODEL.n_classes,
        dropout=0.0, n_mels=MODEL.n_mels, time_frames=MODEL.time_frames,
    ).to(dev)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # ── 推理 ──────────────────────────────────────────────
    all_preds, all_gts, all_probs = [], [], []
    with torch.no_grad():
        for Xb, yb in loader:
            Xb = Xb.to(dev)
            logits = model(Xb)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_gts.append(yb.numpy())
            all_probs.append(probs)

    preds = np.concatenate(all_preds)
    gts   = np.concatenate(all_gts)
    probs = np.concatenate(all_probs)

    # ── 指标 ──────────────────────────────────────────────
    acc = float((preds == gts).mean())
    print(f"\n🎯 {args.split} Top-1 Accuracy: {acc:.4f}  ({(preds == gts).sum()}/{len(gts)})")

    # 混淆矩阵
    cm = np.zeros((4, 4), dtype=np.int64)
    for p, g in zip(preds, gts):
        cm[g, p] += 1

    print("\n混淆矩阵（行=真实，列=预测）：")
    print(f"          {'  A':>6}  {'  B':>6}  {'  C':>6}  {'  D':>6}  {'  acc':>8}")
    for i, lbl in enumerate(LABELS):
        row = cm[i]
        row_acc = cm[i, i] / row.sum() if row.sum() else 0
        print(f"  {lbl}:   {row[0]:>6}  {row[1]:>6}  {row[2]:>6}  {row[3]:>6}  {row_acc:>7.1%}")

    # 平均指标
    prec, rec, f1, sup = [], [], [], []
    for i in range(4):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        prec.append(p); rec.append(r); f1.append(f); sup.append(int(cm[i, :].sum()))
    print(f"\nmacro-F1 = {np.mean(f1):.4f}")
    print(f"per-class:  P={np.mean(prec):.4f} R={np.mean(rec):.4f} F1={np.mean(f1):.4f}")

    # ── 保存 JSON 预测 ────────────────────────────────────
    save_dir = Path(args.ckpt_dir) if args.ckpt_dir else OUTPUT_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    out = save_dir / f"{args.split}_predictions.json"
    pred_list = []
    for sid, lbl, p, prob in zip(ids, labels_arr, preds, probs):
        pred_list.append({
            "sample_id": str(sid),
            "ground_truth": str(lbl),
            "predicted":   str(IDX_TO_LABEL[int(p)]),
            "prob_A":      float(prob[0]),
            "prob_B":      float(prob[1]),
            "prob_C":      float(prob[2]),
            "prob_D":      float(prob[3]),
        })
    out.write_text(json.dumps(pred_list, ensure_ascii=False, indent=2))
    print(f"\n📝 {len(pred_list)} 条预测 → {out}")

    # 保存评估汇总
    summary = {
        "split": args.split,
        "top1_accuracy": acc,
        "macro_f1": float(np.mean(f1)),
        "per_class": {lbl: {"precision": prec[i], "recall": rec[i], "f1": f1[i], "support": sup[i]}
                      for i, lbl in enumerate(LABELS)},
        "confusion_matrix": cm.tolist(),
        "n_samples": len(gts),
    }
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / f"{args.split}_eval.json").write_text(json.dumps(summary, indent=2))
    summary_path = save_dir / f"{args.split}_eval.json"
    print(f"📊 评估汇总 → {summary_path}")


if __name__ == "__main__":
    main()
