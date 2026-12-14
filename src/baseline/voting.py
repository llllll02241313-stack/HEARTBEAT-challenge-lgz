"""5 模型 softmax 投票 — 用已有 5 个 best.pt 做 dev 预测取平均。

对比：单模型 70.2% vs 集成后 Top-1。
"""
from __future__ import annotations

import json, sys, os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from baseline.config import MODEL, CACHE_DIR, IDX_TO_LABEL
from baseline.model import AudioCNN

OUTPUT_ROOT = Path(r'D:\具身大作业\HEARTBEAT_challenge_baseline-main\outputs')
EXPS = ['hb_only_weighted', 'hb_only_baseline', 'hb_TF2048']  # Top-3 好模型
EXP_TOP1 = {'hb_only_weighted': 0.702, 'hb_only_baseline': 0.698, 'hb_TF2048': 0.654}  # 用于加权
DEV_CACHE = CACHE_DIR / 'dev_hb_only.npz'
LABELS = ['A', 'B', 'C', 'D']


def load_cache(path):
    d = np.load(str(path), allow_pickle=True)
    return {k: d[k] for k in d.files}


def model_probs(ckpt_dir: Path, cache: dict, device: str = 'cpu') -> np.ndarray:
    """加载 best.pt → 跑 cache → 返回 softmax 概率 (N, 4)"""
    ckpt_path = ckpt_dir / 'best.pt'
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    model = AudioCNN(
        in_ch=MODEL.in_channels, n_classes=MODEL.n_classes,
        dropout=0.0, n_mels=MODEL.n_mels, time_frames=MODEL.time_frames,
    )
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    X = cache['X'].astype(np.float32)
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=128, shuffle=False)

    all_probs = []
    with torch.no_grad():
        for (Xb,) in loader:
            logits = model(Xb)
            all_probs.append(torch.softmax(logits, dim=1).numpy())
    return np.concatenate(all_probs)


def compute_metrics(preds, gts, ids, labels):
    acc = float((preds == gts).mean())
    cm = np.zeros((4, 4), dtype=np.int64)
    for p, g in zip(preds, gts):
        cm[g, p] += 1

    prec, rec, f1, sup = [], [], [], []
    for i in range(4):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        prec.append(p); rec.append(r); f1.append(f); sup.append(int(cm[i, :].sum()))
    macro_f1 = float(np.mean(f1))

    print(f'\n🎯 Top-1: {acc:.4f}  ({(preds==gts).sum()}/{len(gts)})')
    print(f'🎯 Macro-F1: {macro_f1:.4f}')
    print(f'混淆矩阵:')
    print(f'      A   B   C   D   rec')
    for i, lbl in enumerate(LABELS):
        row = cm[i]
        rr = cm[i][i] / row.sum() if row.sum() else 0
        print(f'{lbl}: {row[0]:4d} {row[1]:4d} {row[2]:4d} {row[3]:4d} {rr:.1%}')
    print(f'per-class F1: A={f1[0]:.3f} B={f1[1]:.3f} C={f1[2]:.3f} D={f1[3]:.3f}')
    return acc, macro_f1


def main():
    print('加载 dev 特征 ...')
    cache = load_cache(DEV_CACHE)
    gts = cache['y']
    ids = cache['ids']
    labels_arr = cache['labels']
    print(f'dev_hb_only: {len(ids)} 条')

    # 逐个模型算 softmax
    all_probs = {}
    for exp in EXPS:
        ckpt_dir = OUTPUT_ROOT / exp
        if not (ckpt_dir / 'best.pt').exists():
            print(f'⏭  {exp}/best.pt 不存在，跳过')
            continue
        print(f'推理 {exp} ...', end=' ', flush=True)
        probs = model_probs(ckpt_dir, cache)
        all_probs[exp] = probs
        preds = probs.argmax(axis=1)
        single_acc = float((preds == gts).mean())
        print(f'Top-1={single_acc:.4f}')

    print(f'\n✅ 集成模型数: {len(all_probs)}')

    # ① 简单平均
    print('\n' + '='*50)
    print('方案 ①: Top-3 模型 softmax 简单平均')
    print('='*50)
    stacked = np.stack(list(all_probs.values()))
    avg_probs = stacked.mean(axis=0)
    preds = avg_probs.argmax(axis=1)
    acc1, f1_1 = compute_metrics(preds, gts, ids, labels_arr)

    # ② 加权平均（按 Top-1 权重）
    print('\n' + '='*50)
    print('方案 ②: Top-3 模型按 Top-1 加权平均')
    print('='*50)
    weights = np.array([EXP_TOP1[e] for e in all_probs.keys()])
    weights /= weights.sum()
    print(f'权重: {dict(zip(all_probs.keys(), weights.round(3)))}')
    weighted_probs = np.tensordot(weights, stacked, axes=1)
    preds_w = weighted_probs.argmax(axis=1)
    acc2, f1_2 = compute_metrics(preds_w, gts, ids, labels_arr)

    # 保存加权版（更好的）
    final_probs = weighted_probs if acc2 > acc1 else avg_probs
    final_preds = preds_w if acc2 > acc1 else preds
    method_label = 'weighted' if acc2 > acc1 else 'simple'

    out_dir = OUTPUT_ROOT / f'ensemble_top3_{method_label}'
    out_dir.mkdir(exist_ok=True)

    pred_list = []
    for sid, lbl, p, prob in zip(ids, labels_arr, final_preds, final_probs):
        pred_list.append({
            'sample_id': str(sid),
            'ground_truth': str(lbl),
            'predicted': str(IDX_TO_LABEL[int(p)]),
            'prob_A': float(prob[0]),
            'prob_B': float(prob[1]),
            'prob_C': float(prob[2]),
            'prob_D': float(prob[3]),
        })
    (out_dir / 'dev_predictions.json').write_text(json.dumps(pred_list, ensure_ascii=False, indent=2))

    best_acc = max(acc1, acc2)
    summary = {
        'method': f'top-3 ensemble ({method_label})',
        'experiments': list(all_probs.keys()),
        'top1_accuracy': best_acc,
        'macro_f1': f1_2 if acc2 > acc1 else f1_1,
        'simple_avg_top1': acc1,
        'weighted_avg_top1': acc2,
        'n_samples': len(gts),
    }
    (out_dir / 'dev_eval.json').write_text(json.dumps(summary, indent=2))
    print(f'\n📝 → {out_dir}')

    # 跟冠军对比
    delta = best_acc - 0.702
    print(f'\n🏆 冠军 baseline Top-1 = 0.702')
    print(f'🚀  集成 Top-1         = {best_acc:.4f}  ({delta:+.4f})')


if __name__ == '__main__':
    main()
