"""WavLM + MLP 分类器 — 快速验证预训练特征提升。

特征: WavLM-base 最后 4 层 mean pool → (768,)
分类: 768 → 256 → 4 (两层 MLP)
优势: 模型极小, 训练秒级; 预训练特征有语义先验

计划:
  1. 从 dev 500 条 HEARTBEAT 子集提 WavLM 特征 (等下载完成)
  2. 用 5-fold CV 快速验证（不需要 train）
  3. 如果 dev 上有明显提升 → 再下 train 重训

用法:
  python -m baseline.train_wavlm --dev-only --epochs 50
"""
from __future__ import annotations

import sys, json, time, warnings, argparse, os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baseline.config import CACHE_DIR, IDX_TO_LABEL

LABELS = ['A', 'B', 'C', 'D']


class WavLMClassifier(nn.Module):
    """WavLM pooled feature (768) → 4 类."""

    def __init__(self, feat_dim: int = 768, hidden: int = 256, dropout: float = 0.3, n_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def evaluate(model, X, y, ids, labels, device='cpu'):
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y), torch.from_numpy(ids)),
                        batch_size=128, shuffle=False)
    model.eval()
    all_preds, all_logits, all_ids, all_lbls = [], [], [], []
    with torch.no_grad():
        for Xb, yb, idb in loader:
            logits = model(Xb.to(device))
            all_logits.append(logits.cpu().numpy())
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_ids.append(idb.numpy())
    preds = np.concatenate(all_preds)
    ids = np.concatenate(all_ids)

    acc = float((preds == y).mean())
    cm = np.zeros((4, 4), dtype=np.int64)
    for p, g in zip(preds, y):
        cm[g, p] += 1
    prec, rec, f1 = [], [], []
    for i in range(4):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        prec.append(p); rec.append(r); f1.append(f)
    print(f'Top-1: {acc:.4f}  Macro-F1: {np.mean(f1):.4f}')
    print(f'cm:')
    print(f'      A   B   C   D   rec')
    for i, lbl in enumerate(LABELS):
        row = cm[i]
        rr = cm[i][i] / row.sum() if row.sum() else 0
        print(f'{lbl}: {row[0]:4d} {row[1]:4d} {row[2]:4d} {row[3]:4d} {rr:.1%}')
    print(f'per-class F1: A={f1[0]:.3f} B={f1[1]:.3f} C={f1[2]:.3f} D={f1[3]:.3f}')
    return acc, np.mean(f1), preds, ids


def train_one_fold(X_train, y_train, X_val, y_val,
                   seed=42, epochs=50, lr=3e-4, batch_size=32,
                   device='cpu', class_weights=None):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = WavLMClassifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    w = torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)

    ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    best_val_acc = 0
    best_state = None
    patience = 0

    for ep in range(1, epochs + 1):
        model.train()
        for Xb, yb in loader:
            logits = model(Xb.to(device))
            loss = criterion(logits, yb.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

        # quick val
        model.eval()
        with torch.no_grad():
            val_logits = model(torch.from_numpy(X_val).to(device)).cpu().numpy()
        val_acc = float((val_logits.argmax(1) == y_val).mean())

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 8:
                break

    model.load_state_dict(best_state)
    return model, best_val_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prefix', default='dev_hb_only_wavlm')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output-dir', default='outputs/wavlm_cv5')
    parser.add_argument('--weighted', action='store_true', default=True)
    args = parser.parse_args()

    dev_path = CACHE_DIR / f'{args.prefix}.npz'
    if not dev_path.exists():
        print(f'❌ {dev_path} 不存在 → 先跑 extract_wavlm.py')
        print(f'   python -m baseline.extract_wavlm --prefix hb_only_wavlm')
        return

    print(f'📂 加载 {dev_path.name} ...')
    d = np.load(str(dev_path), allow_pickle=True)
    X = d['X'].astype(np.float32)
    y = d['y']
    ids = d['ids']
    labels = d['labels']
    print(f'   X={X.shape}  y={y.shape}  n={len(y)}')

    device = args.device
    n = len(y)
    indices = np.arange(n)
    np.random.seed(42); np.random.shuffle(indices)

    fold_accs, fold_f1s, all_preds = [], [], np.zeros(n, dtype=np.int64)

    print(f'\n🔄 {args.folds}-fold CV (device={device})')
    t0 = time.time()

    for fold in range(args.folds):
        # 切分
        fold_size = n // args.folds
        val_start = fold * fold_size
        val_idx = indices[val_start:val_start + fold_size]
        train_idx = np.setdiff1d(indices, val_idx)

        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx], y[val_idx]

        # 类别权重
        cw = np.bincount(y_tr).astype(float)
        cw = cw.sum() / (len(cw) * cw)  # inverse freq

        model, best_val = train_one_fold(
            X_tr, y_tr, X_va, y_va,
            seed=42 + fold, epochs=args.epochs, device=device, class_weights=cw,
        )

        # 评估 val
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(X_va).to(device)).cpu().numpy()
        preds = logits.argmax(1)
        acc = float((preds == y_va).mean())
        all_preds[val_idx] = preds
        fold_accs.append(acc)

        # 同时评估 train 上的表现
        with torch.no_grad():
            logits_tr = model(torch.from_numpy(X_tr).to(device)).cpu().numpy()
        tr_acc = float((logits_tr.argmax(1) == y_tr).mean())
        print(f'  fold {fold+1}: val={acc:.4f}  train={tr_acc:.4f}  best_val_early={best_val:.4f}')

    dt = time.time() - t0

    print(f'\n⏱  总耗时 {dt/60:.1f} min')
    print(f'📊 CV Mean Top-1: {np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}')
    print(f'📌 冠军 baseline Top-1 = 0.7020')

    # 在全量 dev 上做最终评估（所有 fold 的预测拼起来）
    print(f'\n' + '='*50)
    print('🎯 全量 dev 5-fold OOF 最终评估')
    print('='*50)
    cm = np.zeros((4, 4), dtype=np.int64)
    for p, g in zip(all_preds, y):
        cm[g, p] += 1
    acc = float((all_preds == y).mean())
    prec, rec, f1 = [], [], []
    for i in range(4):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        prec.append(p); rec.append(r); f1.append(f)

    print(f'Top-1: {acc:.4f}  ({(all_preds==y).sum()}/{len(y)})')
    print(f'Macro-F1: {np.mean(f1):.4f}')
    print(f'      A   B   C   D   rec')
    for i, lbl in enumerate(LABELS):
        row = cm[i]; rr = cm[i][i] / row.sum() if row.sum() else 0
        print(f'{lbl}: {row[0]:4d} {row[1]:4d} {row[2]:4d} {row[3]:4d} {rr:.1%}')
    print(f'per-class F1: A={f1[0]:.3f} B={f1[1]:.3f} C={f1[2]:.3f} D={f1[3]:.3f}')

    # 保存
    out_dir = Path(r'D:\具身大作业\HEARTBEAT_challenge_baseline-main') / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'method': 'WavLM (768-dim pooled) + 5-fold MLP classifier',
        'dev_cache': dev_path.name,
        'top1_accuracy': acc,
        'macro_f1': float(np.mean(f1)),
        'n_samples': len(y),
        'cv_fold_acc': [float(x) for x in fold_accs],
        'baseline_hb_only_weighted_top1': 0.702,
    }
    (out_dir / 'dev_eval.json').write_text(json.dumps(summary, indent=2))

    delta = acc - 0.702
    print(f'\n🏆 baseline Top-1 = 0.702')
    print(f'🚀 WavLM  CV Top-1 = {acc:.4f}  ({delta:+.4f})')


if __name__ == '__main__':
    main()
