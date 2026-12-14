"""Stacking 集成 — 用已有 3 个好模型的 softmax + 原始 log-Mel 特征 → 训练 LR 元分类器。

核心: 5 折 CV 在 dev 上，看能不能比单模型 70.2% 好。
"""
from __future__ import annotations

import sys, json, warnings, argparse, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baseline.config import CACHE_DIR, MODEL, IDX_TO_LABEL
from baseline.model import AudioCNN

LABELS = ['A', 'B', 'C', 'D']
EXPS = ['hb_only_weighted', 'hb_only_baseline', 'hb_TF2048']
OUTPUT_ROOT = Path(r'D:\具身大作业\HEARTBEAT_challenge_baseline-main\outputs')


def load_model(ckpt_dir: Path):
    ckpt = torch.load(str(ckpt_dir / 'best.pt'), map_location='cpu', weights_only=False)
    model = AudioCNN(in_ch=MODEL.in_channels, n_classes=MODEL.n_classes, dropout=0.0,
                     n_mels=MODEL.n_mels, time_frames=MODEL.time_frames)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model


def get_softmax(model, X, device='cpu', batch=64):
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            logits = model(torch.from_numpy(X[i:i+batch]).to(device))
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs)


class Meta(nn.Module):
    def __init__(self, n_models=3, feat_dim=1):
        # 输入: n_models * 4 (softmax) + feat_dim * 4 (log-Mel pooled)
        in_dim = n_models * 4 + feat_dim
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(128, 4),
        )

    def forward(self, x):
        return self.net(x)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'🖥  {device}')

    # 加载 dev 特征
    dev = np.load(str(CACHE_DIR / 'dev_hb_only.npz'), allow_pickle=True)
    X_dev = dev['X'].astype(np.float32)
    y_dev = dev['y']
    print(f'dev: {X_dev.shape}, n={len(y_dev)}')

    # 加载 3 个模型的 softmax
    all_probs = []
    for exp in EXPS:
        model = load_model(OUTPUT_ROOT / exp)
        model.to(device)
        probs = get_softmax(model, X_dev, device)
        preds = probs.argmax(1)
        acc = float((preds == y_dev).mean())
        print(f'  {exp}: Top-1={acc:.4f}')
        all_probs.append(probs)
        model.cpu()

    # 组合特征
    probs_stack = np.concatenate(all_probs, axis=1)  # (500, 12)
    # 对 log-Mel 做 GAP → (500, 1, 64, 1280) → mean over time → (500, 64)
    logmel_gap = X_dev.mean(axis=3).squeeze(1)  # (500, 64)
    X_meta = np.concatenate([probs_stack, logmel_gap], axis=1).astype(np.float32)

    # 5 折 CV
    n = len(y_dev)
    indices = np.arange(n)
    np.random.seed(42); np.random.shuffle(indices)

    fold_accs, all_preds = [], np.zeros(n, dtype=np.int64)

    for fold in range(5):
        fold_size = n // 5
        va_start = fold * fold_size
        va_idx = indices[va_start:va_start + fold_size]
        tr_idx = np.setdiff1d(indices, va_idx)

        X_tr, y_tr = X_meta[tr_idx], y_dev[tr_idx]
        X_va, y_va = X_meta[va_idx], y_dev[va_idx]

        # LR-like: 直接 LogisticRegression 用 torch
        torch.manual_seed(42 + fold)
        meta = Meta(n_models=3, feat_dim=64).to(device)
        opt = torch.optim.AdamW(meta.parameters(), lr=1e-3, weight_decay=1e-3)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        loader = DataLoader(ds, batch_size=32, shuffle=True)

        best_val, best_state, pat = 0, None, 0
        for ep in range(100):
            meta.train()
            for Xb, yb in loader:
                logits = meta(Xb.to(device))
                loss = criterion(logits, yb.to(device))
                opt.zero_grad(); loss.backward(); opt.step()

            meta.eval()
            with torch.no_grad():
                val_preds = meta(torch.from_numpy(X_va).to(device)).argmax(1).cpu().numpy()
            val_acc = float((val_preds == y_va).mean())

            if val_acc > best_val:
                best_val = val_acc
                best_state = {k: v.clone() for k, v in meta.state_dict().items()}
                pat = 0
            else:
                pat += 1
                if pat >= 12:
                    break
        meta.load_state_dict(best_state)
        meta.eval()
        with torch.no_grad():
            va_final = meta(torch.from_numpy(X_va).to(device)).argmax(1).cpu().numpy()

        all_preds[va_idx] = va_final
        fold_acc = float((va_final == y_va).mean())
        fold_accs.append(fold_acc)
        print(f'  fold {fold+1}: val={fold_acc:.4f}')

    acc = float((all_preds == y_dev).mean())
    cm = np.zeros((4, 4), dtype=np.int64)
    for p, g in zip(all_preds, y_dev):
        cm[g, p] += 1
    prec, rec, f1 = [], [], []
    for i in range(4):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        prec.append(p); rec.append(r); f1.append(f)

    print(f'\n{"="*50}')
    print(f'Stacking Meta-Classifier (3 models softmax + log-Mel GAP)')
    print(f'{"="*50}')
    print(f'CV Mean Top-1: {np.mean(fold_accs):.4f}')
    print(f'Final OOF Top-1: {acc:.4f}')
    print(f'Macro-F1: {np.mean(f1):.4f}')
    print(f'      A   B   C   D   rec')
    for i, lbl in enumerate(LABELS):
        row = cm[i]; rr = cm[i][i] / row.sum() if row.sum() else 0
        print(f'{lbl}: {row[0]:4d} {row[1]:4d} {row[2]:4d} {row[3]:4d} {rr:.1%}')
    print(f'per-class F1: A={f1[0]:.3f} B={f1[1]:.3f} C={f1[2]:.3f} D={f1[3]:.3f}')

    delta = acc - 0.702
    print(f'\n🏆 Baseline Top-1 = 0.7020')
    print(f'🚀 Stacking      = {acc:.4f}  ({delta:+.4f})')


if __name__ == '__main__':
    main()
