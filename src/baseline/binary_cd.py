"""C↔D 专门二分类后处理 — 解决 D recall 只有 40.7% 的瓶颈。

思路:
  1. 四分类 AudioCNN 预测后，如果预测是 C 或 D → 过一个专门二分类器
  2. 这个二分类器用 train 集上真实 C/D 样本训练，专门区分 CONTINUE vs YIELD

输入: 现有 .npz 特征缓存 + 现有 best.pt（不需要原始 wav）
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

from baseline.config import CACHE_DIR
from baseline.model import AudioCNN

LABELS = ['A', 'B', 'C', 'D']
CIDX, DIDX = 2, 3  # C=2, D=3


class BinaryCD(nn.Module):
    """从 AudioCNN 最后一层特征接二分类头。"""

    def __init__(self, audio_cnn: AudioCNN, hidden: int = 64):
        super().__init__()
        self.backbone = audio_cnn  # 共享权重（但训练时冻结）
        # backbone 输出是 (B, 4) logits，我们用 pre-GAP 特征
        # 简单版: 直接用 logits 的差值或新增 head
        self.head = nn.Sequential(
            nn.Linear(4, hidden),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        with torch.no_grad():
            feats = self.backbone(x)  # (B, 4)
        return self.head(feats)


class BetterBinaryCD(nn.Module):
    """不共享 AudioCNN，直接自己吃 log-Mel → 2 类。"""

    def __init__(self, in_shape=(1, 64, 1280), hidden: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, hidden), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def train_binary(X_tr, y_tr, X_va, y_va, epochs=30, lr=3e-4, device='cpu'):
    torch.manual_seed(42); np.random.seed(42)
    model = BetterBinaryCD().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    criterion = nn.CrossEntropyLoss()
    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    loader = DataLoader(ds, batch_size=32, shuffle=True)

    best_val_acc, best_state, patience = 0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        for Xb, yb in loader:
            logits = model(Xb.to(device))
            loss = criterion(logits, yb.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(torch.from_numpy(X_va).to(device)).cpu().numpy()
        val_acc = float((val_logits.argmax(1) == y_va).mean())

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
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--train-cache', default='train_hb_only')
    parser.add_argument('--dev-cache', default='dev_hb_only')
    parser.add_argument('--ckpt-dir', default='outputs/hb_only_weighted')
    args = parser.parse_args()

    device = args.device
    print(f'🖥  device = {device}')

    # 加载 train 和 dev log-Mel 特征
    train_d = np.load(str(CACHE_DIR / f'{args.train_cache}.npz'), allow_pickle=True)
    dev_d = np.load(str(CACHE_DIR / f'{args.dev_cache}.npz'), allow_pickle=True)

    X_train_full = train_d['X'].astype(np.float32)
    y_train_full = train_d['y']  # 0=A, 1=B, 2=C, 3=D
    X_dev = dev_d['X'].astype(np.float32)
    y_dev = dev_d['y']
    ids_dev = dev_d['ids']

    print(f'train: {X_train_full.shape}  dev: {X_dev.shape}')

    # ⭐ 只拿 train 里的 C 和 D 样本来训练二分类器
    train_cd_mask = (y_train_full == CIDX) | (y_train_full == DIDX)
    X_cd = X_train_full[train_cd_mask]
    y_cd = (y_train_full[train_cd_mask] == DIDX).astype(np.int64)  # 0=C, 1=D

    # 切 90/10
    n_cd = len(y_cd)
    idx = np.random.RandomState(42).permutation(n_cd)
    n_tr = int(n_cd * 0.9)
    X_cd_tr, y_cd_tr = X_cd[idx[:n_tr]], y_cd[idx[:n_tr]]
    X_cd_va, y_cd_va = X_cd[idx[n_tr:]], y_cd[idx[n_tr:]]
    print(f'train C/D 子集: {n_cd} 条 → train={n_tr}, val={n_cd - n_tr}')
    print(f'  C={np.sum(y_cd==0)}, D={np.sum(y_cd==1)}')

    # 加载四分类模型（冻结，只用来做初始预测）
    print(f'\n📦 加载冠军 AudioCNN → {args.ckpt_dir}')
    ckpt = torch.load(str(Path(r'D:\具身大作业\HEARTBEAT_challenge_baseline-main') / args.ckpt_dir / 'best.pt'),
                      map_location='cpu', weights_only=False)
    sys.path.insert(0, r'D:\具身大作业\HEARTBEAT_challenge_baseline-main\src')
    from baseline.config import MODEL
    four_way = AudioCNN(in_ch=MODEL.in_channels, n_classes=MODEL.n_classes, dropout=0.0,
                        n_mels=MODEL.n_mels, time_frames=MODEL.time_frames)
    four_way.load_state_dict(ckpt['model_state'])
    four_way.eval()

    # 先用四分类做 dev 预测（batch 推理防 OOM）
    with torch.no_grad():
        all_preds = []
        for i in range(0, len(X_dev), 64):
            logits = four_way(torch.from_numpy(X_dev[i:i+64]))
            all_preds.append(logits.argmax(1).numpy())
        base_preds = np.concatenate(all_preds)
    base_acc = float((base_preds == y_dev).mean())
    print(f'\n🏆 冠军 baseline Top-1 (dev): {base_acc:.4f}')

    # 训练 C↔D 二分类器
    print(f'\n🔄 训练 C↔D 二分类器 ...')
    t0 = time.time()
    cd_model, cd_val_acc = train_binary(X_cd_tr, y_cd_tr, X_cd_va, y_cd_va, device=device)
    print(f'   完成! C↔D val 准确率 = {cd_val_acc:.4f}  ({time.time()-t0:.0f}s)')

    # 后处理：修正四分类里预测是 C 或 D 的
    print(f'\n🎯 后处理修正 ...')
    final_preds = base_preds.copy()

    # 找出四分类预测为 C 或 D 的样本
    cd_mask = (base_preds == CIDX) | (base_preds == DIDX)
    if cd_mask.sum() > 0:
        X_amb = X_dev[cd_mask]
        with torch.no_grad():
            cd_probs_list = []
            for i in range(0, len(X_amb), 64):
                cd_probs_list.append(cd_model(torch.from_numpy(X_amb[i:i+64]).to(device)).cpu().numpy())
            cd_probs = np.concatenate(cd_probs_list)
        # 二分类器输出 [C, D] → 如果 argmax=1 表示 D
        cd_final = cd_probs.argmax(1)  # 0=C, 1=D
        cd_labels = np.where(cd_final == 1, DIDX, CIDX)  # 映射回原始标签
        final_preds[cd_mask] = cd_labels

        print(f'   修正样本数: {cd_mask.sum()}')
        # 对比修正前后的准确率变化
        before_cd_correct = int(((base_preds == y_dev) & cd_mask).sum())
        after_cd_correct = int(((final_preds == y_dev) & cd_mask).sum())
        print(f'   C/D 模糊样本修正前正确: {before_cd_correct}/{cd_mask.sum()}')
        print(f'   C/D 模糊样本修正后正确: {after_cd_correct}/{cd_mask.sum()}')

    final_acc = float((final_preds == y_dev).mean())
    delta = final_acc - base_acc

    print(f'\n' + '='*50)
    print('📊 最终结果')
    print('='*50)
    print(f'🏆 Baseline Top-1  : {base_acc:.4f}')
    print(f'🚀 +CD 二分类修正  : {final_acc:.4f}  ({delta:+.4f})')

    # 详细混淆矩阵对比
    def print_cm(name, preds):
        cm = np.zeros((4, 4), dtype=np.int64)
        for p, g in zip(preds, y_dev):
            cm[g, p] += 1
        acc = float((preds == y_dev).mean())
        print(f'\n{name}:')
        print(f'      A   B   C   D   rec')
        for i, lbl in enumerate(LABELS):
            row = cm[i]; rr = cm[i][i] / row.sum() if row.sum() else 0
            print(f'{lbl}: {row[0]:4d} {row[1]:4d} {row[2]:4d} {row[3]:4d} {rr:.1%}')
        # D recall 特别关注
        d_recall = cm[DIDX, DIDX] / cm[DIDX].sum()
        print(f'  D recall = {d_recall:.1%}')

    print_cm('Baseline (冠军)', base_preds)
    print_cm('+CD 二分类修正', final_preds)


if __name__ == '__main__':
    main()
