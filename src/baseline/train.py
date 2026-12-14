"""训练脚本：固定 seed → 内部 train/val 划分 → 训练 → 保存最佳模型

运行：
  python -m baseline.train
  python -m baseline.train --epochs 20 --lr 1e-3 --output-dir outputs/cnn_weighted
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, SubsetRandomSampler, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from baseline.config import (
    TRAIN, MODEL, CACHE_DIR, OUTPUT_DIR, ensure_dirs,
)
from baseline.model import AudioCNN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_cache(path: Path) -> dict:
    d = np.load(str(path), allow_pickle=True)
    return {k: d[k] for k in d.files}


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return (pred == labels).float().mean().item()


class FocalLoss(torch.nn.Module):
    """Focal Loss — 解决 D 类别不平衡。"""
    def __init__(self, alpha=None, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = None
        if alpha is not None:
            self.alpha = torch.tensor(alpha, dtype=torch.float32)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce)
        fl = ((1 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            fl = self.alpha.to(logits.device)[targets] * fl
        return fl.mean()


def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.4):
    """Mixup 数据增强。"""
    if alpha <= 0:
        return x, y, x, y, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam


def specaugment(x: torch.Tensor, freq_mask_param: int = 15, time_mask_param: int = 35,
                n_masks: int = 2, p: float = 1.0) -> torch.Tensor:
    """SpecAugment：time masking + frequency masking，只在 train_one_epoch 里训练阶段使用。

    x: (B, 1, F, T) log-Mel tensor
    freq_mask_param: 单个 mask 覆盖的最大 freq bin 数
    time_mask_param: 单个 mask 覆盖的最大 time frame 数
    n_masks: time/freq 方向各做几次 mask
    p: 应用概率（默认 1.0）
    """
    if torch.rand(1).item() > p:
        return x
    B, _, F, T = x.shape
    device = x.device
    for _ in range(n_masks):
        # freq mask
        f = torch.randint(0, freq_mask_param + 1, (1,), device=device).item()
        f0 = torch.randint(0, max(1, F - f), (1,), device=device).item() if F - f > 0 else 0
        x[:, :, f0:f0 + f, :] = 0
        # time mask
        t = torch.randint(0, time_mask_param + 1, (1,), device=device).item()
        t0 = torch.randint(0, max(1, T - t), (1,), device=device).item() if T - t > 0 else 0
        x[:, :, :, t0:t0 + t] = 0
    return x


def train_one_epoch(model, loader, opt, sched, dev, label_smoothing: float,
                    cls_weight: torch.Tensor | None = None, use_specaug: bool = False,
                    mixup_alpha: float = 0.0, use_focal: bool = False):
    model.train()
    total_loss, total_acc, steps = 0.0, 0.0, 0
    focal = FocalLoss(alpha=cls_weight.cpu().tolist() if cls_weight is not None else None, gamma=2.0)
    for Xb, yb in loader:
        Xb, yb = Xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
        if use_specaug:
            Xb = specaugment(Xb)
        if mixup_alpha > 0:
            Xb, y_orig, y_perm, lam = mixup_data(Xb, yb, mixup_alpha)

        opt.zero_grad(set_to_none=True)
        logits = model(Xb)

        if use_focal:
            if mixup_alpha > 0:
                loss = lam * focal(logits, y_orig) + (1 - lam) * focal(logits, y_perm)
            else:
                loss = focal(logits, yb)
        elif label_smoothing > 0:
            log_probs = F.log_softmax(logits, dim=1)
            n_cls = log_probs.size(1)
            with torch.no_grad():
                smooth = torch.full_like(log_probs, label_smoothing / (n_cls - 1))
                smooth.scatter_(1, yb.unsqueeze(1), 1 - label_smoothing)
            per_sample = -(smooth * log_probs).sum(dim=1)
            if cls_weight is not None:
                per_sample = per_sample * cls_weight[yb]
            loss = per_sample.mean()
        else:
            loss = torch.nn.CrossEntropyLoss(weight=cls_weight if cls_weight is not None else None)(logits, yb)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        total_loss += loss.item()
        # mixup 用原始 yb 算 acc（lam 可能很低）
        total_acc += accuracy(logits, yb) if mixup_alpha <= 0 else accuracy(logits, y_orig)
        steps += 1
    if sched is not None:
        sched.step()
    return total_loss / steps, total_acc / steps


@torch.no_grad()
def evaluate(model, loader, dev) -> dict:
    model.eval()
    preds, gts = [], []
    total_loss, steps = 0.0, 0
    loss_fn = torch.nn.CrossEntropyLoss()
    for Xb, yb in loader:
        Xb, yb = Xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
        logits = model(Xb)
        total_loss += loss_fn(logits, yb).item()
        preds.append(logits.argmax(dim=1).cpu().numpy())
        gts.append(yb.cpu().numpy())
        steps += 1
    preds = np.concatenate(preds)
    gts   = np.concatenate(gts)
    return {"loss": total_loss / steps, "acc": float((preds == gts).mean()),
            "preds": preds, "gts": gts}


def compute_class_weights(idx: np.ndarray, y_all: np.ndarray, n_classes: int = 4) -> torch.Tensor:
    """温和 inverse-frequency（开平方），少数类权重大但不过度。"""
    counts = np.bincount(y_all[idx], minlength=n_classes).astype(np.float32)
    total  = counts.sum()
    w      = np.sqrt(total) / (np.sqrt(n_classes) * np.sqrt(counts))   # 开平方弱化
    w[np.isinf(w)] = 1.0
    w      = w / w.mean()   # 归一化到均值 1
    return torch.from_numpy(w.astype(np.float32))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=TRAIN.epochs)
    parser.add_argument("--batch-size", type=int, default=TRAIN.batch_size)
    parser.add_argument("--lr", type=float, default=TRAIN.lr)
    parser.add_argument("--val-ratio", type=float, default=TRAIN.val_ratio)
    parser.add_argument("--seed", type=int, default=TRAIN.seed)
    parser.add_argument("--device", default=TRAIN.device)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--label-smoothing", type=float, default=TRAIN.label_smoothing)
    parser.add_argument("--weighted", action="store_true", help="启用 inverse-frequency 类别权重")
    parser.add_argument("--specaug", action="store_true", help="启用 SpecAugment (freq+time masking)")
    parser.add_argument("--mixup", type=float, default=0.0, help="Mixup alpha, 0 表示关闭")
    parser.add_argument("--focal", action="store_true", help="使用 Focal Loss (gamma=2.0) 替代 CE")
    parser.add_argument("--early-stop", type=int, default=TRAIN.early_stop_patience,
                        help="early stop patience")
    parser.add_argument("--cache-prefix", default=None,
                        help="缓存前缀 (如 'train_last'/'dev_last'), 默认使用 train.npz")
    args = parser.parse_args()

    out_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 output → {out_dir}")

    set_seed(args.seed)
    ensure_dirs()

    dev = args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    print(f"🖥  device = {dev}")

    # ── 加载 train 缓存 ────────────────────────────────────
    print("加载 train 缓存 ...")
    train_cache = CACHE_DIR / (f"{args.cache_prefix}.npz" if args.cache_prefix else "train.npz")
    data = load_cache(train_cache)
    X, y = data["X"], data["y"]
    # 不强制 cast float32，保持 npz 原始 dtype (float16 → GPU 上自动转 float32)
    print(f"  src = {train_cache.name}")
    print(f"  X={X.shape} dtype={X.dtype}  y={y.shape}")

    # ── 固定 seed 下的 train/val 划分（只存索引，不复制数组）
    n_total = len(X)
    n_train = int(n_total * (1 - args.val_ratio))
    perm = np.random.RandomState(args.seed).permutation(n_total)
    tr_idx, va_idx = perm[:n_train], perm[n_train:]
    print(f"  train={len(tr_idx)}  val={len(va_idx)}")
    tr_counts = np.bincount(y[tr_idx], minlength=MODEL.n_classes).tolist()
    va_counts = np.bincount(y[va_idx], minlength=MODEL.n_classes).tolist()
    print(f"  train 分布 A/B/C/D: {tr_counts}")
    print(f"  val   分布 A/B/C/D: {va_counts}")

    # ── 类别加权 CrossEntropy（可选 inverse frequency）─────
    if args.weighted:
        cls_weight = compute_class_weights(tr_idx, y, MODEL.n_classes).to(dev)
        print(f"⚖️  启用类别权重 (sqrt inv-freq): {[round(v,3) for v in cls_weight.tolist()]}")
    else:
        cls_weight = None
        print("⚖️  无类别加权")

    # ── DataLoader（Subset 不复制数组，内存友好；float16→float32 在 batch 里做）
    def collate(batch):
        xs, ys = zip(*batch)
        xs = torch.stack([x.float() if x.dtype == torch.float16 else x for x in xs])
        ys = torch.stack(ys)
        return xs, ys
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    train_loader = DataLoader(
        Subset(ds, tr_idx.tolist()),
        batch_size=args.batch_size, shuffle=True, collate_fn=collate,
        num_workers=args.num_workers, pin_memory=(dev == "cuda"),
    )
    val_loader = DataLoader(
        Subset(ds, va_idx.tolist()),
        batch_size=args.batch_size, shuffle=False, collate_fn=collate,
        num_workers=args.num_workers, pin_memory=(dev == "cuda"),
    )

    # ── 模型 & 优化器 ─────────────────────────────────────
    model = AudioCNN(
        in_ch=MODEL.in_channels, n_classes=MODEL.n_classes,
        dropout=MODEL.dropout, n_mels=MODEL.n_mels, time_frames=MODEL.time_frames,
    ).to(dev)
    print(f"📦 AudioCNN params: {model.param_count()}")

    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=TRAIN.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # ── 训练循环 ──────────────────────────────────────────
    best_val_acc = 0.0
    best_epoch   = 0
    patience_cnt = 0
    history      = []
    t_start      = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, opt, sched, dev, args.label_smoothing,
            cls_weight=cls_weight, use_specaug=args.specaug,
            mixup_alpha=args.mixup, use_focal=args.focal,
        )
        val = evaluate(model, val_loader, dev)
        ep_sec = time.time() - t0

        print(f"[E{epoch:02d}/{args.epochs}] "
              f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
              f"val_loss={val['loss']:.4f} val_acc={val['acc']:.4f}  "
              f"({ep_sec:.1f}s)")

        history.append({
            "epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
            "val_loss": val["loss"], "val_acc": val["acc"],
            "lr": opt.param_groups[0]["lr"],
        })

        if val["acc"] > best_val_acc:
            best_val_acc = val["acc"]
            best_epoch   = epoch
            patience_cnt = 0
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "cls_weight": cls_weight.cpu() if cls_weight is not None else None,
                "val_acc": val["acc"],
                "model_config": vars(MODEL),
                "label_smoothing": args.label_smoothing,
                "weighted": args.weighted,
            }, out_dir / "best.pt")
            print(f"  ✨ 新 best val_acc={val['acc']:.4f}，已保存")
        else:
            patience_cnt += 1
            if patience_cnt >= args.early_stop:
                print(f"🛑 early stop at epoch {epoch}")
                break

    total_min = (time.time() - t_start) / 60
    print(f"\n训练完成：best_epoch={best_epoch}  best_val_acc={best_val_acc:.4f}  耗时 {total_min:.1f} min")

    # ── 保存 history + config ─────────────────────────────
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "train_config.json").write_text(json.dumps({
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "lr": args.lr, "val_ratio": args.val_ratio, "device": dev,
        "best_epoch": best_epoch, "best_val_acc": best_val_acc,
        "train_size": len(tr_idx), "val_size": len(va_idx),
        "cls_weight": cls_weight.cpu().tolist() if cls_weight is not None else None,
        "label_smoothing": args.label_smoothing,
        "weighted": args.weighted,
    }, indent=2))
    print(f"📝 日志写入 {out_dir}")


if __name__ == "__main__":
    main()
