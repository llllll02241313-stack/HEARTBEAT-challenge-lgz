"""Run test split inference — no ground truth, just predictions.

用法：
  # 1) 先提 test 特征（需要 test parquet 在 PARQUET_DIR/test/）
  python -m baseline.extract_test

  # 2) 跑推理（读 outputs/features/test_hb_only.npz）
  python -m baseline.run_test --ckpt-dir outputs/hb_only_weighted

  # 输出：outputs/hb_only_weighted/test_predictions.json
  # 格式：[{"sample_id": "...", "predicted": "A", "prob_A": ..., ...}, ...]
  # 可直接提交排行榜
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from baseline.config import MODEL, OUTPUT_DIR, CACHE_DIR, IDX_TO_LABEL
from baseline.model import AudioCNN


def load_cache(path: Path) -> dict:
    d = np.load(str(path), allow_pickle=True)
    return {k: d[k] for k in d.files}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", default="outputs/hb_only_weighted")
    parser.add_argument("--cache-prefix", default="test_hb_only",
                        help="test cache 前缀，默认 test_hb_only")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_path = ckpt_dir / "best.pt"
    assert ckpt_path.exists(), f"未找到 {ckpt_path}"

    cache_path = CACHE_DIR / f"{args.cache_prefix}.npz"
    assert cache_path.exists(), (
        f"未找到 {cache_path}，请先跑：\n  python -m baseline.extract_test"
    )

    dev = args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    print(f"🖥  device = {dev}")

    # 加载模型
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = AudioCNN(
        in_ch=MODEL.in_channels, n_classes=MODEL.n_classes,
        dropout=0.0, n_mels=MODEL.n_mels, time_frames=MODEL.time_frames,
    ).to(dev)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # 加载 test 特征
    cache = load_cache(cache_path)
    X = cache["X"]
    ids = cache["ids"]
    if X.dtype != np.float32:
        X = X.astype(np.float32)
    print(f"📂 {cache_path.name}: X={X.shape}  样本数={len(ids)}")

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X)),
        batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=(dev == "cuda"),
    )

    # 推理
    all_probs, all_preds = [], []
    with torch.no_grad():
        for (Xb,) in loader:
            Xb = Xb.to(dev)
            logits = model(Xb)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_probs.append(probs)
            all_preds.append(preds)

    preds = np.concatenate(all_preds)
    probs = np.concatenate(all_probs)

    # 导出
    pred_list = []
    for sid, p, prob in zip(ids, preds, probs):
        pred_list.append({
            "sample_id": str(sid),
            "predicted": str(IDX_TO_LABEL[int(p)]),
            "prob_A": float(prob[0]),
            "prob_B": float(prob[1]),
            "prob_C": float(prob[2]),
            "prob_D": float(prob[3]),
        })

    out_path = ckpt_dir / "test_predictions.json"
    out_path.write_text(json.dumps(pred_list, ensure_ascii=False, indent=2))
    print(f"\n📝 {len(pred_list)} 条 test 预测 → {out_path}")

    # 检查分布
    from collections import Counter
    dist = Counter(p["predicted"] for p in pred_list)
    print(f"预测分布: {dict(dist)}")
    print(f"\n✅ 完成！文件可直接提交排行榜。")


if __name__ == "__main__":
    main()
