"""truncation 消融：为每种策略（last/center/first）独立提取 train+dev 缓存。

运行：
  python -m baseline.ablation_trunc
"""
from __future__ import annotations

import sys, warnings, time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baseline.config import FEAT, PARQUET_DIR, CACHE_DIR, LABEL_TO_IDX
from baseline.extract import (
    load_flac_from_bytes, pad_or_trim, compute_logmel, align_time,
)


def process_split(split_name: str, strategy: str, cfg) -> dict:
    """用指定 truncation 策略处理一个 split。"""
    shards = sorted((PARQUET_DIR / split_name).rglob("data.parquet"))
    Xs, ys, ids, lbls = [], [], [], []

    for shard in shards:
        pf = pq.ParquetFile(str(shard))
        for batch in pf.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                ans = row["answer"]
                if ans not in LABEL_TO_IDX:
                    continue
                target = cfg.n_fft // 2 + cfg.time_frames * cfg.hop_length
                y, _ = load_flac_from_bytes(row["audio"]["bytes"], cfg.sr)
                y = pad_or_trim(y, target, strategy)
                mel = compute_logmel(y, cfg)
                mel = align_time(mel, cfg.time_frames)

                Xs.append(mel.astype(np.float16))   # float16 省内存
                ys.append(LABEL_TO_IDX[ans])
                ids.append(row["sample_id"])
                lbls.append(ans)

    X = np.stack(Xs, axis=0)[:, None, ...]
    return {
        "X": X,
        "y": np.array(ys, dtype=np.int64),
        "ids": np.array(ids),
        "labels": np.array(lbls),
    }


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    strategies = ["last", "center", "first"]
    for strat in strategies:
        for split in ["dev", "train"]:
            out = CACHE_DIR / f"{split}_{strat}.npz"
            if out.exists():
                print(f"⏭  已存在: {out.name}")
                continue
            t0 = time.time()
            data = process_split(split, strat, FEAT)
            np.savez_compressed(out, **data)
            dt = time.time() - t0
            labels, counts = np.unique(data["labels"], return_counts=True)
            print(f"✅ {out.name}: {data['X'].shape}  {dt/60:.1f} min  分布 {dict(zip(labels.tolist(), counts.tolist()))}")
    print("\n全部策略提取完成 ✅")


if __name__ == "__main__":
    main()
