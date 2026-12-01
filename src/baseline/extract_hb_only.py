"""只提取 HEARTBEAT 任务样本的特征（dev 500 + train 8000），同时保存 prompt_template_id 辅助特征。"""
from __future__ import annotations

import sys, warnings, time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baseline.config import FEAT, PARQUET_DIR, CACHE_DIR, LABEL_TO_IDX
from baseline.extract import load_flac_from_bytes, pad_or_trim, compute_logmel, align_time


def task_from_prompt(p: str) -> int:
    """0 = HEARTBEAT (我们要的四分类), 1 = MULTICHOICE (干扰)。"""
    if "WAIT" in p and "RESPOND" in p:
        return 0
    return 1


def process_split(split_name: str, strat: str = "last", only_heartbeat: bool = True) -> dict:
    shards = sorted((PARQUET_DIR / split_name).rglob("data.parquet"))
    Xs, ys, ids, lbls, tids = [], [], [], [], []

    for shard in shards:
        pf = pq.ParquetFile(str(shard))
        for batch in pf.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                tid = task_from_prompt(row["prompt"])
                if only_heartbeat and tid != 0:
                    continue                   # 只留 HEARTBEAT
                ans = row["answer"]
                if ans not in LABEL_TO_IDX:
                    continue
                target = FEAT.n_fft // 2 + FEAT.time_frames * FEAT.hop_length
                y, _ = load_flac_from_bytes(row["audio"]["bytes"], FEAT.sr)
                y = pad_or_trim(y, target, strat)
                mel = compute_logmel(y, FEAT)
                mel = align_time(mel, FEAT.time_frames)

                Xs.append(mel.astype(np.float16))
                ys.append(LABEL_TO_IDX[ans])
                ids.append(row["sample_id"])
                lbls.append(ans)
                tids.append(tid)

    X = np.stack(Xs, axis=0)[:, None, ...]
    return {
        "X": X,
        "y": np.array(ys, dtype=np.int64),
        "ids": np.array(ids),
        "labels": np.array(lbls),
        "prompt_tid": np.array(tids, dtype=np.int64),   # 0 = HB, 1 = MC
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--strat", default="last", choices=["last", "center", "first"],
                        help="截断策略：last=取最后N秒, center=居中, first=取前N秒")
    parser.add_argument("--no-heartbeat", action="store_true",
                        help="不过滤 MULTICHOICE，用完整 1000 dev / 18000 train")
    parser.add_argument("--prefix", default=None,
                        help="输出文件前缀，默认根据 strat+only_heartbeat 自动生成")
    args = parser.parse_args()

    strat = args.strat
    only_hb = not args.no_heartbeat
    prefix = args.prefix if args.prefix else ("hb_only" if only_hb else "full")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"📌 strat={strat}  only_heartbeat={only_hb}  prefix={prefix}")

    for split in ["dev", "train"]:
        out = CACHE_DIR / f"{split}_{prefix}.npz"
        if out.exists():
            print(f"⏭  {out.name} 已存在，跳过")
            continue
        t0 = time.time()
        data = process_split(split, strat=strat, only_heartbeat=only_hb)
        np.savez_compressed(out, **data)
        dt = time.time() - t0
        labels, counts = np.unique(data["labels"], return_counts=True)
        print(f"✅ {out.name}: {data['X'].shape}  {dt/60:.1f} min  "
              f"分布 {dict(zip(labels.tolist(), counts.tolist()))}  "
              f"tids={np.unique(data['prompt_tid']).tolist()}")

    print("\n完成 ✅")


if __name__ == "__main__":
    main()
