"""提取 test split 特征（无 ground truth，只输出 ids + X）。

用法：
  python -m baseline.extract_test

输出：outputs/features/test_hb_only.npz（含 X, ids, prompt_tid）
"""
from __future__ import annotations

import sys, warnings, time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baseline.config import FEAT, PARQUET_DIR, CACHE_DIR
from baseline.extract import load_flac_from_bytes, pad_or_trim, compute_logmel, align_time


def task_from_prompt(p: str) -> int:
    """0 = HEARTBEAT, 1 = MULTICHOICE"""
    if "WAIT" in p and "RESPOND" in p:
        return 0
    return 1


def process_test(strat: str = "last", only_heartbeat: bool = True) -> dict:
    """处理 test split（无 ground truth）"""
    test_dir = PARQUET_DIR / "test"
    if not test_dir.exists():
        # 有些官方数据用 dev/unlabeled 表示 test 候选，兼容一下
        for alt in ["dev_unlabeled", "dev/test", "test/dev"]:
            alt_dir = PARQUET_DIR / alt
            if alt_dir.exists():
                test_dir = alt_dir
                break

    if not test_dir.exists():
        raise FileNotFoundError(
            f"未找到 test parquet 目录：{test_dir}\n"
            f"请先从挑战赛平台下载 test 集放到：{test_dir}/"
        )

    shards = sorted(test_dir.rglob("data.parquet"))
    if not shards:
        raise FileNotFoundError(f"{test_dir} 下没有 data.parquet")

    Xs, ids, tids = [], [], []
    total_kept = 0

    for shard in shards:
        pf = pq.ParquetFile(str(shard))
        for batch in pf.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                tid = task_from_prompt(row["prompt"])
                if only_heartbeat and tid != 0:
                    continue

                target = FEAT.n_fft // 2 + FEAT.time_frames * FEAT.hop_length
                y, _ = load_flac_from_bytes(row["audio"]["bytes"], FEAT.sr)
                y = pad_or_trim(y, target, strat)
                mel = compute_logmel(y, FEAT)
                mel = align_time(mel, FEAT.time_frames)

                Xs.append(mel.astype(np.float16))
                ids.append(row["sample_id"])
                tids.append(tid)
                total_kept += 1

    X = np.stack(Xs, axis=0)[:, None, ...]
    return {
        "X": X,
        "ids": np.array(ids),
        "prompt_tid": np.array(tids, dtype=np.int64),
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--strat", default="last", choices=["last", "center", "first"])
    parser.add_argument("--no-heartbeat", action="store_true",
                        help="不过滤 MULTICHOICE（如果 test 集 prompt 模板不同）")
    parser.add_argument("--prefix", default="hb_only")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / f"test_{args.prefix}.npz"

    if out.exists():
        print(f"⏭  {out.name} 已存在，跳过（删了重跑：del {out}）")
        return

    print(f"📌 test split  strat={args.strat}  only_heartbeat={not args.no_heartbeat}")
    t0 = time.time()
    data = process_test(strat=args.strat, only_heartbeat=not args.no_heartbeat)
    np.savez_compressed(out, **data)
    dt = time.time() - t0
    print(f"✅ {out.name}: X={data['X'].shape}  {dt/60:.1f} min  样本数={len(data['ids'])}")
    print(f"   tids={np.unique(data['prompt_tid']).tolist()}  (0=HB, 1=MC)")
    print("\n完成 ✅ 下一步：python -m baseline.run_test --ckpt-dir outputs/hb_only_weighted")


if __name__ == "__main__":
    main()
