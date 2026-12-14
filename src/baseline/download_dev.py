"""快速下载 HEARTBEAT Track I 原始数据（dev + train）。

从 HuggingFace inclusionAI/Realtime-Venus repo 的 data/HEARTBEAT_Challenge 目录下载。
参考官方 packs.json + download_data.py 的做法，但更简单（只用 HuggingFace API）。

快速模式：先只下 dev（563 MB，1-2 min），train 太大（10 GB）可以之后再说。
"""
import os, sys, json, time, warnings
from pathlib import Path

warnings.filterwarnings('ignore')

# 用 huggingface_hub 直接从 repo 拉
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = 'inclusionAI/Realtime-Venus'
SUB_DIR = 'data/HEARTBEAT_Challenge/track1/task1'
TARGET = Path(r'D:\具身大作业\HEARTBEAT_challenge_baseline-main\downloads\track1\task1')


def download_shards(split: str, quick_dev: bool = True) -> None:
    """下载一个 split 的所有 shard。"""
    target_dir = TARGET / split
    target_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    files = api.list_repo_files(REPO_ID, repo_type='dataset', path_prefix=f'{SUB_DIR}/{split}')
    print(f'📂 {split}: {len(files)} files → {f"{SUB_DIR}/{split}"}')

    for fname in files:
        local = target_dir / Path(fname).name
        if local.exists() and local.stat().st_size > 0:
            print(f'  ⏭  {local.name} 已存在 ({local.stat().st_size/1e6:.1f} MB)')
            continue

        print(f'  ⬇  {Path(fname).name} ...', end=' ', flush=True)
        t0 = time.time()
        # 用 direct download URL
        url = f'https://huggingface.co/datasets/{REPO_ID}/resolve/main/{fname}'
        import urllib.request
        urllib.request.urlretrieve(url, str(local))
        mb = local.stat().st_size / 1e6
        print(f'{mb:.1f} MB  ({time.time()-t0:.0f}s)')


def main():
    print(f'🎯 目标: {TARGET}')
    print()

    # Step 1: 下 dev（小，563 MB）
    print('='*50)
    print('Step 1: 下载 dev')
    print('='*50)
    download_shards('dev')

    # Step 2: 下 train（大，10 GB）——跳过除非 --full
    print()
    if '--full' in sys.argv:
        print('='*50)
        print('Step 2: 下载 train（⚠️ 10 GB，预计 10-30 min）')
        print('='*50)
        download_shards('train')
    else:
        print('⏭  train 跳过（加 --full 下载全量 10 GB）')

    print(f'\n✅ 完成 → {TARGET}')


if __name__ == '__main__':
    main()
