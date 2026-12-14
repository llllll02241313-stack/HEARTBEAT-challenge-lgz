"""WavLM 预训练特征提取 + baseline 训练。

核心思路：用 WavLM-base 的隐藏层输出 (最后 4 层平均 + 池化) 替换 log-Mel。

WavLM-base: 95M params, 24 layers, hidden=768
输入: 16kHz 单声道
输出: (frames, 768) → adaptive pool 到 (1, 64, 768) 类似 log-Mel 形状

用法：
  # 第一次跑会自动下载 WavLM-base 预训练权重（~370MB）
  python -m baseline.extract_wavlm
  python -m baseline.train --output-dir outputs/wavlm_baseline --cache-prefix train_hb_only_wavlm --epochs 20
  python -m baseline.eval --ckpt-dir outputs/wavlm_baseline --cache-prefix dev_hb_only_wavlm
"""
from __future__ import annotations

import sys, warnings, time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baseline.config import FEAT, PARQUET_DIR, CACHE_DIR, LABEL_TO_IDX
from baseline.extract import load_flac_from_bytes


def task_from_prompt(p: str) -> int:
    if "WAIT" in p and "RESPOND" in p:
        return 0
    return 1


def extract_wavlm_feature(wav: np.ndarray, model, processor, device: str = 'cpu') -> np.ndarray:
    """
    从 WavLM 提取 (time, 768) 的帧级表示。
    取最后 4 层 hidden states 平均 → mean pool 时间 → (1, 768)
    更简单：取最后一层，TemporalAvgPool → (1, 768)
    """
    import torch
    wav_tensor = torch.from_numpy(wav).float().unsqueeze(0).to(device)  # (1, T)
    
    with torch.no_grad():
        outputs = model(wav_tensor, output_hidden_states=True)
        # hidden_states: tuple of (1, T, 768) × 25
        last4 = torch.stack(outputs.hidden_states[-4:], dim=0).mean(dim=0)  # (1, T, 768)
        
        # Temporal Average Pooling → (1, 768)
        pooled = last4.mean(dim=1)  # (1, 768)
        
    return pooled.squeeze(0).cpu().numpy()  # (768,)


def pad_or_trim_wav(wav: np.ndarray, target_len: int, strat: str = 'last') -> np.ndarray:
    """截断/补齐 wav 到 target_len 个采样点"""
    if len(wav) >= target_len:
        if strat == 'last':
            return wav[-target_len:]
        elif strat == 'first':
            return wav[:target_len]
        else:  # center
            start = (len(wav) - target_len) // 2
            return wav[start:start + target_len]
    else:
        out = np.zeros(target_len, dtype=np.float32)
        if strat == 'first':
            out[:len(wav)] = wav
        else:
            out[-len(wav):] = wav
        return out


def process_split_wavlm(split_name: str, strat: str = 'last',
                        only_heartbeat: bool = True,
                        device: str = 'cpu') -> dict:
    import torch
    from transformers import WavLMModel, Wav2Vec2FeatureExtractor

    print(f'🔄 加载 WavLM-base (device={device})...')
    model = WavLMModel.from_pretrained(
        'microsoft/wavlm-base',
        torch_dtype=torch.float16 if device == 'cuda' else torch.float32,
    ).to(device)
    model.eval()

    # 12.8s @ 16kHz = 204800 samples (跟 TF1280 对齐)
    target_samples = FEAT.sr * 12.8

    shards = sorted((PARQUET_DIR / split_name).rglob('data.parquet'))
    Xs, ys, ids, lbls = [], [], [], []
    total_kept = 0

    for shard in shards:
        pf = pq.ParquetFile(str(shard))
        for batch in pf.iter_batches(batch_size=32):
            for row in batch.to_pylist():
                tid = task_from_prompt(row['prompt'])
                if only_heartbeat and tid != 0:
                    continue
                ans = row['answer']
                if ans not in LABEL_TO_IDX:
                    continue

                y, _ = load_flac_from_bytes(row['audio']['bytes'], FEAT.sr)
                y = pad_or_trim_wav(y, target_samples, strat)
                feat = extract_wavlm_feature(y, model, None, device)

                Xs.append(feat.astype(np.float16))
                ys.append(LABEL_TO_IDX[ans])
                ids.append(row['sample_id'])
                lbls.append(ans)
                total_kept += 1

    X = np.stack(Xs, axis=0)
    return {
        'X': X,              # (N, 768)
        'y': np.array(ys, dtype=np.int64),
        'ids': np.array(ids),
        'labels': np.array(lbls),
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--strat', default='last')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--no-heartbeat', action='store_true')
    parser.add_argument('--prefix', default='hb_only_wavlm')
    args = parser.parse_args()

    device = args.device if __import__('torch').cuda.is_available() else 'cpu'
    print(f'📌 WavLM 特征提取  strat={args.strat}  prefix={args.prefix}  device={device}')

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    for split in ['dev', 'train']:
        out = CACHE_DIR / f'{split}_{args.prefix}.npz'
        if out.exists():
            print(f'⏭  {out.name} 已存在')
            continue
        t0 = time.time()
        data = process_split_wavlm(
            split, strat=args.strat,
            only_heartbeat=not args.no_heartbeat,
            device=device,
        )
        np.savez_compressed(out, **data)
        dt = time.time() - t0
        lbls, counts = np.unique(data['labels'], return_counts=True)
        print(f'✅ {out.name}: X={data["X"].shape}  {dt/60:.1f} min  分布={dict(zip(lbls.tolist(), counts.tolist()))}')

    print('\n完成 ✅ 下一步：')
    print(f'  python -m baseline.train --output-dir outputs/wavlm_baseline --cache-prefix train_{args.prefix}')
    print(f'  python -m baseline.eval  --ckpt-dir outputs/wavlm_baseline --cache-prefix dev_{args.prefix}')


if __name__ == '__main__':
    main()
