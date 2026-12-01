"""
Parquet → log-Mel 缓存。

输出格式：
  outputs/features/
    dev.npz     包含 X_dev (N, 1, n_mels, time_frames) 和 y_dev (N,)，以及 ids、labels
    train.npz   同上

运行：
  python -m baseline.extract
"""

from __future__ import annotations

import io
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

# 抑制 librosa 的 numba/soxr 低频告警
warnings.filterwarnings("ignore", message=".*empty frequency set.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*HighresTimeStretch.*", category=UserWarning)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from baseline.config import (
    FEAT, PARQUET_DIR, CACHE_DIR, LABEL_TO_IDX, ensure_dirs,
)


def load_flac_from_bytes(audio_bytes: bytes, sr: int) -> tuple[np.ndarray, int]:
    """把 Parquet 里的 FLAC bytes 解码成 float32 waveform。"""
    import soundfile as sf
    with sf.SoundFile(io.BytesIO(audio_bytes)) as f:
        y = f.read(dtype="float32")
        src_sr = f.samplerate
    if src_sr != sr:
        import librosa
        y = librosa.resample(y, orig_sr=src_sr, target_sr=sr)
    return y.astype(np.float32), sr


def pad_or_trim(y: np.ndarray, target_len: int, strategy: str = "last") -> np.ndarray:
    """把变长 waveform 规整为 target_len。"""
    n = len(y)
    if n >= target_len:
        if strategy == "first":
            return y[:target_len]
        elif strategy == "center":
            start = (n - target_len) // 2
            return y[start:start + target_len]
        else:  # last
            return y[-target_len:]
    else:
        out = np.zeros(target_len, dtype=np.float32)
        out[:n] = y
        return out


def compute_logmel(y: np.ndarray, cfg) -> np.ndarray:
    """计算 log-Mel 频谱，输出 shape (n_mels, time_frames)。"""
    import librosa
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=cfg.sr,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
        power=2.0,
    )
    logmel = librosa.power_to_db(mel, ref=np.max)           # dB, 范围约 [-80, 0]
    return logmel.astype(np.float32)


def align_time(logmel: np.ndarray, target_t: int) -> np.ndarray:
    """logmel shape (F, T_ori) → (F, target_t)。少补零，多截断。"""
    F, T = logmel.shape
    if T >= target_t:
        return logmel[:, :target_t]
    pad = np.zeros((F, target_t - T), dtype=np.float32)
    return np.concatenate([logmel, pad], axis=1)


def normalize_bank(arr: np.ndarray) -> np.ndarray:
    """逐样本做 zero-mean unit-var（对整个 log-Mel 矩阵），避免大内存连续分配。"""
    # arr shape: (N, 1, F, T) → 就地逐样本 normalize
    out = np.empty_like(arr)
    for i in range(len(arr)):
        s = arr[i]          # (1, F, T)
        mean = s.mean()
        std  = s.std() + 1e-6
        out[i] = (s - mean) / std
    return out


def process_partition(parts_dir: Path, split_name: str, cfg) -> dict:
    """处理一个分区目录（含可能多个 parquet shard）。"""
    shards = sorted(parts_dir.rglob("data.parquet"))
    assert shards, f"no parquet shard under {parts_dir}"

    Xs, ys, ids, lbls = [], [], [], []
    t0 = time.time()

    for shard in shards:
        pf = pq.ParquetFile(str(shard))
        for batch in pf.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                aid = row["sample_id"]
                ans = row["answer"]
                if ans not in LABEL_TO_IDX:
                    continue
                lbl = LABEL_TO_IDX[ans]

                audio = row["audio"]
                y, _ = load_flac_from_bytes(audio["bytes"], cfg.sr)
                target_samples = cfg.n_fft // 2 + cfg.time_frames * cfg.hop_length
                y = pad_or_trim(y, target_samples, cfg.strategy)
                mel = compute_logmel(y, cfg)
                mel = align_time(mel, cfg.time_frames)

                Xs.append(mel)
                ys.append(lbl)
                ids.append(aid)
                lbls.append(ans)

    X = np.stack(Xs, axis=0)[:, None, ...].astype(np.float32)   # (N, 1, F, T) — 保留 log-Mel dB 原值
    y = np.array(ys, dtype=np.int64)
    ids = np.array(ids)
    lbls = np.array(lbls)

    dt = time.time() - t0
    print(f"[{split_name}] 处理 {len(X)} 条耗时 {dt:.1f} s → shape={X.shape}")
    return {"X": X, "y": y, "ids": ids, "labels": lbls}


def main() -> None:
    ensure_dirs()

    for split_name in ("dev", "train"):
        parts_dir = PARQUET_DIR / split_name
        out_path = CACHE_DIR / f"{split_name}.npz"
        if out_path.exists():
            print(f"⏭  {split_name}.npz 已存在，跳过 (delete 强制重跑)")
            continue

        data = process_partition(parts_dir, split_name, FEAT)
        np.savez_compressed(out_path, **data)
        print(f"✅ 已写入 {out_path}")


if __name__ == "__main__":
    main()
