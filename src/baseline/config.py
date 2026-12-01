"""全局超参数——所有脚本共享此文件，改一处即全站一致。"""

from dataclasses import dataclass, asdict
from pathlib import Path


# ── 路径 ──────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]          # HEARTBEAT_challenge_baseline-main
PARQUET_DIR = REPO_ROOT / "downloads" / "track1" / "task1" / "export" / "parquet" / "track1" / "task1"
CACHE_DIR   = REPO_ROOT / "outputs" / "features"          # log-Mel .npy 缓存
OUTPUT_DIR  = REPO_ROOT / "outputs" / "cnn_baseline"      # 模型、预测、评估报告


# ── 标签映射 ────────────────────────────────────────────────
LABEL_TO_IDX = {"A": 0, "B": 1, "C": 2, "D": 3}
IDX_TO_LABEL = {v: k for k, v in LABEL_TO_IDX.items()}


# ── 特征提取 ────────────────────────────────────────────────
@dataclass
class FeatConfig:
    sr: int           = 16000        # 强制重采样
    n_mels: int       = 64
    hop_length: int   = 160          # 10 ms
    n_fft: int        = 512
    fmin: float       = 0.0
    fmax: float       = 8000.0
    time_frames: int  = 1280         # 固定时间长度（≈ 12.8 s）
    strategy: str     = "last"       # "last" 取最后 N 秒；"first" 取前 N 秒；"center" 居中


# ── 训练 ──────────────────────────────────────────────────────
@dataclass
class TrainConfig:
    seed: int              = 42
    batch_size: int        = 64
    num_workers: int       = 2       # Windows 上设 0 更稳；GPU 训练时可调高
    epochs: int            = 30
    lr: float              = 3e-4
    weight_decay: float    = 1e-4
    val_ratio: float       = 0.1
    early_stop_patience: int = 6
    device: str            = "cuda"   # 自动回退 "cpu"
    label_smoothing: float = 0.1


# ── 模型 ──────────────────────────────────────────────────────
@dataclass
class ModelConfig:
    in_channels: int  = 1
    n_mels: int       = 64           # 必须与 FeatConfig.n_mels 一致
    time_frames: int  = 1280         # 必须与 FeatConfig.time_frames 一致
    n_classes: int    = 4
    dropout: float    = 0.3


def ensure_dirs() -> None:
    """确保缓存与输出目录存在。"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


FEAT   = FeatConfig()
TRAIN  = TrainConfig()
MODEL  = ModelConfig()
