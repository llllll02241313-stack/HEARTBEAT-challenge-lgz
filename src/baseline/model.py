"""轻量 CNN：log-Mel → 4 类动作 (WAIT/RESPOND/CONTINUE/YIELD)。

参数量估算：约 0.5M，单 batch 前向 <1 ms (RTX 5060 Ti)。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AudioCNN(nn.Module):
    """4 层卷积 + GAP + 分类头。输入 (B, 1, F, T)。"""

    def __init__(self, in_ch: int = 1, n_classes: int = 4, dropout: float = 0.3,
                 n_mels: int = 64, time_frames: int = 1280):
        super().__init__()
        self.n_classes = n_classes

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch,  32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32,    32, kernel_size=3, stride=2, padding=1),  # /2
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(32,  64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64,  64, kernel_size=3, stride=2, padding=1),  # /4
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(64,  128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1), # /8
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        self.stage4 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=(3, 1), stride=2, padding=(1, 0)), # /16 (时间上压缩更狠)
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

        # 参数 init
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.gap(x).flatten(1)
        return self.classifier(x)

    def param_count(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": train}
