import torch
import torch.nn as nn
from app.models.common import Conv, BottleneckCSP, SPP, Focus, Concat, Detect

class YOLOv5(nn.Module):
    def __init__(self, nc=80, depth_multiple=0.33, width_multiple=0.50):
        super(YOLOv5, self).__init__()
        self.nc = nc  # number of classes
        self.depth_multiple = depth_multiple
        self.width_multiple = width_multiple

        self.backbone = nn.Sequential(
            Focus(3, int(64 * width_multiple), k=3),
            Conv(int(64 * width_multiple), int(128 * width_multiple), k=3, s=2),
            BottleneckCSP(int(128 * width_multiple), int(128 * width_multiple), n=3),
            Conv(int(128 * width_multiple), int(256 * width_multiple), k=3, s=2),
            BottleneckCSP(int(256 * width_multiple), int(256 * width_multiple), n=9),
            Conv(int(256 * width_multiple), int(512 * width_multiple), k=3, s=2),
            BottleneckCSP(int(512 * width_multiple), int(512 * width_multiple), n=9),
            Conv(int(512 * width_multiple), int(1024 * width_multiple), k=3, s=2),
            SPP(int(1024 * width_multiple), int(1024 * width_multiple), k=(5, 9, 13)),
            BottleneckCSP(int(1024 * width_multiple), int(1024 * width_multiple), n=3, shortcut=False)
        )

        self.head = nn.Sequential(
            Conv(int(1024 * width_multiple), int(512 * width_multiple), k=1, s=1),
            nn.Upsample(scale_factor=2, mode='nearest'),
            Concat(),
            BottleneckCSP(int(512 * width_multiple), int(512 * width_multiple), n=3, shortcut=False),
            Conv(int(512 * width_multiple), int(256 * width_multiple), k=1, s=1),
            nn.Upsample(scale_factor=2, mode='nearest'),
            Concat(),
            BottleneckCSP(int(256 * width_multiple), int(256 * width_multiple), n=3, shortcut=False),
            Conv(int(256 * width_multiple), int(128 * width_multiple), k=1, s=1),
            nn.Upsample(scale_factor=2, mode='nearest'),
            Concat(),
            BottleneckCSP(int(128 * width_multiple), int(128 * width_multiple), n=3, shortcut=False),
            Conv(int(128 * width_multiple), int(256 * width_multiple), k=3, s=2),
            Concat(),
            BottleneckCSP(int(256 * width_multiple), int(256 * width_multiple), n=3, shortcut=False),
            Conv(int(256 * width_multiple), int(512 * width_multiple), k=3, s=2),
            Concat(),
            BottleneckCSP(int(512 * width_multiple), int(512 * width_multiple), n=3, shortcut=False),
            Detect(nc)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        return x
