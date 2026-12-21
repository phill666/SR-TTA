"""Bilinear U-Net with the parameter names used by the source checkpoints."""

import torch
from torch import nn
from torch.nn import functional as F


class Pair(nn.Module):
    def __init__(self, inputs, hidden, outputs):
        super().__init__()
        layers = []
        for ci, co in ((inputs, hidden), (hidden, outputs)):
            layers.extend(
                [
                    nn.Conv2d(ci, co, 3, padding=1, bias=False),
                    nn.BatchNorm2d(co),
                    nn.ReLU(inplace=True),
                ]
            )
        self.double_conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.double_conv(x)


class Reduce(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), Pair(ci, co, co))

    def forward(self, x):
        return self.maxpool_conv(x)


class Merge(nn.Module):
    def __init__(self, width, output):
        super().__init__()
        self.conv = Pair(2 * width, width, output)

    def forward(self, x, skip):
        up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=True)
        return self.conv(torch.cat((skip, up), dim=1))


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.inc = Pair(3, 64, 64)
        for i, (ci, co) in enumerate(((64, 128), (128, 256), (256, 512), (512, 512)), 1):
            setattr(self.model, f"down{i}", Reduce(ci, co))
        for i, (width, out) in enumerate(((512, 256), (256, 128), (128, 64), (64, 64)), 1):
            setattr(self.model, f"up{i}", Merge(width, out))
        self.model.outc = nn.Module()
        self.model.outc.conv = nn.Conv2d(64, 2, 1)

    def forward(self, x):
        m = self.model
        levels = [m.inc(x)]
        for reduce in (m.down1, m.down2, m.down3, m.down4):
            levels.append(reduce(levels[-1]))
        x = levels.pop()
        for merge in (m.up1, m.up2, m.up3, m.up4):
            x = merge(x, levels.pop())
        return m.outc.conv(x)
