import torch
import torch.nn as nn
from collections import OrderedDict
import math


class ConvX(nn.Module):
    def __init__(self, in_planes, out_planes, kernel=3, stride=1):
        super(ConvX, self).__init__()
        self.conv = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel,
            stride=stride,
            padding=kernel // 2,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.bn(self.conv(x)))
        return out


class CatBottleneck(nn.Module):
    def __init__(self, in_planes, out_planes, block_num=3, stride=1):
        super(CatBottleneck, self).__init__()
        assert block_num > 1
        self.conv_list = nn.ModuleList()
        self.stride = stride
        if stride == 2:
            self.avd_layer = nn.Sequential(
                nn.Conv2d(
                    out_planes // 2,
                    out_planes // 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    groups=out_planes // 2,
                    bias=False,
                ),
                nn.BatchNorm2d(out_planes // 2),
            )
            self.skip = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
            stride = 1

        for idx in range(block_num):
            if idx == 0:
                self.conv_list.append(ConvX(in_planes, out_planes // 2, kernel=1))
            elif idx == 1 and block_num == 2:
                self.conv_list.append(ConvX(out_planes // 2, out_planes // 2, stride=stride))
            elif idx == 1 and block_num > 2:
                self.conv_list.append(ConvX(out_planes // 2, out_planes // 4, stride=stride))
            elif idx < block_num - 1:
                self.conv_list.append(
                    ConvX(
                        out_planes // int(math.pow(2, idx)), out_planes // int(math.pow(2, idx + 1))
                    )
                )
            else:
                self.conv_list.append(
                    ConvX(out_planes // int(math.pow(2, idx)), out_planes // int(math.pow(2, idx)))
                )

    def forward(self, x):
        first = self.conv_list[0](x)
        outputs = []
        for index in range(1, len(self.conv_list)):
            if index == 1:
                value = self.conv_list[index](self.avd_layer(first) if self.stride == 2 else first)
            else:
                value = self.conv_list[index](value)
            outputs.append(value)
        outputs.insert(0, self.skip(first) if self.stride == 2 else first)
        return torch.cat(outputs, dim=1)


class STDCNet813(nn.Module):
    def __init__(self):
        super().__init__()
        self.x2 = nn.Sequential(nn.Sequential(ConvX(3, 32, 3, 2)))
        self.x4 = nn.Sequential(nn.Sequential(OrderedDict([("1", ConvX(32, 64, 3, 2))])))
        for start, name, ci, co in (
            (2, "x8", 64, 256),
            (4, "x16", 256, 512),
            (6, "x32", 512, 1024),
        ):
            stage = nn.Sequential(
                OrderedDict(
                    [
                        (str(start), CatBottleneck(ci, co, 4, 2)),
                        (str(start + 1), CatBottleneck(co, co, 4, 1)),
                    ]
                )
            )
            setattr(self, name, nn.Sequential(stage))

    def forward(self, x):
        features = []
        for stage in (self.x2, self.x4, self.x8, self.x16, self.x32):
            x = stage(x)
            features.append(x)
        return features
