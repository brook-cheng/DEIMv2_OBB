"""
使用repvgg替代这里的实现``https://github.com/sayakpaul/Learnable-Image-Resizing``
"""

import torch
import torch.nn as nn

from ..backbone.repvggplus import RepVGGplusBlock as RepVggBlock
from ..core import register


@register()
class ResizerNet(nn.Module):
    def __init__(self, out_size=640, filters=16, num_repvgg_blocks=1):
        super().__init__()
        img_ch = 3
        self.out_size = (out_size, out_size)
        self.filters = filters
        self.num_repvgg_blocks = num_repvgg_blocks

        self.conv1 = nn.Conv2d(img_ch, self.filters, kernel_size=7, stride=1, padding=3)
        self.act1 = nn.SiLU()

        self.conv2 = nn.Conv2d(
            self.filters, self.filters, kernel_size=1, stride=1, padding=0
        )
        self.act2 = nn.SiLU()
        self.sync_bn1 = nn.SyncBatchNorm(self.filters)

        self.repvgg_blocks = nn.Sequential(
            *[
                RepVggBlock(self.filters, self.filters)
                for _ in range(self.num_repvgg_blocks)
            ]
        )

        self.conv3 = nn.Conv2d(
            self.filters, self.filters, kernel_size=3, stride=1, padding=1
        )
        self.sync_bn2 = nn.SyncBatchNorm(self.filters)

        self.conv4 = nn.Conv2d(self.filters, img_ch, kernel_size=7, stride=1, padding=3)

    def forward(self, x: torch.Tensor):
        naive_resize = nn.functional.interpolate(
            x, self.out_size, mode="bilinear", align_corners=False
        )

        x = self.conv1(x)
        x = self.act1(x)

        x = self.conv2(x)
        x = self.act2(x)
        x = self.sync_bn1(x)

        x_resize = nn.functional.interpolate(
            x, self.out_size, mode="bilinear", align_corners=False
        )

        x = self.repvgg_blocks(x_resize)

        x = self.conv3(x)
        x = self.sync_bn2(x)
        x = x + x_resize

        x = self.conv4(x)
        x = x + naive_resize

        return x
