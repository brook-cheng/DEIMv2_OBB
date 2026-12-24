"""
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
"""

import torch
import torch.nn as nn
from ..core import register

__all__ = [
    "DEIM",
]


@register()
class DEIM(nn.Module):
    __inject__ = [
        "resampler",
        "backbone",
        "encoder",
        "decoder",
    ]

    def __init__(
        self,
        backbone: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        resampler: nn.Module = None,
    ):
        super().__init__()
        self.resampler = resampler
        self.backbone = backbone
        self.decoder = decoder
        self.encoder = encoder

    def forward(self, x, targets=None):
        if self.resampler is not None:
            if getattr(self.resampler, "is_input_deformer", False):
                return self._forward_with_deformer(x, targets)
            x = self.resampler(x)
        x = self.backbone(x)
        x = self.encoder(x)
        x = self.decoder(x, targets)

        return x

    def _forward_with_deformer(self, x, targets=None):
        """LtD-style density-driven non-uniform sampling path (scheme 2)."""
        use_targets = self.training and targets is not None
        df = self.resampler(x, targets if use_targets else None)
        x = self.backbone(df["x"])
        x = self.encoder(x)

        if not use_targets:
            outputs = self.decoder(x)
            if isinstance(outputs, dict) and "pred_boxes" in outputs:
                boxes = outputs["pred_boxes"]
                grid = df["grid"]
                mapped = [
                    self.resampler.boxes_to_input(boxes[i], grid[i])
                    for i in range(boxes.shape[0])
                ]
                if mapped:
                    outputs["pred_boxes"] = torch.stack(mapped, dim=0)
            return outputs

        warped_targets = df["targets"]
        outputs = self.decoder(x, warped_targets)
        outputs["_loss_targets"] = warped_targets
        outputs["density_pred"] = df["density"]
        outputs["density_target"] = df["density_target"]
        outputs["density_valid"] = df["density_valid"]
        return outputs

    def deploy(
        self,
    ):
        self.eval()
        for m in self.modules():
            if hasattr(m, "convert_to_deploy"):
                m.convert_to_deploy()
        return self
