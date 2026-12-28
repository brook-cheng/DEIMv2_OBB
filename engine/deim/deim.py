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
        "redhf",
        "hfsp",
        "fbrt",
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
        redhf: nn.Module = None,
        hfsp: nn.Module = None,
        fbrt: nn.Module = None,
    ):
        super().__init__()
        if resampler is not None and redhf is not None:
            raise ValueError("DEIM: redhf cannot be combined with resampler")
        if hfsp is not None and fbrt is not None:
            raise ValueError(
                "DEIM: hfsp and fbrt are alternative neck adapters; enable only one"
            )
        self.resampler = resampler
        self.redhf = redhf
        self.hfsp = hfsp
        self.fbrt = fbrt
        self.backbone = backbone
        self.decoder = decoder
        self.encoder = encoder

    def forward(self, x, targets=None):
        if self.resampler is not None:
            if getattr(self.resampler, "is_input_deformer", False):
                return self._forward_with_deformer(x, targets)
            x = self.resampler(x)
        x = self.backbone(x)
        c1 = None
        if self.redhf is not None:
            if not isinstance(x, (tuple, list)) or len(x) != 4:
                raise ValueError(
                    "DEIM with redhf expects backbone to return the 4-tuple "
                    "(c1,c2,c3,c4); set DINOv3STAsResAtten.return_4scale=True"
                )
            c1, x = x[0], x[1:]
        x = self.encoder(x)
        if self.hfsp is not None:
            x = self.hfsp(x)
        elif self.fbrt is not None:
            x = self.fbrt(x)
        if self.redhf is not None:
            redhf_out = self.redhf(c1, x)
            outputs = self.decoder(
                redhf_out["query_feats"],
                targets,
                mem_feats=redhf_out.get("mem_feats"),
            )
            if isinstance(outputs, dict):
                for k in ("egss_cls", "egss_reg"):
                    if k in redhf_out:
                        outputs[k] = redhf_out[k]
            return outputs
        x = self.decoder(x, targets)

        return x

    def _forward_with_deformer(self, x, targets=None):
        """LtD-style density-driven non-uniform sampling path (scheme 2)."""
        use_targets = self.training and targets is not None
        df = self.resampler(x, targets if use_targets else None)
        x = self.backbone(df["x"])
        x = self.encoder(x)
        if self.hfsp is not None:
            x = self.hfsp(x)
        elif self.fbrt is not None:
            x = self.fbrt(x)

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
